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

Outputs under ``torch.use_deterministic_algorithms(True)``, in both packages.

With the setting on, PyTorch fills new memory before use
(``torch.utils.deterministic.fill_uninitialized_memory``: a NaN fill kernel
per ``torch.empty``).  Where a call allocates an output or a host copy, it
asks ``_deterministic_mode() and _fills_new_memory()`` (PyTorch's
deterministic-mode query bound at import, then, only while the mode is on,
the fill setting); with both on it allocates them without that fill
(``_unfilled``: on the current CUDA device a tensor of the binding PyTorch's
compiled code allocates with, ``at::detail::empty_strided_cuda``; elsewhere
an empty tensor set to itself with the shape, which grows its own storage to
its bytes), else exactly as before, and the kernels write every output
element.
Zeroed buffers stay ``torch.zeros``.  CPU tests: the answers of the two
helpers for every setting (read only, never changed), the tensors
``_unfilled`` makes.  The GPU tests call the first token count of every
forward and backward window of the device's routes (BF16 and FP32 weights,
with and without the residual) and check:

* With the setting on (the non-deterministic backward with ``warn_only=True``)
  a call launches the kernels it launches with the setting off: the route's
  kernels and nothing else (a part-row single kernel's one fill of its scratch
  rows excepted), and returns the same bits.
* Every output element is written by the launch: with every unfilled tensor
  holding all-ones bytes (a NaN in every BF16 and FP32 word) before the call,
  ``y``, ``rstd``, ``h_new``, ``dx`` -- and ``dw`` where it is a fixed-order
  sum -- keep the bits of the same call, and every ``dw`` is finite; also for
  ``[..., H]`` calls, a gradient copied out of a layout the backward cannot
  view as rows, and ``T == 0``.
* The autograd entry points: the setting adds no kernel to a forward and
  backward and changes no gradient bit (the BF16 weight gradient's cast
  included).
* With the setting off, or on without ``fill_uninitialized_memory``, no call
  makes an ``_unfilled`` tensor, and the workspace helper never does; with
  both on the calls' outputs share no storage with one another; every entry
  point that allocates an output reads the settings through the two helpers
  only (the fill setting only while the mode is on), with one answer within a
  call, and the workspace helper reads neither.
"""

from __future__ import annotations

import warnings

import pytest
import torch
import torch.utils.deterministic

from tests.cake.test_helpers.cake_package import cake_package
from tests.cake.test_helpers.cake_profiler import cuda_kernel_names
from tests.norm.test_helpers import cake_rmsnorm_train_reference as ref

MODES = ("det", "nondet")
SEED = 6203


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
def restore_determinism():
    """Restore the caller's ``torch.use_deterministic_algorithms`` and
    ``fill_uninitialized_memory`` settings after the test."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    torch.utils.deterministic.fill_uninitialized_memory = fill


def _setting(on: bool, warn_only: bool = False, fill: bool = True) -> None:
    torch.use_deterministic_algorithms(on, warn_only=warn_only)
    torch.utils.deterministic.fill_uninitialized_memory = fill


def _settings() -> tuple[bool, bool, bool]:
    return (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        bool(torch.utils.deterministic.fill_uninitialized_memory),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", MODES)
def test_fills_new_memory_reads_the_settings(mode: str, restore_determinism) -> None:
    """``_deterministic_mode`` is PyTorch's deterministic-mode query (``True``
    exactly while the setting is on, strict or ``warn_only``);
    ``_fills_new_memory`` is ``fill_uninitialized_memory``; the decision
    ``_deterministic_mode() and _fills_new_memory()`` is ``True`` exactly while
    both are on; reading changes no setting."""
    pkg = _package(mode)
    mode_query, fills = pkg._deterministic_mode, pkg._fills_new_memory
    assert mode_query is getattr(
        torch._C,
        "_get_deterministic_algorithms",
        torch.are_deterministic_algorithms_enabled,
    ), mode
    for on in (False, True):
        for warn_only in (False, True):
            for fill in (False, True):
                _setting(on, warn_only=warn_only, fill=fill)
                before = _settings()
                label = (mode, on, warn_only, fill)
                assert mode_query() is on, label
                assert fills() is fill, label
                assert (mode_query() and fills()) is (on and fill), label
                assert _settings() == before, label


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unfilled_tensors(mode: str, device: str, restore_determinism) -> None:
    """``_unfilled``: a contiguous tensor of the shape and dtype on the device,
    over a storage of its own of exactly its bytes (no view, no offset), with
    the setting off or on; the settings unchanged."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    unfilled = _package(mode)._unfilled
    shapes = [(0,), (1,), (7,), (3, 5), (0, 4), (2, 3, 4), (256, 1024)]
    for on in (False, True):
        _setting(on)
        before = _settings()
        made = []
        for dtype in (torch.bfloat16, torch.float32, torch.uint8):
            for shape in shapes:
                tensor = unfilled(shape, dtype, torch.device(device))
                label = (mode, device, on, dtype, shape)
                assert tensor.shape == shape and tensor.dtype == dtype, label
                assert tensor.device.type == device, label
                assert tensor.is_contiguous() and tensor.storage_offset() == 0, label
                assert tensor._base is None and not tensor.requires_grad, label
                nbytes = tensor.numel() * tensor.element_size()
                assert tensor.untyped_storage().nbytes() == nbytes, label
                made.append(tensor)
        pointers = [t.untyped_storage().data_ptr() for t in made if t.numel()]
        assert len(set(pointers)) == len(pointers), (mode, device, on)
        copy = _package(mode)._unfilled_copy
        dtypes = (torch.bfloat16, torch.float32)
        for source_dtype in dtypes:
            source = torch.arange(24, device=device).to(source_dtype).view(4, 6)
            for dtype in dtypes:
                for src in (source, source.t()):
                    got = copy(src, dtype)
                    label = (mode, device, on, source_dtype, dtype, src.stride())
                    assert got.shape == src.shape and got.dtype == dtype, label
                    assert got.is_contiguous() and got.storage_offset() == 0, label
                    nbytes = src.numel() * dtype.itemsize
                    assert got.untyped_storage().nbytes() == nbytes, label
                    assert torch.equal(got, src.to(dtype)), label
        assert _settings() == before, (mode, device, on)


def _cases(mode: str, arch: str, kind: str) -> list[tuple]:
    """``(hidden, residual, w_dtype, rows, workspace kind or None)``: the first
    token count of every ``kind`` window."""
    loader = _loader(mode)
    cases = []
    for hidden in loader.supported_hidden_sizes(arch):
        for residual in (False, True):
            for w_dtype in loader.weight_dtypes(arch, hidden, kind, residual):
                for above, _at_most, _library in ref.windows(
                    loader, arch, hidden, kind, residual, w_dtype
                ):
                    rows = int(above) + 1
                    workspace_kind = None
                    if kind == "bwd":
                        names = loader.selected_modules(
                            arch, hidden, "bwd", residual, rows=rows, w_dtype=w_dtype
                        )
                        owner = [
                            loader.MODULES[name]
                            for name in names
                            if loader.MODULES[name]["workspace_rule"] is not None
                        ]
                        workspace_kind = owner[0]["workspace_rule"]["kind"]
                    cases.append((hidden, residual, w_dtype, rows, workspace_kind))
    return cases


def _randn(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(
        *shape, generator=generator, device=_device(), dtype=torch.float32
    ).to(torch.bfloat16)


def _inputs(case: tuple, seed: int) -> dict:
    hidden, residual, w_dtype, rows, _kind = case
    generator = torch.Generator(device=_device()).manual_seed(seed)
    w = (1.0 + 0.1 * _randn(generator, hidden).float()).to(torch.bfloat16)
    return {
        "x": _randn(generator, rows, hidden),
        "u": _randn(generator, rows, hidden) if residual else None,
        "w": w.to(ref.W_DTYPES[w_dtype]),
        "eps": ref.EPS.get(hidden, 1e-6),
        "g": _randn(generator, rows, hidden),
        "g_residual": _randn(generator, rows, hidden) if residual else None,
    }


def _forward(mode: str, inputs: dict) -> tuple:
    forward = getattr(_package(mode), f"cake_rmsnorm_{mode}_train_forward")
    return forward(inputs["x"], inputs["w"], inputs["eps"], residual=inputs["u"])


def _backward(mode: str, inputs: dict, rstd: torch.Tensor) -> tuple:
    backward = getattr(_package(mode), f"cake_rmsnorm_{mode}_train_backward")
    normalized = inputs["x"] if inputs["u"] is None else inputs["h_new"]
    return backward(
        inputs["g"], normalized, inputs["w"], rstd, g_residual=inputs["g_residual"]
    )


def _prepared(mode: str, case: tuple, seed: int) -> dict:
    """The inputs of ``case`` with the forward's ``rstd`` (and ``h_new``)."""
    inputs = _inputs(case, seed)
    outputs = _forward(mode, inputs)
    inputs["rstd"] = outputs[1]
    inputs["h_new"] = outputs[2] if inputs["u"] is not None else None
    return inputs


def _spread(cases: list[tuple]) -> list[tuple]:
    """The first case of every (width, residual, weight dtype, workspace kind)."""
    seen, out = set(), []
    for case in cases:
        key = (case[0], case[1], case[2], case[4])
        if key not in seen:
            seen.add(key)
            out.append(case)
    return out


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _same(got: torch.Tensor, want: torch.Tensor) -> bool:
    return got.shape == want.shape and torch.equal(_bits(got), _bits(want))


def _dw_fixed(mode: str, kind: str | None) -> bool:
    """Whether ``dw`` is a fixed-order sum (bitwise comparable across calls)."""
    return mode == "det" or kind == "chunk_partials"


def _quiet(fn):
    """``fn`` with the non-deterministic backward's ``warn_only`` warning ignored."""

    def call():
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            return fn()

    return call


def _poisoned(real):
    """``_unfilled`` whose tensors hold all-ones bytes (a NaN in every float word)."""

    def unfilled(shape, dtype, device):
        tensor = real(shape, dtype, device)
        if tensor.numel():
            tensor.view(torch.uint8).fill_(255)
        return tensor

    return unfilled


@pytest.mark.parametrize("mode", MODES)
def test_the_setting_adds_no_kernel_and_changes_no_bit(
    mode: str, restore_determinism
) -> None:
    arch = _arch_or_skip(mode)
    loader = _loader(mode)
    checked = 0
    for kind in ("fwd", "bwd"):
        for case in _cases(mode, arch, kind):
            hidden, residual, w_dtype, rows, workspace_kind = case
            _setting(False)
            inputs = _prepared(mode, case, SEED + rows)
            if kind == "fwd":
                call = _quiet(lambda inputs=inputs: _forward(mode, inputs))
            else:
                call = _quiet(
                    lambda inputs=inputs: _backward(mode, inputs, inputs["rstd"])
                )
            want = loader.selected_modules(
                arch, hidden, kind, residual, rows=rows, w_dtype=w_dtype
            )
            names, results = {}, {}
            for on in (False, True):
                _setting(on, warn_only=mode == "nondet" and kind == "bwd")
                call()  # the stream's area and the reserve
                torch.cuda.synchronize()
                names[on] = cuda_kernel_names(call, exclude=())
                results[on] = call()
                torch.cuda.synchronize()
            _setting(False)
            label = (mode, arch, kind, case, names)
            assert names[True] == names[False], label
            cake = [name for name in names[True] if "rmsnorm" in name]
            other = [name for name in names[True] if "rmsnorm" not in name]
            assert len(cake) == len(want), label
            assert len(other) == (1 if workspace_kind == "claim_part_f32" else 0), label
            off, on_ = results[False], results[True]
            if kind == "fwd":
                assert all(_same(a, b) for a, b in zip(on_, off, strict=True)), label
            else:
                assert _same(on_[0], off[0]), label
                if _dw_fixed(mode, workspace_kind):
                    assert _same(on_[1], off[1]), label
                else:
                    assert bool(torch.isfinite(on_[1]).all()), label
            checked += 1
    assert checked, (mode, arch)


@pytest.mark.parametrize("mode", MODES)
def test_every_output_element_is_written(
    mode: str, restore_determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    arch = _arch_or_skip(mode)
    pkg = _package(mode)
    real = pkg._unfilled
    checked = 0
    for kind in ("fwd", "bwd"):
        for case in _cases(mode, arch, kind):
            workspace_kind = case[-1]
            _setting(False)
            monkeypatch.setattr(pkg, "_unfilled", real)
            inputs = _prepared(mode, case, SEED + 3 * case[3])
            want_f = _forward(mode, inputs)
            want_b = None
            if kind == "bwd":
                want_b = _backward(mode, inputs, inputs["rstd"])
            for on in (False, True):
                _setting(on, warn_only=mode == "nondet")
                monkeypatch.setattr(pkg, "_unfilled", _poisoned(real))
                got_f = _forward(mode, inputs)
                got_b = None
                if kind == "bwd":
                    got_b = _quiet(
                        lambda inputs=inputs: _backward(mode, inputs, inputs["rstd"])
                    )()
                torch.cuda.synchronize()
                monkeypatch.setattr(pkg, "_unfilled", real)
                label = (mode, arch, kind, case, on)
                assert all(_same(a, b) for a, b in zip(got_f, want_f, strict=True)), (
                    label
                )
                if got_b is not None:
                    assert _same(got_b[0], want_b[0]), label
                    assert bool(torch.isfinite(got_b[1]).all()), label
                    if _dw_fixed(mode, workspace_kind):
                        assert _same(got_b[1], want_b[1]), label
                checked += 1
    _setting(False)
    assert checked, (mode, arch)


@pytest.mark.parametrize("mode", MODES)
def test_every_element_of_nd_and_copied_calls_is_written(
    mode: str, restore_determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``[1, T, H]`` calls whose gradient is a transposed view (the backward
    copies it into rows), and ``T == 0``, with poisoned unfilled tensors."""
    arch = _arch_or_skip(mode)
    pkg = _package(mode)
    real = pkg._unfilled
    forward = getattr(pkg, f"cake_rmsnorm_{mode}_train_forward")
    backward = getattr(pkg, f"cake_rmsnorm_{mode}_train_backward")
    checked = 0
    for case in _spread(_cases(mode, arch, "bwd")):
        hidden, residual, w_dtype, rows, workspace_kind = case
        if residual or rows < 2:
            continue
        _setting(False)
        monkeypatch.setattr(pkg, "_unfilled", real)
        inputs = _prepared(mode, case, SEED + 5 * rows)
        x, w, eps, g = inputs["x"], inputs["w"], inputs["eps"], inputs["g"]
        y0, rstd0 = forward(x, w, eps)
        dx0, dw0 = backward(g, x, w, rstd0)
        g_t = g.t().contiguous().t()  # the same values, column-major
        for on in (False, True):
            _setting(on, warn_only=mode == "nondet")
            monkeypatch.setattr(pkg, "_unfilled", _poisoned(real))
            y, rstd = forward(x.view(1, rows, hidden), w, eps)
            dx, dw = _quiet(
                lambda rstd=rstd: backward(
                    g_t.view(rows, hidden).unsqueeze(0),
                    x.view(1, rows, hidden),
                    w,
                    rstd,
                )
            )()
            torch.cuda.synchronize()
            monkeypatch.setattr(pkg, "_unfilled", real)
            label = (mode, arch, case, on)
            assert _same(y.reshape(rows, hidden), y0), label
            assert _same(rstd.reshape(rows), rstd0), label
            assert _same(dx.reshape(rows, hidden), dx0), label
            assert bool(torch.isfinite(dw).all()), label
            if _dw_fixed(mode, workspace_kind):
                assert _same(dw, dw0), label
            checked += 1
    _setting(False)
    hidden = _loader(mode).supported_hidden_sizes(arch)[0]
    empty = torch.empty(0, hidden, dtype=torch.bfloat16, device=_device())
    w = torch.ones(hidden, dtype=torch.bfloat16, device=_device())
    for on in (False, True):
        _setting(on, warn_only=mode == "nondet")
        monkeypatch.setattr(pkg, "_unfilled", _poisoned(real))
        y, rstd = forward(empty, w, 1e-6)
        dx, dw = _quiet(lambda rstd=rstd: backward(empty, empty, w, rstd))()
        torch.cuda.synchronize()
        monkeypatch.setattr(pkg, "_unfilled", real)
        assert y.shape == (0, hidden) and rstd.shape == (0,) and dx.shape == (0, hidden)
        assert bool((dw == 0).all()), (mode, arch, on)
    _setting(False)
    assert checked, (mode, arch)


@pytest.mark.parametrize("mode", MODES)
def test_autograd_under_the_setting(mode: str, restore_determinism) -> None:
    arch = _arch_or_skip(mode)
    pkg = _package(mode)
    function = getattr(pkg, f"cake_rmsnorm_{mode}")
    checked = 0
    for case in _spread(_cases(mode, arch, "bwd")):
        hidden, residual, w_dtype, rows, workspace_kind = case
        _setting(False)
        inputs = _inputs(case, SEED + 13 * rows)
        g, g_h = inputs["g"], inputs["g_residual"]

        def step(inputs=inputs, g=g, g_h=g_h):
            # leaves without a copy and torch.autograd.grad (no AccumulateGrad
            # clone): the profiled call allocates only what the package does
            x = inputs["x"].detach().requires_grad_(True)
            w = inputs["w"].detach().requires_grad_(True)
            if inputs["u"] is None:
                y = function(x, w, inputs["eps"])
                dx, dw = torch.autograd.grad(y, (x, w), g)
            else:
                u = inputs["u"].detach().requires_grad_(True)
                y, h_new = function(x, w, inputs["eps"], u)
                dx, dw = torch.autograd.grad((y, h_new), (x, w), (g, g_h))
            return y, dx, dw

        names, results = {}, {}
        for on in (False, True):
            _setting(on, warn_only=mode == "nondet")
            _quiet(step)()
            torch.cuda.synchronize()
            names[on] = cuda_kernel_names(_quiet(step), exclude=())
            results[on] = _quiet(step)()
            torch.cuda.synchronize()
        _setting(False)
        label = (mode, arch, case, names)
        assert names[True] == names[False], label
        assert not any("fill" in name.lower() for name in names[True]) or (
            workspace_kind == "claim_part_f32"
        ), label
        y_on, dx_on, dw_on = results[True]
        y_off, dx_off, dw_off = results[False]
        assert _same(y_on, y_off) and _same(dx_on, dx_off), label
        assert dw_on.dtype == inputs["w"].dtype, label
        if _dw_fixed(mode, workspace_kind):
            assert _same(dw_on, dw_off), label
        else:
            assert bool(torch.isfinite(dw_on).all()), label
        checked += 1
    assert checked, (mode, arch)


def _refusing(*args, **kwargs):
    raise AssertionError("an _unfilled tensor where the default allocation runs")


def _calls(mode: str, inputs: dict) -> dict:
    """The entry points of ``mode`` on ``inputs``: forward, backward, the
    autograd forward and backward, the workspace helper."""
    pkg = _package(mode)
    function = getattr(pkg, f"cake_rmsnorm_{mode}")
    workspace = getattr(pkg, f"cake_rmsnorm_{mode}_train_backward_workspace")
    rows, hidden = inputs["x"].shape

    def autograd():
        x = inputs["x"].detach().requires_grad_(True)
        w = inputs["w"].detach().requires_grad_(True)
        if inputs["u"] is None:
            y = function(x, w, inputs["eps"])
            return (y, *torch.autograd.grad(y, (x, w), inputs["g"]))
        u = inputs["u"].detach().requires_grad_(True)
        y, h_new = function(x, w, inputs["eps"], u)
        grads = torch.autograd.grad(
            (y, h_new), (x, w), (inputs["g"], inputs["g_residual"])
        )
        return (y, h_new, *grads)

    return {
        "forward": lambda: _forward(mode, inputs),
        "backward": _quiet(lambda: _backward(mode, inputs, inputs["rstd"])),
        "autograd": _quiet(autograd),
        "workspace": lambda: (
            workspace(rows, hidden, _device(), residual=inputs["u"] is not None),
        ),
    }


@pytest.mark.parametrize("mode", MODES)
def test_off_and_without_fill_make_no_unfilled_tensor(
    mode: str, restore_determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the setting off, or on without ``fill_uninitialized_memory``, every
    entry point allocates as before (no ``_unfilled`` tensor) and returns the
    bits of the setting off; with both on every entry point but the workspace
    helper (whose zeroed buffer stays ``torch.zeros``) makes ``_unfilled``
    tensors."""
    arch = _arch_or_skip(mode)
    pkg = _package(mode)
    real = pkg._unfilled
    checked = 0
    for case in _spread(_cases(mode, arch, "bwd")):
        workspace_kind = case[-1]
        _setting(False)
        inputs = _prepared(mode, case, SEED + 17 * case[3])
        want = {name: call() for name, call in _calls(mode, inputs).items()}
        for on, fill in ((False, True), (True, False), (True, True)):
            _setting(on, warn_only=mode == "nondet", fill=fill)
            made = []

            def counting(shape, dtype, device, made=made):
                made.append(shape)
                return real(shape, dtype, device)

            monkeypatch.setattr(
                pkg, "_unfilled", counting if fill and on else _refusing
            )
            for name, call in _calls(mode, inputs).items():
                made.clear()
                got = call()
                torch.cuda.synchronize()
                label = (mode, arch, case, on, fill, name)
                assert bool(made) == (on and fill and name != "workspace"), label
                assert len(got) == len(want[name]), label
                for index, (a, b) in enumerate(zip(got, want[name], strict=True)):
                    if name == "workspace":
                        assert bool((a == 0).all()) and a.shape == b.shape, label
                    elif name in ("backward", "autograd") and index == len(got) - 1:
                        assert bool(torch.isfinite(a).all()), label
                        if _dw_fixed(mode, workspace_kind):
                            assert _same(a, b), label
                    else:
                        assert _same(a, b), label
            monkeypatch.setattr(pkg, "_unfilled", real)
            checked += 1
    _setting(False)
    assert checked, (mode, arch)


@pytest.mark.parametrize("mode", MODES)
def test_outputs_share_no_storage(mode: str, restore_determinism) -> None:
    """With both settings on, the outputs of a call share no storage with one
    another (nor with the inputs or a workspace the helper makes), and each
    output's storage holds exactly its bytes.  Only the
    workspace helper returns a view: for H = 128 it places the workspace in
    its own larger allocation, as with the setting off."""
    arch = _arch_or_skip(mode)
    checked = 0
    for case in _spread(_cases(mode, arch, "bwd")):
        _setting(False)
        inputs = _prepared(mode, case, SEED + 19 * case[3])
        _setting(True, warn_only=mode == "nondet")
        given = {
            t.untyped_storage().data_ptr()
            for t in (inputs["x"], inputs["w"], inputs["g"], inputs["rstd"])
        }
        for name, call in _calls(mode, inputs).items():
            got = call()
            pointers = [t.untyped_storage().data_ptr() for t in got if t.numel()]
            label = (mode, arch, case, name)
            assert len(set(pointers)) == len(pointers), label
            assert not set(pointers) & given, label
            if name != "workspace":
                assert all(
                    t.untyped_storage().nbytes() == t.numel() * t.element_size()
                    for t in got
                ), label
            assert all(
                t._base is None or (name == "workspace" and t._base._base is None)
                for t in got
            ), label
            checked += 1
    _setting(False)
    assert checked, (mode, arch)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("on", [False, True])
def test_each_call_reads_the_settings_through_the_helper(
    mode: str, on: bool, restore_determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every entry point that allocates an output (the forward, the backward,
    the autograd forward and backward) reads the deterministic mode through
    ``_deterministic_mode`` and, only while it is on, the fill setting through
    ``_fills_new_memory``, and every read of a call gives the same answer: the
    setting of the call.  The workspace helper reads neither."""
    arch = _arch_or_skip(mode)
    pkg = _package(mode)
    real_mode, real_fills = pkg._deterministic_mode, pkg._fills_new_memory
    case = _spread(_cases(mode, arch, "bwd"))[0]
    _setting(False)
    inputs = _prepared(mode, case, SEED + 23 * case[3])
    _setting(on, warn_only=mode == "nondet")
    modes: list[bool] = []
    fills: list[bool] = []

    def counting_mode():
        modes.append(real_mode())
        return modes[-1]

    def counting_fills():
        fills.append(real_fills())
        return fills[-1]

    monkeypatch.setattr(pkg, "_deterministic_mode", counting_mode)
    monkeypatch.setattr(pkg, "_fills_new_memory", counting_fills)
    for name, call in _calls(mode, inputs).items():
        modes.clear()
        fills.clear()
        call()
        label = (mode, arch, on, name, modes, fills)
        if name == "workspace":
            assert modes == [] and fills == [], label
            continue
        assert modes and set(modes) == {on}, label
        assert fills == ([True] * len(modes) if on else []), label
    _setting(False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("on", [False, True])
def test_reads_only_where_a_call_allocates(
    mode: str, on: bool, restore_determinism, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forward or backward whose caller gives every output reads neither
    setting; one that allocates its outputs reads the mode once and, only
    while it is on, the fill setting once."""
    arch = _arch_or_skip(mode)
    pkg = _package(mode)
    real_mode, real_fills = pkg._deterministic_mode, pkg._fills_new_memory
    forward = getattr(pkg, f"cake_rmsnorm_{mode}_train_forward")
    backward = getattr(pkg, f"cake_rmsnorm_{mode}_train_backward")
    modes: list[bool] = []
    fills: list[bool] = []

    def counting_mode():
        modes.append(real_mode())
        return modes[-1]

    def counting_fills():
        fills.append(real_fills())
        return fills[-1]

    checked = 0
    for case in _spread(_cases(mode, arch, "bwd")):
        hidden, _residual, _w_dtype, rows, _kind = case
        _setting(False)
        inputs = _prepared(mode, case, SEED + 29 * rows)
        x, w, eps, g = inputs["x"], inputs["w"], inputs["eps"], inputs["g"]
        u, g_h = inputs["u"], inputs["g_residual"]
        normalized = x if u is None else inputs["h_new"]
        y = torch.empty_like(x)
        rstd = torch.empty(rows, dtype=torch.float32, device=_device())
        h_new = torch.empty_like(x) if u is not None else None
        dx = torch.empty_like(x)
        dw = torch.empty(hidden, dtype=torch.float32, device=_device())
        given = {
            "forward": lambda: forward(
                x, w, eps, residual=u, out=y, rstd=rstd, residual_out=h_new
            ),
            "backward": _quiet(
                lambda: backward(
                    g, normalized, w, inputs["rstd"], g_residual=g_h, dx=dx, dw=dw
                )
            ),
        }
        made = {
            "forward": lambda: forward(x, w, eps, residual=u),
            "backward": _quiet(
                lambda: backward(g, normalized, w, inputs["rstd"], g_residual=g_h)
            ),
        }
        _setting(on, warn_only=mode == "nondet")
        monkeypatch.setattr(pkg, "_deterministic_mode", counting_mode)
        monkeypatch.setattr(pkg, "_fills_new_memory", counting_fills)
        for calls, want in ((given, 0), (made, 1)):
            for name, call in calls.items():
                modes.clear()
                fills.clear()
                call()
                torch.cuda.synchronize()
                label = (mode, arch, case, on, name, want, modes, fills)
                assert len(modes) == want, label
                assert len(fills) == (want if on else 0), label
        monkeypatch.setattr(pkg, "_deterministic_mode", real_mode)
        monkeypatch.setattr(pkg, "_fills_new_memory", real_fills)
        checked += 1
    _setting(False)
    assert checked, (mode, arch)
