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

Public-API suite of ``cake_pplx.cake_attn_res_nondet_train``, the non-deterministic attention residual.

Without a device: the entries are stable APIs, importing the module imports no backend, the module reads no
environment variable, every keyword of an entry is the backend's keyword of the same name, the entries document their
behaviour under ``torch.use_deterministic_algorithms``, ``values`` that is not a list or tuple of 1 to 9 tensors is a
``ValueError``, operands on the CPU are a ``ValueError``, and a device of capability (10, 7) maps to ``sm_107a``.

On SM100 / SM103 / SM107: CUPTI counts the GPU activities of a forward and a backward call; a backward of one value
launches no Cake kernel and gives ``dv_0 = dout`` bit for bit and a +0 ``dw``; the autograd entry meets
the naive BF16 tier against an FP64 oracle (``tests/cake_naive.py``, 32 draws) for the output and every gradient; the
explicit forward and backward give the autograd entry's ``out`` and value gradients bit for bit and write caller
outputs in place; ``n`` and the token count change from call to call without a new build; ``T = 0`` launches no Cake
program and ``T = 1`` works; every documented ``ValueError``; ``eps`` is a positive Python float or int (else a
``TypeError`` or a ``ValueError``); a caller output that overlaps an operand is a ``ValueError``; a device outside the
architectures is a ``RuntimeError``; under ``torch.use_deterministic_algorithms(True)`` the backward alerts (a
``RuntimeError``, a ``UserWarning`` with ``warn_only=True``) and the forward does not; the launches run on the current
stream without synchronizing; a forward and a backward captured in one CUDA graph replay;
``torch.utils.checkpoint(use_reentrant=False)`` gives the plain output and value gradients; the retained state and
the workspace are reported.  ``dw`` promises no bits: it is compared bit for bit with nothing; ``out`` and every
``dv_j`` have one fixed order.  The issue's acceptance criteria are ``test_cake_attn_res_acceptance.py``.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import inspect
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch.utils.checkpoint

import cake_pplx.cake_attn_res_nondet_train as api
from tests.cake.test_helpers.cake_attn_res_naive import HIDDEN, judge_draws, make_inputs

BACKEND = "cake_pplx._backends.cake_attn_res_nondet_train"
ENTRIES = (
    "cake_attn_res_nondet",
    "cake_attn_res_nondet_train_backward",
    "cake_attn_res_nondet_train_forward",
    "cake_attn_res_nondet_train_retained_bytes",
    "cake_attn_res_nondet_train_workspace_bytes",
    "is_cake_attn_res_nondet_train_supported",
)
# GPU activities of one call: the forward launches ``fwd``; the backward of three or more values zeroes ``dw`` in its
# binding (a memset) and launches ``bwd``, the backward of two values launches ``bwd_n2`` and ``dw_reduce`` (of one
# value, no Cake kernel).
LAUNCHES = {"forward": 1, "backward": 2}
# Cycles of the sleep kernel queued before a call on a side stream (about 0.1 s): the call returns long before it ends.
SLEEP_CYCLES = 200_000_000
# The words of PyTorch's alert for an operation without a deterministic implementation.
ALERT = r"cake_pplx\.cake_attn_res_nondet_train: the backward's weight gradient dw .* does not have a deterministic implementation"


def _backend():
    from cake_pplx._backends.cake_attn_res_nondet_train import cake_backend

    return cake_backend


def _device_or_skip() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("the Cake AttnRes kernels ship for SM100 / SM103 / SM107")
    from cake_pplx._backends.cake_attn_res_nondet_train import cake_jit

    if not (Path(cake_jit.__file__).parent / "build.json").is_file():
        pytest.skip("the package has no build.json yet (not rendered)")
    _build_libraries(0)
    return torch.device("cuda:0")


@functools.cache
def _build_libraries(index: int) -> None:
    """Build the device's libraries once, before the first judged or stream-ordered call."""
    backend = _backend()
    for spec in backend.specs_for_arch(backend.device_arch(index)):
        spec.build_and_load()


@contextlib.contextmanager
def _torch_deterministic(*, warn_only: bool):
    enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=was_warn_only)


def _leaves(ns):
    """Fresh leaf copies of the values and ``w`` that require gradients: ``(values, w)``."""
    return [v.detach().clone().requires_grad_(True) for v in ns.values], ns.w.detach().clone().requires_grad_(True)


def _autograd(ns, *, checkpoint: bool = False) -> dict:
    """Output and gradients of the autograd entry (``checkpoint``: under
    ``torch.utils.checkpoint(use_reentrant=False)``), keyed as the judge's outputs."""
    values = [v.detach().clone().requires_grad_(True) for v in ns.values]
    w = ns.w.detach().clone().requires_grad_(True)
    fn = functools.partial(api.cake_attn_res_nondet, values, w)
    out = torch.utils.checkpoint.checkpoint(fn, use_reentrant=False) if checkpoint else fn()
    out.backward(ns.dout)
    found = {"out": out.detach(), **{f"dv{j}": v.grad for j, v in enumerate(values)}, "dw": w.grad}
    return found


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same shape, dtype and bytes."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _record_failures(judge, failures, record_property) -> None:
    judge.record(record_property)
    assert not failures, failures


def _cpu_operands(T: int = 2, n: int = 3):
    values = [torch.zeros(T, HIDDEN, dtype=torch.bfloat16) for _ in range(n)]
    return values, torch.ones(HIDDEN)


def _no_launch(name: str, arch: str):
    """Stands in for the backend's FFI entry lookup where nothing may launch."""
    raise AssertionError(f"Cake program {name} ({arch}) looked up")


# ----------------------------------------------------------------------------------------------------------------
# Without a device


def test_the_entries_are_stable_apis() -> None:
    for name in ENTRIES:
        entry = getattr(api, name)
        assert getattr(entry, "is_experimental", False) is False, name
        assert entry.__name__ == name


def test_importing_the_module_imports_no_backend() -> None:
    code = (
        "import sys\n"
        "import cake_pplx.cake_attn_res_nondet_train as api\n"
        "names = dir(api)\n"
        f"print(any(m.startswith({BACKEND!r}) for m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False"


def test_the_module_reads_no_environment_variable() -> None:
    tree = ast.parse(Path(api.__file__).read_text())
    hits = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in ("environ", "getenv")]
    assert not hits, hits


def test_keywords_match_the_backend() -> None:
    for name in ENTRIES:
        ours = inspect.signature(inspect.unwrap(getattr(api, name))).parameters
        theirs = inspect.signature(getattr(_backend(), name)).parameters
        assert list(ours) == list(theirs), name
        for key, param in ours.items():
            assert param.kind == theirs[key].kind, (name, key)
            assert param.default == theirs[key].default, (name, key)
    entry = inspect.signature(api.cake_attn_res_nondet).parameters
    assert list(entry) == ["values", "w", "eps"]
    assert entry["eps"].kind is inspect.Parameter.KEYWORD_ONLY and entry["eps"].default == 1e-5
    assert list(inspect.signature(_backend().CakeAttnResNondetFunction.forward).parameters) == [
        "ctx",
        "w",
        "eps",
        "values",
    ]


def test_the_constants_are_the_backend_values() -> None:
    backend = _backend()
    for name in ("ARCHES", "HIDDEN", "MAX_VALUES", "SUPPORTED_COMPUTE_CAPABILITIES"):
        assert getattr(api, name) == getattr(backend, name), name
    assert api.HIDDEN == 7168 and api.MAX_VALUES == 9
    assert api.SUPPORTED_COMPUTE_CAPABILITIES == ((10, 0), (10, 3), (10, 7))


def test_the_entries_document_their_determinism() -> None:
    """Each entry states its behaviour under ``torch.use_deterministic_algorithms``."""
    for name in ENTRIES:
        assert "use_deterministic_algorithms" in getattr(api, name).__doc__, name


def test_values_must_be_a_list_of_one_to_nine_tensors() -> None:
    values, w = _cpu_operands(n=10)
    for bad in ((), values, values[0], None, (values[0], "v")):
        with pytest.raises(ValueError, match="values"):
            api.cake_attn_res_nondet(bad, w)
        with pytest.raises(ValueError, match="values"):
            api.cake_attn_res_nondet_train_forward(bad, w)


def test_cpu_operands_are_refused() -> None:
    values, w = _cpu_operands()
    with pytest.raises(ValueError, match="CUDA"):
        api.cake_attn_res_nondet(values, w)
    with pytest.raises(ValueError, match="CUDA"):
        api.cake_attn_res_nondet_train_forward(values, w)
    p = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="CUDA"):
        api.cake_attn_res_nondet_train_backward(values[0], values, w, p, p, p)
    assert api.is_cake_attn_res_nondet_train_supported("cpu") is False


def test_a_device_of_capability_10_7_is_served(monkeypatch) -> None:
    """A device of capability (10, 7) is the ``sm_107a`` target, and ``build.json`` holds an ``sm_107a`` library for
    every record (nothing is built or launched here)."""
    from cake_pplx._backends.cake_attn_res_nondet_train import cake_jit

    path = Path(cake_jit.__file__).parent / "build.json"
    if not path.is_file():
        pytest.skip("the package has no build.json yet (not rendered)")
    device_arch = _backend().device_arch
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 7))
    device_arch.cache_clear()
    try:
        assert device_arch(0) == "sm_107a"
    finally:
        monkeypatch.undo()
        device_arch.cache_clear()
    entries = [entry for entry in json.loads(path.read_text())["libraries"] if entry["arch"] == "sm_107a"]
    assert sorted(e["name"] for e in entries) == sorted(
        f"{r['library']}_sm_107a" for r in cake_jit.MODULES.values() if "sm_107a" in r["arches"]
    )


# ----------------------------------------------------------------------------------------------------------------
# On SM100 / SM103 / SM107: launches and accuracy


def _gpu_activities(call):
    """The names of the GPU activities (kernels, memsets, copies) ``call`` runs, as CUPTI reports them through
    ``torch.profiler``; None when the profiler sees no GPU activity at all (its CUPTI does not serve the device)."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    names = [event.name for event in prof.events() if event.device_type == DeviceType.CUDA]
    return names or None


@pytest.mark.parametrize("n", (2, 9))
def test_launches_per_call(n) -> None:
    """CUPTI's count of the GPU activities of one forward and one backward call (autograd and explicit): no copy of
    a value, no stack, no cast."""
    device = _device_or_skip()
    ns = make_inputs(129, n, seed=61, device=device)
    values = [v.detach().clone().requires_grad_(True) for v in ns.values]
    w = ns.w.detach().clone().requires_grad_(True)
    api.cake_attn_res_nondet(values, w).backward(ns.dout)  # loads the programs
    for leaf in (*values, w):
        leaf.grad = None
    holder = {}
    forward = _gpu_activities(lambda: holder.setdefault("out", api.cake_attn_res_nondet(values, w)))
    if forward is None:
        pytest.skip("torch.profiler's CUPTI sees no GPU activity on this device")
    backward = _gpu_activities(lambda: holder["out"].backward(ns.dout))
    assert (len(forward), len(backward)) == (LAUNCHES["forward"], LAUNCHES["backward"]), (forward, backward)
    state = api.cake_attn_res_nondet_train_forward(ns.values, ns.w)
    explicit_fwd = _gpu_activities(lambda: api.cake_attn_res_nondet_train_forward(ns.values, ns.w))
    assert len(explicit_fwd) == LAUNCHES["forward"], explicit_fwd
    explicit = _gpu_activities(lambda: api.cake_attn_res_nondet_train_backward(ns.dout, ns.values, ns.w, *state[1:]))
    assert len(explicit) == LAUNCHES["backward"], explicit


@pytest.mark.parametrize("T", (1, 129, 4097))
def test_a_backward_of_one_value_launches_no_cake_kernel(T, monkeypatch) -> None:
    """``n = 1``: the backward (autograd and explicit) looks up and launches no Cake program (CUPTI sees none among the
    autograd backward's GPU activities; the FFI entry lookup then fails if called); ``dv_0`` is ``dout`` bit for bit, a
    -0 of ``dout`` included, and ``dw`` is +0 in all 7168 columns.  The explicit backward returns a new ``dv_0``, or
    writes the given one in place.  It alerts under ``torch.use_deterministic_algorithms(True)`` as every backward of
    ``T > 0`` does."""
    device = _device_or_skip()
    ns = make_inputs(T, 1, seed=83 + T, device=device)
    dout = ns.dout.clone()
    dout[0, :2] = torch.tensor([-0.0, 0.0], dtype=torch.bfloat16, device=device)
    bits = dout.view(torch.int16).clone()

    def same(dv0: torch.Tensor, dw: torch.Tensor) -> None:
        assert dv0.dtype == torch.bfloat16 and dv0.is_contiguous() and torch.equal(dv0.view(torch.int16), bits)
        assert dw.dtype == torch.float32 and tuple(dw.shape) == (HIDDEN,) and not dw.view(torch.int32).any()

    state = api.cake_attn_res_nondet_train_forward(ns.values, ns.w)
    values = [v.detach().clone().requires_grad_(True) for v in ns.values]
    w = ns.w.detach().clone().requires_grad_(True)
    outs = [api.cake_attn_res_nondet(values, w) for _ in range(2)]
    backward = _gpu_activities(lambda: outs[0].backward(dout))
    if backward is not None:
        assert not [name for name in backward if "cake_attn_res" in name], backward
    same(values[0].grad, w.grad)
    monkeypatch.setattr(_backend(), "_entry", _no_launch)
    for leaf in (*values, w):
        leaf.grad = None
    outs[1].backward(dout)
    same(values[0].grad, w.grad)
    dv, dw = api.cake_attn_res_nondet_train_backward(dout, ns.values, ns.w, *state[1:])
    assert len(dv) == 1 and dv[0].data_ptr() != dout.data_ptr()
    same(dv[0], dw)
    given = [torch.full_like(dout, math.nan)]
    dv, dw = api.cake_attn_res_nondet_train_backward(dout, ns.values, ns.w, *state[1:], dv=given)
    assert dv[0] is given[0]
    same(given[0], dw)
    assert torch.equal(dout.view(torch.int16), bits)
    with _torch_deterministic(warn_only=False), pytest.raises(RuntimeError, match="does not have a deterministic"):
        api.cake_attn_res_nondet_train_backward(dout, ns.values, ns.w, *state[1:])


# (n, T, data, weights)
CASES = (
    (1, 129, "scaled", "small"),
    (2, 1, "scaled", "small"),
    (2, 1025, "peaked", "normproj"),
    (5, 129, "zero_rows", "small"),
    (9, 1025, "scaled", "normproj"),
    (9, 129, "peaked", "small"),
)
CASE_IDS = [f"n{n}-T{T}-{data}-{w}" for n, T, data, w in CASES]


@pytest.mark.parametrize(("n", "T", "data", "weights"), CASES, ids=CASE_IDS)
def test_the_autograd_entry_matches_the_reference(n, T, data, weights, record_property) -> None:
    device = _device_or_skip()

    def make(seed):
        return make_inputs(T, n, seed=seed, device=device, data=data, weights=weights)

    _record_failures(*judge_draws(_autograd, make, seed=31 + T + 100 * n), record_property)


@pytest.mark.parametrize("n", (1, 4, 9))
def test_the_explicit_steps_give_the_autograd_bits(n) -> None:
    """The explicit forward and backward give the autograd entry's ``out`` and value gradients bit for bit (``dw``
    is compared with nothing) and write caller-owned ``out`` and ``dv`` in place."""
    device = _device_or_skip()
    ns = make_inputs(257, n, seed=67, device=device, data="peaked")
    got = _autograd(ns)
    out = torch.full((257, HIDDEN), math.nan, dtype=torch.bfloat16, device=device)
    res = api.cake_attn_res_nondet_train_forward(ns.values, ns.w, out=out)
    assert res[0] is out and _same_bits(out, got["out"])
    for t in res[1:]:
        assert t.dtype == torch.float32 and tuple(t.shape) == (257, n) and t.is_contiguous()
    dv = [torch.full_like(out, math.nan) for _ in range(n)]
    got_dv, dw = api.cake_attn_res_nondet_train_backward(ns.dout, ns.values, ns.w, *res[1:], dv=dv)
    assert all(a is b for a, b in zip(got_dv, dv, strict=True))
    for j in range(n):
        assert _same_bits(dv[j], got[f"dv{j}"]), j
    assert dw.dtype == torch.float32 and tuple(dw.shape) == (HIDDEN,) and torch.isfinite(dw).all()


def test_dynamic_token_counts_and_values_need_no_new_build() -> None:
    """After one call per value count (each program loaded once), calls with changing ``n`` (1 to 9) and token
    counts (1 to 4097) load no library: the programs serve every token count, so the libraries are a fixed set."""
    device = _device_or_skip()
    backend = _backend()
    for n in range(1, api.MAX_VALUES + 1):
        _autograd(make_inputs(3, n, seed=71 + n, device=device))
    loads = backend.load.cache_info().currsize
    assert loads <= len(backend.cake_jit.MODULES)
    entries = backend._entry.cache_info().currsize
    for T, n in ((1, 1), (7, 9), (4097, 5), (129, 3), (2, 8), (1025, 9), (33, 2)):
        got = _autograd(make_inputs(T, n, seed=73 + T, device=device))
        assert tuple(got["out"].shape) == (T, HIDDEN)
        assert all(torch.isfinite(t.float()).all() for t in got.values())
    assert backend.load.cache_info().currsize == loads
    assert backend._entry.cache_info().currsize == entries


@pytest.mark.parametrize("n", (1, 5, 9))
def test_no_token(n, monkeypatch) -> None:
    """``T = 0``: an empty output and state, empty value gradients and a zero ``dw``.  No Cake program is looked up
    or launched (the backend's FFI entry is replaced by one that fails); the forward allocates no device memory and the
    backward only ``dw``, its one ``torch.zeros`` fill.  Nothing alerts under ``torch.use_deterministic_algorithms``."""
    device = _device_or_skip()
    ns = make_inputs(0, n, seed=3, device=device)
    monkeypatch.setattr(_backend(), "_entry", _no_launch)
    with _torch_deterministic(warn_only=False):
        got = _autograd(ns)
        before = torch.cuda.memory_allocated(device)
        out, p, r, d = api.cake_attn_res_nondet_train_forward(ns.values, ns.w)
        forward = torch.cuda.memory_allocated(device) - before
        dv, dw = api.cake_attn_res_nondet_train_backward(ns.dout, ns.values, ns.w, p, r, d)
        backward = torch.cuda.memory_allocated(device) - before - forward
        like = torch.empty_like(dw)
        one_dw = torch.cuda.memory_allocated(device) - before - forward - backward
    assert like.shape == dw.shape and (forward, backward) == (0, one_dw), (forward, backward, one_dw)
    assert tuple(got["out"].shape) == (0, HIDDEN) and tuple(out.shape) == (0, HIDDEN)
    assert all(tuple(t.shape) == (0, n) for t in (p, r, d))
    assert len(dv) == n and all(tuple(t.shape) == (0, HIDDEN) for t in dv)
    for t in (got["dw"], dw):
        assert t.dtype == torch.float32 and tuple(t.shape) == (HIDDEN,) and not t.abs().any()


# ----------------------------------------------------------------------------------------------------------------
# On SM100 / SM103 / SM107: checks


def _malformed(ns, device):
    """``(id, values, w, eps, out)``: one malformed operand each (the documented ``ValueError`` cases)."""
    bf16 = dict(dtype=torch.bfloat16, device=device)
    T = ns.T
    v = ns.values
    return [
        ("value-fp32", [v[0].float(), *v[1:]], ns.w, 1e-5, None),
        ("value-rank", [v[0][0], *v[1:]], ns.w, 1e-5, None),
        ("value-width", [torch.zeros(T, 4096, **bf16), *v[1:]], ns.w, 1e-5, None),
        ("value-tokens", [v[0], torch.zeros(T + 1, HIDDEN, **bf16), *v[2:]], ns.w, 1e-5, None),
        ("value-strided", [v[0], torch.zeros(T, HIDDEN + 8, **bf16)[:, :HIDDEN], *v[2:]], ns.w, 1e-5, None),
        ("value-cpu", [v[0], v[1].cpu(), *v[2:]], ns.w, 1e-5, None),
        ("w-bf16", v, ns.w.bfloat16(), 1e-5, None),
        ("w-shape", v, torch.ones(HIDDEN + 1, device=device), 1e-5, None),
        ("w-cpu", v, ns.w.cpu(), 1e-5, None),
        ("out-strided", v, ns.w, 1e-5, torch.zeros(HIDDEN, T, **bf16).t()),
        ("out-fp32", v, ns.w, 1e-5, torch.zeros(T, HIDDEN, device=device)),
    ]


def test_malformed_operands_are_a_value_error() -> None:
    device = _device_or_skip()
    ns = make_inputs(4, 3, seed=2, device=device)
    for label, values, w, eps, out in _malformed(ns, device):
        with pytest.raises(ValueError):
            api.cake_attn_res_nondet_train_forward(values, w, eps=eps, out=out)
            pytest.fail(f"forward accepted {label}")
        if out is not None:
            continue
        with pytest.raises(ValueError):
            api.cake_attn_res_nondet(values, w)
            pytest.fail(f"autograd entry accepted {label}")
    out, p, r, d = api.cake_attn_res_nondet_train_forward(ns.values, ns.w)
    bf16 = dict(dtype=torch.bfloat16, device=device)
    for label, dout, state, dv in (
        ("dout-fp32", ns.dout.float(), (p, r, d), None),
        ("dout-strided", torch.zeros(4, HIDDEN + 8, **bf16)[:, :HIDDEN], (p, r, d), None),
        ("p-shape", ns.dout, (p[:, :2], r, d), None),
        ("r-bf16", ns.dout, (p, r.bfloat16(), d), None),
        ("d-strided", ns.dout, (p, r, d.t().contiguous().t()), None),
        ("dv-count", ns.dout, (p, r, d), [torch.empty_like(ns.dout)] * 2),
        ("dv-fp32", ns.dout, (p, r, d), [torch.empty(4, HIDDEN, device=device)] * 3),
    ):
        with pytest.raises(ValueError):
            api.cake_attn_res_nondet_train_backward(dout, ns.values, ns.w, *state, dv=dv)
            pytest.fail(f"backward accepted {label}")


def test_eps_must_be_a_positive_float_or_int() -> None:
    """``eps`` is a Python float or int.  A bool, a tensor or any other type is a ``TypeError``, raised without a
    device-to-host read (under ``torch.cuda.set_sync_debug_mode("error")``); 0, a negative, NaN, an infinity, 1e-46
    (0 in FP32), 1e-30 and 2**-85 (below 2**-84) are a ``ValueError``; both name ``eps``, from the explicit forward and the autograd entry.  An int is
    the float of its value."""
    device = _device_or_skip()
    ns = make_inputs(4, 3, seed=2, device=device)
    fwd = api.cake_attn_res_nondet_train_forward
    entries = (fwd, api.cake_attn_res_nondet)
    wrong_types = (torch.tensor(1e-5, device=device), torch.tensor(1e-5), True, False, "1e-5", None)
    torch.cuda.synchronize(device)
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for eps in wrong_types:
            for entry in entries:
                with pytest.raises(TypeError, match="eps"):
                    entry(ns.values, ns.w, eps=eps)
                    pytest.fail(f"{entry.__name__} accepted eps of type {type(eps).__name__}")
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    for eps in (0.0, 0, -1.0, -1, math.nan, math.inf, -math.inf, 1e-46, 1e-30, 2.0**-85):
        for entry in entries:
            with pytest.raises(ValueError, match="eps"):
                entry(ns.values, ns.w, eps=eps)
                pytest.fail(f"{entry.__name__} accepted eps={eps!r}")
    for a, b in zip(fwd(ns.values, ns.w, eps=1), fwd(ns.values, ns.w, eps=1.0), strict=True):
        assert _same_bits(a, b)


def test_a_caller_output_that_overlaps_an_operand_is_a_value_error(monkeypatch) -> None:
    """A caller-owned ``out`` that shares a byte with a value, or a ``dv_j`` that shares a byte with a value, ``dout``
    or another ``dv`` entry (the same tensor, or two views of one buffer a row apart), is a ``ValueError`` before
    anything launches.  Views of one buffer that only meet (adjacent rows) are accepted and give the bits of separate
    buffers."""
    device = _device_or_skip()
    T, n = 4, 3
    ns = make_inputs(T, n, seed=2, device=device)
    fwd, bwd = api.cake_attn_res_nondet_train_forward, api.cake_attn_res_nondet_train_backward
    out, p, r, d = fwd(ns.values, ns.w)
    dv, _ = bwd(ns.dout, ns.values, ns.w, p, r, d)
    # Two [T, 7168] views of one buffer of T + 1 rows, a row apart: they share T - 1 rows.
    flat = torch.zeros((T + 1) * HIDDEN, dtype=torch.bfloat16, device=device)
    head, tail = flat[: T * HIDDEN].view(T, HIDDEN), flat[HIDDEN:].view(T, HIDDEN)
    fresh = [torch.empty_like(ns.dout) for _ in range(n)]
    _, v1, v2 = ns.values
    with monkeypatch.context() as patch:
        patch.setattr(_backend(), "_entry", _no_launch)
        for label, values, given in (
            ("out-is-a-value", ns.values, v1),
            ("out-overlaps-a-value", [head, v1, v2], tail),
        ):
            with pytest.raises(ValueError, match="overlap"):
                fwd(values, ns.w, out=given)
                pytest.fail(f"forward accepted {label}")
        for label, values, given in (
            ("dv-is-a-value", ns.values, [fresh[0], v1, fresh[2]]),
            ("dv-overlaps-a-value", [head, v1, v2], [tail, fresh[1], fresh[2]]),
            ("dv-is-dout", ns.values, [fresh[0], fresh[1], ns.dout]),
            ("dv-repeated", ns.values, [fresh[0], fresh[0], fresh[2]]),
            ("dv-overlaps-another", ns.values, [head, tail, fresh[2]]),
        ):
            with pytest.raises(ValueError, match="overlap"):
                bwd(ns.dout, values, ns.w, p, r, d, dv=given)
                pytest.fail(f"backward accepted {label}")
        # An ``out`` or a ``dv_j`` that shares bytes with ``w``, ``p``, ``r`` or ``d`` (FP32 views of one BF16 buffer).
        buf = torch.zeros(T * HIDDEN, dtype=torch.bfloat16, device=device)
        shared = buf.view(T, HIDDEN)
        w_alias = buf.view(torch.float32)[:HIDDEN]
        state_alias = buf.view(torch.float32)[: T * n].view(T, n)
        with pytest.raises(ValueError, match="overlap"):
            fwd(ns.values, w_alias, out=shared)
            pytest.fail("forward accepted out-overlaps-w")
        for label, state in (
            ("dv-overlaps-w", (w_alias, p, r, d)),
            ("dv-overlaps-p", (ns.w, state_alias, r, d)),
            ("dv-overlaps-r", (ns.w, p, state_alias, d)),
            ("dv-overlaps-d", (ns.w, p, r, state_alias)),
        ):
            with pytest.raises(ValueError, match="overlap"):
                bwd(ns.dout, ns.values, *state, dv=[shared, fresh[1], fresh[2]])
                pytest.fail(f"backward accepted {label}")
    rows = torch.empty(n * T, HIDDEN, dtype=torch.bfloat16, device=device)
    got, _ = bwd(ns.dout, ns.values, ns.w, p, r, d, dv=list(rows.split(T)))
    for j in range(n):
        assert _same_bits(got[j], dv[j]), j
    assert _same_bits(fwd(ns.values, ns.w, out=rows[T : 2 * T])[0], out)


def test_an_expanded_w_next_to_a_caller_owned_output_is_accepted() -> None:
    """``w`` may have any layout.  An expanded ``w`` (stride 0) covers one FP32 element, so an ``out`` or a ``dv_j``
    that starts 16 bytes past it shares no byte with it: the call is accepted and gives the bits of a contiguous ``w``.
    An ``out`` or a ``dv_j`` that starts on that element overlaps ``w``: a ``ValueError``."""
    device = _device_or_skip()
    T, n = 4, 3
    ns = make_inputs(T, n, seed=2, device=device)
    fwd, bwd = api.cake_attn_res_nondet_train_forward, api.cake_attn_res_nondet_train_backward
    # One FP32 buffer: element 0 is w's single element; the bytes from 16 on hold a caller-owned BF16 [T, 7168].
    buf = torch.zeros(4 + T * HIDDEN // 2, dtype=torch.float32, device=device)
    buf[0] = 0.0625
    w = buf[:1].expand(HIDDEN)
    beside = buf[4:].view(torch.bfloat16).view(T, HIDDEN)
    on_w = buf[: T * HIDDEN // 2].view(torch.bfloat16).view(T, HIDDEN)
    assert w.stride() == (0,) and beside.data_ptr() == w.data_ptr() + 16
    out, p, r, d = fwd(ns.values, w.contiguous())
    got = fwd(ns.values, w, out=beside)[0]
    assert got.data_ptr() == beside.data_ptr()
    assert _same_bits(got, out)
    dv, _ = bwd(ns.dout, ns.values, w.contiguous(), p, r, d)
    fresh = [torch.empty_like(ns.dout) for _ in range(n)]
    got_dv, _ = bwd(ns.dout, ns.values, w, p, r, d, dv=[beside, fresh[1], fresh[2]])
    for j in range(n):
        assert _same_bits(got_dv[j], dv[j]), j
    with pytest.raises(ValueError, match="overlap"):
        fwd(ns.values, w, out=on_w)
        pytest.fail("forward accepted an out on w's element")
    with pytest.raises(ValueError, match="overlap"):
        bwd(ns.dout, ns.values, w, p, r, d, dv=[on_w, fresh[1], fresh[2]])
        pytest.fail("backward accepted a dv on w's element")


def test_a_base_off_a_16_byte_boundary_is_a_value_error() -> None:
    device = _device_or_skip()
    ns = make_inputs(4, 2, seed=2, device=device)
    flat = torch.empty(4 * HIDDEN + 64, dtype=torch.bfloat16, device=device)
    shifted = flat[1 : 1 + 4 * HIDDEN].view(4, HIDDEN)
    assert shifted.data_ptr() % 16
    with pytest.raises(ValueError, match="16-byte"):
        api.cake_attn_res_nondet_train_forward([ns.values[0], shifted], ns.w)


def test_a_device_outside_the_architectures_is_refused(monkeypatch) -> None:
    device = _device_or_skip()
    ns = make_inputs(4, 2, seed=2, device=device)
    device_arch = _backend().device_arch
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (11, 0))
    device_arch.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="sm_100a.*sm_103a.*sm_107a"):
            api.cake_attn_res_nondet_train_forward(ns.values, ns.w)
    finally:
        monkeypatch.undo()
        device_arch.cache_clear()


# ----------------------------------------------------------------------------------------------------------------
# On SM100 / SM103 / SM107: determinism, streams, graphs, checkpoint, memory


@pytest.mark.parametrize("n", (2, 5))
def test_the_backward_alerts_under_torch_deterministic_mode(n) -> None:
    """Under ``torch.use_deterministic_algorithms(True)`` the backward, explicit and through autograd, raises PyTorch's
    ``RuntimeError`` (``... does not have a deterministic implementation ...``); with ``warn_only=True`` it warns (a
    ``UserWarning``) and runs: ``out`` and the value gradients are the bits of a call outside the mode, and ``dw`` is
    a finite FP32 ``[7168]``.  The forward never alerts or warns.  Both backwards alert: the rows path of 2 values
    (``bwd_n2`` and ``dw_reduce``) and the atomic path of 5."""
    device = _device_or_skip()
    ns = make_inputs(1031, n, seed=19, device=device, data="zero_rows")
    first = _autograd(ns)
    fwd, bwd = api.cake_attn_res_nondet_train_forward, api.cake_attn_res_nondet_train_backward
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with _torch_deterministic(warn_only=False):
            state = fwd(ns.values, ns.w)
            out = api.cake_attn_res_nondet(*_leaves(ns))
            with pytest.raises(RuntimeError, match=ALERT):
                bwd(ns.dout, ns.values, ns.w, *state[1:])
            with pytest.raises(RuntimeError, match=ALERT):
                out.backward(ns.dout)
        values, w = _leaves(ns)
        with _torch_deterministic(warn_only=True):
            state = fwd(ns.values, ns.w)
            out = api.cake_attn_res_nondet(values, w)
            with pytest.warns(UserWarning, match=ALERT):
                dv, dw = bwd(ns.dout, ns.values, ns.w, *state[1:])
            with pytest.warns(UserWarning, match=ALERT):
                out.backward(ns.dout)
    explicit = {"out": state[0], **{f"dv{j}": g for j, g in enumerate(dv)}}
    autograd = {"out": out.detach(), **{f"dv{j}": v.grad for j, v in enumerate(values)}}
    for name in ("out", *(f"dv{j}" for j in range(n))):
        assert _same_bits(first[name], explicit[name]), name
        assert _same_bits(first[name], autograd[name]), name
    for t in (dw, w.grad):
        assert t.dtype == torch.float32 and tuple(t.shape) == (HIDDEN,) and torch.isfinite(t).all()


def test_runs_on_the_current_stream_without_synchronizing() -> None:
    """On a side stream, behind a long sleep kernel that precedes the write of ``dout`` (NaN until then): the forward
    and the backward return while the sleep still runs, and the gradients are finite."""
    device = _device_or_skip()
    ns = make_inputs(129, 9, seed=31, device=device)
    dout = torch.full_like(ns.dout, math.nan)
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    fwd, bwd = api.cake_attn_res_nondet_train_forward, api.cake_attn_res_nondet_train_backward
    with torch.cuda.stream(side):
        state = fwd(ns.values, ns.w)
        bwd(ns.dout, ns.values, ns.w, *state[1:])
    side.synchronize()
    with torch.cuda.stream(side):
        torch.cuda._sleep(SLEEP_CYCLES)
        dout.copy_(ns.dout)
        state = fwd(ns.values, ns.w)
        dv, dw = bwd(dout, ns.values, ns.w, *state[1:])
        pending = not side.query()
    side.synchronize()
    assert pending, "the call synchronized: the sleep kernel queued before it had finished"
    for t in (*state, *dv, dw):
        assert torch.isfinite(t.float()).all()


@pytest.mark.parametrize("n", (2, 5))
@pytest.mark.parametrize("T", (1, 129, 4097))
def test_a_call_captured_in_a_cuda_graph_replays(T, n) -> None:
    """The forward and the backward captured in one CUDA graph: after the outputs are filled with NaN, the replay
    writes every element; ``out``, the state and the value gradients equal the eager call's bits, and so does ``dw``
    at 2 values (the rows path: ``bwd_n2``, its workspace and ``dw_reduce``, in one fixed order)."""
    device = _device_or_skip()
    ns = make_inputs(T, n, seed=37, device=device, data="peaked")
    fwd, bwd = api.cake_attn_res_nondet_train_forward, api.cake_attn_res_nondet_train_backward
    eager_state = fwd(ns.values, ns.w)
    eager_dv, eager_dw = bwd(ns.dout, ns.values, ns.w, *eager_state[1:])
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        state = fwd(ns.values, ns.w)
        bwd(ns.dout, ns.values, ns.w, *state[1:])
    torch.cuda.current_stream(device).wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state = fwd(ns.values, ns.w)
        dv, dw = bwd(ns.dout, ns.values, ns.w, *state[1:])
    for t in (*state, *dv, dw):
        t.fill_(math.nan)
    graph.replay()
    torch.cuda.synchronize(device)
    for a, b in zip(state, eager_state, strict=True):
        assert _same_bits(a, b)
    for a, b in zip(dv, eager_dv, strict=True):
        assert _same_bits(a, b)
    assert torch.isfinite(dw).all()
    if n == 2:
        assert _same_bits(dw, eager_dw)


def test_checkpoint_gives_the_plain_output_and_value_gradients() -> None:
    """Under ``torch.utils.checkpoint(use_reentrant=False)`` the output and the value gradients are plain autograd's
    bits; ``dw`` is finite (it promises no bits)."""
    device = _device_or_skip()
    ns = make_inputs(1031, 9, seed=41, device=device, data="zero_rows", weights="normproj")
    plain = _autograd(ns)
    ckpt = _autograd(ns, checkpoint=True)
    for name in ("out", *(f"dv{j}" for j in range(9))):
        assert _same_bits(plain[name], ckpt[name]), name
    assert torch.isfinite(ckpt["dw"]).all()


@pytest.mark.parametrize("n", (2, 5, 9))
def test_retained_state_and_workspace_are_reported(n, record_property) -> None:
    """The memory one training step keeps and allocates beside its operands at ``T = 16380``.  The autograd node
    saves the inputs by reference and one new FP32 ``[3, T, n]`` buffer (``p``, ``r``, ``d``):
    :func:`cake_attn_res_nondet_train_retained_bytes` bytes.  The allocator's view agrees: after the forward the
    memory beyond ``out`` is that state, and the backward's peak beyond its gradients is at most the workspace
    (:func:`cake_attn_res_nondet_train_workspace_bytes`), both up to the caching allocator's rounding (blocks of at
    least 10 MiB end on 2 MiB boundaries)."""
    device = _device_or_skip()
    T = 16380
    ns = make_inputs(T, n, seed=43, device=device)
    values = [v.detach().clone().requires_grad_(True) for v in ns.values]
    w = ns.w.detach().clone().requires_grad_(True)
    api.cake_attn_res_nondet(values, w).backward(ns.dout)  # loads, warms the allocator
    for leaf in (*values, w):
        leaf.grad = None
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    out = api.cake_attn_res_nondet(values, w)
    torch.cuda.synchronize(device)
    retained = torch.cuda.memory_allocated(device) - base - out.untyped_storage().nbytes()
    inputs = {t.untyped_storage().data_ptr() for t in (*values, w)}
    saved = out.grad_fn.saved_tensors
    new = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in saved}
    new = {ptr: size for ptr, size in new.items() if ptr not in inputs}
    assert len(saved) == n + 4 and inputs <= {t.untyped_storage().data_ptr() for t in saved}
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    out.backward(ns.dout)
    torch.cuda.synchronize(device)
    grads = sum(t.grad.untyped_storage().nbytes() for t in (*values, w))
    peak = torch.cuda.max_memory_allocated(device) - before - grads
    want = api.cake_attn_res_nondet_train_retained_bytes(T, n)
    workspace = api.cake_attn_res_nondet_train_workspace_bytes(T, n, device)
    record_property("retained_bytes_saved", sum(new.values()))
    record_property("retained_bytes_allocator", retained)
    record_property("retained_bytes_reported", want)
    record_property("backward_peak_beyond_grads_bytes", peak)
    record_property("workspace_bytes", workspace)
    print(
        f"T={T} n={n} retained saved={sum(new.values())} allocator={retained} reported={want} "
        f"backward_peak_beyond_grads={peak} workspace={workspace}"
    )
    assert list(new.values()) == [want], new
    slack = 2 * 2**20
    assert want <= retained <= want + slack, (retained, want)
    assert peak <= workspace + (n + 2) * slack, (peak, workspace)


def test_operands_on_another_device(record_property) -> None:
    """With two devices: operands on the device that is not current give results there that meet the tier;
    operands on two devices are a ``ValueError``."""
    _device_or_skip()
    if torch.cuda.device_count() < 2:
        pytest.skip("one CUDA device")
    other = torch.device("cuda:1")
    if torch.cuda.get_device_capability(1) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("the second device is not a target")
    _build_libraries(1)

    def run(ns):
        got = _autograd(ns)
        for t in got.values():
            assert t.device == other
        return got

    def make(seed):
        return make_inputs(16, 3, seed=seed, device=other)

    _record_failures(*judge_draws(run, make, seed=47), record_property)
    ns = make_inputs(4, 2, seed=1, device=other)
    with pytest.raises(ValueError, match="device"):
        api.cake_attn_res_nondet_train_forward([ns.values[0], ns.values[1].to("cuda:0")], ns.w)
