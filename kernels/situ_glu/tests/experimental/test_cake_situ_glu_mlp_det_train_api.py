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

API surface, validation, error-contract and determinism checks for
``cake_pplx.cake_situ_glu_mlp_det_train``.
"""

from __future__ import annotations

import ast
import inspect
import warnings
from pathlib import Path

import pytest
import torch

import cake_pplx._backends.cake_situ_glu_mlp_det_train as backend
import cake_pplx.cake_situ_glu_mlp_det_train as facade
from cake_pplx.cake_situ_glu_mlp_det_train import (
    cake_situ_glu_mlp_det_train_down_dgrad,
    cake_situ_glu_mlp_det_train_gate_up_forward,
    is_cake_situ_glu_mlp_det_train_supported,
)

ENTRY_NAMES = (
    "cake_situ_glu_mlp_det_train_down_dgrad",
    "cake_situ_glu_mlp_det_train_gate_up_forward",
    "is_cake_situ_glu_mlp_det_train_supported",
)
NAMESPACES = {"facade": facade, "backend": backend}
requires_device = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_cake_situ_glu_mlp_det_train_supported(torch.device("cuda")),
    reason="Cake SiTU-GLU MLP training needs an SM100 / SM103 / SM107 GPU",
)


@pytest.mark.cpu_only
@pytest.mark.parametrize("name", ENTRY_NAMES)
def test_facade_signatures_match_backend(name: str) -> None:
    assert inspect.signature(getattr(facade, name), eval_str=True) == inspect.signature(
        getattr(backend, name), eval_str=True
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("namespace", sorted(NAMESPACES))
@pytest.mark.parametrize("name", ENTRY_NAMES)
def test_no_deterministic_keyword(namespace: str, name: str) -> None:
    entry = getattr(NAMESPACES[namespace], name)
    sig = inspect.signature(entry)
    assert "deterministic" not in sig.parameters
    assert all(p.kind is not p.VAR_KEYWORD for p in sig.parameters.values())
    with pytest.raises(TypeError):
        sig.bind_partial(deterministic=False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", [True, False, None])
def test_deterministic_kw_raises_type_error(mode) -> None:
    x = torch.zeros(4, 256, dtype=torch.bfloat16)
    with pytest.raises(TypeError):
        cake_situ_glu_mlp_det_train_down_dgrad(x, x, x, deterministic=mode)
    with pytest.raises(TypeError):
        cake_situ_glu_mlp_det_train_gate_up_forward(x, x, deterministic=mode)
    with pytest.raises(TypeError):
        is_cake_situ_glu_mlp_det_train_supported(torch.device("cpu"), deterministic=mode)


@pytest.mark.cpu_only
def test_facade_and_backend_read_no_env_vars() -> None:
    for mod in (facade, backend):
        tree = ast.parse(Path(mod.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("environ", "getenv"), (mod.__name__, node.attr)


@pytest.mark.cpu_only
def test_cpu_tensors_raise_runtime_error_including_t0() -> None:
    for T in (0, 4):
        gy = torch.zeros(T, 64, dtype=torch.bfloat16)
        wd = torch.zeros(64, 256, dtype=torch.bfloat16)
        gu = torch.zeros(T, 512, dtype=torch.bfloat16)
        wgu = torch.zeros(512, 64, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError):
            cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu)
        with pytest.raises(RuntimeError):
            cake_situ_glu_mlp_det_train_gate_up_forward(gy, wgu)


@requires_device
def test_facade_and_backend_agree_and_deterministic_algorithms_clean() -> None:
    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(32, 128, device="cuda", generator=g, dtype=torch.bfloat16)
    wgu = torch.randn(512, 128, device="cuda", generator=g, dtype=torch.bfloat16)
    gy = torch.randn(32, 128, device="cuda", generator=g, dtype=torch.bfloat16)
    wd = torch.randn(128, 256, device="cuda", generator=g, dtype=torch.bfloat16)
    gu = torch.randn(32, 512, device="cuda", generator=g, dtype=torch.bfloat16)

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            hf1, gu1 = facade.cake_situ_glu_mlp_det_train_gate_up_forward(x, wgu, store_gate_up=True)
            hf2, gu2 = backend.cake_situ_glu_mlp_det_train_gate_up_forward(x, wgu, store_gate_up=True)
            h1, dg1, du1 = facade.cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, store_h=True)
            h2, dg2, du2 = backend.cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, store_h=True)
        assert not caught
        assert gu1 is not None and gu2 is not None
        assert torch.equal(hf1.view(torch.int16), hf2.view(torch.int16))
        assert torch.equal(gu1.view(torch.int16), gu2.view(torch.int16))
        assert du1 is None and du2 is None
        assert torch.equal(h1.view(torch.int16), h2.view(torch.int16))
        assert torch.equal(dg1.view(torch.int16), dg2.view(torch.int16))
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
