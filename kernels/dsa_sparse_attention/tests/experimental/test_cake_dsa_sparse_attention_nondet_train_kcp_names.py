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

Names of the non-deterministic context-parallel (KCP) DSA sparse-attention training package.

The entry points live in ``cake_pplx.cake_dsa_sparse_attention_nondet_train_kcp`` and the engine in the backend
package ``cake_pplx._backends.cake_dsa_sparse_attention_nondet_train_kcp`` (module ``cake_kcp``).  The shared check
(``tests/cake/test_helpers/cake_mode_names.py``) covers the facade: every public name states the mode ``nondet`` right
after the op, no entry (and no constructor or ``forward`` / ``backward`` of a public type) takes a ``deterministic``
keyword, and the facade, the ``cake_pplx`` namespace, the backend package and ``cake_kcp`` bind each object under one
name only (the backend function each facade entry calls included).  The same mode-word and keyword checks run on the
package and on ``cake_kcp``.  Importing the facade imports no backend module and no ``torch.distributed`` module that
``import torch`` does not import itself; the first access of a public type imports ``cake_kcp``.  CPU only.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from tests.cake.test_helpers.cake_mode_names import (
    assert_cake_mode_module,
    assert_mode_names,
    assert_no_deterministic_keyword,
)

pytestmark = pytest.mark.cpu_only

MODE = "nondet"
FACADE = f"cake_pplx.cake_dsa_sparse_attention_{MODE}_train_kcp"
PACKAGE = f"cake_pplx._backends.cake_dsa_sparse_attention_{MODE}_train_kcp"
BACKEND = f"{PACKAGE}.cake_kcp"
FAMILY_ROOT = Path(__file__).resolve().parents[2]
#: The facade's functions; each forwards to the backend function of the same name.
ENTRIES = (
    f"cake_dsa_sparse_attention_{MODE}_kcp",
    *(
        f"cake_dsa_sparse_attention_{MODE}_train_kcp_{suffix}"
        for suffix in (
            "backward_finish",
            "backward_start",
            "build_context",
            "comm_bytes",
            "forward",
            "gather_start",
            "local_positions",
            "start",
            "workspace_bytes",
        )
    ),
)
TYPES = tuple(
    f"CakeDSASparseAttention{MODE.capitalize()}Kcp{role}"
    for role in ("Context", "Function", "Handle", "Pending", "Saved", "StartFunction")
)


def test_facade_exports_its_entries_and_types() -> None:
    facade = importlib.import_module(FACADE)
    assert sorted(facade.__all__) == sorted(ENTRIES + TYPES)
    package = importlib.import_module(PACKAGE)
    assert sorted(package.__all__) == sorted(ENTRIES + TYPES)


def test_facade_follows_the_cake_mode_names() -> None:
    import cake_pplx

    facade = importlib.import_module(FACADE)
    backend = importlib.import_module(BACKEND)
    assert_cake_mode_module(
        facade,
        MODE,
        namespaces=[cake_pplx, importlib.import_module(PACKAGE), backend],
        forwards=[(name, getattr(backend, name)) for name in ENTRIES],
    )


def test_package_and_engine_state_the_mode_and_take_no_deterministic_keyword() -> None:
    package = importlib.import_module(PACKAGE)
    assert_mode_names(package, MODE)
    assert_no_deterministic_keyword(package)
    backend = importlib.import_module(BACKEND)
    assert_mode_names(backend, MODE, stem=False)
    assert_no_deterministic_keyword(backend)


@pytest.mark.parametrize("name", TYPES)
def test_types_resolve_to_the_backend_classes(name: str) -> None:
    facade = importlib.import_module(FACADE)
    assert getattr(facade, name) is getattr(importlib.import_module(BACKEND), name)
    assert getattr(importlib.import_module(PACKAGE), name) is getattr(facade, name)
    assert name in dir(facade)


def test_importing_the_facade_imports_no_backend_and_no_distributed() -> None:
    """In a fresh interpreter: after ``import torch``, importing the facade adds no ``cake_pplx._backends`` module and
    no ``torch.distributed`` module; the first access of a public type imports the engine."""
    code = f"""
import sys
import torch
before = set(sys.modules)
import {FACADE} as facade
added = set(sys.modules) - before
bad = sorted(m for m in added if m.startswith("cake_pplx._backends") or m.startswith("torch.distributed"))
assert not bad, bad
facade.{TYPES[0]}
assert {BACKEND!r} in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=FAMILY_ROOT,
    )
    assert result.returncode == 0, result.stderr[-4000:]
