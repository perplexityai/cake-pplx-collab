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

Names of the non-deterministic context-parallel (KCP) dense multi-head attention module
``cake_pplx.cake_fmha_nondet_train_kcp`` and its package ``cake_pplx._backends.cake_fmha_nondet_train_kcp``.

The shared check (``tests.cake.test_helpers.cake_mode_names.assert_cake_mode_module``) covers the facade: every public
name states the mode (``nondet``) right after the op, no entry takes a ``deterministic`` keyword, and the facade, the
``cake_pplx`` namespace, the package and its modules ``cake_kcp`` / ``cake_kcp_plan`` bind each object under one name
only (the backend object each facade entry calls included).  The module is new, so it has no earlier names to refuse.
The same mode-word and keyword checks run on the package.  In a fresh interpreter, importing the facade imports
neither the package nor the single-rank package nor any ``torch.distributed`` module that ``import torch`` alone does
not import, and importing the package imports neither its modules nor the single-rank package; no deterministic KCP
module exists.  What the entries do is ``test_cake_fmha_nondet_train_kcp_api.py``'s.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

import cake_pplx
import cake_pplx.cake_fmha_nondet_train_kcp as kcp_api
from tests.cake.test_helpers.cake_mode_names import (
    assert_cake_mode_module,
    assert_mode_names,
    assert_no_deterministic_keyword,
)

pytestmark = pytest.mark.cpu_only

FACADE = "cake_pplx.cake_fmha_nondet_train_kcp"
PACKAGE = "cake_pplx._backends.cake_fmha_nondet_train_kcp"
SINGLE_RANK = "cake_pplx._backends.cake_fmha_nondet_train"
REPO_ROOT = Path(__file__).resolve().parents[2]

# the package module each facade entry forwards to (the same name)
ENTRY_BACKEND = {
    "cake_fmha_nondet_train_kcp_build_context": "cake_kcp_plan",
    "cake_fmha_nondet_train_kcp_local_positions": "cake_kcp_plan",
    "cake_fmha_nondet_train_kcp_pieces": "cake_kcp_plan",
    "cake_fmha_nondet_train_kcp_workspace_bytes": "cake_kcp_plan",
    "cake_fmha_nondet_train_kcp_comm_bytes": "cake_kcp_plan",
    "cake_fmha_nondet_train_kcp_start": "cake_kcp",
    "cake_fmha_nondet_kcp": "cake_kcp",
    "cake_fmha_nondet_train_kcp_gather_start": "cake_kcp",
    "cake_fmha_nondet_train_kcp_forward": "cake_kcp",
    "cake_fmha_nondet_train_kcp_backward_start": "cake_kcp",
    "cake_fmha_nondet_train_kcp_backward_finish": "cake_kcp",
    "cake_fmha_nondet_train_kcp_torch_cudnn_forward": "cake_kcp",
}
# the types the facade resolves on first access, and the module that defines each
TYPES = {
    "CakeFMHANondetKcpContext": "cake_kcp_plan",
    "CakeFMHANondetKcpHandle": "cake_kcp",
    "CakeFMHANondetKcpPending": "cake_kcp",
    "CakeFMHANondetKcpSaved": "cake_kcp",
}
# the deterministic KCP module and package: not on this branch
NO_DET_MODULES = ("cake_pplx.cake_fmha_det_train_kcp", "cake_pplx._backends.cake_fmha_det_train_kcp")


def _backend(module: str):
    return importlib.import_module(f"{PACKAGE}.{module}")


def _fresh(code: str):
    """``code`` run in a fresh interpreter from the family root; returns the JSON it prints last."""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, timeout=600, check=False
    )
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_facade_follows_the_cake_mode_names() -> None:
    # the shared check: the mode word, no ``deterministic`` keyword, each object bound under its facade name only (the
    # facade, the cake_pplx namespace, the package and the modules it serves its names from, including the backend
    # object each entry calls); a new module has no old names
    assert_cake_mode_module(
        kcp_api,
        "nondet",
        namespaces=[cake_pplx, importlib.import_module(PACKAGE), _backend("cake_kcp"), _backend("cake_kcp_plan")],
        forwards=[(name, getattr(_backend(module), name)) for name, module in ENTRY_BACKEND.items()],
        cwd=REPO_ROOT,
    )


def test_facade_exports_its_entries_and_types() -> None:
    """``__all__`` is the entries and the lazy types; each entry is defined in the facade under its name and is a
    stable API (no experimental marker); each type resolves to the package class of the same name."""
    assert sorted(kcp_api.__all__) == sorted([*ENTRY_BACKEND, *TYPES])
    for name in ENTRY_BACKEND:
        fn = getattr(kcp_api, name)
        assert fn.__name__ == name and fn.__module__ == FACADE, name
        assert not getattr(fn, "is_experimental", False), name
    assert dict(kcp_api._LAZY_TYPES) == TYPES
    for name, module in TYPES.items():
        cls = getattr(kcp_api, name)
        assert cls is getattr(_backend(module), name)
        assert cls.__name__ == cls.__qualname__ == name
    with pytest.raises(AttributeError):
        _ = kcp_api.CakeFMHADetKcpContext  # type: ignore[attr-defined]


def test_package_states_the_mode_and_takes_no_deterministic_keyword() -> None:
    package = importlib.import_module(PACKAGE)
    assert_mode_names(package, "nondet")
    assert_no_deterministic_keyword(package)
    for name in package.__all__:
        assert getattr(package, name) is getattr(_backend(package._SUBMODULE_OF[name]), name), name
        assert "_det_" not in name and "Det" not in name.replace("Nondet", ""), name


@pytest.mark.parametrize("name", NO_DET_MODULES)
def test_there_is_no_deterministic_kcp_module(name: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(name)


def test_importing_the_facade_imports_no_engine() -> None:
    """In a fresh interpreter: the facade imports neither the package's modules nor the single-rank package, and no
    ``torch.distributed`` module beyond those ``import torch`` itself imports; the package alone imports neither."""
    code = (
        "import json, sys\n"
        "import torch\n"
        "def under(*roots):\n"
        "    return sorted(m for m in sys.modules if any(m == r or m.startswith(r + '.') for r in roots))\n"
        "base = set(under('torch.distributed'))\n"
        f"import {FACADE}\n"
        f"facade = under('{PACKAGE}', '{SINGLE_RANK}')\n"
        "extra = sorted(set(under('torch.distributed')) - base)\n"
        f"import {PACKAGE}\n"
        f"package = [m for m in under('{PACKAGE}', '{SINGLE_RANK}') if m != '{PACKAGE}']\n"
        "print(json.dumps(dict(facade=facade, extra=extra, package=package)))\n"
    )
    assert _fresh(code) == {"facade": [], "extra": [], "package": []}
