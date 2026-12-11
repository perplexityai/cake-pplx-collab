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

Names of the Cake SiTU-GLU MLP fused training module (``cake_situ_glu_mlp_det_train``).
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

import cake_pplx
import cake_pplx._backends
import cake_pplx._backends.cake_situ_glu_mlp_det_train as backend
import cake_pplx.cake_situ_glu_mlp_det_train as facade
from tests.cake.test_helpers.cake_mode_names import assert_cake_mode_module, assert_mode_names

pytestmark = pytest.mark.cpu_only

MODULE = "cake_situ_glu_mlp_det_train"
FACADE = f"cake_pplx.{MODULE}"
BACKEND = f"cake_pplx._backends.{MODULE}"
FACADE_FUNCTIONS = {
    f"{MODULE}_down_dgrad",
    f"{MODULE}_gate_up_forward",
    f"is_{MODULE}_supported",
}
CONSTANTS = {"ARCHES", "WIDTH_MULTIPLE", "SUPPORTED_COMPUTE_CAPABILITIES"}
PUBLIC = FACADE_FUNCTIONS | CONSTANTS
NAMESPACES = {"facade": facade, "backend": backend}
NO_NONDET_MODULES = (
    "cake_pplx.cake_situ_glu_mlp_nondet_train",
    "cake_pplx._backends.cake_situ_glu_mlp_nondet_train",
)
FAMILY = re.compile(r"situ_glu_mlp|SiTUGLUMlp|SituGluMlp")


def test_all_is_the_mode_names_and_the_constants() -> None:
    for kind, module in NAMESPACES.items():
        assert set(module.__all__) == PUBLIC, kind
        assert len(module.__all__) == len(PUBLIC), kind
        for name in module.__all__:
            assert hasattr(module, name), (kind, name)


def test_shared_mode_name_checks() -> None:
    assert_cake_mode_module(
        facade,
        namespaces=[cake_pplx, cake_pplx._backends, backend],
        forwards=[(name, getattr(backend, name)) for name in sorted(FACADE_FUNCTIONS)],
    )
    assert_cake_mode_module(backend, namespaces=[cake_pplx, cake_pplx._backends])
    assert_mode_names(backend, names=sorted(PUBLIC - CONSTANTS))


@pytest.mark.parametrize("name", NO_NONDET_MODULES)
def test_there_is_no_nondeterministic_module(name: str) -> None:
    assert importlib.util.find_spec(name) is None, name
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(name)


def test_no_name_shim() -> None:
    assert "__getattr__" not in vars(backend)
    assert set(facade._BACKEND_OBJECTS) == CONSTANTS
    for name in facade._BACKEND_OBJECTS:
        assert facade.__getattr__(name) is getattr(backend, name), name
    for name in ("deterministic", "cake_situ_glu_mlp_nondet", "down_dgrad", "_entry"):
        with pytest.raises(AttributeError):
            facade.__getattr__(name)


def test_facade_objects() -> None:
    for name in FACADE_FUNCTIONS:
        obj = getattr(facade, name)
        assert obj.__name__ == name, name
        assert obj is not getattr(backend, name), name
    for name in CONSTANTS:
        assert getattr(facade, name) is getattr(backend, name), name


def test_modules_sit_at_their_places() -> None:
    root = Path(facade.__file__).parent
    assert root.name == "cake_pplx"
    assert not (root / "__init__.py").exists()
    assert not (root / "_backends" / "__init__.py").exists()
    package = root / "_backends" / MODULE
    assert Path(backend.__file__) == package / "__init__.py"
    files = {p.name for p in package.iterdir() if p.name != "__pycache__"}
    assert {"__init__.py", "README.md", "cake_jit.py", "_cake_pplx_jit.py", "csrc"} <= files
    loaded = importlib.import_module(f"{BACKEND}.cake_jit")
    assert loaded.MODULES and all(
        re.fullmatch(r"cake_situ_glu_mlp_det_train_[0-9a-f]{20}", record["library"])
        for record in loaded.MODULES.values()
    )


def test_top_level_binds_only_mode_names() -> None:
    public = {name for name in vars(cake_pplx) if not name.startswith("_")}
    assert {name for name in public if FAMILY.search(name)} == {MODULE}
    assert getattr(cake_pplx, MODULE) is facade
    for name in FACADE_FUNCTIONS:
        assert not hasattr(cake_pplx, name), name
    assert {name for name in vars(cake_pplx._backends) if FAMILY.search(name)} == {MODULE}
    assert getattr(cake_pplx._backends, MODULE) is backend


FRESH = (
    "import re, sys, cake_pplx\n"
    f"pat = re.compile({FAMILY.pattern!r})\n"
    "assert [n for n in vars(cake_pplx) if pat.search(n)] == []\n"
    f"assert [m for m in sys.modules if m.startswith({FACADE!r}) or m.startswith({BACKEND!r})] == []\n"
    f"import {FACADE} as facade\n"
    f"assert [m for m in sys.modules if m.startswith({BACKEND!r})] == []\n"
    "facade.ARCHES\n"
    f"assert {BACKEND!r} in sys.modules\n"
)


def test_import_forms_in_a_fresh_interpreter() -> None:
    r = subprocess.run(
        [sys.executable, "-c", FRESH],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    assert r.returncode == 0, (r.stdout, r.stderr)
