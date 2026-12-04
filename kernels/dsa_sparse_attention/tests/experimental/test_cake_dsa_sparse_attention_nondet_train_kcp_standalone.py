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

The non-deterministic context-parallel (KCP) DSA sparse-attention backend package vendored (its README "Vendoring"):
the package and its single-rank sibling ``cake_dsa_sparse_attention_nondet_train`` are copied in two layouts -- both as
top-level packages, and as siblings under the namespace parent ``vendored_x`` -- and imported in a subprocess where
the installed ``cake_pplx`` cannot be imported.  The package's lazy names resolve, ``_single_rank`` names the copy of
the sibling, and the single-rank module the engine runs (``_ops`` of a context without test operations) is the copy's
``cake_backend``.  No relative import of the package leaves it.  No device is needed; nothing is built or launched.
CPU only.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip(
    "tvm_ffi"
)  # the single-rank cake_backend imports it at module level

pytestmark = pytest.mark.cpu_only

MODE = "nondet"
PACKAGE = f"cake_dsa_sparse_attention_{MODE}_train_kcp"
SINGLE_RANK = f"cake_dsa_sparse_attention_{MODE}_train"
CONTEXT = f"CakeDSASparseAttention{MODE.capitalize()}KcpContext"


def _cake_root() -> Path:
    """``cake_pplx/_backends`` of the package under test, found without importing it (``find_spec`` imports only the
    namespace parents ``cake_pplx`` and ``cake_pplx._backends``)."""
    spec = importlib.util.find_spec(f"cake_pplx._backends.{PACKAGE}")
    assert spec is not None and spec.submodule_search_locations
    return Path(next(iter(spec.submodule_search_locations))).parent


# Runs in the subprocess: blocks the installed ``cake_pplx``, imports the copy of the package, resolves a lazy name and
# the single-rank module the engine runs, and prints where every module came from.
_PROBE = """
import importlib, json, sys
sys.modules["cake_pplx"] = None
root, package, context = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root)
pkg = importlib.import_module(package)
assert f"{package}.cake_kcp" not in sys.modules, "importing the package imported its engine"
engine = importlib.import_module(f"{package}.cake_kcp")
assert getattr(pkg, context) is getattr(engine, context)
single_rank = importlib.import_module(f"{package}._single_rank")
ctx = getattr(engine, context).__new__(getattr(engine, context))
ctx._ops = None
backend = engine._ops(ctx)
print(json.dumps({
    "name": single_rank.NAME,
    "package": pkg.__file__,
    "engine": engine.__file__,
    "backend": backend.__file__,
    "forward": callable(getattr(backend, "forward", None)),
    "backward": callable(getattr(backend, "backward", None)),
}))
"""


@pytest.mark.parametrize("parent", ["", "vendored_x"], ids=["top_level", "siblings"])
def test_vendored_package_runs_the_copy_of_its_sibling(
    tmp_path: Path, parent: str
) -> None:
    cake = _cake_root()
    where = tmp_path / parent if parent else tmp_path
    where.mkdir(
        parents=True, exist_ok=True
    )  # no __init__.py: vendored_x is a namespace package
    for directory in (PACKAGE, SINGLE_RANK):
        shutil.copytree(
            cake / directory,
            where / directory,
            ignore=shutil.ignore_patterns("__pycache__", "aot", "csrc"),
        )
    package = f"{parent}.{PACKAGE}" if parent else PACKAGE
    run = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path), package, CONTEXT],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["name"] == (f"{parent}.{SINGLE_RANK}" if parent else SINGLE_RANK)
    ours, theirs = (where / PACKAGE).resolve(), (where / SINGLE_RANK).resolve()
    assert Path(out["package"]).resolve() == ours / "__init__.py"
    assert Path(out["engine"]).resolve() == ours / "cake_kcp.py"
    assert Path(out["backend"]).resolve() == theirs / "cake_backend.py"
    assert out["forward"] and out["backward"]


def test_package_has_no_import_above_its_parent() -> None:
    """No module of the package imports with a relative level of two or more (``from ..x import``): the single-rank
    sibling is reached through ``_single_rank`` only, so the package does not depend on where its parent lives."""
    package = _cake_root() / PACKAGE
    files = sorted(package.rglob("*.py"))
    assert package / "_single_rank.py" in files
    found = [
        f"{path.relative_to(package)}:{node.lineno}"
        for path in files
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and node.level >= 2
    ]
    assert found == []
