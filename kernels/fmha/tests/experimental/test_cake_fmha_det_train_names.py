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

Names of the deterministic dense multi-head attention backward module ``cake_pplx.cake_fmha_det_train``.

The public names are the facade's ``__all__`` and the backend object it forwards to
(``cake_pplx._backends.cake_fmha_det_train``): each carries the mode (``det``) as a token right after the op, and no
entry point takes a ``deterministic`` keyword.  The rules shared by every family are checked with
``tests.cake.test_helpers.cake_mode_names``; the checks here are this family's own.  The package raises no
deterministic-algorithms alert.  Build identities (program and library stems ``cake_fmha_det_train_<hex>``, kernel
symbols, csrc file names) keep their names; the accumulator postprocess, one-launch and one-key-block records carry the
hex digits of the non-deterministic package's programs, and both packages route to the one-key-block record by the same
rule.  The package serves capabilities (10, 0), (10, 3) and (10, 7) only.
"""

import importlib
import inspect
import json
import re
from pathlib import Path

import pytest
import torch

import cake_pplx
import cake_pplx._backends
import cake_pplx.cake_fmha_det_train as public
from tests.cake.test_helpers.cake_mode_names import (
    assert_mode_names,
    assert_no_deterministic_keyword,
    assert_same_object_same_name,
)

pytestmark = pytest.mark.cpu_only

BACKEND = "cake_pplx._backends.cake_fmha_det_train"
NONDET_BACKEND = "cake_pplx._backends.cake_fmha_nondet_train"
ENTRY = "cake_fmha_det_train_backward"
ENTRIES = (ENTRY,)
# The backend objects the facade forwards to (``cake_backend``, also exported by the package).
FORWARDED = ENTRIES
# Internal helpers of the backend (the stage launchers and the device helpers): not package attributes.
INTERNAL = (
    "launch_bwd_pre",
    "launch_bwd_main",
    "launch_bwd_post",
    "launch_bwd_fused",
    "launch_bwd_main_direct",
    "device_arch",
    "device_sms",
    "arch_for_capability",
    "library_name",
    "turn_words",
)
ARCHES = ("sm_100a", "sm_103a", "sm_107a")
ARCH_BY_CAPABILITY = {(10, 0): "sm_100a", (10, 3): "sm_103a", (10, 7): "sm_107a"}
# The records shipped as the non-deterministic package's programs (one fixed order already).
VERBATIM = (
    "bwd_main_hd64_direct",
    "bwd_post",
    "bwd_post_hd64",
    "bwd_post_pair",
    "bwd_fused",
    "bwd_fused_hd64",
    "bwd_fused_causal",
    "bwd_fused_hd64_causal",
    "bwd_fused_lpt",
    "bwd_fused_hd64_k3v2_lpt",
    "bwd_fused_causal_lpt",
    "bwd_fused_hd64_causal_lpt",
)


def _backend(module_name=None):
    return importlib.import_module(BACKEND if module_name is None else f"{BACKEND}.{module_name}")


def test_facade_all_is_the_entry():
    """The facade's ``__all__`` is exactly its one entry, a stable API (no experimental marking) named after the
    module; the backend package exports the same object."""
    assert list(public.__all__) == list(ENTRIES)
    fn = getattr(public, ENTRY)
    assert getattr(fn, "is_experimental", False) is False
    assert fn.__name__ == ENTRY
    assert getattr(_backend(), ENTRY) is getattr(_backend("cake_backend"), ENTRY)


def test_the_shared_mode_rules_hold():
    """The rules shared by every family (``tests.cake.test_helpers.cake_mode_names``): the facade's public names carry
    ``det`` after the op, no entry point takes ``deterministic``, and the ``cake_pplx`` namespaces, the backend
    package and ``cake_backend`` bind the facade's entry and the backend object it calls only under the facade's
    name."""
    package, backend = _backend(), _backend("cake_backend")
    assert_mode_names(public)
    assert_no_deterministic_keyword([getattr(public, name) for name in public.__all__])
    assert_same_object_same_name(
        public,
        (cake_pplx, cake_pplx._backends, package, backend),
        forwards=[(name, getattr(backend, name)) for name in FORWARDED],
    )


def test_public_names_carry_the_mode():
    """The backend object the facade forwards to carries ``det`` after the op (the shared rule, applied to the
    backend's names); every package ``__all__`` name is such an object or an ALL_CAPS constant, and the backend's
    internal helpers (the stage launchers, the device helpers) are not package attributes."""
    backend = _backend("cake_backend")
    package = _backend()
    assert_mode_names(package, names=FORWARDED)
    for name in FORWARDED:
        assert name in backend.__all__ and name in package.__all__, name
        assert getattr(package, name) is getattr(backend, name), name
    for name in package.__all__:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", name) or name in FORWARDED, name
    internal = [
        name for name in backend.__all__ if name not in FORWARDED and not re.fullmatch(r"[A-Z][A-Z0-9_]*", name)
    ]
    for name in INTERNAL:
        assert hasattr(backend, name), name
    for name in set(internal) | set(INTERNAL):
        assert not hasattr(package, name), name


def test_no_entry_takes_a_mode_keyword():
    """The facade entry and the backend function it calls accept no ``deterministic`` keyword (no such parameter, no
    ``**kwargs``); passing it to the facade is a ``TypeError`` from argument binding, before any work."""
    backend = _backend("cake_backend")
    fns = {f"facade.{ENTRY}": getattr(public, ENTRY), f"backend.{ENTRY}": getattr(backend, ENTRY)}
    autograd = [
        cls
        for cls in vars(backend).values()
        if inspect.isclass(cls) and issubclass(cls, torch.autograd.Function) and cls.__module__ == backend.__name__
    ]
    assert autograd == []  # a backward step only: no autograd entry
    for label, fn in fns.items():
        signature = inspect.signature(fn)
        with pytest.raises(TypeError):
            signature.bind_partial(deterministic=False)
        assert "deterministic" not in signature.parameters, label
        assert all(p.kind is not p.VAR_KEYWORD for p in signature.parameters.values()), label
    t = torch.zeros(1, 128, 2, 128, dtype=torch.bfloat16)
    lse = torch.zeros(1, 2, 128)
    for value in (True, False):
        with pytest.raises(TypeError, match="unexpected keyword argument 'deterministic'"):
            getattr(public, ENTRY)(t, t, t, t, lse, t, deterministic=value)


def test_the_package_raises_no_deterministic_alert():
    """The backend neither reads torch's deterministic mode nor warns (the API suite checks the calls on a device);
    the entry documents the mode."""
    source = inspect.getsource(_backend("cake_backend"))
    assert "are_deterministic_algorithms_enabled" not in source
    assert "is_deterministic_algorithms_warn_only_enabled" not in source
    assert "warnings.warn" not in source
    assert "use_deterministic_algorithms" in getattr(public, ENTRY).__doc__


def test_capabilities_map_to_the_three_architectures(monkeypatch):
    """Capabilities (10, 0), (10, 3) and (10, 7) map to ``sm_100a``, ``sm_103a`` and ``sm_107a``; every other
    capability maps to no target.  A device of capability (10, 7) is served as ``sm_107a``, and a device of another
    capability is a ``RuntimeError`` naming the delivered architectures."""
    jit, backend = _backend("cake_jit"), _backend("cake_backend")
    assert tuple(jit.ARCHES) == ARCHES and tuple(backend.ARCHES) == ARCHES
    assert dict(jit.ARCH_BY_CAPABILITY) == ARCH_BY_CAPABILITY
    assert dict(backend.ARCH_BY_CAPABILITY) == ARCH_BY_CAPABILITY
    for capability, arch in ARCH_BY_CAPABILITY.items():
        assert backend.arch_for_capability(capability) == arch
    for capability in ((10, 1), (9, 0), (11, 0), (12, 0), (12, 1)):
        assert backend.arch_for_capability(capability) is None, capability
    for rec in jit.MODULES.values():
        assert tuple(rec["arches"]) == ARCHES
    clear = getattr(backend.device_arch, "cache_clear", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 7))
    clear()
    try:
        assert backend.device_arch(0) == "sm_107a"
    finally:
        monkeypatch.undo()
        clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (11, 0))
    clear()
    try:
        with pytest.raises(RuntimeError, match="sm_100a.*sm_103a.*sm_107a"):
            backend.device_arch(0)
    finally:
        monkeypatch.undo()
        clear()


def test_package_identity_and_build_identity():
    """``build.json`` and the registry name the package; every library stem is a ``cake_fmha_det_train`` program or
    host sequence built for ``sm_100a``, ``sm_103a`` and ``sm_107a``, and the registry's library names are the stems
    of ``build.json``."""
    jit = _backend("cake_jit")
    assert jit.PACKAGE == BACKEND
    assert jit.LIBRARY_PREFIX == "cake_fmha_det_train"
    libraries = (*jit.MODULES.values(), *jit.SEQUENCES.values())
    for rec in libraries:
        assert re.fullmatch(r"cake_fmha_det_train_[0-9a-f]{20}", rec["library"]), rec["library"]
    path = Path(jit.__file__).resolve().parent / "build.json"
    if not path.is_file():
        pytest.skip("the package's programs are not rendered in this checkout")
    manifest = json.loads(path.read_text())
    assert manifest["package"] == BACKEND
    names = {entry["name"] for entry in manifest["libraries"]}
    assert names == {f"{rec['library']}_{arch}" for rec in libraries for arch in rec["arches"]}
    assert all(re.fullmatch(r"cake_fmha_det_train_[0-9a-f]{20}_sm_10[037]a", name) for name in names), sorted(names)


def test_the_verbatim_records_are_the_nondet_programs():
    """The accumulator postprocess and one-launch records (``VERBATIM``) are the non-deterministic package's programs:
    the same twenty hex digits, kernel launch facts and argument plan under the det prefix; every other record (the
    planes route's included) is a program of its own."""
    det, nondet = _backend("cake_jit"), importlib.import_module(f"{NONDET_BACKEND}.cake_jit")
    digits = re.compile(r"_([0-9a-f]{20})$")
    for name in VERBATIM:
        mine, theirs = det.MODULES[name], nondet.MODULES[name]
        assert digits.search(mine["library"]).group(1) == digits.search(theirs["library"]).group(1), name
        assert mine["launch"] == theirs["launch"] and mine["arg_plan"] == theirs["arg_plan"], name
        assert mine["stage"] == theirs["stage"], name
    own = {digits.search(rec["library"]).group(1) for name, rec in det.MODULES.items() if name not in VERBATIM}
    theirs = {digits.search(rec["library"]).group(1) for rec in nondet.MODULES.values()}
    assert not own & theirs


def test_the_records_are_the_nondet_records_without_the_split():
    """The registry's records and variants are the non-deterministic package's without the split route, plus the
    delayed release form of each 1-CTA main record and variant and the FP32 dK / dV build of each causal one
    (``DKV_F32_OF``), plus the turn-scout form of each causal 1-CTA main record and variant in both release forms,
    plus the planes route's records and variants (this package ships the turn scout and the planes route, the
    non-deterministic package does not): no record of the split route, no four-part ``RECORD_OF`` key of a split, and
    each shared variant names the same records.  The non-deterministic package's longest-first main record and its
    key ``(128, True, False, "lpt")`` are its own too."""
    det, nondet = _backend("cake_jit"), importlib.import_module(f"{NONDET_BACKEND}.cake_jit")
    lpt_keys = {key for key in nondet.RECORD_OF if key[-1] == "lpt"}
    lpt = {nondet.RECORD_OF[key][1] for key in lpt_keys}
    assert lpt == {"bwd_main_causal_lpt"} and not lpt & set(det.MODULES) and not lpt_keys & set(det.RECORD_OF)
    delayed = {f"{name}_delayed" for name in ("bwd_main", "bwd_main_causal", "bwd_main_hd64", "bwd_main_hd64_causal")}
    delayed |= {f"{name}_delayed_dkvf32" for name in ("bwd_main_causal", "bwd_main_hd64_causal")}
    causal_mains = (
        "bwd_main_causal",
        "bwd_main_hd64_causal",
        "bwd_main_causal_delayed",
        "bwd_main_hd64_causal_delayed",
    )
    scout = {f"{name}_scout" for name in causal_mains}
    planes = {name for name in det.MODULES if "_dqplanes" in name}
    assert not (planes | scout) & set(nondet.MODULES)
    shared = {name for name in nondet.MODULES if "qsplit" not in name and name not in lpt}
    assert set(det.MODULES) == shared | delayed | scout | planes
    planes_keys = {key for key in det.RECORD_OF if len(key) == 6 and key[3] == "planes"}
    assert {name for key in planes_keys for name in det.RECORD_OF[key]} == planes
    scout_keys = {key for key in det.RECORD_OF if key[-1] == "scout"}
    assert {det.RECORD_OF[key][1] for key in scout_keys} == scout
    split = {key for key in nondet.RECORD_OF if len(key) == 4 and isinstance(key[3], int)}
    delayed_keys = {key for key in det.RECORD_OF if len(key) == 4 and key[3] == "delayed"}
    own = delayed_keys | scout_keys | planes_keys
    assert set(det.RECORD_OF) - own == set(nondet.RECORD_OF) - split - lpt_keys
    # each 1-CTA variant also has its delayed release form, and each causal one in both forms its turn-scout form
    one_cta = {key for key in det.RECORD_OF if len(key) == 3 and key[2] is False}
    assert delayed_keys == {(*key, "delayed") for key in one_cta}
    assert scout_keys == {(*key, "scout") for key in one_cta | delayed_keys if key[1]}
    for key, records in det.RECORD_OF.items():
        if len(key) == 3:
            assert records == nondet.RECORD_OF[key], key
    assert det.FUSED_OF == nondet.FUSED_OF
    assert det.FUSED_LPT_OF == nondet.FUSED_LPT_OF and set(det.FUSED_LPT_REGION) == set(nondet.FUSED_LPT_REGION)
    # each piece list of the non-deterministic package is this package's, or None
    assert all(nondet.FUSED_LPT_REGION[key] in (None, pieces) for key, pieces in det.FUSED_LPT_REGION.items())
    assert not any(name.startswith("QSPLIT") for name in vars(det)), [n for n in vars(det) if "QSPLIT" in n]


def test_both_packages_route_to_the_one_key_block_record_by_one_rule():
    """The one-key-block route has one rule in both packages: the same record, architectures, key block and source of
    :func:`direct_record`, so a call takes the route in the det package exactly when it takes it in the
    non-deterministic package (each package checks its own earlier routes first)."""
    det, nondet = _backend("cake_jit"), importlib.import_module(f"{NONDET_BACKEND}.cake_jit")
    assert det.DIRECT_RECORD == nondet.DIRECT_RECORD == "bwd_main_hd64_direct"
    assert tuple(det.DIRECT_ARCHES) == tuple(nondet.DIRECT_ARCHES) == ("sm_100a", "sm_103a")
    assert det.BLOCK == nondet.BLOCK == 128
    assert inspect.getsource(det.direct_record) == inspect.getsource(nondet.direct_record)
    assert det.DIRECT_RECORD in det.MODULES and nondet.DIRECT_RECORD in nondet.MODULES
