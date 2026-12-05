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

The single-rank package this KCP package requires (README "Vendoring"): resolved by name from this package's
parent, so it works in-tree, vendored as siblings under one parent, and vendored as two top-level packages.  The
KCP engine calls its backward step (and, at the start, its device check ``cake_backend.device_arch``) only, through
the package itself (never through the public facade), so the package's checks apply to every call; its backward
repeats bit for bit and raises no deterministic-algorithms alert.  :func:`check_dkv_fp32` (at the start of a causal
context) reads its backward's signature for the ``dkv_fp32`` keyword of the diagonals.
"""

import importlib
import inspect

_PARENT = __package__.rpartition(".")[0]
NAME = f"{_PARENT}.cake_fmha_det_train" if _PARENT else "cake_fmha_det_train"


def module(submodule: str = ""):
    return importlib.import_module(f"{NAME}.{submodule}" if submodule else NAME)


def backward():
    """The single-rank backward step ``(q, k, v, out, lse, dout, *, softmax_scale, causal, dkv_fp32) -> (dq, dk, dv)``
    (``dkv_fp32=True``, causal only: FP32 ``dk`` and ``dv``, the diagonals' form)."""
    return module().cake_fmha_det_train_backward


def check_dkv_fp32() -> None:
    """Raise ``RuntimeError`` when the single-rank backward has no ``dkv_fp32`` keyword (fmha before 0.2.3): the
    causal diagonals need its FP32 ``dk`` and ``dv``."""
    if "dkv_fp32" not in inspect.signature(backward()).parameters:
        raise RuntimeError(
            f"{NAME}: its backward has no dkv_fp32 keyword (fmha 0.2.3 or later has it); the causal KCP diagonals "
            "need its FP32 dk and dv"
        )
