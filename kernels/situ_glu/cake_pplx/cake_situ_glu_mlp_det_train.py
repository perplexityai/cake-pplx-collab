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

Cake SiTU-GLU MLP fused training kernels (SM100 / SM103 / SM107), deterministic.

Provides two fused MLP training steps:

- :func:`cake_situ_glu_mlp_det_train_gate_up_forward`, computing
  ``gate = BF16(x @ w_gate.T)``, ``up = BF16(x @ w_up.T)`` and the SiTU-GLU
  forward ``h`` (plus optional merged ``gate_up`` when ``store_gate_up=True``
  or ``gate_up_out`` is given) in one persistent 2-CTA launch.
- :func:`cake_situ_glu_mlp_det_train_down_dgrad`, computing
  ``dh = BF16(grad_y @ w_down)`` and the SiTU-GLU backward ``(d_gate, d_up)``
  (plus optional ``h`` when ``store_h=True`` or ``out`` is given, and optional
  ``dh_out``) in one persistent 2-CTA launch.

Mode rules:

1. Every public name of this module and its backend package
   ``cake_pplx._backends.cake_situ_glu_mlp_det_train`` carries ``det`` (except
   the constants ``ARCHES``, ``SUPPORTED_COMPUTE_CAPABILITIES`` and
   ``WIDTH_MULTIPLE``). Each output tile sums its full K range in ascending K
   order inside one FP32 accumulator with no split-K, stream-K or atomics, so
   the family has no non-deterministic module.
2. No entry point accepts a ``deterministic`` keyword (passing one raises
   ``TypeError``).
3. Same inputs, architecture and version give identical bits across row counts,
   layouts, streams and CUDA graphs, and no call alerts under
   ``torch.use_deterministic_algorithms(True)``.
4. ``h`` from ``gate_up_forward`` matches ``cake_situ_glu_det_train_forward(gate_up)``
   bit for bit; ``d_gate`` and ``d_up`` match ``cake_situ_glu_det_train_backward(dh_out, ...)``
   bit for bit, and ``h`` from ``down_dgrad(..., store_h=True)`` matches
   ``cake_situ_glu_det_train_forward(...)`` bit for bit. Store options
   (``store_gate_up``, ``store_h``, ``dh_out``) change no other output bit.
"""

from __future__ import annotations

import functools
from typing import Any, Optional

import torch

from ._cake_pplx_api_situ_glu import cake_api


@functools.cache
def _backend() -> Any:
    from ._backends import cake_situ_glu_mlp_det_train  # noqa: PLC0415

    return cake_situ_glu_mlp_det_train


_BACKEND_OBJECTS = (
    "ARCHES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "WIDTH_MULTIPLE",
)


@cake_api
def is_cake_situ_glu_mlp_det_train_supported(device: torch.device) -> bool:
    """Whether ``device`` is a CUDA device of compute capability (10, 0), (10, 3) or (10, 7)."""
    return _backend().is_cake_situ_glu_mlp_det_train_supported(device)


@cake_api
def cake_situ_glu_mlp_det_train_gate_up_forward(
    x: torch.Tensor,
    w_gate_up_or_gate: torch.Tensor,
    w_up: Optional[torch.Tensor] = None,
    *,
    beta: float = 4.0,
    lb: float = 25.0,
    out: Optional[torch.Tensor] = None,
    store_gate_up: bool = False,
    gate_up_out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute ``gate = BF16(x @ w_gate.T)``, ``up = BF16(x @ w_up.T)`` and SiTU-GLU forward ``h`` in one launch.

    Parameters
    ----------
    x : torch.Tensor
        BF16 ``[T, K]`` input activations (``K`` a positive multiple of 8, ``<= 8192``).
    w_gate_up_or_gate : torch.Tensor
        BF16 ``[2I, K]`` merged ``[w_gate; w_up]`` weight matrix when ``w_up is None``, or BF16 ``[I, K]``
        ``w_gate`` weight matrix (``I`` a positive multiple of 256; conforming row-major layout).
    w_up : Optional[torch.Tensor]
        BF16 ``[I, K]`` ``w_up`` weight matrix for separate weights, or ``None`` for merged ``w_gate_up``.
    beta : float
        Positive finite FP32 gate scale (default ``4.0``).
    lb : float
        Positive finite FP32 up scale (default ``25.0``).
    out : Optional[torch.Tensor]
        Optional BF16 ``[T, I]`` output buffer for ``h``.
    store_gate_up : bool
        When ``True`` (or when ``gate_up_out`` is provided), also materialize and return merged ``gate_up [T, 2I]``.
    gate_up_out : Optional[torch.Tensor]
        Optional BF16 ``[T, 2I]`` output buffer for merged ``[gate, up]`` (implies ``store_gate_up=True``).
    enable_pdl : Optional[bool]
        Programmatic dependent launch switch (``None`` defaults to enabled on supported architectures).

    Returns
    -------
    tuple[torch.Tensor, Optional[torch.Tensor]]
        ``(h, gate_up)`` where ``gate_up`` is ``None`` unless stored.
    """
    return _backend().cake_situ_glu_mlp_det_train_gate_up_forward(
        x,
        w_gate_up_or_gate,
        w_up,
        beta=beta,
        lb=lb,
        out=out,
        store_gate_up=store_gate_up,
        gate_up_out=gate_up_out,
        enable_pdl=enable_pdl,
    )


@cake_api
def cake_situ_glu_mlp_det_train_down_dgrad(
    grad_y: torch.Tensor,
    w_down: torch.Tensor,
    gate_up_or_gate: torch.Tensor,
    up: Optional[torch.Tensor] = None,
    *,
    beta: float = 4.0,
    lb: float = 25.0,
    store_h: bool = False,
    out: Optional[torch.Tensor] = None,
    grad_gate_up_or_gate: Optional[torch.Tensor] = None,
    grad_up: Optional[torch.Tensor] = None,
    dh_out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    """Compute ``dh = BF16(grad_y @ w_down)`` and the SiTU-GLU backward in one deterministic launch.

    Parameters
    ----------
    grad_y : torch.Tensor
        BF16 ``[T, H]`` upstream gradient of the down projection (``H`` a positive multiple of 8, ``<= 8192``).
    w_down : torch.Tensor
        BF16 ``[H, I]`` down-projection weight matrix (``I`` a positive multiple of 256; conforming row-major layout).
    gate_up_or_gate : torch.Tensor
        BF16 ``[T, 2I]`` merged ``[gate, up]`` tensor when ``up is None``, or BF16 ``[T, I]`` ``gate`` tensor.
    up : Optional[torch.Tensor]
        BF16 ``[T, I]`` ``up`` tensor for separate inputs, or ``None`` for merged ``gate_up``.
    beta : float
        Positive finite FP32 gate scale (default ``4.0``).
    lb : float
        Positive finite FP32 up scale (default ``25.0``).
    store_h : bool
        When ``True`` (or when ``out`` is provided), also recompute and return ``h``.
    out : Optional[torch.Tensor]
        Optional BF16 ``[T, I]`` output buffer for ``h`` (implies ``store_h=True``).
    grad_gate_up_or_gate : Optional[torch.Tensor]
        Optional output buffer for merged ``d_gate_up`` ``[T, 2I]`` or separate ``d_gate`` ``[T, I]``.
    grad_up : Optional[torch.Tensor]
        Optional output buffer for separate ``d_up`` ``[T, I]`` (must be ``None`` for merged inputs).
    dh_out : Optional[torch.Tensor]
        Optional BF16 ``[T, I]`` output buffer to also materialize ``dh = BF16(grad_y @ w_down)``.
    enable_pdl : Optional[bool]
        Programmatic dependent launch switch (``None`` defaults to enabled on supported architectures).

    Returns
    -------
    tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]
        ``(h, d_gate_up_or_gate, d_up)`` where ``h`` is ``None`` unless stored and ``d_up`` is ``None`` for merged
        inputs.
    """
    return _backend().cake_situ_glu_mlp_det_train_down_dgrad(
        grad_y,
        w_down,
        gate_up_or_gate,
        up,
        beta=beta,
        lb=lb,
        store_h=store_h,
        out=out,
        grad_gate_up_or_gate=grad_gate_up_or_gate,
        grad_up=grad_up,
        dh_out=dh_out,
        enable_pdl=enable_pdl,
    )


def __getattr__(name: str) -> Any:
    if name in _BACKEND_OBJECTS:
        return getattr(_backend(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_BACKEND_OBJECTS))


__all__ = [
    "ARCHES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "WIDTH_MULTIPLE",
    "cake_situ_glu_mlp_det_train_down_dgrad",
    "cake_situ_glu_mlp_det_train_gate_up_forward",
    "is_cake_situ_glu_mlp_det_train_supported",
]
