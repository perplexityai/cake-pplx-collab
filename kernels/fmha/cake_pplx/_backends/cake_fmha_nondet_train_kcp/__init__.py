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
"""

# Experimental Cake backend: the non-deterministic context-parallel (KCP) route of dense multi-head attention
# training, head dimension 64 or 128, on SM100 / SM103 / SM107.  Pure Python: no kernel and no build manifest of
# its own.  The public entry points are in ``cake_pplx.cake_fmha_nondet_train_kcp``; the engine (gathers, forward
# calls and merge, backward calls, dK / dV reductions, the head split's all-to-alls, the autograd Functions) lives in
# ``cake_kcp`` and the host plan (context, piece rule, call split, head split, positions, byte queries) in
# ``cake_kcp_plan``.  The backward calls are those of the single-rank package ``cake_fmha_nondet_train``
# (``_single_rank``); the forward is the caller's ``attn_forward``.  The names below resolve on first access, so
# importing the package imports neither ``torch.distributed`` nor the single-rank package.

from importlib import import_module
from typing import Any

# public name -> the submodule that defines it
_SUBMODULE_OF = {
    "CakeFMHANondetKcpAttentionFunction": "cake_kcp",
    "CakeFMHANondetKcpContext": "cake_kcp_plan",
    "CakeFMHANondetKcpHandle": "cake_kcp",
    "CakeFMHANondetKcpPending": "cake_kcp",
    "CakeFMHANondetKcpSaved": "cake_kcp",
    "CakeFMHANondetKcpStartFunction": "cake_kcp",
    "cake_fmha_nondet_kcp": "cake_kcp",
    "cake_fmha_nondet_train_kcp_backward_finish": "cake_kcp",
    "cake_fmha_nondet_train_kcp_backward_start": "cake_kcp",
    "cake_fmha_nondet_train_kcp_build_context": "cake_kcp_plan",
    "cake_fmha_nondet_train_kcp_comm_bytes": "cake_kcp_plan",
    "cake_fmha_nondet_train_kcp_forward": "cake_kcp",
    "cake_fmha_nondet_train_kcp_gather_start": "cake_kcp",
    "cake_fmha_nondet_train_kcp_local_positions": "cake_kcp_plan",
    "cake_fmha_nondet_train_kcp_pieces": "cake_kcp_plan",
    "cake_fmha_nondet_train_kcp_start": "cake_kcp",
    "cake_fmha_nondet_train_kcp_torch_cudnn_forward": "cake_kcp",
    "cake_fmha_nondet_train_kcp_workspace_bytes": "cake_kcp_plan",
}


def __getattr__(name: str) -> Any:
    submodule = _SUBMODULE_OF.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{submodule}"), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBMODULE_OF))


__all__ = [
    "CakeFMHANondetKcpAttentionFunction",  # noqa: F822 - resolved by __getattr__
    "CakeFMHANondetKcpContext",  # noqa: F822 - resolved by __getattr__
    "CakeFMHANondetKcpHandle",  # noqa: F822 - resolved by __getattr__
    "CakeFMHANondetKcpPending",  # noqa: F822 - resolved by __getattr__
    "CakeFMHANondetKcpSaved",  # noqa: F822 - resolved by __getattr__
    "CakeFMHANondetKcpStartFunction",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_kcp",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_backward_finish",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_backward_start",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_build_context",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_comm_bytes",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_forward",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_gather_start",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_local_positions",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_pieces",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_start",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_torch_cudnn_forward",  # noqa: F822 - resolved by __getattr__
    "cake_fmha_nondet_train_kcp_workspace_bytes",  # noqa: F822 - resolved by __getattr__
]
