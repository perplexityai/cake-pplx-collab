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

# Backend package of ``cake_pplx.cake_dsa_sparse_attention_nondet_train_kcp``: the context-parallel (KCP) engine of
# the non-deterministic DSA sparse-attention training package (``cake_kcp``).  Python only: it holds no kernel and
# runs the kernels of its single-rank sibling ``cake_dsa_sparse_attention_nondet_train`` (``_single_rank``).  The
# names below resolve on first access, so importing the package imports neither ``torch.distributed`` nor the
# single-rank backend.

from importlib import import_module
from typing import Any

# public name -> the submodule that defines it
_SUBMODULE_OF = {
    "CakeDSASparseAttentionNondetKcpContext": "cake_kcp",
    "CakeDSASparseAttentionNondetKcpFunction": "cake_kcp",
    "CakeDSASparseAttentionNondetKcpHandle": "cake_kcp",
    "CakeDSASparseAttentionNondetKcpPending": "cake_kcp",
    "CakeDSASparseAttentionNondetKcpSaved": "cake_kcp",
    "CakeDSASparseAttentionNondetKcpStartFunction": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_kcp": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_train_kcp_backward_finish": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_train_kcp_backward_start": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_train_kcp_build_context": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_train_kcp_comm_bytes": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_train_kcp_forward": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_train_kcp_gather_start": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_train_kcp_local_positions": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_train_kcp_start": "cake_kcp",
    "cake_dsa_sparse_attention_nondet_train_kcp_workspace_bytes": "cake_kcp",
}


def __getattr__(name: str) -> Any:
    submodule = _SUBMODULE_OF.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{submodule}"), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBMODULE_OF))


__all__ = [
    "CakeDSASparseAttentionNondetKcpContext",  # noqa: F822 - resolved by __getattr__
    "CakeDSASparseAttentionNondetKcpFunction",  # noqa: F822 - resolved by __getattr__
    "CakeDSASparseAttentionNondetKcpHandle",  # noqa: F822 - resolved by __getattr__
    "CakeDSASparseAttentionNondetKcpPending",  # noqa: F822 - resolved by __getattr__
    "CakeDSASparseAttentionNondetKcpSaved",  # noqa: F822 - resolved by __getattr__
    "CakeDSASparseAttentionNondetKcpStartFunction",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_kcp",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_train_kcp_backward_finish",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_train_kcp_backward_start",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_train_kcp_build_context",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_train_kcp_comm_bytes",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_train_kcp_forward",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_train_kcp_gather_start",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_train_kcp_local_positions",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_train_kcp_start",  # noqa: F822 - resolved by __getattr__
    "cake_dsa_sparse_attention_nondet_train_kcp_workspace_bytes",  # noqa: F822 - resolved by __getattr__
]
