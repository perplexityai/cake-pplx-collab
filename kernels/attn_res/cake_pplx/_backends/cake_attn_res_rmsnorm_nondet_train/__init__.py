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

from .cake_backend import (
    ARCHES,
    HIDDEN,
    MAX_VALUES,
    SUPPORTED_COMPUTE_CAPABILITIES,
    CakeAttnResRmsnormNondetFunction,
    cake_attn_res_rmsnorm_nondet,
    cake_attn_res_rmsnorm_nondet_train_backward,
    cake_attn_res_rmsnorm_nondet_train_forward,
    cake_attn_res_rmsnorm_nondet_train_retained_bytes,
    cake_attn_res_rmsnorm_nondet_train_workspace_bytes,
    is_cake_attn_res_rmsnorm_nondet_train_supported,
)

__all__ = [
    "ARCHES",
    "HIDDEN",
    "MAX_VALUES",
    "SUPPORTED_COMPUTE_CAPABILITIES",
    "CakeAttnResRmsnormNondetFunction",
    "cake_attn_res_rmsnorm_nondet",
    "cake_attn_res_rmsnorm_nondet_train_backward",
    "cake_attn_res_rmsnorm_nondet_train_forward",
    "cake_attn_res_rmsnorm_nondet_train_retained_bytes",
    "cake_attn_res_rmsnorm_nondet_train_workspace_bytes",
    "is_cake_attn_res_rmsnorm_nondet_train_supported",
]
