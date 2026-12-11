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

Registry of the Cake SiTU-GLU MLP fused training kernels (SM100 / SM103 / SM107),
deterministic.

Every record of ``MODULES`` is one exported program: a CUDA device translation
unit plus a tvm-ffi binding, compiled once per architecture it is delivered for.
Round 1 ships ``down_dgrad`` (and ``down_dgrad_h`` with ``store_h=True``): the
input gradient ``dh = bf16(grad_y @ w_down)`` fused with the SiTU-GLU backward
in one launch, whole tiles only (no split-K, no stream-K, no atomics).
``MODULES`` and ``KERNELS`` are literal tables.
"""

from __future__ import annotations

from typing import Any

ARCHES = ("sm_100a", "sm_103a", "sm_107a")
ARCH_BY_CAPABILITY = {(10, 0): "sm_100a", (10, 3): "sm_103a", (10, 7): "sm_107a"}
PACKAGE = "cake_pplx._backends.cake_situ_glu_mlp_det_train"
LIBRARY_PREFIX = "cake_situ_glu_mlp_det_train"
MANIFEST = "build.json"

STAGES = ("down_dgrad", "down_dgrad_h", "gate_up_fwd")

MODULES: dict[str, dict[str, Any]] = {
    "cake_situ_glu_mlp_det_train_aaceab1055a29be2977d": {
        "arches": ["sm_100a", "sm_103a"],
        "arg_plan": [["tma_buffer", "A"], ["tma_buffer", "B"], ["buffer", "gate"], ["buffer", "up"], ["buffer", "d_gate"], ["buffer", "d_up"], ["buffer", "dh_out"], ["parameter", "rows"], ["parameter", "width"], ["parameter", "m_tiles"], ["parameter", "n_tiles"], ["parameter", "group_m"], ["parameter", "promo_code"], ["parameter", "k_iters"], ["parameter", "num_cluster_tiles"], ["parameter", "store_dh"], ["parameter", "gate_stride"], ["parameter", "up_stride"], ["parameter", "d_gate_stride"], ["parameter", "d_up_stride"], ["parameter", "dh_stride"], ["parameter", "beta"], ["parameter", "lb"], ["parameter", "k1"], ["parameter", "k2"], ["launch", "enable_pdl"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_situ_glu_mlp_det_train_aaceab1055a29be2977d",
        "launch": {
            "block": (320, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 230528,
            "use_pdl": "runtime",
        },
        "library": "cake_situ_glu_mlp_det_train_aaceab1055a29be2977d",
        "stage": "down_dgrad",
        "stage_gu": False,
        "store_h": False,
    },
    "cake_situ_glu_mlp_det_train_b6cc53017743100a0cf7": {
        "arches": ["sm_100a", "sm_103a"],
        "arg_plan": [["tma_buffer", "A"], ["tma_buffer", "B"], ["buffer", "gate"], ["buffer", "up"], ["buffer", "d_gate"], ["buffer", "d_up"], ["buffer", "h"], ["buffer", "dh_out"], ["parameter", "rows"], ["parameter", "width"], ["parameter", "m_tiles"], ["parameter", "n_tiles"], ["parameter", "group_m"], ["parameter", "promo_code"], ["parameter", "k_iters"], ["parameter", "num_cluster_tiles"], ["parameter", "store_dh"], ["parameter", "gate_stride"], ["parameter", "up_stride"], ["parameter", "d_gate_stride"], ["parameter", "d_up_stride"], ["parameter", "h_stride"], ["parameter", "dh_stride"], ["parameter", "beta"], ["parameter", "lb"], ["parameter", "k1"], ["parameter", "k2"], ["launch", "enable_pdl"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_situ_glu_mlp_det_train_b6cc53017743100a0cf7",
        "launch": {
            "block": (320, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 230528,
            "use_pdl": "runtime",
        },
        "library": "cake_situ_glu_mlp_det_train_b6cc53017743100a0cf7",
        "stage": "down_dgrad_h",
        "stage_gu": False,
        "store_h": True,
    },
    "cake_situ_glu_mlp_det_train_ed2fd9f71345f30af9d8": {
        "arches": ["sm_107a"],
        "arg_plan": [["tma_buffer", "A"], ["tma_buffer", "B"], ["tma_buffer", "GATE"], ["tma_buffer", "UP"], ["buffer", "d_gate"], ["buffer", "d_up"], ["buffer", "dh_out"], ["parameter", "rows"], ["parameter", "width"], ["parameter", "m_tiles"], ["parameter", "n_tiles"], ["parameter", "group_m"], ["parameter", "promo_code"], ["parameter", "k_iters"], ["parameter", "num_cluster_tiles"], ["parameter", "store_dh"], ["parameter", "d_gate_stride"], ["parameter", "d_up_stride"], ["parameter", "dh_stride"], ["parameter", "beta"], ["parameter", "lb"], ["parameter", "k1"], ["parameter", "k2"], ["launch", "enable_pdl"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_situ_glu_mlp_det_train_ed2fd9f71345f30af9d8",
        "launch": {
            "block": (320, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 296960,
            "use_pdl": "runtime",
        },
        "library": "cake_situ_glu_mlp_det_train_ed2fd9f71345f30af9d8",
        "stage": "down_dgrad",
        "stage_gu": True,
        "store_h": False,
    },
    "cake_situ_glu_mlp_det_train_1b29d476f40ea9a5817f": {
        "arches": ["sm_107a"],
        "arg_plan": [["tma_buffer", "A"], ["tma_buffer", "B"], ["tma_buffer", "GATE"], ["tma_buffer", "UP"], ["buffer", "d_gate"], ["buffer", "d_up"], ["buffer", "h"], ["buffer", "dh_out"], ["parameter", "rows"], ["parameter", "width"], ["parameter", "m_tiles"], ["parameter", "n_tiles"], ["parameter", "group_m"], ["parameter", "promo_code"], ["parameter", "k_iters"], ["parameter", "num_cluster_tiles"], ["parameter", "store_dh"], ["parameter", "d_gate_stride"], ["parameter", "d_up_stride"], ["parameter", "h_stride"], ["parameter", "dh_stride"], ["parameter", "beta"], ["parameter", "lb"], ["parameter", "k1"], ["parameter", "k2"], ["launch", "enable_pdl"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_situ_glu_mlp_det_train_1b29d476f40ea9a5817f",
        "launch": {
            "block": (320, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 296960,
            "use_pdl": "runtime",
        },
        "library": "cake_situ_glu_mlp_det_train_1b29d476f40ea9a5817f",
        "stage": "down_dgrad_h",
        "stage_gu": True,
        "store_h": True,
    },
    "cake_situ_glu_mlp_det_train_8e286731d1d9ea3fc54d": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["tma_buffer", "A"], ["tma_buffer", "W_GATE"], ["tma_buffer", "W_UP"], ["buffer", "h_out"], ["buffer", "gate_out"], ["buffer", "up_out"], ["parameter", "rows"], ["parameter", "width"], ["parameter", "m_tiles"], ["parameter", "n_tiles"], ["parameter", "group_m"], ["parameter", "promo_code"], ["parameter", "k_iters"], ["parameter", "num_cluster_tiles"], ["parameter", "store_gu"], ["parameter", "h_stride"], ["parameter", "gate_stride"], ["parameter", "up_stride"], ["parameter", "beta"], ["parameter", "lb"], ["parameter", "k1"], ["parameter", "k2"], ["launch", "enable_pdl"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_situ_glu_mlp_det_train_8e286731d1d9ea3fc54d",
        "launch": {
            "block": (320, 1, 1),
            "cluster": (2, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 230528,
            "use_pdl": "runtime",
        },
        "library": "cake_situ_glu_mlp_det_train_8e286731d1d9ea3fc54d",
        "stage": "gate_up_fwd",
    },
}

KERNELS: dict[str, dict[str, str]] = {
    "down_dgrad": {
        "sm_100a": "cake_situ_glu_mlp_det_train_aaceab1055a29be2977d",
        "sm_103a": "cake_situ_glu_mlp_det_train_aaceab1055a29be2977d",
        "sm_107a": "cake_situ_glu_mlp_det_train_ed2fd9f71345f30af9d8",
    },
    "down_dgrad_h": {
        "sm_100a": "cake_situ_glu_mlp_det_train_b6cc53017743100a0cf7",
        "sm_103a": "cake_situ_glu_mlp_det_train_b6cc53017743100a0cf7",
        "sm_107a": "cake_situ_glu_mlp_det_train_1b29d476f40ea9a5817f",
    },
    "gate_up_fwd": {
        "sm_100a": "cake_situ_glu_mlp_det_train_8e286731d1d9ea3fc54d",
        "sm_103a": "cake_situ_glu_mlp_det_train_8e286731d1d9ea3fc54d",
        "sm_107a": "cake_situ_glu_mlp_det_train_8e286731d1d9ea3fc54d",
    },
}

WIDTH_MULTIPLE = 256
MAX_WIDTH = 2**31 - WIDTH_MULTIPLE
VECTOR_ELEMENTS = 8
ALIGNMENT_BYTES = 16
MAX_H = 8192
MAX_ROWS = 2**30
CTA_ROWS = 128
PAIR_ROWS = 2 * CTA_ROWS
BLOCK_N = 256
HALF_N = BLOCK_N // 2
BLOCK_K = 64
GROUP_M = 16


def select(stage: str, arch: str) -> str:
    """The program name serving ``stage`` on ``arch``."""
    if stage not in STAGES:
        raise ValueError(f"stage is one of {STAGES}, got {stage!r}")
    if arch not in ARCHES:
        raise ValueError(f"arch is one of {ARCHES}, got {arch!r}")
    return KERNELS[stage][arch]


def plan(rows: int, h_dim: int, width: int) -> tuple[int, int, int, int]:
    """``(m_tiles, n_tiles, k_iters, num_cluster_tiles)`` for a whole-tile ``down_dgrad`` launch."""
    m_tiles = -(-rows // CTA_ROWS)
    m_tiles += m_tiles % 2
    n_tiles = width // BLOCK_N
    k_iters = -(-h_dim // BLOCK_K)
    return m_tiles, n_tiles, k_iters, (m_tiles // 2) * n_tiles


def plan_gate_up_fwd(rows: int, k_dim: int, width: int) -> tuple[int, int, int, int]:
    """``(m_tiles, n_tiles, k_iters, num_cluster_tiles)`` for a whole-tile ``gate_up_fwd`` launch."""
    m_tiles = -(-rows // CTA_ROWS)
    m_tiles += m_tiles % 2
    n_tiles = width // HALF_N
    k_iters = -(-k_dim // BLOCK_K)
    return m_tiles, n_tiles, k_iters, (m_tiles // 2) * n_tiles


def grid(rows: int, width: int) -> tuple[int, int, int]:
    """Launch grid ``(2 * num_cluster_tiles, 1, 1)`` for ``rows >= 1``."""
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"a launch needs 1 to {MAX_ROWS} rows, got {rows}")
    _, _, _, tiles = plan(rows, BLOCK_K, width)
    return (2 * tiles, 1, 1)
