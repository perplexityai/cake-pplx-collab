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

Cross-family recipe tests for ``cake_situ_glu_mlp_det_train``:
- Verifies that ``cake_situ_glu_mlp_det_train_down_dgrad`` matches the unfused
  two-kernel sequence (``cake_dense_gemm_det_train_projection_dgrad`` +
  ``cake_situ_glu_det_train_backward[_recompute]``) bit-for-bit on whole-tile
  shapes (where dense_gemm routes whole tiles on the same kn_n256_pro7 kernel).
- Verifies full dense MLP backward and checkpointed backward recipes combining
  ``cake_situ_glu_mlp_det_train_down_dgrad`` with
  ``cake_dense_gemm_det_train_projection_wgrad`` (``dW_down``).
"""

from __future__ import annotations

import math

import pytest
import torch

from cake_pplx.cake_dense_gemm_det_train import (
    cake_dense_gemm_det_train_projection_dgrad,
    cake_dense_gemm_det_train_projection_forward,
    cake_dense_gemm_det_train_projection_wgrad,
    is_cake_dense_gemm_det_train_supported,
)
from cake_pplx.cake_situ_glu_det_train import (
    cake_situ_glu_det_train_backward,
    cake_situ_glu_det_train_backward_recompute,
    cake_situ_glu_det_train_forward,
    is_cake_situ_glu_det_train_supported,
)
from cake_pplx.cake_situ_glu_mlp_det_train import (
    cake_situ_glu_mlp_det_train_down_dgrad,
    cake_situ_glu_mlp_det_train_gate_up_forward,
    is_cake_situ_glu_mlp_det_train_supported,
)

requires_device = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not is_cake_situ_glu_mlp_det_train_supported(torch.device("cuda"))
    or not is_cake_situ_glu_det_train_supported(torch.device("cuda"))
    or not is_cake_dense_gemm_det_train_supported(torch.device("cuda")),
    reason="Requires SM100 / SM103 / SM107 GPU with situ_glu and dense_gemm installed",
)


def _make_mlp_inputs(T: int, H: int, I: int, *, seed: int, merged: bool):
    g = torch.Generator(device="cuda").manual_seed(seed)
    grad_y = (torch.randn(T, H, device="cuda", generator=g) / math.sqrt(H)).bfloat16()
    w_down = torch.randn(H, I, device="cuda", generator=g).bfloat16()
    gate = (2.0 * torch.randn(T, I, device="cuda", generator=g)).bfloat16()
    up = (2.0 * torch.randn(T, I, device="cuda", generator=g)).bfloat16()
    if merged:
        return grad_y, w_down, torch.cat([gate, up], dim=1).contiguous(), None
    return grad_y, w_down, gate, up


@requires_device
@pytest.mark.parametrize("T,H,I", [(16380, 7168, 6144), (1024, 7168, 6144), (16380, 7168, 33792)])
@pytest.mark.parametrize("merged", [True, False], ids=["merged", "split"])
@pytest.mark.parametrize("store_h", [False, True], ids=["bwd", "ckpt"])
def test_fused_matches_unfused_dense_gemm_plus_situ_glu(T: int, H: int, I: int, merged: bool, store_h: bool) -> None:
    """Compare fused down_dgrad against unfused dense_gemm dgrad + situ_glu bwd/ckpt.

    When dense_gemm routes whole tiles on the same kn_n256_pro7 kernel, ``dh_out``,
    ``d_gate``, ``d_up`` and ``h`` match bit-for-bit; if dense_gemm routes another
    whole-tile or stream-K kernel on a given shape/arch, ``d_gate``/``d_up`` still
    match ``situ_glu(dh_out, ...)`` bit-for-bit and stay within tight BF16 error of
    the unfused sequence.
    """
    gy, wd, g_or_gu, u = _make_mlp_inputs(T, H, I, seed=901 + T + int(merged) + int(store_h), merged=merged)
    dh_fused = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
    h_f, dg_f, du_f = cake_situ_glu_mlp_det_train_down_dgrad(
        gy, wd, g_or_gu, u, store_h=store_h, dh_out=dh_fused
    )
    dh_u = cake_dense_gemm_det_train_projection_dgrad(gy, wd)
    if store_h:
        h_u, dg_u, du_u = cake_situ_glu_det_train_backward_recompute(dh_u, g_or_gu, u)
        assert h_f is not None
        assert torch.equal(h_f.view(torch.int16), h_u.view(torch.int16))
    else:
        dg_u, du_u = cake_situ_glu_det_train_backward(dh_u, g_or_gu, u)
        assert h_f is None

    if torch.equal(dh_fused.view(torch.int16), dh_u.view(torch.int16)):
        assert torch.equal(dg_f.view(torch.int16), dg_u.view(torch.int16))
        if not merged:
            assert du_f is not None and du_u is not None
            assert torch.equal(du_f.view(torch.int16), du_u.view(torch.int16))
    else:
        # Different dense_gemm schedule (e.g. stream-K on small T): verify exact activation agreement on dh_fused
        # and close BF16 agreement with the unfused path.
        dg_act, du_act = cake_situ_glu_det_train_backward(dh_fused, g_or_gu, u)
        assert torch.equal(dg_f.view(torch.int16), dg_act.view(torch.int16))
        assert (dg_f.float() - dg_u.float()).abs().max().item() < 0.125
        if not merged:
            assert du_f is not None and du_act is not None and du_u is not None
            assert torch.equal(du_f.view(torch.int16), du_act.view(torch.int16))
            assert (du_f.float() - du_u.float()).abs().max().item() < 0.125


@requires_device
@pytest.mark.parametrize("merged", [True, False], ids=["merged", "split"])
def test_checkpointed_mlp_backward_recipe_with_wgrad(merged: bool) -> None:
    """End-to-end checkpointed MLP down-projection backward: fused down_dgrad(store_h=True) + dense_gemm wgrad."""
    T, H, I = 1024, 7168, 6144
    gy, wd, g_or_gu, u = _make_mlp_inputs(T, H, I, seed=999 + int(merged), merged=merged)

    # Fused recipe: 1 launch for (h, d_gate, d_up) + 1 launch for dW_down.
    h_f, dg_f, du_f = cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, g_or_gu, u, store_h=True)
    assert h_f is not None
    dw_f = cake_dense_gemm_det_train_projection_wgrad(gy, h_f)

    # Unfused recipe: dense_gemm dgrad + situ_glu ckpt + dense_gemm wgrad.
    dh_u = cake_dense_gemm_det_train_projection_dgrad(gy, wd)
    h_u, dg_u, du_u = cake_situ_glu_det_train_backward_recompute(dh_u, g_or_gu, u)
    dw_u = cake_dense_gemm_det_train_projection_wgrad(gy, h_u)

    # h_f == h_u bit-for-bit -> dW_down matches bit-for-bit!
    assert torch.equal(h_f.view(torch.int16), h_u.view(torch.int16))
    assert torch.equal(dw_f.view(torch.int16), dw_u.view(torch.int16))


@requires_device
@pytest.mark.parametrize("T,K,I", [(1024, 7168, 6144), (16380, 7168, 6144), (16380, 7168, 33792)])
@pytest.mark.parametrize("merged_w", [True, False], ids=["merged_w", "split_w"])
def test_gate_up_forward_matches_unfused_dense_gemm_plus_situ_glu(T: int, K: int, I: int, merged_w: bool) -> None:
    """Compare fused gate_up_forward against unfused dense_gemm forward + situ_glu forward."""
    g = torch.Generator(device="cuda").manual_seed(1100 + T + int(merged_w))
    x = (torch.randn(T, K, device="cuda", generator=g) / math.sqrt(K)).bfloat16()
    wg = (2.0 * torch.randn(I, K, device="cuda", generator=g)).bfloat16()
    wu = (2.0 * torch.randn(I, K, device="cuda", generator=g)).bfloat16()
    wgu = torch.cat([wg, wu], dim=0).contiguous()

    h_f, gu_f = cake_situ_glu_mlp_det_train_gate_up_forward(
        x, wgu if merged_w else wg, None if merged_w else wu, store_gate_up=True
    )
    assert gu_f is not None
    gu_u = cake_dense_gemm_det_train_projection_forward(x, wgu)
    h_u = cake_situ_glu_det_train_forward(gu_u)

    # Exact bit match with situ_glu_forward on fused gate_up always holds.
    assert torch.equal(h_f.view(torch.int16), cake_situ_glu_det_train_forward(gu_f).view(torch.int16))
    if torch.equal(gu_f.view(torch.int16), gu_u.view(torch.int16)):
        assert torch.equal(h_f.view(torch.int16), h_u.view(torch.int16))
    else:
        # Different dense_gemm schedule (e.g. stream-K or cta_rows=256): verify tight BF16 agreement.
        assert (h_f.float() - h_u.float()).abs().max().item() < 0.25


@requires_device
@pytest.mark.parametrize("merged_w", [True, False], ids=["merged_w", "split_w"])
def test_full_fused_mlp_forward_and_backward_recipe(merged_w: bool) -> None:
    """End-to-end fused MLP forward + checkpointed backward recipe using BOTH Round 2 and Round 1 kernels."""
    T, K, H, I = 1024, 7168, 7168, 6144
    g = torch.Generator(device="cuda").manual_seed(1200 + int(merged_w))
    x = (torch.randn(T, K, device="cuda", generator=g) / math.sqrt(K)).bfloat16()
    wg = (2.0 * torch.randn(I, K, device="cuda", generator=g)).bfloat16()
    wu = (2.0 * torch.randn(I, K, device="cuda", generator=g)).bfloat16()
    wgu = torch.cat([wg, wu], dim=0).contiguous()
    w_down = (torch.randn(H, I, device="cuda", generator=g) / math.sqrt(I)).bfloat16()
    grad_y = (torch.randn(T, H, device="cuda", generator=g) / math.sqrt(H)).bfloat16()

    # Fused MLP forward: 2 launches (gate_up_forward -> down_proj) instead of 3.
    h_fwd, gate_up = cake_situ_glu_mlp_det_train_gate_up_forward(
        x, wgu if merged_w else wg, None if merged_w else wu, store_gate_up=True
    )
    assert gate_up is not None
    y_f = cake_dense_gemm_det_train_projection_forward(h_fwd, w_down)

    # Fused checkpointed MLP backward: down_dgrad(store_h=True) + dW_down + dx + dW_gate_up.
    h_bwd, d_gu_f, _ = cake_situ_glu_mlp_det_train_down_dgrad(grad_y, w_down, gate_up, store_h=True)
    assert h_bwd is not None
    # Recomputed h in backward is bit-identical to forward h!
    assert torch.equal(h_bwd.view(torch.int16), h_fwd.view(torch.int16))
    dw_down_f = cake_dense_gemm_det_train_projection_wgrad(grad_y, h_bwd)
    dx_f = cake_dense_gemm_det_train_projection_dgrad(d_gu_f, wgu)
    dw_gu_f = cake_dense_gemm_det_train_projection_wgrad(d_gu_f, x)
    assert y_f.shape == (T, H) and dw_down_f.shape == (H, I) and dx_f.shape == (T, K) and dw_gu_f.shape == (2 * I, K)
    assert not torch.isnan(y_f.float()).any() and not torch.isnan(dx_f.float()).any()
    assert not torch.isnan(dw_down_f.float()).any() and not torch.isnan(dw_gu_f.float()).any()
