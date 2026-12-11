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

End-to-end tests for ``cake_pplx.cake_attn_res_rmsnorm_det_train`` and
``cake_pplx.cake_attn_res_rmsnorm_nondet_train``.
"""

from __future__ import annotations

import pytest
import torch

from cake_pplx import cake_attn_res_rmsnorm_det_train as det_mod
from cake_pplx import cake_attn_res_rmsnorm_nondet_train as nondet_mod

H = 7168


def _fp64_reference(
    values: list[torch.Tensor],
    w: torch.Tensor,
    norm_w: torch.Tensor,
    dy: torch.Tensor,
    eps: float = 1e-5,
    norm_eps: float = 1e-5,
):
    vf = [v.double().detach().requires_grad_(True) for v in values]
    wf = w.double().detach().requires_grad_(True)
    nwf = norm_w.double().detach().requires_grad_(True)
    v_stack = torch.stack(vf, dim=1)  # [T, n, H]
    r = torch.rsqrt(v_stack.square().mean(dim=-1) + eps)
    d = (v_stack * wf.view(1, 1, -1)).sum(dim=-1)
    s = r * d
    p = torch.softmax(s - s.max(dim=-1, keepdim=True).values, dim=-1)
    h = (p.unsqueeze(-1) * v_stack).sum(dim=1)
    r_norm = torch.rsqrt(h.square().mean(dim=-1) + norm_eps)
    y = h * r_norm.unsqueeze(-1) * nwf.unsqueeze(0)
    y.backward(dy.double())
    dv = [v.grad.detach() for v in vf]
    return (
        y.detach(),
        h.detach(),
        p.detach(),
        r.detach(),
        d.detach(),
        r_norm.detach(),
        dv,
        wf.grad.detach(),
        nwf.grad.detach(),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("mod,prefix", [(det_mod, "det"), (nondet_mod, "nondet")])
def test_public_surface_and_retained_bytes(mod, prefix: str) -> None:
    assert mod.HIDDEN == H
    assert mod.MAX_VALUES == 9
    assert mod.ARCHES == ("sm_100a", "sm_103a", "sm_107a")
    retained = getattr(mod, f"cake_attn_res_rmsnorm_{prefix}_train_retained_bytes")
    assert retained(0, 2) == 0
    assert retained(16380, 5) == 12 * 16380 * 5 + 4 * 16380
    with pytest.raises(ValueError):
        retained(-1, 2)
    with pytest.raises(ValueError):
        retained(10, 0)
    with pytest.raises(ValueError):
        retained(10, 10)


@pytest.mark.skipif(
    not det_mod.is_cake_attn_res_rmsnorm_det_train_supported(),
    reason="SM100/SM103/SM107 GPU required",
)
@pytest.mark.parametrize("mode", ["det", "nondet"])
@pytest.mark.parametrize("n", [1, 2, 4, 6, 9])
@pytest.mark.parametrize("nw_dtype", [torch.bfloat16, torch.float32])
def test_forward_backward_accuracy(mode: str, n: int, nw_dtype: torch.dtype) -> None:
    mod = det_mod if mode == "det" else nondet_mod
    fwd = getattr(mod, f"cake_attn_res_rmsnorm_{mode}_train_forward")
    bwd = getattr(mod, f"cake_attn_res_rmsnorm_{mode}_train_backward")

    T = 137
    eps, norm_eps = 1e-5, 1e-5
    torch.manual_seed(1000 * n + (1 if nw_dtype == torch.bfloat16 else 0))
    vals = [torch.randn(T, H, device="cuda", dtype=torch.bfloat16) for _ in range(n)]
    w = 0.05 * torch.randn(H, device="cuda", dtype=torch.float32)
    nw = (1.0 + 0.1 * torch.randn(H, device="cuda", dtype=torch.float32)).to(nw_dtype)
    dy = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    y_ref, h_ref, p_ref, r_ref, d_ref, rn_ref, dv_ref, dw_ref, dnw_ref = (
        _fp64_reference(vals, w, nw, dy, eps, norm_eps)
    )

    res_out = torch.empty(T, H, device="cuda", dtype=torch.bfloat16)
    y, p, r, d, rn = fwd(vals, w, nw, eps=eps, norm_eps=norm_eps, res_out=res_out)
    assert y.dtype == torch.bfloat16 and res_out.dtype == torch.bfloat16
    assert p.shape == (T, n) and rn.shape == (T,) and rn.dtype == torch.float32
    torch.testing.assert_close(y.double(), y_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(res_out.double(), h_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(p.double(), p_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(rn.double(), rn_ref, rtol=1e-4, atol=1e-4)

    dv, dw, dnw = bwd(dy, vals, w, nw, p, r, d, rn)
    assert dw.dtype == torch.float32 and dnw.dtype == torch.float32
    for j in range(n):
        assert dv[j].dtype == torch.bfloat16
        torch.testing.assert_close(dv[j].double(), dv_ref[j], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(dw.double(), dw_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dnw.double(), dnw_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    not det_mod.is_cake_attn_res_rmsnorm_det_train_supported(),
    reason="SM100/SM103/SM107 GPU required",
)
@pytest.mark.parametrize("acc_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n", [1, 2, 5, 9])
def test_accumulate_dv_in_place(acc_dtype: torch.dtype, n: int) -> None:
    T = 137
    torch.manual_seed(500 + n)
    vals = [torch.randn(T, H, device="cuda", dtype=torch.bfloat16) for _ in range(n)]
    w = 0.05 * torch.randn(H, device="cuda", dtype=torch.float32)
    nw = (1.0 + 0.1 * torch.randn(H, device="cuda", dtype=torch.float32)).to(
        torch.bfloat16
    )
    dy = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    _, _, _, _, _, _, dv_ref, dw_ref, dnw_ref = _fp64_reference(vals, w, nw, dy)
    _, p, r, d, rn = det_mod.cake_attn_res_rmsnorm_det_train_forward(vals, w, nw)

    init = [torch.randn(T, H, device="cuda", dtype=acc_dtype) for _ in range(n)]
    dv_buf = [t.clone() for t in init]
    dw_buf = torch.empty(H, device="cuda", dtype=torch.float32)
    dnw_buf = torch.empty(H, device="cuda", dtype=torch.float32)
    dv_out, dw_out, dnw_out = det_mod.cake_attn_res_rmsnorm_det_train_backward(
        dy,
        vals,
        w,
        nw,
        p,
        r,
        d,
        rn,
        dv=dv_buf,
        accumulate_dv=True,
        dw=dw_buf,
        dnorm_w=dnw_buf,
    )
    assert dw_out.data_ptr() == dw_buf.data_ptr()
    assert dnw_out.data_ptr() == dnw_buf.data_ptr()
    tol = 2e-2 if acc_dtype == torch.bfloat16 else 1e-3
    for j in range(n):
        assert dv_out[j].data_ptr() == dv_buf[j].data_ptr()
        torch.testing.assert_close(
            dv_out[j].double(), init[j].double() + dv_ref[j], rtol=tol, atol=tol
        )
    torch.testing.assert_close(dw_out.double(), dw_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dnw_out.double(), dnw_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    not det_mod.is_cake_attn_res_rmsnorm_det_train_supported(),
    reason="SM100/SM103/SM107 GPU required",
)
@pytest.mark.parametrize("mode", ["det", "nondet"])
@pytest.mark.parametrize("nw_dtype", [torch.bfloat16, torch.float32])
def test_autograd_and_checkpoint_and_t0_and_cancel(
    mode: str, nw_dtype: torch.dtype
) -> None:
    mod = det_mod if mode == "det" else nondet_mod
    fn = getattr(mod, f"cake_attn_res_rmsnorm_{mode}")
    fwd = getattr(mod, f"cake_attn_res_rmsnorm_{mode}_train_forward")
    bwd = getattr(mod, f"cake_attn_res_rmsnorm_{mode}_train_backward")

    # Autograd + checkpoint(use_reentrant=False)
    T, n = 65, 4
    torch.manual_seed(99)
    vals = [
        torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(n)
    ]
    w = (
        (0.05 * torch.randn(H, device="cuda", dtype=torch.float32))
        .detach()
        .requires_grad_(True)
    )
    nw = (
        (1.0 + 0.1 * torch.randn(H, device="cuda", dtype=torch.float32))
        .to(nw_dtype)
        .detach()
        .requires_grad_(True)
    )
    dy = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    y = torch.utils.checkpoint.checkpoint(
        lambda *xs: fn(xs[:-2], xs[-2], xs[-1]), *vals, w, nw, use_reentrant=False
    )
    y.backward(dy)
    assert nw.grad.dtype == nw_dtype and w.grad.dtype == torch.float32
    y_ref, _, _, _, _, _, dv_ref, dw_ref, dnw_ref = _fp64_reference(vals, w, nw, dy)
    torch.testing.assert_close(y.double(), y_ref, rtol=1e-2, atol=2e-2)
    for j in range(n):
        torch.testing.assert_close(
            vals[j].grad.double(), dv_ref[j], rtol=1e-2, atol=2e-2
        )
    torch.testing.assert_close(w.grad.double(), dw_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(nw.grad.double(), dnw_ref, rtol=2e-2, atol=3e-2)

    # T == 0 zero-launch path
    v0 = [torch.empty(0, H, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    y0, p0, r0, d0, rn0 = fwd(v0, w.detach(), nw.detach())
    assert y0.shape == (0, H) and p0.shape == (0, 2) and rn0.shape == (0,)
    dv0, dw0, dnw0 = bwd(
        torch.empty(0, H, device="cuda", dtype=torch.bfloat16),
        v0,
        w.detach(),
        nw.detach(),
        p0,
        r0,
        d0,
        rn0,
    )
    assert (
        len(dv0) == 2
        and dw0.abs().max().item() == 0.0
        and dnw0.abs().max().item() == 0.0
    )

    # Adversarial Gram cancellation fallback (v_1 = -v_0)
    vc = torch.randn(33, H, device="cuda", dtype=torch.bfloat16)
    yc, _, _, _, rnc = fwd(
        [vc, (-vc).contiguous()],
        torch.zeros(H, device="cuda", dtype=torch.float32),
        nw.detach(),
    )
    yc_ref, _, _, _, _, rnc_ref, _, _, _ = _fp64_reference(
        [vc, (-vc).contiguous()],
        torch.zeros(H, device="cuda", dtype=torch.float32),
        nw.detach(),
        torch.ones_like(vc),
    )
    torch.testing.assert_close(yc.double(), yc_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(rnc.double(), rnc_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(
    not det_mod.is_cake_attn_res_rmsnorm_det_train_supported(),
    reason="SM100/SM103/SM107 GPU required",
)
def test_det_bitwise_reproducible_and_cuda_graph() -> None:
    T, n = 257, 6
    torch.manual_seed(1234)
    vals = [torch.randn(T, H, device="cuda", dtype=torch.bfloat16) for _ in range(n)]
    w = 0.05 * torch.randn(H, device="cuda", dtype=torch.float32)
    nw = (1.0 + 0.1 * torch.randn(H, device="cuda", dtype=torch.float32)).to(
        torch.bfloat16
    )
    dy = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    y1, p1, r1, d1, rn1 = det_mod.cake_attn_res_rmsnorm_det_train_forward(vals, w, nw)
    dv1, dw1, dnw1 = det_mod.cake_attn_res_rmsnorm_det_train_backward(
        dy, vals, w, nw, p1, r1, d1, rn1
    )
    y2, p2, r2, d2, rn2 = det_mod.cake_attn_res_rmsnorm_det_train_forward(vals, w, nw)
    dv2, dw2, dnw2 = det_mod.cake_attn_res_rmsnorm_det_train_backward(
        dy, vals, w, nw, p2, r2, d2, rn2
    )
    assert torch.equal(y1, y2) and torch.equal(dw1, dw2) and torch.equal(dnw1, dnw2)
    for j in range(n):
        assert torch.equal(dv1[j], dv2[j])

    # CUDA Graph capture + replay matches eager bit-for-bit
    y_g = torch.empty_like(y1)
    dv_g = [torch.empty_like(dv1[j]) for j in range(n)]
    dw_g = torch.empty_like(dw1)
    dnw_g = torch.empty_like(dnw1)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _, pg, rg, dg, rng = det_mod.cake_attn_res_rmsnorm_det_train_forward(
            vals, w, nw, out=y_g
        )
        det_mod.cake_attn_res_rmsnorm_det_train_backward(
            dy, vals, w, nw, pg, rg, dg, rng, dv=dv_g, dw=dw_g, dnorm_w=dnw_g
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_g, y1) and torch.equal(dw_g, dw1) and torch.equal(dnw_g, dnw1)
    for j in range(n):
        assert torch.equal(dv_g[j], dv1[j])
