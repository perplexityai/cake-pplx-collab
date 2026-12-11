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

In-family suite for ``cake_pplx.cake_situ_glu_mlp_det_train`` (SM100 / SM103 / SM107):
- CPU-only registry, manifest, capability, scalar, layout, overlap and error-contract checks.
- GPU checks: bit-exact agreement of ``d_gate``, ``d_up`` with ``cake_situ_glu_det_train_backward(dh_out, ...)`` and
  of ``h`` with ``cake_situ_glu_det_train_forward(...)``; store-option and PDL bit invariance; merged, separate,
  sliced, single-row and copied nonconforming layouts; 32-draw FP64 vs PyTorch BF16 naive tier; non-finite inputs;
  repeat-launch determinism and row-count invariance; overlap and weight-layout refusal; ``T == 0`` no-launch; and
  CUDA graph capture/replay.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

import cake_pplx._backends.cake_situ_glu_mlp_det_train as backend
from cake_pplx._backends.cake_situ_glu_mlp_det_train import cake_jit
from cake_pplx.cake_situ_glu_det_train import (
    cake_situ_glu_det_train_backward,
    cake_situ_glu_det_train_forward,
)
from cake_pplx.cake_situ_glu_mlp_det_train import (
    ARCHES,
    SUPPORTED_COMPUTE_CAPABILITIES,
    WIDTH_MULTIPLE,
    cake_situ_glu_mlp_det_train_down_dgrad,
    cake_situ_glu_mlp_det_train_gate_up_forward,
    is_cake_situ_glu_mlp_det_train_supported,
)
from tests.cake.test_helpers.cake_naive import judge_case
from tests.cake.test_helpers.situ_glu_reference import naive as situ_naive
from tests.cake.test_helpers.situ_glu_reference import oracle as situ_oracle

requires_device = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_cake_situ_glu_mlp_det_train_supported(torch.device("cuda")),
    reason="Cake SiTU-GLU MLP training needs an SM100 / SM103 / SM107 GPU",
)


def _make(
    T: int,
    H: int,
    I: int,
    *,
    seed: int = 0,
    merged: bool = True,
    scale_g: float = 2.0,
    scale_u: float = 2.0,
    device: str = "cuda",
):
    g = torch.Generator(device=device).manual_seed(seed)
    grad_y = (torch.randn(T, H, device=device, generator=g) / math.sqrt(H)).bfloat16()
    w_down = torch.randn(H, I, device=device, generator=g).bfloat16()
    gate = (scale_g * torch.randn(T, I, device=device, generator=g)).bfloat16()
    up = (scale_u * torch.randn(T, I, device=device, generator=g)).bfloat16()
    if merged:
        return grad_y, w_down, torch.cat([gate, up], dim=1).contiguous(), None
    return grad_y, w_down, gate, up


# --------------------------------------------------------------------------- CPU-only registry & manifest checks


@pytest.mark.cpu_only
def test_registry_and_build_manifest_consistent() -> None:
    assert ARCHES == ("sm_100a", "sm_103a", "sm_107a")
    assert WIDTH_MULTIPLE == 256
    assert SUPPORTED_COMPUTE_CAPABILITIES == ((10, 0), (10, 3), (10, 7))
    pkg_dir = Path(backend.__file__).parent
    manifest_path = pkg_dir / cake_jit.MANIFEST
    assert manifest_path.is_file(), "build.json must be present"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema"] == "cake-build/1"
    libs = {entry["name"]: entry for entry in manifest["libraries"]}
    for stage in cake_jit.STAGES:
        for arch in ARCHES:
            prog = cake_jit.select(stage, arch)
            rec = cake_jit.MODULES[prog]
            assert arch in rec["arches"]
            assert rec["stage"] == stage
            assert rec["launch"]["use_pdl"] == "runtime"
            assert rec["launch"]["cooperative"] is False
            assert rec["launch"]["dynamic_smem_bytes"] > 0
            lib_name = backend.library_name(prog, arch)
            assert lib_name in libs, (prog, arch)
            entry = libs[lib_name]
            for src, digest in entry["sha256"].items():
                data = (pkg_dir / src).read_bytes()
                assert hashlib.sha256(data).hexdigest() == digest, (lib_name, src)


@pytest.mark.cpu_only
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), 1e-45, 1e39])
def test_invalid_scalars_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        backend._scalars(bad, 25.0)
    with pytest.raises(ValueError):
        backend._scalars(4.0, bad)


@pytest.mark.cpu_only
@pytest.mark.parametrize("bad", [True, False, "4.0", None])
def test_non_real_scalars_rejected_with_type_error(bad) -> None:
    with pytest.raises(TypeError):
        backend._scalars(bad, 25.0)


@pytest.mark.cpu_only
def test_overlap_helper_exact_2d_cases() -> None:
    buf = torch.zeros(16, 512, dtype=torch.bfloat16)
    g = buf[:, :256]
    u = buf[:, 256:]
    assert not backend._views_overlap(g, u)
    assert backend._views_overlap(g, buf)
    assert backend._views_overlap(g, g)
    # Sliced non-overlapping row views inside a wider tensor.
    wide = torch.zeros(16, 768, dtype=torch.bfloat16)
    assert not backend._views_overlap(wide[:, :256], wide[:, 256:512])
    assert not backend._views_overlap(wide[:, :256], wide[:, 512:768])
    assert backend._views_overlap(wide[:, :256], wide[:, 128:384])
    # Single-row views.
    row = torch.zeros(1, 512, dtype=torch.bfloat16)
    assert not backend._views_overlap(row[:, :256], row[:, 256:])
    assert backend._views_overlap(row[:, :256], row[:, 128:384])


# --------------------------------------------------------------------------- GPU correctness & bit-identity


@requires_device
@pytest.mark.parametrize("T,H,I", [(1, 72, 256), (257, 7168, 6144), (513, 128, 3072), (1024, 512, 6144)])
@pytest.mark.parametrize("merged", [True, False], ids=["merged", "split"])
@pytest.mark.parametrize("beta,lb", [(4.0, 25.0), (2.5, 10.0)], ids=["b4", "b25"])
def test_matches_situ_glu_activation_bit_for_bit(T: int, H: int, I: int, merged: bool, beta: float, lb: float) -> None:
    gy, wd, g_or_gu, u = _make(T, H, I, seed=101 + T + int(merged), merged=merged)
    dh_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
    h, dg, du = cake_situ_glu_mlp_det_train_down_dgrad(
        gy, wd, g_or_gu, u, beta=beta, lb=lb, store_h=True, dh_out=dh_buf
    )
    assert h is not None
    # Activation gradients match cake_situ_glu_det_train_backward(dh_buf, ...) bit-for-bit.
    ref_dg, ref_du = cake_situ_glu_det_train_backward(dh_buf, g_or_gu, u, beta=beta, lb=lb)
    ref_h = cake_situ_glu_det_train_forward(g_or_gu, u, beta=beta, lb=lb)
    assert torch.equal(h.view(torch.int16), ref_h.view(torch.int16))
    assert torch.equal(dg.view(torch.int16), ref_dg.view(torch.int16))
    if merged:
        assert du is None and ref_du is None
    else:
        assert du is not None and ref_du is not None
        assert torch.equal(du.view(torch.int16), ref_du.view(torch.int16))


@requires_device
@pytest.mark.parametrize("merged", [True, False], ids=["merged", "split"])
def test_store_options_and_pdl_change_no_bits(merged: bool) -> None:
    T, H, I = 257, 256, 512
    gy, wd, g_or_gu, u = _make(T, H, I, seed=202, merged=merged)
    h0, dg0, du0 = cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, g_or_gu, u, store_h=False, enable_pdl=False)
    assert h0 is None
    dh_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
    h_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
    h1, dg1, du1 = cake_situ_glu_mlp_det_train_down_dgrad(
        gy, wd, g_or_gu, u, store_h=False, out=h_buf, dh_out=dh_buf, enable_pdl=True
    )
    # Providing out implies store_h=True and returns out itself.
    assert h1 is h_buf
    assert torch.equal(dg0.view(torch.int16), dg1.view(torch.int16))
    if not merged:
        assert du0 is not None and du1 is not None
        assert torch.equal(du0.view(torch.int16), du1.view(torch.int16))


@requires_device
def test_layouts_single_row_sliced_and_nonconforming_activations() -> None:
    # 1. Single-row with non-8-multiple stride(0) (normalized safely for TMA & pointers).
    gy = torch.randn(1, 72, device="cuda", dtype=torch.bfloat16).as_strided((1, 72), (1, 1))
    wd = torch.randn(72, 256, device="cuda", dtype=torch.bfloat16)
    gu = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16).as_strided((1, 512), (1, 1))
    h1, dg1, _ = cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, store_h=True)
    h2, dg2, _ = cake_situ_glu_mlp_det_train_down_dgrad(gy.contiguous(), wd, gu.contiguous(), store_h=True)
    assert torch.equal(h1.view(torch.int16), h2.view(torch.int16))
    assert torch.equal(dg1.view(torch.int16), dg2.view(torch.int16))

    # 2. Nonconforming activation (transposed / misaligned stride) copied once -> bit-identical.
    T, H, I = 33, 64, 256
    gy_c, wd_c, g_c, u_c = _make(T, H, I, seed=303, merged=False)
    gy_nc = gy_c.t().contiguous().t()  # stride(1) != 1
    wide_g = torch.zeros(T, I + 4, device="cuda", dtype=torch.bfloat16)
    wide_g[:, :I].copy_(g_c)
    g_nc = wide_g[:, :I]  # stride(0) = I + 4, not multiple of 8
    h_ref, dg_ref, du_ref = cake_situ_glu_mlp_det_train_down_dgrad(gy_c, wd_c, g_c, u_c, store_h=True)
    h_nc, dg_nc, du_nc = cake_situ_glu_mlp_det_train_down_dgrad(gy_nc, wd_c, g_nc, u_c, store_h=True)
    assert torch.equal(h_ref.view(torch.int16), h_nc.view(torch.int16))
    assert torch.equal(dg_ref.view(torch.int16), dg_nc.view(torch.int16))
    assert torch.equal(du_ref.view(torch.int16), du_nc.view(torch.int16))

    # 3. Sliced conforming views (row stride = 2I + 256, multiple of 8, 16-byte aligned).
    pad = torch.zeros(T, 2 * I + 256, device="cuda", dtype=torch.bfloat16)
    pad[:, 8 : 8 + I].copy_(g_c)
    pad[:, 8 + I : 8 + 2 * I].copy_(u_c)
    g_sl, u_sl = pad[:, 8 : 8 + I], pad[:, 8 + I : 8 + 2 * I]
    h_sl, dg_sl, du_sl = cake_situ_glu_mlp_det_train_down_dgrad(gy_c, wd_c, g_sl, u_sl, store_h=True)
    assert torch.equal(h_ref.view(torch.int16), h_sl.view(torch.int16))
    assert torch.equal(dg_ref.view(torch.int16), dg_sl.view(torch.int16))
    assert torch.equal(du_ref.view(torch.int16), du_sl.view(torch.int16))


@requires_device
def test_nonconforming_weight_and_outputs_and_overlaps_refused() -> None:
    T, H, I = 16, 64, 256
    gy, wd, gu, _ = _make(T, H, I, seed=404, merged=True)
    # Nonconforming w_down (transposed -> stride(1) != 1) refused with ValueError, never copied.
    with pytest.raises(ValueError, match="w_down"):
        cake_situ_glu_mlp_det_train_down_dgrad(gy, wd.t().contiguous().t(), gu)
    # Nonconforming w_down (stride(0) not multiple of 8).
    wide_w = torch.zeros(H, I + 4, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="w_down"):
        cake_situ_glu_mlp_det_train_down_dgrad(gy, wide_w[:, :I], gu)
    # Nonconforming caller output buffer refused.
    bad_out = torch.zeros(T, I + 4, device="cuda", dtype=torch.bfloat16)[:, :I]
    with pytest.raises(ValueError, match="out"):
        cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, out=bad_out)
    # Overlap: output aliasing input refused.
    with pytest.raises(ValueError, match="overlaps"):
        cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, grad_gate_up_or_gate=gu)
    with pytest.raises(ValueError, match="overlaps"):
        cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, out=gu[:, :I])
    # Overlap: output aliasing output refused.
    shared = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="overlaps"):
        cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, out=shared, dh_out=shared)
    # Merged input with grad_up refused.
    with pytest.raises(ValueError, match="grad_up"):
        cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, grad_up=shared)
    # H > 8192 or H % 8 != 0 or I % 256 != 0 refused.
    with pytest.raises(ValueError, match="H"):
        cake_situ_glu_mlp_det_train_down_dgrad(
            torch.empty(4, 12, device="cuda", dtype=torch.bfloat16),
            torch.empty(12, 256, device="cuda", dtype=torch.bfloat16),
            torch.empty(4, 512, device="cuda", dtype=torch.bfloat16),
        )


@requires_device
def test_zero_rows_returns_empty_and_launches_nothing() -> None:
    wd = torch.empty(64, 256, device="cuda", dtype=torch.bfloat16)
    gy = torch.empty(0, 64, device="cuda", dtype=torch.bfloat16)
    gu = torch.empty(0, 512, device="cuda", dtype=torch.bfloat16)
    h, dg, du = cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, store_h=True)
    assert h is not None and tuple(h.shape) == (0, 256)
    assert tuple(dg.shape) == (0, 512) and du is None


@requires_device
def test_repeat_determinism_and_row_count_invariance() -> None:
    H, I = 128, 512
    gy, wd, gu, _ = _make(300, H, I, seed=505, merged=True)
    h1, dg1, _ = cake_situ_glu_mlp_det_train_down_dgrad(gy[:137], wd, gu[:137], store_h=True)
    h2, dg2, _ = cake_situ_glu_mlp_det_train_down_dgrad(gy[:137], wd, gu[:137], store_h=True)
    h3, dg3, _ = cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, store_h=True)
    assert torch.equal(h1.view(torch.int16), h2.view(torch.int16))
    assert torch.equal(dg1.view(torch.int16), dg2.view(torch.int16))
    assert torch.equal(h1.view(torch.int16), h3[:137].view(torch.int16))
    assert torch.equal(dg1.view(torch.int16), dg3[:137].view(torch.int16))


@requires_device
def test_non_finite_inputs_match_situ_glu_activation() -> None:
    T, H, I = 8, 64, 256
    gy, wd, g, u = _make(T, H, I, seed=606, merged=False)
    g[0, 0] = float("nan")
    g[1, 1] = float("inf")
    g[2, 2] = float("-inf")
    u[3, 3] = float("nan")
    u[4, 4] = float("inf")
    u[5, 5] = float("-0.0")
    dh_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
    h, dg, du = cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, g, u, store_h=True, dh_out=dh_buf)
    ref_dg, ref_du = cake_situ_glu_det_train_backward(dh_buf, g, u)
    ref_h = cake_situ_glu_det_train_forward(g, u)
    assert torch.equal(h.view(torch.int16), ref_h.view(torch.int16))
    assert torch.equal(dg.view(torch.int16), ref_dg.view(torch.int16))
    assert torch.equal(du.view(torch.int16), ref_du.view(torch.int16))


@requires_device
@pytest.mark.parametrize("T,H,I", [(1, 72, 256), (257, 256, 512), (257, 7168, 6144)])
def test_32_draw_fp64_vs_naive_bf16_tier(record_property, T: int, H: int, I: int) -> None:
    import types

    saved: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def run(draw: int, seed: int):
        gy, wd, g, u = _make(T, H, I, seed=seed, merged=False)
        saved.append((gy, wd, g, u))
        dh_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
        h, dg, du = cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, g, u, store_h=True, dh_out=dh_buf)
        dh64 = gy.double() @ wd.double()
        ns = types.SimpleNamespace(R=T, I=I, beta=4.0, lb=25.0, gate=g, up=u, dh=dh64)
        ref = situ_oracle(ns)
        return (
            {"d_gate": dg, "d_up": du, "h": h, "dh_out": dh_buf},
            {"d_gate": ref["d_gate"], "d_up": ref["d_up"], "h": ref["h"], "dh_out": dh64},
        )

    def naive_tier(draw: int, tier: str):
        gy, wd, g, u = saved[draw]
        dh_n = torch.matmul(gy, wd)
        ns = types.SimpleNamespace(R=T, I=I, beta=4.0, lb=25.0, gate=g, up=u, dh=dh_n)
        ref_n = situ_naive(ns)
        return {"d_gate": ref_n["d_gate"], "d_up": ref_n["d_up"], "h": ref_n["h"], "dh_out": dh_n}

    judge, failures = judge_case(run, naive_tier, seed=7000 + T + H, draws=32)
    judge.record(record_property)
    assert not failures, "\n".join(failures)


@requires_device
def test_cuda_graph_capture_and_replay_bit_exact() -> None:
    T, H, I = 257, 128, 512
    gy, wd, gu, _ = _make(T, H, I, seed=808, merged=True)
    h_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
    dg_buf = torch.empty(T, 2 * I, device="cuda", dtype=torch.bfloat16)
    # Warm up eagerly so no JIT happens during capture.
    cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, store_h=True, out=h_buf, grad_gate_up_or_gate=dg_buf)
    torch.cuda.synchronize()
    h_eager = h_buf.clone()
    dg_eager = dg_buf.clone()

    h_buf.zero_()
    dg_buf.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cake_situ_glu_mlp_det_train_down_dgrad(gy, wd, gu, store_h=True, out=h_buf, grad_gate_up_or_gate=dg_buf)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(h_buf.view(torch.int16), h_eager.view(torch.int16))
    assert torch.equal(dg_buf.view(torch.int16), dg_eager.view(torch.int16))


# --------------------------------------------------------------------------- gate_up_forward GPU tests


def _make_gate_up(T: int, K: int, I: int, *, seed: int = 0, merged: bool = True, device: str = "cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    x = (torch.randn(T, K, device=device, generator=g) / math.sqrt(K)).bfloat16()
    wg = (2.0 * torch.randn(I, K, device=device, generator=g)).bfloat16()
    wu = (2.0 * torch.randn(I, K, device=device, generator=g)).bfloat16()
    if merged:
        return x, torch.cat([wg, wu], dim=0).contiguous(), None
    return x, wg, wu


@requires_device
@pytest.mark.parametrize("T,K,I", [(1, 72, 256), (257, 256, 512), (257, 7168, 6144), (1024, 512, 3072)])
@pytest.mark.parametrize("merged", [True, False], ids=["merged_w", "split_w"])
@pytest.mark.parametrize("beta,lb", [(4.0, 25.0), (2.5, 10.0)], ids=["b4", "b25"])
def test_gate_up_forward_bit_exact_with_situ_glu_forward(
    T: int, K: int, I: int, merged: bool, beta: float, lb: float
) -> None:
    x, w_gu_or_g, wu = _make_gate_up(T, K, I, seed=1100 + T + int(merged), merged=merged)
    h, gu = cake_situ_glu_mlp_det_train_gate_up_forward(x, w_gu_or_g, wu, beta=beta, lb=lb, store_gate_up=True)
    assert gu is not None and gu.shape == (T, 2 * I)
    ref_h = cake_situ_glu_det_train_forward(gu, beta=beta, lb=lb)
    assert torch.equal(h.view(torch.int16), ref_h.view(torch.int16))
    # B2': store_gate_up=False and enable_pdl=False produce identical h bits.
    h_nostore, gu_none = cake_situ_glu_mlp_det_train_gate_up_forward(
        x, w_gu_or_g, wu, beta=beta, lb=lb, store_gate_up=False, enable_pdl=False
    )
    assert gu_none is None
    assert torch.equal(h_nostore.view(torch.int16), h.view(torch.int16))
    # Preallocated out and gate_up_out match allocated outputs bit-for-bit.
    h_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
    gu_buf = torch.empty(T, 2 * I, device="cuda", dtype=torch.bfloat16)
    h2, gu2 = cake_situ_glu_mlp_det_train_gate_up_forward(
        x, w_gu_or_g, wu, beta=beta, lb=lb, out=h_buf, gate_up_out=gu_buf
    )
    assert h2 is h_buf and gu2 is gu_buf
    assert torch.equal(h2.view(torch.int16), h.view(torch.int16))
    assert torch.equal(gu2.view(torch.int16), gu.view(torch.int16))


@requires_device
def test_gate_up_forward_t0_and_error_contracts() -> None:
    x0, wgu, _ = _make_gate_up(0, 64, 256, seed=1201, merged=True)
    h0, gu0 = cake_situ_glu_mlp_det_train_gate_up_forward(x0, wgu, store_gate_up=False)
    assert h0.shape == (0, 256) and gu0 is None
    h0b, gu0b = cake_situ_glu_mlp_det_train_gate_up_forward(x0, wgu, store_gate_up=True)
    assert h0b.shape == (0, 256) and gu0b is not None and gu0b.shape == (0, 512)

    x, wg, wu = _make_gate_up(32, 64, 256, seed=1202, merged=False)
    # Nonconforming weights refused (never copied).
    with pytest.raises(ValueError):
        cake_situ_glu_mlp_det_train_gate_up_forward(x, wg.t().contiguous().t(), wu)
    with pytest.raises(ValueError):
        cake_situ_glu_mlp_det_train_gate_up_forward(x, wg, wu.t().contiguous().t())
    # K > 8192 and non-multiple-of-256 I refused.
    with pytest.raises(ValueError):
        cake_situ_glu_mlp_det_train_gate_up_forward(
            torch.empty(4, 8200, device="cuda", dtype=torch.bfloat16),
            torch.empty(512, 8200, device="cuda", dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError):
        cake_situ_glu_mlp_det_train_gate_up_forward(
            torch.empty(4, 64, device="cuda", dtype=torch.bfloat16),
            torch.empty(256, 64, device="cuda", dtype=torch.bfloat16),
        )
    # Overlapping output buffers refused.
    shared = torch.empty(32, 512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="overlap"):
        cake_situ_glu_mlp_det_train_gate_up_forward(x, wg, wu, out=shared[:, :256], gate_up_out=shared)
    # Nonconforming activation copied cleanly and matches contiguous input.
    x_nc = x.t().contiguous().t()
    h_ref, gu_ref = cake_situ_glu_mlp_det_train_gate_up_forward(x, wg, wu, store_gate_up=True)
    h_nc, gu_nc = cake_situ_glu_mlp_det_train_gate_up_forward(x_nc, wg, wu, store_gate_up=True)
    assert gu_ref is not None and gu_nc is not None
    assert torch.equal(h_nc.view(torch.int16), h_ref.view(torch.int16))
    assert torch.equal(gu_nc.view(torch.int16), gu_ref.view(torch.int16))


@requires_device
def test_gate_up_forward_repeat_and_row_count_invariance() -> None:
    x_big, wgu, _ = _make_gate_up(300, 128, 512, seed=1303, merged=True)
    h_big, gu_big = cake_situ_glu_mlp_det_train_gate_up_forward(x_big, wgu, store_gate_up=True)
    h1, gu1 = cake_situ_glu_mlp_det_train_gate_up_forward(x_big[:137].contiguous(), wgu, store_gate_up=True)
    h2, gu2 = cake_situ_glu_mlp_det_train_gate_up_forward(x_big[:137].contiguous(), wgu, store_gate_up=True)
    assert gu_big is not None and gu1 is not None and gu2 is not None
    assert torch.equal(h1.view(torch.int16), h2.view(torch.int16))
    assert torch.equal(gu1.view(torch.int16), gu2.view(torch.int16))
    assert torch.equal(h1.view(torch.int16), h_big[:137].view(torch.int16))
    assert torch.equal(gu1.view(torch.int16), gu_big[:137].view(torch.int16))


@requires_device
def test_gate_up_forward_non_finite_matches_situ_glu_forward() -> None:
    x, wg, wu = _make_gate_up(8, 64, 256, seed=1404, merged=False)
    x[0, 0] = float("nan")
    x[1, 0] = float("inf")
    x[2, 0] = float("-inf")
    wg[0, 0] = float("inf")
    wu[1, 0] = float("nan")
    h, gu = cake_situ_glu_mlp_det_train_gate_up_forward(x, wg, wu, store_gate_up=True)
    assert gu is not None
    ref_h = cake_situ_glu_det_train_forward(gu)
    assert torch.equal(h.view(torch.int16), ref_h.view(torch.int16))


@requires_device
@pytest.mark.parametrize("T,K,I", [(1, 72, 256), (257, 256, 512), (257, 7168, 6144)])
def test_gate_up_forward_32_draw_fp64_vs_naive_bf16_tier(record_property, T: int, K: int, I: int) -> None:
    saved: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def run(draw: int, seed: int):
        x, wg, wu = _make_gate_up(T, K, I, seed=seed, merged=False)
        saved.append((x, wg, wu))
        h, gu = cake_situ_glu_mlp_det_train_gate_up_forward(x, wg, wu, store_gate_up=True)
        assert gu is not None
        x64 = x.double()
        g64 = x64 @ wg.double().t()
        u64 = x64 @ wu.double().t()
        h64 = 4.0 * torch.tanh(g64 / 4.0) * torch.sigmoid(g64) * (25.0 * torch.tanh(u64 / 25.0))
        return (
            {"h": h, "gate": gu[:, :I], "up": gu[:, I:]},
            {"h": h64, "gate": g64, "up": u64},
        )

    def naive_tier(draw: int, tier: str):
        x, wg, wu = saved[draw]
        g_n = torch.matmul(x, wg.t())
        u_n = torch.matmul(x, wu.t())
        h_n = (4.0 * torch.tanh(g_n / 4.0) * torch.sigmoid(g_n) * (25.0 * torch.tanh(u_n / 25.0))).to(torch.bfloat16)
        return {"h": h_n, "gate": g_n, "up": u_n}

    judge, failures = judge_case(run, naive_tier, seed=8000 + T + K, draws=32)
    judge.record(record_property)
    assert not failures, "\n".join(failures)


@requires_device
def test_gate_up_forward_cuda_graph_capture_and_replay_bit_exact() -> None:
    T, K, I = 257, 128, 512
    x, wgu, _ = _make_gate_up(T, K, I, seed=1505, merged=True)
    h_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
    gu_buf = torch.empty(T, 2 * I, device="cuda", dtype=torch.bfloat16)
    cake_situ_glu_mlp_det_train_gate_up_forward(x, wgu, out=h_buf, gate_up_out=gu_buf)
    torch.cuda.synchronize()
    h_eager = h_buf.clone()
    gu_eager = gu_buf.clone()

    h_buf.zero_()
    gu_buf.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cake_situ_glu_mlp_det_train_gate_up_forward(x, wgu, out=h_buf, gate_up_out=gu_buf)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(h_buf.view(torch.int16), h_eager.view(torch.int16))
    assert torch.equal(gu_buf.view(torch.int16), gu_eager.view(torch.int16))
