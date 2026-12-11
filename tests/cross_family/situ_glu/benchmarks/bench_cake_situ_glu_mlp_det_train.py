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

Same-GPU interleaved benchmark for ``cake_situ_glu_mlp_det_train``
(``gate_up_forward`` and ``down_dgrad``) against BOTH baselines required by
the Cake benchmark policy:
1. Unfused Cake baseline (``cake_dense_gemm_det_train_projection_forward`` +
   ``cake_situ_glu_det_train_forward`` for ``gate_up_forward``;
   ``cake_dense_gemm_det_train_projection_dgrad`` +
   ``cake_situ_glu_det_train_backward[_recompute]`` for ``down_dgrad``).
2. Non-Cake baseline (``torch.matmul`` + ``torch.compile`` PyTorch SiTU-GLU).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

import torch

from cake_pplx.cake_dense_gemm_det_train import (
    cake_dense_gemm_det_train_projection_dgrad,
    cake_dense_gemm_det_train_projection_forward,
)
from cake_pplx.cake_situ_glu_det_train import (
    cake_situ_glu_det_train_backward,
    cake_situ_glu_det_train_backward_recompute,
    cake_situ_glu_det_train_forward,
)
from cake_pplx.cake_situ_glu_mlp_det_train import (
    cake_situ_glu_mlp_det_train_down_dgrad,
    cake_situ_glu_mlp_det_train_gate_up_forward,
)

GATE_UP_CASES = [
    (1024, 7168, 6144, "merged", False),
    (1024, 7168, 6144, "merged", True),
    (1024, 7168, 6144, "split", True),
    (4096, 7168, 6144, "merged", False),
    (4096, 7168, 6144, "merged", True),
    (16380, 7168, 6144, "merged", False),
    (16380, 7168, 6144, "merged", True),
    (16380, 7168, 6144, "split", True),
    (16380, 7168, 33792, "merged", False),
    (16380, 7168, 33792, "merged", True),
    (16380, 7168, 33792, "split", True),
]

DEFAULT_CASES = [
    (1024, 7168, 6144, "split", False),
    (1024, 7168, 6144, "merged", False),
    (1024, 7168, 6144, "split", True),
    (1024, 7168, 6144, "merged", True),
    (4096, 7168, 6144, "split", False),
    (4096, 7168, 6144, "merged", True),
    (16380, 7168, 6144, "split", False),
    (16380, 7168, 6144, "merged", False),
    (16380, 7168, 6144, "split", True),
    (16380, 7168, 6144, "merged", True),
    (16380, 7168, 33792, "split", False),
    (16380, 7168, 33792, "merged", False),
    (16380, 7168, 33792, "split", True),
    (16380, 7168, 33792, "merged", True),
]


def _situ_fwd_eager(g: torch.Tensor, u: torch.Tensor, beta: float, lb: float):
    gf = g.float()
    uf = u.float()
    return (beta * torch.tanh(gf / beta) * torch.sigmoid(gf) * (lb * torch.tanh(uf / lb))).bfloat16()


def _situ_bwd_eager(dh: torch.Tensor, g: torch.Tensor, u: torch.Tensor, beta: float, lb: float):
    gf = g.float()
    uf = u.float()
    df = dh.float()
    s = torch.sigmoid(gf)
    tg = torch.tanh(gf / beta)
    tu = torch.tanh(uf / lb)
    a = beta * tg * s
    up_val = lb * tu
    dg = df * up_val * ((1.0 - tg * tg) * s + a * (1.0 - s))
    du = df * a * (1.0 - tu * tu)
    return dg.bfloat16(), du.bfloat16()


def _situ_ckpt_eager(dh: torch.Tensor, g: torch.Tensor, u: torch.Tensor, beta: float, lb: float):
    gf = g.float()
    uf = u.float()
    df = dh.float()
    s = torch.sigmoid(gf)
    tg = torch.tanh(gf / beta)
    tu = torch.tanh(uf / lb)
    a = beta * tg * s
    up_val = lb * tu
    h = (a * up_val).bfloat16()
    dg = df * up_val * ((1.0 - tg * tg) * s + a * (1.0 - s))
    du = df * a * (1.0 - tu * tu)
    return h, dg.bfloat16(), du.bfloat16()


def _nvml_snap() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        p = [x.strip() for x in out.split(",")]
        return {"sm_mhz": float(p[0]), "power_w": float(p[1]), "temp_c": float(p[2])}
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("gate_up_fwd", "down_dgrad", "both"), default="both")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--compile", action="store_true", help="Use torch.compile for non-Cake activation baseline")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import os
    import shutil

    if args.compile and not os.environ.get("TRITON_PTXAS_PATH"):
        ptxas = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
        if Path(ptxas).is_file():
            os.environ["TRITON_PTXAS_PATH"] = ptxas

    gpu = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    use_compile = args.compile
    print(f"ENV gpu={gpu} cap={cap} torch={torch.__version__} compile={use_compile} ptxas={os.environ.get('TRITON_PTXAS_PATH')}")

    fwd_ref = torch.compile(_situ_fwd_eager) if use_compile else _situ_fwd_eager
    bwd_ref = torch.compile(_situ_bwd_eager) if use_compile else _situ_bwd_eager
    ckpt_ref = torch.compile(_situ_ckpt_eager) if use_compile else _situ_ckpt_eager
    torch_mode = "compile" if use_compile else "eager"

    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")

    def flush_l2():
        l2_buf.zero_()

    def capture_graph(fn) -> torch.cuda.CUDAGraph:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g

    def time_one(fn) -> float:
        flush_l2()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1000.0

    rows = []
    if args.stage in ("gate_up_fwd", "both"):
        for T, K, I, w_layout, store_gu in GATE_UP_CASES:
            merged_w = w_layout == "merged"
            gen = torch.Generator(device="cuda").manual_seed(42)
            x = (torch.randn(T, K, device="cuda", generator=gen) / math.sqrt(K)).bfloat16()
            wg = (2.0 * torch.randn(I, K, device="cuda", generator=gen)).bfloat16()
            wu = (2.0 * torch.randn(I, K, device="cuda", generator=gen)).bfloat16()
            wgu = torch.cat([wg, wu], dim=0).contiguous()
            wgu_t = wgu.t()
            h_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
            gu_buf = torch.empty(T, 2 * I, device="cuda", dtype=torch.bfloat16)

            def run_cake_unfused_gu():
                cake_dense_gemm_det_train_projection_forward(x, wgu, out=gu_buf)
                cake_situ_glu_det_train_forward(gu_buf, out=h_buf)

            def run_cake_fused_gu():
                cake_situ_glu_mlp_det_train_gate_up_forward(
                    x,
                    wgu if merged_w else wg,
                    None if merged_w else wu,
                    out=h_buf,
                    store_gate_up=store_gu,
                    gate_up_out=gu_buf if store_gu else None,
                )

            def run_torch_gu():
                torch.matmul(x, wgu_t, out=gu_buf)
                fwd_ref(gu_buf[:, :I], gu_buf[:, I:], 4.0, 25.0)

            try:
                run_torch_gu()
                torch.cuda.synchronize()
            except Exception as exc:
                print(f"WARN torch.compile failed on {cap}: {type(exc).__name__}; falling back to eager PyTorch", flush=True)
                fwd_ref, bwd_ref, ckpt_ref, torch_mode = _situ_fwd_eager, _situ_bwd_eager, _situ_ckpt_eager, "eager"
                run_torch_gu()
                torch.cuda.synchronize()

            g_u_cake = capture_graph(run_cake_unfused_gu)
            g_f_cake = capture_graph(run_cake_fused_gu)
            g_u_torch = capture_graph(run_torch_gu)
            arms = [
                ("U_cake", g_u_cake.replay),
                ("F_cake", g_f_cake.replay),
                ("U_torch", g_u_torch.replay),
                ("U_cake2", g_u_cake.replay),
                ("F_eager", run_cake_fused_gu),
                ("U_eager", run_cake_unfused_gu),
            ]
            samp = {k: [] for k, _ in arms}
            n_rounds = min(args.rounds, 6) if I >= 16384 else args.rounds
            n_reps = min(args.reps, 3) if I >= 16384 else args.reps
            for r in range(n_rounds):
                for k, fn in (arms if r % 2 == 0 else list(reversed(arms))):
                    samp[k].append(statistics.median([time_one(fn) for _ in range(n_reps)]))
                    if I >= 16384:
                        time.sleep(0.05)
            med = {k: statistics.median(v) for k, v in samp.items()}
            snap = _nvml_snap()
            rec = {
                "stage": "gate_up_fwd",
                "gpu": gpu,
                "cap": list(cap),
                "torch_mode": torch_mode,
                "T": T,
                "K": K,
                "I": I,
                "w_layout": w_layout,
                "store_gu": store_gu,
                "u_cake_us": round(med["U_cake"], 1),
                "f_cake_us": round(med["F_cake"], 1),
                "u_torch_us": round(med["U_torch"], 1),
                "u2_u": round(med["U_cake2"] / med["U_cake"], 4),
                "vs_cake": round(med["U_cake"] / med["F_cake"], 3),
                "vs_torch": round(med["U_torch"] / med["F_cake"], 3),
                "f_eager_us": round(med["F_eager"], 1),
                "u_eager_us": round(med["U_eager"], 1),
                "vs_cake_eager": round(med["U_eager"] / med["F_eager"], 3),
                "nvml": snap,
            }
            rows.append(rec)
            print(
                f"GU_ROW T={T:5d} I={I:5d} {w_layout:6s} gu={int(store_gu)} | "
                f"GPU: U_cake={rec['u_cake_us']:6.1f} (U2/U={rec['u2_u']:.4f}) U_torch={rec['u_torch_us']:6.1f}({torch_mode}) "
                f"F_cake={rec['f_cake_us']:6.1f} vsCake={rec['vs_cake']:.3f}x vsTorch={rec['vs_torch']:.3f}x | "
                f"EAGER: U={rec['u_eager_us']:6.1f} F={rec['f_eager_us']:6.1f} ({rec['vs_cake_eager']:.3f}x)",
                flush=True,
            )
            del g_u_cake, g_f_cake, g_u_torch, x, wg, wu, wgu, wgu_t, h_buf, gu_buf
            torch.cuda.empty_cache()

    if args.stage in ("down_dgrad", "both"):
        for T, H, I, layout, store_h in DEFAULT_CASES:
            merged = layout == "merged"
            gen = torch.Generator(device="cuda").manual_seed(42)
            gy = (torch.randn(T, H, device="cuda", generator=gen) / math.sqrt(H)).bfloat16()
            wd = torch.randn(H, I, device="cuda", generator=gen).bfloat16()
            gate = (2.0 * torch.randn(T, I, device="cuda", generator=gen)).bfloat16()
            up = (2.0 * torch.randn(T, I, device="cuda", generator=gen)).bfloat16()
            g_or_gu = torch.cat([gate, up], dim=1).contiguous() if merged else gate
            u_arg = None if merged else up
            # Pre-allocate buffers so timing isolates kernel execution (no allocator jitter).
            dh_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16)
            h_buf = torch.empty(T, I, device="cuda", dtype=torch.bfloat16) if store_h else None
            dg_buf = torch.empty(T, 2 * I if merged else I, device="cuda", dtype=torch.bfloat16)
            du_buf = None if merged else torch.empty(T, I, device="cuda", dtype=torch.bfloat16)

            def run_cake_unfused():
                cake_dense_gemm_det_train_projection_dgrad(gy, wd, out=dh_buf)
                if store_h:
                    cake_situ_glu_det_train_backward_recompute(
                        dh_buf, g_or_gu, u_arg, out=h_buf, grad_gate_up_or_gate=dg_buf, grad_up=du_buf
                    )
                else:
                    cake_situ_glu_det_train_backward(
                        dh_buf, g_or_gu, u_arg, grad_gate_up_or_gate=dg_buf, grad_up=du_buf
                    )

            def run_cake_fused():
                cake_situ_glu_mlp_det_train_down_dgrad(
                    gy, wd, g_or_gu, u_arg, store_h=store_h, out=h_buf, grad_gate_up_or_gate=dg_buf, grad_up=du_buf
                )

            g_view = g_or_gu[:, :I] if merged else gate
            u_view = g_or_gu[:, I:] if merged else up

            def run_torch_baseline():
                torch.matmul(gy, wd, out=dh_buf)
                if store_h:
                    ckpt_ref(dh_buf, g_view, u_view, 4.0, 25.0)
                else:
                    bwd_ref(dh_buf, g_view, u_view, 4.0, 25.0)

            # Warm up & fall back to eager PyTorch if Triton/inductor fails on this arch (e.g. sm_107a).
            try:
                run_torch_baseline()
                torch.cuda.synchronize()
            except Exception as exc:
                print(
                    f"WARN torch.compile failed on {cap}: {type(exc).__name__}; falling back to eager PyTorch",
                    flush=True,
                )
                bwd_ref, ckpt_ref, torch_mode = _situ_bwd_eager, _situ_ckpt_eager, "eager"
                run_torch_baseline()
                torch.cuda.synchronize()

            # Measure GPU-only time via CUDA Graph replay (zero Python dispatch bubble) AND eager dispatch time.
            g_u_cake = capture_graph(run_cake_unfused)
            g_f_cake = capture_graph(run_cake_fused)
            g_u_torch = capture_graph(run_torch_baseline)

            arms = [
                ("U_cake", g_u_cake.replay),
                ("F_cake", g_f_cake.replay),
                ("U_torch", g_u_torch.replay),
                ("U_cake2", g_u_cake.replay),
                ("F_eager", run_cake_fused),
                ("U_eager", run_cake_unfused),
            ]
            samp = {k: [] for k, _ in arms}
            n_rounds = min(args.rounds, 6) if I >= 16384 else args.rounds
            n_reps = min(args.reps, 3) if I >= 16384 else args.reps
            for r in range(n_rounds):
                for k, fn in (arms if r % 2 == 0 else list(reversed(arms))):
                    samp[k].append(statistics.median([time_one(fn) for _ in range(n_reps)]))
                    if I >= 16384:
                        time.sleep(0.05)
            med = {k: statistics.median(v) for k, v in samp.items()}
            snap = _nvml_snap()
            rec = {
                "stage": "down_dgrad",
                "gpu": gpu,
                "cap": list(cap),
                "torch_mode": torch_mode,
                "T": T,
                "H": H,
                "I": I,
                "layout": layout,
                "store_h": store_h,
                "u_cake_us": round(med["U_cake"], 1),
                "f_cake_us": round(med["F_cake"], 1),
                "u_torch_us": round(med["U_torch"], 1),
                "u2_u": round(med["U_cake2"] / med["U_cake"], 4),
                "vs_cake": round(med["U_cake"] / med["F_cake"], 3),
                "vs_torch": round(med["U_torch"] / med["F_cake"], 3),
                "f_eager_us": round(med["F_eager"], 1),
                "u_eager_us": round(med["U_eager"], 1),
                "vs_cake_eager": round(med["U_eager"] / med["F_eager"], 3),
                "nvml": snap,
            }
            rows.append(rec)
            print(
                f"ROW T={T:5d} I={I:5d} {layout:6s} h={int(store_h)} | "
                f"GPU: U_cake={rec['u_cake_us']:6.1f} (U2/U={rec['u2_u']:.4f}) U_torch={rec['u_torch_us']:6.1f}({torch_mode}) "
                f"F_cake={rec['f_cake_us']:6.1f} vsCake={rec['vs_cake']:.3f}x vsTorch={rec['vs_torch']:.3f}x | "
                f"EAGER: U={rec['u_eager_us']:6.1f} F={rec['f_eager_us']:6.1f} ({rec['vs_cake_eager']:.3f}x)",
                flush=True,
            )
            del g_u_cake, g_f_cake, g_u_torch, gy, wd, gate, up, g_or_gu, dh_buf, h_buf, dg_buf, du_buf
            torch.cuda.empty_cache()

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
    print("BENCH DONE")


if __name__ == "__main__":
    main()
