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

Warm eager forward + backward on one GPU, with explicit FP32 dW. Run or resume:

    python benchmarks/bench_policy_variants.py --json policy.json

CUDA events span the pair. Wall time includes event recording and synchronization.
Peak allocation includes the outputs and saved state. Each row's baseline allocation
is measured after warmup with only that variant's inputs resident.
"""

import argparse
import json
import math
import socket
import statistics
import time
from pathlib import Path

import torch

from cake_pplx._backends.cake_lm_head_det_train import cake_backend_opt_in as backend

H, V = 5120, 129280
KS = (32, 1024)
SEED = 12345


def variants():
    yield "policy", 4096, 0, None
    for k in KS:
        for mode in ("masked", "truncated"):
            yield "policy_centered", 4096, k, mode
    # Equal row count, equal logit bytes, then equal FP32 logits + BF16 dZ
    # against one reusable BF16 buffer (floor(4096 * 2 / 6) = 1365).
    for chunk in (4096, 2048, 1365):
        yield "fp32", chunk, 0, None


def inputs(rows, progress):
    """Sample labels and both nested captures from one noisy rollout per row."""
    gen = torch.Generator(device="cuda").manual_seed(SEED + rows)
    X = torch.randn((rows, H), generator=gen, device="cuda", dtype=torch.bfloat16)
    W = torch.randn((V, H), generator=gen, device="cuda", dtype=torch.bfloat16)
    W.mul_(8 / math.sqrt(H))
    weights = torch.rand(rows, generator=gen, device="cuda") + 0.5
    weights[::2].neg_()
    weights.div_(rows)
    labels = torch.empty(rows, device="cuda", dtype=torch.int64)
    infer = torch.empty_like(weights)
    ids = torch.empty((rows, max(KS)), dtype=torch.int32, device="cpu")
    logq = torch.empty_like(ids, dtype=torch.float32)
    tails = {k: torch.empty(rows, device="cpu") for k in KS}
    over = 0
    for start in range(0, rows, 512):
        sl = slice(start, start + 512)
        z = (X[sl] @ W.T).float()
        noise = torch.randn(z.shape, generator=gen, device="cuda")
        qlog = z.add(noise, alpha=0.3).log_softmax(-1)
        q = qlog.exp()
        y = torch.multinomial(q, 1, generator=gen)
        labels[sl] = y[:, 0]
        infer[sl] = qlog.gather(1, y)[:, 0]
        top, index = qlog.topk(max(KS))
        ids[sl], logq[sl] = index.int().cpu(), top.cpu()
        for k in KS:
            q.scatter_(1, index[:, :k], 0.0)
            tails[k][sl] = q.sum(-1).clamp_max_(1).cpu()
        lp = z.log_softmax(-1).gather(1, y)[:, 0]
        over += int((lp - infer[sl] > math.log(2)).sum())
        if progress:
            progress.touch()
    return (X, W, labels, infer, weights), (ids, logq, tails), over


def saved_bytes(tensor):
    if tensor is None:
        return {"logical": 0, "retained": 0}
    return {
        "logical": tensor.numel() * tensor.element_size(),
        "retained": tensor.untyped_storage().nbytes(),
    }


def quartiles(samples):
    q1, median, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return {"q1": q1, "median": median, "q3": q3, "samples": samples}


def measure(data, captures, variant, args):
    X, W, labels, infer, weights = data
    name, chunk, k, mode = variant
    opts = {
        "objective": "policy_centered" if k else "policy",
        "infer_logp": infer,
        "loss_weights": weights,
        "chunk_size": chunk,
        "memory_mode": "fast",
        "num_valid_rows": X.size(0),
        "fuse_dw_cast": True,
        "need_dx": True,
        "need_dw": True,
        "grad_weight_dtype": torch.float32,
        "return_logp": True,
    }
    if k:
        ids, logq, tails = captures
        opts.update(
            ratio_weight=mode,
            topk_ids=ids[:, :k].contiguous().cuda(),
            topk_infer_logp=logq[:, :k].contiguous().cuda(),
            tail_infer_prob=tails[k].cuda(),
        )
    if name == "fp32":
        opts["fp32_logits"] = True
    grad = weights.new_ones(())
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    gpu_ms, wall_ms = [], []
    torch.cuda.synchronize()
    for i in range(-args.warmup, args.steps):
        if i == 0:
            resident = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        begin.record()
        state = backend.forward_loss(X, W, labels, **opts)
        dx, dw = state.backward(grad, grad_weight_dtype=torch.float32)
        end.record()
        end.synchronize()
        elapsed = (time.perf_counter() - t0) * 1e3
        if i >= 0:
            gpu_ms.append(begin.elapsed_time(end))
            wall_ms.append(elapsed)
        if i == 0:
            saved = {
                key: saved_bytes(getattr(state, key)) for key in ("dz_last", "dw_acc")
            }
            assert dx.dtype == torch.bfloat16 and dw.dtype == torch.float32
        del state, dx, dw
        if args.progress:
            args.progress.touch()
    peak = torch.cuda.max_memory_allocated()
    return {
        "host": socket.gethostname(),
        "rows": X.size(0),
        "variant": name,
        "chunk": chunk,
        "k": k,
        "ratio_weight": mode,
        "gpu_ms": quartiles(gpu_ms),
        "wall_ms": quartiles(wall_ms),
        "resident_bytes": resident,
        "peak_bytes": peak,
        "peak_above_inputs_bytes": peak - resident,
        "capture_bytes": X.size(0) * (8 * k + 4) if k else 0,
        "mean_tail": float(tails[k].mean()) if k else None,
        "logits_chunk_bytes": min(chunk, X.size(0)) * V * (4 if name == "fp32" else 2),
        "saved_bytes": saved,
    }


def run_shape(rows, output, args):
    results = output["results"]
    pending = {}
    for variant in variants():
        name, chunk, k, mode = variant
        key = f"{rows}/{name}/{chunk}" + (f"/{k}/{mode}" if k else "")
        if key not in results:
            pending[key] = variant
    if not pending:
        return
    data, captures, over = inputs(rows, args.progress)
    for key, variant in pending.items():
        print(f"Measuring {key}", flush=True)
        row = measure(data, captures, variant, args)
        row["sampled_over_cap_bf16"] = over
        results[key] = row
        base = results[f"{rows}/policy/4096"]
        row["time_over_default"] = row["gpu_ms"]["median"] / base["gpu_ms"]["median"]
        row["time_delta_ms"] = row["gpu_ms"]["median"] - base["gpu_ms"]["median"]
        row["peak_delta_bytes"] = (
            row["peak_above_inputs_bytes"] - base["peak_above_inputs_bytes"]
        )
        tmp = args.json.with_name(args.json.name + ".tmp")
        tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.json)
        print(
            f"{key} {row['gpu_ms']['median']:.3f} ms ({row['time_over_default']:.3f}x) "
            f"{row['peak_above_inputs_bytes'] / 2**30:.3f} GiB above inputs",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", type=Path, required=True, help="resumable results file"
    )
    parser.add_argument(
        "--progress", type=Path, help="touch on input and step completion"
    )
    parser.add_argument("--rows", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 2 or min(args.rows) < 1:
        parser.error(
            "require positive rows, at least one warmup and two measured steps"
        )
    config = {
        "gpu": torch.cuda.get_device_name(),
        "sm": list(torch.cuda.get_device_capability()),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "hidden": H,
        "vocab": V,
        "seed": SEED,
        "warmup": args.warmup,
        "steps": args.steps,
        "mode": "fast",
        "fp32_dw": True,
    }
    output = {"config": config, "results": {}}
    if args.json.exists() and args.json.stat().st_size:
        output = json.loads(args.json.read_text())
        if output["config"] != config:
            parser.error("different benchmark configuration, use another --json path")
    for rows in args.rows:
        run_shape(rows, output, args)


if __name__ == "__main__":
    main()
