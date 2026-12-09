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

Benchmark of the Cake SiLU-gated RMSNorm training kernels
(``RMSNorm(x) * w * SiLU(z)`` over ``[T, H, 128]``) of the non-deterministic
package (``cake_pplx.cake_rmsnorm_silu_gate_nondet_train``: a forward with
approximate FP32 intrinsics, and one backward kernel: past its one-cluster
bands, in its fused bands (a BF16 weight gradient, and an FP32 one past 64
and up to 1500 rows per SM on SM100 and SM103, and since version 0.2.22 up
to 2000 on SM107, its packed rows below 1536), the deterministic package's
fused backward's schedule and row arithmetic adding FP32 runs of rows into
FP32 words and the CTAs' FP32 column sums into FP32 replicas with FP32
atomic adds, and past those bands, and for an FP32 weight gradient past 512
rows elsewhere, its copy of the deterministic package's backward) beside the
deterministic package
(``cake_pplx.cake_rmsnorm_silu_gate_det_train``: its one-kernel backward with
FP32 chunk words added exactly in fixed point), each called through its own
public entry points.

Every row times, for both modes, on identical generated inputs:

- ``fwd``: one forward call (preallocated output);
- ``bwd``: one backward call into a BF16 weight gradient, the final weight
  gradient included (the last CTA of either backward), with a preallocated
  caller workspace;
- ``ckpt``: the activation-checkpointed step through autograd,
  ``torch.utils.checkpoint(cake_rmsnorm_silu_gate_nondet, ..., use_reentrant=False)``
  then the backward (which replays the forward): ``2 * fwd + bwd`` measured.

Each package picks its kernels from the rows and the SM count.  The
non-deterministic forward of packed rows (the benchmark's inputs) runs its
32-lane tiny forward up to 4 rows per SM on SM100 and 12 on SM103, its tiny
forward from there up to 36 rows per SM on SM100 and SM103 and up to 65 on
SM107 (but the short forward from 17 to 32 rows,
``cake_jit.FORWARD_TINY_GAP``), and past that its mid, long, extra-long or
pipelined forward (its copy of the deterministic forward; since version 0.2.21
in some bands of SM100, SM103 and SM107 the deterministic package's forward
build with that package's gate) by bands of rows per SM
(``cake_jit.FORWARD_BANDS``; since version 0.2.21 on SM103 and SM107
``cake_jit.PACKED_CONT_FORWARD_BANDS``).
Its backward runs one CTA or one cluster of 16 CTAs for few rows, else one
kernel by bands of rows per SM (``cake_jit.BACKWARD_BANDS``).  A BF16 weight
gradient (the one timed here) runs the solo backward (one CTA, the bits of the
repeatable backward) up to 16 rows, the short backward (one cluster, a
fixed-order FP32 sum) from there up to 256 rows and, on SM100 and SM107, the
exact tiny backward (one cluster, a fixed-order FP32 sum of its own) up to 512
rows.  Past that, on
SM100 and SM103, it runs the fused backward (256-thread CTAs of 16-row blocks,
at most 4 per SM) up to 6000 rows per SM and the repeatable backward (its copy
of the deterministic package's backward, the same grid; its ``dw`` repeats its
bits) past it; on SM107 the repeatable backward up to 64 rows per SM, the
fused backward up to 2000 and the repeatable backward past it.  From 2560 rows
per SM on SM100 and SM103 and 1536 on SM107 packed rows run the repeatable
backward's long program (its copy of the deterministic package's look-ahead
program, the same bits; ``cake_jit.LONG_BACKWARD_ROWS_PER_SM``), in the fused
band too (``cake_jit.PACKED_LONG_BANDS``), so no packed row past the fused
band runs the repeatable backward itself.
An FP32 weight gradient runs the exact tiny backward up to 512 rows and the
repeatable backward of an FP32 weight gradient (its copy of the
deterministic package's FP32 backward) past that, but on SM100 and SM103 its
fused backward (the BF16 one's build with an FP32 weight gradient) past 64
and up to 1500 rows per SM, and the repeatable backward's long program on
packed rows from the same cuts.  At
``--heads 48`` the default token counts reach every forward kernel of packed
rows that a band of a 148-SM B200 runs but the mid one (86 to 160 rows per
SM, 263 to 493 tokens) and the extra-long one (401 to 520 rows per SM, 1234
to 1603 tokens), and every BF16 backward kernel that a band of it runs on
packed rows but the solo one (up to 16 rows).

Timing uses CUPTI kernel activity with a cold L2 (``torch.profiler``, 100
calls after 10 warm-up calls); each stage reports
the median and, as its variation, the samples' minimum, maximum and coefficient
of variation; ``speedup`` is the deterministic median over the
non-deterministic one.  Memory columns report the bytes autograd keeps for the backward
(``saved``, retained between forward and backward), the peak allocation of one
autograd forward plus backward beyond the inputs (``peak``, outputs included),
the backward's temporary allocation with preallocated outputs and no caller
workspace (``temp``; the zero-filled ``torch.uint8`` workspaces that
non-deterministic calls without a caller workspace keep, one per device,
stream and kernel that takes one and a reserve per device, come from the calls before it) and
the caller workspace of each mode (``workspace``: the non-deterministic one
29192 bytes on SM100 and SM103 and 36360 on SM107, whatever the rows).  Output
columns report, for each mode on its own, the error of ``y``, ``dx``, ``dz``
and the BF16 ``dw`` against a float64 reference computed from the BF16 inputs
(the L2 norm and the largest magnitude of the difference), and the number of
distinct ``dw`` bit patterns over ``--repeats`` backward calls (1 for the
deterministic package; 1 for the non-deterministic package too, except where
it runs the fused backward (in its fused band below the long program's cut, on
the benchmark's packed rows), whose BF16 ``dw``'s last bits may vary from run
to run, so the count may exceed 1).  No column compares the outputs of the two
modes.

Example::

    python benchmarks/bench_cake_rmsnorm_silu_gate_nondet_train.py --tokens 30193 32737 32388 --heads 48
    python benchmarks/bench_cake_rmsnorm_silu_gate_nondet_train.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from typing import Callable, Optional

import torch
import torch.utils.checkpoint

import cake_pplx.cake_rmsnorm_silu_gate_det_train as det
import cake_pplx.cake_rmsnorm_silu_gate_nondet_train as nd

D = 128
# Each mode's entry points: the deterministic package's ``det`` names and the
# non-deterministic package's ``nondet`` names.
API = {
    "deterministic": {
        "forward": det.cake_rmsnorm_silu_gate_det_train_forward,
        "backward": det.cake_rmsnorm_silu_gate_det_train_backward,
        "workspace": det.cake_rmsnorm_silu_gate_det_train_backward_workspace,
        "workspace_bytes": det.cake_rmsnorm_silu_gate_det_train_backward_workspace_bytes,
        "autograd": det.cake_rmsnorm_silu_gate_det,
    },
    "nondeterministic": {
        "forward": nd.cake_rmsnorm_silu_gate_nondet_train_forward,
        "backward": nd.cake_rmsnorm_silu_gate_nondet_train_backward,
        "workspace": nd.cake_rmsnorm_silu_gate_nondet_train_backward_workspace,
        "workspace_bytes": nd.cake_rmsnorm_silu_gate_nondet_train_backward_workspace_bytes,
        "autograd": nd.cake_rmsnorm_silu_gate_nondet,
    },
}
MODES = tuple(API)
STAGES = ("fwd", "bwd", "ckpt")
OUTPUTS = ("y", "dx", "dz", "dw")
# The issue's token counts and a spread around them, then small and irregular ones.
# The BF16 backward each reaches at 48 heads (``cake_jit.BACKWARD_BANDS``):
# - 148-SM B200 (sm_100a): 1 and 5 tokens the short backward; 7 the exact tiny
#   backward; 16 to 4097 the fused backward; 30000 and more the repeatable
#   backward's long program.
# - 152-SM GB300 (sm_103a): 1 and 5 tokens the short backward; 7 to 4097 the
#   fused backward; 30000 and more the repeatable backward's long program.
# - 212-SM R200 (sm_107a): 1 and 5 tokens the short backward; 7 the exact tiny
#   backward; 16 and 129 the repeatable backward; 1031 to 4097 the fused
#   backward; 30000 and more the repeatable backward's long program.
TOKENS = (30193, 32737, 32388, 30000, 33000, 1, 5, 7, 16, 129, 1031, 2048, 4097)


def _cupti_call_ms(fn, *, dry_run_iters: int = 10, repeat_iters: int = 100) -> list[float]:
    """Per-call GPU time of ``fn`` in milliseconds, the L2 cache flushed before
    every call: the summed duration of the GPU activities (kernels, copies,
    fills) that CUPTI records through ``torch.profiler`` between two sentinel
    kernels, an autograd backward included.

    Every timed call runs between two launches of ATen's one-cycle spin kernel;
    the first record after a sentinel is the L2 flush and is not counted.
    Device records are attributed by position, not by the host operation that
    launched them, so kernels launched through the driver API count too.
    """
    l2_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
    flush = torch.empty(max(2 * l2_bytes, 1 << 20), dtype=torch.uint8, device="cuda")
    for _ in range(dry_run_iters):
        flush.fill_(1)
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        torch.cuda._sleep(1)
        for _ in range(repeat_iters):
            flush.fill_(1)
            fn()
            torch.cuda._sleep(1)
        torch.cuda.synchronize()
    records = sorted(
        (
            event
            for event in profile.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ),
        key=lambda event: event.time_range.start,
    )
    call_us: list[float] = []
    current = None
    for event in records:
        if "::spin_kernel(" in event.name:
            if current is not None:
                call_us.append(sum(e.time_range.end - e.time_range.start for e in current[1:]))
            current = []
        elif current is not None:
            current.append(event)
    if len(call_us) != repeat_iters:
        raise RuntimeError(
            f"the profiler returned {len(call_us)} complete calls of {repeat_iters}; "
            "CUPTI lost device records"
        )
    if any(us <= 0 for us in call_us):
        raise RuntimeError("CUPTI recorded no GPU activity for a timed call")
    return [us / 1000.0 for us in call_us]


def _stats(fn: Callable[[], object]) -> dict:
    """Median, minimum, maximum (ms) and coefficient of variation of the GPU
    time of ``fn``'s kernels, CUPTI, cold L2."""

    samples = [float(t) for t in _cupti_call_ms(fn)]
    mean = statistics.fmean(samples)
    return {
        "ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "cv": statistics.pstdev(samples) / mean if mean > 0 else 0.0,
        "n": len(samples),
    }


def _inputs(T: int, H: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, D, device="cuda", generator=g).bfloat16()
    z = torch.randn(T, H, D, device="cuda", generator=g).bfloat16()
    dy = torch.randn(T, H, D, device="cuda", generator=g).bfloat16()
    w = (1.0 + 0.5 * torch.randn(D, device="cuda", generator=g)).bfloat16()
    return x, z, w, dy


def _saved_bytes(fn, x, z, w) -> int:
    total = 0

    def pack(t):
        nonlocal total
        total += t.numel() * t.element_size()
        return t

    xa, za, wa = (t.detach().requires_grad_(True) for t in (x, z, w))
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn(xa, za, wa)
    return total


def _peak_bytes(call: Callable[[], object]) -> int:
    """Peak allocation of ``call`` beyond what is allocated before it."""

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    return peak


def _reference(dy, x, z, w, eps):
    """``(y, dx, dz, dw)`` in float64 from the BF16 inputs, with no FP32
    rounding: ``rstd = (mean(x^2) + eps)^-1/2``, ``s = sigmoid(z)``,
    ``g = z s``, ``n = x rstd``; ``y = n w g``; ``dn = dy w g``;
    ``dx = rstd dn - x rstd^3 sum(dn x) / 128``;
    ``dz = dy n w s (1 + z (1 - s))``; ``dw`` the sum of ``dy g n`` over the
    rows."""

    xd, zd, gd, wd = x.double(), z.double(), dy.double(), w.double()
    rstd = torch.rsqrt(xd.square().mean(dim=-1, keepdim=True) + eps)
    s = torch.sigmoid(zd)
    g = zd * s
    n = xd * rstd
    dn = gd * wd * g
    dx = rstd * dn - xd * rstd.pow(3) * (dn * xd).sum(dim=-1, keepdim=True) / D
    dz = gd * n * wd * s * (1.0 + zd * (1.0 - s))
    dw = (gd * g * n).reshape(-1, D).sum(dim=0)
    return n * wd * g, dx, dz, dw


def _errors(out: torch.Tensor, ref: torch.Tensor) -> list[float]:
    """``[l2, max]``: the L2 norm and the largest magnitude of ``out - ref``
    in float64."""

    diff = out.double() - ref
    return [diff.norm().item(), diff.abs().max().item()]


def bench_row(T: int, H: int, eps: float, seed: int, repeats: int) -> dict:
    x, z, w, dy = _inputs(T, H, seed)
    rows = T * H
    result: dict = {"T": T, "H": H, "rows": rows, "eps": eps, "modes": {}}
    outputs = {}
    for name in MODES:
        api = API[name]
        y = torch.empty_like(x)
        dx, dz = torch.empty_like(x), torch.empty_like(x)
        dw = torch.empty(D, dtype=torch.bfloat16, device=x.device)
        ws = api["workspace"](rows, x.device)

        def fwd(y=y, api=api):
            return api["forward"](x, z, w, eps, out=y)

        def bwd(dx=dx, dz=dz, dw=dw, ws=ws, api=api):
            return api["backward"](
                dy,
                x,
                z,
                w,
                eps,
                grad_x=dx,
                grad_z=dz,
                grad_weight=dw,
                workspace=ws,
            )

        def bwd_no_workspace(dx=dx, dz=dz, dw=dw, api=api):
            return api["backward"](
                dy,
                x,
                z,
                w,
                eps,
                grad_x=dx,
                grad_z=dz,
                grad_weight=dw,
            )

        def layer(xa, za, wa, api=api):
            return api["autograd"](xa, za, wa, eps)

        xa, za, wa = (t.detach().requires_grad_(True) for t in (x, z, w))

        def step(xa=xa, za=za, wa=wa, layer=layer):
            yc = torch.utils.checkpoint.checkpoint(
                layer, xa, za, wa, use_reentrant=False
            )
            return torch.autograd.grad(yc, (xa, za, wa), dy)

        def fwd_bwd(xa=xa, za=za, wa=wa, layer=layer):
            return torch.autograd.grad(layer(xa, za, wa), (xa, za, wa), dy)

        # Outputs (and module loading) before timing.
        fwd()
        bwd()
        step()
        torch.cuda.synchronize()
        outputs[name] = (y.clone(), dx.clone(), dz.clone(), dw.clone())
        patterns = set()
        for _ in range(repeats):
            bwd()
            patterns.add(bytes(dw.view(torch.uint8).cpu().numpy()))
        entry: dict = {
            "fwd": _stats(fwd),
            "bwd": _stats(bwd),
            "ckpt": _stats(step),
            "saved_bytes": _saved_bytes(layer, x, z, w),
            "peak_bytes": _peak_bytes(fwd_bwd),
            "temp_bytes": _peak_bytes(bwd_no_workspace),
            "workspace_bytes": api["workspace_bytes"](rows, x.device),
            "dw_patterns": len(patterns),
            "repeats": repeats,
        }
        result["modes"][name] = entry
        del ws
        torch.cuda.empty_cache()
    # Each mode's outputs against the float64 reference, on their own.
    reference = _reference(dy, x, z, w, eps)
    for name in MODES:
        result["modes"][name]["errors"] = {
            out: _errors(got, ref)
            for out, got, ref in zip(OUTPUTS, outputs[name], reference, strict=True)
        }
    del reference
    torch.cuda.empty_cache()
    # deterministic GPU time over non-deterministic GPU time
    for stage in STAGES:
        result[f"{stage}_speedup"] = (
            result["modes"]["deterministic"][stage]["ms"]
            / result["modes"]["nondeterministic"][stage]["ms"]
        )
    return result


def _format(result: dict) -> list[str]:
    head = f"T={result['T']:>6} H={result['H']:>3}"
    lines = []
    for stage in STAGES:
        cells = []
        for name in MODES:
            s = result["modes"][name][stage]
            cells.append(
                f"{name} {s['ms'] * 1e3:9.1f} us "
                f"[{s['min_ms'] * 1e3:8.1f}, {s['max_ms'] * 1e3:8.1f}] cv {s['cv'] * 100:4.1f}%"
            )
        lines.append(
            f"{head} {stage:4s} | "
            + " | ".join(cells)
            + f" | speedup x{result[f'{stage}_speedup']:5.2f}"
        )
    for name in MODES:
        m = result["modes"][name]
        lines.append(
            f"{head} mem  | {name:16s} saved {m['saved_bytes'] / 2**20:8.1f} MiB  "
            f"peak {m['peak_bytes'] / 2**20:8.1f} MiB  temp {m['temp_bytes'] / 2**10:9.1f} KiB  "
            f"workspace {m['workspace_bytes'] / 2**10:9.1f} KiB  "
            f"dw patterns {m['dw_patterns']}/{m['repeats']}"
        )
    for name in MODES:
        errors = result["modes"][name]["errors"]
        lines.append(
            f"{head} err  | {name:16s} vs float64 (l2, max): "
            + "  ".join(
                f"{out} {errors[out][0]:.3e} {errors[out][1]:.3e}" for out in OUTPUTS
            )
        )
    return lines


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=list(TOKENS))
    parser.add_argument("--heads", type=int, nargs="+", default=[48])
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="backward calls per mode whose dw bit patterns are counted",
    )
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    device = torch.device("cuda", torch.cuda.current_device())
    if not nd.is_cake_rmsnorm_silu_gate_nondet_train_supported(
        device
    ) or not det.is_cake_rmsnorm_silu_gate_det_train_supported(device):
        raise SystemExit(
            "cake_rmsnorm_silu_gate_nondet_train or "
            "cake_rmsnorm_silu_gate_det_train has no exported route on this device"
        )
    props = torch.cuda.get_device_properties(device)
    print(
        f"# {props.name}, sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, "
        f"CUDA {torch.version.cuda}, torch {torch.__version__}"
    )
    results = []
    for H in args.heads:
        for T in args.tokens:
            result = bench_row(T, H, args.eps, args.seed, args.repeats)
            results.append(result)
            for line in _format(result):
                print(line, flush=True)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(
                {
                    "device": props.name,
                    "capability": [props.major, props.minor],
                    "sm_count": props.multi_processor_count,
                    "cuda": torch.version.cuda,
                    "torch": torch.__version__,
                    "rows": results,
                },
                fh,
                indent=1,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
