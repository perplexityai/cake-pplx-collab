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

Optional row stages for the deterministic chunk loop. The launch binding only
describes the ordinary policy. Captures and cap values belong to one invocation
and never become part of a cached binding.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch

from . import cake_build


def requested(objective, cap, weight, ids, logq, tail, fp32):
    return (
        objective == "policy_centered"
        or not isinstance(cap, (float, int))
        or cap != 2.0
        or weight != "masked"
        or ids is not None
        or logq is not None
        or tail is not None
        or fp32 is not False
    )


@functools.cache
def _module(arch):
    return cake_build.load_library(f"cake_lm_head_det_loss_policy_{arch}")


@dataclass(frozen=True)
class Policy:
    cap: float
    logcap: float
    truncate: bool
    fp32: bool
    ids: torch.Tensor | None
    logq: torch.Tensor | None
    tail: torch.Tensor | None

    @property
    def writes_grad(self):
        return self.fp32 or self.ids is not None

    def memory_report(self, memory, plan):
        """Account for the extra chunk buffers without modifying the cached plan."""
        if not self.writes_grad:
            return memory
        rows = plan.chunks[0][1]
        vocab = plan.problem.vocab
        temporary = dict(memory["temporary"])
        # "logits" already counts the reusable BF16 buffer, including when
        # it serves only as dZ. No full-sequence projection is retained.
        temporary["policy_partials"] = rows * ((vocab + 2047) // 2048) * 16
        if self.fp32:
            temporary["fp32_logits"] = rows * vocab * 4
            temporary["policy_logsum"] = rows * 4
        else:
            temporary["capture_mask"] = rows * (vocab // 8)
            if plan.need_dx or plan.need_dw:
                fix_bytes = rows * (self.ids.shape[1] + 1) * 2
                if fix_bytes > temporary["capture_mask"]:
                    temporary["capture_fixups"] = fix_bytes
            temporary["tail_mass"] = rows * 4
            temporary["center_coefficient"] = rows * 4
        return dict(
            memory, temporary=temporary, temporary_bytes=sum(temporary.values())
        )

    def check(self, labels, vocab):
        if self.ids is None or not labels.numel():
            return
        from . import cake_backend as main

        valid = torch.ones((), dtype=torch.int32, device=labels.device)
        with main._ffi_stream_context(labels.device.index):
            _module(main.arch_for(labels.device)).check(
                labels.contiguous(), self.ids, self.logq, self.tail, vocab, valid
            )
        main._assert_on_device(valid, "invalid top-K policy capture")

    def finalize(self, t, plan, index):
        from . import cake_backend as main

        start, n = plan.chunks[index]
        sl = slice(start, start + n)
        labels = t["labels"][sl]
        z = t["logits"][:n]
        module = _module(main.arch_for(z.device))
        empty = labels[:0]
        residual = t["rlab"][sl] if "rlab" in t else t["d"][:0]
        args = (
            t["logp"][sl],
            t["infer_logp"][sl],
            t["loss_weights"][sl],
            t["d"],
            main._term_rows(t, plan, index),
        )
        if self.ids is not None:
            # Compaction maps each chunk row back to the original capture.
            # Without a map the CUDA row number starts at zero in every chunk.
            if plan.compact:
                rows = t["row_index"][sl]
                ids, logq, tail = self.ids, self.logq, self.tail
            else:
                rows = empty
                ids, logq, tail = self.ids[sl], self.logq[sl], self.tail[sl]
            mass, mask = _tail(module, z, labels, rows, ids, t["stats"], tail, self.cap)
            # The tail reduction is the last mask reader on this stream.
            # Reuse its storage for the K exceptions and the label per row.
            fix = mask.view(torch.bfloat16)
            if residual.numel() and fix.numel() < n * (ids.shape[1] + 1):
                fix = z.new_empty((n, ids.shape[1] + 1))
            module.center(
                z,
                labels,
                rows,
                ids,
                logq,
                tail,
                mass,
                fix,
                t["lse"][sl],
                *args,
                torch.empty_like(mass),
                residual,
                self.cap,
                self.logcap,
                self.truncate,
            )
        elif self.fp32:
            projection = t.pop("projection")
            module.run(
                projection,
                z,
                labels,
                _partials(projection),
                t["lse"][sl],
                torch.empty_like(t["d"]),
                *args,
                residual,
                self.cap,
            )
        else:
            # Keep the ordinary BF16 normalization and dZ. Only d and the
            # positive term consumed by loss_reduce depend on the new cap.
            module.run(z, z, labels, empty, empty, empty, *args, residual, self.cap)


def resolve(X, W, labels, objective, cap, weight, ids, logq, tail, fp32):
    from . import cake_backend as main

    if not requested(objective, cap, weight, ids, logq, tail, fp32):
        return None
    if objective not in ("policy", "policy_centered"):
        raise ValueError("policy options require a policy objective")
    if (
        isinstance(cap, bool)
        or not isinstance(cap, (float, int))
        or not math.isfinite(cap)
        or cap < 1
    ):
        raise ValueError("ratio_cap must be a finite number >= 1")
    if not isinstance(fp32, bool):
        raise TypeError("fp32_logits must be a bool")
    if not isinstance(weight, str) or weight not in ("masked", "truncated"):
        raise ValueError("ratio_weight must be 'masked' or 'truncated'")
    if objective == "policy_centered":
        if fp32:
            raise ValueError("policy_centered uses BF16 logits")
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2:
            raise ValueError("topk_ids must be an int32 [T,K] tensor")
        k = ids.shape[1]
        if not 1 <= k <= min(W.shape[0], 1024):
            raise ValueError("K must be in [1, min(V, 1024)]")
        n = X.shape[0]
        for name, value, shape, dtype in (
            ("topk_ids", ids, (n, k), torch.int32),
            ("topk_infer_logp", logq, (n, k), torch.float32),
            ("tail_infer_prob", tail, (n,), torch.float32),
        ):
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != shape
                or value.dtype != dtype
                or value.device != X.device
            ):
                raise ValueError(f"{name} must be {dtype} {shape} on {X.device}")
        ids, logq, tail = ids.contiguous(), logq.contiguous(), tail.contiguous()
    elif weight != "masked" or any(x is not None for x in (ids, logq, tail)):
        raise ValueError(
            "capture operands and truncated weighting require policy_centered"
        )
    if not X.is_cuda or labels.device != X.device or W.device != X.device:
        raise ValueError("policy operands must be on the same CUDA device")
    return Policy(
        main._fp32(cap),
        main._fp32(math.log(cap)),
        weight == "truncated",
        fp32,
        ids,
        logq,
        tail,
    )


def project(x, w):
    # BF16 inputs with a distinct FP32 output. Casting a BF16 mm result to
    # float loses the projection bits that decide the clipping branch.
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        return torch.mm(x, w.t(), out_dtype=torch.float32)


def _partials(z):
    n, v = z.shape
    return torch.empty((n, (v + 2047) // 2048, 4), device=z.device, dtype=torch.float32)


def _tail(module, z, labels, rows, ids, stats=None, qtail=None, cap=None):
    n, v = z.shape
    mask = torch.zeros((n, v // 32), dtype=torch.int32, device=z.device)
    mass = torch.empty(n, dtype=torch.float32, device=z.device)
    if (
        stats is None
        or ids.shape[1] > 32
        or v > 262144
        or stats.shape[1] * 256 != v
    ):
        stats = qtail = mass[:0]
        cap = 0.0
    module.tail(z, labels, rows, ids, mask, _partials(z), mass, stats, qtail, cap)
    return mass, mask


def tail_mass(logits, ids):
    """Positive normalized sum outside unique in-range ids, for one BF16 chunk."""
    from . import cake_backend as main

    if (
        not logits.is_cuda
        or logits.dtype != torch.bfloat16
        or logits.ndim != 2
        or not 0 < logits.shape[0] <= 65535
        or not logits.shape[1]
        or logits.shape[1] % 32
        or ids.device != logits.device
        or ids.dtype != torch.int32
        or ids.ndim != 2
        or ids.shape[0] != logits.shape[0]
    ):
        raise ValueError(
            "expected CUDA BF16 [rows,V] (V divisible by 32) and int32 [rows,K]"
        )
    empty = torch.empty(0, dtype=torch.int64, device=logits.device)
    with main._ffi_stream_context(logits.device.index):
        return _tail(
            _module(main.arch_for(logits.device)),
            logits.contiguous(),
            empty,
            empty,
            ids.contiguous(),
        )[0]
