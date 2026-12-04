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

Exact stand-ins for the single-rank kernels of the KCP DSA engine (``_kcp_test_ops``), the unpartitioned reference
run of the same stand-ins, and an exact layer stack around them, for the device-free engine tests.

:class:`FakeOps` has the single-rank backend's ``forward`` and ``backward``.  Every call is first bound to the real
backend function's signature (``inspect.signature(...).bind``), so the engine may pass only arguments the kernels
take.  Slot ``j`` of query row ``t`` is valid when ``0 <= indices[t, j] < R`` (``R`` the key rows the call gets)
and, with ``topk_length``, ``j < topk_length[t]``; it carries the weight ``j + 1``.  With ``G[t]`` / ``Q[t]`` the
weighted sums of the latent / rope parts of the key rows of the valid slots and ``n[t]`` their count, every value is
FP64 arithmetic on dyadic numbers (exact) folded onto the integers ``[-32, 31]`` (:func:`fold`) before its cast:

* forward: ``out = fold(q_latent + G + sum(Q) + n)`` (BF16), ``lse = fold(sum(q_rope) + n + floor(64 scale)) / 2``
  (FP32; ``scale`` 0 when ``softmax_scale`` is None), ``o_lo = fold(q_latent - G) / 4`` (BF16; ``None`` with the
  non-deterministic ``with_o_lo=False``; the deterministic ``out`` / ``lse`` / ``o_lo`` arguments are written in
  place and returned); with ``derive_topk_length=True`` it first writes the derived row lengths (last valid slot
  + 1, 0 if none) into the ``topk_length`` vector, as the kernel does, which cuts no valid slot;
* backward: ``dq_latent = fold(dout + out + o_lo + G)``, ``dq_rope = fold(q_rope + Q + 2 lse)`` (BF16), and every
  valid slot adds ``[fold(sum_h (dout + q_latent) + j), fold(sum_h q_rope + n)]`` into row ``indices[t, j]`` of the
  FP32 ``dkv_acc``; with the deterministic ``o_lo_scratch=True`` it then overwrites ``o_lo`` with 13 (the kernel
  uses its storage), so a second backward that does not replay the forward reads the wrong ``o_lo``.

Each row's results depend only on its own inputs and the key rows it names, so any partition of the query rows gives
the same bits, and the dK / dV partials are integers far below ``2**24``, so their FP32 sums are exact in any order:
a correct engine matches :func:`reference_step` and :class:`PlainFake` bit for bit.  The calls are recorded
(:attr:`FakeOps.records`: the storage bytes of the key rows, of the accumulator and of the mapped indices each call
saw), so a test can compare the engine's buffers with its byte queries.

:class:`ExactLayer` is the layer the engine tests run: FP64 weights of -1, 0 and 1, the key path ``x @ w_kv`` cast to
the key-row dtype, the query path ``x @ w_q`` cast to BF16 (latent and rope slices), the gate ``x @ w_g`` and the tail
``(out * gate) @ w_o``, all FP64 outside the attention, so the only roundings are elementwise casts.
:func:`layer_forward` runs it with the KCP entries or with :class:`PlainFake` over the whole sequence.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Optional

import torch
from torch.autograd.function import once_differentiable

D_LATENT = 512
D_ROPE = 64
D_QK = D_LATENT + D_ROPE
BF16 = torch.bfloat16
FP32 = torch.float32
FP64 = torch.float64
#: The width of the integer range :func:`fold` maps onto.
FOLD = 64.0
#: The value the deterministic backward leaves in ``o_lo`` (``o_lo_scratch=True``).
SCRATCH = 13.0
_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def fold(x: torch.Tensor) -> torch.Tensor:
    """FP64 ``x`` (exact dyadic values) folded onto the integers ``[-32, 31]``: ``floor(x) mod 64 - 32``."""
    return torch.remainder(torch.floor(x), FOLD) - FOLD / 2


def same_bits(name: str, got: Any, want: Any) -> Optional[str]:
    """Why ``got`` is not ``want`` bit for bit (dtype, shape and bytes), or None."""
    if got is None or want is None:
        return (
            None
            if got is None and want is None
            else f"{name}: {got is None=} {want is None=}"
        )
    if got.dtype != want.dtype or tuple(got.shape) != tuple(want.shape):
        return f"{name}: {got.dtype} {tuple(got.shape)}, expected {want.dtype} {tuple(want.shape)}"
    a = got.detach().contiguous().view(_BITS[got.element_size()]).cpu()
    b = want.detach().contiguous().view(_BITS[want.element_size()]).cpu()
    bad = a != b
    if not bool(bad.any()):
        return None
    first = tuple(int(i) for i in bad.nonzero()[0])
    return (
        f"{name}: {int(bad.sum())} of {got.numel()} elements differ; first at {first}: "
        f"{got.detach()[first].item()}, expected {want.detach()[first].item()}"
    )


@dataclass
class FakeOps:
    """The single-rank ``forward`` / ``backward`` of ``mode`` as exact stand-ins (see the module docstring)."""

    mode: str
    real: ModuleType
    records: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._forward_signature = inspect.signature(self.real.forward)
        self._backward_signature = inspect.signature(self.real.backward)

    def count(self, kind: str) -> int:
        return sum(1 for record in self.records if record["kind"] == kind)

    @staticmethod
    def _slots(kv_latent, k_rope, indices, topk_length):
        rows = int(kv_latent.shape[0])
        idx = indices.long()
        valid = (idx >= 0) & (idx < rows)
        if topk_length is not None:
            slot = torch.arange(idx.shape[1], device=idx.device)
            valid &= slot[None, :] < topk_length.long()[:, None]
        safe = idx.clamp(0, max(rows - 1, 0))
        weight = (torch.arange(idx.shape[1], dtype=FP64, device=idx.device) + 1)[
            None, :
        ] * valid
        latent = (kv_latent.to(FP64)[safe] * weight[..., None]).sum(1)
        rope = (k_rope.to(FP64)[safe] * weight[..., None]).sum(1)
        return valid, safe, latent, rope, valid.sum(-1).to(FP64)

    @staticmethod
    def derived_lengths(kv_latent, indices) -> torch.Tensor:
        """int32 ``[T]``: the row lengths the forward kernel derives (last valid slot + 1 under ``0 <= idx < rows``,
        0 if none)."""
        rows = int(kv_latent.shape[0])
        idx = indices.long()
        valid = (idx >= 0) & (idx < rows)
        slot = torch.arange(1, idx.shape[1] + 1, device=idx.device)
        return (valid.long() * slot[None, :]).amax(1).to(torch.int32)

    def forward(self, q_latent, q_rope, kv_latent, k_rope, indices, **options):
        self._forward_signature.bind(
            q_latent, q_rope, kv_latent, k_rope, indices, **options
        )
        topk_length = options.get("topk_length")
        if options.get("derive_topk_length"):
            # as the kernel: the derived lengths go into the caller's vector (its contents are ignored on entry),
            # without an autograd version bump (``.data``); they cut no valid slot
            topk_length.data.copy_(self.derived_lengths(kv_latent, indices))
        scale = options.get("softmax_scale")
        _, _, G, Q, n = self._slots(kv_latent, k_rope, indices, topk_length)
        ql, qr = q_latent.to(FP64), q_rope.to(FP64)
        shift = 0.0 if scale is None else float(math.floor(float(scale) * 64))
        out = fold(ql + G[:, None, :] + (Q.sum(-1) + n)[:, None, None]).to(BF16)
        lse = (fold(qr.sum(-1) + n[:, None] + shift) * 0.5).to(FP32)
        o_lo = (fold(ql - G[:, None, :]) * 0.25).to(BF16)
        self.records.append(
            {
                "kind": "forward",
                "kv_bytes": kv_latent.untyped_storage().nbytes(),
                "kv_rows": int(kv_latent.shape[0]),
                "indices_ptr": indices.data_ptr(),
                "indices_bytes": indices.untyped_storage().nbytes(),
                "replay": options.get("out") is not None,
            }
        )
        if options.get("out") is not None:
            # write through ``.data``: a kernel writes the storage without bumping the autograd version counter, and
            # these tensors are saved tensors of the attention node (a version bump would fail their next unpack)
            options["out"].data.copy_(out)
            options["lse"].data.copy_(lse)
            options["o_lo"].data.copy_(o_lo)
            return options["out"], options["lse"], options["o_lo"]
        if not options.get("with_o_lo", True):
            return out, lse, None
        return out, lse, o_lo

    def backward(
        self,
        q_latent,
        q_rope,
        kv_latent,
        k_rope,
        indices,
        out,
        o_lo,
        lse,
        dout,
        **options,
    ):
        self._backward_signature.bind(
            q_latent,
            q_rope,
            kv_latent,
            k_rope,
            indices,
            out,
            o_lo,
            lse,
            dout,
            **options,
        )
        acc = options.get("dkv_acc")
        if (
            acc is None
            or acc.dtype != FP32
            or acc.shape[0] < kv_latent.shape[0]
            or acc.shape[1] < D_QK
        ):
            raise ValueError(
                "the fake backward takes an FP32 dkv_acc [>= key rows, >= 576]"
            )
        valid, safe, G, Q, n = self._slots(
            kv_latent, k_rope, indices, options.get("topk_length")
        )
        ql, qr, d = q_latent.to(FP64), q_rope.to(FP64), dout.to(FP64)
        base = d + out.to(FP64)
        if o_lo is not None:
            base = base + o_lo.to(FP64)
        dq_latent = fold(base + G[:, None, :]).to(BF16)
        dq_rope = fold(qr + Q[:, None, :] + 2.0 * lse.to(FP64)[..., None]).to(BF16)
        K = int(indices.shape[1])
        slot = torch.arange(K, dtype=FP64, device=indices.device)
        latent = fold((d + ql).sum(1)[:, None, :] + slot[None, :, None])
        rope = fold(qr.sum(1) + n[:, None])[:, None, :].expand(-1, K, -1)
        part = torch.cat([latent, rope], -1)[valid].to(FP32)
        acc[:, :D_QK].index_add_(0, safe[valid], part)
        self.records.append(
            {
                "kind": "backward",
                "kv_bytes": kv_latent.untyped_storage().nbytes(),
                "kv_rows": int(kv_latent.shape[0]),
                "acc_bytes": acc.untyped_storage().nbytes(),
                "acc_rows": int(acc.shape[0]),
            }
        )
        if options.get("o_lo_scratch") and o_lo is not None:
            # as the kernel: the storage changes, the autograd version counter does not (``.data``)
            o_lo.data.fill_(SCRATCH)
        return dq_latent, dq_rope, None, None


def _mode_forward(mode: str, with_o_lo: bool) -> dict[str, Any]:
    return {} if mode == "det" else {"with_o_lo": with_o_lo}


def _mode_backward(mode: str, with_o_lo: bool) -> dict[str, Any]:
    # the reference never lends o_lo as scratch, so a retained graph can run its backward twice
    return {"o_lo_scratch": False} if mode == "det" else {"with_o_lo": with_o_lo}


def reference_step(
    ops: FakeOps,
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    kv_rows: torch.Tensor,
    indices: torch.Tensor,
    dout: torch.Tensor,
    *,
    topk_length: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    with_o_lo: bool = True,
) -> dict[str, torch.Tensor]:
    """The unpartitioned forward and backward of the stand-ins over the whole sequence: ``out``, ``lse``,
    ``dq_latent``, ``dq_rope`` (position order) and the FP32 key gradient ``dkv [S, 576]``.  ``kv_rows`` is cast to
    BF16 first, as the engine's send buffer is."""
    kv = kv_rows.detach().to(BF16)
    common = {"topk_length": topk_length, "softmax_scale": softmax_scale}
    out, lse, o_lo = ops.forward(
        q_latent,
        q_rope,
        kv[:, :D_LATENT],
        kv[:, D_LATENT:],
        indices,
        **common,
        **_mode_forward(ops.mode, with_o_lo),
    )
    acc = torch.zeros(kv.shape[0], D_QK, dtype=FP32, device=kv.device)
    dq_latent, dq_rope, _, _ = ops.backward(
        q_latent,
        q_rope,
        kv[:, :D_LATENT],
        kv[:, D_LATENT:],
        indices,
        out,
        o_lo,
        lse,
        dout,
        **common,
        key_passes=None,
        dkv_acc=acc,
        dkv_direct=None,
        **_mode_backward(ops.mode, with_o_lo),
    )
    return {
        "out": out,
        "lse": lse,
        "dq_latent": dq_latent,
        "dq_rope": dq_rope,
        "dkv": acc,
    }


class PlainFake(torch.autograd.Function):
    """The stand-ins over the whole sequence as one autograd node (the unpartitioned reference of a layer): inputs
    ``(q_latent, q_rope, kv_rows, indices, topk_length, ops, options)``, ``options = (softmax_scale, with_o_lo)``;
    outputs ``(out, lse)``; the gradient of ``kv_rows`` is the FP32 accumulator (autograd casts it to the dtype of
    ``kv_rows``, as the KCP start node's is)."""

    @staticmethod
    def forward(fctx, q_latent, q_rope, kv_rows, indices, topk_length, ops, options):
        fctx.set_materialize_grads(False)
        softmax_scale, with_o_lo = options
        kv = kv_rows.detach().to(BF16)
        out, lse, o_lo = ops.forward(
            q_latent,
            q_rope,
            kv[:, :D_LATENT],
            kv[:, D_LATENT:],
            indices,
            topk_length=topk_length,
            softmax_scale=softmax_scale,
            **_mode_forward(ops.mode, with_o_lo),
        )
        fctx.save_for_backward(
            q_latent, q_rope, kv, indices, topk_length, out, lse, o_lo
        )
        fctx.ops, fctx.options = ops, options
        fctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(fctx, dout, dlse):
        q_latent, q_rope, kv, indices, topk_length, out, lse, o_lo = fctx.saved_tensors
        softmax_scale, with_o_lo = fctx.options
        acc = torch.zeros(kv.shape[0], D_QK, dtype=FP32, device=kv.device)
        dq_latent, dq_rope, _, _ = fctx.ops.backward(
            q_latent,
            q_rope,
            kv[:, :D_LATENT],
            kv[:, D_LATENT:],
            indices,
            out,
            o_lo,
            lse,
            dout,
            topk_length=topk_length,
            softmax_scale=softmax_scale,
            key_passes=None,
            dkv_acc=acc,
            dkv_direct=None,
            **_mode_backward(fctx.ops.mode, with_o_lo),
        )
        return dq_latent, dq_rope, acc, None, None, None, None


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------


def small_ints(
    shape, low: int, high: int, gen: torch.Generator, dtype: torch.dtype
) -> torch.Tensor:
    """Integers in ``[low, high]`` (exact in every dtype used here)."""
    return torch.randint(low, high + 1, tuple(shape), generator=gen).to(dtype)


def draw_indices(S: int, K: int, gen: torch.Generator) -> torch.Tensor:
    """int32 ``[S, K]`` global positions: row ``p`` holds up to ``K - 2`` distinct causal positions ``<= p``, then
    empty or out-of-range slots (``-1``, ``S``, ``S + 5``: the documented empty slots) and, when one exists, one
    non-causal position in ``(p, S)``, in a random slot order."""
    rows = []
    for p in range(S):
        n = min(p + 1, K - 2)
        row = torch.randperm(p + 1, generator=gen)[:n].tolist()
        specials = [-1, S, S + 5]
        if p + 1 < S:
            specials.insert(0, int(torch.randint(p + 1, S, (1,), generator=gen)))
        row += [specials[i % len(specials)] for i in range(K - n)]
        order = torch.randperm(K, generator=gen).tolist()
        rows.append([row[i] for i in order])
    return torch.tensor(rows, dtype=torch.int32)


def reference_indices(
    indices: torch.Tensor, layout: str, tokens_per_rank: int
) -> torch.Tensor:
    """The indices the unpartitioned reference runs with: under ``"contiguous"``, a position at or past ``(r + 1) T``
    in a query row of rank ``r`` is an empty slot (the rank's kernels see only that prefix); ``"zigzag"`` keeps every
    position (all ``S`` rows are visible)."""
    if layout != "contiguous":
        return indices.clone()
    S = int(indices.shape[0])
    limit = (
        torch.arange(S, dtype=torch.int64) // tokens_per_rank + 1
    ) * tokens_per_rank
    return torch.where(indices.long() >= limit[:, None], -1, indices.long()).to(
        torch.int32
    )


@dataclass
class AttentionProblem:
    """One whole-sequence attention problem of small integers (position order)."""

    q_latent: torch.Tensor  # BF16 [S, H, 512]
    q_rope: torch.Tensor  # BF16 [S, H, 64]
    kv_rows: torch.Tensor  # FP32 [S, 576] (exact in BF16)
    indices: torch.Tensor  # int32 [S, K]
    topk_length: torch.Tensor  # int32 [S]
    dout: torch.Tensor  # BF16 [S, H, 512]
    index_k: torch.Tensor  # BF16 [S, index_dim]


def draw_attention_problem(
    S: int, heads: int, K: int, seed: int, index_dim: int = 8
) -> AttentionProblem:
    gen = torch.Generator().manual_seed(seed)
    return AttentionProblem(
        q_latent=small_ints((S, heads, D_LATENT), -4, 4, gen, BF16),
        q_rope=small_ints((S, heads, D_ROPE), -4, 4, gen, BF16),
        kv_rows=small_ints((S, D_QK), -4, 4, gen, FP32),
        indices=draw_indices(S, K, gen),
        topk_length=torch.randint(0, K + 1, (S,), generator=gen).to(torch.int32),
        dout=small_ints((S, heads, D_LATENT), -3, 3, gen, BF16),
        index_k=small_ints((S, index_dim), -8, 8, gen, BF16),
    )


# ---------------------------------------------------------------------------------------------------------------------
# Exact layer
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class ExactLayer:
    """FP64 weights of one layer (-1, 0, 1): ``w_kv [D, 576]``, ``w_q [D, H * 576]``, ``w_g [D, H * 512]``,
    ``w_o [H * 512, D]``."""

    heads: int
    w_kv: torch.Tensor
    w_q: torch.Tensor
    w_g: torch.Tensor
    w_o: torch.Tensor


def draw_layers(n: int, heads: int, width: int, seed: int) -> list[ExactLayer]:
    gen = torch.Generator().manual_seed(seed)
    return [
        ExactLayer(
            heads=heads,
            w_kv=small_ints((width, D_QK), -1, 1, gen, FP64),
            w_q=small_ints((width, heads * D_QK), -1, 1, gen, FP64),
            w_g=small_ints((width, heads * D_LATENT), -1, 1, gen, FP64),
            w_o=small_ints((heads * D_LATENT, width), -1, 1, gen, FP64),
        )
        for _ in range(n)
    ]


def layer_forward(
    layer: ExactLayer,
    x: torch.Tensor,
    kv_dtype: torch.dtype,
    start: Callable[[torch.Tensor], Any],
    attend: Callable[[torch.Tensor, torch.Tensor, Any, torch.Tensor], torch.Tensor],
    *,
    query_first: str = "none",
    gate_first: bool = False,
    parts: Optional[dict] = None,
) -> torch.Tensor:
    """One layer on ``x [T, D]`` (FP64): the key path, ``start(kv_rows)``, the query path and the gate, then
    ``attend(q_latent, q_rope, handle, gate)`` and the tail.  ``query_first``: ``"none"`` (the documented order),
    ``"head"`` (the query GEMM before the start, its slices and casts after) or ``"all"`` (the whole query path
    before the start); ``gate_first``: the gate before the start.  ``parts`` receives the layer's tensors
    (``kv_rows``, ``token`` -- the handle's token before the attention consumes it --, ``q_head``, ``q_latent``,
    ``q_rope``, ``gate``, ``out``)."""
    if query_first not in ("none", "head", "all"):
        raise ValueError(
            f"query_first must be 'none', 'head' or 'all', got {query_first!r}"
        )
    T, H = int(x.shape[0]), layer.heads

    def cast(q):
        view = q.view(T, H, D_QK)
        return view[..., :D_LATENT].to(BF16), view[..., D_LATENT:].to(BF16)

    kv_rows = (x @ layer.w_kv).to(kv_dtype)
    if query_first != "none":
        q_head = x @ layer.w_q
    if query_first == "all":
        q_latent, q_rope = cast(q_head)
    if gate_first:
        gate = x @ layer.w_g
    handle = start(kv_rows)
    token = getattr(handle, "token", None)
    if query_first == "none":
        q_head = x @ layer.w_q
    if query_first != "all":
        q_latent, q_rope = cast(q_head)
    if not gate_first:
        gate = x @ layer.w_g
    out = attend(q_latent, q_rope, handle, gate)
    if parts is not None:
        parts.update(
            kv_rows=kv_rows,
            token=token,
            q_head=q_head,
            q_latent=q_latent,
            q_rope=q_rope,
            gate=gate,
            out=out,
        )
    return (out.to(FP64).reshape(T, H * D_LATENT) * gate) @ layer.w_o


def plain_layers(
    layers: list[ExactLayer],
    x: torch.Tensor,
    indices: list[torch.Tensor],
    kv_dtype: torch.dtype,
    ops: FakeOps,
    *,
    softmax_scale: Optional[float] = None,
    with_o_lo: bool = True,
) -> torch.Tensor:
    """The unpartitioned reference of a layer stack (:class:`PlainFake` over the whole sequence, ``indices[i]`` the
    reference indices of layer ``i``)."""

    for layer, idx in zip(layers, indices, strict=True):

        def attend(q_latent, q_rope, kv_rows, gate, idx=idx):
            out, _ = PlainFake.apply(
                q_latent, q_rope, kv_rows, idx, None, ops, (softmax_scale, with_o_lo)
            )
            return out

        x = layer_forward(layer, x, kv_dtype, lambda kv_rows: kv_rows, attend)
    return x


__all__ = [
    "BF16",
    "D_LATENT",
    "D_QK",
    "D_ROPE",
    "FP32",
    "FP64",
    "SCRATCH",
    "AttentionProblem",
    "ExactLayer",
    "FakeOps",
    "PlainFake",
    "draw_attention_problem",
    "draw_indices",
    "draw_layers",
    "fold",
    "layer_forward",
    "plain_layers",
    "reference_indices",
    "reference_step",
    "same_bits",
    "small_ints",
]
