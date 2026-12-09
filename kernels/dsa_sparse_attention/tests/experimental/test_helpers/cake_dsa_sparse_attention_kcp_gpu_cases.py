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

The rank side of the GPU tests of the KCP DSA packages (``test_cake_dsa_sparse_attention_{det,nondet}_train_kcp_
{naive,bits,order}.py``): ``W`` ranks, one GPU each, in an NCCL group (``cake_dsa_sparse_attention_kcp_spawn.
run_ranks(..., backend="nccl")``).

* :func:`naive_ranks`: the 32-draw judge of ``tests/cake_naive.py``.  On every draw each rank draws the whole
  sequence (``make_inputs`` of the family's reference helper: one causal document of ``S = W T`` tokens, rank 0's
  draw broadcast to all), runs one training step of its own tokens through the autograd entries (``..._kcp_start`` +
  ``..._kcp``) and gathers ``out``, ``lse``, ``dq_latent``, ``dq_rope`` and its own key rows' dK / dV to rank 0,
  which puts them in position order and judges each against the FP64 oracle of the whole sequence beside the naive
  BF16 tier (``cake_dsa_sparse_attention_naive.py``).  Rank 0 also runs the plain single-GPU entry over the whole
  sequence on the same draws and judges it the same way: recorded beside the KCP verdicts, not gated.
* :func:`det_bits_ranks`: the deterministic package's bits on one draw, per layout: run to run, the explicit halves,
  ``overlap=False`` and ``kv_backward="regather"`` against the autograd call, BF16 key rows (their dK / dV the BF16
  rounding of the FP32 rows), a retained graph's second backward, and a layer (GEMMs around the attention) under a
  non-reentrant activation checkpoint against the same layer without it, under
  ``torch.use_deterministic_algorithms(True)``.
* :func:`nondet_alert_ranks`: under ``torch.use_deterministic_algorithms(True)`` the non-deterministic package's
  forward runs and its backward (autograd and explicit) raises PyTorch's alert on every rank, with no gradient; with
  ``warn_only=True`` it warns and runs.
* :func:`order_ranks`: a layer with the real kernels: the backward node order (the attention node, the reduction
  issue, every query-path and gate node, the start node, the key path), a CUDA event recorded at the reduction issue
  before the one recorded at the first query-path node, and ``order_records() == [[]]``.
* :func:`refusal_ranks` (one rank, the exact stand-ins on the GPU): CUDA-graph capture of the start, the explicit
  start, the attention and the explicit backward raises ``NotImplementedError``; the attention, ``index_keys()`` and
  the reduction's finish on another stream than the start's raise ``ValueError``; each handle is then finished on its
  own stream.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_engine_cases import (
    Collectives,
    check_order,
    install_probes,
)
from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_fake import (
    BF16,
    D_LATENT,
    D_QK,
    FP32,
    FakeOps,
    draw_attention_problem,
    same_bits,
)
from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_spawn import (
    KcpApi,
    kcp_api,
)

#: The softmax scale of the target model (a 192-wide query-key head dimension), as in the family's head tests.
SCALE = 192**-0.5
DTYPES = {"bf16": BF16, "fp32": FP32}
#: The judged outputs: per query row, and the key rows' dK / dV (latent and rope columns).
OUTPUTS = ("out", "lse", "dq_latent", "dq_rope", "dkv_latent", "dk_rope")
ALERT = "does not have a deterministic implementation"
#: The width of the layers of the bits and order tests.
WIDTH = 256


def kcp_over_plain(verdicts: dict, plain: dict) -> dict:
    """Per output and norm (of :func:`naive_ranks`' verdicts), the KCP call's median and largest error over the
    plain entry's (None where the plain entry's error is 0)."""
    ratios = {}
    for name, verdict in verdicts.items():
        if name not in plain:
            continue
        ratios[name] = {
            norm: [
                ours / theirs if theirs else None
                for ours, theirs in zip(
                    errors["ours"], plain[name]["norms"][norm]["ours"], strict=True
                )
            ]
            for norm, errors in verdict["norms"].items()
        }
    return ratios


def _device(rank: int) -> torch.device:
    return torch.device("cuda", rank)


def _draw(seed: int, S: int, heads: int, topk: int, device: torch.device):
    """The whole-sequence inputs of one draw (one causal document of ``S`` tokens), rank 0's broadcast to all."""
    from tests.experimental.test_helpers.cake_dsa_sparse_attention_nondet_train_reference import (
        make_inputs,
    )

    inp = make_inputs([S], [S], seed=seed, topk=topk, heads=heads, device=device)
    for name in (
        "q_latent",
        "q_rope",
        "kv_latent",
        "k_rope",
        "dout",
        "idx_global",
        "topk_length",
    ):
        dist.broadcast(getattr(inp, name), src=0)
    return inp


def _broadcast(*tensors: torch.Tensor) -> None:
    for t in tensors:
        dist.broadcast(t, src=0)


def _to_global(
    local: torch.Tensor, every: torch.Tensor, rank: int
) -> Optional[torch.Tensor]:
    """Gather every rank's ``local`` rows; on rank 0 the whole tensor in position order (``every``: the position of
    each gathered row), None elsewhere."""
    buffer = torch.empty(
        (every.numel(),) + tuple(local.shape[1:]),
        dtype=local.dtype,
        device=local.device,
    )
    dist.all_gather_into_tensor(buffer, local.contiguous())
    if rank != 0:
        return None
    full = torch.empty_like(buffer)
    full[every] = buffer
    return full


def _kcp_step(
    a: KcpApi,
    ctx: Any,
    inp: Any,
    pos: torch.Tensor,
    case: dict,
    *,
    form: str = "autograd",
    kv_dtype: Optional[torch.dtype] = None,
    retain: bool = False,
) -> dict[str, Any]:
    """One training step of this rank's tokens: ``out``, ``lse``, ``dq_latent``, ``dq_rope`` and ``dkv`` (the key-row
    dtype in the autograd form, FP32 in the explicit one); with ``retain`` also the second backward of the retained
    graph (``second``)."""
    kv_dtype = DTYPES[case["kv_dtype"]] if kv_dtype is None else kv_dtype
    grad = form == "autograd"
    ql = inp.q_latent[pos].requires_grad_(grad)
    qr = inp.q_rope[pos].requires_grad_(grad)
    kv = (
        torch.cat([inp.kv_latent, inp.k_rope], -1)[pos]
        .to(kv_dtype)
        .requires_grad_(grad)
    )
    idx = inp.idx_global[pos]
    tl = inp.topk_length[pos] if case.get("topk_length") else None
    dout = inp.dout[pos]
    options = dict(
        topk_length=tl, softmax_scale=SCALE, **a.options(case.get("with_o_lo", True))
    )
    if not grad:
        out, lse, saved = a.forward(ql, qr, a.gather_start(kv, ctx), idx, **options)
        dq_latent, dq_rope, pending = a.backward_start(dout, saved)
        return {
            "out": out,
            "lse": lse,
            "dq_latent": dq_latent,
            "dq_rope": dq_rope,
            "dkv": a.backward_finish(pending),
        }
    handle = a.start(kv, ctx)
    out, lse = a.attention(ql, qr, handle, idx, return_lse=True, **options)
    out.backward(dout, retain_graph=retain)
    found = {
        "out": out.detach(),
        "lse": lse.detach(),
        "dq_latent": ql.grad,
        "dq_rope": qr.grad,
        "dkv": kv.grad,
    }
    if retain:
        first = {name: t.clone() for name, t in found.items()}
        for leaf in (ql, qr, kv):
            leaf.grad = None
        out.backward(dout)
        first["second"] = {"dq_latent": ql.grad, "dq_rope": qr.grad, "dkv": kv.grad}
        found = first
    return found


def _named(full: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The judged outputs of a step's whole-sequence results (``dkv`` split into its latent and rope columns)."""
    return {
        "out": full["out"],
        "lse": full["lse"],
        "dq_latent": full["dq_latent"],
        "dq_rope": full["dq_rope"],
        "dkv_latent": full["dkv"][:, :D_LATENT],
        "dk_rope": full["dkv"][:, D_LATENT:],
    }


def _plain_step(a: KcpApi, inp: Any, case: dict) -> dict[str, torch.Tensor]:
    """The plain single-GPU autograd entry over the whole sequence (FP32 dK / dV through ``dkv_acc`` when the case's
    key rows are FP32)."""
    leaves = [
        t.detach().clone().requires_grad_()
        for t in (inp.q_latent, inp.q_rope, inp.kv_latent, inp.k_rope)
    ]
    options = dict(
        topk_length=inp.topk_length if case.get("topk_length") else None,
        softmax_scale=SCALE,
        return_lse=True,
        **a.options(case.get("with_o_lo", True)),
    )
    acc = None
    if DTYPES[case["kv_dtype"]] == FP32:
        acc = torch.zeros(inp.total_k, D_QK, dtype=FP32, device=inp.q_latent.device)
        options["dkv_acc"] = acc
    out, lse = a.plain(*leaves, inp.idx_global, **options)
    out.backward(inp.dout)
    dkv = acc if acc is not None else torch.cat([leaves[2].grad, leaves[3].grad], -1)
    return _named(
        {
            "out": out.detach(),
            "lse": lse.detach(),
            "dq_latent": leaves[0].grad,
            "dq_rope": leaves[1].grad,
            "dkv": dkv,
        }
    )


def naive_ranks(rank: int, world_size: int, payload: dict) -> dict:
    """``payload = {"mode", "case", "seed"}``; rank 0 returns ``{"verdicts", "failures", "plain", "plain_failures"}``
    (the KCP verdicts gated, the plain entry's recorded)."""
    from tests.cake_naive import DRAWS, TIERS, TierJudge, contract, draw_seed
    from tests.experimental.test_helpers import cake_dsa_sparse_attention_naive as nv

    (tier,) = TIERS
    a = kcp_api(payload["mode"])
    case = payload["case"]
    device = _device(rank)
    T = case["tokens_per_rank"]
    S = world_size * T
    ctx = a.build_context(
        None,
        rank,
        device,
        tokens_per_rank=T,
        layout=case["layout"],
        kv_backward=case["kv_backward"],
        dkv_reduce=case.get("dkv_reduce", a.reduces[0]),
    )
    pos = a.local_positions(ctx)
    every = torch.empty(S, dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(every, pos)
    judges = {"kcp": TierJudge(DRAWS), "plain": TierJudge(DRAWS)}
    failures: dict[str, list[str]] = {"kcp": [], "plain": []}
    for j in range(DRAWS):
        inp = _draw(
            draw_seed(payload["seed"], j), S, case["heads"], case["topk"], device
        )
        local = _kcp_step(a, ctx, inp, pos, case)
        full = {name: _to_global(t, every, rank) for name, t in local.items()}
        if rank != 0:
            continue
        problem = nv.rope_problem(
            inp,
            indices=inp.idx_global,
            topk_length=inp.topk_length if case.get("topk_length") else None,
            scale=SCALE,
        )
        runs = {"kcp": _named(full), "plain": _plain_step(a, inp, case)}
        oracle = nv.outputs(problem, torch.float64)
        naive = nv.outputs(problem, nv.NAIVE_DTYPE)
        for which, got in runs.items():
            try:
                nv.assert_contract(which, problem, got)
            except AssertionError as error:
                failures[which].append(f"draw {j}: {error}")
            for name in OUTPUTS:
                if message := contract(name, got[name], oracle[name]):
                    failures[which].append(f"draw {j}: {message}")
                    if got[name].shape != oracle[name].shape:
                        continue
                judges[which].add(name, j, got[name], oracle[name], {tier: naive[name]})
        torch.cuda.synchronize(device)
    if rank != 0:
        return {}
    return {
        "verdicts": judges["kcp"].verdicts(),
        "failures": failures["kcp"] + judges["kcp"].failures(),
        "plain": judges["plain"].verdicts(),
        "plain_failures": failures["plain"] + judges["plain"].failures(),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Layers with the real kernels
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class GpuLayer:
    """BF16 weights of one layer: ``w_kv [D, 576]``, ``w_q [D, H * 576]``, ``w_g [D, H * 512]``, ``w_o [H * 512, D]``
    (rank 0's draw on every rank)."""

    heads: int
    w_kv: torch.Tensor
    w_q: torch.Tensor
    w_g: torch.Tensor
    w_o: torch.Tensor

    def weights(self) -> tuple[torch.Tensor, ...]:
        return (self.w_kv, self.w_q, self.w_g, self.w_o)


def draw_gpu_layer(heads: int, seed: int, device: torch.device) -> GpuLayer:
    gen = torch.Generator(device=device).manual_seed(seed)

    def weight(rows: int, cols: int) -> torch.Tensor:
        return (torch.randn(rows, cols, device=device, generator=gen) * rows**-0.5).to(
            BF16
        )

    layer = GpuLayer(
        heads=heads,
        w_kv=weight(WIDTH, D_QK),
        w_q=weight(WIDTH, heads * D_QK),
        w_g=weight(WIDTH, heads * D_LATENT),
        w_o=weight(heads * D_LATENT, WIDTH),
    )
    _broadcast(*layer.weights())
    return layer


def gpu_layer_forward(
    a: KcpApi,
    ctx: Any,
    layer: GpuLayer,
    x: torch.Tensor,
    idx: torch.Tensor,
    *,
    parts: Optional[dict] = None,
) -> torch.Tensor:
    """The key path ``x @ w_kv``, the start, the packed query ``x @ w_q`` (its latent and rope slices go to the
    kernels as they are), the gate ``sigmoid(x @ w_g)``, the attention and the tail ``(out * gate) @ w_o``."""
    T, H = int(x.shape[0]), layer.heads
    kv_rows = x @ layer.w_kv
    handle = a.start(kv_rows, ctx)
    token = handle.token
    q = (x @ layer.w_q).view(T, H, D_QK)
    q_latent, q_rope = q[..., :D_LATENT], q[..., D_LATENT:]
    gate = torch.sigmoid(x @ layer.w_g)
    out = a.attention(
        q_latent, q_rope, handle, idx, softmax_scale=SCALE, overlap_with=(gate,)
    )
    if parts is not None:
        parts.update(
            kv_rows=kv_rows,
            token=token,
            q_latent=q_latent,
            q_rope=q_rope,
            gate=gate,
            out=out,
        )
    return (out.reshape(T, H * D_LATENT) * gate) @ layer.w_o


def _layer_run(
    a, ctx, layer, x_full, dy_full, idx, pos, *, checkpointed: bool
) -> dict[str, torch.Tensor]:
    x = x_full[pos].clone().requires_grad_()
    weights = [w.clone().requires_grad_() for w in layer.weights()]
    trained = GpuLayer(layer.heads, *weights)

    def run(x):
        return gpu_layer_forward(a, ctx, trained, x, idx)

    y = checkpoint(run, x, use_reentrant=False) if checkpointed else run(x)
    y.backward(dy_full[pos])
    found = {"y": y.detach(), "dx": x.grad}
    found.update(
        (f"d{name}", w.grad)
        for name, w in zip(("w_kv", "w_q", "w_g", "w_o"), weights, strict=True)
    )
    return found


def _compare(found: dict, want: dict, label: str) -> list[str]:
    return [
        f"{label}: {message}"
        for name in want
        if (message := same_bits(name, found[name], want[name]))
    ]


def det_bits_ranks(rank: int, world_size: int, payload: dict) -> dict:
    """``payload = {"layouts", "tokens_per_rank", "heads", "topk", "seed"}``; returns ``{"failures": [...]}``."""
    torch.use_deterministic_algorithms(True)
    a = kcp_api("det")
    device = _device(rank)
    T, H = payload["tokens_per_rank"], payload["heads"]
    S = world_size * T
    failures: list[str] = []
    case = {"kv_dtype": "fp32"}
    for n, layout in enumerate(payload["layouts"]):
        seed = payload["seed"] + 10 * n

        def context(**options):
            return a.build_context(
                None, rank, device, tokens_per_rank=T, layout=layout, **options
            )

        inp = _draw(seed, S, H, payload["topk"], device)
        base = context()
        pos = a.local_positions(base)
        first = _kcp_step(a, base, inp, pos, case)
        runs = {
            "run to run": _kcp_step(a, base, inp, pos, case),
            "explicit halves": _kcp_step(a, base, inp, pos, case, form="explicit"),
            "overlap=False": _kcp_step(a, context(overlap=False), inp, pos, case),
            "kv_backward=regather": _kcp_step(
                a, context(kv_backward="regather"), inp, pos, case
            ),
        }
        for label, found in runs.items():
            failures += _compare(found, first, f"{layout}/{label}")
        bf16 = _kcp_step(a, base, inp, pos, case, kv_dtype=BF16)
        want = dict(first, dkv=first["dkv"].to(BF16))
        failures += _compare(bf16, want, f"{layout}/BF16 key rows")
        retained = _kcp_step(a, base, inp, pos, case, retain=True)
        failures += _compare(
            retained, first, f"{layout}/retained graph, first backward"
        )
        second = {name: first[name] for name in ("dq_latent", "dq_rope", "dkv")}
        failures += _compare(
            retained["second"], second, f"{layout}/retained graph, second backward"
        )
        # a layer of GEMMs around the attention, checkpointed or not
        layer = draw_gpu_layer(H, seed + 1, device)
        gen = torch.Generator(device=device).manual_seed(seed + 2)
        x_full = torch.randn(S, WIDTH, device=device, generator=gen).to(BF16)
        dy_full = torch.randn(S, WIDTH, device=device, generator=gen).to(BF16)
        _broadcast(x_full, dy_full)
        idx = inp.idx_global[pos]
        plain = _layer_run(
            a, base, layer, x_full, dy_full, idx, pos, checkpointed=False
        )
        failures += _compare(
            _layer_run(a, base, layer, x_full, dy_full, idx, pos, checkpointed=False),
            plain,
            f"{layout}/layer twice",
        )
        failures += _compare(
            _layer_run(a, base, layer, x_full, dy_full, idx, pos, checkpointed=True),
            plain,
            f"{layout}/checkpointed layer",
        )
    torch.cuda.synchronize(device)
    return {"failures": failures}


def nondet_alert_ranks(rank: int, world_size: int, payload: dict) -> dict:
    """``payload = {"layouts", "tokens_per_rank", "heads", "topk", "seed"}``; returns ``{"failures": [...]}``."""
    a = kcp_api("nondet")
    device = _device(rank)
    T, H = payload["tokens_per_rank"], payload["heads"]
    S = world_size * T
    failures: list[str] = []
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    for n, layout in enumerate(payload["layouts"]):
        inp = _draw(payload["seed"] + n, S, H, payload["topk"], device)
        ctx = a.build_context(None, rank, device, tokens_per_rank=T, layout=layout)
        pos = a.local_positions(ctx)
        kv_rows = torch.cat([inp.kv_latent, inp.k_rope], -1)[pos]
        idx, dout = inp.idx_global[pos], inp.dout[pos]
        try:
            torch.use_deterministic_algorithms(True)
            leaves = [
                inp.q_latent[pos].requires_grad_(),
                inp.q_rope[pos].requires_grad_(),
                kv_rows.requires_grad_(),
            ]
            out = a.attention(
                leaves[0], leaves[1], a.start(leaves[2], ctx), idx, softmax_scale=SCALE
            )
            try:
                out.backward(dout)
                failures.append(
                    f"{layout}: the autograd backward did not raise under deterministic algorithms"
                )
            except RuntimeError as error:
                if ALERT not in str(error):
                    failures.append(
                        f"{layout}: the autograd backward raised another error: {error}"
                    )
            if any(leaf.grad is not None for leaf in leaves):
                failures.append(
                    f"{layout}: a leaf received a gradient from the refused backward"
                )
            out, lse, saved = a.forward(
                inp.q_latent[pos],
                inp.q_rope[pos],
                a.gather_start(kv_rows.detach(), ctx),
                idx,
                softmax_scale=SCALE,
            )
            try:
                a.backward_start(dout, saved)
                failures.append(
                    f"{layout}: the explicit backward did not raise under deterministic algorithms"
                )
            except RuntimeError as error:
                if ALERT not in str(error):
                    failures.append(
                        f"{layout}: the explicit backward raised another error: {error}"
                    )
            torch.use_deterministic_algorithms(True, warn_only=True)
            leaves = [t.detach().clone().requires_grad_() for t in leaves]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = a.attention(
                    leaves[0],
                    leaves[1],
                    a.start(leaves[2], ctx),
                    idx,
                    softmax_scale=SCALE,
                )
                out.backward(dout)
            if not any(ALERT in str(w.message) for w in caught):
                failures.append(f"{layout}: warn_only=True did not warn")
            if any(leaf.grad is None for leaf in leaves):
                failures.append(f"{layout}: warn_only=True did not run the backward")
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    torch.cuda.synchronize(device)
    return {"failures": failures}


def order_ranks(rank: int, world_size: int, payload: dict) -> dict:
    """``payload = {"mode", "tokens_per_rank", "heads", "topk", "seed"}``; returns ``{"failures": [...]}``."""
    a = kcp_api(payload["mode"])
    device = _device(rank)
    T, H = payload["tokens_per_rank"], payload["heads"]
    S = world_size * T
    failures: list[str] = []
    inp = _draw(payload["seed"], S, H, payload["topk"], device)
    layer = draw_gpu_layer(H, payload["seed"] + 1, device)
    gen = torch.Generator(device=device).manual_seed(payload["seed"] + 2)
    x_full = torch.randn(S, WIDTH, device=device, generator=gen).to(BF16)
    dy_full = torch.randn(S, WIDTH, device=device, generator=gen).to(BF16)
    _broadcast(x_full, dy_full)
    for layout in ("contiguous", "zigzag"):
        for reduce in a.reduces:
            label = f"{layout}/{reduce}"
            ctx = a.build_context(
                None,
                rank,
                device,
                tokens_per_rank=T,
                layout=layout,
                dkv_reduce=reduce,
                debug_order=True,
            )
            pos = a.local_positions(ctx)
            x = x_full[pos].clone().requires_grad_()
            parts: dict = {}
            log: list[str] = []
            events: dict[str, torch.cuda.Event] = {}

            def mark(name: str) -> Callable:
                def record(*_):
                    if name not in events:
                        events[name] = torch.cuda.Event(enable_timing=True)
                        events[name].record()

                return record

            def on_issue(call, issued=mark("reduction")):
                if call.kind != "all_gather":
                    log.append("reduction")
                    issued()

            y = gpu_layer_forward(a, ctx, layer, x, inp.idx_global[pos], parts=parts)
            labels = install_probes(parts, log, on_query=mark("query"))
            with Collectives(on_issue=on_issue):
                y.backward(dy_full[pos])
            torch.cuda.synchronize(device)
            failures += check_order(log, labels, label, marker="reduction")
            if set(events) == {"reduction", "query"}:
                gap = events["reduction"].elapsed_time(events["query"])
                if gap < 0:
                    failures.append(
                        f"{label}: the first query-path node ran {-gap:.3f} ms before the reduction issue"
                    )
            else:
                failures.append(
                    f"{label}: events {sorted(events)}: expected the reduction issue and a query node"
                )
            if ctx.order_records() != [[]]:
                failures.append(
                    f"{label}: order_records() {ctx.order_records()}, expected [[]]"
                )
    return {"failures": failures}


def _expect(
    error: type, fn: Callable[[], Any], what: str, failures: list[str], match: str
) -> None:
    try:
        fn()
    except error as raised:
        if match not in str(raised):
            failures.append(f"{what}: {error.__name__} without {match!r}: {raised}")
        return
    except Exception as raised:  # noqa: BLE001 - reported
        failures.append(
            f"{what}: raised {type(raised).__name__}: {raised}, expected {error.__name__}"
        )
        return
    failures.append(f"{what}: did not raise {error.__name__}")


def _captured(stream: torch.cuda.Stream, fn: Callable[[], Any]) -> Callable[[], Any]:
    def run():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            fn()

    return run


def refusal_ranks(rank: int, world_size: int, payload: dict) -> dict:
    """``payload = {"mode"}``, one rank; returns ``{"failures": [...]}``."""
    a = kcp_api(payload["mode"])
    device = _device(rank)
    T, heads, topk, dim = 128, 2, 6, 8
    problem = draw_attention_problem(T, heads, topk, 20261205, dim)
    ctx = a.build_context(
        None,
        rank,
        device,
        tokens_per_rank=T,
        layout="contiguous",
        index_key_dim=dim,
        _kcp_test_ops=FakeOps(a.mode, a.single_rank),
    )
    q_latent, q_rope = problem.q_latent.to(device), problem.q_rope.to(device)
    kv_rows, idx = problem.kv_rows.to(device), problem.indices.to(device)
    index_k, dout = problem.index_k.to(device), problem.dout.to(device)
    side = torch.cuda.Stream(device)
    failures: list[str] = []
    capture = "CUDA-graph capture"

    def leaf(t):
        return t.clone().requires_grad_()

    # capture of the starts (every tensor allocated before the capture)
    kv_leaf = leaf(kv_rows)
    _expect(
        NotImplementedError,
        _captured(side, lambda: a.start(kv_leaf, ctx, index_k=index_k)),
        "start under capture",
        failures,
        capture,
    )
    _expect(
        NotImplementedError,
        _captured(side, lambda: a.gather_start(kv_rows, ctx, index_k=index_k)),
        "gather_start under capture",
        failures,
        capture,
    )
    # capture of the attention (started on the capture stream), then the call on that stream
    with torch.cuda.stream(side):
        handle = a.start(leaf(kv_rows), ctx, index_k=index_k)
    _expect(
        NotImplementedError,
        _captured(side, lambda: a.attention(q_latent, q_rope, handle, idx)),
        "attention under capture",
        failures,
        capture,
    )
    with torch.cuda.stream(side):
        a.attention(leaf(q_latent), leaf(q_rope), handle, idx).backward(dout)
    # capture of the explicit backward, then the backward on its stream
    with torch.cuda.stream(side):
        out, lse, saved = a.forward(
            q_latent, q_rope, a.gather_start(kv_rows, ctx, index_k=index_k), idx
        )
    _expect(
        NotImplementedError,
        _captured(side, lambda: a.backward_start(dout, saved)),
        "backward_start under capture",
        failures,
        capture,
    )
    with torch.cuda.stream(side):
        a.backward_finish(a.backward_start(dout, saved)[2])
    torch.cuda.synchronize(device)
    # another stream than the start's
    stream = "stream"
    handle = a.start(leaf(kv_rows), ctx, index_k=index_k)

    def on_side(fn):
        def run():
            with torch.cuda.stream(side):
                return fn()

        return run

    _expect(
        ValueError,
        on_side(lambda: handle.index_keys()),
        "index_keys on another stream",
        failures,
        stream,
    )
    _expect(
        ValueError,
        on_side(lambda: a.attention(q_latent, q_rope, handle, idx)),
        "attention on another stream",
        failures,
        stream,
    )
    a.attention(leaf(q_latent), leaf(q_rope), handle, idx).backward(dout)
    out, lse, saved = a.forward(
        q_latent, q_rope, a.gather_start(kv_rows, ctx, index_k=index_k), idx
    )
    pending = a.backward_start(dout, saved)[2]
    _expect(
        ValueError,
        on_side(lambda: a.backward_finish(pending)),
        "backward_finish on another stream",
        failures,
        stream,
    )
    a.backward_finish(pending)
    torch.cuda.synchronize(device)
    return {"failures": failures}


__all__ = [
    "ALERT",
    "OUTPUTS",
    "SCALE",
    "GpuLayer",
    "det_bits_ranks",
    "draw_gpu_layer",
    "gpu_layer_forward",
    "kcp_over_plain",
    "naive_ranks",
    "nondet_alert_ranks",
    "order_ranks",
    "refusal_ranks",
]
