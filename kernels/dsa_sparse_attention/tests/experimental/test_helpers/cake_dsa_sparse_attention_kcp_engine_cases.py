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

The rank side of the device-free engine tests of the KCP DSA packages
(``test_cake_dsa_sparse_attention_{det,nondet}_train_kcp_engine.py``): ``W`` CPU ranks in a ``gloo`` group
(``cake_dsa_sparse_attention_kcp_spawn.run_ranks``), the engine running the exact stand-ins of
``cake_dsa_sparse_attention_kcp_fake.py`` in place of the kernels (``_kcp_test_ops``), every result compared bit for
bit with the unpartitioned run of the same stand-ins.

:func:`engine_ranks` runs the groups the payload names (:data:`GROUPS`) and returns, per group, this rank's failure
messages (empty: the group passed on this rank):

* ``attention``: one attention call per combination of layout, ``kv_backward``, ``dkv_reduce``, ``overlap``, key-row
  dtype and form (autograd / explicit halves), with ``topk_length``, ``softmax_scale`` and ``with_o_lo`` varied
  across the combinations and ``debug_sequence`` on every other one: ``out``, ``lse``, ``dq_latent``, ``dq_rope`` and
  this rank's dK / dV bitwise; the collectives in their order and their bytes against ``..._comm_bytes``; the engine's
  key-row, accumulator, receive and mapped-index buffers against ``..._workspace_bytes``;
* ``index_keys``: the gathered indexer keys in position order (``wait_all`` both ways, the same tensor on a second
  call, an error once the attention consumed the handle, no gradient into ``index_k``), the indexer-key gather issued
  before the key-row gather, and the attention outputs with and without an ``index_keys()`` call;
* ``layers``: layer stacks (:class:`ExactLayer`): one layer, two chained layers, two micro-batches in flight on one
  context, and non-reentrant activation checkpoints of one and of two layers (``keep`` and ``regather``, the latter's
  notice once): the layer outputs and the input gradient bitwise;
* ``order``: the backward node order seen by ``Node.register_prehook`` (the attention node, then every query-path and
  gate node, then the start node, then the key path), ``order_records() == [[]]``; the query path or the gate created
  before the start: the warning and the late nodes in ``order_records()``; the query GEMM alone before the start: the
  GEMM node in ``order_records()``;
* ``materialize``: the start node's backward receives one gradient, ``None`` or 0-element (no full-size zeros), and
  the attention node's backward receives no ``lse`` gradient with ``return_lse=True``;
* ``partial``: ``torch.autograd.grad`` with respect to the queries only (no reduction is issued) or the key rows only,
  key rows without ``requires_grad``, and a retained graph's second backward (bitwise the first; the deterministic
  package replays the forward into the saved ``o_lo`` first, the non-deterministic one does not);
* ``sequence``: ranks whose contexts disagree on the collective sequence raise ``RuntimeError`` under
  ``debug_sequence`` on every rank (``W >= 2``).
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_fake import (
    BF16,
    D_QK,
    FP32,
    FP64,
    ExactLayer,
    FakeOps,
    draw_attention_problem,
    draw_indices,
    draw_layers,
    layer_forward,
    plain_layers,
    reference_indices,
    reference_step,
    same_bits,
    small_ints,
)
from tests.experimental.test_helpers.cake_dsa_sparse_attention_kcp_spawn import (
    KcpApi,
    kcp_api,
)

#: Tokens per rank (even: two zigzag chunks of 4), query heads, top-k slots, layer width and indexer-key width.
T = 8
HEADS = 2
TOPK = 6
WIDTH = 4
INDEX_DIM = 8
SEED = 20261204
LAYOUTS = ("contiguous", "zigzag")
KV_BACKWARDS = ("keep", "regather")
FORMS = ("autograd", "explicit")
DTYPES = {"bf16": BF16, "fp32": FP32}
#: The option variants the attention sweep rotates through: (name, topk_length, softmax_scale, with_o_lo).
VARIANTS = (
    ("defaults", False, None, True),
    ("topk_length", True, None, True),
    ("scale", False, 0.125, True),
    ("no_olo", True, 0.25, False),
)
COLLECTIVE_KIND = {
    "all_gather_index_keys": "all_gather",
    "all_gather_kv": "all_gather",
    "all_gather_kv_backward": "all_gather",
    "reduce_scatter_dkv": "reduce_scatter",
    "all_to_all_dkv": "all_to_all",
}
ROW_FP32 = D_QK * 4
ROW_BF16 = D_QK * 2


# ---------------------------------------------------------------------------------------------------------------------
# Collective recording
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Call:
    """One collective the engine issued: its kind, the bytes and rows of its input and output, the split sizes and
    the address of its input."""

    kind: str
    in_bytes: int
    out_bytes: int
    in_rows: int
    in_splits: Optional[list[int]] = None
    out_splits: Optional[list[int]] = None
    in_ptr: int = 0

    def logical(self, rank: int, world_size: int) -> dict[str, int]:
        """The bytes this rank sends to / receives from the other ranks (the ``..._comm_bytes`` convention)."""
        if self.kind == "all_gather":
            return {"send": self.in_bytes, "receive": self.out_bytes - self.in_bytes}
        if self.kind == "reduce_scatter":
            return {
                "send": self.in_bytes - self.out_bytes,
                "receive": (world_size - 1) * self.out_bytes,
            }
        row = self.in_bytes // max(self.in_rows, 1)
        return {
            "send": row * sum(n for j, n in enumerate(self.in_splits) if j != rank),
            "receive": row * sum(n for j, n in enumerate(self.out_splits) if j != rank),
        }


@dataclass
class Collectives:
    """Records the engine's collectives (``torch.distributed.all_gather_into_tensor``, ``reduce_scatter_tensor``,
    ``all_to_all_single``, looked up by the engine at call time) while active; ``on_issue(call)`` runs after each
    issue."""

    on_issue: Optional[Callable[[Call], None]] = None
    calls: list[Call] = field(default_factory=list)

    NAMES = {
        "all_gather_into_tensor": "all_gather",
        "reduce_scatter_tensor": "reduce_scatter",
        "all_to_all_single": "all_to_all",
    }

    def __enter__(self) -> "Collectives":
        self._saved = {name: getattr(dist, name) for name in self.NAMES}
        for name, kind in self.NAMES.items():
            setattr(dist, name, self._wrap(kind, self._saved[name]))
        return self

    def __exit__(self, *exc) -> None:
        for name, fn in self._saved.items():
            setattr(dist, name, fn)

    def _wrap(self, kind: str, fn: Callable) -> Callable:
        def issue(output, input, *args, **kwargs):
            call = Call(
                kind=kind,
                in_bytes=input.numel() * input.element_size(),
                out_bytes=output.numel() * output.element_size(),
                in_rows=int(input.shape[0]) if input.dim() else 1,
                in_splits=kwargs.get("input_split_sizes"),
                out_splits=kwargs.get("output_split_sizes"),
                in_ptr=input.data_ptr(),
            )
            self.calls.append(call)
            work = fn(output, input, *args, **kwargs)
            if self.on_issue is not None:
                self.on_issue(call)
            return work

        return issue

    def kinds(self) -> list[str]:
        return [call.kind for call in self.calls]

    def count(self, kind: str) -> int:
        return sum(1 for call in self.calls if call.kind == kind)


def step_names(ctx: Any, *, recompute: bool = False) -> list[str]:
    """The collectives of one call's forward and backward, in issue order (``recompute``: the forward's gathers twice,
    as under an activation checkpoint)."""
    gathers = (["all_gather_index_keys"] if ctx.index_key_dim else []) + [
        "all_gather_kv"
    ]
    names = gathers * (2 if recompute else 1)
    if ctx.kv_backward == "regather":
        names.append("all_gather_kv_backward")
    names.append(
        "reduce_scatter_dkv" if ctx.dkv_reduce == "reduce_scatter" else "all_to_all_dkv"
    )
    return names


def check_collectives(
    a: KcpApi, ctx: Any, calls: Sequence[Call], rank: int, label: str
) -> list[str]:
    """The calls of one step are :func:`step_names` in order and their bytes are ``..._comm_bytes(ctx)``."""
    names = step_names(ctx)
    kinds = [call.kind for call in calls]
    if kinds != [COLLECTIVE_KIND[name] for name in names]:
        return [f"{label}: collectives {kinds}, expected {names}"]
    measured: dict[str, dict[str, int]] = {}
    for name, call in zip(names, calls, strict=True):
        measured[name] = call.logical(rank, ctx.world_size)
    measured["total"] = {
        key: sum(entry[key] for entry in measured.values())
        for key in ("send", "receive")
    }
    expected = a.comm_bytes(ctx)
    if measured != expected:
        return [f"{label}: collective bytes {measured}, ..._comm_bytes {expected}"]
    return []


def check_buffers(
    a: KcpApi,
    ctx: Any,
    records: Sequence[dict],
    calls: Sequence[Call],
    indices: torch.Tensor,
    kv_dtype: torch.dtype,
    label: str,
    kv_rows_ptr: Optional[int] = None,
) -> list[str]:
    """The buffers the stand-ins saw in one step against ``..._workspace_bytes(ctx, topk, kv_dtype)``: the gathered
    (re-gathered) key rows, the accumulator, the reduction's receive buffer and the zigzag mapped indices; with
    ``kv_rows_ptr`` (the address of the caller's key rows) also the BF16 send copy: the key-row gather reads the
    caller's rows themselves when they are BF16 and contiguous, a copy otherwise."""
    ws = a.workspace_bytes(ctx, topk=int(indices.shape[1]), kv_dtype=kv_dtype)
    failures = []
    if kv_rows_ptr is not None:
        row_gathers = [
            call
            for call in calls
            if call.kind == "all_gather" and call.in_bytes == T * ROW_BF16
        ]
        if not row_gathers:
            failures.append(f"{label}: no key-row all-gather recorded")
        else:
            copied = row_gathers[0].in_ptr != kv_rows_ptr
            if copied != (kv_dtype == FP32):
                failures.append(f"{label}: send copy {copied} for {kv_dtype} key rows")
            if ws["send_rows"] != (T * ROW_BF16 if copied else 0):
                failures.append(
                    f"{label}: send_rows {ws['send_rows']}, the engine copied the rows: {copied}"
                )
    forward = [r for r in records if r["kind"] == "forward"]
    backward = [r for r in records if r["kind"] == "backward"]
    if len(forward) != 1 or len(backward) != 1:
        return [
            f"{label}: {len(forward)} forward and {len(backward)} backward calls of the kernels, expected 1 each"
        ]
    (fwd,), (bwd,) = forward, backward
    expect = {
        "forward key rows": (fwd["kv_bytes"], ws["gathered_kv"]),
        "backward key rows": (
            bwd["kv_bytes"],
            ws["regathered_kv"] or ws["gathered_kv"],
        ),
        "accumulator": (bwd["acc_bytes"], ws["dkv_accumulator"]),
        "visible rows (forward)": (fwd["kv_rows"], ctx.visible_rows),
        "visible rows (backward)": (bwd["kv_rows"], ctx.visible_rows),
    }
    reductions = [call for call in calls if call.kind != "all_gather"]
    if len(reductions) == 1:
        expect["reduction receive"] = (reductions[0].out_bytes, ws["reduction_receive"])
    else:
        failures.append(f"{label}: {len(reductions)} reductions, expected 1")
    if ctx.layout == "zigzag":
        if fwd["indices_ptr"] == indices.data_ptr():
            failures.append(
                f"{label}: zigzag kernels got the caller's positions, not the mapped rows"
            )
        expect["mapped indices"] = (fwd["indices_bytes"], ws["mapped_indices"])
    else:
        if fwd["indices_ptr"] != indices.data_ptr():
            failures.append(
                f"{label}: contiguous kernels did not get the caller's positions"
            )
        expect["mapped indices"] = (ws["mapped_indices"], 0)
    failures += [
        f"{label}: {what} {got}, expected {want}"
        for what, (got, want) in expect.items()
        if got != want
    ]
    return failures


# ---------------------------------------------------------------------------------------------------------------------
# One attention step
# ---------------------------------------------------------------------------------------------------------------------


def attention_step(
    a: KcpApi,
    ctx: Any,
    problem: Any,
    pos: torch.Tensor,
    *,
    form: str,
    kv_dtype: torch.dtype,
    topk_length: bool = False,
    softmax_scale: Optional[float] = None,
    with_o_lo: bool = True,
    index: bool = False,
    call_index_keys: Optional[bool] = None,
) -> dict[str, Any]:
    """One forward and backward of this rank's rows through ``form`` (``"autograd"`` or ``"explicit"``): ``out``,
    ``lse``, ``dq_latent``, ``dq_rope``, ``dkv`` (the key-row dtype in the autograd form, FP32 in the explicit one) and,
    with ``index``, the indexer-key results (``call_index_keys``: None -- no ``index_keys()`` call -- or its
    ``wait_all``)."""
    grad = form == "autograd"
    ql = problem.q_latent[pos].clone().requires_grad_(grad)
    qr = problem.q_rope[pos].clone().requires_grad_(grad)
    kv = problem.kv_rows[pos].to(kv_dtype).requires_grad_(grad)
    idx = problem.indices[pos].contiguous()
    tl = problem.topk_length[pos].contiguous() if topk_length else None
    dout = problem.dout[pos].contiguous()
    index_k = problem.index_k[pos].clone().requires_grad_(grad) if index else None
    options = dict(topk_length=tl, softmax_scale=softmax_scale, **a.options(with_o_lo))
    found: dict[str, Any] = {"indices": idx}
    if grad:
        handle = a.start(kv, ctx, index_k=index_k)
    else:
        handle = a.gather_start(kv, ctx, index_k=index_k)
    if call_index_keys is not None:
        keys = handle.index_keys(wait_all=call_index_keys)
        found["index_keys"] = keys
        found["index_keys_again"] = handle.index_keys() is keys
        # the second call (default wait_all=True) waits every gather, also after a first wait_all=False call
        found["gathers_waited"] = handle._index_work is None and handle._kv_work is None
    if grad:
        out, lse = a.attention(ql, qr, handle, idx, return_lse=True, **options)
        out.backward(dout)
        found.update(
            out=out.detach(), lse=lse, dq_latent=ql.grad, dq_rope=qr.grad, dkv=kv.grad
        )
    else:
        out, lse, saved = a.forward(ql, qr, handle, idx, **options)
        dq_latent, dq_rope, pending = a.backward_start(dout, saved)
        found.update(
            out=out,
            lse=lse,
            dq_latent=dq_latent,
            dq_rope=dq_rope,
            dkv=a.backward_finish(pending),
        )
    found["handle"] = handle
    found["kv_rows_ptr"] = kv.data_ptr()
    if index:
        found["index_k_grad"] = index_k.grad
    return found


def expected_step(
    ref: dict, pos: torch.Tensor, form: str, kv_dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    dkv = ref["dkv"][pos]
    return {
        "out": ref["out"][pos],
        "lse": ref["lse"][pos],
        "dq_latent": ref["dq_latent"][pos],
        "dq_rope": ref["dq_rope"][pos],
        "dkv": dkv if form == "explicit" else dkv.to(kv_dtype),
    }


def compare(found: dict, want: dict, label: str) -> list[str]:
    return [
        f"{label}: {message}"
        for name in want
        if (message := same_bits(name, found[name], want[name]))
    ]


def pick(want: dict, *names: str) -> dict:
    """The entries ``names`` of ``want``: the expected values of a step that computes only those outputs."""
    return {name: want[name] for name in names}


def _reference(
    problem: Any,
    layout: str,
    *,
    topk_length: bool,
    softmax_scale,
    with_o_lo,
    mode: str,
    real,
) -> dict:
    return reference_step(
        FakeOps(mode, real),
        problem.q_latent,
        problem.q_rope,
        problem.kv_rows,
        reference_indices(problem.indices, layout, T),
        problem.dout,
        topk_length=problem.topk_length if topk_length else None,
        softmax_scale=softmax_scale,
        with_o_lo=with_o_lo,
    )


def _context(a: KcpApi, rank: int, ops: FakeOps, **options) -> Any:
    options.setdefault("tokens_per_rank", T)
    return a.build_context(None, rank, "cpu", _kcp_test_ops=ops, **options)


# ---------------------------------------------------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------------------------------------------------


def _attention(a: KcpApi, rank: int, world_size: int) -> list[str]:
    failures: list[str] = []
    problem = draw_attention_problem(
        world_size * T, HEADS, TOPK, SEED + world_size, INDEX_DIM
    )
    ops = FakeOps(a.mode, a.single_rank)
    refs: dict[tuple, dict] = {}
    combos = itertools.product(
        LAYOUTS, KV_BACKWARDS, a.reduces, (True, False), DTYPES, FORMS
    )
    for n, (layout, kv_backward, reduce, overlap, dtype, form) in enumerate(combos):
        name, lengths, scale, with_o_lo = VARIANTS[n % len(VARIANTS)]
        label = (
            f"{layout}/{kv_backward}/{reduce}/overlap={overlap}/{dtype}/{form}/{name}"
        )
        key = (layout, name)
        if key not in refs:
            refs[key] = _reference(
                problem,
                layout,
                topk_length=lengths,
                softmax_scale=scale,
                with_o_lo=with_o_lo,
                mode=a.mode,
                real=a.single_rank,
            )
        ctx = _context(
            a,
            rank,
            ops,
            layout=layout,
            kv_backward=kv_backward,
            dkv_reduce=reduce,
            overlap=overlap,
            debug_sequence=n % 2 == 0,
        )
        pos = a.local_positions(ctx)
        first = len(ops.records)
        with Collectives() as recorded:
            found = attention_step(
                a,
                ctx,
                problem,
                pos,
                form=form,
                kv_dtype=DTYPES[dtype],
                topk_length=lengths,
                softmax_scale=scale,
                with_o_lo=with_o_lo,
            )
        failures += compare(
            found, expected_step(refs[key], pos, form, DTYPES[dtype]), label
        )
        failures += check_collectives(a, ctx, recorded.calls, rank, label)
        failures += check_buffers(
            a,
            ctx,
            ops.records[first:],
            recorded.calls,
            found["indices"],
            DTYPES[dtype],
            label,
            kv_rows_ptr=found["kv_rows_ptr"],
        )
        if not found["handle"].consumed:
            failures.append(
                f"{label}: the handle is not consumed after the attention call"
            )
    return failures


def _index_keys(a: KcpApi, rank: int, world_size: int) -> list[str]:
    failures: list[str] = []
    problem = draw_attention_problem(
        world_size * T, HEADS, TOPK, SEED + 100 + world_size, INDEX_DIM
    )
    ops = FakeOps(a.mode, a.single_rank)
    for layout, form, wait_all in itertools.product(
        LAYOUTS, FORMS, (True, False, None)
    ):
        label = f"{layout}/{form}/wait_all={wait_all}"
        ref = _reference(
            problem,
            layout,
            topk_length=False,
            softmax_scale=None,
            with_o_lo=True,
            mode=a.mode,
            real=a.single_rank,
        )
        ctx = _context(
            a, rank, ops, layout=layout, index_key_dim=INDEX_DIM, debug_sequence=True
        )
        pos = a.local_positions(ctx)
        with Collectives() as recorded:
            found = attention_step(
                a,
                ctx,
                problem,
                pos,
                form=form,
                kv_dtype=FP32,
                index=True,
                call_index_keys=wait_all,
            )
        failures += compare(found, expected_step(ref, pos, form, FP32), label)
        failures += check_collectives(a, ctx, recorded.calls, rank, label)
        gathers = [call for call in recorded.calls if call.kind == "all_gather"]
        if [call.in_bytes for call in gathers[:2]] != [T * INDEX_DIM * 2, T * ROW_BF16]:
            failures.append(
                f"{label}: gathers {[c.in_bytes for c in gathers]}: not the indexer keys, then the rows"
            )
        if wait_all is not None:
            if message := same_bits("index_keys", found["index_keys"], problem.index_k):
                failures.append(f"{label}: {message}")
            if not found["index_keys_again"]:
                failures.append(
                    f"{label}: a second index_keys() call returned another tensor"
                )
            if not found["gathers_waited"]:
                failures.append(
                    f"{label}: a second index_keys() call (wait_all=True) left a gather unwaited"
                )
        try:
            found["handle"].index_keys()
            failures.append(
                f"{label}: index_keys() after the attention call did not raise"
            )
        except RuntimeError:
            pass
        if found["index_k_grad"] is not None:
            failures.append(f"{label}: index_k received a gradient")
    return failures


@dataclass(frozen=True)
class LayerScenario:
    name: str
    layers: int
    kv_dtype: str
    kv_backward: str
    overlap: bool = True
    checkpointed: bool = False
    micro_batches: int = 1


LAYER_SCENARIOS = (
    LayerScenario("one", 1, "fp32", "keep"),
    LayerScenario("one_bf16_regather", 1, "bf16", "regather"),
    LayerScenario("one_no_overlap", 1, "fp32", "keep", overlap=False),
    LayerScenario("two", 2, "bf16", "keep"),
    LayerScenario("two_micro_batches", 1, "fp32", "keep", micro_batches=2),
    LayerScenario("checkpoint_one", 1, "fp32", "keep", checkpointed=True),
    LayerScenario("checkpoint_two", 2, "bf16", "keep", checkpointed=True),
    LayerScenario("checkpoint_regather", 1, "fp32", "regather", checkpointed=True),
)


def _kcp_stack(
    a: KcpApi,
    ctx: Any,
    layers: Sequence[ExactLayer],
    indices: Sequence[torch.Tensor],
    kv_dtype,
):
    def stack(x: torch.Tensor) -> torch.Tensor:
        for layer, idx in zip(layers, indices, strict=True):

            def attend(q_latent, q_rope, handle, gate, idx=idx):
                return a.attention(q_latent, q_rope, handle, idx, overlap_with=(gate,))

            x = layer_forward(
                layer, x, kv_dtype, lambda kv_rows: a.start(kv_rows, ctx), attend
            )
        return x

    return stack


def _layers(a: KcpApi, rank: int, world_size: int) -> list[str]:
    failures: list[str] = []
    S = world_size * T
    layers = draw_layers(2, HEADS, WIDTH, SEED + 200)
    gen = torch.Generator().manual_seed(SEED + 201)
    inputs = [small_ints((S, WIDTH), -1, 1, gen, FP64) for _ in range(2)]
    weights = [small_ints((S, WIDTH), -1, 1, gen, FP64) for _ in range(2)]
    indices = [draw_indices(S, TOPK, gen) for _ in range(2)]
    ops = FakeOps(a.mode, a.single_rank)
    for layout in LAYOUTS:
        ref_ops = FakeOps(a.mode, a.single_rank)
        ref_indices = [reference_indices(i, layout, T) for i in indices]
        refs: dict[tuple, tuple] = {}

        def reference(n: int, kv_dtype: torch.dtype, b: int) -> tuple:
            key = (n, kv_dtype, b)
            if key not in refs:
                x = inputs[b].clone().requires_grad_()
                y = plain_layers(layers[:n], x, ref_indices[:n], kv_dtype, ref_ops)
                (y * weights[b]).sum().backward()
                refs[key] = (y.detach(), x.grad)
            return refs[key]

        for n, scenario in enumerate(LAYER_SCENARIOS):
            label = f"{layout}/{scenario.name}"
            kv_dtype = DTYPES[scenario.kv_dtype]
            ctx = _context(
                a,
                rank,
                ops,
                layout=layout,
                kv_backward=scenario.kv_backward,
                dkv_reduce=a.reduces[n % len(a.reduces)],
                overlap=scenario.overlap,
                debug_sequence=True,
            )
            pos = a.local_positions(ctx)
            stack = _kcp_stack(
                a,
                ctx,
                layers[: scenario.layers],
                [i[pos].contiguous() for i in indices[: scenario.layers]],
                kv_dtype,
            )
            a.backend._WARNED.clear()
            xs = [
                inputs[b][pos].clone().requires_grad_()
                for b in range(scenario.micro_batches)
            ]
            with (
                Collectives() as recorded,
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                ys = [
                    checkpoint(stack, x, use_reentrant=False)
                    if scenario.checkpointed
                    else stack(x)
                    for x in xs
                ]
                sum((y * weights[b][pos]).sum() for b, y in enumerate(ys)).backward()
            for b, (x, y) in enumerate(zip(xs, ys, strict=True)):
                want_y, want_dx = reference(scenario.layers, kv_dtype, b)
                failures += [
                    f"{label}/batch {b}: {message}"
                    for message in (
                        same_bits("y", y.detach(), want_y[pos]),
                        same_bits("dx", x.grad, want_dx[pos]),
                    )
                    if message
                ]
            calls = scenario.layers * scenario.micro_batches
            gathers = calls * (
                (2 if scenario.checkpointed else 1)
                + (scenario.kv_backward == "regather")
            )
            if (
                recorded.count("all_gather") != gathers
                or len(recorded.calls) - gathers != calls
            ):
                failures.append(
                    f"{label}: collectives {recorded.kinds()}, expected {gathers} gathers, {calls} reductions"
                )
            messages = [
                str(w.message) for w in caught if issubclass(w.category, UserWarning)
            ]
            twice = [m for m in messages if "gathers the key rows twice" in m]
            if scenario.checkpointed and scenario.kv_backward == "regather":
                if len(twice) != 1:
                    failures.append(
                        f"{label}: {len(twice)} regather-under-recompute notices, expected 1: {messages}"
                    )
            elif twice:
                failures.append(f"{label}: unexpected regather notice: {twice}")
            if any("were created before" in m for m in messages):
                failures.append(
                    f"{label}: creation-order warning in the documented order: {messages}"
                )
    return failures


def _ancestors(node: Any) -> set:
    seen: set = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n is None or n in seen:
            continue
        seen.add(n)
        stack.extend(nxt for nxt, _ in n.next_functions)
    return seen


def install_probes(
    parts: dict, log: list, on_query: Optional[Callable[[str], None]] = None
) -> dict:
    """Node prehooks that append a label to ``log`` when the attention node, the start node, the key-path node
    (the producer of ``kv_rows``) and every query-path node (reachable from ``q_latent``, ``q_rope`` and ``gate``,
    not from the start node) run; returns ``{"attention", "start", "kv", "query": [...]}`` labels.  ``on_query(label)``
    also runs in each query-path prehook."""
    start = parts["token"].grad_fn
    trunk = _ancestors(start)
    labels: dict[str, Any] = {"query": []}

    def probe(label: str, query: bool) -> Callable:
        def hook(grad_outputs):
            log.append(label)
            if query and on_query is not None:
                on_query(label)

        return hook

    for role, node in (
        ("attention", parts["out"].grad_fn),
        ("start", start),
        ("kv", parts["kv_rows"].grad_fn),
    ):
        labels[role] = f"{role}:{node.name()}"
        node.register_prehook(probe(labels[role], False))
    walked: set = set()
    stack = [parts[name].grad_fn for name in ("q_latent", "q_rope", "gate")]
    while stack:
        node = stack.pop()
        if node is None or node in walked or node in trunk:
            continue
        walked.add(node)
        label = f"query{len(labels['query'])}:{node.name()}"
        labels["query"].append(label)
        node.register_prehook(probe(label, True))
        stack.extend(nxt for nxt, _ in node.next_functions)
    return labels


def check_order(
    log: Sequence[str], labels: dict, label: str, *, marker: Optional[str] = None
) -> list[str]:
    """The attention node first, (``marker``, the reduction issue, next), then every query-path node, then the start
    node, then the key path."""
    missing = [
        x
        for x in [labels["attention"], labels["start"], labels["kv"], *labels["query"]]
        if x not in log
    ]
    if marker is not None and marker not in log:
        missing.append(marker)
    if missing or not labels["query"]:
        return [f"{label}: nodes {missing} did not run (log {list(log)})"]
    at = {x: log.index(x) for x in log}
    query = [at[x] for x in labels["query"]]
    chain = [at[labels["attention"]]] + ([at[marker]] if marker is not None else [])
    if not (
        max(chain) < min(query)
        and max(query) < at[labels["start"]] < at[labels["kv"]]
        and chain == sorted(chain)
    ):
        return [f"{label}: backward order {list(log)}"]
    return []


def _order(a: KcpApi, rank: int, world_size: int) -> list[str]:
    failures: list[str] = []
    S = world_size * T
    (layer,) = draw_layers(1, HEADS, WIDTH, SEED + 300)
    gen = torch.Generator().manual_seed(SEED + 301)
    x_full = small_ints((S, WIDTH), -1, 1, gen, FP64)
    w_full = small_ints((S, WIDTH), -1, 1, gen, FP64)
    idx_full = draw_indices(S, TOPK, gen)
    ops = FakeOps(a.mode, a.single_rank)
    for layout, scenario in itertools.product(
        LAYOUTS, ("documented", "query_first", "head_first", "gate_first")
    ):
        label = f"{layout}/{scenario}"
        ctx = _context(a, rank, ops, layout=layout, debug_order=True)
        pos = a.local_positions(ctx)
        idx = idx_full[pos].contiguous()
        parts: dict = {}
        log: list[str] = []
        x = x_full[pos].clone().requires_grad_()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            y = layer_forward(
                layer,
                x,
                FP32,
                lambda kv_rows: a.start(kv_rows, ctx),
                lambda ql, qr, handle, gate: a.attention(
                    ql, qr, handle, idx, overlap_with=(gate,)
                ),
                query_first={"query_first": "all", "head_first": "head"}.get(
                    scenario, "none"
                ),
                gate_first=scenario == "gate_first",
                parts=parts,
            )
        labels = install_probes(parts, log)
        (y * w_full[pos]).sum().backward()
        warned = " ".join(
            str(w.message) for w in caught if "were created before" in str(w.message)
        )
        records = ctx.order_records()
        names = {x.partition(":")[2] for x in labels["query"]}
        if scenario == "documented":
            failures += check_order(log, labels, label)
            if warned:
                failures.append(f"{label}: creation-order warning: {warned}")
            if records != [[]]:
                failures.append(f"{label}: order_records() {records}, expected [[]]")
            continue
        if len(records) != 1 or not records[0] or not set(records[0]) <= names:
            failures.append(
                f"{label}: order_records() {records}: expected the late query-path nodes of {names}"
            )
        if scenario == "query_first" and not (
            "q_latent" in warned and "q_rope" in warned
        ):
            failures.append(
                f"{label}: no creation-order warning naming q_latent and q_rope: {warned!r}"
            )
        if scenario == "gate_first" and "overlap_with[0]" not in warned:
            failures.append(
                f"{label}: no creation-order warning naming overlap_with[0]: {warned!r}"
            )
        if scenario == "head_first" and records and "MmBackward0" not in records[0]:
            failures.append(
                f"{label}: the query GEMM is not among the late nodes {records}"
            )
    return failures


def _materialize(a: KcpApi, rank: int, world_size: int) -> list[str]:
    failures: list[str] = []
    problem = draw_attention_problem(world_size * T, HEADS, TOPK, SEED + 400, INDEX_DIM)
    ops = FakeOps(a.mode, a.single_rank)
    seen: dict[str, list] = {"start": [], "attention": []}
    classes = {"start": a.type("StartFunction"), "attention": a.type("Function")}
    originals = {role: cls.__dict__["backward"] for role, cls in classes.items()}

    def recorder(role: str) -> staticmethod:
        inner = originals[role].__func__

        def backward(fctx, *grads):
            seen[role].append([None if g is None else tuple(g.shape) for g in grads])
            return inner(fctx, *grads)

        return staticmethod(backward)

    try:
        for role, cls in classes.items():
            setattr(cls, "backward", recorder(role))
        for layout, kv_dtype in itertools.product(LAYOUTS, (BF16, FP32)):
            ctx = _context(a, rank, ops, layout=layout)
            attention_step(
                a,
                ctx,
                problem,
                a.local_positions(ctx),
                form="autograd",
                kv_dtype=kv_dtype,
            )
    finally:
        for role, cls in classes.items():
            setattr(cls, "backward", originals[role])
    if len(seen["start"]) != 2 * len(LAYOUTS) or len(seen["attention"]) != 2 * len(
        LAYOUTS
    ):
        failures.append(
            f"backward calls {seen}: expected {2 * len(LAYOUTS)} of each node"
        )
    for record in seen["start"]:
        if len(record) != 1 or record[0] not in (None, (0,)):
            failures.append(
                f"the start node's backward received {record}: expected one None or 0-element gradient"
            )
    for record in seen["attention"]:
        if len(record) != 2 or record[0] != (T, HEADS, 512) or record[1] is not None:
            failures.append(
                f"the attention node's backward received {record}: expected (dout, None)"
            )
    return failures


def _partial(a: KcpApi, rank: int, world_size: int) -> list[str]:
    failures: list[str] = []
    problem = draw_attention_problem(world_size * T, HEADS, TOPK, SEED + 500, INDEX_DIM)
    ops = FakeOps(a.mode, a.single_rank)
    for layout, kv_backward in itertools.product(LAYOUTS, KV_BACKWARDS):
        label = f"{layout}/{kv_backward}"
        ref = _reference(
            problem,
            layout,
            topk_length=False,
            softmax_scale=None,
            with_o_lo=True,
            mode=a.mode,
            real=a.single_rank,
        )
        ctx = _context(
            a, rank, ops, layout=layout, kv_backward=kv_backward, debug_sequence=True
        )
        pos = a.local_positions(ctx)
        want = expected_step(ref, pos, "autograd", FP32)
        idx, dout = problem.indices[pos].contiguous(), problem.dout[pos].contiguous()

        def leaves(kv_grad: bool = True):
            return (
                problem.q_latent[pos].clone().requires_grad_(),
                problem.q_rope[pos].clone().requires_grad_(),
                problem.kv_rows[pos].clone().requires_grad_(kv_grad),
            )

        # the queries only: the attention backward issues no reduction (nothing would wait it)
        gathers = ["all_gather"] * (2 if kv_backward == "regather" else 1)
        ql, qr, kv = leaves()
        with Collectives() as recorded:
            out = a.attention(ql, qr, a.start(kv, ctx), idx)
            (dq_latent,) = torch.autograd.grad(out, [ql], dout)
        if recorded.kinds() != gathers:
            failures.append(
                f"{label}/queries only: collectives {recorded.kinds()}, expected {gathers}"
            )
        failures += compare(
            {"dq_latent": dq_latent}, pick(want, "dq_latent"), f"{label}/queries only"
        )
        # the key rows only
        ql, qr, kv = leaves()
        with Collectives() as recorded:
            out = a.attention(ql, qr, a.start(kv, ctx), idx)
            (dkv,) = torch.autograd.grad(out, [kv], dout)
        failures += check_collectives(
            a, ctx, recorded.calls, rank, f"{label}/key rows only"
        )
        failures += compare({"dkv": dkv}, pick(want, "dkv"), f"{label}/key rows only")
        # key rows without requires_grad: no reduction
        ql, qr, kv = leaves(kv_grad=False)
        with Collectives() as recorded:
            out = a.attention(ql, qr, a.start(kv, ctx), idx)
            out.backward(dout)
        if recorded.count("reduce_scatter") + recorded.count("all_to_all"):
            failures.append(f"{label}/no key gradient: collectives {recorded.kinds()}")
        failures += compare(
            {"dq_latent": ql.grad, "dq_rope": qr.grad},
            pick(want, "dq_latent", "dq_rope"),
            f"{label}/no key gradient",
        )
        # a retained graph, backward twice
        ql, qr, kv = leaves()
        out = a.attention(ql, qr, a.start(kv, ctx), idx)
        out.backward(dout, retain_graph=True)
        first = {
            "dq_latent": ql.grad.clone(),
            "dq_rope": qr.grad.clone(),
            "dkv": kv.grad.clone(),
        }
        for leaf in (ql, qr, kv):
            leaf.grad = None
        before = [r for r in ops.records if r["kind"] == "forward"]
        out.backward(dout)
        replays = [r for r in ops.records if r["kind"] == "forward"][len(before) :]
        second = {"dq_latent": ql.grad, "dq_rope": qr.grad, "dkv": kv.grad}
        grads = pick(want, "dq_latent", "dq_rope", "dkv")
        failures += compare(first, grads, f"{label}/retained graph, first backward")
        failures += compare(second, grads, f"{label}/retained graph, second backward")
        expected_replays = 1 if a.mode == "det" else 0
        if len(replays) != expected_replays or not all(r["replay"] for r in replays):
            failures.append(
                f"{label}/retained graph: {replays} forward replays, expected {expected_replays}"
            )
    return failures


def _sequence(a: KcpApi, rank: int, world_size: int) -> list[str]:
    if world_size < 2:
        return []
    problem = draw_attention_problem(world_size * T, HEADS, TOPK, SEED + 600, INDEX_DIM)
    ops = FakeOps(a.mode, a.single_rank)
    dim = INDEX_DIM if rank == 0 else 0
    ctx = _context(
        a, rank, ops, layout="contiguous", index_key_dim=dim, debug_sequence=True
    )
    pos = a.local_positions(ctx)
    index_k = problem.index_k[pos].contiguous() if dim else None
    try:
        a.start(problem.kv_rows[pos].clone().requires_grad_(), ctx, index_k=index_k)
    except RuntimeError as error:
        if "differs across the ranks" in str(error):
            return []
        return [f"mismatched contexts raised another error: {error}"]
    return ["mismatched collective sequences did not raise under debug_sequence"]


GROUPS: dict[str, Callable[[KcpApi, int, int], list[str]]] = {
    "attention": _attention,
    "index_keys": _index_keys,
    "layers": _layers,
    "order": _order,
    "materialize": _materialize,
    "partial": _partial,
    "sequence": _sequence,
}


def gloo_probe(world_size: int) -> Optional[str]:
    """Why this build's gloo cannot run the engine's CPU collectives (BF16 all-gather into one tensor, FP32
    reduce-scatter of one tensor, FP32 all-to-all with split sizes), or None.  Wrong results are not a skip: they
    raise."""
    try:
        mine = torch.full((2, 3), float(dist.get_rank() + 1), dtype=BF16)
        gathered = torch.empty(2 * world_size, 3, dtype=BF16)
        dist.all_gather_into_tensor(gathered, mine, async_op=True).wait()
        received = torch.empty(2, 3)
        dist.reduce_scatter_tensor(
            received, torch.ones(2 * world_size, 3), async_op=True
        ).wait()
        out = torch.empty(world_size, 3)
        dist.all_to_all_single(
            out,
            torch.ones(world_size, 3),
            [1] * world_size,
            [1] * world_size,
            async_op=True,
        ).wait()
    except (RuntimeError, NotImplementedError, ValueError) as error:
        return (
            f"gloo in this torch build cannot run the engine's CPU collectives: {error}"
        )
    want = (
        torch.arange(1, world_size + 1)
        .to(BF16)
        .repeat_interleave(2)[:, None]
        .expand(-1, 3)
    )
    if not torch.equal(gathered, want) or not torch.equal(
        received, torch.full((2, 3), float(world_size))
    ):
        raise AssertionError(
            f"gloo returned wrong values: {gathered.tolist()} / {received.tolist()}"
        )
    return None


def engine_ranks(rank: int, world_size: int, payload: dict) -> dict:
    """Rank function of the CPU engine runs: ``payload = {"mode", "groups"}``; returns ``{"failures": {group: [...]}}``
    or ``{"skip": reason}``."""
    reason = gloo_probe(world_size)
    if reason is not None:
        return {"skip": reason}
    a = kcp_api(payload["mode"])
    failures: dict[str, list[str]] = {}
    for group in payload["groups"]:
        # an exception ends the run (the ranks' collectives may no longer match); the report carries its traceback
        failures[group] = GROUPS[group](a, rank, world_size)
        dist.barrier()
    return {"failures": failures}


__all__ = [
    "GROUPS",
    "HEADS",
    "LAYOUTS",
    "T",
    "TOPK",
    "Call",
    "Collectives",
    "attention_step",
    "check_collectives",
    "check_order",
    "compare",
    "engine_ranks",
    "expected_step",
    "gloo_probe",
    "install_probes",
    "step_names",
]
