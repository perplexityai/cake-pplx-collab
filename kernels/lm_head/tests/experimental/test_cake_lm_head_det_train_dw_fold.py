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

The weight-gradient label residual fold of the deterministic package (``cake_backend`` / ``cake_backend_opt_in``).
On the reference backend, which runs on any device: the reference fold bitwise against a per-element double-fma model
(the finite guard, ``R = 0``, ``X = +-0``, infinite / NaN ``X``, two rows on one label, labels outside the vocabulary),
the label index it reads, the fold operands and their fail-closed checks; per route / form / entry (dW-only calls too)
that every ``dW`` row is folded exactly once, with label residuals equal to those recomputed from the call's own
logits and statistics, that ``dW`` is the reference fold of the call's FP32 values with operands the test forms
itself, and that ``loss`` / ``logp`` / ``dX`` keep their bits; that every autograd Function keeps the labels its fold
reads through ``save_for_backward`` and saves ``X`` once; that every counted dW-only plan zero-fills ``rlab``; the one
``fl_xvec`` of a call and ``fl_hot`` on the casts only; the host's stage order of any registry order; the memory
model's fold entries, phase by phase.  On a supported GPU (the ``cake`` backend): every dW form -- eager, explicit,
autograd, retained graph, kept logits, temperature, the opt-in fast and budget forms (``"fused_ip"`` pieces,
``"partial_ip"``, vocabulary blocks), counted, dW only, the prepared runner -- bitwise the reference fold of the plain
chunk loop's accumulator, with the residuals every fold reads equal to those recomputed from the call's own ``logp``;
three runs of one bit pattern; and a captured runner replaying new labels.
"""

import collections
import contextlib
import dataclasses
import math
import types

import pytest
import torch

from tests.cake.test_helpers.cake_package import cake_package
from tests.experimental.test_helpers.cake_lm_head_loss_reference import make_inputs

cake_backend = cake_package("cake.cake_lm_head_det_train", "cake_backend")
opt_in = cake_package("cake.cake_lm_head_det_train", "cake_backend_opt_in")
cake_jit = cake_package("cake.cake_lm_head_det_train", "cake_jit")

# the reference backend's device: the GPU when it is a supported target, else the CPU (as the backend suite)
DEV = torch.device(
    "cuda"
    if torch.cuda.is_available()
    and torch.cuda.get_device_capability(0)
    in cake_backend.SUPPORTED_COMPUTE_CAPABILITIES
    else "cpu"
)
SEED = 20261128
H_HOST, V_HOST = 256, 512
SCAN = cake_backend.DW_FOLD_MODES["scan"]
INDEX = cake_backend.DW_FOLD_MODES["index"]
SCAN_MAX = cake_backend.DW_FOLD_SCAN_MAX_ROWS
# the published fold forms of the deterministic package's weight-gradient cast (``_fold`` after ``_tma``, before
# ``_dcnt``)
FOLD_STAGES = (
    "gemm_dw_cast_bf16_fold",
    "gemm_dw_cast_f32_fold",
    "gemm_dw_cast_f32_gn_fold",
    "gemm_dw_cast_bf16_tma_fold",
    "gemm_dw_cast_bf16_fold_dcnt",
    "gemm_dw_cast_bf16_tma_fold_dcnt",
)


# ---------------------------------------------------------------------------------------------------------------------
# The reference fold against the per-element model


def _f32(value: float) -> float:
    """One rounding of a Python double to FP32 (round to nearest even; overflow to infinity)."""
    return float(torch.tensor(value, dtype=torch.float64).to(torch.float32))


def _model_fold(acc, labels, rlab, x, xmap=None, v0=0) -> torch.Tensor:
    """The fold of the rows ``[v0, v0 + rows)`` of ``acc`` element by element in Python: an element whose value is
    finite before the fold takes, for each loop row ``j`` whose full-width label is its vocabulary row (ascending
    ``j``), ``val = f32(val + r_j * x)`` where ``r_j != 0`` and ``x = X[xrow_j, h] != 0`` -- the product of the doubles
    is exact, the sum rounds once to a double and once to FP32."""
    out = acc.detach().cpu().clone()
    rows, hidden = (int(n) for n in out.shape)
    lab = [int(v) for v in labels.cpu().tolist()]
    r = rlab.cpu().tolist()
    xf = x.detach().cpu().float()
    xm = None if xmap is None else [int(v) for v in xmap.cpu().tolist()]
    for y in range(rows):
        js = [j for j, v in enumerate(lab) if v == v0 + y]
        for h in range(hidden):
            val = float(out[y, h])
            if not js or not math.isfinite(val):
                continue
            for j in js:
                xv = float(xf[j if xm is None else xm[j], h])
                if r[j] != 0 and xv != 0:
                    val = _f32(val + r[j] * xv)
            out[y, h] = val
    return out


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality of two FP32 tensors (NaN matches NaN; signed zeros differ)."""
    a, b = a.detach().cpu(), b.detach().cpu()
    nan_a, nan_b = torch.isnan(a), torch.isnan(b)
    if not torch.equal(nan_a, nan_b):
        return False
    return torch.equal(
        torch.where(nan_a, torch.zeros_like(a), a).view(torch.int32),
        torch.where(nan_b, torch.zeros_like(b), b).view(torch.int32),
    )


def _residuals(n: int, gen: torch.Generator) -> torch.Tensor:
    """FP32 label residuals as the producers form them: ``a - f32(bf16(a))``, at most 16 significant bits."""
    a = torch.randn(n, generator=gen) * 0.3
    return (a - a.to(torch.bfloat16).float()).to(torch.float32)


def _fold_values(labels, rlab, x, xmap, vocab, v0=0):
    """The fold operands of a call (:func:`fold_operand_values`), the label index built by its torch twin above the
    scan bound."""
    n = int(labels.numel())
    off = ent = None
    if n > SCAN_MAX:
        off, ent = cake_backend.label_index_reference(labels, vocab, xmap)
    dummy = torch.zeros(16, dtype=torch.float32)
    return cake_backend.fold_operand_values(
        labels, rlab, x, xmap, vocab=vocab, v0=v0, dummy=dummy, off=off, ent=ent
    )


def _problem(n: int, *, vocab: int, hidden: int, compact: bool, seed: int):
    """A fold problem of ``n`` loop rows with every special case: labels outside the vocabulary (``-100``, ``-1``,
    ``V``, ``V + 3``, ``2^40``), several rows on one label, ``R = 0`` rows, ``X`` elements ``+0`` / ``-0`` and an
    infinite and a NaN element on label rows, accumulator values ``+-inf`` / NaN / ``-0`` / subnormal."""
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, vocab, (n,), generator=gen, dtype=torch.int64)
    labels[1] = labels[0]  # two rows on one label
    labels[2] = labels[0]
    for j, bad in zip(range(3, 8), (-100, -1, vocab, vocab + 3, 1 << 40)):
        labels[j] = bad
    rlab = _residuals(n, gen)
    rlab[8] = 0.0  # R = 0 on a valid row
    rlab[0] = rlab[0] if rlab[0] != 0 else 2.0**-20
    rows_x = n + 5 if compact else n
    x = (torch.randn(rows_x, hidden, generator=gen) * 0.7).to(torch.bfloat16)
    xmap = torch.randperm(rows_x, generator=gen)[:n].sort().values if compact else None
    xrow = (lambda j: j) if xmap is None else (lambda j: int(xmap[j]))
    x[xrow(0), 0] = 0.0
    x[xrow(0), 1] = -0.0
    x[xrow(1), 2] = float("inf")
    x[xrow(2), 3] = float("nan")
    acc = torch.randn(vocab, hidden, generator=gen) * 4.0
    y = int(labels[0])
    acc[y, 4] = float("inf")
    acc[y, 5] = float("-inf")
    acc[y, 6] = float("nan")
    acc[y, 0] = -0.0
    acc[y, 7] = 1.0e-40  # subnormal: no flush
    return labels, rlab, x, xmap, acc


@pytest.mark.parametrize("n", [12, SCAN_MAX + 44], ids=["scan", "index"])
@pytest.mark.parametrize("compact", [False, True], ids=["plain", "xmap"])
def test_reference_fold_matches_model(n, compact):
    """The reference fold is bitwise the per-element model in scan and index mode, with and without a row map, over
    every vocabulary row and over a block of rows (``fl_v0``); the two modes give the same bits."""
    V, H = 40, 8
    labels, rlab, x, xmap, acc = _problem(
        n, vocab=V, hidden=H, compact=compact, seed=SEED + n
    )
    values = _fold_values(labels, rlab, x, xmap, V)
    assert values["fl_mode"] == (SCAN if n <= SCAN_MAX else INDEX)
    got = acc.clone()
    cake_backend._reference_dw_fold(values, got)
    want = _model_fold(acc, labels, rlab, x, xmap)
    assert _same(got, want)
    assert not _same(got, acc)  # the fold changed some element
    # a block of the vocabulary rows: the rows [v0, v0 + 9) only, through the same operands
    v0 = int(labels[0]) - 2 if int(labels[0]) >= 2 else 0
    v0 = min(v0, V - 9)
    block = acc[v0 : v0 + 9].clone()
    cake_backend._reference_dw_fold(dict(values, fl_v0=v0), block)
    assert _same(block, _model_fold(acc[v0 : v0 + 9], labels, rlab, x, xmap, v0))
    assert _same(block, got[v0 : v0 + 9])
    # scan and index mode: the same entries in the same order, so the same bits
    if n <= SCAN_MAX:
        off, ent = cake_backend.label_index_reference(labels, V, xmap)
        indexed = dict(values, fl_mode=INDEX, FL_OFF=off, FL_ENT=ent)
        both = acc.clone()
        cake_backend._reference_dw_fold(indexed, both)
        assert _same(both, got)


def test_reference_fold_order_and_predicates():
    """The fold order and predicates of single elements: ascending loop rows on one label (the reverse order rounds
    differently), the finite guard taken once before the chain, ``R = 0`` and ``X = +-0`` leave ``-0`` untouched, an
    infinite ``X`` folds into an infinity and an opposite infinity after it into NaN, labels outside ``[0, V)`` (also
    above ``2^31``) never fold."""
    V, H = 8, 6
    big = (
        1 << 40
    ) + 3  # the low word is 3: a 32-bit label test would fold it into row 3
    labels = torch.tensor([3, 3, 5, 5, 6, 6, big, -100, 7], dtype=torch.int64)
    r = torch.tensor(
        [
            2.0**-24,
            2.0**-24 * (1 + 2.0**-6),
            1.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.5,
        ],
        dtype=torch.float32,
    )
    x = torch.ones(9, H, dtype=torch.bfloat16)
    x[2, 1] = 0.0  # x = +0
    x[4, 2] = float("inf")
    x[5, 2] = float("-inf")
    x[8, 3] = float("nan")
    acc = torch.zeros(V, H)
    acc[3, 0] = 1.0
    acc[5, 1] = -0.0  # r != 0 but x = +0: stays -0
    acc[
        5, 0
    ] = -0.0  # the second row on label 5 has r = 0; the first r = 1, x = 1: -0 + 1 = 1
    acc[6, 2] = (
        2.0  # +inf, then +inf + (-inf) = NaN: the guard holds the value before the chain
    )
    acc[7, 4] = float("inf")  # never folded
    got = acc.clone()
    cake_backend._reference_dw_fold(_fold_values(labels, r, x, None, V), got)
    assert _same(got, _model_fold(acc, labels, r, x))
    assert got[3, 0].item() == 1.0 + 2.0**-23  # ascending j: tie to even first, then up
    rev = _model_fold(acc, labels.flip(0)[2:], r.flip(0)[2:], x.flip(0)[2:])
    assert rev[3, 0].item() == 1.0 + 2.0**-22  # the reverse order rounds differently
    assert torch.signbit(got[5, 1]) and got[5, 1].item() == 0.0
    assert got[5, 0].item() == 1.0
    assert math.isnan(got[6, 2].item())
    assert math.isnan(got[7, 3].item())  # NaN X folds (x != 0 holds for NaN)
    assert got[7, 4].item() == float("inf")
    assert torch.equal(got[3, 1:], acc[3, 1:] + 2.0**-24 + 2.0**-24 * (1 + 2.0**-6))
    # no row of an out-of-range label folds: row 3 sees only its two entries
    lone = torch.zeros(V, H)
    cake_backend._reference_dw_fold(
        _fold_values(labels[6:8], r[6:8], x[6:8], None, V), lone
    )
    assert torch.equal(lone, torch.zeros(V, H))


def test_label_index_layout():
    """The label index of the torch twin: ``OFF`` int32 ``[V + 1]`` absolute offsets of the valid rows (full-width
    label test), ``ENT`` int32 pairs ``(j, xrow)`` sorted by ``(label, j)``."""
    V = 6
    labels = torch.tensor([4, -100, 2, 4, 6, 0, 2, (1 << 33) + 1, 4], dtype=torch.int64)
    xmap = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 18], dtype=torch.int64)
    off, ent = cake_backend.label_index_reference(labels, V, xmap)
    valid = [(int(v), j) for j, v in enumerate(labels.tolist()) if 0 <= v < V]
    valid.sort()
    assert off.dtype == torch.int32 and ent.dtype == torch.int32
    assert off.tolist() == [sum(1 for v, _ in valid if v < k) for k in range(V + 1)]
    assert ent.tolist() == [w for _, j in valid for w in (j, 10 + j)]
    off0, ent0 = cake_backend.label_index_reference(labels, V)
    assert torch.equal(off0, off) and ent0.view(-1, 2)[:, 1].tolist() == [
        j for _, j in valid
    ]


def test_fold_operands_fail_closed():
    """The fold operands belong to the fold programs only (no common default), the mode has no default, a fold bound
    without its operands or before its label index raises, and the stage grammar spells the published fold forms."""
    names = set(cake_backend.DW_FOLD_TENSORS) | set(cake_backend.DW_FOLD_SCALARS)
    assert not names & set(cake_backend.COMMON_SCALARS)
    assert not names & set(cake_backend.COMMON_TENSORS)
    V, H, n = 16, 8, SCAN_MAX + 1
    gen = torch.Generator().manual_seed(SEED)
    labels = torch.randint(0, V, (n,), generator=gen)
    rlab = _residuals(n, gen)
    x = torch.randn(n, H, generator=gen).to(torch.bfloat16)
    dummy = torch.zeros(16)
    with pytest.raises(ValueError, match="label index"):
        cake_backend.fold_operand_values(
            labels, rlab, x, None, vocab=V, v0=0, dummy=dummy
        )
    with pytest.raises(ValueError, match="int64"):
        cake_backend.fold_operand_values(
            labels.int(), rlab, x, None, vocab=V, v0=0, dummy=dummy
        )
    with pytest.raises(ValueError, match="BF16"):
        cake_backend.fold_operand_values(
            labels, rlab, x.float(), None, vocab=V, v0=0, dummy=dummy
        )
    values = _fold_values(labels, rlab, x, None, V)
    acc = torch.zeros(V, H)
    for mode in (None, 0, 3):
        with pytest.raises(ValueError, match="fl_mode"):
            cake_backend._reference_dw_fold(dict(values, fl_mode=mode), acc)
    with pytest.raises(ValueError, match="scans at most"):
        cake_backend._reference_dw_fold(dict(values, fl_mode=SCAN), acc)
    unbuilt = dict(
        values,
        FL_OFF=torch.zeros(V + 1, dtype=torch.int32),
        FL_ENT=torch.zeros(2 * n, dtype=torch.int32),
    )
    with pytest.raises(RuntimeError, match="label index"):
        cake_backend._reference_dw_fold(unbuilt, acc)
    # FL_X is the 1-D contiguous span of X read at the pitch fl_ldx: a 2-D X, a strided span or a pitch below H raise
    for bad in (
        {"FL_X": x},
        {"FL_X": values["FL_X"][::2]},
        {"fl_ldx": H - 1},
    ):
        with pytest.raises(ValueError, match="FL_X"):
            cake_backend._reference_dw_fold(dict(values, **bad), acc)
    # 16-byte X loads only on a 16-byte aligned X of a pitch of 8 elements
    assert values["fl_xvec"] == 1 and values["fl_hot"] == cake_backend.DW_FOLD_HOT
    wide = torch.zeros(n, H + 1, dtype=torch.bfloat16)
    assert _fold_values(labels, rlab, wide[:, 1:], None, V)["fl_xvec"] == 0
    # the grammar: ``_fold`` of the final dW casts only, round-tripping
    assert cake_backend.DW_FOLD_SUFFIX == "_fold"
    assert set(cake_backend.DW_FOLD_STAGES) == set(FOLD_STAGES)
    for stage in FOLD_STAGES:
        base, knobs = cake_backend.parse_stage(stage)
        assert knobs["fold"] and cake_backend.stage_form(base, **knobs) == stage
    assert (
        cake_backend.stage_variant("gemm_dw_cast_bf16", fold=True)
        == "gemm_dw_cast_bf16_fold"
    )
    with pytest.raises(ValueError):
        cake_backend.stage_variant("gemm_dw_acc", fold=True)
    assert not cake_backend.parse_stage("gemm_dw_cast_bf16")[1]["fold"]


# ---------------------------------------------------------------------------------------------------------------------
# Route coverage on the reference backend: every dW row folded exactly once, with residuals recomputed from the call's
# own logits and statistics; dW the reference fold of the call's FP32 values; loss / logp / dX unchanged

# the reference fold and the reference row-gradient producer themselves, taken before a spy replaces them
_REF_FOLD = cake_backend._fold_dw_label_residual
_ROW_GRAD = cake_backend.ReferenceEngine.row_grad


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The bit pattern of a float tensor as integers (``torch.equal`` on floats equates +0 and -0)."""
    t = t.detach().reshape(-1).contiguous()
    return t.view({torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype])


def _same_bits(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(_bits(a).cpu(), _bits(b).cpu())
    )


class _FoldSpy:
    """Records every reference fold: the rows ``[fl_v0, fl_v0 + rows)`` it folds, its mode, the loop labels, the
    residuals and the ``X`` rows (through the row map) it reads, the values before and after it; ``active=False``
    records and folds nothing (the plain program)."""

    def __init__(self, monkeypatch, active: bool = True):
        self.calls: list[dict] = []

        def spy(values, acc):
            n = int(values["fl_n"])
            x = values["FL_X"]
            rows_x = (
                x.index_select(0, values["FL_XMAP"].reshape(-1)[:n].long())
                if int(values["fl_xmap"])
                else x[:n]
            )
            call = {
                "v0": int(values["fl_v0"]),
                "rows": int(acc.shape[0]),
                "mode": int(values["fl_mode"]),
                "n": n,
                "labels": values["FL_LAB"].reshape(-1)[:n].clone(),
                "rlab": values["FL_R"].reshape(-1)[:n].clone(),
                "x": rows_x.clone(),
                "before": acc.clone(),
            }
            if active:
                _REF_FOLD(values, acc)
            call["after"] = acc.clone()
            self.calls.append(call)

        monkeypatch.setattr(cake_backend, "_fold_dw_label_residual", spy)

    def take(self) -> list:
        calls, self.calls = self.calls, []
        return calls


class _ResidualSpy:
    """At every reference ``row_grad`` (the reference backend's one row-gradient producer), the FP32 label residuals of
    its rows recomputed from the call's own logits and statistics before the producer runs -- independently of the
    code that stores, keeps and binds ``rlab``: with ``q = f32(z)`` (``/ tau`` with a temperature, ``dt = d / tau``
    too) and ``p = exp(q - lse)`` over the chunk's logits, ``s = dt * (1 - p_y)`` at the row's label ``y`` and
    ``r = s - f32(bf16(s))`` on a row whose label lies in ``[0, V)`` and whose ``bf16(s)`` is finite, else 0.
    :meth:`residuals` gives each loop row's latest residual (NaN on a row no producer ran)."""

    def __init__(self, monkeypatch):
        self.parts: list[tuple[int, torch.Tensor]] = []

        def spy(values):
            row0, rows_c = int(values["row0"]), int(values["rows_c"])
            V = int(values["V"])
            z = values["z"][:rows_c].float()
            lab = values["labels"][row0 : row0 + rows_c].long()
            lse = values["lse"][row0 : row0 + rows_c]
            d_off = int(values["d_off"])
            d = values["d"][d_off : d_off + rows_c]
            tau = cake_backend.ReferenceEngine._temperature(values, rows_c)
            if tau is not None:
                d = d / tau[:, 0]
                z = z / tau
            valid = lab >= 0
            col = torch.where(valid, lab, torch.zeros_like(lab)).clamp_max(V - 1)
            # exp over the whole chunk, as the producer forms it (one vectorized pass over the same shape)
            p = torch.exp(z - lse[:, None]).gather(1, col[:, None]).squeeze(1)
            s = torch.where(valid, d, torch.zeros_like(d)) * (1.0 - p)
            hi = s.to(torch.bfloat16).float()
            keep = valid & (lab < V) & torch.isfinite(hi)
            r = torch.where(keep, s - hi, torch.zeros_like(s))
            self.parts.append((row0, r.detach().cpu()))
            _ROW_GRAD(values)

        monkeypatch.setattr(cake_backend.ReferenceEngine, "row_grad", staticmethod(spy))

    def residuals(self, n: int) -> torch.Tensor:
        r = torch.full((n,), float("nan"))
        for row0, part in self.parts:
            assert row0 + part.numel() <= n, (row0, part.numel(), n)
            r[row0 : row0 + part.numel()] = part
        self.parts = []
        return r


def _inputs(T: int, *, objective="ce", temperature=None):
    inp = make_inputs(
        T,
        objective=objective,
        seed=SEED + T,
        H=H_HOST,
        V=V_HOST,
        device=DEV,
        temperature=temperature,
    )
    valid = torch.nonzero(inp.labels >= 0).reshape(-1)
    inp.labels[valid[1]] = inp.labels[valid[0]]  # two rows on one label
    return inp


def _leaves(inp, train_x: bool = True):
    return inp.X.detach().requires_grad_(train_x), inp.W.detach().requires_grad_(True)


def _loss_kw(inp):
    return {
        "objective": inp.objective,
        "loss_div": inp.loss_div if inp.objective == "ce" else None,
        "infer_logp": inp.infer_logp,
        "loss_weights": inp.loss_weights,
    }


def _route_loss_eager(inp, C, fuse, compact=None, train_x=True):
    fr = cake_backend.forward_loss(
        inp.X,
        inp.W,
        inp.labels,
        chunk_size=C,
        backend="reference",
        fuse_dw_cast=fuse,
        compact_rows=compact,
        need_dx=train_x,
        **_loss_kw(inp),
    )
    dx, dw = fr.backward()
    return {"loss": fr.loss, "logp": fr.logp, "dX": dx, "dW": dw}


def _route_loss_explicit(inp, C, fuse, compact=None):
    fr = cake_backend.forward_loss(
        inp.X,
        inp.W,
        inp.labels,
        chunk_size=C,
        backend="reference",
        fuse_dw_cast=fuse,
        compact_rows=compact,
        **_loss_kw(inp),
    )
    common = {
        "backend": "reference",
        "row_index": fr.row_index,
        "num_rows": fr.num_rows,
        "dz_last": fr.dz_last,
        "x_last": fr.x_last,
        "x_src": fr.x_src,
        "x_idx": fr.x_idx,
        "row_valid": fr.row_valid,
    }
    if fr.dz_last is not None:
        with pytest.raises(ValueError, match="dw_fold"):
            cake_backend.backward_loss(fr.dx_acc, fr.dw_acc, None, **common)
    dx, dw = cake_backend.backward_loss(
        fr.dx_acc, fr.dw_acc, None, dw_fold=fr.dw_fold, **common
    )
    return {"loss": fr.loss, "logp": fr.logp, "dX": dx, "dW": dw}


def _route_loss_autograd(inp, C, fuse, compact=None, be=None, train_x=True, **kw):
    X, W = _leaves(inp, train_x)
    loss, logp = (be or cake_backend).cake_lm_head_det_train_loss(
        X,
        W,
        inp.labels,
        chunk_size=C,
        return_logp=True,
        backend="reference",
        fuse_dw_cast=fuse,
        compact_rows=compact,
        **_loss_kw(inp),
        **kw,
    )
    loss.backward()
    return {"loss": loss.detach(), "logp": logp.detach(), "dX": X.grad, "dW": W.grad}


def _route_loss_opt_in(inp, C, fuse, compact=None, train_x=True):
    return _route_loss_autograd(
        inp,
        C,
        fuse,
        compact,
        be=opt_in,
        train_x=train_x,
        num_valid_rows=int((inp.labels >= 0).sum()),
    )


def _route_loss_runner(inp, C, fuse, compact=None):
    runner = cake_backend.prepare_lm_head_det_loss(
        inp.X,
        inp.W,
        inp.labels,
        chunk_size=C,
        backend="reference",
        fuse_dw_cast=fuse,
        **_loss_kw(inp),
    )
    loss, logp = runner.forward()
    dx, dw = runner.backward()
    return {
        "loss": loss.clone(),
        "logp": logp.clone(),
        "dX": dx.clone(),
        "dW": dw.clone(),
    }


def _route_logprob_eager(inp, C, fuse, compact=None, train_x=True):
    fr = cake_backend.forward_logprob(
        inp.X,
        inp.W,
        inp.labels,
        chunk_size=C,
        backend="reference",
        compact_rows=compact,
    )
    dx, dw = cake_backend.backward_logprob(
        inp.X,
        inp.W,
        inp.labels,
        fr.lse,
        inp.dlogp,
        chunk_size=C,
        backend="reference",
        compact_rows=compact,
        fuse_dw_cast=fuse,
        need_dx=train_x,
    )
    return {"logp": fr.logp, "dX": dx, "dW": dw}


def _route_logprob_autograd(
    inp, C, fuse, compact=None, entry=None, be=None, train_x=True, **kw
):
    X, W = _leaves(inp, train_x)
    fn = getattr(be or cake_backend, entry or "cake_lm_head_det_train_logprob")
    logp = fn(
        X,
        W,
        inp.labels,
        chunk_size=C,
        backend="reference",
        fuse_dw_cast=fuse,
        compact_rows=compact,
        **kw,
    )
    (logp * inp.dlogp).sum().backward()
    return {"logp": logp.detach(), "dX": X.grad, "dW": W.grad}


def _route_logprob_keep(inp, C, fuse, compact=None):
    return _route_logprob_autograd(
        inp, C, fuse, compact, entry="cake_lm_head_det_train_logprob_keep"
    )


def _route_logprob_temperature(inp, C, fuse, compact=None):
    return _route_logprob_autograd(
        inp,
        C,
        fuse,
        compact,
        entry="cake_lm_head_det_train_logprob_temperature",
        temperature=inp.temperature,
    )


def _route_logprob_opt_in(inp, C, fuse, compact=None):
    return _route_logprob_autograd(
        inp, C, fuse, compact, be=opt_in, num_valid_rows=int((inp.labels >= 0).sum())
    )


def _route_logprob_runner(inp, C, fuse, compact=None):
    runner = cake_backend.prepare_lm_head_det_loss(
        inp.X,
        inp.W,
        inp.labels,
        chunk_size=C,
        entry="logprob",
        dlogp=inp.dlogp,
        backend="reference",
        fuse_dw_cast=fuse,
    )
    logp, _ = runner.forward()
    dx, dw = runner.backward()
    return {"logp": logp.clone(), "dX": dx.clone(), "dW": dw.clone()}


def _dw_only(route):
    """``route`` with ``X`` frozen: the call computes dW only (its plans run no dX GEMM and no dX fold)."""

    def run(inp, C, fuse, compact=None):
        return route(inp, C, fuse, compact, train_x=False)

    return run


ROUTES = {
    "loss_eager": ("loss", _route_loss_eager),
    "loss_eager_dw_only": ("loss", _dw_only(_route_loss_eager)),
    "loss_explicit": ("loss", _route_loss_explicit),
    "loss_autograd": ("loss", _route_loss_autograd),
    "loss_autograd_dw_only": ("loss", _dw_only(_route_loss_autograd)),
    "loss_opt_in": ("loss", _route_loss_opt_in),
    "loss_opt_in_dw_only": ("loss", _dw_only(_route_loss_opt_in)),
    "loss_runner": ("loss", _route_loss_runner),
    "logprob_eager": ("logprob", _route_logprob_eager),
    "logprob_eager_dw_only": ("logprob", _dw_only(_route_logprob_eager)),
    "logprob_autograd": ("logprob", _route_logprob_autograd),
    "logprob_autograd_dw_only": ("logprob", _dw_only(_route_logprob_autograd)),
    "logprob_keep": ("logprob", _route_logprob_keep),
    "logprob_temperature": ("logprob", _route_logprob_temperature),
    "logprob_opt_in": ("logprob", _route_logprob_opt_in),
    "logprob_runner": ("logprob", _route_logprob_runner),
}
# the prepared runners bind the caller's rows uncompacted (``compact_rows=False``)
_UNCOMPACTED = {"loss_runner", "logprob_runner"}


def _loop_operands(inp, compact: bool) -> tuple:
    """``(labels, xmap)`` of a call's chunk loop, from the inputs alone: a compacted call loops over the valid rows in
    order (``X`` row ``xmap[j]``), an uncompacted one over every row (``xmap`` ``None``)."""
    valid = inp.labels >= 0
    if compact:
        return inp.labels[valid], torch.nonzero(valid).reshape(-1)
    return inp.labels, None


def _scan_operands(labels, rlab, x, xmap, V: int) -> dict:
    """The operands of the reference fold (:data:`_REF_FOLD`) over the vocabulary rows from 0 in scan mode, formed by
    the test itself (no host packing, no label index; scan and index mode fold the same entries in the same order,
    :func:`test_reference_fold_matches_model`): the int64 loop labels, their FP32 residuals, the BF16 ``X`` and the
    row map (``None``: loop row ``j`` reads ``X[j]``)."""
    n = int(labels.numel())
    return {
        "FL_LAB": labels.long().contiguous(),
        "FL_XMAP": None if xmap is None else xmap.long().contiguous(),
        "FL_R": rlab.contiguous(),
        "FL_X": x,
        "fl_n": n,
        "fl_V": int(V),
        "fl_v0": 0,
        "fl_mode": SCAN,
        "fl_xmap": int(xmap is not None),
    }


def _independent_dw(calls, inp, *, compact: bool, residuals, dtype, V: int = V_HOST):
    """The ``dW`` of a call from its own FP32 values alone: the values each fold program held before its fold (the
    rows ``[fl_v0, fl_v0 + rows)`` of every program), folded by the reference fold (:data:`_REF_FOLD`) with operands
    the test forms itself (:func:`_scan_operands`) -- the loop labels and row map of :func:`_loop_operands`, the
    residuals recomputed from the call's logits (:class:`_ResidualSpy`), the caller's ``X`` -- and cast with the
    scale 1."""
    H = int(inp.X.shape[1])
    acc = torch.full((V, H), float("nan"))
    for call in calls:
        acc[call["v0"] : call["v0"] + call["rows"]] = call["before"].cpu()
    labels, xmap = _loop_operands(inp, compact)
    xmap = None if xmap is None else xmap.cpu()
    values = _scan_operands(
        labels.cpu(), residuals.cpu(), inp.X.detach().cpu(), xmap, V
    )
    _REF_FOLD(values, acc)
    return acc.to(dtype)


def _check_cover(calls, inp, *, compact: bool, residuals, V: int = V_HOST) -> None:
    """One fold per dW row of the call, each over the call's loop labels and ``X`` rows (formed from the inputs), in
    the mode of its loop rows, reading residuals equal to those recomputed from the call's logits (several nonzero,
    two loop rows on one label, 0 on every ignored row)."""
    covered = torch.zeros(V, dtype=torch.int64)
    for call in calls:
        covered[call["v0"] : call["v0"] + call["rows"]] += 1
    assert covered.tolist() == [1] * V, [
        (c["v0"], c["rows"], c["n"], c["mode"]) for c in calls
    ]
    labels, xmap = _loop_operands(inp, compact)
    x_rows = inp.X if xmap is None else inp.X.index_select(0, xmap)
    assert not torch.isnan(residuals).any()
    good = ((labels >= 0) & (labels < V)).cpu()
    assert int((residuals[good] != 0).sum()) >= 2
    assert torch.all(residuals[~good] == 0)
    assert int(torch.bincount(labels.cpu()[good]).max()) >= 2
    for call in calls:
        assert torch.equal(call["labels"].cpu(), labels.cpu())
        assert call["mode"] == (SCAN if call["n"] <= SCAN_MAX else INDEX)
        assert _same(
            call["rlab"], residuals
        )  # the residuals of the call's own producers
        assert torch.equal(call["x"].cpu(), x_rows.cpu())


def _packed(route: str, compact) -> bool:
    """Whether a route's call compacts its rows: the eager / autograd entries by default (``compact_rows=None``, some
    rows ignored), never a prepared runner."""
    return route not in _UNCOMPACTED and compact is None


_SHAPES = {"scan": (200, 64), "onechunk": (200, 1024), "index": (320, 128)}
# every route x form x shape x compaction a call runs: the prepared runners bind the caller's rows uncompacted, so
# they have no compacted case
_COVERAGE = [
    pytest.param(
        route,
        fuse,
        *_SHAPES[shape],
        compact,
        id=f"{route}-{'fused' if fuse else 'unfused'}-{shape}-{cid}",
    )
    for compact, cid in ((None, "compact"), (False, "plain"))
    for shape in _SHAPES
    for fuse in (True, False)
    for route in sorted(ROUTES)
    if not (route in _UNCOMPACTED and compact is None)
]


@pytest.mark.parametrize("route,fuse,T,C,compact", _COVERAGE)
def test_dw_fold_route_coverage(monkeypatch, route, fuse, T, C, compact):
    """Per route / form / entry on the reference backend (dW-only calls too): the call folds every dW row exactly once
    over its own loop labels and ``X`` rows (index mode above the scan bound), with residuals equal to those
    recomputed from its own logits and statistics; its ``dW`` is the reference fold of its FP32 values with those
    independent operands, cast; the fold changes ``dW``; and ``loss`` / ``logp`` / ``dX`` are bitwise those of the same
    call without the fold."""
    _, run = ROUTES[route]
    inp = _inputs(T, temperature="hetero" if route == "logprob_temperature" else None)
    packed = _packed(route, compact)
    n = int((inp.labels >= 0).sum()) if packed else T
    spy = _FoldSpy(monkeypatch)
    producers = _ResidualSpy(monkeypatch)
    got = run(inp, C, fuse, compact)
    calls = spy.take()
    residuals = producers.residuals(n)
    _check_cover(calls, inp, compact=packed, residuals=residuals)
    want = _independent_dw(
        calls, inp, compact=packed, residuals=residuals, dtype=got["dW"].dtype
    )
    assert _same_bits(got["dW"], want)
    plain_spy = _FoldSpy(monkeypatch, active=False)
    plain = run(inp, C, fuse, compact)
    assert len(plain_spy.take()) == len(calls)
    for name in ("loss", "logp", "dX"):
        if name in got:
            assert _same_bits(got[name], plain[name]), name
    assert not torch.equal(got["dW"], plain["dW"])


@pytest.mark.parametrize("entry", ["loss", "logprob"])
@pytest.mark.parametrize("compact", [None, False], ids=["compact", "plain"])
def test_dw_fold_cross_form_bits(entry, compact):
    """The fused and unfused forms, eager and autograd, with dX and without, give the same folded ``dW`` bits (one
    call of more than one chunk, scan and index mode)."""
    for T, C in ((200, 64), (320, 128)):
        inp = _inputs(T)
        runs = [
            run(inp, C, fuse, compact)
            for name, (e, run) in sorted(ROUTES.items())
            if e == entry
            and name not in _UNCOMPACTED
            and name not in ("logprob_temperature", "logprob_keep")
            for fuse in (True, False)
        ]
        assert all(_same_bits(r["dW"], runs[0]["dW"]) for r in runs[1:])


@pytest.mark.parametrize("fuse", [True, False], ids=["fused", "unfused"])
@pytest.mark.parametrize("entry", ["loss", "logprob"])
def test_dw_fold_retained_graph(monkeypatch, entry, fuse):
    """A retained graph's two backwards give the same ``dW``, the reference fold of the call's FP32 values with the
    residuals recomputed from its logits: the loss entry's unfused accumulator is folded once, in the forward (no fold
    in either backward); every other form folds once per backward, over the same values."""
    inp = _inputs(320)
    n = int((inp.labels >= 0).sum())
    X, W = _leaves(inp)
    spy = _FoldSpy(monkeypatch)
    producers = _ResidualSpy(monkeypatch)
    if entry == "loss":
        out, _ = cake_backend.cake_lm_head_det_train_loss(
            X,
            W,
            inp.labels,
            chunk_size=128,
            return_logp=True,
            backend="reference",
            fuse_dw_cast=fuse,
            **_loss_kw(inp),
        )
    else:
        logp = cake_backend.cake_lm_head_det_train_logprob(
            X, W, inp.labels, chunk_size=128, backend="reference", fuse_dw_cast=fuse
        )
        out = (logp * inp.dlogp).sum()
    forward_calls = spy.take()
    assert len(forward_calls) == (1 if entry == "loss" and not fuse else 0)
    first = torch.autograd.grad(out, W, retain_graph=True)[0]
    calls1 = spy.take()
    second = torch.autograd.grad(out, W)[0]
    calls2 = spy.take()
    assert _same_bits(first, second)
    assert len(calls1) == len(calls2) == (0 if entry == "loss" and not fuse else 1)
    if calls1:
        assert _same(calls1[0]["before"], calls2[0]["before"])
    residuals = producers.residuals(n)
    folded = forward_calls or calls1
    _check_cover(folded, inp, compact=True, residuals=residuals)
    want = _independent_dw(
        folded, inp, compact=True, residuals=residuals, dtype=first.dtype
    )
    assert _same_bits(first, want)


@pytest.mark.parametrize("fuse", [True, False], ids=["fused", "unfused"])
@pytest.mark.parametrize("form", ["eager", "retained"])
def test_loss_fold_binds_where_the_device_check_reads_it(monkeypatch, form, fuse):
    """Where the loss entry launches its dW fold -- the records :class:`_BoundResiduals` keeps for the device check of
    :func:`_device_loss_forms` -- on the reference backend: a fused call in each backward (its deferred ``_fold``
    cast) and not in its forward; an unfused call in its forward and in neither backward (the eager backward, a
    retained graph's two backwards), so the device check of an unfused call reads its forward's fold."""
    inp = _inputs(320)
    bound = _BoundResiduals(monkeypatch)
    kw = dict(chunk_size=128, backend="reference", fuse_dw_cast=fuse, **_loss_kw(inp))
    counts = [0]
    if form == "eager":
        fr = cake_backend.forward_loss(inp.X, inp.W, inp.labels, **kw)
        counts.append(len(bound.calls))
        fr.backward()
        counts.append(len(bound.calls))
    else:
        X, W = _leaves(inp)
        loss, _ = cake_backend.cake_lm_head_det_train_loss(
            X, W, inp.labels, return_logp=True, **kw
        )
        counts.append(len(bound.calls))
        torch.autograd.grad(loss, [X, W], retain_graph=True)
        counts.append(len(bound.calls))
        torch.autograd.grad(loss, [X, W])
        counts.append(len(bound.calls))
    steps = [counts[k] - counts[k - 1] for k in range(1, len(counts))]
    if fuse:
        assert steps[0] == 0 and all(s > 0 for s in steps[1:]), steps
    else:
        assert steps[0] > 0 and not any(steps[1:]), steps
    # the records are the call's own loop operands
    labels, _ = _loop_operands(inp, True)
    for rec_labels, rlab, xmap, n, v_lo in bound.calls:
        assert n == int(labels.numel()) and v_lo == 0
        assert torch.equal(rec_labels.reshape(-1)[:n].long().cpu(), labels.long().cpu())
        assert xmap is not None and int(rlab.numel()) >= n


@pytest.mark.parametrize("fuse", [True, False], ids=["fused", "unfused"])
def test_bound_residuals_record_launched_folds_only(monkeypatch, fuse):
    """The device check's records (:class:`_BoundResiduals`) are the operands of fold programs that launch, never those
    a runner only forms: on the reference backend a prepared runner records nothing while it is prepared, nor when it
    is dropped unlaunched (the cake backend's template runners and runners dropped for a remembered binding are such
    runners); its forward records the unfused call's in-place fold (the fused forward folds nothing), its backward
    the fused call's ``_fold`` cast -- each record the runner's own loop labels and residuals."""
    inp = _inputs(320)
    bound = _BoundResiduals(monkeypatch)
    kw = dict(chunk_size=128, backend="reference", fuse_dw_cast=fuse, **_loss_kw(inp))
    dropped = cake_backend.prepare_lm_head_det_loss(inp.X, inp.W, inp.labels, **kw)
    del dropped
    runner = cake_backend.prepare_lm_head_det_loss(inp.X, inp.W, inp.labels, **kw)
    assert bound.calls == []
    runner.forward()
    forward = len(bound.calls)
    assert bool(forward) is not fuse, (fuse, forward)
    runner.backward()
    assert (len(bound.calls) > forward) is fuse, (fuse, forward, len(bound.calls))
    t = runner.tensors
    for labels, rlab, xmap, n, v0 in bound.calls:
        assert labels is t["labels"] and rlab is t["rlab"], fuse
        assert (xmap, n, v0) == (None, 320, 0), fuse
    assert bound.check(t["logp"], _loss_d(inp), V_HOST, labels=inp.labels) == 1


@pytest.mark.parametrize("fuse", [True, False], ids=["fused", "unfused"])
@pytest.mark.parametrize("entry", ["loss", "logprob"])
def test_bound_residual_check_on_the_reference_backend(monkeypatch, entry, fuse):
    """The device routes' residual check (:class:`_BoundResiduals`, :func:`_check_independent_residuals`) on a call of
    the reference backend: the residuals its folds read pass against those recomputed from its own ``logp`` with the
    floors derived from the call (the caller's labels at the loop rows, every in-window row, one at least); moved
    residuals or loop labels other than the caller's fail."""
    inp = _inputs(320)
    V = int(inp.W.shape[0])
    bound = _BoundResiduals(monkeypatch)
    if entry == "loss":
        got = _route_loss_autograd(inp, 128, fuse)
        d = _loss_d(inp)
    else:
        got = _route_logprob_autograd(inp, 128, fuse)
        d = _logprob_d(inp)
    assert bound.check(got["logp"], d, V, labels=inp.labels, keep=True) >= 1
    other = inp.labels.clone()
    valid = torch.nonzero(other >= 0).reshape(-1)
    other[valid[0]] = (other[valid[0]] + 1) % V
    with pytest.raises(AssertionError):
        bound.check(got["logp"], d, V, labels=other, keep=True)
    rlab = bound.calls[0][1]
    rlab.add_(rlab.abs().max() * 0.25)
    with pytest.raises(AssertionError):
        bound.check(got["logp"], d, V, labels=inp.labels)


def test_dw_fold_zero_dlogp_rows(monkeypatch):
    """A log-probability call whose upstream gradient is 0 on some valid rows: those rows' residuals are 0, every dW row
    is still folded once with the residuals recomputed from the call's logits, and the dW is the reference fold of
    its FP32 values."""
    inp = _inputs(320)
    valid = torch.nonzero(inp.labels >= 0).reshape(-1)
    inp.dlogp[valid[2::3]] = 0.0
    spy = _FoldSpy(monkeypatch)
    producers = _ResidualSpy(monkeypatch)
    got = _route_logprob_autograd(inp, 128, None)
    calls = spy.take()
    residuals = producers.residuals(int(valid.numel()))
    _check_cover(calls, inp, compact=True, residuals=residuals)
    zero = (inp.dlogp[valid] == 0).cpu()
    assert torch.all(residuals[zero] == 0)
    for call in calls:
        assert torch.all(call["rlab"].cpu()[zero] == 0)
    want = _independent_dw(
        calls, inp, compact=True, residuals=residuals, dtype=got["dW"].dtype
    )
    assert _same_bits(got["dW"], want)


@pytest.mark.parametrize("entry", ["loss", "logprob"])
def test_dw_fold_one_label_three_runs(monkeypatch, entry):
    """Every valid row on one label (one chain of every loop row in each element of that dW row, index mode): three
    runs give the same bits, each ``dW`` the reference fold of the call's FP32 values with the residuals recomputed
    from its logits."""
    inp = _inputs(320)
    valid = inp.labels >= 0
    inp.labels[valid] = 7
    n = int(valid.sum())
    route = _route_loss_autograd if entry == "loss" else _route_logprob_autograd
    runs = []
    for _ in range(3):
        spy = _FoldSpy(monkeypatch)
        producers = _ResidualSpy(monkeypatch)
        got = route(inp, 128, None)
        calls = spy.take()
        residuals = producers.residuals(n)
        _check_cover(calls, inp, compact=True, residuals=residuals)
        assert all(call["mode"] == INDEX for call in calls)
        want = _independent_dw(
            calls, inp, compact=True, residuals=residuals, dtype=got["dW"].dtype
        )
        assert _same_bits(got["dW"], want)
        runs.append(got)
    for later in runs[1:]:
        for name, value in runs[0].items():
            assert _same_bits(later[name], value), name


# ---------------------------------------------------------------------------------------------------------------------
# What the fold keeps and zeroes: the labels a backward fold reads are version-checked, the rows past a count read 0,
# and the memory model counts every kept handle once


_VERSIONED = [
    ("cake_backend", "cake_lm_head_det_train_logprob"),
    ("opt_in", "cake_lm_head_det_train_logprob"),
    ("cake_backend", "cake_lm_head_det_train_logprob_keep"),
    ("cake_backend", "cake_lm_head_det_train_logprob_temperature"),
    ("opt_in", "cake_lm_head_det_train_logprob_temperature"),
]


@pytest.mark.parametrize(
    "module,entry",
    _VERSIONED,
    ids=[f"{m}-{e.split('train_')[1]}" for m, e in _VERSIONED],
)
def test_fold_labels_are_version_checked(module, entry):
    """Every log-probability autograd Function of both modules (whose backward reads the caller's labels anyway) keeps
    the labels its backward's dW fold reads through ``save_for_backward``: an uncompacted call's fold reads the
    caller's labels themselves, so an in-place write to them between the forward and the backward raises PyTorch's
    saved-tensor version error instead of folding the new labels into ``dW``; without the write the backward runs.  The
    opt-in module's Functions run with the caller's count (without it a reference call is the main module's).  The
    loss entries' backward reads no caller's labels: their fold reads a private copy
    (:func:`test_uncompacted_loss_fold_reads_no_caller_labels`)."""
    be = cake_backend if module == "cake_backend" else opt_in
    tau = "hetero" if entry.endswith("temperature") else None
    inp = _inputs(320, temperature=tau)
    kw = {
        "chunk_size": 128,
        "backend": "reference",
        "fuse_dw_cast": True,
        "compact_rows": False,
    }
    if be is opt_in:
        kw["num_valid_rows"] = int((inp.labels >= 0).sum())
    if tau is not None:
        kw["temperature"] = inp.temperature
    for write in (False, True):
        X, W = _leaves(inp)
        labels = inp.labels.clone()
        out = (getattr(be, entry)(X, W, labels, **kw) * inp.dlogp).sum()
        if not write:
            out.backward()
            assert W.grad is not None
            continue
        valid = torch.nonzero(labels >= 0).reshape(-1)
        labels[valid[3]] = labels[valid[4]]
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            out.backward()


def _counted_plan_problem(T: int, C: int):
    return cake_backend.Problem(
        num_rows=T,
        hidden=6144,
        vocab=154880,
        chunk=C,
        ld_x=6144,
        x_copy=False,
        objective="ce",
        loss_div=1.0,
        grad_weight_dtype=torch.bfloat16,
        entry="logprob",
    )


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_counted_dw_only_plans_zero_fill_rlab(arch):
    """The fold programs read a row's residual only where its label lies in ``[0, V)``, and a counted plan's ``dz``
    arm leaves its rows past each chunk's count unwritten -- valid rows of zero upstream gradient, whose true residual
    is 0.  So every counted log-probability plan without dX (the zero-gradient row skip on a dW-only call: one chunk
    and several, the fused cast and the unfused accumulator, compacted rows or not) zero-fills ``rlab`` right before its
    first producer, as the counted plans with dX do; a remembered binding takes that step as a zero-filled fresh
    ``rlab`` on every call.  The same plans without the skip store every row a fold reads and need no zero."""
    g = cake_backend.Geometry.from_record(
        {"geometry": {"hidden": 6144, "vocab": 154880}}
    )
    zero = (cake_backend.RLAB_ZERO_STAGE, None)
    checked = 0
    for T, C, rows in (
        (4096, 4096, 3891),
        (15 * 4096 + 339, 4096, 15 * 4096 + 339),
        (7711, 4096, 7000),
        (1946, 512, 1946),
    ):
        for need_dx in (False, True):
            for fuse in (True, False):
                kw = {
                    "need_dx": need_dx,
                    "need_dw": True,
                    "geometry": g,
                    "dx_max_slices": 4,
                    "num_sms": 148,
                    "dx_resident": 74,
                    "fuse_dw_cast": fuse,
                    "dx_finalize": True,
                    "dx_cast": False,
                    "logprob_dz": True,
                    "logprob_lbl": True,
                    "arch": arch,
                    "valid_rows": None if rows == T else rows,
                }
                case = (T, C, rows, need_dx, fuse)
                plan = cake_backend.make_plan(
                    _counted_plan_problem(T, C), dcnt=True, **kw
                )
                assert plan.dcnt and plan.need_dw and plan.need_dx is need_dx, case
                keys = cake_backend.recompute_keys(plan)
                producers = [
                    i
                    for i, (stage, _) in enumerate(keys)
                    if stage in cake_backend.DZ_PRODUCER_STAGES
                ]
                assert producers and keys.count(zero) == 1, case
                assert keys.index(zero) == producers[0] - 1, case
                assert cake_backend._rlab_zero_needed(plan, list(keys)), case
                order, had = cake_backend._without_rlab_zero(keys)
                assert had and zero not in order, case
                plain = cake_backend.make_plan(_counted_plan_problem(T, C), **kw)
                assert not plain.dcnt, case
                assert zero not in cake_backend.recompute_keys(plain), case
                checked += 1
    assert checked == 16


def test_memory_report_counts_the_dw_fold():
    """The memory report's dW fold entries, exact: the label index of a call of more than the scan bound's loop rows
    (``temporary["label_index"]`` = ``4 (V + 1) + 8 rows`` bytes; none at or below it, none without dW), and
    ``saved_fold_bytes`` -- the forward's FP32 label residuals and int64 loop labels (compacted, its compact labels;
    uncompacted, the private copy of the caller's labels its backward folds instead of the caller's tensor), which a
    loss call with a deferred cast keeps for the backward's fold (``4 rows + 8 rows``; 0 unfused or for the
    log-probability entry, whose fold reads its backward's own).  A zero-weight pass that runs after such a loop counts
    them beside the deferred chunk's ``dz`` rows (the eager result's phase and the split model's after-loop phase)."""
    V, H, C = 4096, 512, 1024
    for entry in ("loss", "logprob"):
        for T, valid in ((1500, None), (1500, 1300), (200, None), (200, 150)):
            for fuse in (True, False):
                for need_dw in (True, False):
                    m = cake_backend.memory_report(
                        T,
                        H,
                        V,
                        C,
                        entry=entry,
                        need_dw=need_dw,
                        fuse_dw_cast=fuse,
                        valid_rows=valid,
                    )
                    rows = T if valid is None else valid
                    case = (entry, T, valid, fuse, need_dw)
                    index = m["temporary"].get("label_index")
                    if need_dw and rows > SCAN_MAX:
                        assert index == 4 * (V + 1) + 8 * rows, case
                    else:
                        assert index is None, case
                    kept = (
                        4 * rows + 8 * rows
                        if entry == "loss" and fuse and need_dw
                        else 0
                    )
                    assert m["saved_fold_bytes"] == kept, case
    # the eager result's zero-weight phase after a loop that keeps its deferred chunk
    temporary = {"row_index": 800, "row_valid": 30, "logits": 5000}
    memory = {
        "temporary": temporary,
        "temporary_bytes": 9000,
        "saved_dz_bytes": 1000,
        "saved_fold_bytes": 300,
    }
    result = types.SimpleNamespace(
        memory=memory,
        row_index=torch.arange(4),
        logp=torch.zeros(8),
    )
    zero_index = torch.tensor([5, 6])
    zero_logp = (torch.ones(2), {"temporary_bytes": 70})
    out = cake_backend._with_zero_weight_rows(
        result, zero_index, zero_logp, deferred_alive=True
    )
    assert out.memory["zero_weight_logp_phase_bytes"] == 70 + 800 + 30 + 1000 + 300
    out = cake_backend._with_zero_weight_rows(
        types.SimpleNamespace(
            memory=dict(memory), row_index=torch.arange(4), logp=torch.zeros(8)
        ),
        zero_index,
        zero_logp,
    )
    assert out.memory["zero_weight_logp_phase_bytes"] == 70 + 800 + 30
    # the split model's phases after the loop (the exact loss's): held indices, accumulators, the deferred chunk's dz
    # rows with the fold's kept operands and the loss cell
    T, n_g, n_z = 6000, 4000, 1200
    zm = cake_backend.zero_weight_memory(
        num_rows=T,
        grad_rows=n_g,
        zero_rows=n_z,
        hidden=H,
        vocab=V,
        chunk=C,
        fuse_dw_cast=True,
        exact_loss=True,
    )
    split = cake_backend.memory_report(
        T,
        H,
        V,
        C,
        entry="loss",
        return_logp=True,
        valid_rows=n_g,
        fuse_dw_cast=True,
        dx_finalize=False,
    )
    assert split["saved_fold_bytes"] == 12 * n_g
    held = 8 * n_g + 8 * n_z
    after = (
        held
        + int(split["accumulator_bytes"])
        + int(split["saved_dz_bytes"])
        + int(split["saved_fold_bytes"])
        + 4
    )
    n_v = n_g + n_z
    exact = 4 * n_v + max(8 * n_g, 12 * n_z) + 4 * n_g + 4 * min(C, n_g)
    assert zm["zero_first"], zm
    assert zm["phases"]["exact"] == after + 4 * n_z + exact, zm


def _x_view(rows: int, hidden: int, *, pad: int, offset: int, gen) -> torch.Tensor:
    """A BF16 ``[rows, hidden]`` view of a ``[rows, hidden + pad]`` buffer starting ``offset`` elements in (its row pitch
    ``hidden + pad``, its base ``2 * offset`` bytes past the buffer's)."""
    wide = torch.randn(rows, hidden + pad, generator=gen).to(torch.bfloat16)
    return wide[:, offset : offset + hidden]


def _xvec_rule(x: torch.Tensor) -> int:
    """The one ``fl_xvec`` of a call: 1 iff the row pitch is a multiple of 8 elements and the base address of the view
    the kernels read is 16-byte aligned."""
    return int(int(x.stride(0)) % 8 == 0 and x.data_ptr() % 16 == 0)


def test_fold_operands_bind_one_xvec_and_hot_on_the_casts_only(monkeypatch):
    """The fold operand builder binds one ``fl_xvec`` per call -- 1 iff the row pitch ``fl_ldx`` is a multiple of 8
    elements and the base of the ``X`` view the kernels read is 16-byte aligned -- the same value for the ``_fold``
    casts and the in-place fold; ``fl_hot`` is a ``_fold`` cast's scalar only, never bound to the in-place fold
    (its signature has none).  Per ``X`` view (aligned, a pitch not a multiple of 8, a base 8 bytes off) on the
    reference backend: a fused call's casts and an unfused call's in-place fold read the caller's ``X`` (compacted:
    no copy) with that one value."""
    gen = torch.Generator().manual_seed(SEED + 7)
    V, H, n = 64, 16, 12
    labels = torch.randint(0, V, (n,), generator=gen)
    rlab = _residuals(n, gen)
    views = {
        "aligned": _x_view(n, H, pad=0, offset=0, gen=gen),
        "pitch": _x_view(n, H, pad=4, offset=0, gen=gen),
        "base": _x_view(n, H, pad=8, offset=4, gen=gen),
        "shifted": _x_view(n, H, pad=8, offset=8, gen=gen),
    }
    want = {"aligned": 1, "pitch": 0, "base": 0, "shifted": 1}
    for name, x in views.items():
        assert _xvec_rule(x) == want[name], name
        values = _fold_values(labels, rlab, x, None, V)
        assert values["fl_ldx"] == int(x.stride(0)), name
        assert values["fl_xvec"] == want[name], name
        assert values["fl_hot"] == cake_backend.DW_FOLD_HOT, name
        inplace = cake_backend._label_fold_values(values)
        assert set(inplace) == set(values) - {"fl_hot"}, name
        assert all(inplace[k] is values[k] for k in inplace), name
    # the calls: every fold's values on the reference backend, a fused call's casts and an unfused call's in-place fold
    seen: list = []

    def spy(values, acc):
        seen.append(dict(values))
        _REF_FOLD(values, acc)

    monkeypatch.setattr(cake_backend, "_fold_dw_label_residual", spy)
    T = 200
    inp = _inputs(T)
    for name, (pad, offset) in {
        "aligned": (0, 0),
        "pitch": (4, 0),
        "base": (8, 4),
    }.items():
        wide = torch.zeros(T, H_HOST + pad, dtype=torch.bfloat16, device=DEV)
        x = wide[:, offset : offset + H_HOST]
        x.copy_(inp.X)
        xvec = {}
        for fuse in (True, False):
            seen.clear()
            fr = cake_backend.forward_loss(
                x,
                inp.W,
                inp.labels,
                chunk_size=64,
                backend="reference",
                fuse_dw_cast=fuse,
                **_loss_kw(inp),
            )
            fr.backward()
            assert seen, (name, fuse)
            for values in seen:
                assert int(values["fl_xmap"]) == 1, (name, fuse)  # compacted: X itself
                assert values["FL_X"].data_ptr() == x.data_ptr(), (name, fuse)
                assert ("fl_hot" in values) is fuse, (name, fuse)
                if fuse:
                    assert values["fl_hot"] == cake_backend.DW_FOLD_HOT
            xvec[fuse] = {int(v["fl_xvec"]) for v in seen}
        assert xvec[True] == xvec[False] == {_xvec_rule(x)}, (name, xvec)


def _span_of(x: torch.Tensor) -> tuple:
    """``(data pointer, elements)`` of the storage span a fold binds as ``FL_X`` for the BF16 ``[rows, H]`` ``X``: its
    first element through the last element of its last row, ``(rows - 1) * ld + H`` elements at the row pitch ``ld``."""
    rows, hidden = (int(n) for n in x.shape)
    return x.data_ptr(), (rows - 1) * int(x.stride(0)) + hidden


@pytest.mark.parametrize("entry", ["loss", "logprob"])
def test_fold_operands_bind_the_x_span_of_a_padded_pitch(monkeypatch, entry):
    """``FL_X`` is the 1-D contiguous BF16 storage span of the ``X`` a fold reads (the rendered bindings check it
    contiguous), for a padded-pitch ``X`` (row pitch ``H + 64``, served without a copy) as for a dense one: every
    operand set the host forms -- :func:`cake_backend.fold_operand_values` (eager casts, the in-place fold, the chunk
    loop's stage values) and the per-call slots :func:`cake_backend._dw_fold_slots` (both modules) -- and every fold
    program's run on the reference backend binds ``FL_X`` from the base of that ``X`` over ``(rows - 1) * ld + H``
    elements with ``fl_ldx = ld``; the padded call's ``X`` is the caller's (its pitch reaches the folds) and every
    route's outputs (fused and unfused, compacted and not, dX or dW only) are bitwise the dense call's, so the
    reference fold reads the span at the pitch ``fl_ldx``."""
    T, C, pad = 320, 128, 64
    dense = _inputs(T, temperature="hetero" if entry == "logprob" else None)
    wide = torch.zeros(T, H_HOST + pad, dtype=torch.bfloat16, device=DEV)
    wide[:, :H_HOST].copy_(dense.X)
    padded = dataclasses.replace(dense, X=wide[:, :H_HOST])
    assert padded.X.stride(0) == H_HOST + pad and torch.equal(padded.X, dense.X)
    formed: list = []
    real = cake_backend.fold_operand_values

    def values_spy(labels, rlab, x, xmap, **kw):
        out = real(labels, rlab, x, xmap, **kw)
        formed.append((x, out["FL_X"], out["fl_ldx"]))
        return out

    monkeypatch.setattr(cake_backend, "fold_operand_values", values_spy)
    for module in (cake_backend, opt_in):

        def slots_spy(t, plan, _slots=module._dw_fold_slots):
            out = _slots(t, plan)
            formed.append((t["X"], out["FL_X"], int(t["X"].stride(0))))
            return out

        monkeypatch.setattr(module, "_dw_fold_slots", slots_spy)
    launched: list = []
    for module in (cake_backend, opt_in):

        def fold_spy(values, acc, _fold=module._reference_dw_fold):
            launched.append((values["FL_X"], int(values["fl_ldx"])))
            return _fold(values, acc)

        monkeypatch.setattr(module, "_reference_dw_fold", fold_spy)
    for name, (e, run) in sorted(ROUTES.items()):
        if e != entry:
            continue
        for compact in (None, False):
            if name in _UNCOMPACTED and compact is None:
                continue
            for fuse in (True, False):
                got = {}
                for case, inp in (("dense", dense), ("padded", padded)):
                    formed.clear()
                    launched.clear()
                    got[case] = run(inp, C, fuse, compact)
                    where = (name, compact, fuse, case)
                    assert formed and launched, where
                    for x, span, ldx in formed:
                        assert span.dtype == torch.bfloat16 and span.ndim == 1, where
                        assert span.is_contiguous(), where
                        assert (span.data_ptr(), int(span.numel())) == _span_of(x), (
                            where
                        )
                        assert ldx == int(x.stride(0)), where
                    pitches = set()
                    for span, ldx in launched:
                        assert span.ndim == 1 and span.is_contiguous(), where
                        pitches.add(ldx)
                    assert pitches == {int(inp.X.stride(0))}, (where, pitches)
                for key, value in got["dense"].items():
                    assert _same_bits(got["padded"][key], value), (
                        name,
                        compact,
                        fuse,
                        key,
                    )


def test_stage_order_keeps_the_registry_order():
    """The host's launch order of a registry (:data:`STAGE_ORDER` is that of the current registry): the dW fold programs
    the registry does not list are inserted -- each ``_fold`` form right after its plain twin, the label index builder
    and the in-place fold at the end -- and those it lists keep the registry's places, so the registry's own names keep
    their order wherever the render puts the fold programs (no render order is assumed)."""
    order = cake_backend._with_fold_order
    rows = (cake_backend.DW_LABEL_INDEX_STAGE, cake_backend.DW_LABEL_FOLD_STAGE)
    fold_programs = set(cake_backend.DW_FOLD_STAGES) | set(rows)
    plain = [s for s in cake_jit.STAGES if s not in fold_programs]
    assert cake_backend.STAGE_ORDER == order(cake_jit.STAGES)
    got = order(plain)
    assert [s for s in got if s in plain] == plain
    assert set(got) == set(plain) | fold_programs and len(got) == len(set(got))
    for fold in cake_backend.DW_FOLD_STAGES:
        assert got.index(fold) == got.index(cake_backend.dw_fold_plain(fold)) + 1
    assert got[-2:] == rows
    # the ``_fold`` forms listed after every plain stage, the row programs not listed: the forms keep the registry's
    # places (none moves next to its plain twin), the row programs are appended
    listed = plain + list(cake_backend.DW_FOLD_STAGES)
    assert order(listed) == (*listed, *rows)
    folds = sorted(fold_programs)
    twin_first = [
        s for p in plain for s in (cake_backend.dw_fold_twin(p) or "", p) if s
    ] + list(rows)
    for listed in (
        plain + folds,
        folds + plain,
        list(reversed(folds)) + plain[:5] + plain[5:],
        plain[:7] + folds[:3] + plain[7:] + folds[3:],
        twin_first,
    ):
        assert set(listed) == set(plain) | fold_programs, listed
        assert order(listed) == tuple(listed), listed
    some = plain[:9] + [cake_backend.DW_FOLD_STAGES[0], rows[1]] + plain[9:]
    got = order(some)
    assert [s for s in got if s in some] == some
    assert set(got) == set(some) | fold_programs and len(got) == len(set(got))
    assert got[-1] == rows[0]


@pytest.mark.parametrize(
    "module,compact",
    [
        ("cake_backend", None),
        ("cake_backend", False),
        ("opt_in", None),
        ("opt_in", False),
    ],
    ids=["main-compact", "main-plain", "opt_in-compact", "opt_in-plain"],
)
def test_loss_function_saves_x_once(module, compact):
    """A loss Function with a deferred weight gradient saves the call's ``X`` once: the fold's ``X`` is the compacted
    call's ``x_src``, and an uncompacted call's deferred chunk rows ``x_last`` are cut from the saved ``X`` again --
    saved-tensor hooks (an offload) pack ``X`` once, not as a second entry or a view beside it.  The backward with the
    hooks gives the bits of the backward without them, and ``X`` stays version-checked."""
    be = cake_backend if module == "cake_backend" else opt_in
    inp = _inputs(320)
    kw = {
        "chunk_size": 128,
        "backend": "reference",
        "fuse_dw_cast": True,
        "compact_rows": compact,
        "return_logp": True,
        **_loss_kw(inp),
    }
    if be is opt_in:
        kw["num_valid_rows"] = int((inp.labels >= 0).sum())
    X, W = _leaves(inp)
    loss, _ = be.cake_lm_head_det_train_loss(X, W, inp.labels, **kw)
    loss.backward()
    want = (X.grad.clone(), W.grad.clone())
    packed: list = []

    def pack(t):
        packed.append(t)
        return t

    X, W = _leaves(inp)
    storage = X.untyped_storage().data_ptr()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss, _ = be.cake_lm_head_det_train_loss(X, W, inp.labels, **kw)
    of_x = [t for t in packed if t.untyped_storage().data_ptr() == storage]
    assert len(of_x) == 1, [(tuple(t.shape), t.stride()) for t in of_x]
    assert of_x[0].shape == X.shape
    loss.backward()
    assert _same_bits(X.grad, want[0]) and _same_bits(W.grad, want[1])
    X, W = _leaves(inp)
    loss, _ = be.cake_lm_head_det_train_loss(X, W, inp.labels, **kw)
    with torch.no_grad():
        X.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.parametrize("module", ["cake_backend", "opt_in"])
def test_uncompacted_loss_fold_reads_no_caller_labels(module):
    """An uncompacted loss call with a deferred weight gradient folds a private copy of the caller's labels, taken in
    its forward: its backward reads neither the caller's labels nor the head (the uncompacted loss backward's
    contract), so a labels buffer refilled in place between the forward and the backward leaves ``dX`` and ``dW``
    bitwise those of the call without the write, and the eager forward's fold labels share no storage with the
    caller's."""
    be = cake_backend if module == "cake_backend" else opt_in
    inp = _inputs(320)
    kw = {
        "chunk_size": 128,
        "backend": "reference",
        "fuse_dw_cast": True,
        "compact_rows": False,
        "return_logp": True,
        **_loss_kw(inp),
    }
    if be is opt_in:
        kw.update(num_valid_rows=int((inp.labels >= 0).sum()), memory_mode="fast")

    def step(write: bool):
        X, W = _leaves(inp)
        labels = inp.labels.clone()
        loss, _ = be.cake_lm_head_det_train_loss(X, W, labels, **kw)
        if write:
            with torch.no_grad():
                labels.copy_(torch.roll(labels, 1))
        loss.backward()
        return X.grad, W.grad

    want = step(False)
    got = step(True)
    assert _same_bits(got[0], want[0]) and _same_bits(got[1], want[1])
    labels = inp.labels.clone()
    fr = cake_backend.forward_loss(
        inp.X,
        inp.W,
        labels,
        chunk_size=128,
        backend="reference",
        fuse_dw_cast=True,
        compact_rows=False,
        **_loss_kw(inp),
    )
    assert fr.dz_last is not None and fr.row_index is None
    folded = fr.dw_fold["labels"]
    assert torch.equal(folded, labels)
    assert folded.untyped_storage().data_ptr() != labels.untyped_storage().data_ptr()


def _storage(t: torch.Tensor) -> int:
    return t.untyped_storage().data_ptr()


@pytest.mark.parametrize("module", ["cake_backend", "opt_in"])
def test_uncompacted_loss_fold_copies_only_aliasing_labels(module, monkeypatch):
    """The private labels copy of an uncompacted loss call with a deferred weight gradient is taken only where the
    labels its launches read can alias the caller's tensor (the same storage): contiguous int64 caller labels are what
    the launches read, so the fold takes one copy of them (its labels share no storage with the caller's); the
    launches' own contiguous copy of non-contiguous caller labels (a strided view, :func:`_prepare_labels`) is
    already private, so the fold reads that copy itself, no second copy.  Both calls give the same bits (loss, ``dX``,
    ``dW``), and a write to the strided labels' buffer between the forward and the backward leaves them unchanged."""
    be = cake_backend if module == "cake_backend" else opt_in
    inp = _inputs(320)
    kw = {
        "chunk_size": 128,
        "backend": "reference",
        "fuse_dw_cast": True,
        "compact_rows": False,
        **_loss_kw(inp),
    }
    if be is opt_in:
        kw.update(num_valid_rows=int((inp.labels >= 0).sum()), memory_mode="fast")
    real = cake_backend._prepare_labels
    prepared: list = []

    def spy(labels, geometry, row_index=None):
        out = real(labels, geometry, row_index)
        prepared.append(out)
        return out

    monkeypatch.setattr(cake_backend, "_prepare_labels", spy)
    monkeypatch.setattr(opt_in, "_prepare_labels", spy)

    def caller_labels(contiguous: bool):
        """``(buffer, labels)``: the caller's labels and the buffer a write refills (a strided view of a
        ``[T, 2]`` buffer when not ``contiguous``)."""
        if contiguous:
            labels = inp.labels.clone()
            return labels, labels
        buf = torch.stack((inp.labels, torch.roll(inp.labels, 1)), dim=1)
        assert not buf[:, 0].is_contiguous()
        return buf, buf[:, 0]

    for contiguous in (True, False):
        buf, labels = caller_labels(contiguous)
        prepared.clear()
        fr = be.forward_loss(inp.X, inp.W, labels, **kw)
        assert fr.dz_last is not None and fr.row_index is None
        folded = fr.dw_fold["labels"]
        assert torch.equal(folded, inp.labels)
        assert _storage(folded) != _storage(buf), contiguous
        if contiguous:
            # the launches read the caller's tensor: the fold folds a copy of it
            assert any(p is labels for p in prepared), contiguous
            assert not any(p is folded for p in prepared), contiguous
        else:
            # the launches read their own contiguous copy: the fold folds it, no second copy
            assert not any(p is labels for p in prepared), contiguous
            assert any(p is folded for p in prepared), contiguous
        del fr, folded

    def step(contiguous: bool, write: bool):
        X, W = _leaves(inp)
        buf, labels = caller_labels(contiguous)
        loss, _ = be.cake_lm_head_det_train_loss(X, W, labels, return_logp=True, **kw)
        if write:
            with torch.no_grad():
                buf.copy_(torch.roll(buf, 1, 0))
        loss.backward()
        return loss.detach(), X.grad, W.grad

    want = step(True, False)
    for got in (step(False, False), step(False, True)):
        assert all(_same_bits(g, w) for g, w in zip(got, want))


@pytest.mark.parametrize("own", [False, True], ids=["caller", "own"])
def test_opt_in_recompute_row_state_labels_are_saved_tensors(monkeypatch, own):
    """The labels an opt-in recompute form's backward reads -- its row state ``(lse, d, labels)``, whose labels the
    vocabulary blocks recompute ``dz`` from and fold with -- go through the autograd context's saved tensors, beside
    the caller's labels (saved as in 0.3.x): the backward reads them back from the saved tensors (a saved-tensor
    hook's unpacked tensor), an in-place write to them between the forward and the backward raises PyTorch's
    saved-tensor version error -- an uncompacted call's row-state labels are the caller's tensor (``caller``), a
    compacted call's a copy of its own (``own``) -- as does a write to the caller's labels, and without a write the
    backward's recompute reads the forward's labels.  The recompute form's forward runs on the generated program
    only, so here the reference fast form runs and its result is given a recompute form's state (no accumulator, no
    deferred cast, the row state); the recompute is recorded, not run."""
    inp = _inputs(320)
    real_forward = opt_in.forward_loss
    states: list = []
    seen: list = []

    def forward(X, W, labels, **kw):
        result = real_forward(X, W, labels, **dict(kw, memory_mode="fast"))
        rows = int(X.shape[0])
        state = labels.clone() if own else labels
        states.append(state)
        result.memory_plan = opt_in.MemoryPlan("recompute", 0, 256, 0, 0)
        result.row_state = (
            torch.zeros(rows, device=X.device),
            torch.ones(rows, device=X.device),
            state,
        )
        result.plan, result.inputs = None, (X, W)
        result.dw_acc = result.dz_last = result.x_last = None
        result.x_src = result.x_idx = result.dw_fold = None
        return result

    def recompute(acc, grad, *, X, W, row_state, **kw):
        seen.append(row_state)
        return torch.zeros_like(W)

    monkeypatch.setattr(opt_in, "forward_loss", forward)
    monkeypatch.setattr(opt_in, "_dw_with_recompute", recompute)
    unpacked: list = []

    def unpack(t):
        # an integer tensor comes back as a new tensor object of the same storage, so a read of it is seen
        if t.is_floating_point():
            return t
        out = t.detach()
        unpacked.append(out)
        return out

    def step(write=None, hooks=False):
        X, W = _leaves(inp)
        labels = inp.labels.clone()
        with (
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, unpack)
            if hooks
            else contextlib.nullcontext()
        ):
            loss, _ = opt_in.cake_lm_head_det_train_loss(
                X,
                W,
                labels,
                chunk_size=128,
                backend="reference",
                compact_rows=False,
                memory_mode="budget",
                num_valid_rows=int((inp.labels >= 0).sum()),
                return_logp=True,
                **_loss_kw(inp),
            )
        assert loss.grad_fn.memory_plan.recompute
        valid = torch.nonzero(inp.labels >= 0).reshape(-1)
        target = {"caller": labels, "state": states[-1]}.get(write)
        if target is not None:
            with torch.no_grad():
                target[valid[3]] = target[valid[4]]
        loss.backward()
        return labels, W.grad

    writes = ("caller", "state") if own else ("caller",)
    for write in writes:
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            step(write)
    assert not seen
    labels, dw = step(hooks=True)
    assert len(seen) == 1 and dw is not None
    read = seen[0][2]
    assert any(read is u for u in unpacked), (
        "the row state's labels were not read from the saved tensors"
    )
    assert _storage(read) == _storage(states[-1]) and torch.equal(read, inp.labels)
    assert (_storage(read) == _storage(labels)) == (not own)


def _plan_phases(
    entry, form, v0, vb, *, T, R, H, V, C, compact, need_dx, x_copy, g, held_extra=0
):
    """The phases :func:`opt_in.memory_plan` predicts for ``(form, v0, vb)`` (default lifetimes: no hidden count's own
    phase, the fused dX finalize, chunk buffers of ``min(C, R)`` rows, no K-slice slabs; ``held_extra``: the loss
    entry's zero-weight pass after the chunk loop, beside the state it keeps), written out term by term: the row
    vectors the dW fold keeps until its last cast -- the FP32 label residuals and, compacted, the int64 compact labels
    and row index -- are one term, ``folded``, in every phase, the other row vectors ``rowvec``; the loss entry's
    forms that defer the last chunk add the private int64 copy of an uncompacted call's labels (``folded_d``)."""
    live = opt_in._allocated_bytes
    tile = int(g.stats_tile)
    step = opt_in.dw_block_step(g)
    split = opt_in.dw_split_rows(V, g)
    piece0 = opt_in._dw_split_pieces(split, step)[0][1] if split < V else 0
    n = -(-R // C)
    r_last = R - (n - 1) * C
    Cr = min(C, R)
    dxacc = live(4 * R * H) if need_dx else 0
    dx_out = live(2 * T * H) if need_dx else 0
    dw_out = live(2 * V * H)
    folded = live(4 * R) + (live(8 * R, 2) if compact else 0)
    folded_d = folded + (0 if compact else live(8 * R))
    rowvec = live(4 * T, 4) + live(4 * R, 6 if compact else 8)
    xc = live(2 * T * H) if x_copy and not compact else 0
    fl_index = live(4 * (V + 1)) + live(8 * R) if R > SCAN_MAX else 0
    logits = live(2 * Cr * V)
    bufs = logits + live(8 * Cr * -(-V // tile)) + (live(2 * Cr * H) if compact else 0)
    x_last = live(2 * r_last * H) if compact else 0
    # the log-probability backward's BF16 dX cast (a compacted call writes dX from the accumulator)
    dx_rows = 0 if compact else (live(2 * R * H) if need_dx else 0)

    def block(rows):
        return (
            live(2 * Cr * H)
            + live(2 * Cr * rows)
            + live(8 * Cr * -(-rows // tile))
            + (live(4 * rows * H) if n > 1 else 0)
            + live(8 * R)
            + live(4 * R, 2)
            + fl_index
        )

    if entry == "loss":
        if form in ("fused", "fused_ip"):
            if n == 1:
                acc = 0
            elif form == "fused":
                acc = live(4 * V * H)
            else:
                acc = live(4 * split * H) + live(4 * (V - split) * H)
            out = dw_out if form == "fused" else live(2 * piece0 * H)
            held = dxacc + acc + logits + rowvec + folded_d + xc
            return (
                dxacc + acc + bufs + rowvec + folded_d + xc,
                held + held_extra,
                held + dx_out + live(4 * T),
                dx_out
                + acc
                + logits
                + x_last
                + out
                + rowvec
                + folded_d
                + xc
                + fl_index,
            )
        if form == "partial_ip":
            lower = live(4 * split * H)
            upper = live(4 * (v0 - split) * H) if v0 > split else 0
            keep = live(4 * R)
            held = dxacc + lower + upper + logits + rowvec + folded_d + keep + xc
            cast = live(2 * piece0 * H)
            out = (
                dxacc + lower + upper + bufs + rowvec + folded_d + keep + xc,
                held + held_extra,
                held + dx_out + live(4 * T),
                dx_out
                + lower
                + upper
                + logits
                + x_last
                + cast
                + rowvec
                + folded_d
                + keep
                + xc
                + fl_index,
            )
            tail = dx_out + lower + logits + x_last + block(vb) + rowvec + folded_d
            return out + ((tail + keep + xc,) if vb else ())
        acc = live(4 * v0 * H)
        keep = live(4 * R) if vb else 0
        xk = xc if vb else 0
        out = (
            dxacc + acc + bufs + rowvec + folded + keep + xc + (fl_index if v0 else 0),
            dxacc + acc + rowvec + folded + keep + xc + held_extra,
            dxacc + acc + rowvec + folded + keep + xk + dx_out + live(4 * T),
        )
        if v0:
            out += (dx_out + dw_out + acc + rowvec + folded + keep + xk,)
        if vb:
            out += (dx_out + dw_out + block(vb) + rowvec + folded + keep + xk,)
        return out
    loop = bufs + live(4 * R) + rowvec + folded + xc + dx_rows
    if form == "fused":
        acc = live(4 * V * H) if n > 1 else 0
        return (
            dxacc + acc + dw_out + loop + fl_index,
            dxacc + dx_out + dw_out + rowvec + folded + live(4 * T) + xc,
        )
    if form in ("fused_ip", "partial_ip"):
        lower = live(4 * split * H)
        upper = live(4 * (v0 - split) * H) if v0 > split else 0
        cast = live(2 * piece0 * H)
        out = (
            dxacc + lower + upper + loop,
            dxacc
            + dx_out
            + lower
            + upper
            + logits
            + rowvec
            + folded
            + live(4 * T)
            + xc,
            dx_out
            + lower
            + upper
            + logits
            + x_last
            + cast
            + rowvec
            + folded
            + xc
            + fl_index,
        )
        tail = dx_out + lower + logits + x_last + block(vb) + rowvec + folded
        return out + ((tail + live(4 * R) + xc,) if vb else ())
    acc = live(4 * v0 * H)
    out = (
        dxacc + acc + loop + (fl_index if v0 else 0),
        dxacc + dx_out + acc + rowvec + folded + live(4 * T) + xc,
    )
    if v0:
        out += (dx_out + dw_out + acc + rowvec + folded,)
    if vb:
        out += (dx_out + dw_out + block(vb) + rowvec + folded + live(4 * R),)
    return out


def _plan_shape(T: int, rows: int, H: int, V: int, C: int) -> dict:
    return {"num_rows": T, "rows": rows, "hidden": H, "vocab": V, "chunk": C}


def test_memory_plan_counts_the_fold_rows_once_per_phase():
    """Every phase of every budget form, both entries (:attr:`opt_in.MemoryPlan.phases`), is the explicit sum of
    :func:`_plan_phases`: the row vectors the dW fold keeps until its last cast (``folded``: the FP32 label residuals
    and, compacted, the int64 compact labels and row index) once in each phase beside the other row vectors -- a
    phase that misses them or counts them twice differs.  The calls cover the fused form (forced: no recompute, a
    budget of every row's logits), the unfused one, ``"fused_ip"``, ``"partial_ip"``, ``"partial"`` / ``"recompute"``,
    compacted and not, with dX and dW only, one chunk and several, a copied ``X``; the prediction is the largest
    phase."""
    g = cake_backend.Geometry.from_record(
        {"geometry": {"hidden": 6144, "vocab": 154880}}
    )
    covered = set()
    cases = []
    for C in (1024, 4096):
        T, R, H, V = 4096, 3891, 512, 4096
        for compact in (True, False):
            rows = R if compact else T
            for need_dx in (True, False):
                # a budget of every row's logits: the fused form (or the unfused one) fits
                big = {"budget_rows": T, "zero_total": T - rows}
                shape = _plan_shape(T, rows, H, V, C)
                for fuse in (True, False):
                    extra = {**big, "fuse_dw_cast": fuse, "recompute": False}
                    cases.append((shape, compact, need_dx, False, extra))
    for H, R in ((6144, 15565), (4096, 10977), (6144, 10977)):
        shape = _plan_shape(16384, R, H, 154880, 4096)
        cases.append((shape, True, True, False, {}))
        cases.append((shape, True, True, False, {"fuse_dw_cast": False}))
    # a dW-only uncompacted call with a copied X whose recompute form peaks in its backward (the main suite's
    # ``DW_XK_SHAPE``)
    T, H, V, C, Rb = 4096, 2048, 8192, 512, 1024
    for need_dx in (True, False):
        for x_copy in (True, False):
            shape = _plan_shape(T, T, H, V, C)
            cases.append((shape, False, need_dx, x_copy, {"budget_rows": Rb}))
    shape = _plan_shape(T, T - 205, H, V, C)
    cases.append((shape, True, True, False, {"budget_rows": Rb}))
    for shape, compact, need_dx, x_copy, extra in cases:
        for entry in ("loss", "logprob"):
            mp = opt_in.memory_plan(
                entry,
                geometry=g,
                compact=compact,
                need_dx=need_dx,
                x_copy=x_copy,
                **shape,
                **extra,
            )
            want = _plan_phases(
                entry,
                mp.form,
                mp.dw_rows,
                mp.block_rows or 0,
                T=shape["num_rows"],
                R=shape["rows"],
                H=shape["hidden"],
                V=shape["vocab"],
                C=shape["chunk"],
                compact=compact,
                need_dx=need_dx,
                x_copy=x_copy,
                g=g,
            )
            case = (entry, mp, shape, compact, need_dx, x_copy, extra)
            assert mp.phases == (*want, 0, 0), case
            assert mp.predicted_bytes == max(mp.phases), case
            covered.add((entry, mp.form))
    for entry in ("loss", "logprob"):
        for form in ("fused", "fused_ip", "unfused", "partial_ip"):
            assert (entry, form) in covered, (entry, form, covered)
        assert {(entry, "partial"), (entry, "recompute")} & covered, (entry, covered)


def _zero_miss_phases(entry, *, T, R, H, V, C, Z, zero_pass, hidden_count, g):
    """``(zero_phase, miss_phase, held_extra)`` of :func:`opt_in.memory_plan` for a compacted call with chunk buffers
    of ``C`` rows (``R >= C``), written out term by term: the hidden valid-row count's chunk-0 buffers ``chunk0``;
    the loss entry's zero-weight pass of ``Z`` rows ahead of the chunk loop -- on chunk buffers of its own
    (``"first"``) or carved out of the FP32 ``[V, H]`` accumulator (``"arena"``) -- with its compact row vectors, and
    after the loop (``"after"``) beside the state the loop keeps (``held_extra``); the binding preparation of a call
    that misses the cache (the chunk workspace of ``C`` rows without its chunk buffers); each with the other row
    vectors ``rowvec`` and the fold's row vectors ``folded`` (the FP32 label residuals, the int64 compact labels and
    row index) once."""
    live = opt_in._allocated_bytes
    tile = int(g.stats_tile)
    folded = live(4 * R) + live(8 * R, 2)
    rowvec = live(4 * T, 4) + live(4 * R, 6)
    chunk0 = 0
    if hidden_count:
        chunk0 = live(2 * C * V) + live(8 * C * -(-V // tile)) + live(2 * C * H)
    zero = miss = extra = 0
    if entry != "loss":
        return zero, miss, extra
    if hidden_count:
        layout = opt_in.workspace_layout(
            C, V, C, stats_tile=tile, dx_ws_slabs=0, hidden=H, compact=True
        )
        workspace = live(opt_in._chunk_view_layout(layout)["total"])
        miss = chunk0 + workspace + rowvec + folded
    if Z:
        Cz = min(C, Z)
        zero_bufs = live(2 * Cz * V) + live(8 * Cz * -(-V // tile)) + live(2 * Cz * H)
        zero_rowvec = live(8 * Z, 2) + live(4 * Z, 2)
        if zero_pass == "after":
            extra = zero_bufs + zero_rowvec
        elif zero_pass == "arena":
            zero = chunk0 + live(4 * V * H) + zero_rowvec + rowvec + folded
        else:
            zero = chunk0 + zero_bufs + zero_rowvec + rowvec + folded
    return zero, miss, extra


def test_memory_plan_counts_the_fold_rows_in_the_zero_weight_and_miss_phases():
    """The phases of :func:`opt_in.memory_plan` beside the chunk loop's (the last two of
    :attr:`opt_in.MemoryPlan.phases`: the zero-weight pass ahead of the loop, the binding preparation of a cache miss)
    are the explicit sums of :func:`_zero_miss_phases`, with the dW fold's row vectors ``folded`` once in each: the
    hidden valid-row count alone (some rows ignored, every row valid), the zero-weight rows' pass on its own chunk
    buffers (``"first"``) and in the accumulator's arena (``"arena"``), each with the hidden count and without, and the
    pass after the loop (``"after"``, beside the state the loop keeps: the second phase); fused and unfused; the log-
    probability entry has neither phase.  The loop phases are those of :func:`_plan_phases`, and the prediction is the
    largest phase."""
    g = cake_backend.Geometry.from_record(
        {"geometry": {"hidden": 6144, "vocab": 154880}}
    )
    T, H, V, C = 4096, 512, 4096, 1024
    cases = [(3000, 0, "first", True), (T, 0, "first", True)]
    cases += [
        (3000, 600, zero_pass, hidden_count)
        for zero_pass in ("first", "arena", "after")
        for hidden_count in (False, True)
    ]
    seen = set()
    for R, Z, zero_pass, hidden_count in cases:
        for entry in ("loss", "logprob"):
            for fuse in (True, False):
                mp = opt_in.memory_plan(
                    entry,
                    geometry=g,
                    zero_rows=Z,
                    zero_pass=zero_pass,
                    hidden_count=hidden_count,
                    buffer_rows=C,
                    fuse_dw_cast=fuse,
                    **_plan_shape(T, R, H, V, C),
                )
                zero, miss, extra = _zero_miss_phases(
                    entry,
                    T=T,
                    R=R,
                    H=H,
                    V=V,
                    C=C,
                    Z=Z,
                    zero_pass=zero_pass,
                    hidden_count=hidden_count,
                    g=g,
                )
                loop = _plan_phases(
                    entry,
                    mp.form,
                    mp.dw_rows,
                    mp.block_rows or 0,
                    T=T,
                    R=R,
                    H=H,
                    V=V,
                    C=C,
                    compact=True,
                    need_dx=True,
                    x_copy=False,
                    g=g,
                    held_extra=extra,
                )
                case = (entry, fuse, R, Z, zero_pass, hidden_count, mp)
                assert mp.phases == (*loop, zero, miss), case
                assert mp.predicted_bytes == max(mp.phases), case
                if entry == "loss":
                    assert (zero > 0) is (Z > 0 and zero_pass != "after"), case
                    assert (miss > 0) is hidden_count, case
                    assert (extra > 0) is (zero_pass == "after" and Z > 0), case
                seen.add((entry, zero > 0, miss > 0, extra > 0))
    assert {(e, z, m, x) for e, z, m, x in seen if e == "loss"} == {
        ("loss", False, True, False),
        ("loss", True, False, False),
        ("loss", True, True, False),
        ("loss", False, False, True),
        ("loss", False, True, True),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Device routes (the ``cake`` backend on a supported GPU, the registered fold programs): every dW form's dW is bitwise
# the reference fold of the plain chunk loop's FP32 accumulator; three runs give the same bits; a captured runner
# replays new labels

CUDA = torch.device("cuda")
DEVICE_SEED = 20261129
TAU_STAGES = (
    "gemm_logits_mcnt_tau",
    "gemm_logits_dz_tau",
    "gemm_logits_lbl_tau",
    "row_finalize_tau",
)


def _device_supported() -> bool:
    return torch.cuda.is_available() and (
        torch.cuda.get_device_capability(0)
        in cake_backend.SUPPORTED_COMPUTE_CAPABILITIES
    )


def _require_program(*, entry: str = "loss"):
    if not _device_supported():
        pytest.skip("requires a compute capability 10.0 / 10.3 / 10.7 device")
    if not cake_backend.generated_program_available(CUDA, entry=entry):
        pytest.skip(
            f"generated chunked LM-head program ({entry} entry) not registered for this device"
        )


def _recompute_step():
    """The vocabulary granule of the budget forms' recompute (:func:`dw_block_step`), ``None`` when the registered
    program has no ``dz`` arm of the logits GEMM (no recompute forms)."""
    module_name, record = cake_backend.record_for(CUDA)
    if cake_backend.LOGPROB_DZ_STAGE not in cake_jit.registered_stages(module_name):
        return None
    return opt_in.dw_block_step(cake_backend.Geometry.from_record(record))


def _require_skip():
    _require_program(entry="logprob")
    module_name, _ = cake_backend.record_for(CUDA)
    stages = set(cake_jit.registered_stages(module_name))
    if (
        not {
            cake_backend.LOGPROB_DZ_DCNT_STAGE,
            cake_backend.ZERO_DLOGP_PARTITION_STAGE,
        }
        <= stages
    ):
        pytest.skip(
            "this device's record registers no zero-gradient row skip (no counted dz arm or partition kernel)"
        )


def _require_tau_program():
    _require_program(entry="logprob")
    module_name, _ = cake_backend.record_for(CUDA)
    stages = set(cake_jit.registered_stages_with_temperature(module_name))
    missing = [s for s in TAU_STAGES if s not in stages]
    if missing:
        pytest.skip(f"the registered program has no temperature forms {missing}")


def _poison_allocator(nbytes: int = 1 << 31) -> None:
    """Fill free caching-allocator memory with 0xFF bytes (a NaN pattern in BF16 and FP32) between two runs, so a buffer
    that a form forgets to write cannot inherit the previous run's bits."""
    torch.cuda.synchronize()
    junk = torch.empty((int(nbytes),), dtype=torch.uint8, device=CUDA).fill_(0xFF)
    del junk
    torch.cuda.synchronize()


@pytest.fixture(scope="module")
def device_weight():
    _require_program(entry="loss")
    return make_inputs(1, seed=DEVICE_SEED, device=CUDA, ignore_frac=0.0).W


def _device_inputs(T, W, *, zero_frac=0.0, temperature=None, ld_pad=0):
    """Inputs of ``T`` rows at the default head (``W``): two valid rows on one label, one label at ``V - 1``, and
    ``round(zero_frac * T_v)`` valid rows of zero upstream gradient (the zero-gradient row skip's rows); ``ld_pad``:
    ``X`` the ``[:, :H]`` view of a ``[T, H + ld_pad]`` buffer (a padded row pitch, served without a copy when
    ``ld_pad`` is a multiple of 8)."""
    inp = make_inputs(
        T,
        seed=DEVICE_SEED + T,
        device=CUDA,
        W=W,
        ignore_frac=0.05,
        temperature=temperature,
        ld_pad=ld_pad,
    )
    valid = torch.nonzero(inp.labels >= 0).reshape(-1)
    inp.labels[valid[1]] = inp.labels[valid[0]]
    inp.labels[valid[2]] = int(W.shape[0]) - 1
    if zero_frac:
        gen = torch.Generator().manual_seed(DEVICE_SEED + 17 + T)
        pick = torch.randperm(valid.numel(), generator=gen)[
            : round(zero_frac * valid.numel())
        ]
        inp.dlogp[valid[pick.to(CUDA)]] = 0.0
    return inp


def _count(inp) -> dict:
    return {"num_valid_rows": int((inp.labels >= 0).sum())}


@contextlib.contextmanager
def _plain_accumulator():
    """The chunk loop without the in-place fold (the plain programs' FP32 accumulator: no ``dw_fold_keys``) and with the
    binding caches off, so every call of the block binds afresh; the tensors of every binding's chunk loop
    (``_bind_label_index`` sees each) are recorded as ``(plan, t)``."""
    bound: list = []
    real = cake_backend._bind_label_index
    modules = (cake_backend, opt_in)
    keys = {m: m.dw_fold_keys for m in modules}
    binders = {m: m._bind_label_index for m in modules}

    def record(plan, t, device):
        bound.append((plan, t))
        real(plan, t, device)

    caches = (cake_backend.BINDING_CACHE, opt_in.BINDING_CACHE)
    was = [c.enabled for c in caches]
    for module in modules:
        module.dw_fold_keys = lambda plan: []
        module._bind_label_index = record
    for cache in caches:
        cache.configure(enabled=False)
    try:
        yield bound
    finally:
        for module in modules:
            module.dw_fold_keys = keys[module]
            module._bind_label_index = binders[module]
        for cache, enabled in zip(caches, was, strict=True):
            cache.configure(enabled=enabled)


def _fold_reference(acc, labels, rlab, x, xmap, dtype) -> torch.Tensor:
    """``cast(1 * fold(acc))``: the reference fold (:data:`_REF_FOLD`) of an FP32 ``[V, H]`` accumulator with the
    call's loop labels, residuals, ``X`` and row map (:func:`_scan_operands`), cast to ``dtype``."""
    out = acc.clone()
    _REF_FOLD(_scan_operands(labels, rlab, x, xmap, int(acc.shape[0])), out)
    return out.to(dtype)


def _check_loop_operands(labels, xmap, inp, *, counted: bool) -> None:
    """The loop labels and row map a call bound: an uncompacted call's are the caller's labels in order; a compacted
    call's map onto the valid rows (in order; a counted call's in its partition order) and carry their labels."""
    if xmap is None:
        assert torch.equal(labels.long(), inp.labels.long())
        return
    valid = torch.nonzero(inp.labels >= 0).reshape(-1)
    assert torch.equal(labels.long(), inp.labels.long().index_select(0, xmap.long()))
    order = torch.sort(xmap.long()).values if counted else xmap.long()
    assert torch.equal(order, valid)


def _check_residuals(rlab, labels, dlogp_loop, V: int) -> None:
    """The residuals a fold reads (rows of a label in ``[0, V)``): finite, nonzero on two rows at least -- on every row
    of nonzero upstream gradient when the call has fewer (a floor derived from the call) -- and 0 on every row of zero
    upstream gradient (``dlogp_loop``: the loop rows' ``dlogp``, ``None`` for the loss entry).  Rows of other labels
    are never read and may hold anything."""
    good = (labels >= 0) & (labels < V)
    assert bool(torch.isfinite(rlab[good]).all())
    live = good if dlogp_loop is None else good & (dlogp_loop != 0)
    assert int((rlab[good] != 0).sum()) >= min(2, int(live.sum()))
    if dlogp_loop is not None:
        assert bool((rlab[good & (dlogp_loop == 0)] == 0).all())


def _same_device_bits(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _loss_d(inp) -> torch.Tensor:
    """The loss entry's per-row gradient of the loss with respect to ``logp`` (the cross entropy of the device inputs:
    ``-1 / loss_div`` on every valid row, 0 on an ignored one), FP64."""
    assert inp.objective == "ce"
    valid = inp.labels >= 0
    return torch.where(
        valid,
        torch.full_like(inp.dlogp, -1.0 / inp.loss_div, dtype=torch.float64),
        torch.zeros_like(inp.dlogp, dtype=torch.float64),
    )


def _logprob_d(inp) -> torch.Tensor:
    """The log-probability entry's per-row gradient scale: ``dlogp`` (``/ tau`` with a temperature), FP64."""
    d = inp.dlogp.double()
    tau = inp.temperature_rows()
    return d if tau is None else d / tau.double()


def _check_independent_residuals(
    rlab, labels, xmap, n, logp, d, V, *, caller_labels, v_lo=0
):
    """The FP32 label residuals a fold reads against those recomputed from the same call's outputs alone -- not from the
    binding's ``rlab``: with ``p = exp(logp)`` of the call's returned ``logp`` (the label logit less the row's
    log-sum-exp) and ``d`` the row's gradient scale, the label column's gradient is ``s = d (1 - p)`` and its
    residual ``r = s - f32(bf16(s))``.  Read at the loop rows whose label lies in ``[v_lo, V)`` (the rows the launches
    fold, through the row map ``xmap`` onto the caller's rows): exactly 0 where ``d`` is 0; elsewhere within
    ``tol = 2^-18 (|d| + |s|)`` of the recomputed value wherever ``bf16`` rounds ``s - tol`` and ``s + tol`` alike
    (the producer's FP32 ``exp`` and products differ from the FP64 ones by far less), on at least 90 percent of the
    rows, with residuals well above the tolerance among them (a zero, missing or mis-scaled residual fails).  The
    floors come from the call: the loop labels are the caller's ``caller_labels`` at the loop rows, the rows read are
    exactly the caller's rows whose label lies in ``[v_lo, V)`` (one at least), and two of them at least (each when
    fewer) hold a residual well above the tolerance."""
    lab = labels.reshape(-1)[:n].long()
    rows = (
        torch.arange(n, device=lab.device)
        if xmap is None
        else xmap.reshape(-1)[:n].long()
    )
    labels_c = caller_labels.reshape(-1).long().to(lab.device)
    assert torch.equal(lab, labels_c[rows]), (n, v_lo)
    read = (lab >= int(v_lo)) & (lab < int(V))
    window = int(((labels_c >= int(v_lo)) & (labels_c < int(V))).sum())
    assert int(read.sum()) == window >= 1, (int(read.sum()), window, n, v_lo)
    caller = rows[read]
    got = rlab.reshape(-1)[:n][read].double()
    dd = d.to(lab.device).double()[caller]
    s = dd * (1.0 - torch.exp(logp.to(lab.device).double()[caller]))
    want = s - s.float().to(torch.bfloat16).double()
    tol = (dd.abs() + s.abs()) * 2.0**-18
    zero = dd == 0
    assert bool((got[zero] == 0).all()), int((got[zero] != 0).sum())
    lo = (s - tol).float().to(torch.bfloat16)
    hi = (s + tol).float().to(torch.bfloat16)
    ok = (lo == hi) & ~zero
    assert int(ok.sum()) >= 0.9 * int((~zero).sum()), (
        int(ok.sum()),
        int((~zero).sum()),
    )
    err = (got - want).abs()
    assert bool((err[ok] <= tol[ok]).all()), float((err[ok] / tol[ok]).max())
    assert int((want.abs() > 8 * tol)[ok].sum()) >= min(2, int(ok.sum()))


class _BoundResiduals:
    """Every FP32 label residual buffer a dW fold program is launched with.  Each launch of a fold program (a ``_fold``
    GEMM cast or the in-place fold) records the loop labels ``FL_LAB``, the residuals ``FL_R``, the row map
    ``FL_XMAP`` (``fl_xmap`` 1), the loop rows ``fl_n`` and ``fl_v0`` it launches with: on the device at its entry
    (``bind_stage`` of either module wraps the entry of every fold program it binds; while the spy is installed both
    binding caches start empty, so every launch -- a runner's, a remembered binding's, an eager form's -- is bound
    through it), on the reference backend at :func:`cake_backend._reference_dw_fold`.  Operands formed without a launch
    record nothing: a runner that only templates a remembered binding, a runner dropped unlaunched, the slot check of a
    binding formed from a runner.  The tensors are kept, so after the call they hold what its folds read; :meth:`check`
    compares each buffer, from the lowest ``fl_v0`` it was launched with -- a budget recompute's own scratch holds the
    residuals of its blocks' labels only, from its ``v_start`` (P8) -- with the residuals recomputed from the call's
    own ``logp`` (:func:`_check_independent_residuals`)."""

    def __init__(self, monkeypatch):
        self.calls: list = []
        for module in (cake_backend, opt_in):
            monkeypatch.setattr(module, "bind_stage", self._bind(module.bind_stage))
            monkeypatch.setattr(
                module, "_reference_dw_fold", self._reference(module._reference_dw_fold)
            )
        # launches remembered before the spy hold the plain entries: each cache starts empty (its entries come back
        # when the spy is undone)
        for cache in (cake_backend.BINDING_CACHE, opt_in.BINDING_CACHE):
            monkeypatch.setattr(cache, "_bindings", collections.OrderedDict())
            monkeypatch.setattr(cache, "_eager", collections.OrderedDict())

    def _record(self, value) -> None:
        xmap = value("FL_XMAP") if int(value("fl_xmap")) else None
        n, v0 = int(value("fl_n")), int(value("fl_v0"))
        self.calls.append((value("FL_LAB"), value("FL_R"), xmap, n, v0))

    def _bind(self, bind):
        """``bind`` (``bind_stage``) whose fold programs' launches record their operands as they launch."""

        def run(module_name, stage, *args, **kw):
            launch = bind(module_name, stage, *args, **kw)
            if not (
                cake_backend._dw_fold_stage(stage)
                or stage == cake_backend.DW_LABEL_FOLD_STAGE
            ):
                return launch
            plan = cake_backend.MODULES[module_name][stage]["arg_plan"]
            at = {
                cake_backend.CONTRACT_ALIASES.get(name, name): i
                for i, (_, name) in enumerate(plan)
            }
            entry = launch.entry

            def launched(*arguments):
                self._record(lambda name: arguments[at[name]])
                return entry(*arguments)

            return dataclasses.replace(launch, entry=launched)

        return run

    def _reference(self, fold):
        """``fold`` (``_reference_dw_fold``, a reference fold program's run) recording its operands as it runs."""

        def run(values, acc):
            self._record(values.__getitem__)
            return fold(values, acc)

        return run

    def check(self, logp, d, V: int, *, labels, keep: bool = False) -> int:
        """Every buffer launched since the last check against the call's ``logp``, row scale ``d`` and ``labels`` (the
        caller's; ``keep``: keep the records for the next check, a runner's replays); the number of distinct buffers
        checked (at least one)."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lowest: dict = {}
        for record in self.calls:
            loop_labels, rlab, _, n, v0 = record
            key = (rlab.data_ptr(), loop_labels.data_ptr(), n)
            if key not in lowest or v0 < lowest[key][4]:
                lowest[key] = record
        for loop_labels, rlab, xmap, n, v_lo in lowest.values():
            _check_independent_residuals(
                rlab, loop_labels, xmap, n, logp, d, V, caller_labels=labels, v_lo=v_lo
            )
        if not keep:
            self.calls = []
        assert lowest, "no dW fold program was launched"
        return len(lowest)


def _loss_device_kw(inp, C, compact, dtype) -> dict:
    return dict(
        chunk_size=C,
        backend="cake",
        compact_rows=compact,
        grad_weight_dtype=dtype,
        **_loss_kw(inp),
    )


def _device_loss_reference(inp, C, *, compact, train_x, dtype):
    """The loss entry's reference ``dW`` and plain outputs: the eager unfused forward without the in-place fold (its
    FP32 ``[V, H]`` accumulator over every chunk), folded by the reference with the forward's labels, residuals (those
    the fused forward keeps for its cast) and ``X``, cast with the scale 1; ``loss`` / ``logp`` / ``dX`` of that call."""
    kw = _loss_device_kw(inp, C, compact, dtype)
    with _plain_accumulator():
        fr = cake_backend.forward_loss(
            inp.X, inp.W, inp.labels, fuse_dw_cast=False, need_dx=train_x, **kw
        )
        acc = fr.dw_acc.clone()
        dx, _ = fr.backward(grad_weight_dtype=dtype)
        plain = {"loss": fr.loss.clone(), "logp": fr.logp.clone(), "dX": dx}
        plain["dW"] = acc.to(dtype)  # the plain cast of the unfolded accumulator
    fused = cake_backend.forward_loss(
        inp.X, inp.W, inp.labels, fuse_dw_cast=True, need_dx=train_x, **kw
    )
    fold = fused.dw_fold
    labels = fold["labels"].clone()
    xmap = None if fold["xmap"] is None else fold["xmap"].clone()
    assert (xmap is not None) is (compact is None)
    _check_loop_operands(labels, xmap, inp, counted=False)
    rlab = fold["rlab"][: labels.numel()].clone()
    _check_residuals(rlab, labels, None, int(inp.W.shape[0]))
    torch.cuda.synchronize()
    _check_independent_residuals(
        rlab,
        labels,
        xmap,
        int(labels.numel()),
        fused.logp,
        _loss_d(inp),
        int(inp.W.shape[0]),
        caller_labels=inp.labels,
    )
    return _fold_reference(acc, labels, rlab, inp.X, xmap, dtype), plain


def _budget_forms(entry: str, rows: int, C: int, V: int) -> list:
    """``(form, dw_rows, block_rows)`` of the budget forms a call of ``rows`` loop rows runs on this device: the fused and
    the unfused cast, the in-place forms of two or more chunks (``"fused_ip"``'s pieces, ``"partial_ip"`` with the
    pinned last chunk), the vocabulary blocks of ``"partial"`` / ``"recompute"`` (with the program's ``dz`` arm)."""
    record = cake_backend.record_for(CUDA)[1]
    a = opt_in.dw_split_rows(V, cake_backend.Geometry.from_record(record))
    step = _recompute_step()
    n = -(-int(rows) // int(C))
    forms = [("fused", V, None), ("unfused", V, None)]
    if n > 1 and a < V:
        forms.append(("fused_ip", V, None))
    if step is not None:
        k = V // step
        forms += [
            ("partial", (k // 2) * step, (k // 4 + 1) * step),
            ("recompute", 0, (k // 3 + 1) * step),
        ]
        if n > 1 and step <= a < V:
            forms.append(("partial_ip", a, V - a))
    return forms


def _forced(monkeypatch, form) -> None:
    plan = opt_in.MemoryPlan(*form, predicted_bytes=0, budget_bytes=0)
    monkeypatch.setattr(opt_in, "_budget_plan", lambda entry, device, **kw: plan)


def _device_loss_form_names(inp, C, *, compact, train_x, dtype) -> set:
    """The names of the loss entry's dW forms :func:`_device_loss_forms` runs, exactly: the eager forward fused and
    unfused and the explicit ``backward_loss`` of the fused (deferred) one -- 3 forms, the only ones that return an
    FP32 ``dW`` (the autograd entries raise for it: the engine casts every gradient to its BF16 leaf's dtype) -- and,
    for a BF16 ``dW``, the autograd Function fused and unfused with a retained graph's second backward, the opt-in
    module's fast form, the budget forms of :func:`_budget_forms` and the uncompacted prepared runner with dX."""
    names = {"eager_True", "eager_False", "explicit_True"}
    if dtype == torch.bfloat16:
        names |= {
            "autograd_True",
            "autograd_False",
            "retained_True",
            "retained_False",
            "opt_in_fast",
        }
        rows = int((inp.labels >= 0).sum()) if compact is None else int(inp.X.shape[0])
        V = int(inp.W.shape[0])
        names |= {f"budget_{f[0]}" for f in _budget_forms("loss", rows, C, V)}
        if compact is False and train_x:
            names.add("runner")
    return names


def _device_loss_forms(monkeypatch, bound, inp, C, *, compact, train_x, dtype) -> dict:
    """``{form: (loss, logp, dX, dW)}`` of the loss entry's dW forms on the ``cake`` backend
    (:func:`_device_loss_form_names`): the eager forward (fused, unfused) with ``ForwardResult.backward`` and, fused,
    with the explicit ``backward_loss``; for a BF16 ``dW`` the autograd Function (fused, unfused; a retained graph's two
    backwards), the opt-in module's fast form and its budget forms (:func:`_budget_forms`), and the uncompacted
    prepared runner (for an FP32 ``dW`` both autograd entries raise, asserted).  After each form the residual buffers its fold launches read (``bound``,
    :class:`_BoundResiduals`) match those recomputed from its own ``logp``: a fused eager / autograd call launches its
    fold in each backward (the deferred ``_fold`` cast) and none in its forward, an unfused one once in its forward and
    in neither backward (both asserted), so a retained graph's unfused call is checked once, after both backwards."""
    out = {}
    kw = _loss_device_kw(inp, C, compact, dtype)
    V = int(inp.W.shape[0])
    d = _loss_d(inp)
    for fuse in (True, False):
        fr = cake_backend.forward_loss(
            inp.X, inp.W, inp.labels, fuse_dw_cast=fuse, need_dx=train_x, **kw
        )
        # the unfused forward folds its accumulator, its backward casts only; the fused forward folds nothing
        forward = len(bound.calls)
        assert bool(forward) is not fuse, (fuse, forward)
        dx, dw = fr.backward(grad_weight_dtype=dtype)
        assert fuse or len(bound.calls) == forward, "an unfused backward folds"
        bound.check(fr.logp, d, V, labels=inp.labels)
        out[f"eager_{fuse}"] = (fr.loss, fr.logp, dx, dw)
        # the fused forward defers its last chunk (the explicit backward's operands), the unfused one nothing
        assert (fr.dz_last is not None) is fuse, fuse
        if fuse:
            fr = cake_backend.forward_loss(
                inp.X, inp.W, inp.labels, fuse_dw_cast=True, need_dx=train_x, **kw
            )
            dx2, dw2 = cake_backend.backward_loss(
                fr.dx_acc,
                fr.dw_acc,
                None,
                grad_weight_dtype=dtype,
                backend="cake",
                row_index=fr.row_index,
                num_rows=fr.num_rows,
                dz_last=fr.dz_last,
                x_last=fr.x_last,
                x_src=fr.x_src,
                x_idx=fr.x_idx,
                row_valid=fr.row_valid,
                gemm_tuning=fr.gemm_tuning,
                dw_fold=fr.dw_fold,
            )
            bound.check(fr.logp, d, V, labels=inp.labels)
            out["explicit_True"] = (fr.loss, fr.logp, dx2, dw2)
    if dtype != torch.bfloat16:
        # the autograd entries cannot return an FP32 dW: the engine casts every gradient to its BF16 leaf's dtype
        X, W = _leaves(inp, train_x)
        for be in (cake_backend, opt_in):
            with pytest.raises(ValueError, match="grad_weight_dtype"):
                be.cake_lm_head_det_train_loss(X, W, inp.labels, return_logp=True, **kw)
        assert not bound.calls
        return out
    for fuse in (True, False):
        X, W = _leaves(inp, train_x)
        inputs = [X, W] if train_x else [W]
        loss, logp = cake_backend.cake_lm_head_det_train_loss(
            X, W, inp.labels, return_logp=True, fuse_dw_cast=fuse, **kw
        )
        # the fused call folds in each backward (its deferred ``_fold`` cast); the unfused one folds its FP32
        # accumulator once, at the end of the forward (never in a backward a retained graph replays), so neither of
        # its backwards launches a fold and that one fold's residuals are checked after both
        forward = len(bound.calls)
        assert bool(forward) is not fuse, (fuse, forward)
        first = torch.autograd.grad(loss, inputs, retain_graph=True)
        if fuse:
            bound.check(logp, d, V, labels=inp.labels)
        else:
            assert len(bound.calls) == forward, "an unfused backward folds"
        second = torch.autograd.grad(loss, inputs)
        assert fuse or len(bound.calls) == forward, "an unfused backward folds"
        bound.check(logp, d, V, labels=inp.labels)
        first, second = (
            (first, second) if train_x else ((None, *first), (None, *second))
        )
        out[f"autograd_{fuse}"] = (loss.detach(), logp.detach(), *first)
        out[f"retained_{fuse}"] = (loss.detach(), logp.detach(), *second)
    rows = int((inp.labels >= 0).sum()) if compact is None else int(inp.X.shape[0])
    forms = [("fast", None)] + [
        ("budget", f) for f in _budget_forms("loss", rows, C, V)
    ]
    for mode, form in forms:
        if form is not None:
            _forced(monkeypatch, form)
        X, W = _leaves(inp, train_x)
        loss, logp = opt_in.cake_lm_head_det_train_loss(
            X, W, inp.labels, return_logp=True, memory_mode=mode, **_count(inp), **kw
        )
        loss.backward()
        bound.check(logp, d, V, labels=inp.labels)
        name = "opt_in_fast" if form is None else f"budget_{form[0]}"
        out[name] = (loss.detach(), logp.detach(), X.grad, W.grad)
    monkeypatch.undo()
    if compact is False and train_x:
        runner = cake_backend.prepare_lm_head_det_loss(
            inp.X, inp.W, inp.labels, chunk_size=C, backend="cake", **_loss_kw(inp)
        )
        loss, logp = runner.forward()
        dx, dw = runner.backward()
        bound.check(logp, d, V, labels=inp.labels)
        out["runner"] = (loss.clone(), logp.clone(), dx.clone(), dw.clone())
    return out


# ``(T, C, ld_pad)`` of the device route tests: scan mode at 200 loop rows (one chunk, two), index mode at 8700 (three
# chunks), and a padded row pitch of ``X`` (``H + 64``, served without a copy: every fold reads ``FL_X`` as its 1-D span
# at the pitch ``fl_ldx``) in both modes
_DEVICE_SHAPES = pytest.mark.parametrize(
    "T,C,ld_pad",
    [
        (200, 4096, 0),
        (200, 128, 0),
        (8700, 4096, 0),
        (200, 128, 64),
        (8700, 4096, 64),
    ],
    ids=["scan1", "scan2", "index3", "scan2_pitch64", "index3_pitch64"],
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("train_x", [True, False], ids=["dx", "dw_only"])
@pytest.mark.parametrize("compact", [None, False], ids=["compact", "plain"])
@_DEVICE_SHAPES
def test_device_dw_fold_loss_routes(
    monkeypatch, device_weight, T, C, ld_pad, compact, train_x, dtype
):
    """The loss entry on the ``cake`` backend, every dW form (:func:`_device_loss_forms`, exactly the forms of
    :func:`_device_loss_form_names`: the 3 eager forms for an FP32 ``dW``, plus the autograd, opt-in and budget forms
    and the runner for BF16): its ``dW`` is
    bitwise the reference fold of the plain unfused chunk loop's FP32 accumulator with the forward's labels, residuals
    and ``X`` (scan mode at 200 loop rows, index mode at 8700; one chunk and several; a padded row pitch of ``X``), the
    residuals every fold of every form launches with match those recomputed from that form's own ``logp``
    (:class:`_BoundResiduals`), and its ``loss`` / ``logp`` / ``dX`` are bitwise those of the plain call; the fold
    changes ``dW`` (the plain cast of the unfolded accumulator differs)."""
    _require_program(entry="loss")
    inp = _device_inputs(T, device_weight, ld_pad=ld_pad)
    assert int(inp.X.stride(0)) == int(inp.X.shape[1]) + ld_pad
    want, plain = _device_loss_reference(
        inp, C, compact=compact, train_x=train_x, dtype=dtype
    )
    with pytest.MonkeyPatch.context() as spy:
        bound = _BoundResiduals(spy)
        forms = _device_loss_forms(
            monkeypatch, bound, inp, C, compact=compact, train_x=train_x, dtype=dtype
        )
    torch.cuda.synchronize()
    names = _device_loss_form_names(
        inp, C, compact=compact, train_x=train_x, dtype=dtype
    )
    assert set(forms) == names, (sorted(forms), sorted(names))
    if dtype == torch.float32:
        assert len(forms) == 3
    for name, (loss, logp, dx, dw) in forms.items():
        assert _same_device_bits(dw, want), name
        assert _same_device_bits(loss.reshape(()), plain["loss"].reshape(())), name
        assert _same_device_bits(logp, plain["logp"]), name
        assert _same_device_bits(dx, plain["dX"]), name
    assert not torch.equal(want, plain["dW"])


def _device_logprob_run(inp, C, *, fuse, compact, train_x, form):
    """One log-probability call on the ``cake`` backend: ``(logp, dX, dW)``.  ``form``: ``"eager"`` (forward_logprob +
    backward_logprob), ``"autograd"`` / ``"retained"`` (a retained graph's two backwards, the second returned),
    ``"keep"``, ``"tau"`` / ``"tau_retained"`` / ``"tau_opt_in"`` (the temperature entry), ``"opt_in_fast"`` or
    ``"budget"`` (the opt-in module, with the caller's count)."""
    kw = {"chunk_size": C, "backend": "cake", "compact_rows": compact}
    if form == "eager":
        fr = cake_backend.forward_logprob(inp.X, inp.W, inp.labels, **kw)
        dx, dw = cake_backend.backward_logprob(
            inp.X,
            inp.W,
            inp.labels,
            fr.lse,
            inp.dlogp,
            fuse_dw_cast=fuse,
            need_dx=train_x,
            **kw,
        )
        return fr.logp, dx, dw
    X, W = _leaves(inp, train_x)
    if form in ("autograd", "retained"):
        logp = cake_backend.cake_lm_head_det_train_logprob(
            X, W, inp.labels, fuse_dw_cast=fuse, **kw
        )
    elif form == "keep":
        logp = cake_backend.cake_lm_head_det_train_logprob_keep(
            X, W, inp.labels, fuse_dw_cast=fuse, **kw
        )
    elif form in ("tau", "tau_retained"):
        logp = cake_backend.cake_lm_head_det_train_logprob_temperature(
            X, W, inp.labels, temperature=inp.temperature, fuse_dw_cast=fuse, **kw
        )
    elif form == "tau_opt_in":
        logp = opt_in.cake_lm_head_det_train_logprob_temperature(
            X,
            W,
            inp.labels,
            temperature=inp.temperature,
            fuse_dw_cast=fuse,
            memory_mode="fast",
            **_count(inp),
            **kw,
        )
    else:  # the opt-in module: its fast form, or a forced budget form
        logp = opt_in.cake_lm_head_det_train_logprob(
            X,
            W,
            inp.labels,
            fuse_dw_cast=fuse,
            memory_mode="fast" if form == "opt_in_fast" else "budget",
            **_count(inp),
            **kw,
        )
    if form.endswith("retained"):
        (logp * inp.dlogp).sum().backward(retain_graph=True)
        first = (X.grad, W.grad.clone())
        X.grad = W.grad = None
        (logp * inp.dlogp).sum().backward()
        assert _same_device_bits(first[1], W.grad)
        assert _same_device_bits(first[0], X.grad)
    else:
        (logp * inp.dlogp).sum().backward()
    return logp.detach(), X.grad, W.grad


def _device_logprob_reference(inp, C, *, compact, counted, train_x, form="autograd"):
    """A log-probability route's reference ``dW`` and plain outputs: the route's autograd call, unfused and without the
    in-place fold, binds its backward's tensors; its FP32 accumulator over every chunk is folded by the reference with
    the loop labels, residuals, ``X`` and row map that call bound, and cast."""
    with _plain_accumulator() as bound:
        plain = _device_logprob_run(
            inp, C, fuse=False, compact=compact, train_x=train_x, form=form
        )
        torch.cuda.synchronize()
        plan, t = next(
            (p, t)
            for p, t in reversed(bound)
            if p.need_dw and t.get("dw_acc") is not None
        )
        n = int(plan.rows)
        acc = t["dw_acc"].clone()
        labels = t["labels"][:n].long().clone()
        xmap = t["row_index"][:n].long().clone() if plan.compact else None
        rlab = t["rlab"][:n].clone()
        x = t["X"]
    assert bool(plan.dcnt) is counted
    _check_loop_operands(labels, xmap, inp, counted=counted)
    dlogp = inp.dlogp if xmap is None else inp.dlogp.index_select(0, xmap)
    _check_residuals(rlab, labels, dlogp, int(inp.W.shape[0]))
    _check_independent_residuals(
        rlab,
        labels,
        xmap,
        n,
        plain[0],
        _logprob_d(inp),
        int(inp.W.shape[0]),
        caller_labels=inp.labels,
    )
    return _fold_reference(acc, labels, rlab, x, xmap, torch.bfloat16), plain


@pytest.mark.parametrize("train_x", [True, False], ids=["dx", "dw_only"])
@pytest.mark.parametrize("counted", [False, True], ids=["uncounted", "counted"])
@pytest.mark.parametrize("compact", [None, False], ids=["compact", "plain"])
@_DEVICE_SHAPES
def test_device_dw_fold_logprob_routes(
    monkeypatch, device_weight, T, C, ld_pad, compact, counted, train_x
):
    """The log-probability entry on the ``cake`` backend, every dW form -- eager (fused, unfused), autograd (fused,
    unfused, a retained graph's two backwards), the kept logits, the opt-in module's fast form and its budget forms
    (:func:`_budget_forms`: fused, unfused, ``"fused_ip"`` pieces, ``"partial_ip"`` with the pinned last chunk,
    ``"partial"`` / ``"recompute"`` vocabulary blocks), the uncompacted prepared runner -- with and without the
    zero-gradient row skip (counted ``_fold_dcnt`` forms under the floor 0; a third of the valid rows of zero upstream
    gradient) and dW only: its ``dW`` is bitwise the reference fold of the plain unfused chunk loop's FP32 accumulator
    with the loop labels, residuals and ``X`` that call bound (a padded row pitch of ``X`` too), the residuals every
    fold of every form launches with (the counted ``dz`` arm's, the kept logits' ``dz_ready`` hand-off, the budget
    blocks') match those recomputed from that form's own ``logp`` (:class:`_BoundResiduals`), and its ``logp`` /
    ``dX`` are bitwise the plain call's.  The skip runs where :func:`.cake_backend._zero_dlogp_skip` allows it: a
    compacted call whose backward reuses its forward's row index -- the autograd Function's backwards (``autograd``,
    ``retained``), checked against the counted plain call; the eager ``backward_logprob`` without the forward's
    index (a hidden count), the kept logits, the opt-in module's forms and every uncompacted call run the chunk loop
    without it (its rows in their own order: other dW / dX bits), checked against the plain call without the skip."""
    _require_program(entry="logprob")
    if counted:
        _require_skip()
    inp = _device_inputs(
        T, device_weight, zero_frac=1 / 3 if counted else 0.0, ld_pad=ld_pad
    )
    assert int(inp.X.stride(0)) == int(inp.X.shape[1]) + ld_pad
    V = int(device_weight.shape[0])
    d = _logprob_d(inp)
    rows = int((inp.labels >= 0).sum()) if compact is None else T
    skip = counted and compact is not False  # an uncompacted call never runs the skip
    previous = cake_backend.set_zero_dlogp_min_rows(None)
    try:
        refs = {
            False: _device_logprob_reference(
                inp, C, compact=compact, counted=False, train_x=train_x
            )
        }
        cake_backend.set_zero_dlogp_min_rows(0 if counted else None)
        if skip:
            refs[True] = _device_logprob_reference(
                inp, C, compact=compact, counted=True, train_x=train_x
            )
        results = {}
        with pytest.MonkeyPatch.context() as spy:
            bound = _BoundResiduals(spy)
            for form in ("eager", "autograd", "retained", "keep", "opt_in_fast"):
                for fuse in (True, False):
                    results[f"{form}_{fuse}"] = _device_logprob_run(
                        inp, C, fuse=fuse, compact=compact, train_x=train_x, form=form
                    )
                    bound.check(results[f"{form}_{fuse}"][0], d, V, labels=inp.labels)
            for form in _budget_forms("logprob", rows, C, V):
                _forced(monkeypatch, form)
                results[f"budget_{form[0]}"] = _device_logprob_run(
                    inp, C, fuse=True, compact=compact, train_x=train_x, form="budget"
                )
                bound.check(results[f"budget_{form[0]}"][0], d, V, labels=inp.labels)
            monkeypatch.undo()
            if compact is False and train_x and not counted:
                runner = cake_backend.prepare_lm_head_det_loss(
                    inp.X,
                    inp.W,
                    inp.labels,
                    chunk_size=C,
                    entry="logprob",
                    dlogp=inp.dlogp,
                    backend="cake",
                )
                lp, _ = runner.forward()
                dx, dw = runner.backward()
                bound.check(lp, d, V, labels=inp.labels)
                results["runner"] = (lp.clone(), dx.clone(), dw.clone())
    finally:
        cake_backend.set_zero_dlogp_min_rows(previous)
    torch.cuda.synchronize()
    skipped = {"autograd_True", "autograd_False", "retained_True", "retained_False"}
    for name, (logp, dx, dw) in results.items():
        want, (logp0, dx0, _) = refs[skip and name in skipped]
        assert _same_device_bits(dw, want), name
        assert _same_device_bits(logp, logp0), name
        assert _same_device_bits(dx, dx0), name


@pytest.mark.parametrize("counted", [False, True], ids=["uncounted", "counted"])
@pytest.mark.parametrize("T,C", [(200, 128), (8700, 4096)], ids=["scan2", "index3"])
def test_device_dw_fold_logprob_temperature(device_weight, T, C, counted):
    """The temperature entry on the ``cake`` backend (fused, unfused, a retained graph's two backwards, the opt-in
    module's fast form; with and without the zero-gradient row skip): its ``dW`` is bitwise the reference fold of the
    plain unfused temperature chunk loop's FP32 accumulator with the loop labels, residuals and ``X`` it bound, and
    its ``logp`` / ``dX`` are the plain call's; the residuals every fold reads match those recomputed from the call's
    own ``logp`` and ``dlogp / tau`` (:class:`_BoundResiduals`).  Under the floor 0 the skip runs in the temperature
    Function's backwards (``tau``, ``tau_retained``: the counted plain call's bits); the opt-in module's form runs
    without it (the plain call's bits without the skip)."""
    _require_tau_program()
    if counted:
        _require_skip()
    inp = _device_inputs(
        T, device_weight, zero_frac=1 / 3 if counted else 0.0, temperature="hetero"
    )
    V = int(device_weight.shape[0])
    d = _logprob_d(inp)
    previous = cake_backend.set_zero_dlogp_min_rows(None)
    try:
        refs = {
            False: _device_logprob_reference(
                inp, C, compact=None, counted=False, train_x=True, form="tau"
            )
        }
        cake_backend.set_zero_dlogp_min_rows(0 if counted else None)
        if counted:
            refs[True] = _device_logprob_reference(
                inp, C, compact=None, counted=True, train_x=True, form="tau"
            )
        results = {}
        with pytest.MonkeyPatch.context() as spy:
            bound = _BoundResiduals(spy)
            for form in ("tau", "tau_retained", "tau_opt_in"):
                for fuse in (True, False):
                    results[f"{form}_{fuse}"] = _device_logprob_run(
                        inp, C, fuse=fuse, compact=None, train_x=True, form=form
                    )
                    bound.check(results[f"{form}_{fuse}"][0], d, V, labels=inp.labels)
    finally:
        cake_backend.set_zero_dlogp_min_rows(previous)
    torch.cuda.synchronize()
    for name, (logp, dx, dw) in results.items():
        want, (logp0, dx0, _) = refs[counted and not name.startswith("tau_opt_in")]
        assert _same_device_bits(dw, want), name
        assert _same_device_bits(logp, logp0), name
        assert _same_device_bits(dx, dx0), name


@pytest.mark.parametrize(
    "case", ["one_label", "counted_dw_only", "partial_ip_pinned", "fused_ip"]
)
def test_device_dw_fold_three_runs(monkeypatch, device_weight, case):
    """The deterministic contract of the folded ``dW`` on the ``cake`` backend: three runs with the caching allocator
    poisoned between them give the same bits, each bitwise the reference fold of the plain chunk loop's FP32
    accumulator -- every valid row on one label (one chain of every loop row, index mode); a counted dW-only
    log-probability call (the zero step's rows past each count); the loss entry's ``"partial_ip"`` with labels of the
    pinned last chunk among the recomputed vocabulary rows ``[dw_rows, V)`` (their residuals come from the forward);
    the loss entry's ``"fused_ip"`` (the fold over each in-place piece, ``fl_v0`` the piece's first row).  Every run's
    folds read the residuals recomputed from its own ``logp`` (:class:`_BoundResiduals`)."""
    T, C = 8700, 4096
    V = int(device_weight.shape[0])
    runs = []
    spy = pytest.MonkeyPatch()
    if case == "counted_dw_only":
        _require_skip()
        inp = _device_inputs(T, device_weight, zero_frac=1 / 3)
        previous = cake_backend.set_zero_dlogp_min_rows(0)
        bound = _BoundResiduals(spy)
        try:
            want, _ = _device_logprob_reference(
                inp, C, compact=None, counted=True, train_x=False
            )
            for _ in range(3):
                _poison_allocator()
                runs.append(
                    _device_logprob_run(
                        inp, C, fuse=True, compact=None, train_x=False, form="autograd"
                    )
                )
                bound.check(runs[-1][0], _logprob_d(inp), V, labels=inp.labels)
        finally:
            cake_backend.set_zero_dlogp_min_rows(previous)
            spy.undo()
        names = ("logp", "dX", "dW")
    else:
        _require_program(entry="loss")
        inp = _device_inputs(T, device_weight)
        valid = torch.nonzero(inp.labels >= 0).reshape(-1)
        form = None
        if case == "one_label":
            inp.labels[valid] = 7
        else:
            step = _recompute_step()
            if step is None:
                pytest.skip(
                    "the registered program has no dz arm of the logits GEMM (no recompute forms)"
                )
            g = cake_backend.Geometry.from_record(cake_backend.record_for(CUDA)[1])
            a = opt_in.dw_split_rows(V, g)
            assert step <= a < V
            if case == "partial_ip_pinned":
                form = ("partial_ip", a, V - a)
                # the last (pinned) chunk's loop rows take labels among the recomputed rows [a, V), two on one label
                last = valid[((valid.numel() - 1) // C) * C :]
                assert last.numel() > 64
                inp.labels[last[:64]] = torch.arange(V - 64, V, device=CUDA)
                inp.labels[last[64]] = inp.labels[last[0]]
            else:
                form = ("fused_ip", V, None)
        bound = _BoundResiduals(spy)
        try:
            want, _ = _device_loss_reference(
                inp, C, compact=None, train_x=True, dtype=torch.bfloat16
            )
            kw = dict(chunk_size=C, backend="cake", return_logp=True, **_loss_kw(inp))
            for _ in range(3):
                _poison_allocator()
                X, W = _leaves(inp)
                if form is None:
                    loss, logp = cake_backend.cake_lm_head_det_train_loss(
                        X, W, inp.labels, **kw
                    )
                else:
                    _forced(monkeypatch, form)
                    loss, logp = opt_in.cake_lm_head_det_train_loss(
                        X, W, inp.labels, memory_mode="budget", **_count(inp), **kw
                    )
                loss.backward()
                monkeypatch.undo()
                bound.check(logp, _loss_d(inp), V, labels=inp.labels)
                runs.append((loss.detach(), logp.detach(), X.grad, W.grad))
        finally:
            spy.undo()
        names = ("loss", "logp", "dX", "dW")
    torch.cuda.synchronize()
    assert _same_device_bits(runs[0][-1], want)
    for later in runs[1:]:
        for name, a, b in zip(names, runs[0], later, strict=True):
            assert _same_device_bits(a, b), (case, name)


@pytest.mark.parametrize("fuse", [True, False], ids=["fused", "unfused"])
@pytest.mark.parametrize("entry", ["loss", "logprob"])
def test_device_dw_fold_runner_graph_replays_new_labels(
    monkeypatch, device_weight, entry, fuse
):
    """A prepared uncompacted runner (index mode: 1500 loop rows, two chunks) captured in a CUDA graph, its bound labels
    rewritten in place between replays (rows moved onto one label, to the last vocabulary rows, ignored; for the
    log-probability entry past ``V`` too): each replay rebuilds the label index and folds the new labels -- its
    ``logp`` / ``dX`` / ``dW`` bitwise a fresh runner's step on those labels, the residuals its folds read those
    recomputed from the replay's own ``logp`` for its labels (:class:`_BoundResiduals`) -- and the moved labels change
    ``dW``."""
    _require_program(entry=entry)
    T, C = 1500, 1024
    V = int(device_weight.shape[0])
    inp = _device_inputs(T, device_weight)
    base = inp.labels.clone()
    moved = base.clone()
    moved[:40] = 5  # forty rows onto one label
    moved[40:60] = -100
    moved[70:90] = torch.arange(V - 20, V, device=CUDA)
    if entry == "logprob":
        moved[60:70] = V + 3

    def prepare(labels):
        kw = {
            "chunk_size": C,
            "backend": "cake",
            "fuse_dw_cast": fuse,
            "compact_rows": False,
        }
        if entry == "logprob":
            kw.update(entry="logprob", dlogp=inp.dlogp)
        else:
            kw.update(_loss_kw(inp))
        return cake_backend.prepare_lm_head_det_loss(inp.X, inp.W, labels, **kw)

    def outputs(r, dx, dw):
        return [None if v is None else v.clone() for v in (r.tensors["logp"], dx, dw)]

    def scale(labels):
        if entry == "logprob":
            return _logprob_d(inp)
        return _loss_d(types.SimpleNamespace(**{**vars(inp), "labels": labels}))

    bound = _BoundResiduals(monkeypatch)
    fresh = {}
    for name, labels in (("base", base), ("moved", moved)):
        f = prepare(labels.clone())
        dx, dw = f.step()
        torch.cuda.synchronize()
        fresh[name] = outputs(f, dx, dw)
        bound.check(fresh[name][0], scale(labels), V, labels=labels)
        del f
    r = prepare(base.clone())
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        r.step()  # warm-up on the capture stream
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dx, dw = r.step()
    for i, name in enumerate(("base", "moved", "base", "moved")):
        labels = base if name == "base" else moved
        r.tensors["labels"].copy_(labels.to(r.tensors["labels"].dtype))
        graph.replay()
        torch.cuda.synchronize()
        for out, a, b in zip(
            ("logp", "dX", "dW"), outputs(r, dx, dw), fresh[name], strict=True
        ):
            assert _same_device_bits(a, b), (entry, fuse, i, name, out)
        bound.check(r.tensors["logp"], scale(labels), V, labels=labels, keep=True)
    assert not torch.equal(fresh["base"][2], fresh["moved"][2])
    del graph, r
