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

Device checks for the deterministic score-centered policy loss.
"""

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from cake_pplx.cake_lm_head_det_train import cake_lm_head_det_train_loss
from tests.cake.test_helpers.cake_package import cake_package
from tests.cake_naive import judge_case
from tests.experimental.test_helpers.cake_lm_head_centered_reference import (
    make_centered,
    reference,
)
from tests.experimental.test_helpers.cake_lm_head_judge import (
    JUDGE_H,
    JUDGE_V,
    contract_lm_head,
)
from tests.experimental.test_helpers.cake_lm_head_loss_reference import rel_l2

backend = cake_package("cake.cake_lm_head_det_train", "cake_backend")
opt_in = cake_package("cake.cake_lm_head_det_train", "cake_backend_opt_in")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in backend.SUPPORTED_COMPUTE_CAPABILITIES,
    reason="requires a supported LM-head GPU",
)
FORMS = ("masked", "truncated")


def _forward(inp, kw, **options):
    return opt_in.forward_loss(
        inp.X,
        inp.W,
        inp.labels,
        memory_mode="fast",
        grad_weight_dtype=torch.float32,
        **kw,
        **options,
    )


def _outputs(result, grad=None):
    dx, dw = result.backward(grad, grad_weight_dtype=torch.float32)
    return {"loss": result.loss, "logp": result.logp, "dX": dx, "dW": dw}


def _same(a, b):
    for name in a:
        x, y = a[name], b[name]
        assert x.shape == y.shape and x.dtype == y.dtype, name
        assert torch.equal(
            x.detach().flatten().view(torch.uint8),
            y.detach().flatten().view(torch.uint8),
        ), name


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("cap", [1.25, 2.0, 5.0])
def test_centered_naive_tier(form, cap, record_property):
    """Every draw includes ignored, zero-weight and signed rows and a partial chunk."""
    problem = None

    def run(j, seed):
        nonlocal problem
        problem = inp, kw = make_centered(
            73, seed, h=JUDGE_H, v=JUDGE_V, cap=cap, form=form
        )
        out = _outputs(_forward(inp, kw, chunk_size=32, fuse_dw_cast=bool(j % 2)))
        contract_lm_head(out, inp, grad_weight_dtype=torch.float32)
        assert not out["dX"][kw["loss_weights"] == 0].any()
        return out, reference(inp, kw)

    def naive(j, tier):
        assert tier == "bf16"
        return reference(*problem, dtype=torch.bfloat16)

    judge, failures = judge_case(run, naive, seed=7351)
    judge.record(record_property)
    assert not failures, "\n".join(failures)


def _four_tokens():
    """Four equiprobable tokens. Row t's dZ can be read directly in dW[:, t].

    First two rows isolate the tail and the correction on an over-cap sample.
    Next come K-only, both, and neither, with labels inside and outside K.
    """
    inp, kw = make_centered(5, 993, k=2, v=512)
    inp.X.copy_(torch.eye(5, inp.H, device="cuda"))
    inp.W.zero_()
    inp.W[4:, :5] = -256
    inp.W[:4, 5:9] = torch.eye(4, device="cuda")
    inp.labels.copy_(torch.tensor([1, 0, 2, 3, 0], device="cuda"))
    kw.update(
        topk_ids=torch.tensor([[2, 0]] * 5, dtype=torch.int32, device="cuda"),
        topk_infer_logp=torch.tensor(
            [[0.5, 0.5], [0.22, 0.78], [0.02, 0.28], [0.92, 0.03], [0.25, 0.25]],
            device="cuda",
        ).log(),
        tail_infer_prob=torch.tensor([0.0, 0.0, 0.7, 0.05, 0.5], device="cuda"),
        infer_logp=(
            0.25 / torch.tensor([0.5, 3.0, 1.5, 4.0, 1.0], device="cuda")
        ).log(),
        loss_weights=torch.tensor([1.0, -1.0, 0.7, -1.25, 0.8], device="cuda"),
    )
    return inp, kw


@pytest.mark.parametrize("form", FORMS)
def test_mutations(form):
    inp, kw = _four_tokens()
    kw["ratio_weight"] = form
    actual = _outputs(_forward(inp, kw, chunk_size=3))
    want = reference(inp, kw)
    for name in want:
        torch.testing.assert_close(
            actual[name].double(), want[name], rtol=0.005, atol=2e-6
        )
    # Every wrong definition must be well separated on at least one row.
    # One-hot X makes the row observable without exposing any internal buffers.
    mutations = [
        "no_centering",
        "skip_rows_above_cap",
        "tail_never_removed",
        "capture_renormalized",
        "label_outside_ids_dropped",
        "ids_misaligned",
        "other_weight_form",
    ]
    if form == "truncated":
        mutations.append("zero_gradient_above_cap")
    for mutation in mutations:
        wrong = reference(inp, kw, mutation=mutation)["dW"]
        assert (want["dW"] - wrong).abs().max() > 0.04, mutation
        assert (actual["dW"] - wrong).abs().max() > 0.04, mutation
    for cap in (1.25, 5.0):
        other = dict(kw, ratio_cap=cap)
        dw = _outputs(_forward(inp, other))["dW"]
        expected = reference(inp, other)["dW"]
        assert (expected - want["dW"]).abs().max() > 0.04
        torch.testing.assert_close(dw.double(), expected, rtol=0.005, atol=2e-6)


@pytest.mark.parametrize("form", FORMS)
def test_public_custom_gradient_and_capture_detach(form):
    inp, kw = _four_tokens()
    kw["ratio_weight"] = form
    want = reference(inp, kw, scale=-0.5)
    for name in ("topk_infer_logp", "tail_infer_prob"):
        kw[name].requires_grad_()
    loss, logp = cake_lm_head_det_train_loss(
        inp.X.requires_grad_(),
        inp.W.requires_grad_(),
        inp.labels,
        **kw,
        return_logp=True,
        chunk_size=3,
    )
    assert not logp.requires_grad
    loss.backward(torch.full_like(loss, -0.5))
    assert kw["topk_infer_logp"].grad is None
    assert kw["tail_infer_prob"].grad is None
    actual = {"loss": loss.detach(), "logp": logp, "dX": inp.X.grad, "dW": inp.W.grad}
    contract_lm_head(actual, inp)
    for name in want:
        torch.testing.assert_close(
            actual[name].double(), want[name], rtol=0.005, atol=2e-6
        )
    # Differentiating the logged loss directly must be distinguishable here.
    logged = reference(inp, kw)["loss"]
    (wrong_dw,) = torch.autograd.grad(-0.5 * logged, inp.W)
    assert (actual["dW"] - wrong_dw).abs().max() > 0.04


@pytest.mark.parametrize("mode", ["policy_centered", "fp32", "custom_cap"])
def test_public_loss_with_frozen_head(mode):
    """A frozen W and no explicit memory mode normally select the original backend."""
    inp, kw = _four_tokens()
    if mode != "policy_centered":
        kw = {
            "objective": "policy",
            "infer_logp": kw["infer_logp"],
            "loss_weights": kw["loss_weights"],
            "fp32_logits": mode == "fp32",
            "ratio_cap": 1.25 if mode == "custom_cap" else 2.0,
        }
    expected = _outputs(_forward(inp, kw, chunk_size=3, need_dw=False))
    x = inp.X.detach().requires_grad_()
    for train in (False, True):
        with torch.set_grad_enabled(train):
            loss, logp = cake_lm_head_det_train_loss(
                x, inp.W, inp.labels, **kw, chunk_size=3, return_logp=True
            )
        assert torch.equal(loss, expected["loss"])
        assert torch.equal(logp, expected["logp"])
        if train:
            (dx,) = torch.autograd.grad(loss, (x,))
            assert torch.equal(dx, expected["dX"])


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("label_in_capture", [True, False])
def test_label_residual_of_both_terms(form, label_in_capture):
    inp, kw = make_centered(1, 93, k=1, v=512, form=form)
    inp.X.zero_()
    inp.X[0, 0] = 1
    inp.W.zero_()
    inp.W[2:, 0] = -256
    inp.W[:2, 1] = 1
    inp.labels.zero_()
    # Remove the same label mass through either a captured ID or the tail.
    kw["topk_ids"].fill_(0 if label_in_capture else 1)
    kw["topk_infer_logp"].fill_(math.log(0.125 if label_in_capture else 0.875))
    kw["tail_infer_prob"].fill_(0.875 if label_in_capture else 0.125)
    kw["infer_logp"].fill_(math.log(0.5))
    kw["loss_weights"].fill_(1.0035)
    actual = _outputs(_forward(inp, kw))
    # p = (1/2, 1/2, 0, ...). The two BF16 dZ entries cancel in dX[0, 1],
    # leaving just the residual of the *whole* label gradient.
    label = reference(inp, kw)["dW"][0, 0].float()
    residual = label - label.bfloat16().float()
    assert abs(residual) > 1e-5
    # Rounding the sampled and centered terms individually would produce
    # precisely 0.75 or 0.625 in the other column. The sum rounds one ULP up.
    rounded = -label.bfloat16().float()
    assert rounded > (0.75 if form == "masked" else 0.625)
    assert actual["dW"][1, 0] == rounded
    torch.testing.assert_close(actual["dW"][0, 0], label, rtol=0, atol=5e-7)
    torch.testing.assert_close(
        actual["dX"][0, 1].float(), residual, rtol=0.005, atol=5e-7
    )


@pytest.mark.parametrize("k,v", [(1, 1024), (32, 129280), (1024, 129280), (1024, 1024)])
def test_positive_tail_mass(k, v):
    policy = cake_package("cake.cake_lm_head_det_train", "cake_policy")
    gen = torch.Generator().manual_seed(815)
    logits = (torch.randn(9, v, generator=gen) * 3).bfloat16().cuda()
    # Include nearly empty tails, and rows whose logits have a large offset.
    logits[1::3, :k] += 27
    logits[2::3] += 128
    ids = logits.topk(k, dim=-1).indices.flip(1).int()
    mass = policy.tail_mass(logits, ids)
    expected = logits.double().softmax(1).scatter_(1, ids.long(), 0.0).sum(1)
    assert mass.dtype == torch.float32
    torch.testing.assert_close(mass.double(), expected, rtol=0, atol=1e-6)
    if k == v:
        assert not mass.any()


@pytest.mark.parametrize("boundary", ["sample", "id", "tail"])
def test_strict_fp32_cap(boundary):
    """At equality no mass is removed and the sampled derivative is live.

    On the one-ID case even exp(logp - logq) rounds to 1 on both sides.
    Use the actual FP32 logp and tail outputs to construct adjacent probes.
    """
    tail = boundary == "tail"
    inp, kw = make_centered(1, 271, k=256 if tail else 1, v=512)
    inp.X.zero_()
    inp.X[0, 0] = 1
    inp.W.zero_()
    if boundary == "id":
        inp.W[1:, 0] = -18
    inp.labels.zero_()
    kw["loss_weights"].fill_(1)
    kw["infer_logp"].fill_(-20)
    kw["topk_ids"][0] = torch.arange(kw["topk_ids"].size(1), device="cuda")
    kw["topk_infer_logp"].zero_()
    kw["tail_infer_prob"].fill_(1)
    kw["ratio_cap"] = 2.0 if tail else 1.0
    if tail:
        policy = cake_package("cake.cake_lm_head_det_train", "cake_policy")
        logits = torch.zeros((1, inp.V), device="cuda", dtype=torch.bfloat16)
        at = policy.tail_mass(logits, kw["topk_ids"]) / 2
        target = kw["tail_infer_prob"]
    else:
        at = _forward(inp, kw, need_dx=False, need_dw=False).logp
        target = kw["infer_logp"] if boundary == "sample" else kw["topk_infer_logp"]
    for side in (0, 1, -1):
        probe = at if side == 0 else at.nextafter(torch.full_like(at, side * math.inf))
        target.copy_(probe)
        dw = _outputs(_forward(inp, kw))["dW"]
        live = (side >= 0) if boundary == "sample" else (side < 0)
        assert bool(dw.any()) == live, (boundary, side)


@pytest.mark.parametrize("k", [1, 32])
def test_small_capture_tail_fast_path(k, monkeypatch):
    """Compare mixed cap decisions to the positive-sum path on the same BF16 logits."""
    policy = cake_package("cake.cake_lm_head_det_train", "cake_policy")
    tail = policy._tail
    n, h, v = 10, 512, 129280
    x = torch.eye(n, h, device="cuda", dtype=torch.bfloat16)
    w = x.new_zeros((v, h))
    w[:, :n] = ((torch.arange(v, device="cuda") % 43 - 21) / 8)[:, None]
    # All captured IDs share a tile (and a mask word). Each pair samples
    # first a captured ID, then an outside ID in that same tile.
    ids = torch.arange(64, 64 + k, device="cuda", dtype=torch.int32)
    ids = ids.expand(n, k).contiguous()
    labels = torch.tensor([64, 96] * 5, device="cuda")
    w[64 : 64 + k, :n] = 12 - math.log(k)
    w[64 : 64 + k, :2] += 7
    w[96, :n] = 10
    # One-hot X exposes the exact projection and one dW column per row.
    q = policy.tail_mass(w[:, :n].T.contiguous(), ids) / 2
    q[:2] *= 0.25
    q[2:4] = q[2:4].nextafter(torch.zeros_like(q[2:4]))
    # Rows 4 and 5 stay exactly at the cap.
    q[6:8] = q[6:8].nextafter(torch.ones_like(q[6:8]))
    q[8], q[9] = 0.99, 0.5  # inactive tails, only row 8 has over-cap IDs
    logq = ((1 - q) / k).log()[:, None].expand(n, k).contiguous()

    def run(form):
        return _outputs(
            opt_in.forward_loss(
                x,
                w,
                labels,
                objective="policy_centered",
                ratio_weight=form,
                infer_logp=torch.full_like(q, -40),
                loss_weights=torch.ones_like(q),
                topk_ids=ids,
                topk_infer_logp=logq,
                tail_infer_prob=q,
                memory_mode="fast",
                num_valid_rows=n,
                grad_weight_dtype=torch.float32,
            )
        )

    def fallback(module, z, labels, rows, ids, stats=None, qtail=None, cap=None):
        nonlocal called
        called = True
        assert stats is not None and qtail is not None and cap == 2.0
        return tail(module, z, labels, rows, ids)

    for form in FORMS:
        actual = run(form)
        called = False
        with monkeypatch.context() as patch:
            patch.setattr(policy, "_tail", fallback)
            _same(actual, run(form))
        assert called
        if form == "masked":
            # The sampled ratios are over the cap. Only the correction is live.
            live = actual["dW"][:, :n].any(dim=0)
            assert live.tolist() == [True] * 4 + [False] * 4 + [True, False]


@pytest.mark.parametrize("cap", [1.25, 2.0, 5.0])
def test_empty_correction_matches_policy(cap):
    inp, kw = make_centered(77, 812, cap=cap)
    # Use the trainer's own distribution. The sample's infer_logp is still
    # independent, so some sampled ratios are above the cap.
    logp = (inp.X.double() @ inp.W.double().T).log_softmax(1)
    ids = kw["topk_ids"].long()
    kw["topk_infer_logp"] = logp.gather(1, ids).float()
    kw["tail_infer_prob"] = logp.exp().scatter_(1, ids, 0.0).sum(1).float()
    plain = {
        "objective": "policy",
        "infer_logp": kw["infer_logp"],
        "loss_weights": kw["loss_weights"],
    }
    control = _outputs(_forward(inp, dict(plain, ratio_cap=cap), chunk_size=32))
    _same(_outputs(_forward(inp, kw, chunk_size=32)), control)
    if cap == 2.0:
        _same(_outputs(_forward(inp, plain, chunk_size=32)), control)
        del kw["ratio_cap"]
        _same(_outputs(_forward(inp, kw, chunk_size=32)), control)
    else:
        default = _outputs(_forward(inp, plain, chunk_size=32))
        assert not torch.equal(default["dW"], control["dW"])


@pytest.mark.parametrize("cap", [1.25, 2.0, 5.0])
def test_plain_policy_cap(cap):
    inp, kw = _four_tokens()
    kw["ratio_cap"] = cap
    plain = {
        "objective": "policy",
        "ratio_cap": cap,
        "infer_logp": kw["infer_logp"],
        "loss_weights": kw["loss_weights"],
    }
    result = _outputs(_forward(inp, plain, chunk_size=3))
    want = reference(inp, kw, mutation="no_centering")
    for name in want:
        torch.testing.assert_close(
            result[name].double(), want[name], rtol=0.005, atol=2e-6
        )


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("k,v", [(1, 512), (32, 1024), (1024, 2048), (1024, 1024)])
def test_chunk_capture_indexing(form, k, v):
    """Later chunks must use the original row's capture, including after compaction."""
    inp, kw = make_centered(8, 98, k=k, v=v, form=form, one_hot=True)
    want = reference(inp, kw)
    kw["topk_ids"][~inp.valid] = -1
    kw["topk_infer_logp"][~inp.valid] = math.nan
    kw["tail_infer_prob"][~inp.valid] = math.nan
    for compact in (False, True):
        out = _outputs(
            _forward(inp, kw, chunk_size=3, compact_rows=compact, num_valid_rows=7)
        )
        contract_lm_head(out, inp, grad_weight_dtype=torch.float32)
        for name in ("loss", "logp"):
            torch.testing.assert_close(
                out[name].double(), want[name], rtol=1e-5, atol=5e-6
            )
        torch.testing.assert_close(
            out["dW"].double(), want["dW"], rtol=0.005, atol=2e-6
        )
        assert rel_l2(out["dX"], want["dX"]) < 0.005


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("k,v", [(1, 512), (32, 1024), (1024, 2048), (1024, 1024)])
def test_dynamic_chunks_and_repeatability(form, k, v):
    for rows in (0, 1, 37):
        inp, kw = make_centered(rows, 345, k=k, v=v, form=form)
        options = {"chunk_size": 16, "num_valid_rows": int(inp.valid.sum())}
        actual = _outputs(_forward(inp, kw, **options))
        _same(actual, _outputs(_forward(inp, kw, **options)))
        contract_lm_head(actual, inp, grad_weight_dtype=torch.float32)
        if not rows:
            assert not actual["loss"] and not actual["dW"].any()
        elif rows == 1:
            # Row 0's sampled token is over the cap with no correction.
            assert bool(actual["dW"].any()) == (form == "truncated")
        else:
            # The final partial chunk has a live row and a nonempty correction.
            assert actual["dX"][-2].any()
            assert not actual["dX"][kw["loss_weights"] == 0].any()
            assert actual["dW"].any()


def test_ignored_and_zero_weight_split():
    inp, kw = make_centered(129, 57)
    # A poisoned capture on ignored rows must never participate in validation,
    # indexing or the loss. Make most other rows zero-weight to force the split.
    kw["topk_ids"][~inp.valid] = -1
    kw["topk_infer_logp"][~inp.valid] = math.nan
    kw["tail_infer_prob"][~inp.valid] = math.nan
    kw["loss_weights"][1:] = -0.0
    kw["loss_weights"][3] = -1
    expected_rows = (inp.valid & (kw["loss_weights"] != 0)).nonzero().flatten()
    old = backend.set_zero_weight_min_rows(0)
    try:
        split = opt_in.forward_loss(
            inp.X, inp.W, inp.labels, **kw, grad_weight_dtype=torch.float32
        )
        assert torch.equal(split.row_index, expected_rows)
        out = _outputs(split)
        contract_lm_head(out, inp, grad_weight_dtype=torch.float32)
        assert not out["dX"][kw["loss_weights"] == 0].any()
        assert (out["logp"][inp.valid] < 0).all()
        unsplit = _outputs(_forward(inp, kw, num_valid_rows=int(inp.valid.sum())))
        _same({name: out[name] for name in ("loss", "logp")}, unsplit)
        # Row 3 has a masked sample but a live correction. It is the only
        # nonzero gradient, so a different reduction order cannot affect it.
        for name in ("dX", "dW"):
            assert out[name].any()
            assert torch.equal(out[name], unsplit[name])
        for ignore_all in (False, True):
            kw["loss_weights"].zero_()
            if ignore_all:
                inp.labels.fill_(-100)
                kw["loss_weights"].fill_(1)
            result = _outputs(_forward(inp, kw))
            assert (
                not result["loss"] and not result["dX"].any() and not result["dW"].any()
            )
            assert torch.equal(result["logp"] < 0, inp.valid)
    finally:
        backend.set_zero_weight_min_rows(old)


@pytest.mark.parametrize(
    "need_dx,need_dw", [(False, True), (True, False), (False, False)]
)
def test_optional_gradients(need_dx, need_dw):
    inp, kw = _four_tokens()
    grad = torch.tensor(-0.5, device="cuda")
    out = _outputs(_forward(inp, kw, need_dx=need_dx, need_dw=need_dw), grad)
    both = _outputs(_forward(inp, kw), grad)
    assert (out["dX"] is not None) == need_dx
    assert (out["dW"] is not None) == need_dw
    keys = [key for key, value in out.items() if value is not None]
    _same({key: out[key] for key in keys}, {key: both[key] for key in keys})


def test_given_count_no_synchronization_or_rebuild(monkeypatch):
    if opt_in._given_count_readback(torch.device("cuda")):
        pytest.skip("toolchain also reads back the plain policy count")
    jit = cake_package("cake.cake_lm_head_det_train", "_cake_pplx_jit")
    cases = []
    for rows in (41, 47):
        inp, kw = make_centered(rows, 425)
        cases.append((inp, kw, int(inp.valid.sum())))

    def run(case):
        inp, kw, count = case
        return _outputs(_forward(inp, kw, num_valid_rows=count, chunk_size=64))

    baseline = run(cases[0])
    torch.cuda.synchronize()
    monkeypatch.setattr(
        jit.JitSpec, "build", lambda self: pytest.fail("unexpected JIT build")
    )
    old = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        first, second = map(run, cases)
    finally:
        torch.cuda.set_sync_debug_mode(old)
    torch.cuda.synchronize()
    _same(first, baseline)
    contract_lm_head(second, cases[1][0], grad_weight_dtype=torch.float32)


def test_chunk_storage_and_shared_binding():
    """The same ordinary-policy binding can serve all three workspace layouts."""
    inp, kw = make_centered(39, 6523, k=32, v=4096)
    chunk = 16
    common = {
        "infer_logp": kw["infer_logp"],
        "loss_weights": kw["loss_weights"],
        "chunk_size": chunk,
        "num_valid_rows": int(inp.valid.sum()),
    }
    plain = _forward(inp, dict(common, objective="policy"))
    centered = _forward(inp, {**kw, **common})
    precise = _forward(inp, dict(common, objective="policy", fp32_logits=True))
    repeat = _forward(inp, dict(common, objective="policy"))
    assert plain.memory == repeat.memory
    assert "capture_mask" not in plain.memory["temporary"]
    assert "fp32_logits" not in plain.memory["temporary"]
    assert centered.memory["temporary"]["capture_mask"] == chunk * inp.V // 8
    assert precise.memory["temporary"]["fp32_logits"] == chunk * inp.V * 4
    for state in (plain, centered, precise):
        assert state.memory["temporary_bytes"] == sum(
            state.memory["temporary"].values()
        )
        assert state.memory["saved_dz_bytes"] == chunk * inp.V * 2
        assert state.memory["accumulators"]["dW_acc"] == inp.H * inp.V * 4
    _same(_outputs(plain), _outputs(repeat))


def test_invalid_host_arguments():
    inp, kw = make_centered(4, 122, v=512)
    bad = [
        {"ratio_weight": "unknown"},
        {"topk_ids": None},
        {"topk_infer_logp": None},
        {"tail_infer_prob": None},
        {"topk_ids": kw["topk_ids"].long()},
        {"topk_infer_logp": kw["topk_infer_logp"].double()},
        {"tail_infer_prob": kw["tail_infer_prob"].bfloat16()},
        {"topk_ids": kw["topk_ids"][:3]},
        {"topk_infer_logp": kw["topk_infer_logp"][:, :-1].contiguous()},
        {"tail_infer_prob": kw["tail_infer_prob"][:, None]},
        {"fp32_logits": True},
        {"fp32_logits": 1},
        {"objective": "ce"},
        {"objective": "policy"},
    ]
    for k in (0, 513):
        bad.append(
            {
                "topk_ids": torch.zeros(4, k, device="cuda", dtype=torch.int32),
                "topk_infer_logp": torch.zeros(4, k, device="cuda"),
            }
        )
    for replacement in bad:
        with pytest.raises((ValueError, TypeError)):
            _forward(inp, {**kw, **replacement})
    wider, oversized = make_centered(4, 122, v=2048, k=1025)
    with pytest.raises((ValueError, TypeError)):
        _forward(wider, oversized)
    plain = {
        "objective": "policy",
        "infer_logp": kw["infer_logp"],
        "loss_weights": kw["loss_weights"],
    }
    for cap in (0.99, math.nan, math.inf, -math.inf, True, "2"):
        for options in (kw, plain):
            with pytest.raises((ValueError, TypeError)):
                _forward(inp, dict(options, ratio_cap=cap))


def _invalid_capture(kind):
    inp, kw = make_centered(4, 171)
    ids = kw["topk_ids"]
    if kind == "duplicate":
        ids[1, 31] = ids[1, 0]
    elif kind == "large":
        ids[1, 0] = inp.V
    elif kind == "negative":
        ids[1, 0] = -1
    elif kind == "nan":
        kw["topk_infer_logp"][1, 0] = math.nan
    elif kind == "positive":
        kw["topk_infer_logp"][1, 0] = 0.5
    elif kind == "tail":
        kw["tail_infer_prob"][1] = 1.1
    else:
        raise ValueError(kind)
    _forward(inp, kw, num_valid_rows=4)
    torch.cuda.synchronize()


@pytest.mark.parametrize(
    "kind", ["duplicate", "large", "negative", "nan", "positive", "tail"]
)
def test_capture_assertion_in_subprocess(kind):
    # An asynchronous assertion poisons its CUDA context. It can surface either
    # on a subsequent launch or at synchronize, so isolate each bad input.
    script = (
        "from tests.experimental.test_cake_lm_head_det_train_centered import _invalid_capture\n"
        f"_invalid_capture({kind!r})"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )
    assert proc.returncode != 0, kind
    assert "device-side assert" in proc.stderr, proc.stderr[-1500:]
