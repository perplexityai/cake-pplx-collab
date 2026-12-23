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

FP32 projection output in the deterministic policy loss, including the cap decision.
"""

import math

import pytest
import torch

from cake_pplx._backends.cake_lm_head_det_train import (
    cake_backend,
    cake_backend_opt_in,
    cake_policy,
)
from cake_pplx.cake_lm_head_det_train import cake_lm_head_det_train_loss
from tests.experimental.test_helpers.cake_lm_head_loss_reference import (
    make_inputs,
    reference_fp64,
    rel_l2,
)


@pytest.fixture(scope="module", autouse=True)
def _require_cuda():
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability()
        not in cake_backend.SUPPORTED_COMPUTE_CAPABILITIES
    ):
        pytest.skip("requires SM100, SM103 or SM107")


def _run(api, X, W, labels, infer_logp, weights, *, scale=1.0, **options):
    kw = dict(
        objective="policy",
        infer_logp=infer_logp,
        loss_weights=weights,
        return_logp=True,
        **options,
    )
    grad = X.new_tensor(scale, dtype=torch.float32)
    if api == "fused":
        x, w = X.detach().requires_grad_(), W.detach().requires_grad_()
        loss, logp = cake_lm_head_det_train_loss(x, w, labels, **kw)
        dx, dw = torch.autograd.grad(loss, (x, w), grad)
        assert dw.dtype == torch.bfloat16
    else:
        module = cake_backend_opt_in
        if api == "fast":
            kw.update(memory_mode="fast", num_valid_rows=int((labels >= 0).sum()))
        result = module.forward_loss(
            X, W, labels, grad_weight_dtype=torch.float32, **kw
        )
        loss, logp = result.loss, result.logp
        if api == "explicit":
            dx, dw = module.backward_loss(
                result.dx_acc,
                result.dw_acc,
                grad,
                grad_weight_dtype=torch.float32,
                row_index=result.row_index,
                num_rows=result.num_rows,
                row_valid=result.row_valid,
                dz_last=result.dz_last,
                x_last=result.x_last,
                x_src=result.x_src,
                x_idx=result.x_idx,
                dw_fold=result.dw_fold,
                gemm_tuning=result.gemm_tuning,
            )
        else:
            dx, dw = result.backward(grad, grad_weight_dtype=torch.float32)
        assert dw.dtype == torch.float32
    assert loss.dtype == logp.dtype == torch.float32
    assert loss.ndim == 0 and logp.shape == labels.shape
    assert dx.dtype == torch.bfloat16 and dx.shape == X.shape and dw.shape == W.shape
    return {"loss": loss.detach(), "logp": logp.detach(), "dX": dx, "dW": dw}


def _same_bits(actual, expected):
    for name, a in actual.items():
        b = expected[name]
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        ), name


@pytest.mark.parametrize("api", ["fused", "explicit"])
def test_projection_rounding_changes_cap_decision(api):
    """The first dot product is exactly 16.03125. Rounding it to 16 ties the runner-up."""
    X = torch.zeros((1, 5120), device="cuda", dtype=torch.bfloat16)
    W = X.new_zeros((129280, 5120))
    X[0, 0], X[0, 1] = 16, 1
    W[:2, 0], W[0, 1] = 1, 1 / 32
    labels = torch.zeros(1, device="cuda", dtype=torch.int64)
    infer = torch.tensor([-1.385], device="cuda")
    inputs = X, W, labels, infer, torch.ones_like(infer)
    default = _run(api, *inputs)
    precise = _run(api, *inputs, fp32_logits=True)
    for result, z0 in ((default, 16.0), (precise, 16.03125)):
        # FP64 normalization accounts for all the remaining zero logits.
        expected = z0 - math.log(math.exp(z0) + math.exp(16) + W.size(0) - 2)
        assert result["logp"].item() == pytest.approx(expected, abs=5e-6)
    assert (default["logp"] - infer).exp().item() == pytest.approx(1.982988, abs=2e-5)
    assert default["loss"].item() == pytest.approx(-1.982988, abs=2e-5)
    # X[0, 1] = 1, so this weight gradient exposes the label's dZ directly.
    assert default["dW"][0, 1].item() == pytest.approx(-0.998654, abs=0.002)
    assert default["dX"][0, 1] != 0
    assert (precise["logp"] - infer).exp().item() == pytest.approx(2.014197, abs=2e-5)
    assert precise["loss"].item() == -2.0
    assert torch.count_nonzero(precise["dX"]) == 0
    assert torch.count_nonzero(precise["dW"]) == 0


def test_uncapped_gradient_uses_unrounded_nonlabel_logits():
    """The cap is inactive, so dW exposes both the FP32 label residual and the other probabilities."""
    X = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
    X[0, 0], X[0, 1] = 16, 1
    W = X.new_zeros((1024, 512))
    W[:3, 0], W[1, 1] = 1, 1 / 32
    labels = torch.zeros(1, device="cuda", dtype=torch.int64)
    infer = torch.tensor([-1.5], device="cuda")
    result = _run(
        "explicit", X, W, labels, infer, torch.ones_like(infer), fp32_logits=True
    )
    logp = (X.double() @ W.double().T)[0].log_softmax(0)
    ratio = (logp[0] - infer.double()).exp()
    assert ratio < 2
    dz = ratio * logp.exp()
    dz[0] -= ratio[0]
    # Only the label is corrected after the BF16 cast. The other two high-probability
    # tokens would have identical dW values if the projection were rounded for dZ.
    assert result["dW"][0, 1].item() == pytest.approx(dz[0].item(), abs=5e-6)
    assert torch.equal(result["dW"][1:3, 1], dz[1:3].bfloat16().float())
    assert result["dW"][1, 1] != result["dW"][2, 1]
    assert result["dX"][0, 1] == dz[1].bfloat16() / 32


def test_packed_fp32_label_lanes_and_residual():
    """Place the label in every lane at the start, across a tile edge and at V-1."""
    labels = torch.tensor(
        [*range(8), *range(2040, 2056), *range(2296, 2304), -100], device="cuda"
    )
    tokens = labels[:-1]
    rows = len(labels)
    X = torch.eye(rows, 512, dtype=torch.bfloat16, device="cuda")
    W = X.new_zeros((2304, 512))
    W[:, :rows] = -128
    W[tokens, :rows] = 0
    W[tokens, rows] = 1  # dX[:, rows] sums the 32 active dZ columns.
    weights = torch.full((rows,), 1.003, device="cuda")
    weights[1::2].neg_()
    result = _run(
        "explicit",
        X,
        W,
        labels,
        torch.full_like(weights, -math.log(32)),
        weights,
        fp32_logits=True,
        compact_rows=False,  # The packed store must zero the ignored row itself.
        chunk_size=17,
    )

    # The identity input exposes each row of dZ in one column of dW.
    # At ratio 1, nonlabels round to +/-1/32. Only the label keeps all bits.
    w = weights[:-1]
    expected = torch.zeros_like(result["dW"])
    expected[tokens, : len(tokens)] = w.sign() / 32
    expected[tokens, torch.arange(len(tokens), device="cuda")] = -w * (31 / 32)
    torch.testing.assert_close(result["dW"], expected, rtol=0, atol=5e-6)
    # Cancellation makes a missing or misindexed label residual visible in BF16.
    torch.testing.assert_close(
        result["dX"][:-1, rows].float(), (w.sign() - w) * (31 / 32), rtol=0, atol=2e-5
    )
    assert torch.count_nonzero(result["dX"][-1]) == 0
    assert result["logp"][-1] == 0


@pytest.mark.parametrize("compact", [True, False])
def test_zero_weight_logp_keeps_projection_precision(compact):
    """Zero-weight rows still expose the FP32 logp, even if every gradient is zero."""
    X = torch.zeros((3, 512), device="cuda", dtype=torch.bfloat16)
    X[:, 0], X[:, 1] = 16, 1
    W = X.new_zeros((1024, 512))
    W[:2, 0], W[0, 1] = 1, 1 / 32
    labels = torch.tensor([0, -100, 1], device="cuda")
    weights = torch.tensor([0.0, 1.0, -0.0], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = _run(
            "explicit",
            X,
            W,
            labels,
            torch.full_like(weights, -0.75),
            weights,
            fp32_logits=True,
            compact_rows=compact,
        )
    expected = (X.double() @ W.double().T).log_softmax(-1)
    assert out["logp"][1] == 0
    torch.testing.assert_close(
        out["logp"][::2].double(), expected[0, :2], rtol=0, atol=5e-6
    )
    assert out["loss"] == 0
    assert torch.count_nonzero(out["dX"]) == torch.count_nonzero(out["dW"]) == 0


@pytest.mark.parametrize("api", ["fused", "fast"])
def test_exact_cap_is_live(api):
    """Only two logits have nonzero FP32 exponentials. Subtracting -2 ln(2) from -ln(2) is exact."""
    X = torch.zeros((5, 512), device="cuda", dtype=torch.bfloat16)
    X[:, :2] = 1
    W = X.new_zeros((1024, 512))
    W[0, 0], W[0, 1] = 1, -1
    W[1, 0], W[1, 1] = -1, 1
    W[2:, 0] = -128
    labels = torch.tensor([0, 0, 0, 0, -100], device="cuda")
    weights = torch.tensor([1.0, -0.25, 0.0, 0.5, 8.0], device="cuda")
    ln2 = weights.new_tensor(math.log(2))
    infer = (-2 * ln2).expand(5).clone()
    infer[3] = torch.nextafter(infer[3], infer.new_tensor(-math.inf))
    result = _run(api, X, W, labels, infer, weights, fp32_logits=True)
    delta = result["logp"] - infer
    assert torch.all(delta[:3] == ln2)
    assert delta[3] > ln2
    assert result["logp"][4] == 0
    assert result["loss"] == -2.5
    # The zero-weight, just-over-cap and ignored rows add nothing to either gradient.
    dx = torch.zeros_like(X)
    dx[0, :2], dx[1, :2] = X.new_tensor([-2, 2]), X.new_tensor([0.5, -0.5])
    dw = torch.zeros_like(result["dW"])
    dw[0, :2], dw[1, :2] = -0.75, 0.75
    assert torch.equal(result["dX"], dx)
    assert torch.equal(result["dW"], dw)


@pytest.mark.parametrize(
    "api,chunk_size,rows,vocab",
    [
        (api, chunk, 615, 8192)
        for chunk in (1024, 256)
        for api in ("fused", "explicit", "fast")
    ]
    # The full head has 257 valid rows and a one-row final projection.
    + [("explicit", 256, 286, 129280)],
)
def test_fp32_logits_vs_fp64(
    api, chunk_size, rows, vocab, monkeypatch, record_property
):
    """Compare end to end with FP64, and isolate normalization on each FP32 projection."""
    inp = make_inputs(
        rows,
        H=5120,
        V=vocab,
        objective="policy",
        seed=474,
        device="cuda",
        ignore_frac=0.1,
    )
    inputs = inp.X, inp.W, inp.labels, inp.infer_logp, inp.loss_weights
    options = {"chunk_size": chunk_size, "scale": -0.625, "compact_rows": True}
    ref = reference_fp64(inp, scale=options["scale"])
    baseline = _run(api, *inputs, **options)
    _same_bits(_run(api, *inputs, fp32_logits=False, **options), baseline)

    # The FP32 accumulation order can change with the GEMM shape. Measure the
    # row error on those exact logits separately from projection rounding.
    project = cake_policy.project
    labels = inp.labels[inp.valid].split(chunk_size)
    projected_logp = []

    def observe(x, w):
        z = project(x, w)
        y = labels[len(projected_logp)]
        assert x.dtype == w.dtype == torch.bfloat16
        assert z.dtype == torch.float32 and z.shape == (len(y), vocab)
        lp = z.detach().double().log_softmax(-1).gather(1, y[:, None])
        projected_logp.append(lp.squeeze(1))
        return z

    with monkeypatch.context() as patch:
        patch.setattr(cake_policy, "project", observe)
        actual = _run(api, *inputs, fp32_logits=True, **options)
    assert len(projected_logp) == len(labels)
    _same_bits(_run(api, *inputs, fp32_logits=True, **options), actual)
    assert torch.count_nonzero(actual["dX"][~inp.valid]) == 0
    assert torch.count_nonzero(actual["logp"][~inp.valid]) == 0
    for name, value in actual.items():
        error = rel_l2(value, ref[name])
        default_error = rel_l2(baseline[name], ref[name])
        record_property(f"{name}_rel_l2_fp32", error)
        record_property(f"{name}_rel_l2_bf16", default_error)
        assert error <= default_error, (name, error, default_error)
    observed = actual["logp"][inp.valid].double()
    expected = torch.cat(projected_logp)
    oracle = ref["logp"][inp.valid]
    record_property("projection_logp_max_abs", (expected - oracle).abs().max().item())
    record_property("normalization_max_abs", (observed - expected).abs().max().item())
    record_property("logp_max_abs", (observed - oracle).abs().max().item())
    torch.testing.assert_close(observed, expected, rtol=0, atol=5e-6)
