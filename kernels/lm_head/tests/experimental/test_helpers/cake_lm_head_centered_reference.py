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

Closed-form score centering on the same inputs in float64 or naive BF16.

The logged loss contains probability-dependent coefficients. Its autograd
gradient would differentiate those coefficients and is not the requested dZ.
"""

import math

import torch

from tests.experimental.test_helpers.cake_lm_head_judge import judge_inputs


def make_centered(
    rows, seed, *, k=32, h=512, v=1024, cap=2.0, form="masked", one_hot=False
):
    """Cycle through all four (some IDs above cap, tail above cap) cases.

    Use a margin of at least 0.15 in log space for every nonempty group.
    The sampled-token ratio varies independently of the capture, including
    above-cap samples with a nonzero correction. Shuffle the captured IDs.
    """
    inp = judge_inputs(rows, seed, H=h, V=v, device="cuda", ignore_frac=0.0)
    if one_hot:
        # Each projected logit is then an exact BF16 value, and dW[:, t]
        # exposes row t's gradient independently of every other row.
        assert rows <= h
        inp.X.copy_(torch.eye(rows, h, device="cuda"))
        inp.W.mul_(2 * math.sqrt(h))
    else:
        inp.X.mul_(4)
    logp = (inp.X.double() @ inp.W.double().T).log_softmax(-1)
    gen = torch.Generator().manual_seed(seed + 17)
    order = torch.rand(rows, k, generator=gen).argsort(-1).cuda()
    top = logp.topk(min(k + 1, v), dim=1).indices
    ids = top[:, :k].gather(1, order)
    inp.labels[::2] = ids[::2, 0]
    inp.labels[1::2] = top[1::2, -1]
    t = torch.arange(rows, device="cuda")
    above = torch.where(t % 3 == 0, 0.4, -0.4)
    infer = logp.gather(1, inp.labels[:, None]).squeeze(1) - math.log(cap) - above
    weights = torch.randn(rows, generator=gen).cuda()
    weights[2::7] = 0.0
    inp.labels[5::11] = -100

    removed = (t[:, None] % 4 >= 2) & (torch.arange(k, device="cuda") % 2 == 0)
    logq = logp.gather(1, ids) - math.log(cap) - torch.where(removed, 0.4, -0.15)
    outside = torch.ones_like(logp, dtype=torch.bool).scatter_(1, ids, False)
    tail = (logp.exp() * outside).sum(1)
    qtail = tail / cap * torch.where(t % 2 == 1, -0.4, 0.15).exp()
    return inp, {
        "objective": "policy_centered",
        "ratio_cap": cap,
        "ratio_weight": form,
        "infer_logp": infer.float(),
        "loss_weights": weights,
        "topk_ids": ids.int(),
        "topk_infer_logp": logq.float(),
        "tail_infer_prob": qtail.float(),
    }


def reference(inp, kw, dtype=torch.float64, *, mutation=None, scale=1.0):
    """Compute the prescribed dZ directly, optionally substituting one wrong formula."""
    x, w = inp.X.to(dtype), inp.W.to(dtype)
    z = x @ w.T
    logp = z - z.logsumexp(1, keepdim=True)
    p = logp.exp()
    y = inp.labels.clamp_min(0)[:, None]
    selected = logp.gather(1, y).squeeze(1)
    weight = torch.where(inp.valid, kw["loss_weights"].to(dtype), 0.0)
    cap = kw["ratio_cap"]
    truncated = (kw["ratio_weight"] == "truncated") != (mutation == "other_weight_form")
    lr = selected - kw["infer_logp"].to(dtype)
    sampled = -weight * lr.clamp_max(math.log(cap)).exp()
    d = sampled
    if not truncated or mutation == "zero_gradient_above_cap":
        d = torch.where(lr > math.log(cap), 0.0, d)
    onehot = torch.zeros_like(p).scatter_(1, y, 1.0)
    dz = d[:, None] * (onehot - p)

    ids = kw["topk_ids"].long()
    logq = kw["topk_infer_logp"].to(dtype)
    qtail = kw["tail_infer_prob"].to(dtype)
    if mutation == "ids_misaligned":
        ids = ids.roll(1, dims=1)
    if mutation == "capture_renormalized":
        logq = logq.log_softmax(1)
        qtail = torch.zeros_like(qtail)
    lp = logp.gather(1, ids)
    pk = lp.exp()
    removed = torch.where(
        lp - logq > math.log(cap), pk - cap * logq.exp() if truncated else pk, 0.0
    )
    tail = p.scatter(1, ids, 0.0).sum(1)
    over = tail > cap * qtail
    if mutation == "tail_never_removed":
        over = torch.zeros_like(over)
    phi = over.to(dtype)
    if truncated:
        phi = torch.where(over, 1 - cap * qtail / torch.where(over, tail, 1.0), 0.0)
    mass = removed.sum(1) + phi * tail
    loss = sampled + weight * ((phi[:, None] * pk - removed) * lp).sum(1)

    # Replace the tail formula at captured columns before adding the two terms.
    correction = p * (mass - phi)[:, None]
    correction.scatter_(1, ids, pk * mass[:, None] - removed)
    if mutation == "skip_rows_above_cap":
        correction[lr > math.log(cap)] = 0
    if mutation == "no_centering":
        loss = sampled
    else:
        dz = dz + weight[:, None] * correction
    if mutation == "label_outside_ids_dropped":
        dz[~(ids == y).any(1)] = 0
    return {
        "loss": loss.sum(),
        "logp": torch.where(inp.valid, selected, 0.0),
        "dX": (dz @ w) * scale,
        "dW": (dz.T @ x) * scale,
    }
