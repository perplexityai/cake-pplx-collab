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

Exact fake attention steps for the CPU tests of the context-parallel (KCP) routes
``cake_pplx.cake_fmha_nondet_train_kcp`` and ``cake_pplx.cake_fmha_det_train_kcp``.

The CPU tests run a route's real engine (gathers, piece pipeline, merge, reductions, autograd nodes) on a gloo group
with these two steps in place of the attention calls: :func:`fake_attn_forward` as the caller's ``attn_forward`` and
:func:`fake_attn_backward` as the private test knob ``_kcp_test_knobs["attn_backward"]`` (the single-rank backward's
signature).  Both steps make every value of a split run equal to the value of one unpartitioned call bit for bit, so
any wiring fault of the engine (a wrong key row, a missed or doubled call, a wrong destination, a lost reduction, a
missed wait) changes some output bits.

Encoding (:func:`draw_inputs`).  Each token of a test sequence carries its global position ``p`` and its batch element
``e`` in its query and key rows: channel 0 holds ``p % 128``, channel 1 holds ``p // 128`` and channel 2 holds ``e``,
in every head (BF16 holds these integers exactly).  The other channels and every value row hold random BF16 numbers;
no value is zero.

Forward.  A hard maximum in place of the softmax.  The score of query ``i`` and key ``j`` in head ``h`` is
``256 * (1 + (a_h p_j + b_h p_i + 7 e) mod 4096)`` with ``a_h`` odd, so the scores of one query are distinct over its
keys and any two of them differ by at least 256.  ``lse`` is the largest score over the visible keys (an FP32 integer)
and ``out`` the value row of that key.  The route's FP32 merge is then exact on these partials: ``exp(lse_x - lse)``
is exactly 1 for the partial that holds the maximum and exactly 0 (``exp(-256)`` underflows) for the others, and every
``logaddexp`` returns its larger argument.

Backward.  Sums of signed powers of two, additive over the keys and over the queries.  A position ``p`` owns one
channel ``(h, d)`` of the ``H * D`` channels (``p mod (H * D)``) and one power ``2^(p // (H * D))``; with at most
``8 * H * D`` positions (:func:`max_tokens`) no two positions share a channel and a power, so every signed partial sum
is an integer of magnitude at most 255, exact in BF16.  With the row signs ``g_i`` (from ``dout``, ``out`` and the
parity of ``lse / 256`` of query ``i``) and ``s_j`` (from ``v`` of key ``j``):

* ``dq[i]`` is ``g_i`` times the sum of ``s_j 2^bit(p_j)`` in the channel of ``p_j`` over the visible keys ``j``;
* ``dk[j]`` is ``t_j`` times the sum of ``g_i 2^bit(p_i)`` in the channel of ``p_i`` over the queries ``i`` that see
  ``j``, with ``t_j`` the sign of channel 3 of ``k`` of key ``j`` in each head;
* ``dv[j]`` is the same with the signs of channel 1, the channels shifted by ``D / 2 + 1`` and ``t_j`` from channel 2
  of ``v``.

So each split part is exact, its FP32 sums in the engine are exact, and the final roundings round the same integers.
The backward also reads ``out`` and ``lse`` (the merged ones the engine passes), so a wrong row of them changes signs.
The key-row signs ``t_j`` make the ``dk`` / ``dv`` rows of one call differ even where the call's queries see every
key, so a row or a block of the reduction at a wrong place (a wrong destination rank, a permuted row) changes signs.

Both steps check the operand contract of the single-rank package (BF16 operands, ``lse`` FP32 ``[1, H, Sq]``, query and
key lengths positive multiples of 128, causal only on squares) and record each call in :data:`CALLS`.

Head split (``split="heads"``).  The heads of a call are numbered from 0 inside the call (the scores' ``a_h``, ``b_h``
and the backward's channels), so a call that holds a group of ``H / groups`` heads equals :func:`reference` on that
group alone; :func:`reference_heads` is that run per contiguous group, the groups put back side by side.  A head at a
wrong place gets another group's value rows, hash and channels, so its bits change; a call of ``Hg`` heads encodes at
most ``8 * Hg * D`` positions.
"""

from __future__ import annotations

import torch

#: positions are stored as ``(p % 128, p // 128)``: both halves are integers BF16 holds exactly
POSITION_RADIX = 128
#: the least gap between two scores of one query: ``exp(-256)`` is 0 in FP32
SCORE_STEP = 256
#: the hash modulus of the scores; scores stay below ``2^24`` (exact in FP32)
HASH_MODULUS = 4096
#: the powers ``2^0 .. 2^7`` of the backward codes: a signed sum of distinct ones is an integer of at most 255
CODE_BITS = 8
#: the fmha row block: query and key lengths are positive multiples of it
BLOCK = 128
#: every call of the fake steps in this process: ``(step, Sq, Skv, causal, softmax_scale, dkv_fp32)`` (``dkv_fp32``
#: False for the forward)
CALLS: list[tuple[str, int, int, bool, float, bool]] = []


def max_tokens(heads: int, head_dim: int) -> int:
    """The most positions the fake steps encode exactly for ``heads`` heads of ``head_dim`` channels."""
    return min(HASH_MODULUS, CODE_BITS * heads * head_dim)


def positions(x: torch.Tensor) -> torch.Tensor:
    """int64 ``[S]``: the global positions of the rows of ``x`` ``[1, S, H, D]`` (every head must agree)."""
    lo = x[0, :, :, 0].double()
    hi = x[0, :, :, 1].double()
    p = (hi * POSITION_RADIX + lo).long()
    if p.numel() and not bool((p == p[:, :1]).all()):
        raise ValueError("fake attention: the heads of a row disagree on its position")
    return p[:, 0]


def element(x: torch.Tensor) -> int:
    """The batch element of the rows of ``x`` ``[1, S, H, D]`` (every row must agree)."""
    e = x[0, :, :, 2].double()
    first = e.flatten()[0]
    if not bool((e == first).all()):
        raise ValueError("fake attention: rows of different batch elements in one call")
    return int(first)


def _sign(x: torch.Tensor) -> torch.Tensor:
    """FP64 -1 where ``x < 0``, else +1 (a zero counts as positive)."""
    return 1.0 - 2.0 * (x < 0).double()


def _check(step: str, tensors: dict[str, torch.Tensor], causal: bool) -> tuple[int, int, int, int]:
    q, k, v = tensors["q"], tensors["k"], tensors["v"]
    for name, t in tensors.items():
        want = torch.float32 if name == "lse" else torch.bfloat16
        if t.dtype != want:
            raise ValueError(f"fake attention {step}: {name} must be {want}, got {t.dtype}")
    if q.dim() != 4 or q.shape[0] != 1:
        raise ValueError(f"fake attention {step}: q must be [1, Sq, H, D], got {tuple(q.shape)}")
    _, sq, heads, head_dim = (int(n) for n in q.shape)
    skv = int(k.shape[1])
    if tuple(k.shape) != (1, skv, heads, head_dim) or tuple(v.shape) != tuple(k.shape):
        raise ValueError(f"fake attention {step}: k, v must be [1, Skv, H, D], got {tuple(k.shape)}, {tuple(v.shape)}")
    for name, length in (("Sq", sq), ("Skv", skv)):
        if length < BLOCK or length % BLOCK:
            raise ValueError(f"fake attention {step}: {name} must be a positive multiple of {BLOCK}, got {length}")
    if causal and sq != skv:
        raise ValueError(f"fake attention {step}: causal calls are squares, got Sq = {sq}, Skv = {skv}")
    if step == "backward":
        for name in ("out", "dout"):
            if tuple(tensors[name].shape) != tuple(q.shape):
                raise ValueError(
                    f"fake attention backward: {name} must have q's shape, got {tuple(tensors[name].shape)}"
                )
        if tuple(tensors["lse"].shape) != (1, heads, sq):
            raise ValueError(f"fake attention backward: lse must be [1, H, Sq], got {tuple(tensors['lse'].shape)}")
        for name, t in tensors.items():
            if not t.is_contiguous():
                raise ValueError(f"fake attention backward: {name} must be contiguous")
    if element(q) != element(k):
        raise ValueError(f"fake attention {step}: q and k of different batch elements")
    return sq, skv, heads, head_dim


def fake_attn_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool, softmax_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact hard-maximum forward (module docstring): ``(out BF16 [1, Sq, H, D], lse FP32 [1, H, Sq])``."""
    sq, skv, heads, head_dim = _check("forward", {"q": q, "k": k, "v": v}, causal)
    CALLS.append(("forward", sq, skv, bool(causal), float(softmax_scale), False))
    device = q.device
    pq, pk, e = positions(q), positions(k), element(k)
    hs = torch.arange(heads, device=device)
    a = (37 * (2 * hs + 1)) % HASH_MODULUS  # odd: a_h p is a bijection modulo 4096
    b = 5 * hs + 3
    keys = torch.arange(skv, device=device)
    lse = torch.empty(heads, sq, dtype=torch.float32, device=device)
    out = torch.empty(sq, heads, head_dim, dtype=torch.bfloat16, device=device)
    rows = v[0]
    for i0 in range(0, sq, 256):
        i1 = min(sq, i0 + 256)
        code = a[:, None, None] * pk[None, None, :] + b[:, None, None] * pq[None, i0:i1, None] + 7 * e
        score = SCORE_STEP * (1 + code % HASH_MODULUS)  # [H, n, Skv]
        if causal:
            hidden = keys[None, :] > torch.arange(i0, i1, device=device)[:, None]
            score = score.masked_fill(hidden[None], -1)
        best, index = score.max(dim=2)
        lse[:, i0:i1] = best.float()
        out[i0:i1] = rows[index.T, hs[None, :]]
    return out.unsqueeze(0), lse.unsqueeze(0)


def _codes(p: torch.Tensor, heads: int, head_dim: int, shift: int, signs: torch.Tensor | None) -> torch.Tensor:
    """FP64 ``[S, H, D]``: ``2^bit(p)`` in the channel of each position (shifted by ``shift``), times the sign of the
    row in the channel's head (``signs`` ``[S, H]``) when given."""
    hd = heads * head_dim
    chan = (p + shift) % hd
    bit = p // hd
    if p.numel() and int(bit.max()) >= CODE_BITS:
        raise ValueError(f"fake attention: position {int(p.max())} needs more than {CODE_BITS} * H * D positions")
    value = torch.pow(2.0, bit.double())
    if signs is not None:
        value = value * signs[torch.arange(p.numel(), device=p.device), chan // head_dim]
    code = torch.zeros(p.numel(), hd, dtype=torch.float64, device=p.device)
    code[torch.arange(p.numel(), device=p.device), chan] = value
    return code.view(p.numel(), heads, head_dim)


def _suffix_sum(x: torch.Tensor) -> torch.Tensor:
    return torch.flip(torch.cumsum(torch.flip(x, [0]), 0), [0])


def backward64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    *,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The fake backward's exact FP64 ``(dq [Sq, H, D], dk [Skv, H, D], dv [Skv, H, D])`` (module docstring)."""
    sq, skv = q.shape[1], k.shape[1]
    heads, head_dim = q.shape[2], q.shape[3]
    pq, pk = positions(q), positions(k)
    parity = (lse[0].T.double() / SCORE_STEP).floor().long() % 2  # [Sq, H]
    g = _sign(dout[0, :, :, 0]) * _sign(out[0, :, :, 0]) * (1.0 - 2.0 * parity.double())
    g2 = _sign(dout[0, :, :, 1]) * _sign(out[0, :, :, 1])
    key_code = _codes(pk, heads, head_dim, 0, _sign(v[0, :, :, 0]))
    query_code = _codes(pq, heads, head_dim, 0, None) * g[:, :, None]
    query_code2 = _codes(pq, heads, head_dim, head_dim // 2 + 1, None) * g2[:, :, None]
    # per key row and head: the signs of channel 3 of k and channel 2 of v, so that the rows of one call (which see the
    # same queries) still differ, and a row or block at a wrong place changes signs
    t_k = _sign(k[0, :, :, 3])[:, :, None]
    t_v = _sign(v[0, :, :, 2])[:, :, None]
    if causal:  # top-left on a square: query i sees the keys 0 .. i
        dq = torch.cumsum(key_code, 0) * g[:, :, None]
        dk = _suffix_sum(query_code) * t_k
        dv = _suffix_sum(query_code2) * t_v
    else:
        dq = key_code.sum(0, keepdim=True).expand(sq, heads, head_dim) * g[:, :, None]
        dk = query_code.sum(0, keepdim=True).expand(skv, heads, head_dim) * t_k
        dv = query_code2.sum(0, keepdim=True).expand(skv, heads, head_dim) * t_v
    found = []
    for x in (dq, dk, dv):
        if x.numel() and float(x.abs().max()) > 2**CODE_BITS:
            raise ValueError("fake attention: a code sum left the range BF16 holds exactly")
        found.append(x + 0.0)  # no negative zero: -0.0 + 0.0 is +0.0
    return found[0], found[1], found[2]


def fake_attn_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    *,
    softmax_scale: float,
    causal: bool,
    dkv_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The exact backward (module docstring) with the single-rank backward's signature: BF16 ``(dq, dk, dv)``, or
    with ``dkv_fp32=True`` (causal only, as the single-rank package) BF16 ``dq`` and FP32 ``dk`` and ``dv``."""
    tensors = {"q": q, "k": k, "v": v, "out": out, "lse": lse, "dout": dout}
    sq, skv, _, _ = _check("backward", tensors, causal)
    if dkv_fp32 and not causal:
        raise ValueError("fake backward: dkv_fp32 needs causal=True")
    CALLS.append(("backward", sq, skv, bool(causal), float(softmax_scale), bool(dkv_fp32)))
    dq, dk, dv = backward64(q, k, v, out, lse, dout, causal=causal)
    dkv = torch.float32 if dkv_fp32 else torch.bfloat16
    return tuple(x.to(t).unsqueeze(0).contiguous() for x, t in ((dq, torch.bfloat16), (dk, dkv), (dv, dkv)))


def draw_inputs(
    batch: int, tokens: int, heads: int, head_dim: int, seed: int, kv_dtype: torch.dtype = torch.bfloat16
) -> dict[str, torch.Tensor]:
    """The global ``q``, ``k``, ``v``, ``dout`` ``[B, S, H, D]`` of one test sequence in position order, on the host:
    random BF16 numbers, the positions and elements encoded in ``q`` and ``k`` (module docstring), ``v`` without
    zeros; ``k`` and ``v`` in ``kv_dtype`` (BF16 values)."""
    if tokens > max_tokens(heads, head_dim):
        raise ValueError(f"{tokens} positions need more than {CODE_BITS} * H * D = {CODE_BITS * heads * head_dim}")
    generator = torch.Generator().manual_seed(seed)

    def payload() -> torch.Tensor:
        return torch.randn(batch, tokens, heads, head_dim, generator=generator).bfloat16()

    p = torch.arange(tokens)
    q, k = payload(), payload()
    for x in (q, k):
        x[:, :, :, 0] = (p % POSITION_RADIX)[None, :, None].to(torch.bfloat16)
        x[:, :, :, 1] = (p // POSITION_RADIX)[None, :, None].to(torch.bfloat16)
        x[:, :, :, 2] = torch.arange(batch)[:, None, None].to(torch.bfloat16)
    v = payload()
    v[v == 0] = 1.0
    dout = payload()
    return {"q": q, "k": k.to(kv_dtype), "v": v.to(kv_dtype), "dout": dout}


def reference(
    inputs: dict[str, torch.Tensor], *, causal: bool, softmax_scale: float, dout: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """One unpartitioned call of the fake steps per batch element over the whole sequence: ``out`` BF16
    ``[B, S, H, D]``, ``lse`` FP32 ``[B, H, S]`` and the exact FP64 ``dq``, ``dk``, ``dv`` ``[B, S, H, D]``
    (``dout``: in place of ``inputs["dout"]``)."""
    dout = inputs["dout"] if dout is None else dout
    found: dict[str, list[torch.Tensor]] = {name: [] for name in ("out", "lse", "dq", "dk", "dv")}
    for e in range(inputs["q"].shape[0]):
        q, k, v = (inputs[n][e : e + 1].to(torch.bfloat16) for n in ("q", "k", "v"))
        out, lse = fake_attn_forward(q, k, v, causal=causal, softmax_scale=softmax_scale)
        dq, dk, dv = backward64(q, k, v, out, lse, dout[e : e + 1], causal=causal)
        for name, value in (("out", out[0]), ("lse", lse[0]), ("dq", dq), ("dk", dk), ("dv", dv)):
            found[name].append(value)
    return {name: torch.stack(values) for name, values in found.items()}


def reference_heads(
    inputs: dict[str, torch.Tensor],
    groups: int,
    *,
    causal: bool,
    softmax_scale: float,
    dout: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """The head split's unpartitioned run: :func:`reference` on each of ``groups`` contiguous groups of ``H / groups``
    heads (one call per group and batch element over the whole sequence, its heads numbered from 0 as the route's
    calls see them), the groups concatenated along the heads: ``out``, ``dq``, ``dk``, ``dv`` ``[B, S, H, D]`` and
    ``lse`` ``[B, H, S]`` (``dout``: in place of ``inputs["dout"]``).  ``groups=1`` is :func:`reference`."""
    dout = inputs["dout"] if dout is None else dout
    heads = int(inputs["q"].shape[2])
    if groups < 1 or heads % groups:
        raise ValueError(f"{heads} heads do not split into {groups} groups")
    width = heads // groups
    parts = []
    for g in range(groups):
        cols = slice(g * width, (g + 1) * width)
        group = {name: x[:, :, cols].contiguous() for name, x in inputs.items()}
        parts.append(
            reference(group, causal=causal, softmax_scale=softmax_scale, dout=dout[:, :, cols].contiguous())
        )
    return {name: torch.cat([part[name] for part in parts], dim=1 if name == "lse" else 2) for name in parts[0]}


def reference_chain(
    first: dict[str, torch.Tensor],
    second: dict[str, torch.Tensor],
    *,
    causal: bool,
    softmax_scale: float,
    groups: int = 1,
) -> dict[str, torch.Tensor]:
    """Two chained layers as the engine test builds them: layer 2 takes ``q2 + (out1 - out1.detach())`` and
    ``k2 + (out1 - out1.detach())`` (the values of ``q2`` and ``k2``), so ``out1``'s gradient is the BF16 sum of
    layer 2's ``dq`` and ``dk``.  Returns ``out1``, ``out2`` and the six gradients (``dq1`` .. ``dv2``, FP64);
    ``groups``: the head split's calls per batch element (:func:`reference_heads`)."""
    two = reference_heads(second, groups, causal=causal, softmax_scale=softmax_scale)
    dout1 = two["dq"].to(torch.bfloat16) + two["dk"].to(torch.bfloat16)
    one = reference_heads(first, groups, causal=causal, softmax_scale=softmax_scale, dout=dout1)
    found = {"out1": one["out"], "out2": two["out"]}
    for layer, ref in (("1", one), ("2", two)):
        for name in ("dq", "dk", "dv"):
            found[name + layer] = ref[name]
    return found


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """``a`` and ``b`` have the same dtype, shape and bytes (``-0.0`` differs from ``0.0``)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    view = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.equal(a.contiguous().view(view), b.contiguous().view(view))


__all__ = [
    "CALLS",
    "draw_inputs",
    "fake_attn_backward",
    "fake_attn_forward",
    "max_tokens",
    "positions",
    "reference",
    "reference_chain",
    "reference_heads",
    "same_bits",
]
