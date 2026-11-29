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

Context-parallel (KCP) packed width-4 depthwise causal convolution + SiLU training (SM100 / SM103 / SM107), the
non-deterministic package: thin stable entry points over the experimental backend module
``cake_pplx._backends.cake_causal_conv1d_nondet_train.kcp`` (imported on first use).  The deterministic
KCP package is :mod:`cake_pplx.cake_causal_conv1d_det_train_kcp` (``cake_causal_conv1d_det_kcp``,
``cake_causal_conv1d_det_kcp_multi``, ``CakeCausalConv1dDetKcpRecomputeHandle``); this module never runs it.

Numerical mode (the same rule as every non-deterministic training package): the module name chooses the package,
and no entry point takes a mode keyword.  "torch deterministic mode" is ``torch.use_deterministic_algorithms(True)``,
with or without ``warn_only=True``::

    package                                        torch deterministic mode off   torch deterministic mode on
    the non-deterministic package                  non-deterministic              the forward runs; the backward raises
      (cake_pplx.cake_causal_conv1d_nondet_                                         RuntimeError before any exchange
      train_kcp, this module)                                                       (warn_only=True: a UserWarning, then
                                                                                    it runs); it never falls back
    the deterministic package                      deterministic                  deterministic; no warning
      (cake_pplx.cake_causal_conv1d_det_
      train_kcp)

The backward reads torch's deterministic setting when it runs (the autograd backward included).  Every rank of
``ctx.group`` runs the same entry points (and the same torch deterministic setting) for a call.

Contract: the context of the KDA step (``CakeKDADetKcpContext`` from
``cake_pplx.cake_kda_det_train_kcp.cake_kda_det_train_kcp_build_context``), FP32 taps and no bias, the halo exchanges (one
``all_to_all_single`` per direction, with recompute handles for communication-free checkpoint recomputes),
the recompute-handle rules and the multi-tensor calls are the deterministic KCP package's.  The backward overlaps
the halo exchange: its main program runs before the exchange is waited (no cooperative attribute, no grid barrier)
and adds the FP32 ``dweight`` runs into zeroed accumulators with unordered global reductions; a tail-row program then
writes ``dx`` of the fragments' last rows from the received rows.  Off the keys of the L1o route table (below) the main
program's CTAs claim their tokens at run time, so a kernel resident on another stream slows it about in proportion to
the SMs it holds.  On a key (``kcp_jit.L1O_ROUTE``: a measured device, world size, channel count and token count on
the rank; never with ``dweight_sum="fp32_pair"``; a key of ``kcp_jit.L1O_ROUTE_FORMS`` only in its listed call forms:
single or multi call and the partition layout) the main program is the one-program backward instead: a fixed grid
of one wave with a static share of tokens per CTA, ``kcp_jit.L1O_RESERVE_SMS`` SMs short (B200 3, GB300 10, VR200
none; 1 in the single forms of the VR200 per-form keys at 512 channels, 24576 tokens: ``kcp_jit.L1O_RESERVE_FORMS``).
A kernel on another stream that holds more SMs than that makes the CTAs that do not fit wait for an SM to free
up and run as a second wave, so the backward takes longer; it does not deadlock (no grid barrier, no cooperative
launch).  The tail-row program on a key runs after the one-program backward.  In a multi call that mixes key and
non-key tensors, the non-key tensors' tail-row programs also wait for every main program on the caller's stream (the
same results, less overlap).  The package makes no bit promise
for any output (run to run or against the deterministic KCP entry point).  By default (``dweight_sum="fp32"``) the
rank-local FP32 ``dweight`` partial is summed in plain FP32 words, with no compensated sums; the opt-in
``dweight_sum="fp32_pair"`` sums a tile's accumulator copies as an FP32 (hi, lo) pair.  Its cross-rank reduction
remains the framework's.  The package is chosen by name, so a checkpoint
recompute (``torch.utils.checkpoint``, reentrant or not) runs the same package.

Name map (the deterministic package -> this module): ``cake_causal_conv1d_det_kcp`` ->
:func:`cake_causal_conv1d_nondet_kcp`, ``cake_causal_conv1d_det_kcp_multi`` ->
:func:`cake_causal_conv1d_nondet_kcp_multi`, ``CakeCausalConv1dDetKcpRecomputeHandle`` -> ``CakeCausalConv1dNondetKcpRecomputeHandle``
(any object with an ``entries`` dict serves either package)::

    from cake_pplx.cake_causal_conv1d_nondet_train_kcp import (
        cake_causal_conv1d_nondet_kcp,
        cake_causal_conv1d_nondet_kcp_multi,
    )

    y_local = cake_causal_conv1d_nondet_kcp(x_local, weight, ctx)  # overlapped backward
    q, k, v = cake_causal_conv1d_nondet_kcp_multi((xq, xk, xv), (wq, wk, wv), ctx)

The backward beside a kernel of another stream: off the L1o keys the overlapped backward needs no setting (its CTAs
claim their tokens at run time).  ``bwd_reserve_sms=K`` (SM100 / SM103; ``ValueError`` on SM107) runs the one-program
backward after the halo exchange's wait instead, ``K`` SMs short of its single wave, so a kernel holding up to ``K``
SMs leaves it in one wave.  On a B200 / GB300 key the default call already runs the one-program backward, before the
wait, with ``L1O_RESERVE_SMS`` SMs free (3 / 10); ``K >= 1`` there launches it with ``K`` SMs free instead (a larger
grid while ``K`` is below 3 / 10, the same grid at 3 / 10) and moves it after the exchange's wait, so it adds
headroom only for ``K`` above 3 / 10 and always gives up the overlap with the exchange.  ``dweight_sum="fp32_pair"``
(below) is never routed, so on a key it keeps the program whose CTAs claim their tokens at run time; on SM107 it is
the only such setting::

    y_local = cake_causal_conv1d_nondet_kcp(x_local, weight, ctx, bwd_reserve_sms=1)

Opt-in: the overlapped backward's ``dweight`` copies summed as FP32 (hi, lo) pairs (no ``bwd_reserve_sms``)::

    y_local = cake_causal_conv1d_nondet_kcp(x_local, weight, ctx, dweight_sum="fp32_pair")
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch

from ._cake_pplx_api_causal_conv1d import cake_api


def _given(**keywords: Any) -> dict[str, Any]:
    """The keywords a call gave (not ``None``): forwarded so a call without them reaches the package with its own
    defaults."""

    return {name: value for name, value in keywords.items() if value is not None}


@cake_api
def cake_causal_conv1d_nondet_kcp(
    x_local: torch.Tensor,
    weight: torch.Tensor,
    ctx: Any,
    *,
    recompute_handle: Optional[Any] = None,
    cooperative: Optional[bool] = None,
    bwd_reserve_sms: Optional[int] = None,
    dweight_sum: Optional[str] = None,
) -> torch.Tensor:
    """Autograd-enabled context-parallel packed width-4 depthwise causal convolution + SiLU of this rank's fragments,
    non-deterministic backward.

    The first tokens of a fragment that continues a document read the history rows of the preceding fragment
    (exchanged through the context's halo collective) instead of zeros.  FP32 taps, no bias.  The backward overlaps
    the halo exchange and returns an unordered ``dweight`` partial (no bit promise for any output).  When torch's
    deterministic mode is on as the backward runs, the backward raises a ``RuntimeError`` before any exchange (a
    ``UserWarning``, then it runs, with ``warn_only=True``).

    Parameters
    ----------
    x_local : torch.Tensor
        BF16 ``[S_local, C]`` or ``[1, S_local, C]`` contiguous packed activations of this rank's fragments, in the
        partition's order; ``C`` is a multiple of 8.  16-byte aligned (``ValueError`` otherwise).
    weight : torch.Tensor
        FP32 ``[C, 4]`` contiguous taps, 16-byte aligned (``ValueError`` otherwise).
    ctx : CakeKDADetKcpContext
        From ``cake_pplx.cake_kda_det_train_kcp.cake_kda_det_train_kcp_build_context`` (the same context the KDA step of the rank
        uses).
    recompute_handle : CakeCausalConv1dNondetKcpRecomputeHandle, optional
        Keyword-only, default ``None``.  A handle (any object with an ``entries`` dict) makes the checkpoint
        recompute of this call run without the forward halo exchange, under the rules of
        :func:`cake_pplx.cake_causal_conv1d_det_train_kcp.cake_causal_conv1d_det_kcp` (one handle per call and
        micro-step, created outside the outermost checkpoint region; every rank passes one or none).
    cooperative : bool, optional
        Keyword-only, default ``None``.  The backward launches no cooperative grid: ``None`` and ``False``
        mean the same and ``True`` raises ``ValueError`` (the cooperative form belongs to the deterministic KCP
        package: ``cake_causal_conv1d_det_kcp(..., cooperative=True)``).
    bwd_reserve_sms : int, optional
        Keyword-only, default ``None`` (the package's ``RESERVE_DEFAULT``, 0).  The SMs the one-program backward
        leaves to kernels of other streams: ``K >= 1`` runs that backward after the halo exchange
        instead of the overlapped one and launches its single-wave grid ``K x ctas_per_sm`` CTAs short, so a kernel of another stream that holds up to ``K`` SMs (for example a communication kernel) does
        not push the top CTAs into a second wave; the unloaded backward gives up the work of those ``K`` SMs.
        The forward and the exchanges are the same and ``dweight`` is summed the same way.  Off the keys of the
        L1o route tables (``kcp_jit.L1O_ROUTE``, and ``kcp_jit.L1O_ROUTE_FORMS`` in its listed call forms) the
        default call runs the one-program backward only above the overlapped backward's channel limit (a rank without tokens launches no main program: it joins the exchange
        and zeroes its ``dweight``); with ``K = 0`` (or ``None``) that program launches
        one SM's CTAs short wherever the last channel-tile rank of the full grid holds at least ``ctas_per_sm``
        CTAs, so ``K = 1`` leaves its grid unchanged at those widths (for example ``C`` = 10240, 6144 and 5120 on a
        152-SM GB200 / GB300, ``C`` = 10240, 6144 and 3072 on a 148-SM B200) and launches one SM's CTAs fewer at
        every other width.  On a B200 / GB300 key the default call already runs the one-program backward, before
        the exchange's wait, with ``kcp_jit.L1O_RESERVE_SMS`` SMs free (3 on B200, 10 on GB300); ``K >= 1`` there
        launches it with ``K`` SMs free instead (a larger grid while ``K`` is below that reserve, the same grid at
        it) and after the wait, so it adds headroom only for ``K`` above the reserve and always gives up the
        overlap with the exchange.  Validated by the package when given: a
        ``bool`` or a non-``int`` raises ``TypeError``, a negative value or one not below the device's SM count
        ``ValueError``.  On sm_107a ``K >= 1`` raises ``ValueError``: there the reserved grid costs up to 1.055x the
        shipped grid unloaded (``C`` = 1024, 62585 tokens), above this opt-in's 1.040 limit.  The deterministic
        KCP package's form beside a kernel of another stream is ``cooperative=False``.  Each rank may choose its
        own value (no collective depends on it).
    dweight_sum : str, optional
        Keyword-only, default ``None`` (= ``"fp32"``: one FP32 word per accumulator copy of the rank's
        ``dweight``).  ``"fp32_pair"`` (opt-in): the overlapped backward sums the accumulator copies of a tile's
        ``dweight`` as an FP32 (hi, lo) pair and rounds once (FP32 operations only); the forward, the workspace
        and the exchanges are the same, and the cross-CTA order still varies run to run.  Validated by the package
        when given: a non-``str`` raises ``TypeError``; another ``str``, ``"fp32_pair"`` with
        ``bwd_reserve_sms >= 1``, and (in the backward) ``"fp32_pair"`` beyond the overlapped backward's channel
        limit raise ``ValueError``; it never runs another program.  Each rank may choose its own value.

    Returns
    -------
    torch.Tensor
        BF16 ``y`` of ``x_local``'s shape.  The backward returns BF16 ``dx`` and the rank-local FP32 ``dweight``
        partial.
    """

    from ._backends.cake_causal_conv1d_nondet_train import (  # noqa: PLC0415
        kcp as _kcp,
    )

    return _kcp.cake_causal_conv1d_nondet_kcp(
        x_local,
        weight,
        ctx,
        recompute_handle=recompute_handle,
        **_given(cooperative=cooperative, bwd_reserve_sms=bwd_reserve_sms, dweight_sum=dweight_sum),
    )


@cake_api
def cake_causal_conv1d_nondet_kcp_multi(
    xs: Sequence[torch.Tensor],
    weights: Sequence[torch.Tensor],
    ctx: Any,
    *,
    recompute_handle: Optional[Any] = None,
    cooperative: Optional[bool] = None,
    bwd_reserve_sms: Optional[int] = None,
    dweight_sum: Optional[str] = None,
) -> tuple[torch.Tensor, ...]:
    """Autograd-enabled context-parallel convolutions of several tensors of one layer (for example its q, k and v)
    with one halo exchange per direction, non-deterministic backward.

    Each tensor runs the programs of :func:`cake_causal_conv1d_nondet_kcp`, except on a key of
    ``kcp_jit.L1O_ROUTE_FORMS``, where the call form (single or multi call, partition layout) selects the backward's
    main program: at the VR200 keys of 256 channels, 32768 tokens and of 512 channels, 4096 tokens a contiguous multi
    call of two or more tensors runs the one-program backward and the single call of the same tensor the overlapped
    one; at the world size 2 key of 512 channels, 24576 tokens the contiguous multi call runs the one-program
    backward with no SM free, the contiguous and zigzag single calls run it with one SM free, and single calls in
    other layouts and multi calls of two or more tensors in other layouts (zigzag among them) the overlapped one; at
    the world size 4 key of 512 channels, 24576 tokens the contiguous single call runs
    it with one SM free, and single calls in other layouts and multi calls of two or more tensors the overlapped one
    (a multi call of one tensor takes the single form; ``dx`` is the same); each ``dweight`` is that tensor's own
    unordered FP32 partial.  When one tensor of a call with
    more than one rank is on a key of the L1o route tables, every tensor's tail-row program waits for every main
    program on the caller's stream, the non-key tensors' too (the same results; their tail rows lose the overlap).
    Under torch's deterministic mode the backward alerts like the single call's.

    Parameters
    ----------
    xs : sequence of torch.Tensor
        ``n >= 1`` BF16 ``[S_local, C_i]`` or ``[1, S_local, C_i]`` contiguous packed activations of this rank's
        fragments; each ``C_i`` is a multiple of 8 (they may differ).  Each 16-byte aligned.
    weights : sequence of torch.Tensor
        FP32 ``[C_i, 4]`` contiguous taps, one per tensor, each 16-byte aligned.
    ctx : CakeKDADetKcpContext
        As in :func:`cake_causal_conv1d_nondet_kcp`.  Every rank of the group calls this function once per layer, in
        the same order, with the same tensor count and channel counts.
    recompute_handle : CakeCausalConv1dNondetKcpRecomputeHandle, optional
        One handle for the whole call (its ``"conv"`` entry holds the ``n`` history pools), under the rules of
        :func:`cake_causal_conv1d_nondet_kcp`.
    cooperative : bool, optional
        As in :func:`cake_causal_conv1d_nondet_kcp`.
    bwd_reserve_sms : int, optional
        As in :func:`cake_causal_conv1d_nondet_kcp`, one value for every tensor of the call.
    dweight_sum : str, optional
        As in :func:`cake_causal_conv1d_nondet_kcp`, one value for every tensor of the call.

    Returns
    -------
    tuple of torch.Tensor
        The ``n`` BF16 outputs, each of its input's shape.
    """

    from ._backends.cake_causal_conv1d_nondet_train import (  # noqa: PLC0415
        kcp as _kcp,
    )

    return _kcp.cake_causal_conv1d_nondet_kcp_multi(
        xs,
        weights,
        ctx,
        recompute_handle=recompute_handle,
        **_given(cooperative=cooperative, bwd_reserve_sms=bwd_reserve_sms, dweight_sum=dweight_sum),
    )


# ``CakeCausalConv1dNondetKcpRecomputeHandle`` (the non-deterministic KCP package's recompute handle class) resolves
# on first access, so importing this module imports neither the non-deterministic backend package
# (``cake_pplx._backends.cake_causal_conv1d_nondet_train``) nor a KCP host module (torch.distributed, the KCP
# loader).
def __getattr__(name: str) -> Any:
    if name == "CakeCausalConv1dNondetKcpRecomputeHandle":
        from ._backends.cake_causal_conv1d_nondet_train.kcp import (  # noqa: PLC0415
            CakeCausalConv1dNondetKcpRecomputeHandle,
        )

        return CakeCausalConv1dNondetKcpRecomputeHandle
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"CakeCausalConv1dNondetKcpRecomputeHandle"})


__all__ = [
    "CakeCausalConv1dNondetKcpRecomputeHandle",  # noqa: F822 - resolved by __getattr__
    "cake_causal_conv1d_nondet_kcp",
    "cake_causal_conv1d_nondet_kcp_multi",
]
