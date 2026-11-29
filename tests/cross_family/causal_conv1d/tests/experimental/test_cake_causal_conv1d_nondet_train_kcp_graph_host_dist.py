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

The trimmed host path's state and CUDA Graph captures (from 0.2.27): the host-cache entry of a call is cached only
when built outside a capture.  Its all ``-1`` device tables (the overlapped backward's ``no_tail`` of
``kcp._dyn_host`` / ``kcp._l1o_host``, the overlapped forward's ``no_hist``, named by ``kcp._fwd_host`` with the
entry) are rows of the device's ``kcp._NO_TAIL`` buffers, which live as long as the process and are filled before any
call names them (``kcp._no_rows``); only a call inside a capture that finds no buffer large enough makes its own
table, filled by a node of that graph.  In the package's own capture (``kcp._graph_run``) a call whose entry is
missing raises ``kcp._HostCacheMiss`` before any exchange, so the capture is dropped and the call runs eagerly; in a
capture by the caller (``torch.cuda.graph`` around a call) the call builds an entry of its own that is not cached
(``kcp._host_cache_entry``).

Rows: one and two ranks (W 1 / W 2 over NCCL), single calls (one tensor) and multi calls (two tensors of one width),
each with the L1o state forced on every backward call (``kcp.l1o_route`` returns the architecture's reserve) and with
the overlapped pair (``kcp.l1o_route`` returns ``None``).  The forward runs the overlapped ``kcp_fwd`` form (test knobs
``fwd_main`` 0, ``fwd_overlap`` 1), so at W 2 it takes ``no_hist``.  A spy on ``kcp._host_cache_entry`` records every
entry it hands out empty (to be filled; inside a capture or not, cached or not) and every miss it raises (whether the
context was still cached); spies on ``kcp._dyn_host`` / ``kcp._l1o_host`` record their calls.  On every draw:

(i) context dropped: the forward, then the backward (on the eager forward's ``hist``), five calls each under
    ``graph="replay"`` with ``cake_causal_conv1d_nondet_train_kcp_host_cache_clear()`` before the second: the graph
    events are eager, eager, capture, replay, replay; no capture falls back; nothing is built inside a capture; the
    second call rebuilt its entry (and ``_dyn_host``, ``_l1o_host`` on the forced rows) eagerly; the miss was raised
    with the context dropped;
(ii) the same with four calls, a launch made to raise only inside a capture from the second call on (the backward's
    head program ``kcp._bwd_head``, before the exchange; the forward's last step ``kcp._fwd_record``, after the
    exchange's wait) and allowed again for the fourth: the events are all eager, ``kcp.GRAPH_STATS["fallback"]``
    grows by exactly one per kind (at the third call), and afterwards every cached ``no_tail`` / ``no_hist`` table
    of the context reads all ``-1``;
(iii) context present, key missing: one call of the kind under ``graph="replay"`` (eager), the host-cache clear, one
    eager call of the other kind (which caches the context with that kind's entry only), then three calls of the
    kind: the events are eager, eager, capture, replay; no capture falls back; exactly one miss, raised inside the
    capture with the context cached;
(iv) a capture by the caller: after the host-cache clear, one call of each kind inside ``torch.cuda.graph``
    (thread-local capture mode, as the package's own; the graph then dropped, never replayed) and one that raises
    inside it (the forced failure of (ii)), then an eager call: the entries handed out inside the caller's captures
    are never cached and nothing of the kind is cached after them; the failed capture raised the forced failure; the
    eager call after them rebuilds its entry, its cached ``no_tail`` / ``no_hist`` tables read all ``-1`` and its
    ``y`` / ``dx`` equal the eager reference bit for bit.

And, at W 2 with two widths (512, 768): (v) an overlapped forward entry refilled by a multi call in which its width is
not the first tensor's (the forward that launches before the wait is the first tensor's only): one single forward of
the 768-wide tensor under ``graph="replay"`` (eager), the host-cache clear, one eager multi forward, then two more
single forwards: the refilled entry holds ``no_hist`` before the capture, the events are eager, capture, replay and no
capture falls back.

``y`` and ``dx`` of every call equal the eager call without ``graph`` bit for bit; ``y``, ``dx`` and ``dweight`` of
every call are judged by the naive judge (``tests/cake/test_helpers/cake_naive.py``) against the float64 oracle and
PyTorch's BF16 naive convolution.  The spy also checks the route: the L1o state is built on the forced rows only.

What each part catches: (i) and (iii) fail when the miss is not raised inside the package's capture (the call would
capture with its state built inside it: events eager, capture, ... and a build inside a capture), (iii) also when only
a dropped context raises; (ii) when a failed capture leaves a cached entry behind (the events and fallback checks;
its table check reads all ``-1`` whenever the device's ``_NO_TAIL`` buffer already holds the rows, and guards only a
table the call had to make inside the capture); (iv) when a call in the caller's capture caches its entry (the
cached-entry check; its table check guards, as in (ii), only a table made inside the capture); (v) when ``no_hist``
is not named with the entry (the refilled entry has none before the capture).

Launch forms as the deterministic suite: ``torch.multiprocessing`` (skipped with fewer than ``W`` visible devices) or
one process per Slurm task (``SLURM_NTASKS == W``).  Skipped until the exporter renders the package.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.test_cake_causal_conv1d_det_train_kcp_dist import _free_port
from tests.test_cake_causal_conv1d_det_train_kcp_multi_dist import (
    _report,
    _row_id,
    _same,
    _setup,
)
from tests.experimental.test_cake_causal_conv1d_nondet_train_kcp_multi_dist import (
    _WorldJudge,
)

# (document lengths, W, layout, channel counts of the tensors): single and multi calls at W 1 and W 2.
ROWS = [
    ((1500, 2600, 900), 2, "contiguous", (512,)),
    ((1500, 2600, 900), 2, "contiguous", (512, 512)),
    ((1500, 2600, 900), 1, "contiguous", (512,)),
    ((1500, 2600, 900), 1, "contiguous", (512, 512)),
]
# "l1o": the L1o state forced on every backward call; "pair": the overlapped pair (the route off).
ROUTES = ("l1o", "pair")
CASES = [(row, route) for row in ROWS for route in ROUTES]
# (v): two widths at W 2; the single forward of the second (768-wide) tensor.
ROW_REFILL = ((1500, 2600, 900), 2, "contiguous", (512, 768))
# The graph events of (i), (ii), (iii) and (v) (the host-cache clear before the second call; in (v) before the multi
# call).
EVENTS_REFILL = ["eager", "eager", "capture", "replay", "replay"]
EVENTS_FAILURE = ["eager", "eager", "eager", "eager"]
FALLBACK_AT = [False, False, True, True]
EVENTS_PRESENT = ["eager", "eager", "capture", "replay"]
EVENTS_MULTI_REFILL = ["eager", "capture", "replay"]


def _spies(conv_kcp, route_name: str, reserve: int):
    """``(spies, real, made, misses, arm)``: the module functions replaced for a run, the originals, the record of
    host-state builds ``(builder, inside a capture, cached)`` (entries handed out empty by ``_host_cache_entry``
    under ``"entry_<kind>"``; ``_dyn_host`` / ``_l1o_host`` calls with ``cached`` ``None``), the record of the misses
    ``(kind, context cached, inside a capture)``, and the switches of the forced capture failures per kind."""

    names = ("l1o_route", "_host_cache_entry", "_dyn_host", "_l1o_host", "_bwd_head", "_fwd_record")
    real = {name: getattr(conv_kcp, name) for name in names}
    made: list[tuple[str, bool, object]] = []
    misses: list[tuple[str, bool, bool]] = []
    arm = {"fwd": False, "bwd": False}

    def capturing() -> bool:
        return torch.cuda.is_current_stream_capturing()

    def route(arch, sms, world_size, S, C, form=None):
        ok = route_name == "l1o" and arch is not None and world_size is not None
        return reserve if ok else None

    def host_cache_entry(ctx, key):
        hit = conv_kcp._HOST_CACHE.get(id(ctx))
        ctx_cached = hit is not None and hit[0] is ctx
        had = bool(hit[1].get(key)) if ctx_cached else False
        try:
            entry = real["_host_cache_entry"](ctx, key)
        except conv_kcp._HostCacheMiss:
            misses.append((key[0], ctx_cached, capturing()))
            raise
        if not had:
            now = conv_kcp._HOST_CACHE.get(id(ctx))
            cached = now is not None and now[0] is ctx and now[1].get(key) is entry
            made.append((f"entry_{key[0]}", capturing(), cached))
        return entry

    def dyn_host(*args, **kwargs):
        made.append(("_dyn_host", capturing(), None))
        return real["_dyn_host"](*args, **kwargs)

    def l1o_host(*args, **kwargs):
        made.append(("_l1o_host", capturing(), None))
        return real["_l1o_host"](*args, **kwargs)

    def bwd_head(*args, **kwargs):
        if arm["bwd"] and capturing():
            raise RuntimeError("forced capture failure (backward head program)")
        return real["_bwd_head"](*args, **kwargs)

    def fwd_record(*args, **kwargs):
        if arm["fwd"] and capturing():
            raise RuntimeError("forced capture failure (forward)")
        return real["_fwd_record"](*args, **kwargs)

    spies = {
        "l1o_route": route,
        "_host_cache_entry": host_cache_entry,
        "_dyn_host": dyn_host,
        "_l1o_host": l1o_host,
        "_bwd_head": bwd_head,
        "_fwd_record": fwd_record,
    }
    return spies, real, made, misses, arm


def _cached_tables(conv_kcp, ctx, op: str) -> list[torch.Tensor]:
    """Every cached all ``-1`` table of kind ``op`` in the context: the backward entries' ``no_tail``, the forward
    entries' ``no_hist``."""
    hit = conv_kcp._HOST_CACHE.get(id(ctx))
    tables = []
    for key, e in (hit[1].items() if hit is not None and hit[0] is ctx else ()):
        if op == "bwd" and key[0] == "bwd" and e.get("dyn") is not None:
            tables.append(e["dyn"]["no_tail"])
        if op == "fwd" and key[0] == "fwd" and e.get("no_hist") is not None:
            tables.append(e["no_hist"])
    return tables


def _cached_kinds(conv_kcp, ctx) -> set:
    hit = conv_kcp._HOST_CACHE.get(id(ctx))
    return {key[0] for key, e in hit[1].items() if e} if hit is not None and hit[0] is ctx else set()


def _run_rank(rank: int, W: int, row, route_name: str, port: int, result_dir, local_id: int) -> dict:
    from cake_pplx._backends.cake_causal_conv1d_nondet_train import (
        kcp as conv_kcp,
    )
    from cake_pplx._backends.cake_causal_conv1d_nondet_train import (
        kcp_jit,
    )

    device, part, cu, ctx, _xs_all, _xs, _ws, _dys = _setup(rank, W, row, port, local_id)
    n = len(row[3])
    multi = n > 1
    refill = route_name == "refill"
    kinds = {"fwd": "fwd_multi" if multi else "fwd", "bwd": "bwd_multi" if multi else "bwd"}
    flags: dict[str, bool] = {}
    info: dict[str, object] = {"T_r": int(ctx.T_r), "route": route_name, "multi": multi}
    world = _WorldJudge(W, row, rank, part, cu, device, flags, info)
    reserve = kcp_jit.L1O_RESERVE_SMS[conv_kcp._device_arch(device)]
    spies, real, made, misses, arm = _spies(conv_kcp, route_name, reserve)
    keys = (
        ("bits", "v_nohist_made_with_the_entry", "v_events", "v_no_fallback")
        if refill
        else (
            "bits",
            "i_events",
            "i_no_fallback",
            "i_nothing_built_inside_capture",
            "i_rebuilt_eagerly",
            "i_miss_with_context_dropped",
            "ii_events",
            "ii_one_fallback",
            "ii_tables_all_minus_one",
            "iii_events",
            "iii_no_fallback",
            "iii_one_miss_with_context_present",
            "iv_nothing_cached_inside_user_capture",
            "iv_failed_capture_raised",
            "iv_rebuilt_after_user_capture",
            "iv_tables_all_minus_one",
            "route_state",
        )
    )
    state = {k: True for k in keys}
    detail: dict[str, list] = {k: [] for k in state}

    def fail(key: str, why) -> None:
        state[key] = False
        if len(detail[key]) < 4:
            detail[key].append(why)

    def fwd(p, graph=None):
        kw = {} if graph is None else {"graph": graph}
        if multi:
            ys, hists = conv_kcp.cake_causal_conv1d_nondet_train_kcp_multi_forward(p.xs, p.ws, ctx, **kw)
            return [y.clone() for y in ys], tuple(hists)
        y, hist = conv_kcp.cake_causal_conv1d_nondet_train_kcp_forward(p.xs[0], p.ws[0], ctx, **kw)
        return [y.clone()], (hist,)

    def bwd(p, hists, graph=None):
        kw = {} if graph is None else {"graph": graph}
        if multi:
            dxs, dws = conv_kcp.cake_causal_conv1d_nondet_train_kcp_multi_backward(
                p.xs, p.ws, ctx, p.dys, hists, **kw
            )
            return [d.clone() for d in dxs], [d.clone() for d in dws]
        dx, dw = conv_kcp.cake_causal_conv1d_nondet_train_kcp_backward(
            p.xs[0], p.ws[0], ctx, p.dys[0], hists[0], **kw
        )
        return [dx.clone()], [dw.clone()]

    def call_refill(p):
        """(v): the 768-wide tensor's single forward after a multi refill of its entry."""
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
        y_ref, hist = conv_kcp.cake_causal_conv1d_nondet_train_kcp_forward(p.xs[1], p.ws[1], ctx)
        y_ref = y_ref.clone()
        dx_ref, dw_ref = conv_kcp.cake_causal_conv1d_nondet_train_kcp_backward(
            p.xs[1], p.ws[1], ctx, p.dys[1], hist
        )
        ys0, _ = conv_kcp.cake_causal_conv1d_nondet_train_kcp_multi_forward(p.xs, p.ws, ctx)
        torch.cuda.synchronize(device)
        out = [{"y": [ys0[0].clone()]}, {"y": [y_ref], "dx": [dx_ref.clone()], "dweight": [dw_ref.clone()]}]
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
        fallback = conv_kcp.GRAPH_STATS["fallback"]
        events = []
        for k in range(len(EVENTS_MULTI_REFILL)):
            if k == 1:
                conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
                ys, _ = conv_kcp.cake_causal_conv1d_nondet_train_kcp_multi_forward(p.xs, p.ws, ctx)
                out[0]["y"].append(ys[0].clone())
                hit = conv_kcp._HOST_CACHE.get(id(ctx))
                filled = [
                    e for key, e in (hit[1].items() if hit else ())
                    if key[0] == "fwd" and key[2] == row[3][1] and e
                ]
                if len(filled) != 1 or filled[0].get("no_hist") is None:
                    fail("v_nohist_made_with_the_entry", (len(filled), [sorted(e) for e in filled][:1]))
            y, _ = conv_kcp.cake_causal_conv1d_nondet_train_kcp_forward(p.xs[1], p.ws[1], ctx, graph="replay")
            last = conv_kcp.LAST_CALL["fwd"]
            torch.cuda.synchronize(device)
            if not _same(y, y_ref):
                fail("bits", ("v", k))
            out[1]["y"].append(y.clone())
            events.append(last["graph_event"])
        if events != EVENTS_MULTI_REFILL:
            fail("v_events", events)
        if conv_kcp.GRAPH_STATS["fallback"] != fallback:
            fail("v_no_fallback", conv_kcp.GRAPH_STATS["fallback"] - fallback)
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
        return out

    def call(p):
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
        y_ref, hists = fwd(p)
        dx_ref, dw_ref = bwd(p, hists)
        torch.cuda.synchronize(device)
        out = [{"y": [y_ref[i]], "dx": [dx_ref[i]], "dweight": [dw_ref[i]]} for i in range(n)]

        def keep(op: str, got, dws) -> None:
            for i in range(n):
                out[i]["y" if op == "fwd" else "dx"].append(got[i])
                if dws is not None:
                    out[i]["dweight"].append(dws[i])

        def eager_call(op: str, label: str):
            got, dws = fwd(p) if op == "fwd" else bwd(p, hists)
            torch.cuda.synchronize(device)
            if not all(_same(a, b) for a, b in zip(got, y_ref if op == "fwd" else dx_ref, strict=True)):
                fail("bits", (label, op))
            keep(op, got, None if op == "fwd" else dws)

        def graph_call(op: str, label: str):
            if op == "fwd":
                got, _ = fwd(p, "replay")
                ref, dws = y_ref, None
            else:
                got, dws = bwd(p, hists, "replay")
                ref = dx_ref
            last = conv_kcp.LAST_CALL[kinds[op]]
            torch.cuda.synchronize(device)
            if not all(_same(a, b) for a, b in zip(got, ref, strict=True)):
                fail("bits", (label, op))
            keep(op, got, dws)
            return last["graph_event"], last.get("graph_fallback") is not None

        # (i) a host-cache clear before the second call: that call runs eagerly, the third captures
        for op in ("fwd", "bwd"):
            conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
            made.clear()
            fallback = conv_kcp.GRAPH_STATS["fallback"]
            events = []
            for k in range(len(EVENTS_REFILL)):
                if k == 1:
                    conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
                    made.clear()
                    misses.clear()
                events.append(graph_call(op, "i")[0])
            if events != EVENTS_REFILL:
                fail("i_events", (op, events))
            if conv_kcp.GRAPH_STATS["fallback"] != fallback:
                fail("i_no_fallback", (op, conv_kcp.GRAPH_STATS["fallback"] - fallback))
            inside = [m for m in made if m[1]]
            if inside:
                fail("i_nothing_built_inside_capture", (op, inside[:3]))
            want = {f"entry_{op}"} | ({"_dyn_host"} if op == "bwd" else set())
            if route_name == "l1o" and op == "bwd":
                want.add("_l1o_host")
            if not want <= {m[0] for m in made if not m[1] and m[2] is not False}:
                fail("i_rebuilt_eagerly", (op, sorted(want), made[:4]))
            if [m for m in misses if m[0] == op] != [(op, False, True)]:
                fail("i_miss_with_context_dropped", (op, misses[:3]))
            if op == "bwd" and any(m[0] == "_l1o_host" for m in made) != (route_name == "l1o"):
                fail("route_state", (op, route_name, made[:4]))
        # (ii) the same clear, and a launch that raises inside a capture from the second call to the third
        for op in ("fwd", "bwd"):
            conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
            fallback = conv_kcp.GRAPH_STATS["fallback"]
            events, fell = [], []
            try:
                for k in range(len(EVENTS_FAILURE)):
                    if k == 1:
                        conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
                        arm[op] = True
                    if k == 3:
                        arm[op] = False
                    event, fallen = graph_call(op, "ii")
                    events.append(event)
                    fell.append(fallen)
            finally:
                arm[op] = False
            if events != EVENTS_FAILURE or fell != FALLBACK_AT:
                fail("ii_events", (op, events, fell))
            if conv_kcp.GRAPH_STATS["fallback"] != fallback + 1:
                fail("ii_one_fallback", (op, conv_kcp.GRAPH_STATS["fallback"] - fallback))
            # every cached all -1 table of this kind in the context, after the fallback
            tables = _cached_tables(conv_kcp, ctx, op)
            bad = sum(not bool((t == -1).all()) for t in tables)
            if bad or (not tables and (op == "bwd" or W > 1)):
                fail("ii_tables_all_minus_one", (op, len(tables), bad))
        # (iii) the context cached with the other kind's entry only: the miss of the kind's key inside the capture
        for op in ("fwd", "bwd"):
            other = "bwd" if op == "fwd" else "fwd"
            conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
            fallback = conv_kcp.GRAPH_STATS["fallback"]
            events = []
            for k in range(len(EVENTS_PRESENT)):
                if k == 1:
                    conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
                    eager_call(other, "iii")
                    misses.clear()
                events.append(graph_call(op, "iii")[0])
            if events != EVENTS_PRESENT:
                fail("iii_events", (op, events))
            if conv_kcp.GRAPH_STATS["fallback"] != fallback:
                fail("iii_no_fallback", (op, conv_kcp.GRAPH_STATS["fallback"] - fallback))
            if misses != [(op, True, True)]:
                fail("iii_one_miss_with_context_present", (op, misses[:3]))
        # (iv) captures by the caller after the clear: one dropped unreplayed, one failed; then an eager call
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
        for op in ("fwd", "bwd"):
            conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
            made.clear()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                fwd(p) if op == "fwd" else bwd(p, hists)
            del g
            raised = False
            g = torch.cuda.CUDAGraph()
            arm[op] = True
            try:
                with torch.cuda.graph(g, capture_error_mode="thread_local"):
                    fwd(p) if op == "fwd" else bwd(p, hists)
            except RuntimeError as exc:
                raised = "forced capture failure" in str(exc)
            finally:
                arm[op] = False
                del g
            torch.cuda.synchronize(device)
            if not raised:
                fail("iv_failed_capture_raised", op)
            inside = [m for m in made if m[0].startswith("entry_") and m[1]]
            if not inside or any(m[2] for m in inside) or op in _cached_kinds(conv_kcp, ctx):
                fail("iv_nothing_cached_inside_user_capture", (op, inside[:3], sorted(_cached_kinds(conv_kcp, ctx))))
            made.clear()
            eager_call(op, "iv")
            if not any(m[0] == f"entry_{op}" and not m[1] and m[2] for m in made):
                fail("iv_rebuilt_after_user_capture", (op, made[:4]))
            tables = _cached_tables(conv_kcp, ctx, op)
            bad = sum(not bool((t == -1).all()) for t in tables)
            if bad or (not tables and (op == "bwd" or W > 1)):
                fail("iv_tables_all_minus_one", (op, len(tables), bad))
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
        return out

    conv_kcp._set_test_knobs({"fwd_main": 0, "fwd_overlap": 1})
    for name, spy in spies.items():
        setattr(conv_kcp, name, spy)
    try:
        world.judge(f"graph host {route_name}", call_refill if refill else call)
    finally:
        torch.cuda.synchronize(device)
        for name, fn in real.items():
            setattr(conv_kcp, name, fn)
        conv_kcp._set_test_knobs(None)
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
    flags["bitwise_y_dx_vs_eager"] = state["bits"]
    if refill:
        flags["refill_nohist_made_with_the_entry"] = state["v_nohist_made_with_the_entry"]
        flags["refill_events_eager_capture_replay"] = state["v_events"]
        flags["refill_no_fallback"] = state["v_no_fallback"]
    else:
        flags["refill_events_eager_eager_capture_replay_replay"] = state["i_events"]
        flags["refill_no_fallback"] = state["i_no_fallback"]
        flags["refill_nothing_built_inside_a_capture"] = state["i_nothing_built_inside_capture"]
        flags["refill_rebuilt_eagerly"] = state["i_rebuilt_eagerly"]
        flags["refill_miss_with_context_dropped"] = state["i_miss_with_context_dropped"]
        flags["failure_events_and_fallback_at_third_call"] = state["ii_events"]
        flags["failure_one_fallback_per_kind"] = state["ii_one_fallback"]
        flags["failure_cached_tables_all_minus_one"] = state["ii_tables_all_minus_one"]
        flags["present_events_eager_eager_capture_replay"] = state["iii_events"]
        flags["present_no_fallback"] = state["iii_no_fallback"]
        flags["present_one_miss_with_context_cached"] = state["iii_one_miss_with_context_present"]
        flags["user_capture_caches_nothing"] = state["iv_nothing_cached_inside_user_capture"]
        flags["user_capture_failure_raised"] = state["iv_failed_capture_raised"]
        flags["user_capture_then_eager_rebuilds"] = state["iv_rebuilt_after_user_capture"]
        flags["user_capture_then_tables_all_minus_one"] = state["iv_tables_all_minus_one"]
        flags["route_state_as_forced"] = state["route_state"]
    info["mismatches"] = {k: v for k, v in detail.items() if v}
    return _report(W, row, flags, info, result_dir, rank, f"graph-host-{route_name}")


def _spawn_entry(rank: int, W: int, row, route_name: str, port: int, result_dir: str) -> None:
    try:
        report = _run_rank(rank, W, row, route_name, port, result_dir, rank)
        if not report["pass"]:
            raise AssertionError(f"rank {rank}: {report}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _supported() -> bool:
    if not torch.cuda.is_available():
        return False
    from cake_pplx._backends.cake_causal_conv1d_nondet_train import (
        is_cake_causal_conv1d_nondet_train_supported,
    )

    return is_cake_causal_conv1d_nondet_train_supported(torch.device("cuda"))


def _launch(row, route_name: str) -> None:
    import json

    W = row[1]
    tag = f"graph-host-{route_name}"
    ntasks = int(os.environ.get("SLURM_NTASKS", "1"))
    if os.environ.get("SLURM_PROCID") is not None and ntasks > 1:
        if ntasks != W:
            pytest.skip(f"a {ntasks}-task Slurm step runs the W={ntasks} rows only")
        report = _run_rank(
            int(os.environ["SLURM_PROCID"]),
            W,
            row,
            route_name,
            int(os.environ.get("MASTER_PORT", "29500")),
            os.environ.get("KCP_TEST_RESULT_DIR"),
            int(os.environ.get("SLURM_LOCALID", "0")),
        )
        assert report["pass"], report
        return
    if torch.cuda.device_count() < W:
        pytest.skip(f"{W} CUDA devices required, {torch.cuda.device_count()} visible")
    with tempfile.TemporaryDirectory(prefix="cake_conv_kcp_nondet_graph_host_") as tmp:
        result_dir = os.environ.get("KCP_TEST_RESULT_DIR") or tmp
        mp.start_processes(
            _spawn_entry,
            args=(W, row, route_name, _free_port(), result_dir),
            nprocs=W,
            join=True,
            start_method="spawn",
        )
        with open(os.path.join(result_dir, f"{tag}-{_row_id(row)}.json")) as fh:
            report = json.load(fh)
    assert report["pass"], report


@pytest.mark.parametrize("case", CASES, ids=lambda case: f"{_row_id(case[0])}-{case[1]}")
def test_graph_replay_builds_no_host_state_inside_a_capture(case) -> None:
    if not _supported():
        pytest.skip("the non-deterministic conv package is not rendered or does not support this device")
    row, route_name = case
    _launch(row, route_name)


def test_overlapped_forward_capture_after_a_multi_refill() -> None:
    if not _supported():
        pytest.skip("the non-deterministic conv package is not rendered or does not support this device")
    _launch(ROW_REFILL, "refill")
