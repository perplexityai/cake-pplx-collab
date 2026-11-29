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

The trimmed host path's device tables and their lifetime: a captured graph reads no device memory that only the host
cache keeps, and a call on another stream reads no all ``-1`` table that only the host cache keeps.  The all ``-1``
tables of a host-cache entry (the overlapped backward's ``no_tail``, the overlapped forward's ``no_hist``) are rows of
buffers the package keeps for the life of the process, filled before any call names them.  The multi call's cached
scaled tail-row tables (``tail_row_off_x<n>@<side stream>``, one per entry and tensor count ``n``, made on the device's
side stream ``kcp._device_stream(device, 0)`` and read on it and the streams forked from it, and at each replay of a
``graph="replay"`` graph that read them) are never read by a capture of the caller, which makes its own, and a
``graph="replay"`` graph that reads them keeps them.

Rows: one and two ranks (W 1 / W 2 over NCCL), single calls and, for (a) and (c), a multi call of two tensors of one
width (at W 2 it reads the scaled tables);
``"l1o"`` forces the L1o state on every backward call (``kcp.l1o_route`` returns the architecture's reserve),
``"pair"`` the overlapped pair (``kcp.l1o_route`` returns ``None``).  The forward runs the overlapped ``kcp_fwd`` form
(test knobs ``fwd_main`` 0, ``fwd_overlap`` 1), so at W 2 it reads ``no_hist`` (at W 1 the forward reads no such
table, so W 1 rows check the backward only, except in (a), which captures both).  Every call's ``y`` / ``dx`` is
compared bit for bit with the eager call on the default stream (``dweight`` is summed in an unordered order and is
not compared).  Spies on ``kcp._launch_dyn`` (its state's ``no_tail`` and its ``skip``), ``kcp._fwd_main`` (the
entry's ``no_hist`` when ``deferred``) and ``kcp._launch_halo`` (its ``tail_row_off``) see every table a launch
reads; of those, the tables the package made (not the context's ``hist_row_off`` / ``tail_row_off``) are recorded.

(a) a graph captured by the caller on cached host work outlives the host cache: eager calls (forward, backward,
    twice) on a stream ``s`` of the test, then ``torch.cuda.graph(g, stream=s)`` around one forward and one backward;
    ``R`` = the address ranges of the package-made tables the captured launches read.  Then the host-cache clear,
    garbage collection and a flood: 512-byte int32 tensors of zeros allocated on each flooded stream until the
    device's small-pool segment count grew by two (every free small block of that stream taken) or ``FLOOD_MAX``
    tensors.  The flooded streams are ``s`` and every stream the package made on the device (``kcp._STREAMS``: the
    side stream that owns the scaled tables and the streams of the multi call's tail-row programs; and the all ``-1``
    buffers' fill stream ``kcp._NO_TAIL_STREAMS``), as the caching allocator hands a freed block only to an
    allocation on the block's own stream.  Checks: no flood tensor overlaps ``R``; with the graph's outputs filled
    with NaN, the replay's ``y`` / ``dx`` equal the eager reference.
(b) one context on two streams ``A`` and ``B`` (pool streams other than the fill stream), per kind, twice: with the
    device's all ``-1`` buffers in place, and "fresh": with them taken out of ``kcp._NO_TAIL`` (and put back
    afterwards), so that ``A``'s call must make and fill a new buffer; then the fill stream's free small blocks are
    zero-flooded too and the fill stream sleeps (``torch.cuda._sleep``) first, so only the host's wait for the fill
    orders it before ``B``'s copy.  After the host-cache clear, stream ``A``'s free small blocks are filled with zeros
    (the flood, then freed); ``A`` sleeps and then makes the call that builds the entry; at once the same call runs on
    stream ``B`` (outputs preallocated and filled with NaN), and the spies copy every package-made table on ``B``
    right before the launch that reads it.  Checks: every copy reads all ``-1``; ``A``'s and ``B``'s outputs equal
    the reference.
(c) a host-cache clear inside the package's own capture, per kind: ``kcp._host_cache_entry`` wrapped so that inside
    ``kcp._graph_run``'s capture it clears the host cache right after it hands out the call's last (cached) entry (one
    entry per tensor), as another thread may; three calls under ``graph="replay"`` on ``s``: the events (``LAST_CALL``
    of the call's kind: ``fwd`` / ``bwd``, or ``fwd_multi`` / ``bwd_multi`` for the multi row, cleared before each
    call) are eager, capture, replay with one clear; after the second call ``R`` = the package-made tables its
    captured launches read, garbage collection and the flood of (a); checks as (a) on the third call (a replay of the
    graph's outputs filled with NaN).

What each part catches: (a) a cached table that only the cache keeps alive while a caller's graph names it (freed by
the clear and taken by the flood: the replay reads zeros, which name rows), the multi row also for the scaled
tail-row tables on the side stream; (b) a table whose fill runs on the building call's stream only, unordered with a
call on another stream (the copy reads the zeros the fill has not yet overwritten), and, fresh, a new buffer named
before its fill completed (no host wait: the copy reads the fill stream's zeros); (c) a
graph of the package whose tables are kept alive only through a second cache lookup after the capture, or not at all
(the clear in between leaves nothing holding them), the multi row also for the scaled tables its capture read.

Launch forms as the deterministic suite: ``torch.multiprocessing`` (skipped with fewer than ``W`` visible devices) or
one process per Slurm task (``SLURM_NTASKS == W``).  Skipped until the exporter renders the package.
"""

from __future__ import annotations

import gc
import json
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

ROW_W1 = ((1500, 2600, 900), 1, "contiguous", (512,))
ROW_W2 = ((1500, 2600, 900), 2, "contiguous", (512,))
ROW_W2_MULTI = ((1500, 2600, 900), 2, "contiguous", (512, 512))
CASES_GRAPH = [(ROW_W1, "pair"), (ROW_W1, "l1o"), (ROW_W2, "pair"), (ROW_W2_MULTI, "pair")]
CASES_STREAMS = [(ROW_W1, "pair"), (ROW_W2, "pair")]
CASES_CLEAR = [(ROW_W1, "pair"), (ROW_W1, "l1o"), (ROW_W2, "pair"), (ROW_W2_MULTI, "pair")]
# The flood's tensor size (the caching allocator's smallest block) and its cap.
FLOOD_BYTES = 512
FLOOD_MAX = 1 << 16
# The clock cycles stream A sleeps before the call that builds the entry in (b): far longer than the host takes to
# reach the copy on stream B.
SLEEP_CYCLES = 1 << 30
EVENTS_CLEAR = ["eager", "capture", "replay"]


def _ranges(tensors) -> list[tuple[int, int]]:
    return [(t.data_ptr(), t.numel() * t.element_size()) for t in tensors if t is not None and t.numel()]


def _small_segments(device) -> int:
    return int(torch.cuda.memory_stats(device).get("segment.small_pool.current", 0))


def _flood(device, streams, ranges) -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
    """Zero-filled ``FLOOD_BYTES`` int32 tensors allocated on each of ``streams`` in turn until the device's small-pool
    segment count grew by two (the stream then holds every free small block it had: the caching allocator hands a
    freed block only to an allocation on the block's own stream) or ``FLOOD_MAX`` tensors; returns them and the
    ranges of ``ranges`` that one of them overlaps."""
    held: list[torch.Tensor] = []
    hits: list[tuple[int, int]] = []
    for stream in streams:
        start, n = _small_segments(device), 0
        with torch.cuda.stream(stream):
            while n < FLOOD_MAX:
                t = torch.zeros(FLOOD_BYTES // 4, dtype=torch.int32, device=device)
                held.append(t)
                n += 1
                lo, hi = t.data_ptr(), t.data_ptr() + FLOOD_BYTES
                hits += [r for r in ranges if lo < r[0] + r[1] and r[0] < hi and r not in hits]
                if _small_segments(device) >= start + 2:
                    break
    torch.cuda.synchronize(device)
    return held, hits


def _run_rank(rank: int, W: int, row, route_name: str, part_name: str, port: int, result_dir, local_id: int) -> dict:
    from cake_pplx._backends.cake_causal_conv1d_nondet_train import (
        kcp as conv_kcp,
    )
    from cake_pplx._backends.cake_causal_conv1d_nondet_train import (
        kcp_jit,
    )

    device, _part, _cu, ctx, _xs_all, xs, ws, dys = _setup(rank, W, row, port, local_id)
    multi = len(row[3]) > 1
    reserve = kcp_jit.L1O_RESERVE_SMS[conv_kcp._device_arch(device)]
    # the kinds whose calls read a table the package makes: the backward always (no_tail), the forward only with an
    # exchange in flight (no_hist, W 2)
    ops = ("fwd", "bwd") if W > 1 else ("bwd",)
    info: dict[str, object] = {"T_r": int(ctx.T_r), "route": route_name, "part": part_name, "multi": multi}
    state: dict[str, bool] = {}
    detail: dict[str, list] = {}

    def check(key: str, ok: bool, why) -> None:
        state[key] = state.get(key, True) and bool(ok)
        if not ok and len(detail.setdefault(key, [])) < 4:
            detail[key].append(why)

    names = ("l1o_route", "_host_cache_entry", "_launch_dyn", "_fwd_main", "_launch_halo")
    real = {name: getattr(conv_kcp, name) for name in names}
    # "on": record the ranges of the package-made tables the launches read; "snap": copy them on the launching
    # stream right before the launch; "clear": clear the host cache inside kcp._graph_run's capture after the call's
    # last entry (one per tensor; "handed" counts them)
    rec: dict[str, object] = {
        "on": False,
        "snap": False,
        "clear": False,
        "ranges": [],
        "snaps": [],
        "clears": 0,
        "handed": 0,
    }

    def made(t) -> bool:
        own = {ctx.halo_tables[k].data_ptr() for k in ("hist_row_off", "tail_row_off")}
        return t is not None and t.numel() > 0 and t.data_ptr() not in own

    def seen(*tables) -> None:
        for t in tables:
            if not made(t):
                continue
            if rec["on"]:
                rec["ranges"] += _ranges([t])
            if rec["snap"]:
                rec["snaps"].append(t.clone())

    def route(arch, sms, world_size, S, C, form=None):
        ok = route_name == "l1o" and arch is not None and world_size is not None
        return reserve if ok else None

    def launch_dyn(d, **kwargs):
        seen(d["no_tail"], kwargs.get("skip"))
        return real["_launch_dyn"](d, **kwargs)

    def fwd_main(e, *args, **kwargs):
        if kwargs.get("deferred"):
            seen(e["no_hist"])
        return real["_fwd_main"](e, *args, **kwargs)

    def launch_halo(d, **kwargs):
        seen(kwargs["tail_row_off"])
        return real["_launch_halo"](d, **kwargs)

    def host_cache_entry(c, key):
        e = real["_host_cache_entry"](c, key)
        if rec["clear"] and getattr(conv_kcp._GRAPH_CAPTURE, "active", False):
            rec["handed"] += 1
            if rec["handed"] == len(xs):
                conv_kcp._HOST_CACHE.clear()
                rec["clears"] += 1
        return e

    def fill_stream():
        # the stream that fills a new all -1 buffer of the device (None in a package without one)
        return getattr(conv_kcp, "_NO_TAIL_STREAMS", {}).get(conv_kcp._device_index(device))

    def package_streams() -> list:
        # every stream the package made on this device: the side stream (slot 0, which owns the multi call's scaled
        # tail-row tables), the streams of the multi call's tail-row programs and the all -1 buffers' fill stream
        idx = conv_kcp._device_index(device)
        out = [st for (i, _slot), st in sorted(conv_kcp._STREAMS.items(), key=lambda kv: kv[0]) if i == idx]
        fs = fill_stream()
        return out + ([fs] if fs is not None else [])

    def nan_like(t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(t, float("nan"))

    def fwd(graph=None, outs=None):
        kw = {} if graph is None else {"graph": graph}
        if multi:
            if outs is not None:
                kw["outs"] = outs
            ys, hists = conv_kcp.cake_causal_conv1d_nondet_train_kcp_multi_forward(xs, ws, ctx, **kw)
            return list(ys), tuple(hists)
        if outs is not None:
            kw["out"] = outs[0]
        y, hist = conv_kcp.cake_causal_conv1d_nondet_train_kcp_forward(xs[0], ws[0], ctx, **kw)
        return [y], (hist,)

    def bwd(hists, graph=None, outs=None):
        kw = {} if graph is None else {"graph": graph}
        if multi:
            if outs is not None:
                kw["dxs"] = outs
            dxs, _dws = conv_kcp.cake_causal_conv1d_nondet_train_kcp_multi_backward(xs, ws, ctx, dys, hists, **kw)
            return list(dxs)
        if outs is not None:
            kw["dx"] = outs[0]
        dx, _dw = conv_kcp.cake_causal_conv1d_nondet_train_kcp_backward(xs[0], ws[0], ctx, dys[0], hists[0], **kw)
        return [dx]

    conv_kcp._set_test_knobs({"fwd_main": 0, "fwd_overlap": 1})
    spies = {
        "l1o_route": route,
        "_host_cache_entry": host_cache_entry,
        "_launch_dyn": launch_dyn,
        "_fwd_main": fwd_main,
        "_launch_halo": launch_halo,
    }
    for name, spy in spies.items():
        setattr(conv_kcp, name, spy)
    try:
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
        # the eager reference on the default stream (also each phase's rank-agreement check)
        y_ref, hists_ref = fwd()
        y_ref = [y.clone() for y in y_ref]
        dx_ref = [d.clone() for d in bwd(hists_ref)]
        torch.cuda.synchronize(device)
        refs = {"fwd": y_ref, "bwd": dx_ref}
        current = torch.cuda.current_stream(device)
        s = torch.cuda.Stream(device)

        def same_all(got, op: str) -> bool:
            return all(_same(a, b) for a, b in zip(got, refs[op], strict=True))

        def call(op: str, graph=None, outs=None):
            return fwd(graph, outs)[0] if op == "fwd" else bwd(hists_ref, graph, outs)

        if part_name == "caller_graph":
            conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
            s.wait_stream(current)
            with torch.cuda.stream(s):
                for _ in range(2):
                    ys, hists = fwd()
                    dxs = bwd(hists)
                    check("warmup_bits", same_all(ys, "fwd") and same_all(dxs, "bwd"), "warm-up")
            torch.cuda.synchronize(device)
            rec.update(on=True, ranges=[])
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
                    ys_g, hists_g = fwd()
                    dxs_g = bwd(hists_g)
            finally:
                rec["on"] = False
            read = sorted(set(rec["ranges"]))
            info["ranges_read"] = len(read)
            check("tables_named", bool(read), "no table range recorded")
            conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
            gc.collect()
            torch.cuda.synchronize(device)
            held, hits = _flood(device, [s, *package_streams()], read)
            info["flood"] = len(held)
            info["flood_streams"] = 1 + len(package_streams())
            check("caller_graph_tables_not_reused", not hits, ("overlap", len(hits)))
            with torch.cuda.stream(s):
                for t in ys_g + dxs_g:
                    t.fill_(float("nan"))
                g.replay()
            torch.cuda.synchronize(device)
            check("caller_graph_replay_bits", same_all(ys_g, "fwd") and same_all(dxs_g, "bwd"), "replay")
            del held, g
        elif part_name == "two_streams":
            idx = conv_kcp._device_index(device)
            no_tail = getattr(conv_kcp, "_NO_TAIL", None)  # the device's all -1 buffers (a package without: None)
            fill = fill_stream()
            # A and B: two pool streams other than the fill stream (so the fill is never ordered with them)
            taken = {fill.cuda_stream} if fill is not None else set()
            picked: list = []
            while len(picked) < 2:
                st = torch.cuda.Stream(device)
                if st.cuda_stream not in taken:
                    taken.add(st.cuda_stream)
                    picked.append(st)
            a, b = picked
            for op in ops:
                for fresh in (False, True):
                    tag = f"{op}_fresh" if fresh else op
                    conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
                    gc.collect()
                    torch.cuda.synchronize(device)
                    # fresh: A's call must make and fill a new all -1 buffer (the old ones are put back below)
                    saved = no_tail.pop(idx, []) if fresh and no_tail is not None else []
                    try:
                        # stream A's free small blocks hold zeros (allocated, zero-filled, freed), as a block's old
                        # contents; fresh: the fill stream's too
                        held, _ = _flood(device, [a] + ([fill] if fresh and fill is not None else []), [])
                        del held
                        outs_a = [nan_like(r) for r in refs[op]]
                        outs_b = [nan_like(r) for r in refs[op]]
                        torch.cuda.synchronize(device)
                        a.wait_stream(current)
                        b.wait_stream(current)
                        if fresh and fill is not None:
                            # the new buffer's fill waits behind this sleep: only the host wait for that fill orders
                            # it before B's copy
                            with torch.cuda.stream(fill):
                                torch.cuda._sleep(SLEEP_CYCLES)
                        with torch.cuda.stream(a):
                            torch.cuda._sleep(SLEEP_CYCLES)
                            got_a = call(op, outs=outs_a)
                        rec.update(snap=True, snaps=[])
                        try:
                            with torch.cuda.stream(b):
                                got_b = call(op, outs=outs_b)
                        finally:
                            rec["snap"] = False
                        torch.cuda.synchronize(device)
                    finally:
                        if saved:
                            no_tail[idx] = sorted(saved + no_tail.get(idx, []), key=lambda t: t.shape[0])
                    snaps = list(rec["snaps"])
                    info[f"tables_{tag}"] = len(snaps)
                    check("tables_named", bool(snaps), tag)
                    check(
                        "two_streams_table_ready_on_other_stream",
                        all(bool((t == -1).all()) for t in snaps),
                        (tag, [int((t != -1).sum()) for t in snaps]),
                    )
                    check("two_streams_bits", same_all(got_a, op) and same_all(got_b, op), tag)
        else:
            for op in ops:
                # the multi entries record their graph event under the multi kind
                kind = f"{op}_multi" if multi else op
                conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
                conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
                rec.update(clears=0, handed=0, ranges=[])
                events, got, keep = [], None, []
                s.wait_stream(current)
                for k in range(len(EVENTS_CLEAR)):
                    rec.update(on=k == 1, clear=k == 1)
                    conv_kcp.LAST_CALL.pop(kind, None)  # a stale record cannot stand in for this call's
                    try:
                        with torch.cuda.stream(s):
                            if k == 2:
                                for t in got:
                                    t.fill_(float("nan"))
                            got = call(op, "replay")
                    finally:
                        rec.update(on=False, clear=False)
                    events.append(conv_kcp.LAST_CALL.get(kind, {}).get("graph_event"))
                    torch.cuda.synchronize(device)
                    check(f"clear_in_capture_bits_{EVENTS_CLEAR[k]}", same_all(got, op), (op, k))
                    if k == 1:
                        read = sorted(set(rec["ranges"]))
                        info[f"ranges_read_{op}"] = len(read)
                        check("tables_named", bool(read), op)
                        gc.collect()
                        torch.cuda.synchronize(device)
                        held, hits = _flood(device, [s, *package_streams()], read)
                        keep.append(held)
                        info[f"flood_{op}"] = len(held)
                        info[f"flood_streams_{op}"] = 1 + len(package_streams())
                        check("clear_in_capture_tables_not_reused", not hits, (op, "overlap", len(hits)))
                check(
                    "clear_in_capture_events",
                    events == EVENTS_CLEAR and rec["clears"] == 1,
                    (op, events, rec["clears"]),
                )
                keep.clear()
                conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
    finally:
        torch.cuda.synchronize(device)
        for name, fn in real.items():
            setattr(conv_kcp, name, fn)
        conv_kcp._set_test_knobs(None)
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_host_cache_clear()
        conv_kcp.cake_causal_conv1d_nondet_train_kcp_graph_cache_clear()
    info["mismatches"] = {k: v for k, v in detail.items() if v}
    return _report(W, row, state, info, result_dir, rank, f"host-state-{part_name}-{route_name}")


def _spawn_entry(rank: int, W: int, row, route_name: str, part_name: str, port: int, result_dir: str) -> None:
    try:
        report = _run_rank(rank, W, row, route_name, part_name, port, result_dir, rank)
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


def _launch(row, route_name: str, part_name: str) -> None:
    if not _supported():
        pytest.skip("the non-deterministic conv package is not rendered or does not support this device")
    W = row[1]
    tag = f"host-state-{part_name}-{route_name}"
    ntasks = int(os.environ.get("SLURM_NTASKS", "1"))
    if os.environ.get("SLURM_PROCID") is not None and ntasks > 1:
        if ntasks != W:
            pytest.skip(f"a {ntasks}-task Slurm step runs the W={ntasks} rows only")
        report = _run_rank(
            int(os.environ["SLURM_PROCID"]),
            W,
            row,
            route_name,
            part_name,
            int(os.environ.get("MASTER_PORT", "29500")),
            os.environ.get("KCP_TEST_RESULT_DIR"),
            int(os.environ.get("SLURM_LOCALID", "0")),
        )
        assert report["pass"], report
        return
    if torch.cuda.device_count() < W:
        pytest.skip(f"{W} CUDA devices required, {torch.cuda.device_count()} visible")
    with tempfile.TemporaryDirectory(prefix="cake_conv_kcp_nondet_host_state_") as tmp:
        result_dir = os.environ.get("KCP_TEST_RESULT_DIR") or tmp
        mp.start_processes(
            _spawn_entry,
            args=(W, row, route_name, part_name, _free_port(), result_dir),
            nprocs=W,
            join=True,
            start_method="spawn",
        )
        with open(os.path.join(result_dir, f"{tag}-{_row_id(row)}.json")) as fh:
            report = json.load(fh)
    assert report["pass"], report


def _case_id(case) -> str:
    return f"{_row_id(case[0])}-{case[1]}"


@pytest.mark.parametrize("case", CASES_GRAPH, ids=_case_id)
def test_caller_graph_outlives_the_host_cache(case) -> None:
    _launch(case[0], case[1], "caller_graph")


@pytest.mark.parametrize("case", CASES_STREAMS, ids=_case_id)
def test_one_context_on_two_streams(case) -> None:
    _launch(case[0], case[1], "two_streams")


@pytest.mark.parametrize("case", CASES_CLEAR, ids=_case_id)
def test_package_capture_survives_a_clear_inside_it(case) -> None:
    _launch(case[0], case[1], "clear_in_capture")
