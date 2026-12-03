# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION
"""The capture reserve of the ragged MoE grouped GEMM packages: the checks the deterministic and the
non-deterministic suites share (``tests/experimental/test_cake_moe_grouped_gemm_{det,nondet}_train_capture.py``).

A forward or data-gradient launch captured into a CUDA graph takes its scheduler workspace (``sched``)
from a per-device reserve set to its rest state outside any capture, so the graph records no set of it
(``cake_backend`` module docstring, capture reserve).

On the CPU:

* :func:`check_programs_rest`: every shipped program that takes ``sched`` (a scan of the package's
  generated kernel sources) either never writes it, or writes only its claim counters (words 0 and 1)
  and its retire counter (word 2) and has the last cluster to retire write the three rest words
  ``sched_rest`` back, with no early return;
* :func:`check_take`: with CPU stand-ins for the CUDA queries, a captured launch on the current device
  takes a ready workspace for good, later launches of the same capture on the same stream share it
  (another capture or another capture stream takes another), none is taken outside a capture or for
  another device or for a kind other than ``sched``, an empty reserve leaves the launch to set its own,
  and without cuda-python each captured launch takes its own;
* :func:`check_refill`: with CPU stand-ins for the CUDA events and the queue probe, the eager refill sets
  ``_CAPTURE_RESERVE_SIZE`` workspaces at their rest state at a time (non-overlapping, 256-byte aligned
  rows of one allocation), moves them to ready once their event completed, sets more below half the
  reserve, stops at ``_CAPTURE_RESERVE_LIMIT``, and probes them only with ``_CAPTURE_PROBED_SPLIT`` on the
  architectures of ``domain_split_archs``.

On a GPU (every output judged against the naive BF16 tier over the draws):

* :func:`check_capture`: a captured forward / data gradient (``[E]`` and ``m_indptr`` row tables) takes a
  reserved workspace, never the stream's kept one; each replay launches the kernels of an eager launch
  and no other (torch profiler: no set of ``sched`` in the graph), gives the eager bits and leaves the
  workspace at rest; a second graph takes another workspace;
* :func:`check_exhaustion`: with a reserve of two workspaces a third capture sets its own in the graph
  (its replays launch more kernels than an eager launch), and with no reserve every capture does; every
  replay gives the eager bits;
* :func:`check_shared`: a forward and a data gradient in one capture share one workspace where
  cuda-python gives the capture id, else take one each;
* :func:`check_probed_split`: with ``_CAPTURE_PROBED_SPLIT`` a captured probed data gradient passes the
  split probed for its reserved workspace (without it, the even split of the plan); the bits are the
  eager bits either way;
* :func:`check_other_device`: a capture on a second device takes that device's reserve;
* :func:`check_die_gate`: on an architecture of ``one_queue_fwd_capture_min_rows``, a forward call
  that plans ``capture_queue_split == "die_gated"`` passes the plan's split eager (the kernels of the
  call with the rule cleared, no queue probe), every cluster in queue 0 when captured on a reserved
  workspace whose probed split differs by at least ``one_queue_fwd_capture_min_pair_gap`` SM pairs
  (else the plan's split; with ``_CAPTURE_PROBED_SPLIT`` and without), the plan's split in the
  fallback (no ready workspace) and for another device, and the eager bits of the call with the
  rule cleared from every replay.

On the CPU, :func:`check_die_gate_arguments` checks the split such a launch passes (the plan's split
when it keeps its workspaces, else queue 0 alone where its workspace's split differs by at least the
gap) with stand-ins for the workspaces and their splits.
"""

from __future__ import annotations

import collections
import dataclasses
import itertools
import re
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.cake.test_helpers import cake_moe_device_slice as ds
from tests.cake.test_helpers.cake_moe_judge import OUTPUT_NAMES, judge_draws

ROW_OPS = ("fwd", "dgrad")
#: The row tables of a captured launch: ``offs[E]`` (the programs) and ``m_indptr[E + 1]`` from row 0
#: (their lead twins).
TABLES = ("offs", "m_indptr")
#: Group sizes (an empty group, a one-row group, sizes off the tile) and ``(N, K)`` of ``w [E, N, K]``:
#: the data gradient's weight is below ``domain_split_max_weight_elems``, so it probes its queue split
#: on the architectures of ``domain_split_archs``.
SIZES = (300, 0, 1, 700)
SHAPE = (1024, 512)
#: Captures of a reserve of two (:func:`check_exhaustion`).
SMALL_RESERVE = 2
#: Replays per graph and draw.
REPLAYS = 2
_KERNEL_SIGNATURE = re.compile(r"unsigned int\* __restrict__ sched, int c0, int c1\)")


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------


def fresh_reserve(monkeypatch, P: ds.Package) -> None:
    """No kept stream workspace, no queue probe, no capture reserve and no captured workspace at the
    start (all restored after the test)."""
    ds.fresh_stream_workspaces(monkeypatch, P)
    monkeypatch.setattr(P.cb, "_capture_reserves", {})
    monkeypatch.setattr(P.cb, "_capture_scheds", {})


def rest_words(P: ds.Package) -> list[int]:
    """The words of a scheduler workspace at rest."""
    c = P.constants
    rest = [int(v) for v in c["sched_rest"]]
    return rest + [0] * (int(c["sched_words"]) - len(rest))


def u32_words(t: torch.Tensor) -> list[int]:
    return [v & 0xFFFFFFFF for v in t.view(torch.int32).tolist()]


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype])


class _Case:
    """The operands of ``op`` over :data:`SIZES` and :data:`SHAPE` on ``device`` with the row table
    ``table``; :meth:`refill` writes a draw's values into the same tensors."""

    def __init__(self, op: str, table: str, device: torch.device, seed: int):
        self.op, self.table, self.device, self.seed = op, table, device, seed
        n, k = SHAPE
        rows = sum(SIZES)
        self.a = torch.empty(
            rows, k if op == "fwd" else n, dtype=torch.bfloat16, device=device
        )
        self.w = torch.empty(len(SIZES), n, k, dtype=torch.bfloat16, device=device)
        ends = torch.tensor(SIZES, dtype=torch.int32, device=device).cumsum(
            0, dtype=torch.int32
        )
        if table == "m_indptr":
            ends = torch.cat([torch.zeros(1, dtype=torch.int32, device=device), ends])
        self.rows = ends
        self.refill(seed)

    def refill(self, seed: int) -> None:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        scale = self.w.shape[2] ** -0.5
        a = torch.randn(self.a.shape, generator=gen, device=self.device)
        w = torch.randn(self.w.shape, generator=gen, device=self.device)
        self.a.copy_(a * scale if self.op == "fwd" else a)
        self.w.copy_(w * scale)

    def prepare(self, P: ds.Package):
        return P.prepare[self.op](self.a, self.w, self.rows)

    def judge(self, d, name: str, out: torch.Tensor) -> None:
        d.op(name, out, self.op, self.a, self.w, list(SIZES))


def record_workspaces(
    monkeypatch, P: ds.Package
) -> list[tuple[str, bool, torch.Tensor]]:
    """Every ``(kind, kept, buffer)`` the package's launches take from now on (``_launch_workspace``)."""
    recorded: list[tuple[str, bool, torch.Tensor]] = []
    original = P.cb._launch_workspace

    def recording(kind, device, index, kept, *rest):
        buffer = original(kind, device, index, kept, *rest)
        recorded.append((kind, kept, buffer))
        return buffer

    monkeypatch.setattr(P.cb, "_launch_workspace", recording)
    return recorded


def kernel_names(fn) -> collections.Counter:
    """The multiset of the names of the CUDA activities (kernels, memsets, copies) one call of ``fn``
    runs (torch profiler)."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return collections.Counter(
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    )


def require_profiled_kernels(device: torch.device) -> None:
    if not kernel_names(lambda: torch.ones(8, device=device).add_(1)):
        pytest.skip("the torch profiler records no CUDA kernels in this environment")


def capture(
    P: ds.Package, recorded, *launches, stream: torch.cuda.Stream | None = None
) -> tuple[torch.cuda.CUDAGraph, list[torch.Tensor]]:
    """A CUDA graph capturing ``launches`` in order (on ``stream``: torch's capture stream by default,
    which is on the device current when torch first made it), and the scheduler workspaces they
    took."""
    del recorded[:]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for launch in launches:
            launch.launch()
    torch.cuda.synchronize()
    taken = [buffer for kind, kept, buffer in recorded if kind == "sched"]
    assert taken and not any(kept for _, kept, _ in recorded), recorded
    return graph, taken


def stats(P: ds.Package, device: torch.device) -> dict[str, int]:
    return P.cb.capture_reserve_stats(device)


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


def check_programs_rest(P: ds.Package) -> None:
    """Every generated program that takes ``sched`` leaves it at its rest state (module docstring)."""
    rest = [int(v) for v in P.constants["sched_rest"]]
    assert len(rest) == 3 and len(rest) <= int(P.constants["sched_words"]), rest
    root = Path(P.cb.__file__).parent / "csrc"
    files = sorted(root.rglob("*_kernel.cu"))
    assert files, root
    takes = writers = 0
    for path in files:
        text = path.read_text()
        found = _KERNEL_SIGNATURE.search(text)
        if found is None:
            continue
        takes += 1
        body = text[found.end() :]
        name = path.name
        assert not re.search(r"\breturn\b", body), f"{name}: a return in the program"
        uses = re.findall(r"\(unsigned long long\)sched\b|\bsched\[|\bsched\b", body)
        assert all(u != "sched" for u in uses), (
            f"{name}: sched used other than indexed: {uses}"
        )
        atomics = re.findall(r"atomic(\w+)\(&sched\[([^\]]+)\], ([^)]+)\)", body)
        assert all(kind == "Add" for kind, _, _ in atomics), (name, atomics)
        reads = [a for a in atomics if a[2].strip() == "0"]
        adds = [a for a in atomics if a[2].strip() != "0"]
        assert all(a[2].strip() == "1" and a[1] in ("queue", "2") for a in adds), (
            name,
            adds,
        )
        assigned = re.findall(r"\bsched\[([^\]]+)\] = ([0-9]+)(?:ll|u)?;", body)
        stores = re.findall(r"\bsched\[[^\]]+\] *[-+*/|&^]?= ", body)
        assert len(stores) == len(assigned), (name, stores, assigned)
        if not adds:
            assert not assigned and not reads, (name, assigned, reads)
            continue
        writers += 1
        assert sorted((int(i), int(v)) for i, v in assigned) == list(enumerate(rest)), (
            name,
            assigned,
        )
        assert body.count("unsigned int retired = atomicAdd(&sched[2], 1);") == 1, name
        guard = body.index("if (retired == (unsigned int)num_clusters - 1) {")
        assert all(body.index(f"sched[{i}] = ") > guard for i in range(3)), name
        assert "num_clusters = clusters_x * gridDim.y * gridDim.z;" in body, name
    print(f"SCHED_REST programs={takes} writers={writers} files={len(files)}")
    assert takes > 0 and writers > 0, (takes, writers)


class _FakeCudart:
    """cuda-python's runtime as :func:`cake_backend._capture_id` uses it, reporting the capture
    ``state["capture"]`` on the stream ``state["stream"]``."""

    class cudaError_t:
        cudaSuccess = 0

    class cudaStreamCaptureStatus:
        cudaStreamCaptureStatusActive = 1

    def __init__(self, state: dict[str, Any]):
        self.state = state

    @staticmethod
    def cudaStream_t(handle):
        return handle

    def cudaStreamGetCaptureInfo(self, stream):
        assert stream == self.state["stream"]
        return (0, 1, self.state["capture"])


def check_take(P: ds.Package, monkeypatch) -> None:
    cb = P.cb
    fresh_reserve(monkeypatch, P)
    state = {"device": 0, "capturing": True, "stream": 77, "capture": 5}
    monkeypatch.setattr(cb, "_current_device", lambda: state["device"])
    monkeypatch.setattr(cb, "_current_stream_capturing", lambda: state["capturing"])
    monkeypatch.setattr(cb, "_current_raw_stream", lambda index: state["stream"])
    cudart = _FakeCudart(state)
    monkeypatch.setattr(cb, "_cudart", lambda: cudart)
    own = []
    monkeypatch.setattr(
        cb,
        "_rest_workspace",
        lambda kind, device, *rest: own.append(kind) or ("own", kind),
    )
    cuda0 = torch.device("cuda", 0)

    def counts():
        s = cb.capture_reserve_stats(cuda0)
        return s["ready"], s["taken"], s["shared"], s["fallback"]

    w = [torch.zeros(8, dtype=torch.int32) for _ in range(6)]
    with cb._CAPTURE_LOCK:
        cb._capture_reserve(0)["ready"].extend(w[:3])
    state["capturing"] = False
    assert cb._capture_sched(0) is None  # an eager launch
    state["capturing"] = True
    assert cb._capture_sched(1) is None  # a launch for another device
    assert counts() == (3, 0, 0, 0)
    first = cb._capture_sched(0)
    assert first is w[2] and counts() == (2, 1, 0, 0)
    assert cb._capture_sched(0) is first and counts() == (2, 1, 1, 0)
    state["capture"] = 6  # the next capture on the same stream
    assert cb._capture_sched(0) is w[1] and counts() == (1, 2, 1, 0)
    state["stream"] = 78  # another capture stream of that capture
    assert cb._capture_sched(0) is w[0] and counts() == (0, 3, 1, 0)
    state["capture"] = 7
    assert cb._capture_sched(0) is None and counts() == (0, 3, 1, 1)
    # Without cuda-python every captured launch takes its own.
    monkeypatch.setattr(cb, "_cudart", lambda: None)
    with cb._CAPTURE_LOCK:
        cb._capture_reserve(0)["ready"].extend(w[3:5])
    assert cb._capture_sched(0) is w[4] and cb._capture_sched(0) is w[3]
    assert counts() == (0, 5, 1, 1)
    # Through _launch_workspace: a captured sched takes a ready one; another kind, another device
    # and an empty reserve set their own.
    cpu = torch.device("cpu")
    with cb._CAPTURE_LOCK:
        cb._capture_reserve(0)["ready"].append(w[5])
    assert cb._launch_workspace("wave_sync", cpu, 0, False) == ("own", "wave_sync")
    assert cb._launch_workspace("sched", cpu, 1, False) == ("own", "sched")
    assert cb._launch_workspace("sched", cpu, 0, False) is w[5]
    assert cb._launch_workspace("sched", cpu, 0, False) == ("own", "sched")
    assert own == ["wave_sync", "sched", "sched"], own
    assert counts() == (0, 6, 1, 2)
    # The split of a reserved workspace: its probed split, or None.
    with cb._CAPTURE_LOCK:
        cb._capture_reserve(0)["splits"][w[5].data_ptr()] = (70, 78)
    assert cb._capture_split(w[5], 0) == (70, 78)
    assert cb._capture_split(w[4], 0) is None and cb._capture_split(w[5], 3) is None
    assert cb.capture_reserve_stats(cuda0)["probed"] == 1


#: The stand-in events :func:`check_refill` made, in order.
_EVENTS: list[_FakeEvent] = []


class _FakeEvent:
    def __init__(self, *args, **kwargs):
        self.done = False
        self.recorded = 0
        _EVENTS.append(self)

    def record(self, *args):
        self.recorded += 1

    def query(self):
        return self.done


class _FakeProbe:
    def __init__(self, split):
        self._split = split

    def split(self):
        return self._split


def check_refill(P: ds.Package, monkeypatch) -> None:
    cb = P.cb
    c = P.constants
    words = int(c["sched_words"])
    split_archs = list(c["domain_split_archs"])
    other = sorted(set(cb.SUPPORTED_COMPUTE_CAPABILITIES.values()) - set(split_archs))
    assert split_archs and other, (split_archs, other)
    monkeypatch.setattr(cb, "_CAPTURE_RESERVE_SIZE", 4)
    monkeypatch.setattr(cb, "_CAPTURE_RESERVE_LIMIT", 6)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(cb, "_cudart", lambda: None)
    probed: list[torch.Tensor] = []

    def start(sched, index):
        probed.append(sched)
        return _FakeProbe((3, 4) if len(probed) % 2 else None)

    monkeypatch.setattr(cb, "_start_queue_probe", start)
    cpu = torch.device("cpu")
    cuda0 = torch.device("cuda", 0)

    def counts():
        s = cb.capture_reserve_stats(cuda0)
        return s["ready"], s["pending"], s["carved"], s["probed"]

    for probe, arch in (
        (False, split_archs[0]),
        (True, split_archs[0]),
        (True, other[0]),
    ):
        fresh_reserve(monkeypatch, P)
        monkeypatch.setattr(cb, "_CAPTURE_PROBED_SPLIT", probe)
        monkeypatch.setattr(cb, "_device_facts", lambda index, arch=arch: (arch, 148))
        del probed[:]
        _EVENTS.clear()
        cb._refill_capture_reserve(cpu, 0)
        assert counts() == (0, 4, 4, 0) and len(_EVENTS) == 1
        assert _EVENTS[0].recorded == 1
        cb._refill_capture_reserve(cpu, 0)  # the set is pending: nothing more
        assert counts() == (0, 4, 4, 0) and len(_EVENTS) == 1
        _EVENTS[0].done = True
        cb._refill_capture_reserve(cpu, 0)
        expect_probed = probe and arch in split_archs
        assert counts() == (4, 0, 4, 2 if expect_probed else 0), (probe, arch)
        assert len(probed) == (4 if expect_probed else 0)
        reserve = cb._capture_reserves[0]
        ready = list(reserve["ready"])
        ptrs = sorted(t.data_ptr() for t in ready)
        for t in ready:
            assert t.dtype == torch.uint32 and t.is_contiguous() and t.numel() == words
            assert u32_words(t) == rest_words(P)
        assert all(
            b - a >= 4 * words and (b - a) % 256 == 0
            for a, b in itertools.pairwise(ptrs)
        )
        if expect_probed:
            assert sorted(reserve["splits"]) == sorted(
                t.data_ptr() for t in probed[::2]
            )
            assert all(cb._capture_split(t, 0) == (3, 4) for t in probed[::2])
            assert all(cb._capture_split(t, 0) is None for t in probed[1::2])
        cb._refill_capture_reserve(cpu, 0)  # at least half ready: nothing more
        assert counts()[:3] == (4, 0, 4)
        for _ in range(3):
            reserve["ready"].pop()
        cb._refill_capture_reserve(cpu, 0)  # below half: two more, up to the limit
        assert counts()[:3] == (1, 2, 6)
        _EVENTS[-1].done = True
        cb._refill_capture_reserve(cpu, 0)
        assert counts()[:3] == (3, 0, 6)
        del reserve["ready"][:]
        cb._refill_capture_reserve(cpu, 0)  # the limit is reached: nothing more
        assert counts()[:3] == (0, 0, 6) and len(_EVENTS) == 2


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


def _eager_and_replays(case, launch, graphs, name, d) -> None:
    """One draw: the eager launch, then every graph's replays, each into ``out`` refilled with NaN, give
    the eager bits; the replays are judged."""
    case.refill(d.seed)
    launch.out.fill_(float("nan"))
    want = bits(launch.launch()).clone()
    for index, graph in enumerate(graphs):
        for replay in range(REPLAYS):
            launch.out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            got = bits(launch.out)
            assert torch.equal(got, want), (
                f"graph {index} replay {replay}: {int((got != want).sum())} differ"
            )
    case.judge(d, name, launch.out)


def check_capture(
    P: ds.Package, op: str, table: str, monkeypatch, record_property
) -> None:
    device = ds.require(P, op)
    require_profiled_kernels(device)
    fresh_reserve(monkeypatch, P)
    case = _Case(op, table, device, seed=31)
    launch = case.prepare(P)
    for _ in range(2):  # the stream's workspaces (and its queue probe) first
        launch.launch()
    torch.cuda.synchronize()
    s = P.cb.fill_capture_reserve(device)
    assert s["ready"] >= 2 and s["fallback"] == 0, s
    kept = P.cb.stream_workspace("sched", device)
    assert kept is not None
    eager = kernel_names(launch.launch)
    recorded = record_workspaces(monkeypatch, P)
    graphs, taken = [], []
    for _ in range(2):
        graph, workspaces = capture(P, recorded, launch)
        graphs.append(graph)
        taken.append(workspaces)
    s = stats(P, device)
    assert s["taken"] == 2 and s["fallback"] == 0, s
    ptrs = [{t.data_ptr() for t in ws} for ws in taken]
    assert not ptrs[0] & ptrs[1] and kept.data_ptr() not in ptrs[0] | ptrs[1], ptrs
    for index, graph in enumerate(graphs):
        replay = kernel_names(graph.replay)
        assert replay == eager, (
            f"graph {index}: replay {dict(replay)} != eager {dict(eager)}"
        )
    print(
        f"CAPTURE {P.mode} {op} {table} stages={launch.stages} kernels={dict(eager)} stats={s}"
    )
    name = f"{OUTPUT_NAMES[op]}(replay)"

    def after():
        torch.cuda.synchronize()
        for ws in taken:
            for t in ws:
                assert u32_words(t) == rest_words(P), u32_words(t)[:4]
        assert u32_words(kept) == rest_words(P), u32_words(kept)[:4]

    judge_draws(
        record_property,
        lambda d: _eager_and_replays(
            case, launch, [graphs[0], graphs[1], graphs[0]], name, d
        ),
        seed=case.seed,
        then=after,
    )


def check_exhaustion(
    P: ds.Package, op: str, reserve: int, monkeypatch, record_property
) -> None:
    device = ds.require(P, op)
    require_profiled_kernels(device)
    fresh_reserve(monkeypatch, P)
    monkeypatch.setattr(P.cb, "_CAPTURE_RESERVE_SIZE", reserve)
    monkeypatch.setattr(P.cb, "_CAPTURE_RESERVE_LIMIT", reserve)
    case = _Case(op, "offs", device, seed=32)
    launch = case.prepare(P)
    for _ in range(2):
        launch.launch()
    torch.cuda.synchronize()
    s = P.cb.fill_capture_reserve(device)
    assert s["ready"] == s["carved"] == reserve, s
    eager = kernel_names(launch.launch)
    recorded = record_workspaces(monkeypatch, P)
    graphs = [capture(P, recorded, launch)[0] for _ in range(reserve + 1)]
    s = stats(P, device)
    assert s["taken"] == reserve and s["fallback"] == 1 and s["ready"] == 0, s
    launch.launch()  # an eager launch at the limit sets no more
    torch.cuda.synchronize()
    assert stats(P, device)["carved"] == reserve
    for index, graph in enumerate(graphs):
        replay = kernel_names(graph.replay)
        if index < reserve:
            assert replay == eager, (index, dict(replay), dict(eager))
        else:
            # The fallback sets its own workspace in the graph: more kernels, the eager ones included.
            assert not eager - replay and replay - eager, (
                index,
                dict(replay),
                dict(eager),
            )
    name = f"{OUTPUT_NAMES[op]}(replay)"
    judge_draws(
        record_property,
        lambda d: _eager_and_replays(case, launch, graphs, name, d),
        seed=case.seed,
    )


def check_shared(P: ds.Package, monkeypatch, record_property) -> None:
    device = ds.require(P, *ROW_OPS)
    fresh_reserve(monkeypatch, P)
    cases = [_Case(op, "offs", device, seed=33 + i) for i, op in enumerate(ROW_OPS)]
    launches = [case.prepare(P) for case in cases]
    for launch in launches:
        launch.launch()
        launch.launch()
    torch.cuda.synchronize()
    P.cb.fill_capture_reserve(device)
    recorded = record_workspaces(monkeypatch, P)
    graph, taken = capture(P, recorded, *launches)
    s = stats(P, device)
    shared = P.cb._cudart() is not None
    assert len(taken) == 2, taken
    if shared:
        assert taken[0] is taken[1] and s["taken"] == 1 and s["shared"] == 1, s
    else:
        assert taken[0].data_ptr() != taken[1].data_ptr() and s["taken"] == 2, s
    print(f"SHARED {P.mode} cuda_python={shared} stats={s}")

    def draw(d):
        want = []
        for case, launch in zip(cases, launches, strict=True):
            case.refill(_op_seed(d.seed, case.op))
            launch.out.fill_(float("nan"))
            want.append(bits(launch.launch()).clone())
        for launch in launches:
            launch.out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        for case, launch, w in zip(cases, launches, want, strict=True):
            assert torch.equal(bits(launch.out), w), case.op
            case.judge(d, f"{OUTPUT_NAMES[case.op]}(replay)", launch.out)

    judge_draws(record_property, draw, seed=cases[0].seed)


def _op_seed(seed: int, op: str) -> int:
    """The seed of ``op``'s operands in a draw of seed ``seed`` (distinct per op)."""
    return seed * 2 + ROW_OPS.index(op)


def _recording_launch(launch, calls):
    """``launch`` with every program entry wrapped to record ``(c0, c1, sched data pointer)`` of a launch
    that passes a queue split."""

    def wrap(item):
        entry, slots = item.entry, item.split_slots

        def recording(*args):
            if slots:
                calls.append(
                    (
                        int(args[slots[1]]),
                        int(args[slots[2]]),
                        args[slots[0]].data_ptr(),
                    )
                )
            return entry(*args)

        return dataclasses.replace(item, entry=recording)

    return dataclasses.replace(
        launch, launches=tuple(wrap(item) for item in launch.launches)
    )


def check_probed_split(P: ds.Package, monkeypatch, record_property) -> None:
    device = ds.require(P, "dgrad")
    arch = ds.arch_of(P, device)
    if (
        "dgrad" not in P.constants["domain_split_ops"]
        or arch not in P.constants["domain_split_archs"]
    ):
        pytest.skip(f"the data gradient passes the even split on {arch}")
    graphs, notes = [], []
    # Each pass starts a fresh reserve; the earlier pass's reserve stays referenced here, as the
    # package keeps its own for the process, so the memory its graph replays on is never reused.
    reserves = []
    case = _Case("dgrad", "offs", device, seed=34)
    recorded = record_workspaces(monkeypatch, P)
    for probe in (True, False):
        fresh_reserve(monkeypatch, P)
        reserves.append(P.cb._capture_reserves)
        monkeypatch.setattr(P.cb, "_CAPTURE_PROBED_SPLIT", probe)
        launch = case.prepare(P)
        assert launch.plan["queue_split"] == "probed", launch.plan
        even = (int(launch.plan["c0"]), int(launch.plan["c1"]))
        for _ in range(2):
            launch.launch()
        torch.cuda.synchronize()
        s = P.cb.fill_capture_reserve(device)
        calls: list[tuple[int, int, int]] = []
        wrapped = _recording_launch(launch, calls)
        graph, taken = capture(P, recorded, wrapped)
        assert len(calls) == len(taken) >= 1, (calls, taken)
        for (c0, c1, ptr), t in zip(calls, taken, strict=True):
            assert ptr == t.data_ptr()
            split = P.cb._capture_split(t, device.index)
            if probe:
                assert (c0, c1) == (split if split is not None else even), (
                    c0,
                    c1,
                    split,
                    even,
                )
            else:
                assert split is None and (c0, c1) == even, (c0, c1, split, even)
        notes.append(f"probe={probe} probed={s['probed']} calls={calls} even={even}")
        graphs.append((launch, graph))
    print(f"PROBED {P.mode} {arch} " + " | ".join(notes))
    name = "dX(replay)"

    def draw(d):
        for launch, graph in graphs:
            _eager_and_replays(case, launch, [graph], name, d)

    judge_draws(record_property, draw, seed=case.seed)


def check_other_device(P: ds.Package, op: str, monkeypatch, record_property) -> None:
    ds.require(P, op)
    if torch.cuda.device_count() < 2:
        pytest.skip("one CUDA device")
    first, second = torch.device("cuda", 0), torch.device("cuda", 1)
    if torch.cuda.get_device_capability(second) != torch.cuda.get_device_capability(
        first
    ):
        pytest.skip("the second device is another architecture")
    fresh_reserve(monkeypatch, P)
    before = stats(P, first)
    with torch.cuda.device(second):
        case = _Case(op, "offs", second, seed=35)
        launch = case.prepare(P)
        for _ in range(2):
            launch.launch()
        torch.cuda.synchronize(second)
        P.cb.fill_capture_reserve(second)
        recorded = record_workspaces(monkeypatch, P)
        graph, taken = capture(P, recorded, launch, stream=torch.cuda.Stream(second))
    assert all(t.device == second for t in taken), [t.device for t in taken]
    assert stats(P, second)["taken"] == 1 and stats(P, first) == before, (
        stats(P, second),
        before,
    )
    name = f"{OUTPUT_NAMES[op]}(replay)"

    def draw(d):
        with torch.cuda.device(second):
            _eager_and_replays(case, launch, [graph], name, d)

    judge_draws(record_property, draw, seed=case.seed)


# ---------------------------------------------------------------------------  # O13D(g80)
# Captured one claim queue (one_queue_fwd_capture)  # O13D(g80)
# ---------------------------------------------------------------------------  # O13D(g80)

#: The forward calls of the captured one claim queue: rows (at least the floor of  # O13D(g80)
#: ``one_queue_fwd_capture_min_rows``), groups (balanced), N and K.  # O13D(g80)
CAPTURE_ONE_QUEUE_SHAPE = (131072, 32, 4096, 1024)  # O13D(g80)


def _gate_rule(P: ds.Package) -> tuple[str, int, int] | None:  # O13D(g80)
    """``(architecture, rows, gap)`` of the first architecture of
    ``one_queue_fwd_capture_min_rows``, or None."""
    c = P.constants  # O13D(g80)
    for arch, floor in c["one_queue_fwd_capture_min_rows"].items():  # O13D(g80)
        gap = int(c["one_queue_fwd_capture_min_pair_gap"][arch])  # O13D(g80)
        return arch, int(floor), gap  # O13D(g80)
    return None  # O13D(g80)


def _split_args(P: ds.Package, launch, args) -> tuple[int, int]:  # O13D(g80)
    """``(c0, c1)`` among the arguments ``args`` of the one launch of ``launch``."""
    plan_args = P.jit.PROGRAMS[launch.launches[0].program]["arg_plan"]  # O13D(g80)
    names = [arg for _kind, arg in plan_args]  # O13D(g80)
    return int(args[names.index("c0")]), int(args[names.index("c1")])  # O13D(g80)


def check_die_gate_arguments(P: ds.Package, monkeypatch) -> None:  # O13D(g80)
    """On the CPU (meta tensors, :func:`cake_moe_device_slice.fake_device` on the first
    architecture of ``one_queue_fwd_capture_min_rows``): a die-gated forward launch passes the
    plan's split when it keeps its workspaces (eager on the current device; the probed split of
    a kept workspace is never read for it), and otherwise every cluster in queue 0 where the
    split of its scheduler workspace (``_capture_split``) differs by at least the gap, in either
    order, and the plan's split where it differs by less or where the workspace has none (not
    reserved: none ready, another device).  The same call one row below the floor and with the
    rule cleared passes the plan's split in every case."""
    cb, c = P.cb, P.constants  # O13D(g80)
    rule = _gate_rule(P)  # O13D(g80)
    assert rule is not None, c["one_queue_fwd_capture_min_rows"]  # O13D(g80)
    arch, floor, gap = rule  # O13D(g80)
    ds.fake_device(monkeypatch, P, arch, 152)  # O13D(g80)
    state: dict[str, Any] = {"kept": True, "split": None}  # O13D(g80)
    workspace = object()  # O13D(g80)

    def launch_workspace(kind, device, index, kept, *rest):  # O13D(g80)
        return workspace if kind == "sched" else (kind, kept)  # O13D(g80)

    def capture_split(sched, index):  # O13D(g80)
        assert sched is workspace and not state["kept"], (sched, state)  # O13D(g80)
        return state["split"]  # O13D(g80)

    def probed(*args):  # O13D(g80)
        raise AssertionError("a kept workspace's probed split")  # O13D(g80)

    def keeps(index):  # O13D(g80)
        return state["kept"]  # O13D(g80)

    monkeypatch.setattr(cb, "_keeps_workspaces", keeps)  # O13D(g80)
    monkeypatch.setattr(cb, "_launch_workspace", launch_workspace)  # O13D(g80)
    monkeypatch.setattr(cb, "_capture_split", capture_split)  # O13D(g80)
    monkeypatch.setattr(cb, "_probed_queue_split", probed)  # O13D(g80)
    _rows, groups, n, k = CAPTURE_ONE_QUEUE_SHAPE  # O13D(g80)
    meta = torch.device("meta")  # O13D(g80)

    def call(rows):  # O13D(g80)
        x = torch.empty(rows, k, dtype=torch.bfloat16, device=meta)  # O13D(g80)
        w = torch.empty(groups, n, k, dtype=torch.bfloat16, device=meta)  # O13D(g80)
        offs = torch.empty(groups, dtype=torch.int32, device=meta)  # O13D(g80)
        return P.prepare["fwd"](x, w, offs)  # O13D(g80)

    gated, below = call(floor), call(floor - 1)  # O13D(g80)
    with monkeypatch.context() as off:  # O13D(g80)
        off.setitem(c, "one_queue_fwd_capture_min_rows", {})  # O13D(g80)
        plain = call(floor)  # O13D(g80)
    assert gated.plan.get("capture_queue_split") == "die_gated", gated.plan  # O13D(g80)
    assert len(gated.launches) == 1 and gated.launches[0].capture_slots  # O13D(g80)
    for other in (below, plain):  # O13D(g80)
        assert "capture_queue_split" not in other.plan, other.plan  # O13D(g80)
    clusters = int(gated.plan["clusters"])  # O13D(g80)
    even = (int(gated.plan["c0"]), int(gated.plan["c1"]))  # O13D(g80)
    assert even == (clusters // 2, clusters - clusters // 2), gated.plan  # O13D(g80)
    one, big = (clusters, 0), 40  # O13D(g80)
    cases = (  # (kept, split of the workspace, the gated launch's split)  # O13D(g80)
        (True, (big, big - gap), even),  # O13D(g80)
        (False, (big, big - gap), one),  # O13D(g80)
        (False, (big - gap, big), one),  # O13D(g80)
        (False, (big, big - gap - 1), one),  # O13D(g80)
        (False, (big, big - gap + 1), even),  # O13D(g80)
        (False, (big - 2, big - 2), even),  # O13D(g80)
        (False, None, even),  # O13D(g80)
    )  # O13D(g80)
    for kept, split, want in cases:  # O13D(g80)
        state.update(kept=kept, split=split)  # O13D(g80)
        what = (kept, split)  # O13D(g80)
        pairs = ((gated, want), (below, even), (plain, even))  # O13D(g80)
        for launch, expect in pairs:  # O13D(g80)
            args = launch._arguments(launch.launches[0])  # O13D(g80)
            assert _split_args(P, launch, args) == expect, (what, expect)  # O13D(g80)
    print(f"CAPTURE_ONE_QUEUE_ARGS {P.mode} {arch} gap={gap}")  # O13D(g80)


def _recording_split(P: ds.Package, launch, calls):  # O13D(g80)
    """``launch`` with every program entry wrapped to record ``(c0, c1, sched data
    pointer)`` of each launch (the argument positions of its program)."""

    def wrap(item):  # O13D(g80)
        plan_args = P.jit.PROGRAMS[item.program]["arg_plan"]  # O13D(g80)
        names = [arg for _kind, arg in plan_args]  # O13D(g80)
        at = [names.index(arg) for arg in ("c0", "c1", "sched")]  # O13D(g80)
        entry = item.entry  # O13D(g80)

        def recording(*args):  # O13D(g80)
            c0, c1, sched = (args[i] for i in at)  # O13D(g80)
            calls.append((int(c0), int(c1), sched.data_ptr()))  # O13D(g80)
            return entry(*args)  # O13D(g80)

        return dataclasses.replace(item, entry=recording)  # O13D(g80)

    launches = tuple(wrap(item) for item in launch.launches)  # O13D(g80)
    return dataclasses.replace(launch, launches=launches)  # O13D(g80)


def _gate_operands(device: torch.device, rows: int):  # O13D(g80)
    """``(x, w, offs)`` of :data:`CAPTURE_ONE_QUEUE_SHAPE` with ``rows`` rows on
    ``device`` (balanced groups, BF16 normal draws scaled by ``1 / sqrt(K)``)."""
    _rows, groups, n, k = CAPTURE_ONE_QUEUE_SHAPE  # O13D(g80)
    gen = torch.Generator(device=device).manual_seed(36)  # O13D(g80)
    scale = k**-0.5  # O13D(g80)
    x = torch.randn(rows, k, generator=gen, device=device).mul_(scale)  # O13D(g80)
    w = torch.randn(groups, n, k, generator=gen, device=device).mul_(scale)  # O13D(g80)
    sizes = [rows // groups + (e < rows % groups) for e in range(groups)]  # O13D(g80)
    offs = torch.tensor(sizes, dtype=torch.int32, device=device)  # O13D(g80)
    offs = offs.cumsum(0, dtype=torch.int32)  # O13D(g80)
    return x.to(torch.bfloat16), w.to(torch.bfloat16), offs  # O13D(g80)


def check_die_gate(P: ds.Package, monkeypatch, record_property) -> None:  # O13D(g80)
    """GPU, on an architecture of ``one_queue_fwd_capture_min_rows``: a forward call of
    :data:`CAPTURE_ONE_QUEUE_SHAPE` plans ``capture_queue_split == "die_gated"`` with the wide
    tile and the stages of the call with the rule cleared.  Eager, it passes the plan's split,
    launches the kernels of the call with the rule cleared (no queue probe) and gives its bits.
    Captured after ``fill_capture_reserve`` (with ``_CAPTURE_PROBED_SPLIT`` and without), it
    takes a reserved workspace and passes every cluster to queue 0 where that workspace's
    probed split differs by at least ``one_queue_fwd_capture_min_pair_gap`` SM pairs, else the
    plan's split; captured with no ready workspace (the fallback), and launched for another
    device (with two devices of the architecture), it passes the plan's split.  Every replay
    gives the eager bits of the call with the rule cleared."""
    device = ds.require(P, "fwd")  # O13D(g80)
    arch = ds.arch_of(P, device)  # O13D(g80)
    c = P.constants  # O13D(g80)
    floor = c["one_queue_fwd_capture_min_rows"].get(arch)  # O13D(g80)
    if floor is None:  # O13D(g80)
        pytest.skip(f"no captured one claim queue on {arch}")  # O13D(g80)
    require_profiled_kernels(device)  # O13D(g80)
    gap = int(c["one_queue_fwd_capture_min_pair_gap"][arch])  # O13D(g80)
    rows = max(CAPTURE_ONE_QUEUE_SHAPE[0], int(floor))  # O13D(g80)
    wide_n = int(c["wide_block_n"])  # O13D(g80)
    x, w, offs = _gate_operands(device, rows)  # O13D(g80)
    with monkeypatch.context() as off:  # O13D(g80)
        off.setitem(c, "one_queue_fwd_capture_min_rows", {})  # O13D(g80)
        plain = P.prepare["fwd"](x, w, offs)  # O13D(g80)
    plain.launch()  # O13D(g80)
    plain_split = (int(plain.plan["c0"]), int(plain.plan["c1"]))  # O13D(g80)
    notes = []  # O13D(g80)

    def replays(graph, launch, what):  # O13D(g80)
        for replay in range(REPLAYS):  # O13D(g80)
            launch.out.fill_(float("nan"))  # O13D(g80)
            graph.replay()  # O13D(g80)
            torch.cuda.synchronize()  # O13D(g80)
            label = f"{what} replay {replay}"  # O13D(g80)
            ds.assert_same_bits(launch.out, plain.out, label)  # O13D(g80)

    for probe in (True, False):  # O13D(g80)
        fresh_reserve(monkeypatch, P)  # O13D(g80)
        monkeypatch.setattr(P.cb, "_CAPTURE_PROBED_SPLIT", probe)  # O13D(g80)
        one = P.prepare["fwd"](x, w, offs)  # O13D(g80)
        assert one.plan.get("capture_queue_split") == "die_gated", one.plan  # O13D(g80)
        assert int(one.plan["tile_n"]) == wide_n, one.stages  # O13D(g80)
        assert one.stages == plain.stages, (one.stages, plain.stages)  # O13D(g80)
        clusters = int(one.plan["clusters"])  # O13D(g80)
        even = (int(one.plan["c0"]), int(one.plan["c1"]))  # O13D(g80)
        assert even == plain_split, one.plan  # O13D(g80)
        calls: list[tuple[int, int, int]] = []  # O13D(g80)
        recording = _recording_split(P, one, calls)  # O13D(g80)
        for _ in range(2):  # the stream's workspaces first  # O13D(g80)
            recording.launch()  # O13D(g80)
        torch.cuda.synchronize()  # O13D(g80)
        assert calls and all(call[:2] == even for call in calls), calls  # O13D(g80)
        ds.assert_same_bits(one.out, plain.out, f"eager probe={probe}")  # O13D(g80)
        s = P.cb.fill_capture_reserve(device)  # O13D(g80)
        assert s["ready"] >= 1 and s["fallback"] == 0, s  # O13D(g80)
        eager, ref = kernel_names(one.launch), kernel_names(plain.launch)  # O13D(g80)
        assert eager == ref, (dict(eager), dict(ref))  # O13D(g80)
        assert not any("probe" in name for name in eager), dict(eager)  # O13D(g80)
        recorded = record_workspaces(monkeypatch, P)  # O13D(g80)
        del calls[:]  # O13D(g80)
        graph, taken = capture(P, recorded, recording)  # O13D(g80)
        assert len(calls) == len(taken) == 1, (calls, taken)  # O13D(g80)
        (c0, c1, ptr), t = calls[0], taken[0]  # O13D(g80)
        split = P.cb._capture_split(t, device.index)  # O13D(g80)
        gated = split is not None and abs(split[0] - split[1]) >= gap  # O13D(g80)
        expect = (clusters, 0) if gated else even  # O13D(g80)
        assert ptr == t.data_ptr() and (c0, c1) == expect, (c0, c1, split)  # O13D(g80)
        assert probe or split is None, split  # O13D(g80)
        assert stats(P, device)["taken"] == 1, stats(P, device)  # O13D(g80)
        replays(graph, one, f"probe={probe} split={split}")  # O13D(g80)
        notes.append(f"probe={probe} split={split} passed={(c0, c1)}")  # O13D(g80)
        del graph  # O13D(g80)
    # The fallback: an empty reserve (no eager launch since), a workspace set in the graph.  # O13D(g80)
    fresh_reserve(monkeypatch, P)  # O13D(g80)
    one = P.prepare["fwd"](x, w, offs)  # O13D(g80)
    calls = []  # O13D(g80)
    recorded = record_workspaces(monkeypatch, P)  # O13D(g80)
    graph, taken = capture(P, recorded, _recording_split(P, one, calls))  # O13D(g80)
    assert stats(P, device)["fallback"] == 1, stats(P, device)  # O13D(g80)
    assert [call[:2] for call in calls] == [even], (calls, even)  # O13D(g80)
    replays(graph, one, "fallback")  # O13D(g80)
    notes.append(f"fallback passed={calls[0][:2]}")  # O13D(g80)
    del graph  # O13D(g80)
    notes.append(_other_device_split(P, x, w, offs, device))  # O13D(g80)
    line = " | ".join(notes)  # O13D(g80)
    print(f"CAPTURE_ONE_QUEUE {P.mode} {arch} gap={gap} {line}")  # O13D(g80)
    record_property("capture_one_queue", notes)  # O13D(g80)


def _other_device_split(P: ds.Package, x, w, offs, device) -> str:  # O13D(g80)
    """A launch for a second device of the architecture of ``device`` (issued with ``device``
    current) passes the plan's split and gives the bits of a launch on that device; a note."""
    if torch.cuda.device_count() < 2:  # O13D(g80)
        return "other_device=none"  # O13D(g80)
    second = torch.device("cuda", 1 if device.index != 1 else 0)  # O13D(g80)
    capability = torch.cuda.get_device_capability  # O13D(g80)
    if capability(second) != capability(device):  # O13D(g80)
        return "other_device=other_architecture"  # O13D(g80)
    x2, w2, offs2 = x.to(second), w.to(second), offs.to(second)  # O13D(g80)
    with torch.cuda.device(second):  # O13D(g80)
        launch = P.prepare["fwd"](x2, w2, offs2)  # O13D(g80)
        want = bits(launch.launch()).clone()  # O13D(g80)
        torch.cuda.synchronize(second)  # O13D(g80)
    key = launch.plan.get("capture_queue_split")  # O13D(g80)
    assert key == "die_gated", launch.plan  # O13D(g80)
    even = (int(launch.plan["c0"]), int(launch.plan["c1"]))  # O13D(g80)
    calls: list[tuple[int, int, int]] = []  # O13D(g80)
    launch.out.fill_(float("nan"))  # O13D(g80)
    with torch.cuda.device(device):  # O13D(g80)
        _recording_split(P, launch, calls).launch()  # O13D(g80)
    torch.cuda.synchronize(second)  # O13D(g80)
    assert [call[:2] for call in calls] == [even], (calls, even)  # O13D(g80)
    assert torch.equal(bits(launch.out), want), "another device"  # O13D(g80)
    return f"other_device={second} passed={calls[0][:2]}"  # O13D(g80)
