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

The multi-process cases of the context-parallel (KCP) suites of ``cake_pplx.cake_fmha_nondet_train_kcp`` and
``cake_pplx.cake_fmha_det_train_kcp``: one process per rank (``torch.multiprocessing`` spawn on this node), one
process group through a ``file://`` store in a temporary directory; gloo on the host for the engine cases, NCCL with
one GPU per rank for the device cases.  The ``SLURM_*`` variables are removed from the environment the ranks inherit
(and restored after), so a launcher's task variables do not reach the ranks' process groups.

Each payload names its module by ``"mode"`` (``"nondet"`` when absent); :class:`Route` gives the mode's entries under
mode-free names, so one worker serves both modules.  A ``det`` payload sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` in
each rank before it touches the device, and the device workers run the ``det`` route's calls under
``torch.use_deterministic_algorithms(True)``.  Each rank runs one worker of :data:`WORKERS` and saves its result, or
its traceback, with ``torch.save``; :func:`spawn` returns every rank's result and the failures.  A failing rank aborts
its process group (the other ranks may wait in a collective it never joins), and ``torch.multiprocessing`` then stops
the others.

A case names its split by ``"split"`` (``"keys"`` when absent; ``"heads"`` is the head split) and the head split's
private head groups by ``"G"`` (``_kcp_test_knobs["head_groups"]``, given only when the case has it); a case without
``"kv_backward"`` takes the facade's default (``"regather"`` for the key split, ``"keep"`` for the head split).

Workers:

* ``"engine"`` (gloo): the cases of ``test_cake_fmha_<mode>_train_kcp_engine.py``, the host alert case of the nondet
  ``..._bits.py`` and the host deterministic-algorithms case of the det ``..._bits.py``, with the exact fake steps of
  ``cake_fmha_kcp_fake.py``; each case returns its rank's outputs, the collectives it issued (a head-split case also
  the engine's marks and the waits among them), the fake calls, the warnings, the backward node order and the spied
  gradients.  A head-split case is ``{"unsupported": reason}`` when gloo cannot run its FP32 all-to-all (probed only
  when the batch holds one).
* ``"naive"`` (NCCL): the 32-draw judge of ``..._naive.py``.  Every rank draws the whole sequence on the host from the
  draw's seed, runs one training step of its tokens (``attn_forward`` = the route's PyTorch cuDNN helper, the
  single-rank backward of the mode), and rank 0 judges the whole ``out``, ``lse``, ``dq``, ``dk``, ``dv`` against the
  FP64 oracle beside the naive BF16 tier (``tests/cake_naive.py``): ``out`` and ``lse`` against the FP64 forward of
  the sequence, ``dq``, ``dk``, ``dv`` against the FP64 backward formula of the family's judge
  (``cake_fmha_naive.backward_outputs``) on the route's own ``out`` and ``lse``.  Rank 0 also records, without a
  verdict, the plain single-GPU route on the whole sequence (the cuDNN helper, then the mode's single-rank backward)
  against its own oracle, and the ratio.
* ``"order"`` (NCCL): the backward node order of one layer with real projections, CUDA events at the reduction issue
  (the head split: the ``dK`` / ``dV`` all-to-all issue), the query path's prehooks and the start node (recorded),
  whether the last piece's reductions were still running when the query path's GEMM node started (recorded), and the
  device memory after the forward with ``"regather"`` and ``"keep"`` (the head split: both layouts).
* ``"alert"`` (NCCL, nondet): ``torch.use_deterministic_algorithms`` on the real backward.
* ``"bits"`` (NCCL, det): run-to-run bits of every output, and the documented invariances, under
  ``torch.use_deterministic_algorithms(True)``, with the errors and warnings and the outputs' SHA-256 of every run;
  for a head-split case also rank 0's comparison of the outputs with the single-rank calls on each head group.
* ``"refusals"`` (NCCL): CUDA-graph capture, and a stream other than the start's (attention entries), the forward's
  (explicit backward start) or the backward start's (explicit finish).
"""

from __future__ import annotations

import contextlib
import datetime
import gc
import hashlib
import importlib
import os
import statistics
import tempfile
import time
import traceback
import types
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.cake.test_helpers import cake_fmha_kcp_fake as fake
from tests.cake.test_helpers.cake_package import cake_package

MODES = ("nondet", "det")
# the context's default dK / dV reduction per mode (the det module has the all-to-all only)
DEFAULT_REDUCE = {"nondet": "reduce_scatter", "det": "all_to_all"}
# the cuBLAS workspace setting of the det runs (set before the device is touched)
DET_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
# The deterministic-algorithms alert of the nondet route's autograd entry and of its explicit backward (PyTorch's
# wording); the alert also names the det module.
ALERT = "cake_fmha_nondet_kcp does not have a deterministic implementation"
EXPLICIT_ALERT = "cake_fmha_nondet_train_kcp_backward_start does not have a deterministic implementation"
SINGLE_RANK_ALERT = "cake_fmha_nondet_train_backward does not have a deterministic implementation"
DET_MODULE = "cake_pplx.cake_fmha_det_train_kcp"


def facade(mode: str) -> str:
    return f"cake_pplx.cake_fmha_{mode}_train_kcp"


def package(mode: str) -> str:
    return f"cake_pplx._backends.cake_fmha_{mode}_train_kcp"


class Route:
    """The entries of one mode's KCP facade under mode-free names (``build_context``, ``start``, ``attention``,
    ``gather_start`` ...), its engine module and the single-rank backward of the mode."""

    ENTRIES = (
        "build_context",
        "local_positions",
        "pieces",
        "workspace_bytes",
        "comm_bytes",
        "start",
        "gather_start",
        "forward",
        "backward_start",
        "backward_finish",
        "torch_cudnn_forward",
    )

    def __init__(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.api = importlib.import_module(facade(mode))
        self.engine = importlib.import_module(f"{package(mode)}.cake_kcp")
        for name in self.ENTRIES:
            setattr(self, name, getattr(self.api, f"cake_fmha_{mode}_train_kcp_{name}"))
        self.attention = getattr(self.api, f"cake_fmha_{mode}_kcp")
        cls = f"CakeFMHA{mode.capitalize()}Kcp"
        self.start_function = getattr(self.engine, f"{cls}StartFunction")
        self.attention_function = getattr(self.engine, f"{cls}AttentionFunction")

    def entry(self, suffix: str) -> str:
        """The public name ``cake_fmha_<mode>_train_kcp_<suffix>``."""
        return f"cake_fmha_{self.mode}_train_kcp_{suffix}"

    def single_rank_backward(self) -> Callable[..., Any]:
        """The mode's single-rank backward through its facade (the plain route of the naive cases)."""
        module = importlib.import_module(f"cake_pplx.cake_fmha_{self.mode}_train")
        return getattr(module, f"cake_fmha_{self.mode}_train_backward")

    def algorithms(self) -> Any:
        """The deterministic algorithms of a ``det`` run (none for ``nondet``), for the route's calls."""
        return deterministic_algorithms() if self.mode == "det" else contextlib.nullcontext()


@contextlib.contextmanager
def deterministic_algorithms(enabled: bool = True, warn_only: bool = False):
    """``torch.use_deterministic_algorithms(enabled, warn_only=warn_only)`` inside the block, the prior setting
    after."""
    prior = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])


def _mode(payload: Any) -> str:
    return payload.get("mode", "nondet") if isinstance(payload, dict) else "nondet"


# ----------------------------------------------------------------------------------------------------------------
# Spawning


class Spawned(NamedTuple):
    """Every rank's result (``None`` for a rank that failed or saved nothing) and the failures."""

    results: list[Any]
    failures: list[str]


@contextlib.contextmanager
def _without_slurm():
    saved = {key: value for key, value in os.environ.items() if key.startswith("SLURM_")}
    for key in saved:
        del os.environ[key]
    try:
        yield
    finally:
        os.environ.update(saved)


def _abort() -> None:
    from torch.distributed import distributed_c10d  # noqa: PLC0415

    abort = getattr(distributed_c10d, "_abort_process_group", None)
    if abort is not None:
        abort()


def _entry(rank: int, world: int, worker: str, payload: Any, rdzv: str, tmp: str, backend: str, timeout: float) -> None:
    for key in [key for key in os.environ if key.startswith("SLURM_")]:
        del os.environ[key]
    if _mode(payload) == "det":  # before the device is touched: cuBLAS reads it when it starts
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = DET_CUBLAS_WORKSPACE_CONFIG
    device = None
    kwargs: dict[str, Any] = {}
    if backend == "nccl":
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        kwargs["device_id"] = device
    else:
        torch.set_num_threads(1)
    path = os.path.join(tmp, f"rank{rank}.pt")
    dist.init_process_group(
        backend,
        init_method=rdzv,
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=timeout),
        **kwargs,
    )
    try:
        result = WORKERS[worker](rank, world, payload, device)
        torch.save({"ok": True, "result": result}, path)
        dist.barrier()
    except BaseException:
        torch.save({"ok": False, "error": traceback.format_exc()}, path)
        # abort, not a graceful destroy: the other ranks may wait in a collective this rank never joins
        _abort()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def spawn(worker: str, world: int, payload: Any, *, backend: str, timeout: float = 900.0) -> Spawned:
    """Run ``WORKERS[worker](rank, world, payload, device)`` on ``world`` spawned ranks of one ``backend`` group
    (``"gloo"``: host tensors; ``"nccl"``: GPU ``rank`` each) and return every rank's result and the failures."""
    if worker not in WORKERS:
        raise ValueError(f"worker must be one of {sorted(WORKERS)}, got {worker!r}")
    failures: list[str] = []
    results: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="cake_fmha_kcp_") as tmp:
        rdzv = "file://" + os.path.join(tmp, "store")
        with _without_slurm():
            try:
                mp.start_processes(
                    _entry,
                    args=(world, worker, payload, rdzv, tmp, backend, timeout),
                    nprocs=world,
                    join=True,
                    start_method="spawn",
                )
            except Exception as error:  # a rank failed: its own record below carries the traceback
                failures.append(f"{type(error).__name__}: {error}")
        for rank in range(world):
            path = os.path.join(tmp, f"rank{rank}.pt")
            if not os.path.exists(path):
                results.append(None)
                failures.append(f"rank {rank}: no result (stopped before it saved one)")
                continue
            record = torch.load(path, weights_only=False)
            if record["ok"]:
                results.append(record["result"])
            else:
                results.append(None)
                failures.append(f"rank {rank}:\n{record['error']}")
    return Spawned(results, failures)


def gpu_skip_reason(world: int, mode: str = "nondet") -> str | None:
    """Why the device cases of ``world`` ranks cannot run here, or None: CUDA and NCCL, ``world`` visible GPUs of an
    exported architecture of the mode's single-rank package, its ``build.json``, and PyTorch's cuDNN attention op."""
    if not torch.cuda.is_available():
        return "CUDA is not available"
    if not (dist.is_available() and dist.is_nccl_available()):
        return "torch.distributed with NCCL is not available"
    count = torch.cuda.device_count()
    if count < world:
        return f"{world} CUDA devices required, {count} visible"
    backend = cake_package(f"cake.cake_fmha_{mode}_train", "cake_backend")
    capability = torch.cuda.get_device_capability(0)
    if backend.arch_for_capability(capability) is None:
        return f"compute capability {capability} is not an exported target {tuple(backend.ARCHES)}"
    jit = cake_package(f"cake.cake_fmha_{mode}_train", "cake_jit")
    if not (Path(jit.__file__).resolve().parent / "build.json").is_file():
        return "the single-rank package has no build.json yet (not exported)"
    if not hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention"):
        return "this PyTorch has no aten._scaled_dot_product_cudnn_attention (the attn_forward of the device cases)"
    return None


def prebuild_single_rank(mode: str = "nondet") -> None:
    """Build or load the mode's single-rank libraries of GPU 0's architecture once, before the ranks start."""
    backend = cake_package(f"cake.cake_fmha_{mode}_train", "cake_backend")
    for spec in backend.specs_for_arch(backend.device_arch(0)):
        spec.build_and_load()


def host_skip_reason() -> str | None:
    """Why the host (gloo) cases cannot run here, or None."""
    if not (dist.is_available() and dist.is_gloo_available()):
        return "torch.distributed with gloo is not available"
    return None


# ----------------------------------------------------------------------------------------------------------------
# Collective log


def _nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


class _LoggedWork:
    """A collective's Work whose wait is recorded in ``log.waited``: ``(i, m)``, ``i`` the collective's index in
    ``log.records``, ``m`` the marks recorded before the wait."""

    def __init__(self, work: Any, log: CollectiveLog, index: int) -> None:
        self._work = work
        self._log = log
        self._index = index

    def __getattr__(self, name: str) -> Any:
        return getattr(self._work, name)

    def wait(self, *args: Any, **kwargs: Any) -> Any:
        self._log.waited.append((self._index, len(self._log.marks)))
        return self._work.wait(*args, **kwargs)


class CollectiveLog:
    """Records every all-gather, reduce-scatter and all-to-all the engine issues (it calls them through the
    ``torch.distributed`` module): per call the phase set by the caller, the kind and the payload bytes.  With
    :meth:`mark` as the context's ``marks`` knob, also the engine's marks in ``marks``: ``(name, n)``, ``n`` the
    collectives recorded before the mark; with ``waits``, also each Work's wait in ``waited`` (:class:`_LoggedWork`)."""

    NAMES = {
        "all_gather_into_tensor": "all_gather",
        "reduce_scatter_tensor": "reduce_scatter",
        "all_to_all_single": "all_to_all",
    }

    def __init__(self, waits: bool = False) -> None:
        self.records: list[dict[str, Any]] = []
        self.marks: list[tuple[str, int]] = []
        self.waited: list[tuple[int, int]] = []
        self.phase = "setup"
        self._waits = waits
        self._saved: dict[str, Callable[..., Any]] = {}

    def mark(self, name: str) -> None:
        self.marks.append((name, len(self.records)))

    def install(self) -> None:
        for name in self.NAMES:
            original = getattr(dist, name)
            self._saved[name] = original
            setattr(dist, name, self._wrap(name, original))

    def uninstall(self) -> None:
        for name, original in self._saved.items():
            setattr(dist, name, original)
        self._saved.clear()

    def _wrap(self, name: str, original: Callable[..., Any]) -> Callable[..., Any]:
        def recorded(*args: Any, **kwargs: Any) -> Any:
            output = args[0] if args else kwargs.get("output", kwargs.get("output_tensor"))
            source = args[1] if len(args) > 1 else kwargs.get("input", kwargs.get("input_tensor"))
            record = {
                "phase": self.phase,
                "kind": self.NAMES[name],
                "in": _nbytes(source),
                "out": _nbytes(output),
                "itemsize": int(source.element_size()),
            }
            if name == "all_to_all_single":
                out_splits = args[2] if len(args) > 2 else kwargs.get("output_split_sizes")
                in_splits = args[3] if len(args) > 3 else kwargs.get("input_split_sizes")
                record["out_splits"] = [int(n) for n in out_splits]
                record["in_splits"] = [int(n) for n in in_splits]
            index = len(self.records)
            self.records.append(record)
            work = original(*args, **kwargs)
            return _LoggedWork(work, self, index) if self._waits and work is not None else work

        return recorded


# ----------------------------------------------------------------------------------------------------------------
# Host engine cases (gloo, exact fake steps)


def _gloo_probe(world: int) -> str | None:
    """Why this PyTorch's gloo backend cannot run the route's host collectives (BF16 all-gather into a tensor and
    all-to-all, FP32 reduce-scatter), or None."""
    try:
        part = torch.full((4,), 1.5, dtype=torch.bfloat16)
        whole = torch.empty(4 * world, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(whole, part, async_op=True).wait()
        send = torch.full((2 * world,), 2.0, dtype=torch.bfloat16)
        recv = torch.empty(2 * world, dtype=torch.bfloat16)
        dist.all_to_all_single(recv, send, [2] * world, [2] * world, async_op=True).wait()
        rows = torch.ones(3 * world, dtype=torch.float32)
        mine = torch.empty(3, dtype=torch.float32)
        dist.reduce_scatter_tensor(mine, rows, async_op=True).wait()
    except (RuntimeError, ValueError, NotImplementedError, TypeError) as error:
        return f"the gloo backend of this PyTorch cannot run the route's host collectives: {error}"
    if not (bool((whole == 1.5).all()) and bool((recv == 2.0).all()) and bool((mine == world).all())):
        return "the gloo backend of this PyTorch returned wrong values for the route's host collectives"
    return None


def _gloo_heads_probe(world: int) -> str | None:
    """Why this PyTorch's gloo backend cannot run the head split's FP32 all-to-all (its ``lse`` exchange), or None.
    Probed only for a batch with head-split cases, so a failure here leaves the key split's cases running."""
    try:
        send = torch.full((2 * world,), 3.0, dtype=torch.float32)
        recv = torch.empty(2 * world, dtype=torch.float32)
        dist.all_to_all_single(recv, send, [2] * world, [2] * world, async_op=True).wait()
    except (RuntimeError, ValueError, NotImplementedError, TypeError) as error:
        return f"the gloo backend of this PyTorch cannot run the head split's FP32 all-to-all: {error}"
    if not bool((recv == 3.0).all()):
        return "the gloo backend of this PyTorch returned wrong values for the head split's FP32 all-to-all"
    return None


def _split(cfg: dict[str, Any]) -> str:
    return cfg.get("split", "keys")


def keeps(cfg: dict[str, Any]) -> bool:
    """Whether a case's context keeps the gathered (or exchanged) keys and values: its ``kv_backward``, or the
    facade's default for its split (``"regather"`` for ``"keys"``, ``"keep"`` for ``"heads"``)."""
    default = "keep" if _split(cfg) == "heads" else "regather"
    return (cfg.get("kv_backward") or default) == "keep"


def _split_knobs(cfg: dict[str, Any]) -> dict[str, Any]:
    """The private knob of a case's head groups (``"G"``), only when the case gives it."""
    return {"head_groups": cfg["G"]} if cfg.get("G") is not None else {}


def engine_context(route: Route, rank: int, cfg: dict[str, Any], device: Any = "cpu", **knobs: Any) -> Any:
    """The context of one engine case (``cfg``'s keys; the facade's defaults for the keys it omits) with the host
    knob and the fake backward."""
    test_knobs = {"allow_cpu": True, "attn_backward": fake.fake_attn_backward} if device == "cpu" else {}
    test_knobs.update(_split_knobs(cfg))
    test_knobs.update(knobs)
    return route.build_context(
        dist.group.WORLD,
        rank,
        device,
        tokens_per_rank=cfg["T"],
        heads=cfg["H"],
        head_dim=cfg["D"],
        layout=cfg["layout"],
        batch=cfg.get("B", 1),
        causal=cfg.get("causal", True),
        split=_split(cfg),
        pieces=cfg.get("P"),
        kv_backward=cfg.get("kv_backward"),
        dkv_reduce=cfg.get("dkv_reduce", DEFAULT_REDUCE[route.mode]),
        rs_inflight=cfg.get("rs_inflight", 1),
        regather_depth=cfg.get("regather_depth", 2),
        overlap=cfg.get("overlap", True),
        debug_sequence=cfg.get("debug_sequence", False),
        debug_order=cfg.get("debug_order", False),
        _kcp_test_knobs=test_knobs,
    )


def _leaves(loc: dict[str, torch.Tensor], names: tuple[str, ...] = ("q", "k", "v")) -> list[torch.Tensor]:
    return [loc[n].clone().requires_grad_(True) for n in names]


def _layer(route: Route, ctx: Any, cfg: dict[str, Any]) -> Callable[..., torch.Tensor]:
    def layer(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        handle = route.start(k, v, ctx)
        return route.attention(q, handle, attn_forward=fake.fake_attn_forward, softmax_scale=cfg.get("scale"))

    return layer


def _form_autograd(route, ctx, loc, cfg, log, loc2):
    q, k, v = _leaves(loc)
    log.phase = "forward"
    handle = route.start(k, v, ctx)
    out, lse = route.attention(
        q, handle, attn_forward=fake.fake_attn_forward, softmax_scale=cfg.get("scale"), return_lse=True
    )
    log.phase = "backward"
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), loc["dout"])
    return {
        "outputs": {"out": out, "lse": lse, "dq": dq, "dk": dk, "dv": dv},
        "token": [int(handle.token.numel()), bool(handle.token.requires_grad)],
        "consumed": handle.consumed,
    }


def _form_explicit(route, ctx, loc, cfg, log, loc2):
    log.phase = "forward"
    handle = route.gather_start(loc["k"], loc["v"], ctx)
    out, lse, saved = route.forward(
        loc["q"], handle, attn_forward=fake.fake_attn_forward, softmax_scale=cfg.get("scale")
    )
    log.phase = "backward"
    dq, pending = route.backward_start(loc["dout"], saved)
    dk, dv = route.backward_finish(pending)
    return {"outputs": {"out": out, "lse": lse, "dq": dq, "dk": dk, "dv": dv}, "token": [handle.token is None]}


def _form_checkpoint(route, ctx, loc, cfg, log, loc2):
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

    q, k, v = _leaves(loc)
    log.phase = "forward"
    out = checkpoint(_layer(route, ctx, cfg), q, k, v, use_reentrant=cfg.get("reentrant", False))
    log.phase = "backward"
    torch.autograd.backward(out, loc["dout"])  # not autograd.grad: the reentrant form refuses it
    return {"outputs": {"out": out, "dq": q.grad, "dk": k.grad, "dv": v.grad}}


def _form_checkpoint_attention_only(route, ctx, loc, cfg, log, loc2):
    """A checkpoint region that holds the attention call but not the start: the recompute must refuse."""
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

    q, k, v = _leaves(loc)
    handle = route.start(k, v, ctx)

    def attention(q: torch.Tensor) -> torch.Tensor:
        return route.attention(q, handle, attn_forward=fake.fake_attn_forward)

    out = checkpoint(attention, q, use_reentrant=False)
    try:
        torch.autograd.grad(out, (q, k, v), loc["dout"])
    except RuntimeError as error:
        return {"error": str(error)}
    return {"error": None}


def _form_chain(route, ctx, loc, cfg, log, loc2):
    layer = _layer(route, ctx, cfg)
    q1, k1, v1 = _leaves(loc)
    q2, k2, v2 = _leaves(loc2)
    log.phase = "forward"
    out1 = layer(q1, k1, v1)
    tie = out1 - out1.detach()  # zero, with out1's gradient path
    out2 = layer(q2 + tie, k2 + tie, v2)
    log.phase = "backward"
    grads = torch.autograd.grad(out2, (q1, k1, v1, q2, k2, v2), loc2["dout"])
    names = ("dq1", "dk1", "dv1", "dq2", "dk2", "dv2")
    return {"outputs": {"out1": out1, "out2": out2, **dict(zip(names, grads, strict=True))}}


def _form_order(route, ctx, loc, cfg, log, loc2):
    """KV path, start, query path, attention (``wrong_order``: the query path before the start), each path two exact
    multiplications; the prehooks record the node order of the backward."""
    q_leaf, k_leaf, v_leaf = _leaves(loc)
    wrong = cfg.get("wrong_order", False)
    log.phase = "forward"
    if wrong:
        q = q_leaf.mul(2).mul(0.5)
    k = k_leaf.mul(2).mul(0.5)
    v = v_leaf.mul(2).mul(0.5)
    handle = route.start(k, v, ctx)
    if not wrong:
        q = q_leaf.mul(2).mul(0.5)
    out = route.attention(q, handle, attn_forward=fake.fake_attn_forward, softmax_scale=cfg.get("scale"))
    order: list[str] = []

    def track(node: Any, name: str) -> None:
        node.register_prehook(lambda grads, name=name: order.append(name))

    track(out.grad_fn, "attention")
    track(handle.token.grad_fn, "start")
    for label, t in (("q", q), ("k", k), ("v", v)):
        track(t.grad_fn, f"{label}.mul1")
        track(t.grad_fn.next_functions[0][0], f"{label}.mul0")
    log.phase = "backward"
    torch.autograd.backward(out, loc["dout"])
    return {
        "outputs": {"out": out, "dq": q_leaf.grad, "dk": k_leaf.grad, "dv": v_leaf.grad},
        "order": order,
    }


def _describe_grad(g: Any) -> Any:
    if g is None:
        return None
    return {"shape": list(g.shape), "numel": int(g.numel()), "dtype": str(g.dtype)}


def _form_materialize(route, ctx, loc, cfg, log, loc2):
    """The gradients each Function's backward receives, with ``return_lse=True`` and a loss on ``out`` only."""
    seen: dict[str, Any] = {}
    classes = {"start": route.start_function, "attention": route.attention_function}
    originals = {name: vars(cls)["backward"] for name, cls in classes.items()}

    def spy(name: str, original: Callable[..., Any]) -> Callable[..., Any]:
        def backward(fctx: Any, *grads: Any) -> Any:
            seen[name] = [_describe_grad(g) for g in grads]
            return original(fctx, *grads)

        return backward

    for name, cls in classes.items():
        cls.backward = staticmethod(spy(name, cls.backward))
    try:
        found = _form_autograd(route, ctx, loc, cfg, log, loc2)
    finally:
        for name, cls in classes.items():
            cls.backward = originals[name]
    found["seen"] = seen
    return found


def _form_strided(route, ctx, loc, cfg, log, loc2):
    """The autograd step on operands with a caller's strides (no ``.contiguous()``): ``q`` and ``v`` slices of one
    fused BF16 ``[B, T, 2, H, D]`` leaf, ``k`` the FP32 second half of the last dimension of a ``[B, T, H, 2 D]``
    leaf (its first half zero); the gradients reach the leaves through the slices."""
    batch, tokens, heads, head_dim = loc["q"].shape
    fused = torch.stack((loc["q"], loc["v"].to(torch.bfloat16)), dim=2).requires_grad_(True)
    wide = torch.zeros(batch, tokens, heads, 2 * head_dim, dtype=torch.float32)
    wide[..., head_dim:] = loc["k"].float()
    wide.requires_grad_(True)
    q, v, k = fused[:, :, 0], fused[:, :, 1], wide[..., head_dim:]
    log.phase = "forward"
    handle = route.start(k, v, ctx)
    out, lse = route.attention(
        q, handle, attn_forward=fake.fake_attn_forward, softmax_scale=cfg.get("scale"), return_lse=True
    )
    log.phase = "backward"
    d_fused, d_wide = torch.autograd.grad(out, (fused, wide), loc["dout"])
    dq, dk, dv = d_fused[:, :, 0], d_wide[..., head_dim:], d_fused[:, :, 1]
    return {
        "outputs": {"out": out, "lse": lse, "dq": dq, "dk": dk, "dv": dv},
        "contiguous": [t.is_contiguous() for t in (q, k, v)],
        "unused_zero": bool((d_wide[..., :head_dim] == 0).all()),
    }


class _NoGradient(torch.autograd.Function):
    """``y = x``, whose backward gives ``x`` no gradient: the node before it receives ``None``."""

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return None


def _form_dout_none(route, ctx, loc, cfg, log, loc2):
    """A downstream Function returns no gradient for ``out``: the attention node's backward receives ``None`` (a
    prehook records it) and runs on a zero ``dout``, on every rank alike; the gradients are those of a zero
    ``dout``."""
    q, k, v = _leaves(loc)
    log.phase = "forward"
    handle = route.start(k, v, ctx)
    out, lse = route.attention(
        q, handle, attn_forward=fake.fake_attn_forward, softmax_scale=cfg.get("scale"), return_lse=True
    )
    received: list[bool] = []
    out.grad_fn.register_prehook(lambda grads: received.append(grads[0] is None))
    log.phase = "backward"
    dq, dk, dv = torch.autograd.grad(_NoGradient.apply(out), (q, k, v), loc["dout"])
    return {"outputs": {"out": out, "lse": lse, "dq": dq, "dk": dk, "dv": dv}, "dout_none": received}


def _form_alert(route, ctx, loc, cfg, log, loc2):
    """``torch.use_deterministic_algorithms(True)``: the autograd backward and the explicit ``backward_start`` raise
    before any collective of the backward; with ``warn_only=True`` one warning, then the same results."""
    prior = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    found: dict[str, Any] = {}
    q, k, v = _leaves(loc)
    handle = route.start(k, v, ctx)
    out = route.attention(q, handle, attn_forward=fake.fake_attn_forward, softmax_scale=cfg.get("scale"))
    mark = len(log.records)
    log.phase = "backward"
    torch.use_deterministic_algorithms(True)
    try:
        torch.autograd.grad(out, (q, k, v), loc["dout"])
        found["strict"] = None
    except RuntimeError as error:
        found["strict"] = str(error)
    finally:
        torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
    found["strict_collectives"] = log.records[mark:]
    del out, handle

    q, k, v = _leaves(loc)
    log.phase = "forward"
    handle = route.start(k, v, ctx)
    out = route.attention(q, handle, attn_forward=fake.fake_attn_forward, softmax_scale=cfg.get("scale"))
    log.phase = "backward"
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), loc["dout"])
    finally:
        torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
    found["warn_only"] = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    found["outputs"] = {"out": out, "dq": dq, "dk": dk, "dv": dv}

    log.phase = "forward"
    handle = route.gather_start(loc["k"], loc["v"], ctx)
    _, _, saved = route.forward(loc["q"], handle, attn_forward=fake.fake_attn_forward, softmax_scale=cfg.get("scale"))
    mark = len(log.records)
    log.phase = "backward"
    torch.use_deterministic_algorithms(True)
    try:
        route.backward_start(loc["dout"], saved)
        found["explicit"] = None
    except RuntimeError as error:
        found["explicit"] = str(error)
    finally:
        torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
    found["explicit_collectives"] = log.records[mark:]
    found["explicit_consumed"] = bool(saved.consumed)
    dq, pending = route.backward_start(loc["dout"], saved)
    dk, dv = route.backward_finish(pending)
    found["outputs"].update(explicit_dq=dq, explicit_dk=dk, explicit_dv=dv)
    return found


def _form_deterministic(route, ctx, loc, cfg, log, loc2):
    """``torch.use_deterministic_algorithms(True)`` (no ``warn_only``) over one autograd step and one explicit step
    (the det module): an error of either is recorded (none is expected; every rank meets the same one) and the
    warnings are the case's; the outputs of the explicit step carry the prefix ``explicit_``."""
    found: dict[str, Any] = {"errors": [], "outputs": {}}
    with deterministic_algorithms():
        for form, run in (("autograd", _form_autograd), ("explicit", _form_explicit)):
            try:
                outputs = run(route, ctx, loc, cfg, log, loc2)["outputs"]
            except RuntimeError as error:
                found["errors"].append(f"{form}: {error}")
                continue
            prefix = "" if form == "autograd" else "explicit_"
            found["outputs"].update({prefix + name: t for name, t in outputs.items()})
    return found


ENGINE_FORMS: dict[str, Callable[..., dict[str, Any]]] = {
    "autograd": _form_autograd,
    "explicit": _form_explicit,
    "checkpoint": _form_checkpoint,
    "checkpoint_attention_only": _form_checkpoint_attention_only,
    "chain": _form_chain,
    "order": _form_order,
    "materialize": _form_materialize,
    "alert": _form_alert,
    "deterministic": _form_deterministic,
    "strided": _form_strided,
    "dout_none": _form_dout_none,
}


def _engine_case(route: Route, rank: int, world: int, cfg: dict[str, Any]) -> dict:
    head_split = _split(cfg) == "heads"
    # the head split's marks and waits place its exchanges (of equal sizes per phase) in the schedule
    log = CollectiveLog(waits=head_split)
    ctx = engine_context(route, rank, cfg, **({"marks": log.mark} if head_split else {}))
    pos = route.local_positions(ctx)
    batch, tokens, heads, head_dim = cfg.get("B", 1), cfg["T"], cfg["H"], cfg["D"]
    kv_dtype = getattr(torch, cfg.get("kv_dtype", "bfloat16"))
    inputs = fake.draw_inputs(batch, world * tokens, heads, head_dim, cfg["seed"], kv_dtype)
    loc = {name: x[:, pos].contiguous() for name, x in inputs.items()}
    loc2 = None
    if cfg["form"] == "chain":
        second = fake.draw_inputs(batch, world * tokens, heads, head_dim, cfg["seed"] + 1)
        loc2 = {name: x[:, pos].contiguous() for name, x in second.items()}
    route.engine._WARNED.clear()
    fake.CALLS.clear()
    log.install()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = ENGINE_FORMS[cfg["form"]](route, ctx, loc, cfg, log, loc2)
    finally:
        log.uninstall()
    found["outputs"] = {name: t.detach().clone() for name, t in found.get("outputs", {}).items()}
    found.update(
        positions=pos,
        collectives=log.records,
        marks=log.marks,
        waited=log.waited,
        comm_bytes=route.comm_bytes(ctx),
        pieces=route.pieces(ctx),
        calls=list(fake.CALLS),
        warnings=[f"{w.category.__name__}: {w.message}" for w in caught],
        order_reports=[list(report) for report in ctx.order_reports],
    )
    return found


def _engine_worker(rank: int, world: int, payload: dict[str, Any], device: Any) -> dict[str, Any]:
    reason = _gloo_probe(world)
    if reason is not None:
        return {"unsupported": reason}
    route = Route(_mode(payload))
    heads = any(_split(cfg) == "heads" for cfg in payload["configs"])
    heads_reason = _gloo_heads_probe(world) if heads else None
    cases: dict[str, Any] = {}
    for cfg in payload["configs"]:
        if heads_reason is not None and _split(cfg) == "heads":
            cases[cfg["name"]] = {"unsupported": heads_reason}
        else:
            cases[cfg["name"]] = _engine_case(route, rank, world, cfg)
    return {"cases": cases}


# ----------------------------------------------------------------------------------------------------------------
# Device accuracy cases (NCCL, real steps)


def draw_full(batch: int, tokens: int, heads: int, head_dim: int, seed: int) -> dict[str, torch.Tensor]:
    """The whole sequence of one draw on the host, in position order, as the family's judge draws a call
    (``cake_fmha_naive.make_inputs``): ``q``, ``k``, ``v`` unit ``randn`` and ``dout`` ``randn x 8``, all BF16."""
    generator = torch.Generator().manual_seed(seed)

    def tensor(std: float) -> torch.Tensor:
        return (torch.randn(batch, tokens, heads, head_dim, generator=generator) * std).bfloat16()

    q, k, v = tensor(1.0), tensor(1.0), tensor(1.0)
    return {"q": q, "k": k, "v": v, "dout": tensor(8.0)}


def forward_outputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    softmax_scale: float,
    dtype: torch.dtype,
    rows: int = 512,
) -> dict[str, torch.Tensor]:
    """``out`` ``[B, S, H, D]`` and ``lse`` ``[B, H, S]`` of attention over the whole sequence, every op in ``dtype``
    (float64: the oracle; bfloat16: the naive tier, PyTorch's own internal accumulation), in blocks of query rows;
    ``causal``: query ``i`` sees the keys ``j <= i``."""
    from tests.cake.test_helpers.cake_fmha_naive import mask  # noqa: PLC0415

    batch, sq, heads, head_dim = q.shape
    skv = k.shape[1]

    def heads_first(x: torch.Tensor) -> torch.Tensor:
        return x.to(dtype).permute(0, 2, 1, 3).reshape(batch * heads, x.shape[1], head_dim)

    qh, kh, vh = heads_first(q), heads_first(k), heads_first(v)
    out = torch.empty(batch * heads, sq, head_dim, dtype=dtype, device=q.device)
    lse = torch.empty(batch * heads, sq, dtype=dtype, device=q.device)
    for i0 in range(0, sq, rows):
        i1 = min(sq, i0 + rows)
        scores = (qh[:, i0:i1] @ kh.transpose(-1, -2)) * softmax_scale
        if causal:
            scores = scores.masked_fill(mask(i0, i1, skv, q.device), -float("inf"))
        lse[:, i0:i1] = torch.logsumexp(scores, -1)
        out[:, i0:i1] = torch.softmax(scores, -1) @ vh
    return {
        "out": out.reshape(batch, heads, sq, head_dim).permute(0, 2, 1, 3).contiguous(),
        "lse": lse.reshape(batch, heads, sq),
    }


def _namespace(g: dict[str, torch.Tensor], out: torch.Tensor, lse: torch.Tensor, causal: bool, scale: float):
    batch, tokens, heads, head_dim = g["q"].shape
    return types.SimpleNamespace(
        q=g["q"],
        k=g["k"],
        v=g["v"],
        out=out,
        lse=lse,
        dout=g["dout"],
        B=batch,
        H=heads,
        Sq=tokens,
        Skv=tokens,
        D=head_dim,
        causal=causal,
        softmax_scale=scale,
    )


def _assemble(every: list[dict[str, torch.Tensor]], every_pos: list[torch.Tensor], tokens: int, device: Any):
    """The ranks' local outputs put back in position order (``lse`` ``[B, H, S]``, the others ``[B, S, H, D]``)."""
    found = {}
    for name, first in every[0].items():
        if name == "lse":
            whole = torch.empty(first.shape[0], first.shape[1], tokens, dtype=first.dtype)
            for part, pos in zip(every, every_pos, strict=True):
                whole[:, :, pos] = part[name]
        else:
            whole = torch.empty(first.shape[0], tokens, *first.shape[2:], dtype=first.dtype)
            for part, pos in zip(every, every_pos, strict=True):
                whole[:, pos] = part[name]
        found[name] = whole.to(device)
    return found


def _plain_errors(errors: dict, route, plain_backward, g, got, ref, causal: bool, scale: float) -> None:
    """The plain single-GPU route on the whole sequence (the cuDNN helper, then the single-rank backward) beside the
    route: per output and norm the route's error and the plain route's, each against its own oracle (the forward's
    oracle for ``out`` and ``lse``; the backward formula on each route's own ``out`` and ``lse`` for the gradients)."""
    from tests.cake.test_helpers.cake_fmha_naive import backward_outputs  # noqa: PLC0415
    from tests.cake_naive import NORMS, norm_errors  # noqa: PLC0415

    out, lse = route.torch_cudnn_forward(g["q"], g["k"], g["v"], causal=causal, softmax_scale=scale)
    out, lse = out.contiguous(), lse.contiguous()
    dq, dk, dv = plain_backward(g["q"], g["k"], g["v"], out, lse, g["dout"], softmax_scale=scale, causal=causal)
    own = backward_outputs(_namespace(g, out, lse, causal, scale), torch.float64)
    pairs = {
        "out": (ref["out"], ref["out"], out),
        "lse": (ref["lse"], ref["lse"], lse),
        "dq": (ref["dq"], own["dq"], dq),
        "dk": (ref["dk"], own["dk"], dk),
        "dv": (ref["dv"], own["dv"], dv),
    }
    for name, (oracle, plain_oracle, plain) in pairs.items():
        for norm in NORMS:
            ours = norm_errors(oracle, [got[name]], norm)[0][0]
            theirs = norm_errors(plain_oracle, [plain], norm)[0][0]
            errors.setdefault(name, {}).setdefault(norm, []).append((ours, theirs))


def _summarize(errors: dict) -> dict:
    found: dict[str, dict] = {}
    for name, norms in errors.items():
        found[name] = {}
        for norm, pairs in norms.items():
            ours = [a for a, _ in pairs]
            theirs = [b for _, b in pairs]
            kcp = [statistics.median(ours), max(ours)]
            plain = [statistics.median(theirs), max(theirs)]
            ratio = [a / b if b > 0 else None for a, b in zip(kcp, plain, strict=True)]
            found[name][norm] = {"kcp": kcp, "plain": plain, "kcp_over_plain": ratio}
    return found


def device_context(route: Route, rank: int, case: dict[str, Any], device: Any, **knobs: Any) -> Any:
    """The context of one device case (``case``'s keys; the facade's defaults for the keys it omits)."""
    knobs = {**_split_knobs(case), **knobs}
    extra = {"_kcp_test_knobs": knobs} if knobs else {}
    return route.build_context(
        dist.group.WORLD,
        rank,
        device,
        tokens_per_rank=case["T"],
        heads=case["H"],
        head_dim=case["D"],
        layout=case["layout"],
        batch=case.get("B", 1),
        causal=case.get("causal", True),
        split=_split(case),
        pieces=case.get("P"),
        kv_backward=case.get("kv_backward"),
        dkv_reduce=case.get("dkv_reduce", DEFAULT_REDUCE[route.mode]),
        rs_inflight=case.get("rs_inflight", 1),
        regather_depth=case.get("regather_depth", 2),
        overlap=case.get("overlap", True),
        debug_order=case.get("debug_order", False),
        **extra,
    )


def _naive_case(route: Route, rank: int, world: int, case: dict[str, Any], device: Any) -> dict[str, Any]:
    from tests.cake.test_helpers.cake_fmha_naive import backward_outputs  # noqa: PLC0415
    from tests.cake_naive import DRAWS, TierJudge, contract, draw_seed  # noqa: PLC0415

    plain_backward = route.single_rank_backward()
    batch, tokens, heads, head_dim = case.get("B", 1), case["T"], case["H"], case["D"]
    total = world * tokens
    causal = case.get("causal", True)
    scale = case.get("scale")
    scale_value = head_dim**-0.5 if scale is None else float(scale)
    kv_dtype = getattr(torch, case.get("kv_dtype", "bfloat16"))
    ctx = device_context(route, rank, case, device)
    pos = route.local_positions(ctx).cpu()
    every_pos: list[Any] = [None] * world
    dist.all_gather_object(every_pos, pos)
    judge = TierJudge(DRAWS)
    failures: list[str] = []
    errors: dict = {}
    forward = route.torch_cudnn_forward
    for j in range(DRAWS):
        full = draw_full(batch, total, heads, head_dim, draw_seed(case["seed"], j))
        loc = {name: x[:, pos].contiguous().to(device) for name, x in full.items()}
        q = loc["q"].requires_grad_(True)
        k = loc["k"].to(kv_dtype).requires_grad_(True)
        v = loc["v"].to(kv_dtype).requires_grad_(True)
        with route.algorithms():  # det: the route's step under the deterministic algorithms
            handle = route.start(k, v, ctx)
            out, lse = route.attention(q, handle, attn_forward=forward, softmax_scale=scale, return_lse=True)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), loc["dout"])
        mine = {"out": out.detach(), "lse": lse, "dq": dq, "dk": dk, "dv": dv}
        mine = {name: t.detach().cpu() for name, t in mine.items()}
        del handle, out, lse, dq, dk, dv, q, k, v, loc
        every: list[Any] = [None] * world
        dist.all_gather_object(every, mine)
        if rank != 0:
            continue
        got = _assemble(every, every_pos, total, device)
        g = {name: x.to(device) for name, x in full.items()}
        ref = forward_outputs(g["q"], g["k"], g["v"], causal=causal, softmax_scale=scale_value, dtype=torch.float64)
        low = forward_outputs(g["q"], g["k"], g["v"], causal=causal, softmax_scale=scale_value, dtype=torch.bfloat16)
        x = _namespace(g, got["out"], got["lse"], causal, scale_value)
        ref.update(backward_outputs(x, torch.float64))
        low.update(backward_outputs(x, torch.bfloat16))
        for name, actual in got.items():
            if message := contract(name, actual, ref[name]):
                failures.append(f"draw {j}: {message}")
                if actual.shape != ref[name].shape:
                    continue
            judge.add(name, j, actual, ref[name], {"bf16": low[name]})
        if case.get("plain", True):
            _plain_errors(errors, route, plain_backward, g, got, ref, causal, scale_value)
        del got, g, ref, low, x
    if rank != 0:
        return {}
    return {"verdicts": judge.verdicts(), "failures": failures + judge.failures(), "plain": _summarize(errors)}


def _naive_worker(rank: int, world: int, payload: dict[str, Any], device: Any) -> dict[str, Any]:
    route = Route(_mode(payload))
    found = {case["name"]: _naive_case(route, rank, world, case, device) for case in payload["cases"]}
    return found if rank == 0 else {}


# ----------------------------------------------------------------------------------------------------------------
# Device order, memory, alert and refusal cases


def _event() -> Any:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _running(entry: dict[str, Any]) -> bool:
    """Whether one reduction of the engine had not completed: its Work, or (an all-to-all summed on the side stream)
    the side stream's event after the sum."""
    if entry.get("work") is not None:
        return not entry["work"].is_completed()
    return entry.get("event") is not None and not entry["event"].query()


def _order_worker(rank: int, world: int, payload: dict[str, Any], device: Any) -> dict[str, Any]:
    route = Route(_mode(payload))
    with route.algorithms():
        return _order(route, rank, payload, device)


def _order(route: Route, rank: int, payload: dict[str, Any], device: Any) -> dict[str, Any]:
    """One layer with real projections (``x @ W``): KV path, start, query path, attention.  The prehooks of the
    attention node, the query path's nodes, the start node and the KV path's nodes, and the route's marks, record the
    host time and a CUDA event on the current stream; then the device memory after the forward per ``kv_backward``
    (the head split: per layout).  The last issue before the query path is the last piece's reductions
    (``"bwd_piece{P - 1}"``), or the head split's ``dK`` / ``dV`` all-to-alls (``"bwd_dkv_issue"``)."""
    forward = route.torch_cudnn_forward
    tokens, heads, head_dim, width = payload["T"], payload["H"], payload["D"], payload["d_model"]
    marks: list[tuple[str, int, Any]] = []

    def mark(name: str) -> None:
        marks.append((name, time.perf_counter_ns(), _event()))

    case = {"T": tokens, "H": heads, "D": head_dim, "layout": payload["layout"], "P": payload.get("P")}
    case.update(dkv_reduce=payload.get("dkv_reduce", DEFAULT_REDUCE[route.mode]), debug_order=True)
    case.update({key: payload[key] for key in ("split", "kv_backward", "G") if key in payload})
    ctx = device_context(route, rank, case, device, marks=mark)
    generator = torch.Generator().manual_seed(1234 + rank)

    def randn(*shape: int, std: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * std).bfloat16().to(device)

    x = randn(tokens, width).requires_grad_(True)
    weights = {n: randn(width, heads * head_dim, std=width**-0.5).requires_grad_(True) for n in "qkv"}
    dout = randn(1, tokens, heads, head_dim)

    def layer():
        k = (x @ weights["k"]).view(1, tokens, heads, head_dim)
        v = (x @ weights["v"]).view(1, tokens, heads, head_dim)
        handle = route.start(k, v, ctx)
        q = (x @ weights["q"]).view(1, tokens, heads, head_dim)
        out = route.attention(q, handle, attn_forward=forward)
        return out, handle, {"q": q, "k": k, "v": v}

    out, _, _ = layer()  # warm-up: libraries, cuDNN plans
    torch.autograd.backward(out, dout)
    torch.cuda.synchronize(device)
    marks.clear()
    ctx.order_reports.clear()
    out, handle, paths = layer()
    hooks: list[tuple[str, int, Any]] = []
    pending = handle.token.grad_fn.pending
    last_piece = route.pieces(ctx) - 1
    inflight: list[bool] = []

    def track(node: Any, name: str) -> None:
        def hook(grads: Any) -> None:
            hooks.append((name, time.perf_counter_ns(), _event()))
            if name == "q.mm":  # recorded only: whether the last piece's reductions had not completed yet
                inflight.extend(_running(entry) for entry in pending.entries.get(last_piece, ()))

        node.register_prehook(hook)

    track(out.grad_fn, "attention")
    track(handle.token.grad_fn, "start")
    for label, t in paths.items():
        track(t.grad_fn, f"{label}.view")
        track(t.grad_fn.next_functions[0][0], f"{label}.mm")
    torch.autograd.backward(out, dout)
    torch.cuda.synchronize(device)
    timeline = sorted(
        hooks + [m for m in marks if m[0].startswith(("bwd_", "regather", "reduce", "finish"))],
        key=lambda item: item[1],
    )
    events = {name: event for name, _, event in timeline}
    issued = "bwd_dkv_issue" if _split(case) == "heads" else f"bwd_piece{route.pieces(ctx) - 1}"
    elapsed = {
        "issued_to_q_mm": events[issued].elapsed_time(events["q.mm"]),
        "q_mm_to_start": events["q.mm"].elapsed_time(events["start"]),
        "start_to_reduce_wait": events["start"].elapsed_time(events["reduce_wait"]),
    }
    result = {
        "timeline": [name for name, _, _ in timeline],
        "elapsed_ms": elapsed,
        "inflight_at_q_mm": inflight,
        "last_issue": issued,
        "order_reports": [list(report) for report in ctx.order_reports],
        "memory": _memory_after_forward(route, rank, payload, device),
    }
    return result


def _requested_bytes(device: Any) -> int:
    """The bytes the caching allocator holds for live tensors as requested (no block rounding or reuse slack)."""
    stats = torch.cuda.memory_stats(device)
    return int(stats.get("requested_bytes.all.current", torch.cuda.memory_allocated(device)))


def _memory_after_forward(route: Route, rank: int, payload: dict[str, Any], device: Any) -> dict:
    """Per ``kv_backward``: the device bytes the forward leaves requested (start and attention on leaf operands, after
    a warm-up step), beside the byte query's ``saved`` (``"regather"``) or ``saved + gathered_forward``
    (``"keep"``).  The head split (``payload["split"] == "heads"``), per layout: ``saved`` (its exchanged ``q``,
    ``k``, ``v`` and call outputs, in call order) plus the returned ``out`` the caller holds (``B T H D`` BF16; the
    returned ``lse`` is dropped).  NCCL may release a gathered piece or an exchanged buffer shortly after its wait, so
    the count is read again for up to 5 s while it is above the expected value."""
    forward = route.torch_cudnn_forward
    tokens, heads, head_dim = payload["T"], payload["H"], payload["D"]
    generator = torch.Generator().manual_seed(77 + rank)

    def leaf(requires_grad: bool = True) -> torch.Tensor:
        t = torch.randn(1, tokens, heads, head_dim, generator=generator).bfloat16().to(device)
        return t.requires_grad_(requires_grad)

    heads_split = _split(payload) == "heads"
    if heads_split:
        variants = {layout: {"layout": layout, "split": "heads"} for layout in ("contiguous", "zigzag")}
    else:
        variants = {
            mode: {"layout": "contiguous", "P": payload["memory_P"], "kv_backward": mode}
            for mode in ("regather", "keep")
        }
    found = {}
    for mode, options in variants.items():
        case = {"T": tokens, "H": heads, "D": head_dim, **options}
        ctx = device_context(route, rank, case, device)
        q, k, v, dout = leaf(), leaf(), leaf(), leaf(False)
        handle = route.start(k, v, ctx)
        out = route.attention(q, handle, attn_forward=forward)
        torch.autograd.backward(out, dout)
        del handle, out
        q.grad = k.grad = v.grad = None
        gc.collect()
        torch.cuda.synchronize(device)
        # the allocator returns a block used on another stream (record_stream: the all-to-all sums' side stream)
        # only once it processes that stream's events; empty_cache does so, so each count is of live tensors
        torch.cuda.empty_cache()
        before = _requested_bytes(device)
        handle = route.start(k, v, ctx)
        out = route.attention(q, handle, attn_forward=forward)
        torch.cuda.synchronize(device)
        sizes = route.workspace_bytes(ctx)
        if heads_split:
            expected = sizes["saved"] + tokens * heads * head_dim * 2
        else:
            expected = sizes["saved"] + (sizes["gathered_forward"] if mode == "keep" else 0)
        deadline = time.monotonic() + 5.0
        torch.cuda.empty_cache()
        after = _requested_bytes(device) - before
        while after > expected and time.monotonic() < deadline:
            time.sleep(0.05)
            torch.cuda.empty_cache()
            after = _requested_bytes(device) - before
        found[mode] = {"after_forward": int(after), "expected": int(expected), "workspace": dict(sizes)}
        torch.autograd.backward(out, dout)  # every rank runs it: the collectives stay matched
        del handle, out
    return found


def _alert_worker(rank: int, world: int, payload: dict[str, Any], device: Any) -> dict[str, Any]:
    """The real backward under ``torch.use_deterministic_algorithms(True)``: the autograd backward and the explicit
    ``backward_start`` raise PyTorch's alert before any collective of the backward; ``warn_only=True``: the route's
    one warning, the single-rank calls' warnings, finite gradients."""
    route = Route(_mode(payload))
    forward = route.torch_cudnn_forward
    ctx = device_context(route, rank, payload, device)
    generator = torch.Generator().manual_seed(99 + rank)
    shape = (1, payload["T"], payload["H"], payload["D"])

    def leaf(requires_grad: bool = True) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).bfloat16().to(device).requires_grad_(requires_grad)

    prior = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    log = CollectiveLog()
    log.install()
    found: dict[str, Any] = {}
    try:
        q, k, v, dout = leaf(), leaf(), leaf(), leaf(False)
        out = route.attention(q, route.start(k, v, ctx), attn_forward=forward)
        torch.cuda.synchronize(device)
        mark = len(log.records)
        torch.use_deterministic_algorithms(True)
        try:
            torch.autograd.grad(out, (q, k, v), dout)
            found["strict"] = None
        except RuntimeError as error:
            found["strict"] = str(error)
        finally:
            torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
        found["strict_collectives"] = log.records[mark:]
        del out

        out = route.attention(q, route.start(k, v, ctx), attn_forward=forward)
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                grads = torch.autograd.grad(out, (q, k, v), dout)
                torch.cuda.synchronize(device)
        finally:
            torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
        found["warn_only"] = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        found["warn_only_finite"] = all(bool(torch.isfinite(g).all()) for g in grads)

        with torch.no_grad():
            handle = route.gather_start(k, v, ctx)
            _, _, saved = route.forward(q, handle, attn_forward=forward)
        mark = len(log.records)
        torch.use_deterministic_algorithms(True)
        try:
            route.backward_start(dout, saved)
            found["explicit"] = None
        except RuntimeError as error:
            found["explicit"] = str(error)
        finally:
            torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
        found["explicit_collectives"] = log.records[mark:]
        dq, pending = route.backward_start(dout, saved)
        dk, dv = route.backward_finish(pending)
        torch.cuda.synchronize(device)
        found["explicit_finite"] = all(bool(torch.isfinite(t).all()) for t in (dq, dk, dv))
    finally:
        log.uninstall()
    return found


# the runs of one det bits case: label -> (form, context options); "checkpoint" runs for kv_backward="keep" only
BITS_RUNS: dict[str, tuple[str, dict[str, Any]]] = {
    "overlap": ("autograd", {"overlap": True}),
    "overlap_again": ("autograd", {"overlap": True}),
    "no_overlap": ("autograd", {"overlap": False}),
    "no_overlap_again": ("autograd", {"overlap": False}),
    "explicit": ("explicit", {"overlap": True}),
    "explicit_sync": ("explicit", {"overlap": False}),
    "checkpoint": ("checkpoint", {"overlap": True}),
    "bounds": ("autograd", {"overlap": True, "rs_inflight": None, "regather_depth": 1}),
}
# the compared pairs: run to run, then the documented invariances (each against the first run)
BITS_PAIRS = (
    ("overlap", "overlap_again"),
    ("no_overlap", "no_overlap_again"),
    ("overlap", "no_overlap"),
    ("overlap", "explicit"),
    ("overlap", "explicit_sync"),
    ("overlap", "checkpoint"),
    ("overlap", "bounds"),
)
# the runs whose options apply to split="keys" only (the head split refuses them): not run for a head-split case
BITS_KEYS_ONLY = ("bounds",)


def _differing(a: torch.Tensor, b: torch.Tensor) -> int:
    """The elements of ``a`` and ``b`` whose bits differ (``-1``: another dtype or shape)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return -1
    view = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return int((a.contiguous().view(view) != b.contiguous().view(view)).sum())


def _digest(t: torch.Tensor) -> str:
    """The SHA-256 of ``t``'s dtype, shape and bytes (compared across spawns, other processes)."""
    data = t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(f"{t.dtype} {tuple(t.shape)} ".encode() + data).hexdigest()


def _bits_step(route: Route, ctx: Any, loc: dict[str, torch.Tensor], form: str, kv_dtype, scale) -> dict:
    """One training step of this rank's tokens: ``out``, ``lse`` (not under ``"checkpoint"``), ``dq``, ``dk``,
    ``dv``; the explicit form's FP32 ``dk`` / ``dv`` rounded to the dtype of ``k`` / ``v``, as the autograd start
    rounds them."""
    forward = route.torch_cudnn_forward
    q = loc["q"].clone().requires_grad_(True)
    k = loc["k"].to(kv_dtype).requires_grad_(True)
    v = loc["v"].to(kv_dtype).requires_grad_(True)
    if form == "explicit":
        with torch.no_grad():
            handle = route.gather_start(k.detach(), v.detach(), ctx)
            out, lse, saved = route.forward(q.detach(), handle, attn_forward=forward, softmax_scale=scale)
            dq, pending = route.backward_start(loc["dout"], saved)
            dk, dv = route.backward_finish(pending)
        return {"out": out, "lse": lse, "dq": dq, "dk": dk.to(kv_dtype), "dv": dv.to(kv_dtype)}
    if form == "checkpoint":
        from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

        def layer(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return route.attention(q, route.start(k, v, ctx), attn_forward=forward, softmax_scale=scale)

        out = checkpoint(layer, q, k, v, use_reentrant=False)
        torch.autograd.backward(out, loc["dout"])
        return {"out": out.detach(), "dq": q.grad, "dk": k.grad, "dv": v.grad}
    handle = route.start(k, v, ctx)
    out, lse = route.attention(q, handle, attn_forward=forward, softmax_scale=scale, return_lse=True)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), loc["dout"])
    return {"out": out.detach(), "lse": lse, "dq": dq, "dk": dk, "dv": dv}


def _single_rank_calls(
    route: Route,
    rank: int,
    world: int,
    case: dict[str, Any],
    full: dict[str, torch.Tensor],
    pos: torch.Tensor,
    outputs: dict[str, torch.Tensor],
    device: Any,
) -> dict[str, int] | None:
    """Rank 0, a head-split case: one run's outputs of every rank, put back in position order, beside the mode's
    single-rank calls on each head group.  Per batch element and group of ``Hg = H / (W G)`` heads: the route's cuDNN
    helper, then the single-rank backward, on ``[1, W T, Hg, D]`` BF16 operands in the call order (position order
    with the mask; without it the ranks' local rows in rank order, the order of arrival), under
    ``torch.use_deterministic_algorithms(True)``; ``dk`` / ``dv`` widened to the dtype of ``k`` / ``v``.  Returns per
    output the count of differing elements (``-1``: another dtype or shape), None on the other ranks.  The route ran
    the calls of rank ``j`` on GPU ``j`` and these run on GPU 0: equal bits assume the same GPU model, on which cuDNN
    picks the same engine for the same call."""
    batch, tokens, heads, head_dim = case.get("B", 1), case["T"], case["H"], case["D"]
    every_pos: list[Any] = [None] * world
    dist.all_gather_object(every_pos, pos)
    every: list[Any] = [None] * world
    dist.all_gather_object(every, {name: t.cpu() for name, t in outputs.items()})
    if rank != 0:
        return None
    total = world * tokens
    got = _assemble(every, every_pos, total, device)
    causal = case.get("causal", True)
    order = (torch.arange(total) if causal else torch.cat(every_pos)).to(device)
    scale = case.get("scale")
    scale_value = head_dim**-0.5 if scale is None else float(scale)
    kv_dtype = getattr(torch, case.get("kv_dtype", "bfloat16"))
    width = heads // (world * case.get("G", 1))
    backward = route.single_rank_backward()
    g = {name: x.to(device) for name, x in full.items()}
    differing = {name: 0 for name in got}
    with deterministic_algorithms():
        for e in range(batch):
            for h0 in range(0, heads, width):
                cols = slice(h0, h0 + width)
                q, k, v, dout = (g[name][e : e + 1, order, cols].contiguous() for name in ("q", "k", "v", "dout"))
                out, lse = route.torch_cudnn_forward(q, k, v, causal=causal, softmax_scale=scale_value)
                out, lse = out.contiguous(), lse.contiguous()
                dq, dk, dv = backward(q, k, v, out, lse, dout, softmax_scale=scale_value, causal=causal)
                calls = {"out": out, "lse": lse, "dq": dq, "dk": dk.to(kv_dtype), "dv": dv.to(kv_dtype)}
                for name, value in calls.items():
                    if name == "lse":
                        mine = got[name][e : e + 1, cols][:, :, order]
                    else:
                        mine = got[name][e : e + 1, order, cols]
                    n = _differing(mine, value)
                    differing[name] = -1 if n < 0 or differing[name] < 0 else differing[name] + n
    torch.cuda.synchronize(device)
    return differing


def _bits_case(route: Route, rank: int, world: int, case: dict[str, Any], device: Any) -> dict[str, Any]:
    batch, tokens, heads, head_dim = case.get("B", 1), case["T"], case["H"], case["D"]
    kv_dtype = getattr(torch, case.get("kv_dtype", "bfloat16"))
    scale = case.get("scale")
    heads_split = _split(case) == "heads"
    contexts: dict[tuple[Any, ...], Any] = {}
    full = draw_full(batch, world * tokens, heads, head_dim, case["seed"])
    loc: dict[str, torch.Tensor] | None = None
    pos: torch.Tensor | None = None
    runs: dict[str, dict[str, torch.Tensor]] = {}
    found: dict[str, Any] = {"errors": {}, "warnings": {}, "finite": {}, "pairs": {}, "digests": {}}
    found["single_rank"] = None
    for label, (form, options) in BITS_RUNS.items():
        if form == "checkpoint" and not keeps(case):
            continue
        if heads_split and label in BITS_KEYS_ONLY:
            continue
        key = tuple(sorted(options.items()))
        if key not in contexts:
            contexts[key] = device_context(route, rank, {**case, **options}, device)
        ctx = contexts[key]
        if loc is None:
            pos = route.local_positions(ctx).cpu()
            loc = {name: x[:, pos].contiguous().to(device) for name, x in full.items()}
        error = None
        with warnings.catch_warnings(record=True) as caught, deterministic_algorithms():
            warnings.simplefilter("always")
            try:
                outputs = _bits_step(route, ctx, loc, form, kv_dtype, scale)
                torch.cuda.synchronize(device)
            except RuntimeError as exc:  # recorded: every rank meets the same error before a mismatched collective
                error, outputs = f"{type(exc).__name__}: {exc}", {}
        found["errors"][label] = error
        found["warnings"][label] = [f"{w.category.__name__}: {w.message}" for w in caught]
        runs[label] = {name: t.detach() for name, t in outputs.items()}
        found["finite"][label] = all(bool(torch.isfinite(t).all()) for t in runs[label].values())
        found["digests"][label] = {name: _digest(t) for name, t in runs[label].items()}
    for first, second in BITS_PAIRS:
        if first in runs and second in runs and runs[first] and runs[second]:
            shared = [name for name in runs[first] if name in runs[second]]
            found["pairs"][f"{first}~{second}"] = {
                name: _differing(runs[first][name], runs[second][name]) for name in shared
            }
    if heads_split and pos is not None and runs.get("overlap"):  # every rank alike: the run raised on none
        found["single_rank"] = _single_rank_calls(route, rank, world, case, full, pos, runs["overlap"], device)
    return found


def _bits_worker(rank: int, world: int, payload: dict[str, Any], device: Any) -> dict[str, Any]:
    """Every case of ``payload["cases"]`` (det): the runs of :data:`BITS_RUNS` on the same inputs (a head-split case
    without :data:`BITS_KEYS_ONLY`), each under ``torch.use_deterministic_algorithms(True)`` with its errors and
    warnings recorded, per pair of :data:`BITS_PAIRS` the count of differing elements of each output, and per run the
    SHA-256 of each output (the test compares them across two spawns); a head-split case also gives, on rank 0, the
    differing elements of the first run against the single-rank calls on each head group (``"single_rank"``)."""
    route = Route(_mode(payload))
    return {case["name"]: _bits_case(route, rank, world, case, device) for case in payload["cases"]}


def _capture(fn: Callable[[], Any]) -> list[str] | None:
    """``[exception type, message]`` of ``fn`` run inside a CUDA-graph capture, or None when it raised nothing.  The
    capture is thread-local: the NCCL watchdog's event queries on its own thread do not end it."""
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            fn()
    except Exception as error:  # the refusal under test, or anything else: reported as found
        return [type(error).__name__, str(error)]
    return None


def _caught(fn: Callable[[], Any]) -> list[str] | None:
    try:
        fn()
    except Exception as error:  # reported as found
        return [type(error).__name__, str(error)]
    return None


def _refusals_worker(rank: int, world: int, payload: dict[str, Any], device: Any) -> dict[str, Any]:
    route = Route(_mode(payload))
    with route.algorithms():
        return _refusals(route, rank, payload, device)


def _refusals(route: Route, rank: int, payload: dict[str, Any], device: Any) -> dict[str, Any]:
    """Every entry inside a CUDA-graph capture; the attention entries on a stream other than the start's, the explicit
    backward start on a stream other than the forward's and the explicit finish on a stream other than the backward
    start's: each refusal is raised before any collective, a refused handle, saved set or pending stays usable, and
    the calls then run."""
    forward = route.torch_cudnn_forward
    ctx = device_context(route, rank, payload, device)
    generator = torch.Generator().manual_seed(5 + rank)
    shape = (1, payload["T"], payload["H"], payload["D"])
    q, k, v, dout = (torch.randn(*shape, generator=generator).bfloat16().to(device) for _ in range(4))
    found: dict[str, Any] = {}
    found["start"] = _capture(lambda: route.start(k, v, ctx))
    found["gather_start"] = _capture(lambda: route.gather_start(k, v, ctx))
    handle = route.start(k, v, ctx)
    found["attention"] = _capture(lambda: route.attention(q, handle, attn_forward=forward))
    side = torch.cuda.Stream(device)
    with torch.cuda.stream(side):
        found["stream"] = _caught(lambda: route.attention(q, handle, attn_forward=forward))
    found["consumed_after_refusals"] = handle.consumed
    out = route.attention(q, handle, attn_forward=forward)
    explicit = route.gather_start(k, v, ctx)
    found["forward"] = _capture(lambda: route.forward(q, explicit, attn_forward=forward))
    with torch.cuda.stream(side):
        found["forward_stream"] = _caught(lambda: route.forward(q, explicit, attn_forward=forward))
    _, _, saved = route.forward(q, explicit, attn_forward=forward)
    found["backward_start"] = _capture(lambda: route.backward_start(dout, saved))
    with torch.cuda.stream(side):
        found["backward_start_stream"] = _caught(lambda: route.backward_start(dout, saved))
    saved_consumed = bool(saved.consumed)  # before the backward start below consumes it
    dq, pending = route.backward_start(dout, saved)
    found["backward_finish"] = _capture(lambda: route.backward_finish(pending))
    with torch.cuda.stream(side):
        found["backward_finish_stream"] = _caught(lambda: route.backward_finish(pending))
    found["explicit_after_refusals"] = [saved_consumed, bool(pending.finished)]
    dk, dv = route.backward_finish(pending)
    torch.cuda.synchronize(device)
    found["finite"] = all(bool(torch.isfinite(t).all()) for t in (out, dq, dk, dv))
    return found


WORKERS: dict[str, Callable[[int, int, Any, Any], Any]] = {
    "engine": _engine_worker,
    "naive": _naive_worker,
    "order": _order_worker,
    "alert": _alert_worker,
    "bits": _bits_worker,
    "refusals": _refusals_worker,
}


__all__ = [
    "ALERT",
    "BITS_KEYS_ONLY",
    "BITS_PAIRS",
    "BITS_RUNS",
    "CollectiveLog",
    "DEFAULT_REDUCE",
    "DET_CUBLAS_WORKSPACE_CONFIG",
    "DET_MODULE",
    "EXPLICIT_ALERT",
    "MODES",
    "Route",
    "SINGLE_RANK_ALERT",
    "Spawned",
    "WORKERS",
    "deterministic_algorithms",
    "device_context",
    "draw_full",
    "engine_context",
    "facade",
    "forward_outputs",
    "gpu_skip_reason",
    "host_skip_reason",
    "keeps",
    "package",
    "prebuild_single_rank",
    "spawn",
]
