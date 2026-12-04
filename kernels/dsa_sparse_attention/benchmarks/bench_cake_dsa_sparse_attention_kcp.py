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

Benchmark of the context-parallel (KCP) DSA sparse-attention training entries
(``cake_pplx.cake_dsa_sparse_attention_nondet_train_kcp`` and ``..._det_train_kcp``) inside one whole attention layer,
one process per rank (Slurm tasks or ``torchrun``), every rank holding ``T`` tokens of one sequence.

The layer (one per rank, the MLA / DSA attention of a Kimi-class model): model width 7168, ``q_a`` rank 1536 with
RMSNorm, ``q_b`` to ``H`` heads of 128 + 64 columns (``H`` in 64, 96, 128), the ``W_UK`` absorption into the 512
latent columns, the key path ``kv_a`` (512 latent + 64 rope columns, RMSNorm on the latent) packed into ``[T, 576]``
key rows, the sparse attention over the gathered rows (top-k 2048, softmax scale ``192 ** -0.5``), ``W_UV``
(512 -> 128 per head), a sigmoid output gate from its own projection and ``o_proj``.  Every projection is a small
autograd ``Function`` over explicit GEMMs and the same elementwise kernels (``--ew``), so every arm runs the same
kernels on the same inputs; the input's three gradient contributions are summed in one fixed order after the
backward (``dx``).  The backward is ``y.backward(dy)``.

Arms (``--arms``; every arm runs every round, the order rotated and reversed every other round):

* ``kcp``: the autograd entries (``..._train_kcp_start`` then ``..._kcp``) with ``overlap=True``, created in the
  overlap order (``figure`` in the report): key path, start (asynchronous all-gather), query path and gate
  projection under the gather, attention, tail.  The backward runs the tail, the attention backward (it issues the
  dK / dV reduction), the gate projection and the query path under the reduction, the reduction wait (the start
  node) and the key path.
* ``kcp_explicit``: the explicit halves (``..._gather_start`` / ``_forward`` / ``_backward_start`` /
  ``_backward_finish``) in the overlap order of a hand-written schedule: under the reduction the query-path and
  gate dgrads and every deferred weight gradient (``q_a``, ``q_b``, ``W_UK``, gate, ``o_proj``, ``W_UV``).
* ``kcp_explicit_ao`` (named only): the explicit halves in the order autograd runs the ``kcp`` arm (``o_proj`` and
  ``W_UV`` weight gradients before the attention backward).
* ``kcp_det`` (``--mode nondet``, real world size): the ``kcp`` arm on the det package
  (``cake_pplx.cake_dsa_sparse_attention_det_train_kcp``, all-to-all reduction with the fixed-order sum), the det
  column of a nondet row; with the layer extension its selection is the det indexer.  Under ``--mode det`` (the
  ``kcp`` arm is the det package) or the emulation (reduce-scatter only) it is recorded as not applicable.
* ``sync``: the same Cake kernels (the single-rank backend the KCP engine runs) with synchronous collectives in
  today's order: query path, key path, all-gather, attention, tail; backward: tail, attention backward, the
  reduction (waited at once), key path, query path.  Same layout, ``kv_backward`` and reduction as ``kcp``.
* ``async_naive``: the autograd KCP entries with ``overlap=False`` (every collective waited right after its issue),
  created in today's order.
* ``nocomm``: ``sync`` without any collective (static gathered rows): the compute lower bound, a diagnostic.
* ``sota`` (named only, ``--mode nondet``): one of the two strongest non-Cake forms found (with ``sota_fa4``), a
  Megatron-style all-gather CP schedule re-implemented here (synchronous BF16 all-gather; synchronous BF16
  reduce-scatter in the gradient dtype) around the cuDNN frontend's native DSA forward and backward
  (``sparse_attention_forward_wrapper``, ``DSA.sparse_attention_backward_wrapper``), imported lazily.  The packing of
  ``q`` and the index compaction its kernels need run inside the timed step.  When it does not import or refuses the
  shape on any rank (a local probe without collectives), the arm is reported as ``unsupported`` with the reason and
  the other arms run on.
* ``sota_fa4`` (named only, ``--mode nondet``): the same schedule (the ``sota`` arm's collectives and
  ``kv_backward``) around FlashAttention-4's sparse MLA kernels through their private entries, imported lazily:
  ``flash_attn.cute.interface._flash_attn_fwd`` (``q_rope``, ``k_rope [rows, 1, 64]``, ``kv_latent [rows, 1, 512]``,
  ``qv = q_latent``, the gathered-row indices with ``-1`` for an invalid slot, ``causal=False``: the index set alone
  masks, in the rank-major row order; the recompute-P training form returning ``o_lo``) and
  ``_flash_attn_bwd_sparse_mla`` into zeroed FP32 ``dk [rows, 1, 64]`` / ``dv [rows, 1, 512]``.  The inputs are
  strided views (no copy); the row mapping of the indices and the cast and packing of ``dk`` / ``dv`` into the BF16
  ``[gathered rows, 576]`` buffer of the reduce-scatter run inside the timed step.  FlashAttention-4 runs on sm_10x
  and sm_11x only; unsupported as ``sota``.  The faster of ``sota`` and ``sota_fa4`` per row and op is the non-Cake
  baseline.

Ops (``--ops``), every one including its collectives: ``fwd`` and ``bwd`` (the two halves of one step), ``step``
(``fwd`` + ``bwd``) and ``ckpt`` (``torch.utils.checkpoint(..., use_reentrant=False)`` over the whole layer, then
the backward: two forwards and the backward; the explicit arms run two forwards and the backward).

Protocol: eager; one CUDA stream for the compute; before every sample a device
synchronization and a host barrier, an L2 flush (``--l2-flush``), a ``--delay-ms`` GPU sleep (so the host enqueues
ahead of the GPU) and a one-element all-reduce that aligns the ranks' GPU start, then CUDA events around the
forward and the backward on every rank.  ``--warmup`` untimed samples per arm and op kind, then ``--rounds`` rounds
of ``--samples`` samples per arm and op kind.  A sample's time is the maximum over the ranks; a round's figure is
the median of its samples; an arm's figure is the median of its round figures, reported with their ``[min, max]``.
The paired ratios are taken per round: ``arm / sync`` and ``arm / min(sync, async_naive)`` (below 1: the arm is
faster).  Per-op durations come from CUDA events recorded between the layer's ops on the compute stream (node hooks
for the KCP entries' nodes) and are reported for rank ``W - 1`` and rank 0.

Emulation (``--emulate-world E`` with ``E > W``, ``E`` a multiple of ``W``, ``--mode nondet`` with the
reduce-scatter): every rank plays rank ``E - 1`` of ``E`` (``T`` queries over ``E * T`` key positions) and the
collectives are receive-matched: every rank gathers blocks of ``B = ceil((E - 1) T / (W - 1))`` rows (its own
``T`` rows, then static filler rows) and reduce-scatters an ``[W B, 576]`` FP32 accumulator, so it receives and
sends what rank ``E - 1`` of ``E`` would.  The bench routes the engine's collectives through a stand-in for
``torch.distributed`` in the KCP backend module and sets three fields of its context (``num_rows``,
``visible_rows``, the zigzag row table: an identity table, so the row gather of the indices and the reordering copy
of the indexer keys still run); every output of an emulated run is labelled ``emulated``.  The engine then
zero-fills ``W B`` accumulator rows where rank ``E - 1`` of a real run zero-fills ``E T``.  Only the nondet
reduce-scatter rows emulate (``--mode nondet --dkv-reduce reduce_scatter``); ``--check`` runs its ``det`` part at
the real world size.

Check (``--check``, in place of the timing): ``det`` (real world size, all-to-all reduction, under
``torch.use_deterministic_algorithms(True)``): every output of the layer (``y``, ``dx``, every weight gradient,
the key-row gradient, ``out``, ``lse``, ``dq``) of ``kcp`` twice, ``kcp`` under checkpoint, both explicit orders,
``kcp_explicit`` under checkpoint, ``sync``, ``sync`` under checkpoint and ``async_naive`` must have the bits of the
first ``kcp`` step on every rank.  ``nondet`` (the configured geometry, emulated or not): every output of every arm
is finite.  Both: the forward of ``--judge-rows`` sampled query rows per rank is judged against an FP64 oracle built
from the gathered rows, beside the naive BF16 tier of ``tests/cake_naive.py`` (one draw at the production shape;
the 32-draw judge is the tests'); and one ``kcp`` step with ``debug_order=True`` records the query-path backward
nodes that ran after the reduction wait (expected: none).

Both modes also judge the reduced dK / dV of the first ``kcp`` step on ``--judge-key-rows`` sampled key rows (in
all, spread over the ranks that own them), in both norms with the near tie, one draw:

* oracle: for each sampled key row, the FP64 sum over the ranks of every rank's FP64 partial over its own query
  rows (the naive implementation of ``tests/experimental/test_helpers/cake_dsa_sparse_attention_naive.py`` in FP64,
  run on the query rows whose valid slots name a sampled key row, over the gathered rows they name);
* naive-tier estimate: the same per-rank partials from that naive implementation in BF16 (PyTorch's BF16 ops, its
  own accumulation; the partials of chunks of up to 1024 query rows added in BF16), summed in BF16 over the ranks
  in rank order: the naive BF16 tier of the context-parallel split;
* kernel: the owner rank's row of its reduced key-row gradient, in the key-row dtype (the estimate is cast to it);
* verdict: in each norm the kernel's error is at most 1.005 times the estimate's, separately for the latent
  columns (``dkv_latent``, 0:512) and the rope columns (``dk_rope``, 512:576); a failure on any rank, a non-finite
  oracle or no sampled row with a gradient fails it.  The report gives the kernel / estimate error ratios.

An emulated run reduces over its ``W`` real ranks, so its cross-rank sum has the depth of ``W``, not of ``E``; the
``W = 64`` dK / dV row needs 64 real ranks.  The ``W`` sweep runs ``--check`` at a small ``--T`` (1024, say) on 2,
4, 8 and 16 real ranks and compares the ratios over ``W``.

Output: rank 0 writes ``<out>/<tag>.json`` (environment, versions, nodes, protocol, per row and arm the raw
max-over-ranks samples, the statistics and the per-op marks) and ``<out>/<tag>.SUMMARY.txt``.  The report's
``suite`` labels the layer: ``F1`` this attention layer, ``F2`` the layer with the DSA indexer (the cross-family
benchmark).  The exit status is 0 when every Cake arm ran and every check passed.

Rendezvous: ``--rendezvous file`` (default) uses a ``FileStore`` under ``--rdzv-dir`` (default ``<out>/rdzv``; it must
be on storage every node shares) named after ``--run-id`` (default: the Slurm job and step ids, else ``torchrun``'s run
id), with the rank and world size from ``RANK`` / ``WORLD_SIZE`` or ``SLURM_PROCID`` / ``SLURM_NTASKS``;
``--rendezvous env`` uses ``env://`` (``torchrun``).  Official numbers: one process per GPU, whole nodes, no other
work on them.

Examples::

    torchrun --nproc_per_node 4 benchmarks/bench_cake_dsa_sparse_attention_kcp.py --rendezvous env --out results
    srun --ntasks-per-node 4 python benchmarks/bench_cake_dsa_sparse_attention_kcp.py --out $SHARED/results \\
        --emulate-world 64 --heads 64 96 128
    srun --ntasks-per-node 4 python benchmarks/bench_cake_dsa_sparse_attention_kcp.py --out $SHARED/results --check
    # the W sweep of the dK / dV judge: 2, 4, 8 and 16 real ranks (4 per node), small T
    srun --ntasks 16 --ntasks-per-node 4 python benchmarks/bench_cake_dsa_sparse_attention_kcp.py \\
        --out $SHARED/results --check --T 1024 --heads 64 96 128
"""

from __future__ import annotations

import argparse
import faulthandler
import functools
import importlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
import warnings
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

# the family root: ``tests/`` holds the accuracy helpers of the check (imported by ``--check`` only)
FAMILY_ROOT = Path(__file__).resolve().parents[1]
if str(FAMILY_ROOT) not in sys.path:
    sys.path.insert(0, str(FAMILY_ROOT))

BENCH = "bench_cake_dsa_sparse_attention_kcp"
HIDDEN = 7168
Q_RANK = 1536
D_NOPE = 128
D_ROPE = 64
D_LATENT = 512
D_VALUE = 128
KV_COLS = D_LATENT + D_ROPE
HEADS = (64, 96, 128)
MODES = ("nondet", "det")
LAYOUTS = ("contiguous", "zigzag")
OPS = ("fwd", "bwd", "step", "ckpt")
# arm -> (form, creation / schedule order)
ARM_SPEC = {
    "kcp": ("engine", "figure"),
    "kcp_explicit": ("explicit", "figure"),
    "kcp_explicit_ao": ("explicit", "autograd"),
    "kcp_det": ("engine", "figure"),
    "sync": ("sync", "today"),
    "async_naive": ("engine", "today"),
    "nocomm": ("nocomm", "today"),
    "sota": ("sota", "today"),
    "sota_fa4": ("sota_fa4", "today"),
}
ARMS = tuple(ARM_SPEC)
DEFAULT_ARMS = ("kcp", "kcp_explicit", "kcp_det", "sync", "async_naive", "nocomm")
# a Cake arm that fails to build ends the run (an ``ArmNotApplicable`` refusal is recorded instead)
CAKE_ARMS = (
    "kcp",
    "kcp_explicit",
    "kcp_explicit_ao",
    "kcp_det",
    "sync",
    "async_naive",
    "nocomm",
)
# the non-Cake arms: a local probe decides whether they run; their forward judge is a diagnostic
SOTA_ARMS = ("sota", "sota_fa4")
BASELINE = "sync"
BEST_OF = ("sync", "async_naive")
L2_FLUSH_BYTES = 256 << 20
SLEEP_CYCLES_PER_MS = 1.9e6
SOTA_LABEL = "Megatron-style all-gather CP schedule, re-implemented, cuDNN frontend native DSA kernels"
SOTA_FA4_LABEL = (
    "Megatron-style all-gather CP schedule, re-implemented, "
    "FlashAttention-4 sparse MLA kernels (FP32 dK / dV)"
)
# the outputs the check compares (``indices_sorted``: the layer extension's selected key positions, sorted per row)
CHECK_KEYS = (
    "y",
    "dx",
    "dw_o",
    "dw_g",
    "dw_uv",
    "dw_uk",
    "dw_qb",
    "dw_qa",
    "dw_kva",
    "dg_qa",
    "dg_kv",
    "d_rows",
    "out",
    "lse",
    "dq_latent",
    "dq_rope",
    "indices_sorted",
)
DET_RUNS = (
    ("kcp", "step"),
    ("kcp", "step"),
    ("kcp", "ckpt"),
    ("kcp_explicit", "step"),
    ("kcp_explicit_ao", "step"),
    ("kcp_explicit", "ckpt"),
    ("sync", "step"),
    ("sync", "ckpt"),
    ("async_naive", "step"),
)
NONDET_RUNS = (
    ("kcp", "step"),
    ("kcp", "ckpt"),
    ("kcp_explicit", "step"),
    ("sync", "step"),
    ("async_naive", "step"),
    ("nocomm", "step"),
)
JUDGED_ARMS = ("kcp", "sync", "sota", "sota_fa4")
# query rows per naive call of the dK / dV key-row judge (bounds its FP64 [rows, H, 576] outputs)
JUDGE_KEY_CHUNK = 1024


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def in_backward() -> bool:
    """Whether the caller runs inside a backward pass (an activation-checkpoint recompute)."""
    task = getattr(torch._C, "_current_graph_task_id", None)
    return task is not None and task() != -1


def median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def spread_stats(xs: list[float]) -> dict:
    if not xs:
        return {"median": float("nan"), "min": float("nan"), "max": float("nan")}
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}


def random_tensor(gen, shape, scale, device, dtype=torch.bfloat16) -> torch.Tensor:
    """``scale * randn`` in ``dtype``, drawn in chunks (bounded FP32 temporaries)."""
    t = torch.empty(*shape, dtype=dtype, device=device)
    flat = t.view(-1)
    step = 1 << 26
    for i in range(0, flat.numel(), step):
        j = min(flat.numel(), i + step)
        flat[i:j].copy_(torch.randn(j - i, device=device, generator=gen) * scale)
    return t


# ---------------------------------------------------------------------------------------------------------------------
# Runtime: process group, agreement, elementwise ops, marks
# ---------------------------------------------------------------------------------------------------------------------


class Elementwise:
    """The layer's elementwise ops (RMSNorm forward / backward, the sigmoid gate, the fixed-order sum of the input
    gradients): FP32 math, BF16 outputs; through ``torch.compile`` (``"compile"``) or plain torch ops
    (``"eager"``).  The same functions in every arm."""

    def __init__(self, mode: str) -> None:
        bf16 = torch.bfloat16
        self.mode = mode

        def rms_fwd(x, w):
            xf = x.float()
            rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
            return (xf * rstd * w).to(bf16), rstd

        def rms_bwd(x, w, rstd, dy):
            xhat = x.float() * rstd
            g = dy.float() * w
            dx = rstd * (g - xhat * (g * xhat).mean(-1, keepdim=True))
            dw = (dy.float() * xhat).sum(0)
            return dx.to(bf16), dw

        def gate_fwd(o, gl):
            return (o.float() * torch.sigmoid(gl.float())).to(bf16)

        def gate_bwd(d_og, o, gl):
            s = torch.sigmoid(gl.float())
            dog = d_og.float()
            return (dog * s).to(bf16), (dog * o.float() * s * (1.0 - s)).to(bf16)

        def sum3(a, b, c):
            return ((a.float() + b.float()) + c.float()).to(bf16)

        fns = dict(
            rms_fwd=rms_fwd,
            rms_bwd=rms_bwd,
            gate_fwd=gate_fwd,
            gate_bwd=gate_bwd,
            sum3=sum3,
        )
        if mode == "compile":
            config = getattr(getattr(torch, "_dynamo", None), "config", None)
            for name in ("recompile_limit", "cache_size_limit"):
                if config is not None and isinstance(getattr(config, name, None), int):
                    setattr(config, name, max(getattr(config, name), 64))
        for name, fn in fns.items():
            setattr(
                self,
                name,
                torch.compile(fn, dynamic=False, fullgraph=True)
                if mode == "compile"
                else fn,
            )


class Marks:
    """CUDA events recorded between the layer's ops on the compute stream (a call while another stream is current
    is ignored).  A forward op recorded inside a backward (an activation-checkpoint recompute) is named
    ``rc_<op>``."""

    def __init__(self, comp: torch.cuda.Stream) -> None:
        self.comp = comp
        self.on = False
        self.events: list[tuple[str, torch.cuda.Event]] = []

    def start(self) -> None:
        self.events = []
        self.on = True

    def __call__(self, name: str) -> None:
        if not self.on:
            return
        if torch.cuda.current_stream().cuda_stream != self.comp.cuda_stream:
            return
        if not name.startswith("b_") and in_backward():
            name = "rc_" + name
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((name, event))

    def read(self, e0: torch.cuda.Event) -> list[tuple[str, float]]:
        """``(name, ms since the previous mark)`` of the sample that started at ``e0`` (after a synchronization)."""
        out, prev = [], e0
        for name, event in self.events:
            out.append((name, round(prev.elapsed_time(event), 4)))
            prev = event
        self.on = False
        self.events = []
        return out


class Runtime:
    """This process's rank, device, groups (the world NCCL group for the start alignment, one NCCL group of all
    ranks for the attention collectives, a gloo group for host agreement), compute stream, marks and elementwise
    ops.  :meth:`guarded` keeps the ranks' collective sequences paired: every rank agrees on success before anything
    waits on the device, and a failure on any rank ends every rank."""

    def __init__(self, args: argparse.Namespace) -> None:
        env = os.environ
        self.host = platform.node()
        rank = int(env.get("RANK", env.get("SLURM_PROCID", "0")))
        world = int(env.get("WORLD_SIZE", env.get("SLURM_NTASKS", "1")))
        self.local_rank = int(env.get("LOCAL_RANK", env.get("SLURM_LOCALID", "0")))
        count = torch.cuda.device_count()
        if count == 0:
            raise RuntimeError("no CUDA device is visible")
        self.device = torch.device("cuda", self.local_rank % count)
        torch.cuda.set_device(self.device)
        timeout = timedelta(minutes=args.nccl_timeout_min)
        self.store_path: Optional[Path] = None
        if args.rendezvous == "file":
            run_id = args.run_id
            if not run_id and env.get("SLURM_JOB_ID"):
                run_id = f"{env['SLURM_JOB_ID']}.{env.get('SLURM_STEP_ID', 'x')}"
            if not run_id and env.get("TORCHELASTIC_RUN_ID", "none") != "none":
                run_id = env["TORCHELASTIC_RUN_ID"]
            if not run_id:
                raise RuntimeError(
                    "--rendezvous file needs --run-id (or the Slurm job / step ids)"
                )
            rdzv_dir = Path(args.rdzv_dir) if args.rdzv_dir else Path(args.out) / "rdzv"
            rdzv_dir.mkdir(parents=True, exist_ok=True)
            self.store_path = rdzv_dir / f"{BENCH}.{run_id}.store"
            dist.init_process_group(
                "nccl",
                init_method=f"file://{self.store_path}",
                rank=rank,
                world_size=world,
                device_id=self.device,
                timeout=timeout,
            )
        else:
            dist.init_process_group(
                "nccl",
                init_method="env://",
                rank=rank,
                world_size=world,
                device_id=self.device,
                timeout=timeout,
            )
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.gloo = dist.new_group(backend="gloo", timeout=timeout)
        self.cp = dist.new_group(
            ranks=list(range(self.world)), backend="nccl", timeout=timeout
        )
        self.comp = torch.cuda.Stream(device=self.device)
        self.marks = Marks(self.comp)
        self.ew: Optional[Elementwise] = None
        self.doc: Optional[dict] = None
        self.out_paths: Optional[tuple[Path, Path]] = None

    def log(self, msg: str) -> None:
        print(f"[{BENCH} {utc()} {self.host} r{self.rank}] {msg}", flush=True)

    def agree(self, ok: bool) -> bool:
        """Host-only agreement (gloo): True when every rank passes True.  No device synchronization."""
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.gloo)
        return int(flag) == 1

    def gather(self, obj: Any) -> list:
        every: list = [None] * self.world
        dist.all_gather_object(every, obj, group=self.gloo)
        return every

    def hbar(self) -> None:
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.gloo)

    def guarded(self, what: str, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` (enqueue only); every rank agrees on success before anything waits on the device."""
        err = None
        result = None
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 - every rank must learn of it before any device wait
            err = (
                f"{what}: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-3000:]}"
            )
        if not self.agree(err is None):
            self.abort(what, self.gather(err))
        return result

    def abort(self, what: str, errors: list) -> None:
        """A rank failed after possibly enqueuing collectives: record, write rank 0's report and leave every rank
        without a device synchronization (peers may hold unpaired NCCL work)."""
        reasons = [f"rank {r}: {e}" for r, e in enumerate(errors) if e]
        for line in reasons[:4]:
            self.log("FAIL " + line[:2000])
        if self.rank == 0 and self.doc is not None and self.out_paths is not None:
            self.doc.setdefault("fails", []).extend(
                [f"aborted at {what}"] + [x[:4000] for x in reasons]
            )
            self.doc["end"] = utc()
            write_report(self.doc, *self.out_paths)
        sys.stdout.flush()
        os._exit(1)

    def probe_elementwise(self, mode: str) -> tuple[Elementwise, Optional[str]]:
        """``"compile"`` only if a probe compile works on every rank, else ``"eager"``."""
        if mode != "compile":
            return Elementwise("eager"), None
        err = None
        try:
            ew = Elementwise("compile")
            a = torch.randn(64, 128, device=self.device).to(torch.bfloat16)
            w = torch.ones(128, device=self.device)
            y, r = ew.rms_fwd(a, w)
            ew.rms_bwd(a, w, r, y)
            torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"[:600]
        if self.agree(err is None):
            return ew, None
        return Elementwise("eager"), err or "the compile probe failed on another rank"


# ---------------------------------------------------------------------------------------------------------------------
# Geometry and emulation
# ---------------------------------------------------------------------------------------------------------------------


def zigzag_row_table(world: int, tokens: int, device) -> torch.Tensor:
    """int32 ``[S + 2]``: entry ``1 + p`` is the rank-major gathered row of position ``p`` under the zigzag layout
    (rank ``r`` holds chunk ``r`` then chunk ``2 W - 1 - r`` of ``T / 2`` positions); entries 0 and ``S + 1`` are
    -1.  The same table the KCP engine maps the attention's positions with."""
    S, c = world * tokens, tokens // 2
    position = torch.arange(S, dtype=torch.int64, device=device)
    chunk = torch.div(position, c, rounding_mode="floor")
    row = position + c * torch.where(chunk < world, chunk, 4 * world - 1 - 3 * chunk)
    table = torch.full((S + 2,), -1, dtype=torch.int32, device=device)
    table[1 : S + 1] = row.to(torch.int32)
    return table


def rank_positions(world: int, rank: int, tokens: int, layout: str) -> list[int]:
    """The global positions of ``rank``'s tokens in local order (``layout`` of ``world`` ranks)."""
    if layout == "contiguous":
        return list(range(rank * tokens, (rank + 1) * tokens))
    c = tokens // 2
    return list(range(rank * c, (rank + 1) * c)) + list(
        range((2 * world - 1 - rank) * c, (2 * world - rank) * c)
    )


class Geometry:
    """One rank's sequence geometry.  Real (``emulate_world`` 0 or at most ``W``): ``S = W T`` positions, gathered
    rows ``W T``, the kernels see ``(rank + 1) T`` rows (contiguous) or ``S`` (zigzag).  Emulated: every rank plays
    rank ``E - 1`` of ``E`` (``S = E T``, the kernels see ``E T`` rows, positions are rows) and gathers blocks of
    ``B = ceil((E - 1) T / (W - 1))`` rows (``W B`` gathered rows)."""

    def __init__(
        self, world: int, rank: int, tokens: int, layout: str, emulate_world: int
    ) -> None:
        if layout == "zigzag" and tokens % 2:
            raise ValueError(f"layout zigzag needs an even T, got {tokens}")
        self.world, self.rank, self.T, self.layout = world, rank, tokens, layout
        E = int(emulate_world or 0)
        self.emulated = E > world
        if self.emulated:
            if world < 2:
                raise ValueError("--emulate-world needs at least two ranks")
            if E % world:
                raise ValueError(
                    f"--emulate-world {E} is not a multiple of the world size {world}"
                )
            self.E = E
            self.block = -(-(E - 1) * tokens // (world - 1))
            self.seq = E * tokens
            self.num_rows = world * self.block
            self.visible_rows = self.seq
            self.played_rank = E - 1
        else:
            self.E = world
            self.block = tokens
            self.seq = world * tokens
            self.num_rows = self.seq
            self.visible_rows = (
                (rank + 1) * tokens if layout == "contiguous" else self.seq
            )
            self.played_rank = rank
        # this rank's own rows in the rank-major gathered buffer
        self.own_rows = (rank * self.block, rank * self.block + tokens)
        self.positions = rank_positions(self.E, self.played_rank, tokens, layout)
        self._table: Optional[torch.Tensor] = None

    def query_segments(self) -> list[tuple[int, int, int]]:
        """``(q0, q1, key_end)`` per run of consecutive positions of this rank's queries: ``key_end`` is one past
        the last position of the run (the causal key prefix of its last query)."""
        cuts = [0]
        for i in range(1, self.T):
            if self.positions[i] != self.positions[i - 1] + 1:
                cuts.append(i)
        cuts.append(self.T)
        return [(a, b, self.positions[b - 1] + 1) for a, b in zip(cuts, cuts[1:])]

    def table(self, device) -> Optional[torch.Tensor]:
        """The row table of the zigzag layout, int32 ``[num_rows + 2]`` (None: contiguous, positions are rows).
        Emulated zigzag runs get an identity table (positions are rows) so that the row gather of the indices and
        the reordering copy of the indexer keys still run."""
        if self.layout != "zigzag":
            return None
        if self._table is None:
            if self.emulated:
                table = torch.full(
                    (self.num_rows + 2,), -1, dtype=torch.int32, device=device
                )
                table[1 : self.num_rows + 1] = torch.arange(
                    self.num_rows, dtype=torch.int32, device=device
                )
                self._table = table
            else:
                self._table = zigzag_row_table(self.world, self.T, device)
        return self._table

    def map_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """The gathered rows of int32 global positions (-1 stays -1): the engine's own mapping."""
        table = self.table(indices.device)
        if table is None:
            return indices
        slot = indices.clamp(-1, self.num_rows).add_(1)
        return table.index_select(0, slot.view(-1)).view(indices.shape)

    def meta(self) -> dict:
        return {
            "world_size": self.world,
            "tokens_per_rank": self.T,
            "layout": self.layout,
            "emulated": self.emulated,
            "emulated_world": self.E if self.emulated else None,
            "played_rank": "E - 1" if self.emulated else "own",
            "block_rows": self.block,
            "positions": self.seq,
            "gathered_rows": self.num_rows,
            "all_gather_receive_bytes": (self.world - 1) * self.block * KV_COLS * 2,
            "reduce_scatter_send_bytes_fp32": (self.world - 1)
            * self.block
            * KV_COLS
            * 4,
        }


class _CopyBackWork:
    """The work of an emulated reduce-scatter: its ``wait`` makes the current stream wait and copies the first
    ``T`` received rows into the caller's output."""

    def __init__(self, work: Any, out: torch.Tensor, recv: torch.Tensor) -> None:
        self.work, self.out, self.recv = work, out, recv

    def wait(self, *args: Any, **kwargs: Any) -> bool:
        if self.work is not None:
            self.work.wait(*args, **kwargs)
            self.out.copy_(self.recv[: self.out.shape[0]])
            self.work = None
            self.recv = None
        return True


class EmulatedCollectives:
    """Stands in for ``torch.distributed`` in an emulated run (the KCP backend module's ``dist`` and the bench
    arms' collectives): an all-gather of ``T`` rows into ``W B`` rows sends a static ``[B, cols]`` block (this
    rank's rows, then filler rows), and a reduce-scatter of ``W B`` rows into ``T`` rows receives a ``[B, cols]``
    block and keeps its first ``T`` rows.  Every other call goes to ``torch.distributed``."""

    def __init__(self, geo: Geometry, device, seed: int) -> None:
        self._geo = geo
        self._device = device
        self._pads: dict = {}
        self._gen = torch.Generator(device=device)
        self._gen.manual_seed(seed)

    def __getattr__(self, name: str) -> Any:
        return getattr(dist, name)

    def pad(self, cols: int, dtype: torch.dtype) -> torch.Tensor:
        key = (cols, dtype)
        if key not in self._pads:
            self._pads[key] = random_tensor(
                self._gen, (self._geo.block, cols), 1.0, self._device, dtype
            )
        return self._pads[key]

    def all_gather_into_tensor(
        self, output_tensor, input_tensor, group=None, async_op=False
    ):
        geo = self._geo
        if (
            input_tensor.shape[0] == geo.T
            and output_tensor.shape[0] == geo.world * geo.block
        ):
            pad = self.pad(int(input_tensor.shape[1]), input_tensor.dtype)
            pad[: geo.T].copy_(input_tensor)
            input_tensor = pad
        return dist.all_gather_into_tensor(
            output_tensor, input_tensor, group=group, async_op=async_op
        )

    def reduce_scatter_tensor(
        self, output, input, op=dist.ReduceOp.SUM, group=None, async_op=False
    ):
        geo = self._geo
        if output.shape[0] == geo.T and input.shape[0] == geo.world * geo.block:
            recv = torch.empty(
                (geo.block,) + tuple(output.shape[1:]),
                dtype=output.dtype,
                device=output.device,
            )
            work = dist.reduce_scatter_tensor(
                recv, input, op=op, group=group, async_op=async_op
            )
            if async_op:
                return _CopyBackWork(work, output, recv)
            output.copy_(recv[: geo.T])
            return work
        return dist.reduce_scatter_tensor(
            output, input, op=op, group=group, async_op=async_op
        )

    def all_to_all_single(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "the emulation is receive-matched for the reduce-scatter only: all_to_all rows need the real world size"
        )


def causal_topk(
    positions: torch.Tensor, topk: int, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per query: ``topk`` uniform random keys among the positions at or before its own (valid slots first, -1
    after), int32 ``[T, topk]``, and the int32 ``[T]`` valid counts."""
    device = positions.device
    T = int(positions.numel())
    out = torch.empty(T, topk, dtype=torch.int32, device=device)
    for r0 in range(0, T, 256):
        r1 = min(T, r0 + 256)
        pos = positions[r0:r1]
        n_keys = max(int(pos.max()) + 1, topk)
        keys = torch.arange(n_keys, device=device)
        score = torch.rand(r1 - r0, n_keys, device=device, generator=gen)
        score.masked_fill_(keys[None, :] > pos[:, None], float("-inf"))
        val, idx = score.topk(topk, dim=-1)
        out[r0:r1] = idx.masked_fill(torch.isinf(val), -1).to(torch.int32)
        del score, val, idx
    return out, (out >= 0).sum(1).to(torch.int32)


def kcp_api(mode: str) -> SimpleNamespace:
    """The KCP entries of ``mode``, the KCP backend module (the emulation's patch point) and the single-rank backend
    whose kernels the KCP engine runs."""
    module = importlib.import_module(
        f"cake_pplx.cake_dsa_sparse_attention_{mode}_train_kcp"
    )
    prefix = f"cake_dsa_sparse_attention_{mode}_train_kcp"
    backend = importlib.import_module(
        f"cake_pplx._backends.cake_dsa_sparse_attention_{mode}_train_kcp.cake_kcp"
    )
    return SimpleNamespace(
        mode=mode,
        module=module,
        build_context=getattr(module, prefix + "_build_context"),
        start=getattr(module, prefix + "_start"),
        attention=getattr(module, f"cake_dsa_sparse_attention_{mode}_kcp"),
        gather_start=getattr(module, prefix + "_gather_start"),
        forward=getattr(module, prefix + "_forward"),
        backward_start=getattr(module, prefix + "_backward_start"),
        backward_finish=getattr(module, prefix + "_backward_finish"),
        workspace_bytes=getattr(module, prefix + "_workspace_bytes"),
        comm_bytes=getattr(module, prefix + "_comm_bytes"),
        backend=backend,
        # the single-rank backend exactly as the KCP backend resolves it
        single_rank=backend._single_rank.module("cake_backend"),
    )


# ---------------------------------------------------------------------------------------------------------------------
# The layer's ops (shared by the autograd Functions and the explicit schedules)
# ---------------------------------------------------------------------------------------------------------------------


class LayerOps:
    """Every GEMM and elementwise op of the layer, each followed by its mark; the autograd Functions and the
    explicit schedules call these same functions."""

    def __init__(self, layer: "Layer") -> None:
        self.L = layer

    # forward
    def kv(self, x):
        L = self.L
        kv_raw = torch.mm(x, L.w["w_kva"].t())
        lat, rstd = L.ew.rms_fwd(kv_raw[:, :D_LATENT], L.w["g_kv"])
        rows = torch.empty(L.T, KV_COLS, dtype=L.kv_dtype, device=x.device)
        rows[:, :D_LATENT].copy_(lat)
        rows[:, D_LATENT:].copy_(kv_raw[:, D_LATENT:])
        L.mk("kv")
        return rows, kv_raw, rstd

    def qa(self, x):
        L = self.L
        qa_raw = torch.mm(x, L.w["w_qa"].t())
        qa, rstd = L.ew.rms_fwd(qa_raw, L.w["g_qa"])
        L.mk("qa")
        return qa, qa_raw, rstd

    def qb(self, qa):
        L = self.L
        qb = torch.mm(qa, L.w["w_qb"].t())
        qb3 = qb.view(L.T, L.H, D_NOPE + D_ROPE)
        ql_hm = torch.bmm(qb3[:, :, :D_NOPE].transpose(0, 1), L.w["w_uk"])
        L.mk("qb")
        # q_latent: head-major storage read in place; q_rope: a strided slice of q_b's output
        return ql_hm.transpose(0, 1), qb3[:, :, D_NOPE:], qb

    def g(self, x):
        L = self.L
        gl = torch.mm(x, L.w["w_g"].t())
        L.mk("g")
        return gl

    def uv(self, out):
        L = self.L
        o_dense = torch.empty(
            L.T, L.H * D_VALUE, dtype=torch.bfloat16, device=out.device
        )
        torch.bmm(
            out.transpose(0, 1),
            L.w["w_uv"],
            out=o_dense.view(L.T, L.H, D_VALUE).transpose(0, 1),
        )
        L.mk("uv")
        return o_dense

    def gate_o(self, o_dense, gl):
        L = self.L
        og = L.ew.gate_fwd(o_dense, gl)
        y = torch.mm(og, L.w["w_o"].t())
        L.mk("gate_o")
        return y, og

    # backward
    def b_o(self, dy):
        d_og = torch.mm(dy, self.L.w["w_o"])
        self.L.mk("b_o")
        return d_og

    def b_o_w(self, dy, og):
        dw = torch.mm(dy.t(), og)
        self.L.mk("b_o_w")
        return dw

    def b_gate(self, d_og, o_dense, gl):
        d_o, d_gl = self.L.ew.gate_bwd(d_og, o_dense, gl)
        self.L.mk("b_gate")
        return d_o, d_gl

    def b_g(self, d_gl):
        dx = torch.mm(d_gl, self.L.w["w_g"])
        self.L.mk("b_g")
        return dx

    def b_g_w(self, d_gl, x):
        dw = torch.mm(d_gl.t(), x)
        self.L.mk("b_g_w")
        return dw

    def b_uv(self, d_o):
        L = self.L
        d_out = torch.empty(L.T, L.H, D_LATENT, dtype=torch.bfloat16, device=d_o.device)
        torch.bmm(
            d_o.view(L.T, L.H, D_VALUE).transpose(0, 1),
            L.w["w_uv"].transpose(1, 2),
            out=d_out.transpose(0, 1),
        )
        L.mk("b_uv")
        return d_out

    def b_uv_w(self, out, d_o):
        L = self.L
        dw = torch.bmm(
            out.transpose(0, 1).transpose(1, 2),
            d_o.view(L.T, L.H, D_VALUE).transpose(0, 1),
        )
        L.mk("b_uv_w")
        return dw

    def b_qb(self, dql, dqr):
        L = self.L
        dqb = torch.empty(
            L.T, L.H * (D_NOPE + D_ROPE), dtype=torch.bfloat16, device=dql.device
        )
        dqb3 = dqb.view(L.T, L.H, D_NOPE + D_ROPE)
        torch.bmm(
            dql.transpose(0, 1),
            L.w["w_uk"].transpose(1, 2),
            out=dqb3[:, :, :D_NOPE].transpose(0, 1),
        )
        dqb3[:, :, D_NOPE:].copy_(dqr)
        d_qa = torch.mm(dqb, L.w["w_qb"])
        L.mk("b_qb")
        return dqb, d_qa

    def b_qb_w(self, qb, dql, dqb, qa):
        L = self.L
        q_nope_hm = qb.view(L.T, L.H, D_NOPE + D_ROPE)[:, :, :D_NOPE].transpose(0, 1)
        dw_uk = torch.bmm(q_nope_hm.transpose(1, 2), dql.transpose(0, 1))
        dw_qb = torch.mm(dqb.t(), qa)
        L.mk("b_qb_w")
        return dw_uk, dw_qb

    def b_qa(self, d_qa, qa_raw, rstd):
        L = self.L
        d_qa_raw, dg_qa = L.ew.rms_bwd(qa_raw, L.w["g_qa"], rstd, d_qa)
        dx = torch.mm(d_qa_raw, L.w["w_qa"])
        L.mk("b_qa")
        return d_qa_raw, dg_qa, dx

    def b_qa_w(self, d_qa_raw, x):
        dw = torch.mm(d_qa_raw.t(), x)
        self.L.mk("b_qa_w")
        return dw

    def b_kv(self, d_rows, kv_raw, rstd):
        L = self.L
        d_lat, dg_kv = L.ew.rms_bwd(
            kv_raw[:, :D_LATENT], L.w["g_kv"], rstd, d_rows[:, :D_LATENT]
        )
        dkv_raw = torch.empty(L.T, KV_COLS, dtype=torch.bfloat16, device=d_rows.device)
        dkv_raw[:, :D_LATENT].copy_(d_lat)
        dkv_raw[:, D_LATENT:].copy_(d_rows[:, D_LATENT:])
        dx = torch.mm(dkv_raw, L.w["w_kva"])
        L.mk("b_kv")
        return dx, dkv_raw, dg_kv

    def b_kv_w(self, dkv_raw, x):
        dw = torch.mm(dkv_raw.t(), x)
        self.L.mk("b_kv_w")
        return dw

    def b_sum(self, dx_g, dx_q, dx_kv):
        dx = self.L.ew.sum3(dx_g, dx_q, dx_kv)
        self.L.mk("b_sum")
        return dx


class _KeyPathFn(torch.autograd.Function):
    """``x`` -> packed key rows ``[T, 576]`` (``kv_a`` GEMM, latent RMSNorm)."""

    @staticmethod
    def forward(ctx, x, w_kva, g_kv, ops):
        rows, kv_raw, rstd = ops.kv(x)
        ctx.ops = ops
        ctx.save_for_backward(x, kv_raw, rstd)
        return rows

    @staticmethod
    @once_differentiable
    def backward(ctx, d_rows):
        x, kv_raw, rstd = ctx.saved_tensors
        dx, dkv_raw, dg_kv = ctx.ops.b_kv(d_rows, kv_raw, rstd)
        dw = ctx.ops.b_kv_w(dkv_raw, x)
        return dx, dw, dg_kv, None


class _QueryAFn(torch.autograd.Function):
    """``x`` -> ``q_a`` (GEMM, RMSNorm)."""

    @staticmethod
    def forward(ctx, x, w_qa, g_qa, ops):
        qa, qa_raw, rstd = ops.qa(x)
        ctx.ops = ops
        ctx.save_for_backward(x, qa_raw, rstd)
        return qa

    @staticmethod
    @once_differentiable
    def backward(ctx, d_qa):
        x, qa_raw, rstd = ctx.saved_tensors
        d_qa_raw, dg_qa, dx = ctx.ops.b_qa(d_qa, qa_raw, rstd)
        dw = ctx.ops.b_qa_w(d_qa_raw, x)
        return dx, dw, dg_qa, None


class _QueryBFn(torch.autograd.Function):
    """``q_a`` -> ``(q_latent, q_rope)`` (``q_b`` GEMM, ``W_UK`` absorption)."""

    @staticmethod
    def forward(ctx, qa, w_qb, w_uk, ops):
        q_latent, q_rope, qb = ops.qb(qa)
        ctx.ops = ops
        ctx.save_for_backward(qa, qb)
        return q_latent, q_rope

    @staticmethod
    @once_differentiable
    def backward(ctx, dql, dqr):
        qa, qb = ctx.saved_tensors
        dqb, d_qa = ctx.ops.b_qb(dql, dqr)
        dw_uk, dw_qb = ctx.ops.b_qb_w(qb, dql, dqb, qa)
        return d_qa, dw_qb, dw_uk, None


class _GateProjFn(torch.autograd.Function):
    """``x`` -> gate logits."""

    @staticmethod
    def forward(ctx, x, w_g, ops):
        ctx.ops = ops
        ctx.save_for_backward(x)
        return ops.g(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, d_gl):
        (x,) = ctx.saved_tensors
        return ctx.ops.b_g(d_gl), ctx.ops.b_g_w(d_gl, x), None


class _ValueUpFn(torch.autograd.Function):
    """attention ``out [T, H, 512]`` -> ``[T, H * 128]`` (``W_UV``)."""

    @staticmethod
    def forward(ctx, out, w_uv, ops):
        ctx.ops = ops
        ctx.save_for_backward(out)
        return ops.uv(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, d_o):
        (out,) = ctx.saved_tensors
        d_out = ctx.ops.b_uv(d_o)
        return d_out, ctx.ops.b_uv_w(out, d_o), None


class _GateOutFn(torch.autograd.Function):
    """``(o, gate logits)`` -> ``y`` (sigmoid gate, ``o_proj``)."""

    @staticmethod
    def forward(ctx, o_dense, gl, w_o, ops):
        y, og = ops.gate_o(o_dense, gl)
        ctx.ops = ops
        ctx.save_for_backward(o_dense, gl, og)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        o_dense, gl, og = ctx.saved_tensors
        d_og = ctx.ops.b_o(dy)
        dw_o = ctx.ops.b_o_w(dy, og)
        d_o, d_gl = ctx.ops.b_gate(d_og, o_dense, gl)
        return d_o, d_gl, dw_o, None


# ---------------------------------------------------------------------------------------------------------------------
# Attention adapters: the KCP entries, the bench's synchronous / no-communication Cake form, the non-Cake form
# ---------------------------------------------------------------------------------------------------------------------


class EngineAdapter:
    """The autograd KCP entries of ``api`` (default: the layer's mode) on one context (``overlap`` as the context
    has it)."""

    def __init__(
        self,
        layer: "Layer",
        ctx: Any,
        *,
        quiet_order: bool,
        api: Optional[SimpleNamespace] = None,
        attn_kw: Optional[dict] = None,
    ) -> None:
        self.L, self.ctx, self.quiet_order = layer, ctx, quiet_order
        self.api = api if api is not None else layer.api
        self.attn_kw = attn_kw if attn_kw is not None else layer.attn_kw

    def begin(self, rows, ik):
        handle = self.api.start(rows, self.ctx, index_k=ik)
        self.L.mk("ag_issue")
        return handle

    def index_keys(self, handle):
        keys = handle.index_keys(wait_all=self.L.index_wait_all)
        self.L.mk("index_keys")
        return keys

    def attend(
        self, q_latent, q_rope, rows, handle, indices, topk_length, overlap_with
    ):
        L = self.L
        start_node = handle.token.grad_fn if handle.token is not None else None
        with warnings.catch_warnings():
            if self.quiet_order:
                # today's creation order: the query path precedes the start on purpose
                warnings.filterwarnings("ignore", message=".*were created before.*")
            out, lse = self.api.attention(
                q_latent,
                q_rope,
                handle,
                indices,
                topk_length=topk_length,
                softmax_scale=L.scale,
                return_lse=True,
                overlap_with=overlap_with,
                **self.attn_kw,
            )
        L.mk("attn")
        if L.mk.on and not in_backward():
            out.grad_fn.register_hook(lambda gi, go: L.mk("b_attn"))
            if start_node is not None:
                start_node.register_hook(lambda gi, go: L.mk("b_rs_wait"))
        return out, lse


class _BenchCall:
    __slots__ = ("gathered", "send", "gathered_index")

    def __init__(self, gathered, send, gathered_index) -> None:
        self.gathered, self.send, self.gathered_index = gathered, send, gathered_index


class BenchAdapter:
    """The ``sync`` arm (synchronous collectives) or the ``nocomm`` arm (static gathered rows) around the Cake
    single-rank kernels, called as the KCP engine calls them (same buffers, mapping, accumulator and reduction)."""

    def __init__(self, layer: "Layer", *, comm: bool) -> None:
        self.L, self.comm = layer, comm
        self.keep = layer.kv_backward == "keep" or not comm

    # gathers (program order, outside the attention Function)
    def begin(self, rows, ik):
        L = self.L
        if not self.comm:
            return _BenchCall(
                L.static_kv(), None, L.static_index() if ik is not None else None
            )
        send = rows.detach()
        if send.dtype != torch.bfloat16 or not send.is_contiguous():
            send = send.to(torch.bfloat16).contiguous()
        gathered_index = None
        if ik is not None:
            gathered_index = torch.empty(
                L.geo.num_rows, ik.shape[1], dtype=torch.bfloat16, device=ik.device
            )
            L.coll.all_gather_into_tensor(
                gathered_index, ik.detach().contiguous(), group=L.rt.cp
            )
        gathered = torch.empty(
            L.geo.num_rows, KV_COLS, dtype=torch.bfloat16, device=send.device
        )
        L.coll.all_gather_into_tensor(gathered, send, group=L.rt.cp)
        L.mk("ag")
        return _BenchCall(gathered, send, gathered_index)

    def index_keys(self, call):
        L = self.L
        keys = call.gathered_index
        table = L.geo.table(keys.device)
        if table is not None:
            keys = keys.index_select(0, table[1 : L.geo.num_rows + 1])
        L.mk("index_keys")
        return keys

    def regather(self, send):
        L = self.L
        gathered = torch.empty(
            L.geo.num_rows, KV_COLS, dtype=torch.bfloat16, device=send.device
        )
        L.coll.all_gather_into_tensor(gathered, send, group=L.rt.cp)
        L.mk("b_ag")
        return gathered

    def attend(self, q_latent, q_rope, rows, call, indices, topk_length, overlap_with):
        return _BenchAttentionFn.apply(
            q_latent, q_rope, rows, call.gathered, call.send, indices, topk_length, self
        )

    # kernels: the single-rank backend with the KCP engine's arguments
    def kernel_forward(self, q_latent, q_rope, kv, rows, topk_length, derive=False):
        L = self.L
        kw = {"with_o_lo": L.args.with_o_lo} if L.mode == "nondet" else {}
        return L.api.single_rank.forward(
            q_latent,
            q_rope,
            kv[:, :D_LATENT],
            kv[:, D_LATENT:],
            rows,
            topk_length=topk_length,
            softmax_scale=L.scale,
            derive_topk_length=derive,
            **kw,
        )

    def kernel_backward(
        self, q_latent, q_rope, kv, rows, topk_length, out, o_lo, lse, dout, acc
    ):
        L = self.L
        if L.mode == "nondet":
            kw = dict(dkv_acc=acc[: L.geo.visible_rows], with_o_lo=L.args.with_o_lo)
        else:
            kw = dict(dkv_acc=acc, o_lo_scratch=True)
        dq_latent, dq_rope, _, _ = L.api.single_rank.backward(
            q_latent,
            q_rope,
            kv[:, :D_LATENT],
            kv[:, D_LATENT:],
            rows,
            out,
            o_lo,
            lse,
            dout,
            topk_length=topk_length,
            softmax_scale=L.scale,
            key_passes=None,
            dkv_direct=None,
            **kw,
        )
        return dq_latent, dq_rope

    def accumulator_rows(self) -> int:
        L = self.L
        if L.mode == "nondet" and L.dkv_reduce == "reduce_scatter":
            return L.geo.num_rows
        return L.geo.visible_rows

    def reduce(self, acc):
        L = self.L
        T, W, r = L.T, L.geo.world, L.geo.rank
        if not self.comm:
            r0, r1 = L.geo.own_rows
            return acc[r0:r1]
        if L.dkv_reduce == "reduce_scatter":
            recv = torch.empty(T, KV_COLS, dtype=torch.float32, device=acc.device)
            L.coll.reduce_scatter_tensor(recv, acc, op=dist.ReduceOp.SUM, group=L.rt.cp)
            return recv
        if L.layout == "contiguous":
            send_splits = [T] * (r + 1) + [0] * (W - r - 1)
            recv_splits = [0] * r + [T] * (W - r)
        else:
            send_splits = recv_splits = [T] * W
        sources = sum(1 for n in recv_splits if n)
        recv = torch.empty(sources * T, KV_COLS, dtype=torch.float32, device=acc.device)
        L.coll.all_to_all_single(
            recv,
            acc,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=L.rt.cp,
        )
        if sources <= 1:
            return recv
        # the KCP engine's fixed-order sum of the source blocks
        return torch.sum(recv.view(sources, T, KV_COLS), dim=0)


class _BenchAttentionFn(torch.autograd.Function):
    """The ``sync`` / ``nocomm`` attention node: the single-rank forward over the gathered rows; its backward
    (re-gathers with ``regather``,) runs the single-rank backward into a zeroed FP32 accumulator and reduces it
    synchronously.  ``rows`` is an input for the gradient only."""

    @staticmethod
    def forward(fctx, q_latent, q_rope, rows, gathered, send, indices, topk_length, ad):
        fctx.set_materialize_grads(False)
        L = ad.L
        kidx = L.geo.map_rows(indices)
        kv = gathered[: L.geo.visible_rows]
        derive = topk_length is None
        if derive:
            # as the KCP engine: without caller lengths the forward derives the row lengths the backward reads
            topk_length = torch.empty((L.T,), dtype=torch.int32, device=q_latent.device)
        out, lse, o_lo = ad.kernel_forward(
            q_latent, q_rope, kv, kidx, topk_length, derive
        )
        L.mk("attn")
        fctx.save_for_backward(
            q_latent,
            q_rope,
            kidx,
            topk_length,
            out,
            lse,
            o_lo,
            gathered if ad.keep else send,
        )
        fctx.ad = ad
        fctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(fctx, dout, _dlse):
        if dout is None:
            return (None,) * 8
        ad = fctx.ad
        L = ad.L
        q_latent, q_rope, kidx, topk_length, out, lse, o_lo, kept = fctx.saved_tensors
        gathered = kept if ad.keep else ad.regather(kept)
        kv = gathered[: L.geo.visible_rows]
        acc = torch.zeros(
            ad.accumulator_rows(), KV_COLS, dtype=torch.float32, device=dout.device
        )
        dq_latent, dq_rope = ad.kernel_backward(
            q_latent, q_rope, kv, kidx, topk_length, out, o_lo, lse, dout, acc
        )
        L.mk("b_attn")
        d_rows = ad.reduce(acc)
        L.mk("b_rs")
        return dq_latent, dq_rope, d_rows, None, None, None, None, None


class SotaAdapter(BenchAdapter):
    """The non-Cake ``sota`` arm: synchronous BF16 all-gather (the ``sync`` arm's gathers), the cuDNN frontend's
    native DSA forward / backward, a synchronous BF16 reduce-scatter of the gradient."""

    def __init__(self, layer: "Layer") -> None:
        super().__init__(layer, comm=True)
        import cudnn  # noqa: PLC0415 - optional baseline, imported lazily
        from cudnn import DSA  # noqa: PLC0415
        from cudnn.deepseek_sparse_attention.sparse_attention_forward.api import (  # noqa: PLC0415
            sparse_attention_forward_wrapper,
        )

        self.cudnn, self.DSA, self._fwd = cudnn, DSA, sparse_attention_forward_wrapper
        self.rank3: Optional[bool] = None
        self.sink = torch.full(
            (layer.H,), float("-inf"), dtype=torch.float32, device=layer.device
        )

    def info(self) -> dict:
        backend = getattr(self.cudnn, "backend_version", None)
        version = None
        try:
            version = importlib.metadata.version("nvidia-cudnn-frontend")
        except Exception:  # noqa: BLE001
            pass
        return {
            "label": self.L.args.sota_label,
            "megatron_reference": self.L.args.sota_megatron_ref,
            "cudnn_frontend": getattr(self.cudnn, "__version__", None),
            "cudnn_frontend_package": version,
            "cudnn_backend": backend() if callable(backend) else None,
            "forward": "sparse_attention_forward_wrapper",
            "backward": "DSA.sparse_attention_backward_wrapper (default, non-deterministic)",
            "kv_index_rank3": self.rank3,
            "collectives": "synchronous BF16 all-gather; synchronous BF16 reduce-scatter (gradient dtype)",
            "glue_in_timed_step": "q = cat(q_latent, q_rope); index rows sorted valid-first when no topk_length",
        }

    def fe_forward(self, q, kv, idx, topk_length):
        kw = dict(topk_length=topk_length, softmax_scale=self.L.scale)
        if self.rank3 is None:
            last = None
            for rank3 in (False, True):
                try:
                    res = self._fwd(
                        q,
                        kv.unsqueeze(1) if rank3 else kv,
                        idx.unsqueeze(1) if rank3 else idx,
                        **kw,
                    )
                    torch.cuda.synchronize()
                    self.rank3 = rank3
                    break
                except Exception as exc:  # noqa: BLE001 - the other rank may be the accepted one
                    last = exc
            else:
                raise RuntimeError(
                    f"the frontend forward refused both kv / index ranks: {type(last).__name__}: {last}"
                )
        else:
            rank3 = self.rank3
            res = self._fwd(
                q,
                kv.unsqueeze(1) if rank3 else kv,
                idx.unsqueeze(1) if rank3 else idx,
                **kw,
            )
        return res["out"], res["lse"]

    def fe_backward(self, q, kv, out, dout, lse, idx, topk_length, dq, dkv):
        self.DSA.sparse_attention_backward_wrapper(
            q,
            kv,
            out,
            dout,
            lse,
            self.sink,
            idx,
            softmax_scale=self.L.scale,
            topk_length=topk_length,
            dq=dq,
            dkv=dkv,
        )

    def compact(self, indices, topk_length):
        """Rows mapped, valid slots first with their counts (the frontend's index form), and the clamped ids."""
        kidx = self.L.geo.map_rows(indices)
        if topk_length is None:
            kidx = kidx.sort(dim=1, descending=True).values
            topk_length = (kidx >= 0).sum(1, dtype=torch.int32)
        return kidx.clamp_min(0).contiguous(), topk_length

    def probe(self) -> Optional[str]:
        """One local forward and backward on this rank's shapes (no collective): the reason it fails, or None."""
        L = self.L
        try:
            gen = torch.Generator(device=L.device)
            gen.manual_seed(L.args.seed + 911)
            q = random_tensor(gen, (L.T, L.H, KV_COLS), 1.0, L.device)
            kv = L.static_kv()[: L.geo.visible_rows]
            if L.indices is not None:
                indices, tl = L.indices, L.topk_length
            else:
                pos = torch.tensor(L.geo.positions, dtype=torch.int64, device=L.device)
                indices, tl = causal_topk(pos, L.args.topk, gen)
            idx, tl = self.compact(indices, tl)
            out, lse = self.fe_forward(q, kv, idx, tl)
            dq = torch.empty_like(q)
            dkv = torch.zeros(kv.shape, dtype=torch.bfloat16, device=L.device)
            self.fe_backward(q, kv, out, torch.randn_like(out), lse, idx, tl, dq, dkv)
            torch.cuda.synchronize(L.device)
            del q, out, lse, dq, dkv
            return None
        except Exception as exc:  # noqa: BLE001 - an unsupported baseline is reported, not raised
            return f"{type(exc).__name__}: {exc}"[:800]

    def attend(self, q_latent, q_rope, rows, call, indices, topk_length, overlap_with):
        return _SotaAttentionFn.apply(
            q_latent, q_rope, rows, call.gathered, call.send, indices, topk_length, self
        )


class _SotaAttentionFn(torch.autograd.Function):
    """The ``sota`` attention node: packed ``q``, the frontend forward; its backward runs the frontend backward
    into a zeroed BF16 ``[gathered rows, 576]`` buffer and reduce-scatters it synchronously in BF16."""

    @staticmethod
    def forward(fctx, q_latent, q_rope, rows, gathered, send, indices, topk_length, ad):
        fctx.set_materialize_grads(False)
        L = ad.L
        idx, tl = ad.compact(indices, topk_length)
        q = torch.cat([q_latent, q_rope], dim=-1)
        kv = gathered[: L.geo.visible_rows]
        out, fe_lse = ad.fe_forward(q, kv, idx, tl)
        L.mk("attn")
        fctx.save_for_backward(q, idx, tl, out, fe_lse, gathered if ad.keep else send)
        fctx.ad = ad
        lse = fe_lse.masked_fill(torch.isposinf(fe_lse), float("-inf"))
        fctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(fctx, dout, _dlse):
        if dout is None:
            return (None,) * 8
        ad = fctx.ad
        L = ad.L
        q, idx, tl, out, fe_lse, kept = fctx.saved_tensors
        gathered = kept if ad.keep else ad.regather(kept)
        kv = gathered[: L.geo.visible_rows]
        dq = torch.empty_like(q)
        dkv = torch.zeros(
            L.geo.num_rows, KV_COLS, dtype=torch.bfloat16, device=dout.device
        )
        ad.fe_backward(
            q,
            kv,
            out,
            dout.contiguous(),
            fe_lse,
            idx,
            tl,
            dq,
            dkv[: L.geo.visible_rows],
        )
        L.mk("b_attn")
        recv = torch.empty(L.T, KV_COLS, dtype=torch.bfloat16, device=dout.device)
        L.coll.reduce_scatter_tensor(recv, dkv, op=dist.ReduceOp.SUM, group=L.rt.cp)
        L.mk("b_rs")
        return (
            dq[..., :D_LATENT],
            dq[..., D_LATENT:],
            recv,
            None,
            None,
            None,
            None,
            None,
        )


class SotaFA4Adapter(BenchAdapter):
    """The non-Cake ``sota_fa4`` arm: the ``sota`` arm's schedule (synchronous BF16 all-gather, synchronous BF16
    reduce-scatter of the gradient) around FlashAttention-4's sparse MLA forward / backward with FP32 ``dk`` /
    ``dv``."""

    # the backward's token chunk: None runs one unchunked backward (the heads benchmark's fastest setting)
    token_chunk = None

    def __init__(self, layer: "Layer") -> None:
        super().__init__(layer, comm=True)
        import flash_attn.cute as fa_cute  # noqa: PLC0415 - optional baseline, imported lazily
        from flash_attn.cute.interface import (  # noqa: PLC0415
            _flash_attn_bwd_sparse_mla,
            _flash_attn_fwd,
        )

        self.fa_cute, self._fwd, self._bwd = (
            fa_cute,
            _flash_attn_fwd,
            _flash_attn_bwd_sparse_mla,
        )
        # one sequence: this rank's queries over the kernels' gathered rows
        self.cu_q = torch.tensor([0, layer.T], dtype=torch.int32, device=layer.device)
        self.cu_k = torch.tensor(
            [0, layer.geo.visible_rows], dtype=torch.int32, device=layer.device
        )

    def info(self) -> dict:
        return {
            "label": self.L.args.sota_fa4_label,
            "megatron_reference": self.L.args.sota_megatron_ref,
            "flash_attn_4_package": _version("flash-attn-4"),
            "quack_kernels_package": _version("quack-kernels"),
            "cutlass_dsl_package": _version("nvidia-cutlass-dsl"),
            "module_file": getattr(self.fa_cute, "__file__", None),
            "forward": "flash_attn.cute.interface._flash_attn_fwd (gather_kv_indices, causal=False, pack_gqa, "
            "gather_bwd_recompute_p: o_lo)",
            "backward": "flash_attn.cute.interface._flash_attn_bwd_sparse_mla (recompute_p, FP32 dk / dv, "
            "non-deterministic)",
            "token_chunk": self.token_chunk,
            "collectives": "synchronous BF16 all-gather; synchronous BF16 reduce-scatter (gradient dtype)",
            "glue_in_timed_step": "q_rope, q_latent, k_rope, kv_latent as strided views (16-byte-aligned strides, "
            "no copy); index positions mapped to gathered rows (-1 kept); lse +inf -> -inf; FP32 dk / dv zeroed, "
            "cast and packed into the BF16 [gathered rows, 576] reduce-scatter buffer",
        }

    def fa_forward(self, q_latent, q_rope, kv, idx):
        L = self.L
        out, lse, _p, _row_max, o_lo = self._fwd(
            q_rope,
            kv[:, D_LATENT:].unsqueeze(1),
            kv[:, :D_LATENT].unsqueeze(1),
            qv=q_latent,
            cu_seqlens_q=self.cu_q,
            cu_seqlens_k=self.cu_k,
            max_seqlen_q=L.T,
            max_seqlen_k=L.geo.visible_rows,
            softmax_scale=L.scale,
            causal=False,
            pack_gqa=True,
            return_lse=True,
            gather_kv_indices=idx,
            gather_bwd_recompute_p=True,
        )
        return out, lse, o_lo

    def fa_backward(self, q_latent, q_rope, kv, out, dout, lse, idx, o_lo):
        L = self.L
        rows = L.geo.visible_rows
        dk = torch.zeros(rows, 1, D_ROPE, dtype=torch.float32, device=kv.device)
        dv = torch.zeros(rows, 1, D_LATENT, dtype=torch.float32, device=kv.device)
        dq_rope, dk, dv, dq_latent, _dsink = self._bwd(
            q_rope,
            kv[:, D_LATENT:].unsqueeze(1),
            kv[:, :D_LATENT].unsqueeze(1),
            q_latent,
            out,
            dout,
            lse,
            None,
            None,
            idx,
            softmax_scale=L.scale,
            causal=False,
            cu_seqlens_q=self.cu_q,
            cu_seqlens_k=self.cu_k,
            max_seqlen_q=L.T,
            max_seqlen_k=rows,
            recompute_p=True,
            token_chunk=self.token_chunk,
            o_lo=o_lo,
            dk=dk,
            dv=dv,
        )
        return dq_latent, dq_rope, dk, dv

    def cake_lse(self, lse):
        """The ``[T, H]`` layout (transposed if FlashAttention-4 returns ``[H, T]``), ``-inf`` on a row without a
        valid slot (as the ``sota`` arm returns it)."""
        L = self.L
        if tuple(lse.shape) == (L.H, L.T) and L.H != L.T:
            lse = lse.t()
        return lse.masked_fill(torch.isposinf(lse), float("-inf"))

    def probe(self) -> Optional[str]:
        """One local forward and backward on this rank's shapes (no collective): the reason it fails, or None."""
        L = self.L
        try:
            gen = torch.Generator(device=L.device)
            gen.manual_seed(L.args.seed + 913)
            # strided views of one buffer that requires a gradient, as the layer's q_latent / q_rope (the forward's
            # training form)
            q = random_tensor(gen, (L.T, L.H, KV_COLS), 1.0, L.device)
            q.requires_grad_(True)
            kv = L.static_kv()[: L.geo.visible_rows]
            if L.indices is not None:
                indices = L.indices
            else:
                pos = torch.tensor(L.geo.positions, dtype=torch.int64, device=L.device)
                indices, _ = causal_topk(pos, L.args.topk, gen)
            idx = L.geo.map_rows(indices)
            q_latent, q_rope = q[..., :D_LATENT], q[..., D_LATENT:]
            # without gradient recording, as inside the attention node
            with torch.no_grad():
                out, lse, o_lo = self.fa_forward(q_latent, q_rope, kv, idx)
                self.fa_backward(
                    q_latent, q_rope, kv, out, torch.randn_like(out), lse, idx, o_lo
                )
            torch.cuda.synchronize(L.device)
            del q, q_latent, q_rope, out, lse, o_lo
            return None
        except Exception as exc:  # noqa: BLE001 - an unsupported baseline is reported, not raised
            return f"{type(exc).__name__}: {exc}"[:800]

    def attend(self, q_latent, q_rope, rows, call, indices, topk_length, overlap_with):
        return _SotaFA4AttentionFn.apply(
            q_latent, q_rope, rows, call.gathered, call.send, indices, topk_length, self
        )


class _SotaFA4AttentionFn(torch.autograd.Function):
    """The ``sota_fa4`` attention node: the FlashAttention-4 sparse MLA forward over the gathered rows; its backward
    runs the sparse MLA backward into zeroed FP32 ``dk`` / ``dv``, casts and packs them into a BF16 ``[gathered
    rows, 576]`` buffer and reduce-scatters it synchronously in BF16.  ``topk_length`` is not read: the selections
    hold ``-1`` in every slot past it."""

    @staticmethod
    def forward(fctx, q_latent, q_rope, rows, gathered, send, indices, topk_length, ad):
        fctx.set_materialize_grads(False)
        L = ad.L
        idx = L.geo.map_rows(indices)
        kv = gathered[: L.geo.visible_rows]
        out, fa_lse, o_lo = ad.fa_forward(q_latent, q_rope, kv, idx)
        L.mk("attn")
        fctx.save_for_backward(
            q_latent, q_rope, idx, out, fa_lse, o_lo, gathered if ad.keep else send
        )
        fctx.ad = ad
        lse = ad.cake_lse(fa_lse)
        fctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(fctx, dout, _dlse):
        if dout is None:
            return (None,) * 8
        ad = fctx.ad
        L = ad.L
        q_latent, q_rope, idx, out, fa_lse, o_lo, kept = fctx.saved_tensors
        gathered = kept if ad.keep else ad.regather(kept)
        kv = gathered[: L.geo.visible_rows]
        dq_latent, dq_rope, dk, dv = ad.fa_backward(
            q_latent, q_rope, kv, out, dout, fa_lse, idx, o_lo
        )
        L.mk("b_attn")
        rows = L.geo.visible_rows
        dkv = torch.empty(
            L.geo.num_rows, KV_COLS, dtype=torch.bfloat16, device=dout.device
        )
        dkv[:rows, :D_LATENT].copy_(dv[:, 0])
        dkv[:rows, D_LATENT:].copy_(dk[:, 0])
        dkv[rows:].zero_()
        L.mk("b_pack")
        recv = torch.empty(L.T, KV_COLS, dtype=torch.bfloat16, device=dout.device)
        L.coll.reduce_scatter_tensor(recv, dkv, op=dist.ReduceOp.SUM, group=L.rt.cp)
        L.mk("b_rs")
        return dq_latent, dq_rope, recv, None, None, None, None, None


# ---------------------------------------------------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------------------------------------------------


class LayerExtension:
    """Adds work to the layer (the cross-family benchmark's indexer): the protocol :class:`Layer` calls.  The base
    class adds nothing; ``index_key_dim > 0`` makes every arm gather ``[T, index_key_dim]`` BF16 indexer keys
    beside the key rows (the KCP contexts' ``index_key_dim``) and take its indices from :meth:`select`."""

    suite = "F1"
    description = "attention layer"
    index_key_dim = 0
    # distribution names whose versions the report records
    packages: tuple = ()

    def add_args(self, parser: argparse.ArgumentParser) -> None:
        """Extra command-line options."""

    def setup(self, layer: "Layer") -> None:
        """Per-layer state (weights, workspaces), after the layer's own."""

    def keys(self, layer: "Layer", x: torch.Tensor) -> Optional[torch.Tensor]:
        """BF16 ``[T, index_key_dim]`` keys from the input, after the key path (no gradient)."""
        return None

    def queries(self, layer: "Layer", x: torch.Tensor, qa: torch.Tensor) -> Any:
        """The selection's query state from the input and ``q_a``, after the query path (no gradient)."""
        return None

    def select(
        self, layer: "Layer", keys: torch.Tensor, queries: Any, mode: str
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """``(indices, topk_length)`` (int32 global positions) from the gathered keys in position order, with the
        selection of numerical mode ``mode``."""
        raise NotImplementedError

    def close(self, layer: "Layer") -> None:
        """Release the per-layer state."""


class ArmNotApplicable(ValueError):
    """An arm that does not apply to this row (recorded as such; not a failure)."""


class Arm:
    def __init__(self, name: str, adapter: Any) -> None:
        self.name = name
        self.form, self.order = ARM_SPEC[name]
        self.adapter = adapter
        # the numerical mode of the arm's attention (and of the layer extension's indexer)
        self.mode = ""
        self.info: dict = {"form": self.form, "order": self.order}


class Layer:
    """One rank's layer for one row (heads, mode, geometry): weights, inputs, contexts, adapters and the arms'
    forward / backward.  ``ext`` (optional) adds the indexer layer (see the cross-family benchmark)."""

    def __init__(
        self,
        rt: Runtime,
        args: argparse.Namespace,
        heads: int,
        mode: str,
        geo: Geometry,
        ext: Any = None,
    ) -> None:
        self.rt, self.args, self.H, self.mode, self.geo, self.ext = (
            rt,
            args,
            heads,
            mode,
            geo,
            ext,
        )
        self.T = geo.T
        self.layout = geo.layout
        self.device = rt.device
        self.mk = rt.marks
        self.ew = rt.ew
        self.kv_dtype = torch.float32 if args.kv_dtype == "fp32" else torch.bfloat16
        self.scale = float(args.scale)
        self.kv_backward = args.kv_backward
        self.dkv_reduce = args.dkv_reduce if mode == "nondet" else "all_to_all"
        self.index_wait_all = args.index_wait == "all"
        self.attn_kw = {"with_o_lo": args.with_o_lo} if mode == "nondet" else {}
        if geo.emulated and (mode != "nondet" or self.dkv_reduce != "reduce_scatter"):
            raise ValueError(
                "the emulation is receive-matched for the nondet reduce-scatter only; det and all_to_all rows "
                "need the real world size"
            )
        self.api = kcp_api(mode)
        self._det_api: Optional[SimpleNamespace] = None
        self.coll: Any = dist
        if geo.emulated:
            self.coll = EmulatedCollectives(
                geo, self.device, args.seed * 1000 + 37 + rt.rank
            )
            # the engine's collectives go through the stand-in (the backend module's ``dist`` reference)
            self.api.backend.dist = self.coll
        dev = self.device
        H = heads
        gen = torch.Generator(device=dev)
        gen.manual_seed(args.seed)

        def leaf(t):
            return t.requires_grad_(True)

        self.w = {
            "w_qa": leaf(random_tensor(gen, (Q_RANK, HIDDEN), HIDDEN**-0.5, dev)),
            "g_qa": leaf(1.0 + 0.1 * torch.randn(Q_RANK, device=dev, generator=gen)),
            "w_qb": leaf(
                random_tensor(gen, (H * (D_NOPE + D_ROPE), Q_RANK), Q_RANK**-0.5, dev)
            ),
            "w_uk": leaf(random_tensor(gen, (H, D_NOPE, D_LATENT), D_NOPE**-0.5, dev)),
            "w_kva": leaf(random_tensor(gen, (KV_COLS, HIDDEN), HIDDEN**-0.5, dev)),
            "g_kv": leaf(1.0 + 0.1 * torch.randn(D_LATENT, device=dev, generator=gen)),
            "w_uv": leaf(
                random_tensor(gen, (H, D_LATENT, D_VALUE), D_LATENT**-0.5, dev)
            ),
            "w_g": leaf(random_tensor(gen, (H * D_VALUE, HIDDEN), HIDDEN**-0.5, dev)),
            "w_o": leaf(
                random_tensor(gen, (HIDDEN, H * D_VALUE), (H * D_VALUE) ** -0.5, dev)
            ),
        }
        ga = torch.Generator(device=dev)
        ga.manual_seed(args.seed * 1000 + 17 + rt.rank)
        self.x = torch.randn(self.T, HIDDEN, device=dev, generator=ga).to(
            torch.bfloat16
        )
        self.dy = torch.randn(self.T, HIDDEN, device=dev, generator=ga).to(
            torch.bfloat16
        )
        self.indices: Optional[torch.Tensor] = None
        self.topk_length: Optional[torch.Tensor] = None
        if ext is None:
            gi = torch.Generator(device=dev)
            gi.manual_seed(args.seed * 1000 + 29 + rt.rank)
            pos = torch.tensor(geo.positions, dtype=torch.int64, device=dev)
            self.indices, self.topk_length = causal_topk(pos, args.topk, gi)
        self._static_kv: Optional[torch.Tensor] = None
        self._static_index: Optional[torch.Tensor] = None
        self._static_gen = torch.Generator(device=dev)
        self._static_gen.manual_seed(args.seed * 1000 + 41 + rt.rank)
        self.ops = LayerOps(self)
        self.contexts: dict = {}
        if ext is not None:
            ext.setup(self)

    # contexts and static buffers
    def context(self, *, overlap: bool, debug_order: bool = False):
        key = (overlap, debug_order)
        if key not in self.contexts:
            ctx = self.api.build_context(
                self.rt.cp,
                self.rt.rank,
                self.device,
                tokens_per_rank=self.T,
                layout=self.layout,
                index_key_dim=self.ext.index_key_dim if self.ext is not None else 0,
                kv_backward=self.kv_backward,
                dkv_reduce=self.dkv_reduce,
                overlap=overlap,
                debug_sequence=self.args.debug_sequence,
                debug_order=debug_order,
            )
            if self.geo.emulated:
                # the engine's buffers, kernel row range and position map of rank E - 1 of E
                ctx.num_rows = self.geo.num_rows
                ctx.visible_rows = self.geo.visible_rows
                ctx._row_of_position = self.geo.table(self.device)
            self.contexts[key] = ctx
        return self.contexts[key]

    def static_kv(self) -> torch.Tensor:
        if self._static_kv is None:
            self._static_kv = random_tensor(
                self._static_gen, (self.geo.num_rows, KV_COLS), 1.0, self.device
            )
        return self._static_kv

    def static_index(self) -> torch.Tensor:
        if self._static_index is None:
            self._static_index = random_tensor(
                self._static_gen,
                (self.geo.num_rows, self.ext.index_key_dim),
                1.0,
                self.device,
            )
        return self._static_index

    def planning(self) -> dict:
        """The engine's byte queries on a context of the real geometry (before any emulation)."""
        ctx = self.api.build_context(
            self.rt.cp,
            self.rt.rank,
            self.device,
            tokens_per_rank=self.T,
            layout=self.layout,
            index_key_dim=self.ext.index_key_dim if self.ext is not None else 0,
            kv_backward=self.kv_backward,
            dkv_reduce=self.dkv_reduce,
        )
        return {
            "comm_bytes": self.api.comm_bytes(ctx),
            "workspace_bytes": self.api.workspace_bytes(
                ctx, topk=self.args.topk, kv_dtype=self.kv_dtype
            ),
            "context": repr(ctx),
        }

    def det_context(self):
        """The context of the ``kcp_det`` arm: the det package (all-to-all reduction), this row's geometry."""
        if self.mode != "nondet":
            raise ArmNotApplicable("--mode det: the kcp arm is the det package already")
        if self.geo.emulated:
            raise ArmNotApplicable(
                "the emulation is receive-matched for the reduce-scatter only; the det package reduces with "
                "all_to_all (run it at the real world size)"
            )
        if self._det_api is None:
            self._det_api = kcp_api("det")
        if "det" not in self.contexts:
            self.contexts["det"] = self._det_api.build_context(
                self.rt.cp,
                self.rt.rank,
                self.device,
                tokens_per_rank=self.T,
                layout=self.layout,
                index_key_dim=self.ext.index_key_dim if self.ext is not None else 0,
                kv_backward=self.kv_backward,
                dkv_reduce="all_to_all",
                overlap=True,
                debug_sequence=self.args.debug_sequence,
            )
        return self._det_api, self.contexts["det"]

    def make_arm(self, name: str) -> Arm:
        form, _ = ARM_SPEC[name]
        mode = self.mode
        if name == "kcp_det":
            det_api, det_ctx = self.det_context()
            mode = "det"
            adapter: Any = EngineAdapter(
                self, det_ctx, quiet_order=False, api=det_api, attn_kw={}
            )
        elif form == "engine":
            overlap = name == "kcp"
            adapter = EngineAdapter(
                self, self.context(overlap=overlap), quiet_order=not overlap
            )
        elif form == "explicit":
            adapter = None
            self.context(overlap=True)
        elif form == "sync":
            adapter = BenchAdapter(self, comm=True)
        elif form == "nocomm":
            adapter = BenchAdapter(self, comm=False)
        elif form == "sota":
            if self.mode != "nondet":
                raise ArmNotApplicable(
                    "the cuDNN frontend's native backward is non-deterministic: the sota arm runs with --mode nondet"
                )
            adapter = SotaAdapter(self)
        else:
            if self.mode != "nondet":
                raise ArmNotApplicable(
                    "FlashAttention-4's sparse MLA backward is non-deterministic: the sota_fa4 arm runs with "
                    "--mode nondet"
                )
            adapter = SotaFA4Adapter(self)
        arm = Arm(name, adapter)
        arm.mode = mode
        prefix = f"cake_pplx.cake_dsa_sparse_attention_{mode}_train_kcp."
        if form == "engine":
            arm.info.update(
                entry=prefix + f"cake_dsa_sparse_attention_{mode}_kcp",
                context=repr(adapter.ctx),
            )
        elif form == "explicit":
            arm.info.update(
                entry=prefix
                + f"cake_dsa_sparse_attention_{self.mode}_train_kcp_{{gather_start,forward,"
                "backward_start,backward_finish}",
                context=repr(self.context(overlap=True)),
            )
        elif form in ("sync", "nocomm"):
            arm.info.update(
                kernels=f"cake_pplx._backends.cake_dsa_sparse_attention_{self.mode}_train.cake_backend",
                collectives="synchronous"
                if form == "sync"
                else "none (static gathered rows)",
                dkv_reduce=self.dkv_reduce if form == "sync" else None,
                kv_backward=self.kv_backward if form == "sync" else "keep (static)",
            )
        return arm

    # forward / backward of the arms
    def _leaves(self):
        return [self.x.detach().requires_grad_(True) for _ in range(3)]

    def forward_autograd(self, arm: Arm, capture: Optional[dict], x_kv, x_q, x_g):
        ops, ext, ad, w = self.ops, self.ext, arm.adapter, self.w
        if arm.order == "figure":
            rows = _KeyPathFn.apply(x_kv, w["w_kva"], w["g_kv"], ops)
            ik = ext.keys(self, x_kv) if ext is not None else None
            call = ad.begin(rows, ik)
            qa = _QueryAFn.apply(x_q, w["w_qa"], w["g_qa"], ops)
            q_latent, q_rope = _QueryBFn.apply(qa, w["w_qb"], w["w_uk"], ops)
            qst = ext.queries(self, x_q, qa) if ext is not None else None
            gl = _GateProjFn.apply(x_g, w["w_g"], ops)
            overlap_with: tuple = (gl,)
        else:
            qa = _QueryAFn.apply(x_q, w["w_qa"], w["g_qa"], ops)
            q_latent, q_rope = _QueryBFn.apply(qa, w["w_qb"], w["w_uk"], ops)
            qst = ext.queries(self, x_q, qa) if ext is not None else None
            rows = _KeyPathFn.apply(x_kv, w["w_kva"], w["g_kv"], ops)
            ik = ext.keys(self, x_kv) if ext is not None else None
            call = ad.begin(rows, ik)
            gl = None
            overlap_with = ()
        if ext is not None:
            keys = ad.index_keys(call)
            indices, topk_length = ext.select(self, keys, qst, arm.mode)
        else:
            indices, topk_length = self.indices, self.topk_length
        out, lse = ad.attend(
            q_latent, q_rope, rows, call, indices, topk_length, overlap_with
        )
        o_dense = _ValueUpFn.apply(out, w["w_uv"], ops)
        if gl is None:
            gl = _GateProjFn.apply(x_g, w["w_g"], ops)
        y = _GateOutFn.apply(o_dense, gl, w["w_o"], ops)
        if capture is not None and not in_backward():
            capture.update(
                rows=rows.detach(),
                q_latent=q_latent.detach(),
                q_rope=q_rope.detach(),
                out=out.detach(),
                lse=lse.detach(),
                indices=indices,
                topk_length=topk_length,
            )
            for name, t in (
                ("d_rows", rows),
                ("dq_latent", q_latent),
                ("dq_rope", q_rope),
                ("d_out", out),
            ):
                t.register_hook(functools.partial(_store, capture, name))
        return y

    def forward_explicit(self, capture: Optional[dict]) -> dict:
        ops, ext, api, x = self.ops, self.ext, self.api, self.x
        ctx = self.context(overlap=True)
        rows, kv_raw, kv_rstd = ops.kv(x)
        ik = ext.keys(self, x) if ext is not None else None
        handle = api.gather_start(rows, ctx, index_k=ik)
        self.mk("ag_issue")
        qa, qa_raw, qa_rstd = ops.qa(x)
        q_latent, q_rope, qb = ops.qb(qa)
        qst = ext.queries(self, x, qa) if ext is not None else None
        gl = ops.g(x)
        if ext is not None:
            keys = handle.index_keys(wait_all=self.index_wait_all)
            self.mk("index_keys")
            indices, topk_length = ext.select(self, keys, qst, self.mode)
        else:
            indices, topk_length = self.indices, self.topk_length
        out, lse, saved = api.forward(
            q_latent,
            q_rope,
            handle,
            indices,
            topk_length=topk_length,
            softmax_scale=self.scale,
            **self.attn_kw,
        )
        self.mk("attn")
        o_dense = ops.uv(out)
        y, og = ops.gate_o(o_dense, gl)
        if capture is not None:
            capture.update(
                rows=rows,
                q_latent=q_latent,
                q_rope=q_rope,
                out=out,
                lse=lse,
                indices=indices,
                topk_length=topk_length,
            )
        return dict(
            kv_raw=kv_raw,
            kv_rstd=kv_rstd,
            qa=qa,
            qa_raw=qa_raw,
            qa_rstd=qa_rstd,
            qb=qb,
            gl=gl,
            out=out,
            saved=saved,
            o_dense=o_dense,
            og=og,
            y=y,
        )

    def backward_explicit(self, arm: Arm, st: dict) -> dict:
        ops, api, x, dy = self.ops, self.api, self.x, self.dy
        autograd_order = arm.order == "autograd"
        d_og = ops.b_o(dy)
        if autograd_order:
            dw_o = ops.b_o_w(dy, st["og"])
        d_o, d_gl = ops.b_gate(d_og, st["o_dense"], st["gl"])
        d_out = ops.b_uv(d_o)
        if autograd_order:
            dw_uv = ops.b_uv_w(st["out"], d_o)
        dql, dqr, pending = api.backward_start(d_out, st.pop("saved"))
        self.mk("b_attn")
        if autograd_order:
            # the order the engine runs the kcp arm's nodes in (newest ready node first)
            dx_g = ops.b_g(d_gl)
            dw_g = ops.b_g_w(d_gl, x)
            dqb, d_qa = ops.b_qb(dql, dqr)
            dw_uk, dw_qb = ops.b_qb_w(st["qb"], dql, dqb, st["qa"])
            d_qa_raw, dg_qa, dx_q = ops.b_qa(d_qa, st["qa_raw"], st["qa_rstd"])
            dw_qa = ops.b_qa_w(d_qa_raw, x)
        else:
            # the overlap order: dgrads, then every deferred weight gradient, under the reduction
            dqb, d_qa = ops.b_qb(dql, dqr)
            d_qa_raw, dg_qa, dx_q = ops.b_qa(d_qa, st["qa_raw"], st["qa_rstd"])
            dx_g = ops.b_g(d_gl)
            dw_uk, dw_qb = ops.b_qb_w(st["qb"], dql, dqb, st["qa"])
            dw_qa = ops.b_qa_w(d_qa_raw, x)
            dw_o = ops.b_o_w(dy, st["og"])
            dw_g = ops.b_g_w(d_gl, x)
            dw_uv = ops.b_uv_w(st["out"], d_o)
        d_rows = api.backward_finish(pending)
        self.mk("b_rs_wait")
        if d_rows.dtype != self.kv_dtype:
            d_rows = d_rows.to(self.kv_dtype)
        dx_kv, dkv_raw, dg_kv = ops.b_kv(d_rows, st["kv_raw"], st["kv_rstd"])
        dw_kva = ops.b_kv_w(dkv_raw, x)
        dx = ops.b_sum(dx_g, dx_q, dx_kv)
        return dict(
            y=st["y"],
            dx=dx,
            dw_o=dw_o,
            dw_g=dw_g,
            dw_uv=dw_uv,
            dw_uk=dw_uk,
            dw_qb=dw_qb,
            dw_qa=dw_qa,
            dw_kva=dw_kva,
            dg_qa=dg_qa,
            dg_kv=dg_kv,
            d_rows=d_rows,
            dq_latent=dql,
            dq_rope=dqr,
            d_out=d_out,
        )

    def run(
        self, arm: Arm, kind: str, ev: list, capture: Optional[dict] = None
    ) -> None:
        """One step (``kind`` ``"step"``) or one checkpointed step (``"ckpt"``) of ``arm``; ``ev[1]`` is recorded
        between the forward and the backward, ``ev[2]`` after it."""
        if arm.form == "explicit":
            with torch.no_grad():
                if kind == "ckpt":
                    self.forward_explicit(None)  # the forward a checkpoint discards
                st = self.forward_explicit(capture)
                ev[1].record()
                res = self.backward_explicit(arm, st)
                ev[2].record()
            if capture is not None:
                capture.update(res)
            return
        leaves = self._leaves()
        for p in self.w.values():
            p.grad = None
        fn = functools.partial(self.forward_autograd, arm, capture)
        if kind == "ckpt":
            y = checkpoint(fn, *leaves, use_reentrant=False, preserve_rng_state=False)
        else:
            y = fn(*leaves)
        ev[1].record()
        y.backward(self.dy)
        x_kv, x_q, x_g = leaves
        dx = self.ops.b_sum(x_g.grad, x_q.grad, x_kv.grad)
        ev[2].record()
        if capture is not None:
            capture.update(y=y.detach(), dx=dx)
            for name, p in self.w.items():
                capture[
                    ("dw_" + name[2:]) if name.startswith("w_") else ("d" + name)
                ] = p.grad

    def close(self) -> None:
        for p in self.w.values():
            p.grad = None
        self.contexts.clear()
        self._static_kv = None
        self._static_index = None
        if self.geo.emulated:
            self.api.backend.dist = dist
        if self.ext is not None:
            self.ext.close(self)


def _store(capture: dict, name: str, grad: torch.Tensor) -> None:
    if not in_backward() or name not in capture:
        capture[name] = grad
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------------------------------


def build_arms(rt: Runtime, layer: Layer, names: list[str]) -> tuple[list[Arm], dict]:
    """Build every requested arm on every rank.  An arm that does not apply to the row (:class:`ArmNotApplicable`)
    or a non-Cake arm that fails on any rank is dropped on every rank with its reason; a Cake arm that fails ends
    the run."""
    arms, unsupported = [], {}
    for name in names:
        err, arm, fatal = None, None, False
        try:
            arm = layer.make_arm(name)
            if name in SOTA_ARMS:
                err = arm.adapter.probe()
                arm.info.update(arm.adapter.info())
        except ArmNotApplicable as exc:
            err = f"not applicable: {exc}"
        except Exception as exc:  # noqa: BLE001
            err = f"unsupported: {type(exc).__name__}: {exc}"[:800]
            if name in CAKE_ARMS:
                fatal = True
                err = f"{err}\n{traceback.format_exc()[-2000:]}"
        if rt.agree(err is None):
            arms.append(arm)
            continue
        errors = rt.gather(err)
        if any(rt.gather(fatal)):
            rt.abort(f"build arm {name}", errors)
        unsupported[name] = next(e for e in errors if e)
        rt.log(f"arm {name} {unsupported[name][:300]}")
    return arms, unsupported


def run_timing(
    rt: Runtime, args: argparse.Namespace, layer: Layer, arms: list[Arm]
) -> dict:
    """The rounds of samples; returns this rank's records ``{arm: {kind: [[sample, ...] per round]}}`` and the
    peak memory."""
    kinds = []
    if {"fwd", "bwd", "step"} & set(args.ops):
        kinds.append("step")
    if "ckpt" in args.ops:
        kinds.append("ckpt")
    flush = (
        torch.empty(L2_FLUSH_BYTES, dtype=torch.uint8, device=rt.device)
        if args.l2_flush
        else None
    )
    align = torch.zeros(1, device=rt.device)
    delay = int(args.delay_ms * SLEEP_CYCLES_PER_MS)
    counter = [0]

    def sample(arm: Arm, kind: str) -> dict:
        rt.hbar()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        host = [0.0]

        def enqueue():
            with torch.cuda.stream(rt.comp):
                if flush is not None:
                    flush.fill_(counter[0] & 0xFF)
                    counter[0] += 1
                torch.cuda._sleep(delay)
                dist.all_reduce(
                    align
                )  # aligns the ranks' GPU start, outside the timed region
                ev[0].record(rt.comp)
                t0 = time.perf_counter()
                rt.marks.start()
                layer.run(arm, kind, ev)
                host[0] = (time.perf_counter() - t0) * 1e3

        rt.guarded(f"timing {arm.name} {kind}", enqueue)
        torch.cuda.synchronize(rt.device)
        marks = rt.marks.read(ev[0])
        return {
            "fwd": ev[0].elapsed_time(ev[1]),
            "bwd": ev[1].elapsed_time(ev[2]),
            "total": ev[0].elapsed_time(ev[2]),
            "host_ms": host[0],
            "marks": marks,
        }

    for w in range(args.warmup):
        for arm in arms:
            for kind in kinds:
                sample(arm, kind)
        if w == 0:
            rt.log("warm-up pass 1 done: " + ", ".join(a.name for a in arms))
    torch.cuda.reset_peak_memory_stats(rt.device)
    rec = {a.name: {k: [] for k in kinds} for a in arms}
    n = len(arms)
    for rd in range(args.rounds):
        order = arms[rd % n :] + arms[: rd % n]
        if rd % 2:
            order = order[::-1]
        for arm in order:
            for kind in kinds:
                rec[arm.name][kind].append(
                    [sample(arm, kind) for _ in range(args.samples)]
                )
        rt.log(f"round {rd + 1}/{args.rounds} done")
    peak = torch.cuda.max_memory_allocated(rt.device) / 1e9
    return {"kinds": kinds, "rec": rec, "peak_gb": peak}


def _per_op(sample_kind: str, op: str) -> Optional[str]:
    if op == "ckpt":
        return "total" if sample_kind == "ckpt" else None
    if sample_kind != "step":
        return None
    return "total" if op == "step" else op


def aggregate_timing(
    rt: Runtime, args: argparse.Namespace, arms: list[Arm], timing: dict
) -> Optional[dict]:
    """Max over ranks per sample, round medians, paired ratios; per-rank step medians and the per-op marks of rank
    0 and rank ``W - 1``.  Collective; the result on rank 0 (None elsewhere)."""
    kinds, rec = timing["kinds"], timing["rec"]
    names = [a.name for a in arms]
    ops = [op for op in OPS if op in args.ops]
    R, S = args.rounds, args.samples
    vals = torch.full((len(names), len(ops), R, S), -1.0, dtype=torch.float64)
    host = torch.zeros(len(names), dtype=torch.float64)
    mine = torch.zeros(len(names), dtype=torch.float64)
    for i, name in enumerate(names):
        for j, op in enumerate(ops):
            for kind in kinds:
                key = _per_op(kind, op)
                if key is None:
                    continue
                for r in range(R):
                    for s in range(S):
                        vals[i, j, r, s] = rec[name][kind][r][s][key]
        first = kinds[0]
        host[i] = median([x["host_ms"] for rnd in rec[name][first] for x in rnd])
        if "step" in rec[name]:
            mine[i] = median([x["total"] for rnd in rec[name]["step"] for x in rnd])
    packed = torch.cat(
        [vals.view(-1), host, torch.tensor([timing["peak_gb"]], dtype=torch.float64)]
    )
    packed = packed.to(rt.device)
    dist.all_reduce(packed, op=dist.ReduceOp.MAX)
    packed = packed.cpu()
    nv = vals.numel()
    vals = packed[:nv].view(vals.shape)
    host = packed[nv : nv + len(names)]
    peak = float(packed[-1])
    every = [torch.zeros_like(mine, device=rt.device) for _ in range(rt.world)]
    dist.all_gather(every, mine.to(rt.device))
    per_rank = torch.stack([t.cpu() for t in every])  # [W, arms]
    marks_mine = None
    if rt.rank in (0, rt.world - 1) and "step" in kinds:
        marks_mine = {}
        for name in names:
            acc: dict = {}
            for rnd in rec[name]["step"]:
                for x in rnd:
                    seen: dict = {}
                    for nm, v in x["marks"]:
                        seen[nm] = seen.get(nm, 0) + 1
                        key = nm if seen[nm] == 1 else f"{nm}#{seen[nm]}"
                        acc.setdefault(key, []).append(v)
            marks_mine[name] = {k: round(median(v), 4) for k, v in acc.items()}
    marks_all = rt.gather(marks_mine)
    if rt.rank != 0:
        return None
    out = {"ops": ops, "arms": {}, "peak_mem_gb_max_over_ranks": round(peak, 3)}
    round_meds = {}
    for i, name in enumerate(names):
        entry = {"host_ms_max_over_ranks": round(float(host[i]), 3), "ms": {}}
        for j, op in enumerate(ops):
            rm = [median(vals[i, j, r].tolist()) for r in range(R)]
            round_meds[(name, op)] = rm
            entry["ms"][op] = {
                **spread_stats(rm),
                "spread_pct": 100.0 * (max(rm) - min(rm)) / median(rm)
                if rm
                else float("nan"),
                "round_medians": rm,
                "samples_max_over_ranks": vals[i, j].tolist(),
            }
        entry["step_median_by_rank"] = per_rank[:, i].tolist()
        entry["marks"] = {
            "rank_0": (marks_all[0] or {}).get(name),
            f"rank_{rt.world - 1}": (marks_all[rt.world - 1] or {}).get(name),
        }
        out["arms"][name] = entry
    for name in names:
        for op in ops:
            rm = round_meds[(name, op)]
            ms = out["arms"][name]["ms"][op]
            if BASELINE in names:
                base = round_meds[(BASELINE, op)]
                ratio = [a / b for a, b in zip(rm, base)]
                ms["paired_vs_sync"] = spread_stats(ratio)
            if all(b in names for b in BEST_OF):
                best = [
                    min(a, b)
                    for a, b in zip(
                        round_meds[(BEST_OF[0], op)], round_meds[(BEST_OF[1], op)]
                    )
                ]
                ms["paired_vs_best_of_sync_async_naive"] = spread_stats(
                    [a / b for a, b in zip(rm, best)]
                )
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------------------------------------------------


def _outputs(capture: dict) -> dict:
    out = {
        k: capture[k] for k in CHECK_KEYS if isinstance(capture.get(k), torch.Tensor)
    }
    if capture.get("indices") is not None and capture.get("from_extension"):
        out["indices_sorted"] = capture["indices"].sort(dim=1).values
    return out


def _gathered_reference(layer: Layer, rows: torch.Tensor) -> torch.Tensor:
    """The gathered key rows the attention of this rank read (an untimed all-gather of the same send rows)."""
    send = rows.detach().to(torch.bfloat16).contiguous()
    if layer.geo.emulated:
        pad = layer.coll.pad(KV_COLS, torch.bfloat16)
        pad[: layer.T].copy_(send)
        send = pad
    full = torch.empty(
        layer.geo.num_rows, KV_COLS, dtype=torch.bfloat16, device=layer.device
    )
    dist.all_gather_into_tensor(full, send, group=layer.rt.cp)
    return full


def judge_forward(
    layer: Layer, capture: dict, full: torch.Tensor, sample_rows: torch.Tensor
) -> dict:
    """``out`` and ``lse`` of the sampled query rows against the FP64 oracle beside the naive BF16 tier (one draw,
    both norms, the near tie of ``tests/cake_naive.py``)."""
    from tests.cake_naive import NEAR_TIE, NORMS, norm_errors  # noqa: PLC0415
    from tests.experimental.test_helpers.cake_dsa_sparse_attention_naive import (  # noqa: PLC0415
        Problem,
        outputs,
    )

    s = sample_rows
    kidx = layer.geo.map_rows(capture["indices"])[s].long()
    valid = (kidx >= 0) & (kidx < layer.geo.visible_rows)
    tl = capture.get("topk_length")
    if tl is not None:
        slot = torch.arange(kidx.shape[1], device=kidx.device)
        valid &= slot[None, :] < tl[s].long()[:, None]
    uniq, inv = torch.unique(kidx[valid], return_inverse=True)
    local = torch.full_like(kidx, -1)
    local[valid] = inv
    kv = full[uniq]
    problem = Problem(
        q_latent=capture["q_latent"][s],
        q_rope=capture["q_rope"][s],
        kv_latent=kv[:, :D_LATENT],
        k_rope=kv[:, D_LATENT:],
        indices=local.to(torch.int32),
        scale=layer.scale,
    )
    oracle = outputs(problem, torch.float64, backward=False)
    naive = outputs(problem, torch.bfloat16, backward=False)
    res: dict = {"rows": int(s.numel()), "near_tie": NEAR_TIE}
    meets_all = True
    for name in ("out", "lse"):
        got = capture[name][s]
        tier = naive[name].to(got.dtype)
        entry: dict = {}
        meets = True
        for norm in NORMS:
            (e_got, e_tier), size = norm_errors(oracle[name], [got, tier], norm)
            entry[norm] = {"kernel": e_got, "naive_bf16": e_tier, "oracle_norm": size}
            if e_tier == 0:
                meets &= e_got == 0
            else:
                meets &= e_got <= NEAR_TIE * e_tier
        entry["meets_tier"] = bool(meets)
        meets_all &= meets
        res[name] = entry
    res["meets_tier"] = bool(meets_all)
    return res


def sample_key_rows(geo: Geometry, count: int, seed: int) -> list[tuple[int, int]]:
    """The key rows of the dK / dV judge, the same on every rank: ``(owner rank, local row)`` pairs, ``count`` in
    all, spread over the ranks (rank ``r`` owns ``count // W`` of them, one more for ``r < count % W``), each rank's
    local rows drawn without replacement."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    picked: list[tuple[int, int]] = []
    for r in range(geo.world):
        n = min(geo.T, count // geo.world + (1 if r < count % geo.world else 0))
        local = torch.randperm(geo.T, generator=gen)[:n].sort().values
        picked += [(r, int(j)) for j in local]
    return picked


def judge_key_rows(
    rt: Runtime,
    layer: Layer,
    capture: dict,
    full: torch.Tensor,
    key_rows: list[tuple[int, int]],
) -> dict:
    """The reduced dK / dV of the sampled key rows (``key_rows``, see :func:`sample_key_rows`) against the FP64
    oracle beside the naive-tier estimate (the module docstring, "Check").  Every rank builds its FP64 and naive BF16
    partials of the key rows over its own query rows (the rows whose valid slots name one of them), the oracle is
    the FP64 sum over the ranks, the estimate the BF16 sum of the naive partials in rank order, and the kernel's
    value the owner's row of its reduced key-row gradient.  Collective over the gloo group: every rank calls it at
    the same point, and a local failure still joins every exchange (its partials are NaN and the error is
    reported)."""
    from tests.cake_naive import NEAR_TIE, NORMS, norm_errors  # noqa: PLC0415
    from tests.experimental.test_helpers.cake_dsa_sparse_attention_naive import (  # noqa: PLC0415
        Problem,
        outputs,
    )

    geo = layer.geo
    n = len(key_rows)
    oracle = torch.zeros(n, KV_COLS, dtype=torch.float64)
    # the naive partial's BF16 values, widened exactly for the exchange
    naive = torch.zeros(n, KV_COLS, dtype=torch.float32)
    kernel = torch.zeros(n, KV_COLS, dtype=torch.float64)
    query_rows = 0
    err: Optional[str] = None
    try:
        rows = torch.tensor(
            [r * geo.block + j for r, j in key_rows],
            dtype=torch.long,
            device=layer.device,
        )
        kidx = geo.map_rows(capture["indices"]).long()
        valid = (kidx >= 0) & (kidx < geo.visible_rows)
        tl = capture.get("topk_length")
        if tl is not None:
            slot = torch.arange(kidx.shape[1], device=kidx.device)
            valid &= slot[None, :] < tl.long()[:, None]
        hit = (valid & torch.isin(kidx, rows)).any(1).nonzero().squeeze(1)
        query_rows = int(hit.numel())
        sums = {
            torch.float64: torch.zeros(
                n, KV_COLS, dtype=torch.float64, device=layer.device
            ),
            torch.bfloat16: torch.zeros(
                n, KV_COLS, dtype=torch.bfloat16, device=layer.device
            ),
        }
        # bounded chunks of query rows (the naive implementation holds FP64 [rows, H, 576] outputs); the FP64 chunk
        # partials add in FP64, the BF16 ones in BF16, as the naive implementation adds its row blocks
        for c0 in range(0, query_rows, JUDGE_KEY_CHUNK):
            sel = hit[c0 : c0 + JUDGE_KEY_CHUNK]
            kq, vq = kidx[sel], valid[sel]
            uniq, inv = torch.unique(kq[vq], return_inverse=True)
            local = torch.full_like(kq, -1)
            local[vq] = inv
            kv = full[uniq]
            problem = Problem(
                q_latent=capture["q_latent"][sel],
                q_rope=capture["q_rope"][sel],
                kv_latent=kv[:, :D_LATENT],
                k_rope=kv[:, D_LATENT:],
                indices=local.to(torch.int32),
                dout=capture["d_out"][sel],
                scale=layer.scale,
            )
            at = torch.searchsorted(uniq, rows).clamp(max=max(uniq.numel() - 1, 0))
            present = (
                uniq[at] == rows
                if uniq.numel()
                else torch.zeros_like(rows, dtype=torch.bool)
            )
            for dtype, total in sums.items():
                got = outputs(problem, dtype)
                dk = torch.cat([got["dkv_latent"], got["dk_rope"]], -1)
                part = torch.zeros(n, KV_COLS, dtype=dtype, device=layer.device)
                part[present] = dk[at[present]]
                total.add_(part)
                del got, dk, part
        oracle.copy_(sums[torch.float64].cpu())
        naive.copy_(sums[torch.bfloat16].cpu())
        for i, (r, j) in enumerate(key_rows):
            if r == geo.rank:
                kernel[i] = capture["d_rows"][j].double().cpu()
    except Exception as exc:  # noqa: BLE001 - the exchanges below must still run on this rank
        err = f"{type(exc).__name__}: {exc}"[:800]
        oracle.fill_(float("nan"))
        naive.fill_(float("nan"))
        for i, (r, _) in enumerate(key_rows):
            if r == geo.rank:
                kernel[i] = float("nan")
    dist.all_reduce(oracle, group=rt.gloo)
    dist.all_reduce(kernel, group=rt.gloo)
    parts = [torch.empty_like(naive) for _ in range(rt.world)]
    dist.all_gather(parts, naive, group=rt.gloo)
    estimate = parts[0].to(torch.bfloat16)
    for part in parts[1:]:
        estimate = estimate + part.to(torch.bfloat16)
    errors = [e for e in rt.gather(err) if e]
    out_dtype = capture["d_rows"].dtype
    got_rows = kernel.to(out_dtype)
    tier_rows = estimate.to(out_dtype)
    nonzero = int((oracle.abs().sum(1) > 0).sum())
    finite = bool(torch.isfinite(oracle).all())
    res: dict = {
        "key_rows": n,
        "key_rows_with_gradient": nonzero,
        "query_rows_this_rank": query_rows,
        "near_tie": NEAR_TIE,
        "errors": errors,
    }
    meets_all = not errors and finite and nonzero > 0
    for name, cols in (
        ("dkv_latent", slice(0, D_LATENT)),
        ("dk_rope", slice(D_LATENT, KV_COLS)),
    ):
        entry: dict = {}
        meets = True
        for norm in NORMS:
            (e_got, e_tier), size = norm_errors(
                oracle[:, cols], [got_rows[:, cols], tier_rows[:, cols]], norm
            )
            entry[norm] = {"kernel": e_got, "naive_bf16": e_tier, "oracle_norm": size}
            if e_tier == 0:
                meets &= e_got == 0
            else:
                meets &= e_got <= NEAR_TIE * e_tier
        entry["meets_tier"] = bool(meets)
        meets_all &= meets
        res[name] = entry
    res["meets_tier"] = bool(meets_all)
    return res


def run_checks(rt: Runtime, args: argparse.Namespace, ext: Any, doc: dict) -> list[str]:
    """The ``--check`` mode (see the module docstring); returns the failures (rank 0's list)."""
    fails: list[str] = []
    order_done = False
    for mode in args.check_modes:
        geo = Geometry(
            rt.world,
            rt.rank,
            args.T,
            args.layout,
            0 if mode == "det" else args.emulate_world,
        )
        for heads in args.heads:
            label = f"{mode} H{heads}"
            rt.log(f"check {label}: building the layer")
            layer = rt.guarded(
                f"check {label} build", lambda: Layer(rt, args, heads, mode, geo, ext)
            )
            plan = list(DET_RUNS if mode == "det" else NONDET_RUNS)
            names = sorted({a for a, _ in plan}, key=ARMS.index)
            for name in SOTA_ARMS:
                if mode == "nondet" and name in args.arms:
                    names.append(name)
                    plan.append((name, "step"))
            arms, unsupported = build_arms(rt, layer, names)
            by_name = {a.name: a for a in arms}
            plan = [(a, k) for a, k in plan if a in by_name]
            gen = torch.Generator()
            gen.manual_seed(args.seed + 7919 * rt.rank)
            sample_rows = (
                torch.randperm(args.T, generator=gen)[: args.judge_rows]
                .sort()
                .values.to(rt.device)
            )
            key_rows = sample_key_rows(geo, args.judge_key_rows, args.seed + 104729)
            if mode == "det":
                torch.use_deterministic_algorithms(True)
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            rt.guarded(
                f"check {label} warm-up",
                functools.partial(layer.run, by_name["kcp"], "step", ev),
            )
            rt.hbar()
            ref: Optional[dict] = None
            full: Optional[torch.Tensor] = None
            results = []
            for idx, (name, kind) in enumerate(plan):
                cap: dict = {"from_extension": ext is not None}
                rt.guarded(
                    f"check {label} {name} {kind}",
                    functools.partial(layer.run, by_name[name], kind, ev, cap),
                )
                rt.hbar()
                cur = _outputs(cap)
                entry: dict = {"arm": name, "kind": kind}
                if mode == "det":
                    if ref is None:
                        entry["reference"] = True
                    else:
                        entry["differs"] = sorted(
                            k
                            for k, v in cur.items()
                            if k in ref and not torch.equal(ref[k], v)
                        )
                        entry["missing"] = sorted(k for k in ref if k not in cur)
                else:
                    entry["nonfinite"] = sorted(
                        k
                        for k, v in cur.items()
                        if v.is_floating_point() and not bool(torch.isfinite(v).all())
                    )
                    if ref is not None:
                        entry["maxdiff_vs_first"] = {
                            k: float((v.float() - ref[k].float()).abs().max())
                            for k, v in cur.items()
                            if k in ref
                            and v.shape == ref[k].shape
                            and v.is_floating_point()
                        }
                if (
                    name in JUDGED_ARMS
                    and kind == "step"
                    and not any(r["arm"] == name and "judge" in r for r in results)
                ):
                    if full is None:
                        full = _gathered_reference(layer, cap["rows"])
                    # the oracle's own ops need not be deterministic
                    torch.use_deterministic_algorithms(False)
                    try:
                        entry["judge"] = judge_forward(layer, cap, full, sample_rows)
                    except Exception as exc:  # noqa: BLE001
                        entry["judge"] = {"error": f"{type(exc).__name__}: {exc}"[:800]}
                    finally:
                        torch.use_deterministic_algorithms(mode == "det")
                if (
                    name == "kcp"
                    and kind == "step"
                    and key_rows
                    and not any(r["arm"] == name and "judge_keys" in r for r in results)
                ):
                    # collective (every rank reaches it: the condition does not depend on the rank)
                    if full is None:
                        full = _gathered_reference(layer, cap["rows"])
                    torch.use_deterministic_algorithms(False)
                    try:
                        entry["judge_keys"] = judge_key_rows(
                            rt, layer, cap, full, key_rows
                        )
                    except Exception as exc:  # noqa: BLE001
                        entry["judge_keys"] = {
                            "error": f"{type(exc).__name__}: {exc}"[:800]
                        }
                    finally:
                        torch.use_deterministic_algorithms(mode == "det")
                if ref is None:
                    ref = {k: v.clone() for k, v in cur.items()}
                results.append(entry)
                del cap, cur
                rt.log(f"check {label} run {idx + 1}/{len(plan)} {name} {kind} done")
            if mode == "det":
                torch.use_deterministic_algorithms(False)
            order = None
            if not order_done:
                order = check_order(rt, layer)
                order_done = True
            every = rt.gather({"runs": results, "order": order})
            if rt.rank == 0:
                fails.extend(_check_verdicts(doc, label, layer, every, unsupported))
            del ref, full, results
            layer.close()
            del layer, arms, by_name
            torch.cuda.empty_cache()
            rt.hbar()
    return fails


def check_order(rt: Runtime, layer: Layer) -> list:
    """One ``kcp`` step on a ``debug_order=True`` context: the query-path backward nodes that ran after the
    reduction wait (empty records: every one ran under the reduction)."""
    ctx = layer.context(overlap=True, debug_order=True)
    arm = Arm("kcp", EngineAdapter(layer, ctx, quiet_order=False))
    arm.mode = layer.mode
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    rt.guarded("check order", lambda: layer.run(arm, "step", ev))
    rt.hbar()
    return ctx.order_records()


def _check_verdicts(
    doc: dict, label: str, layer: Layer, every: list, unsupported: dict
) -> list[str]:
    fails = []
    report = {
        "geometry": layer.geo.meta(),
        "unsupported": unsupported,
        "runs": [],
        "order": {},
    }
    first = every[0]["runs"]
    for i, base in enumerate(first):
        merged = {"arm": base["arm"], "kind": base["kind"]}
        if "reference" in base:
            merged["reference"] = True
        for key in ("differs", "missing", "nonfinite"):
            if key in base:
                ranks = {
                    r: e["runs"][i][key]
                    for r, e in enumerate(every)
                    if e["runs"][i][key]
                }
                merged[key] = ranks
                if ranks:
                    fails.append(
                        f"check {label} {base['arm']} {base['kind']}: {key} on ranks {ranks}"
                    )
        if "maxdiff_vs_first" in base:
            keys = base["maxdiff_vs_first"]
            merged["maxdiff_vs_first_max_over_ranks"] = {
                k: max(e["runs"][i]["maxdiff_vs_first"].get(k, 0.0) for e in every)
                for k in keys
            }
        if "judge" in base:
            per = {r: e["runs"][i].get("judge") for r, e in enumerate(every)}
            bad = [r for r, j in per.items() if not (j or {}).get("meets_tier")]
            worst: dict = {}
            for j in per.values():
                if not j or "error" in j:
                    continue
                for name in ("out", "lse"):
                    for norm in ("l2", "max"):
                        e = j[name][norm]
                        ratio = (
                            e["kernel"] / e["naive_bf16"]
                            if e["naive_bf16"]
                            else float("inf")
                        )
                        key = f"{name}_{norm}_kernel_over_naive"
                        worst[key] = max(worst.get(key, 0.0), ratio)
            merged["judge"] = {
                "ranks_missing_tier": bad,
                "worst_ratio_over_ranks": worst,
                "rank_0": per.get(0),
                "diagnostic_only": base["arm"] in SOTA_ARMS,
            }
            if bad and base["arm"] not in SOTA_ARMS:
                fails.append(
                    f"check {label} {base['arm']}: forward judge missed on ranks {bad[:16]}"
                )
        if "judge_keys" in base:
            # one global verdict (every rank computes the same from the exchanged sums); rank 0's is reported
            judge = base["judge_keys"]
            ratios = {
                f"{name}_{norm}_kernel_over_naive": (
                    judge[name][norm]["kernel"] / judge[name][norm]["naive_bf16"]
                    if judge[name][norm]["naive_bf16"]
                    else float("inf")
                )
                for name in ("dkv_latent", "dk_rope")
                if name in judge
                for norm in ("l2", "max")
            }
            merged["judge_keys"] = {
                "rank_0": judge,
                "ratio": ratios,
                "query_rows_per_rank": [
                    (e["runs"][i].get("judge_keys") or {}).get("query_rows_this_rank")
                    for e in every
                ],
            }
            if not judge.get("meets_tier"):
                fails.append(
                    f"check {label} {base['arm']}: dK / dV key-row judge missed the tier: "
                    f"{judge.get('error') or judge.get('errors') or ratios}"
                )
        report["runs"].append(merged)
    for r, e in enumerate(every):
        if e.get("order") is not None:
            report["order"][r] = e["order"]
            late = [x for x in e["order"] if x]
            if late:
                fails.append(
                    f"check {label} order: rank {r} ran query-path nodes after the reduction wait: {late}"
                )
    doc.setdefault("check", {})[label] = report
    return fails


# ---------------------------------------------------------------------------------------------------------------------
# Environment, report
# ---------------------------------------------------------------------------------------------------------------------


def _version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def env_info(rt: Runtime, args: argparse.Namespace, ext: Any) -> dict:
    p = torch.cuda.get_device_properties(rt.device)
    try:
        nccl = torch.cuda.nccl.version()
        nccl = ".".join(map(str, nccl)) if isinstance(nccl, tuple) else str(nccl)
    except Exception as exc:  # noqa: BLE001
        nccl = f"{type(exc).__name__}: {exc}"
    packages = [
        "cake-pplx-dsa-sparse-attention",
        "torch",
        "triton",
        "nvidia-cudnn-frontend",
        "flash-attn-4",
        "quack-kernels",
    ]
    packages += list(getattr(ext, "packages", ()))
    info = {
        "gpu": p.name,
        "arch": f"sm_{p.major}{p.minor}a",
        "sm_count": p.multi_processor_count,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "nccl": nccl,
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in packages},
        "git_head": args.git_head,
        "image": os.environ.get("CAKE_PPLX_BENCH_IMAGE"),
        "env": {
            k: v
            for k, v in sorted(os.environ.items())
            if k.startswith(("NCCL_", "TORCH_NCCL_"))
            or k
            in (
                "CUDA_VISIBLE_DEVICES",
                "SLURM_JOB_ID",
                "SLURM_STEP_ID",
                "SLURM_JOB_NODELIST",
                "SLURM_NNODES",
                "CUBLAS_WORKSPACE_CONFIG",
                "PYTORCH_CUDA_ALLOC_CONF",
            )
        },
    }
    try:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,clocks.sm,clocks.max.sm,power.limit",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        info["nvidia_smi"] = smi.stdout.strip().splitlines()[:8]
    except Exception as exc:  # noqa: BLE001
        info["nvidia_smi"] = f"{type(exc).__name__}: {exc}"
    return info


def _fmt_stats(st: dict) -> str:
    return f"{st['median']:.4f} [{st['min']:.4f}, {st['max']:.4f}]"


def summary_lines(doc: dict) -> list[str]:
    env = doc.get("env") or {}
    a = doc.get("args") or {}
    lines = [
        f"{BENCH} SUMMARY {doc.get('end') or utc()} suite {doc.get('suite')}",
        f"gpu {env.get('gpu')} {env.get('arch')} | torch {env.get('torch')} cuda {env.get('cuda')} "
        f"cudnn {env.get('cudnn')} nccl {env.get('nccl')} | packages {json.dumps(env.get('packages'))} | "
        f"git {env.get('git_head')}",
        f"W {doc.get('world_size')} on {len(doc.get('nodes') or [])} nodes | mode {a.get('mode')} layout "
        f"{a.get('layout')} kv_backward {a.get('kv_backward')} dkv_reduce {doc.get('dkv_reduce')} kv rows "
        f"{a.get('kv_dtype')} | T {a.get('T')} topk {a.get('topk')} | ew {doc.get('elementwise')}",
    ]
    if a.get("check"):
        lines.append("check mode (no timing)")
    else:
        lines.append(
            f"protocol: {a.get('rounds')} rounds x {a.get('samples')} samples per arm and op kind (warm-up "
            f"{a.get('warmup')}), arm order rotated and reversed every other round; sample = max over ranks; "
            "arm = median of round medians [min, max]; ratio = arm / baseline per round (below 1: faster)"
        )
    for row in doc.get("rows") or []:
        geo = row.get("geometry") or {}
        emu = (
            f" EMULATED rank E-1 of E={geo.get('emulated_world')} (B={geo.get('block_rows')})"
            if geo.get("emulated")
            else ""
        )
        lines.append("")
        lines.append(f"== H {row.get('heads')}{emu}")
        if row.get("error"):
            lines.append(f"  ERROR {row['error'][:400]}")
            continue
        timing = row.get("timing") or {}
        for arm, reason in (row.get("unsupported") or {}).items():
            lines.append(f"  {arm}: {reason[:300]}")
        lines.append(
            f"  {'op':5s} {'arm':16s} {'median ms [min, max]':30s} {'spread%':>7s}  "
            f"{'arm/sync [min, max]':28s} {'arm/min(sync,async_naive)':28s} host_ms"
        )
        for op in timing.get("ops") or []:
            for arm, entry in timing["arms"].items():
                ms = entry["ms"][op]
                vs = ms.get("paired_vs_sync")
                vb = ms.get("paired_vs_best_of_sync_async_naive")
                lines.append(
                    f"  {op:5s} {arm:16s} {_fmt_stats(ms):30s} {ms['spread_pct']:7.2f}  "
                    f"{_fmt_stats(vs) if vs else '-':28s} {_fmt_stats(vb) if vb else '-':28s} "
                    f"{entry['host_ms_max_over_ranks']:.2f}"
                )
        world = doc.get("world_size") or 1
        for arm, entry in (timing.get("arms") or {}).items():
            for key in (f"rank_{world - 1}", "rank_0"):
                marks = (entry.get("marks") or {}).get(key)
                if marks:
                    lines.append(
                        f"  ops {arm} {key}: "
                        + " ".join(f"{k}={v:.3f}" for k, v in marks.items())
                    )
        if timing.get("peak_mem_gb_max_over_ranks") is not None:
            lines.append(
                f"  peak memory (max over ranks) {timing['peak_mem_gb_max_over_ranks']:.1f} GB"
            )
    for label, report in (doc.get("check") or {}).items():
        lines.append("")
        lines.append(f"== check {label}")
        for arm, reason in (report.get("unsupported") or {}).items():
            lines.append(f"  {arm}: {reason[:300]}")
        for run in report.get("runs") or []:
            bits = []
            for key in ("differs", "missing", "nonfinite"):
                if key in run:
                    bits.append(f"{key} {run[key] or 'none'}")
            if run.get("reference"):
                bits.append("reference")
            if "judge" in run:
                j = run["judge"]
                worst = " ".join(
                    f"{k}={v:.4f}" for k, v in j["worst_ratio_over_ranks"].items()
                )
                tag = " (diagnostic)" if j["diagnostic_only"] else ""
                bits.append(
                    f"judge{tag} missed on ranks {j['ranks_missing_tier'] or 'none'}; worst {worst}"
                )
            if "judge_keys" in run:
                j = run["judge_keys"]
                ratio = " ".join(f"{k}={v:.4f}" for k, v in j["ratio"].items())
                bits.append(
                    f"dK / dV key rows {j['rank_0'].get('key_rows_with_gradient')} with gradient, "
                    f"meets tier {j['rank_0'].get('meets_tier')}; {ratio}"
                )
            lines.append(f"  {run['arm']:16s} {run['kind']:5s} " + "; ".join(bits))
        order = report.get("order") or {}
        if order:
            late = {r: x for r, x in order.items() if any(x)}
            lines.append(
                f"  order: query-path nodes after the reduction wait: {late or 'none on any rank'}"
            )
    lines.append("")
    fails = doc.get("fails") or []
    lines.append(f"FAILS {len(fails)}")
    lines.extend(f"  {f[:600]}" for f in fails[:40])
    return lines


def write_report(doc: dict, json_path: Path, summary_path: Path) -> None:
    write_json(json_path, doc)
    summary_path.write_text("\n".join(summary_lines(doc)) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------------


def run_row(rt: Runtime, args: argparse.Namespace, heads: int, ext: Any) -> dict:
    geo = Geometry(rt.world, rt.rank, args.T, args.layout, args.emulate_world)
    row: dict = {"heads": heads, "geometry": geo.meta()}
    t0 = time.time()
    layer = rt.guarded(
        f"H{heads} build", lambda: Layer(rt, args, heads, args.mode, geo, ext)
    )
    row["planning_rank_0_real_geometry"] = rt.guarded(
        f"H{heads} planning", layer.planning
    )
    arms, unsupported = build_arms(rt, layer, list(args.arms))
    row["unsupported"] = unsupported
    row["arms_info"] = {a.name: a.info for a in arms}
    row["setup_s"] = round(time.time() - t0, 1)
    rt.log(
        f"H{heads}: layer and arms ready in {row['setup_s']} s; timing {[a.name for a in arms]}"
    )
    timing = run_timing(rt, args, layer, arms)
    row["timing"] = aggregate_timing(rt, args, arms, timing)
    layer.close()
    del layer, arms
    torch.cuda.empty_cache()
    rt.hbar()
    return row


def build_parser(ext: Any = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(getattr(ext, "doc", None) or __doc__ or "")
        .split("limitations under the License.")[-1]
        .strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out",
        required=True,
        help="results directory (rank 0 writes the JSON and the summary)",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="file name stem of the outputs (default: derived from the row)",
    )
    parser.add_argument(
        "--mode",
        default="nondet",
        choices=MODES,
        help="the KCP package (and kernels) timed",
    )
    parser.add_argument("--layout", default="contiguous", choices=LAYOUTS)
    parser.add_argument("--kv-backward", default="keep", choices=("keep", "regather"))
    parser.add_argument(
        "--dkv-reduce",
        default="reduce_scatter",
        choices=("reduce_scatter", "all_to_all"),
        help="nondet only (det: all_to_all)",
    )
    parser.add_argument(
        "--kv-dtype",
        default="fp32",
        choices=("fp32", "bf16"),
        help="dtype of the key rows",
    )
    parser.add_argument(
        "--with-o-lo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="nondet only",
    )
    parser.add_argument(
        "--index-wait",
        default="all",
        choices=("all", "index"),
        help="index_keys(wait_all=...)",
    )
    parser.add_argument("--heads", type=int, nargs="+", default=[96], choices=HEADS)
    parser.add_argument("--T", type=int, default=16380, help="tokens per rank")
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--scale", type=float, default=192**-0.5)
    parser.add_argument("--seed", type=int, default=26312)
    parser.add_argument(
        "--emulate-world",
        type=int,
        default=0,
        help="E > W: every rank plays rank E - 1 of E",
    )
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), choices=ARMS)
    parser.add_argument("--ops", nargs="+", default=list(OPS), choices=OPS)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--delay-ms", type=float, default=10.0, help="GPU sleep before each sample"
    )
    parser.add_argument(
        "--l2-flush", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--ew", default="compile", choices=("compile", "eager"), help="elementwise ops"
    )
    parser.add_argument(
        "--check", action="store_true", help="run the checks instead of the timing"
    )
    parser.add_argument(
        "--check-modes", nargs="+", default=["det", "nondet"], choices=MODES
    )
    parser.add_argument(
        "--judge-rows",
        type=int,
        default=64,
        help="sampled query rows per rank of the judge",
    )
    parser.add_argument(
        "--judge-key-rows",
        type=int,
        default=64,
        help="sampled key rows (in all, spread over the ranks) of the dK / dV judge; 0: no dK / dV judge",
    )
    parser.add_argument(
        "--debug-sequence",
        action="store_true",
        help="the contexts' debug_sequence (diagnosis)",
    )
    parser.add_argument("--rendezvous", default="file", choices=("file", "env"))
    parser.add_argument(
        "--rdzv-dir",
        default=None,
        help="FileStore directory on shared storage (default <out>/rdzv)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="FileStore name (default: Slurm job and step ids)",
    )
    parser.add_argument("--nccl-timeout-min", type=float, default=20.0)
    parser.add_argument(
        "--timeout-min",
        type=float,
        default=55.0,
        help="dump the stacks and exit after this",
    )
    parser.add_argument(
        "--git-head",
        default=os.environ.get("CAKE_PPLX_GIT_HEAD"),
        help="recorded as is",
    )
    parser.add_argument("--sota-label", default=SOTA_LABEL)
    parser.add_argument("--sota-fa4-label", default=SOTA_FA4_LABEL)
    parser.add_argument(
        "--sota-megatron-ref",
        default=None,
        help="the Megatron-LM commit the schedule follows",
    )
    if ext is not None:
        ext.add_args(parser)
    return parser


def main(argv: Optional[list[str]] = None, ext: Any = None) -> int:
    parser = build_parser(ext)
    args = parser.parse_args(argv)
    if args.rounds < 1 or args.samples < 1 or args.warmup < 1:
        parser.error("--rounds, --samples and --warmup must be at least 1")
    if args.layout == "zigzag" and args.T % 2:
        parser.error("--layout zigzag needs an even --T")
    if args.check and "det" in args.check_modes:
        # cuBLAS under torch.use_deterministic_algorithms(True) (read when the first handle is made)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    faulthandler.enable()
    faulthandler.dump_traceback_later(args.timeout_min * 60, exit=True)
    rt = Runtime(args)
    if args.emulate_world > rt.world:
        bad = None
        if args.emulate_world % rt.world:
            bad = f"--emulate-world {args.emulate_world} is not a multiple of the world size {rt.world}"
        elif rt.world < 2:
            bad = "--emulate-world needs at least two ranks"
        elif args.dkv_reduce != "reduce_scatter":
            bad = "--emulate-world needs --dkv-reduce reduce_scatter (the emulation is receive-matched for it only)"
        elif args.mode != "nondet" and not args.check:
            bad = "--emulate-world needs --mode nondet (the det package reduces with all_to_all)"
        if bad:
            if rt.rank == 0:
                print(f"{BENCH}: error: {bad}", file=sys.stderr, flush=True)
            dist.destroy_process_group()
            faulthandler.cancel_dump_traceback_later()
            return 2
    else:
        args.emulate_world = 0
    suite = getattr(ext, "suite", "F1")
    dkv_reduce = args.dkv_reduce if args.mode == "nondet" else "all_to_all"
    emu = f"_E{args.emulate_world}" if args.emulate_world > rt.world else ""
    tag = args.tag or (
        f"dsa_kcp_{suite}_{'check' if args.check else args.mode}_{args.layout}_{args.kv_backward}_"
        f"{dkv_reduce}_W{rt.world}{emu}_H{'-'.join(map(str, args.heads))}"
    )
    out = Path(args.out)
    if rt.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    rt.out_paths = (out / f"{tag}.json", out / f"{tag}.SUMMARY.txt")
    hosts = rt.gather(
        {"host": rt.host, "local_rank": rt.local_rank, "device": rt.device.index}
    )
    env = env_info(rt, args, ext) if rt.rank == 0 else None
    ew, ew_err = rt.probe_elementwise(args.ew)
    rt.ew = ew
    doc = {
        "bench": BENCH,
        "suite": suite,
        "layer": getattr(ext, "description", "attention layer"),
        "start": utc(),
        "args": vars(args),
        "env": env,
        "world_size": rt.world,
        "nodes": sorted({h["host"] for h in hosts}),
        "hosts": hosts,
        "dkv_reduce": dkv_reduce,
        "elementwise": {"requested": args.ew, "mode": ew.mode, "error": ew_err},
        "protocol": {
            "execution": "eager, one compute stream",
            "sample": "device sync + host barrier, L2 flush, GPU sleep, 1-element all-reduce aligning the GPU "
            "start, CUDA events around the forward and the backward on every rank",
            "statistic": "max over ranks per sample; median of the samples per round; median of the round "
            "medians with [min, max]",
            "paired": "per round: arm / sync and arm / min(sync, async_naive) (below 1: the arm is faster)",
            "order": "arms rotated by one every round, reversed every other round",
            "ckpt": "torch.utils.checkpoint(use_reentrant=False) over the layer, then the backward",
        },
        "rows": [],
        "fails": [],
    }
    rt.doc = doc if rt.rank == 0 else None
    rt.log(f"world {rt.world}, device {rt.device}, elementwise {ew.mode}, tag {tag}")
    status = 0
    if args.check:
        fails = run_checks(rt, args, ext, doc)
        if rt.rank == 0:
            doc["fails"].extend(fails)
    else:
        for heads in args.heads:
            row = run_row(rt, args, heads, ext)
            if rt.rank == 0:
                doc["rows"].append(row)
                if row.get("error"):
                    doc["fails"].append(f"H{heads}: {row['error']}")
                doc["end"] = utc()
                write_report(doc, *rt.out_paths)
    if rt.rank == 0:
        doc["end"] = utc()
        write_report(doc, *rt.out_paths)
        print("\n".join(summary_lines(doc)), flush=True)
        status = 1 if doc["fails"] else 0
    flag = torch.tensor([status], dtype=torch.int32)
    dist.broadcast(flag, src=0, group=rt.gloo)
    rt.hbar()
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()
    return int(flag)


if __name__ == "__main__":
    sys.exit(main())
