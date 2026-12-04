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

Multi-process runs of the context-parallel (KCP) DSA sparse-attention tests
(``test_cake_dsa_sparse_attention_{det,nondet}_train_kcp_*.py``), and the entry points of one mode.

:func:`run_ranks` starts the ``W`` ranks of one run, one process each (``torch.multiprocessing``, spawn), joined into
one process group through a ``file://`` store in a private temporary directory (no TCP port): ``gloo`` on the CPU, or
``nccl`` with GPU ``r`` for rank ``r``.  Every rank removes the ``SLURM_*`` variables from its environment (a
launcher's task variables describe another job; the parent also removes them while it starts the ranks), sets the
payload's ``env`` entries, joins the group, imports the rank function named ``"module:function"`` and calls it with
``(rank, world_size, payload)``.  The function's JSON-serializable return value is the rank's result.  A rank that
raises writes its traceback and aborts the group, so no other rank waits in a collective until the group's timeout;
the parent kills every rank of a run that outlives its ``timeout``.  :func:`rank_results` turns the reports into the
results, or raises ``AssertionError`` with every rank's error; a result ``{"skip": reason}`` asks the test to skip.

:func:`kcp_api` gives the KCP facade entries, the backend module and the single-rank backend and entry of a mode.
:func:`require_gpus` skips a test that needs more GPUs (or another architecture) than the host has.
"""

from __future__ import annotations

import contextlib
import datetime
import functools
import importlib
import json
import os
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

MODES = ("det", "nondet")
#: Seconds one run may take before its ranks are killed (a collective-sequence defect hangs; it must not stall the
#: suite).
DEFAULT_TIMEOUT = 900.0
#: Seconds a collective of a rank may wait before torch.distributed raises.
COLLECTIVE_TIMEOUT = 300.0
SLURM_PREFIX = "SLURM_"


def strip_slurm(environ: Any = None) -> dict[str, str]:
    """Remove every ``SLURM_*`` variable from ``environ`` (default ``os.environ``); returns the removed ones."""
    environ = os.environ if environ is None else environ
    return {
        key: environ.pop(key)
        for key in [k for k in environ if k.startswith(SLURM_PREFIX)]
    }


@contextlib.contextmanager
def without_slurm() -> Iterator[None]:
    """``os.environ`` without the ``SLURM_*`` variables inside the block (restored after it)."""
    removed = strip_slurm()
    try:
        yield
    finally:
        os.environ.update(removed)


def _write(path: str, report: Mapping[str, Any]) -> None:
    partial = path + ".partial"
    with open(partial, "w") as fh:
        json.dump(report, fh)
    os.replace(partial, path)


def _abort_group() -> None:
    """Leave the process group without waiting for the other ranks (they may wait in a collective this rank never
    joins)."""
    if not dist.is_initialized():
        return
    abort = getattr(dist.distributed_c10d, "_abort_process_group", None)
    if abort is not None:
        abort()
    else:
        dist.destroy_process_group()


def _rank_main(
    rank: int,
    world_size: int,
    target: str,
    payload: dict,
    backend: str,
    rdzv: str,
    out_dir: str,
) -> None:
    strip_slurm()
    os.environ.update(payload.get("env", {}))
    path = os.path.join(out_dir, f"rank{rank}.json")
    try:
        options: dict[str, Any] = {}
        if backend == "nccl":
            device = torch.device("cuda", rank)
            torch.cuda.set_device(device)
            options["device_id"] = device
        dist.init_process_group(
            backend,
            init_method=rdzv,
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=COLLECTIVE_TIMEOUT),
            **options,
        )
        module, _, name = target.partition(":")
        result = getattr(importlib.import_module(module), name)(
            rank, world_size, payload
        )
        _write(path, {"rank": rank, "ok": True, "result": result})
        dist.barrier()
    except BaseException:
        if not os.path.exists(path):
            _write(path, {"rank": rank, "ok": False, "error": traceback.format_exc()})
        _abort_group()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_ranks(
    target: str,
    world_size: int,
    payload: Mapping[str, Any] | None = None,
    *,
    backend: str = "gloo",
    timeout: float = DEFAULT_TIMEOUT,
) -> list[dict]:
    """Run ``target`` (``"module:function"``) on ``world_size`` spawned ranks and return each rank's report
    (``{"rank", "ok", "result"}`` or ``{"rank", "ok": False, "error"}``), in rank order."""
    if backend not in ("gloo", "nccl"):
        raise ValueError(f"backend must be 'gloo' or 'nccl', got {backend!r}")
    with tempfile.TemporaryDirectory(prefix="cake_dsa_kcp_") as tmp:
        rdzv = "file://" + os.path.join(tmp, "store")
        failure = None
        with without_slurm():
            context = mp.start_processes(
                _rank_main,
                args=(world_size, target, dict(payload or {}), backend, rdzv, tmp),
                nprocs=world_size,
                join=False,
                start_method="spawn",
            )
        deadline = time.monotonic() + timeout
        try:
            while not context.join(timeout=1.0):
                if time.monotonic() > deadline:
                    failure = f"the run did not finish within {timeout:g} s; its ranks were killed"
                    for process in context.processes:
                        if process.is_alive():
                            process.kill()
                    for process in context.processes:
                        process.join()
                    break
        except (
            Exception
        ) as error:  # a rank raised or exited with an error: the others were terminated
            failure = f"{type(error).__name__}: {error}"
        reports = []
        for rank in range(world_size):
            path = os.path.join(tmp, f"rank{rank}.json")
            if os.path.exists(path):
                with open(path) as fh:
                    report = json.load(fh)
            else:
                report = {
                    "rank": rank,
                    "ok": False,
                    "error": failure or "the rank wrote no report",
                }
            if failure is not None and report.get("ok"):
                report = {
                    "rank": rank,
                    "ok": False,
                    "error": f"rank finished, but the run failed: {failure}",
                }
            reports.append(report)
    return reports


def rank_results(reports: Sequence[Mapping[str, Any]]) -> list[Any]:
    """The results of :func:`run_ranks`'s reports, in rank order; ``AssertionError`` with every failed rank's
    error."""
    errors = [
        f"rank {r['rank']}:\n{r.get('error')}" for r in reports if not r.get("ok")
    ]
    if errors:
        raise AssertionError("\n".join(errors))
    return [r["result"] for r in reports]


def skip_reason(results: Sequence[Any]) -> str | None:
    """The reason of the first result that asks to skip (``{"skip": reason}``), or None."""
    for result in results:
        if isinstance(result, Mapping) and result.get("skip"):
            return str(result["skip"])
    return None


def require_gpus(
    world_size: int, mode: str | None = None, *, backward: bool = True
) -> None:
    """Skip (``pytest.skip``) unless ``world_size`` CUDA devices are visible and, with ``mode``, the first one is an
    sm_100a / sm_103a / sm_107a device that the mode's single-rank program serves (its backward stages too)."""
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not dist.is_available() or not dist.is_nccl_available():
        pytest.skip("torch.distributed with NCCL required")
    if torch.cuda.device_count() < world_size:
        pytest.skip(
            f"{world_size} CUDA devices required, {torch.cuda.device_count()} visible"
        )
    if mode is None:
        return
    single_rank = kcp_api(mode).single_rank
    if (
        torch.cuda.get_device_capability(0)
        not in single_rank.SUPPORTED_COMPUTE_CAPABILITIES
    ):
        pytest.skip("requires a compute capability 10.0 / 10.3 / 10.7 device")
    if not single_rank.generated_program_available(
        torch.device("cuda", 0), backward=backward
    ):
        pytest.skip("generated DSA training program not registered for this device")


@dataclass(frozen=True)
class KcpApi:
    """The KCP entries of one mode (``cake_pplx.cake_dsa_sparse_attention_<mode>_train_kcp``), its backend module
    ``cake_kcp``, the single-rank backend ``cake_backend`` the engine runs, and the single-rank autograd entry."""

    mode: str
    facade: ModuleType
    backend: ModuleType
    single_rank: ModuleType
    plain: Callable

    def entry(self, suffix: str) -> Callable:
        """The facade entry ``cake_dsa_sparse_attention_<mode>_train_kcp_<suffix>``."""
        return getattr(
            self.facade, f"cake_dsa_sparse_attention_{self.mode}_train_kcp_{suffix}"
        )

    def type(self, role: str) -> type:
        """The facade type ``CakeDSASparseAttention<Mode>Kcp<role>``."""
        return getattr(
            self.facade, f"CakeDSASparseAttention{self.mode.capitalize()}Kcp{role}"
        )

    @property
    def attention(self) -> Callable:
        return getattr(self.facade, f"cake_dsa_sparse_attention_{self.mode}_kcp")

    @property
    def build_context(self) -> Callable:
        return self.entry("build_context")

    @property
    def local_positions(self) -> Callable:
        return self.entry("local_positions")

    @property
    def start(self) -> Callable:
        return self.entry("start")

    @property
    def gather_start(self) -> Callable:
        return self.entry("gather_start")

    @property
    def forward(self) -> Callable:
        return self.entry("forward")

    @property
    def backward_start(self) -> Callable:
        return self.entry("backward_start")

    @property
    def backward_finish(self) -> Callable:
        return self.entry("backward_finish")

    @property
    def workspace_bytes(self) -> Callable:
        return self.entry("workspace_bytes")

    @property
    def comm_bytes(self) -> Callable:
        return self.entry("comm_bytes")

    @property
    def reduces(self) -> tuple[str, ...]:
        """The ``dkv_reduce`` values the mode takes, its default first."""
        return (
            ("all_to_all",) if self.mode == "det" else ("reduce_scatter", "all_to_all")
        )

    def options(self, with_o_lo: bool = True) -> dict[str, Any]:
        """The attention keywords that only the non-deterministic mode has (``with_o_lo``)."""
        return {} if self.mode == "det" else {"with_o_lo": with_o_lo}


@functools.cache
def kcp_api(mode: str) -> KcpApi:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    facade = importlib.import_module(
        f"cake_pplx.cake_dsa_sparse_attention_{mode}_train_kcp"
    )
    backend = importlib.import_module(
        f"cake_pplx._backends.cake_dsa_sparse_attention_{mode}_train_kcp.cake_kcp"
    )
    single_rank = importlib.import_module(
        f"cake_pplx._backends.cake_dsa_sparse_attention_{mode}_train.cake_backend"
    )
    plain_module = importlib.import_module(
        f"cake_pplx.cake_dsa_sparse_attention_{mode}_train"
    )
    plain = getattr(plain_module, f"cake_dsa_sparse_attention_{mode}")
    return KcpApi(
        mode=mode, facade=facade, backend=backend, single_rank=single_rank, plain=plain
    )


__all__ = [
    "COLLECTIVE_TIMEOUT",
    "DEFAULT_TIMEOUT",
    "MODES",
    "KcpApi",
    "kcp_api",
    "rank_results",
    "require_gpus",
    "run_ranks",
    "skip_reason",
    "strip_slurm",
    "without_slurm",
]
