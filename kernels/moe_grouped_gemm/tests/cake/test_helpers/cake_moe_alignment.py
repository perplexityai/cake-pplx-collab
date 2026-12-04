# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION
"""Output alignment of the ragged MoE grouped GEMM packages: the checks the deterministic and
the non-deterministic suites share
(``tests/experimental/test_cake_moe_grouped_gemm_{det,nondet}_train_alignment.py``).

A program stores ``out`` in vectors of up to 32 bytes.  The host reads, from each build's kernel
source, the widest store that may write ``out`` (not a workspace) on a plan with tail splits or
without (``cake_backend.build_store_bytes``) and prepares an overwrite whose ``out`` is less aligned
than a bound stage needs on its plan into a contiguous scratch, which the launch copies into ``out``
(``cake_backend`` module docstring, output alignment).

On the CPU:

* :func:`check_reader`: the source reader on written sources (conditions, PTX writes, C++ stores
  through a cast pointer, stores of ``out`` and of a workspace, a block only a plan with tail splits
  reaches) and on written ``build.json`` entries;
* :func:`check_store_bytes`: every build of the package's ``build.json`` stores at a width the
  reader found in its source, on a plan without tail splits at most as wide as on one with;
  each forward and data-gradient build stores 16 or 32 bytes, each accumulate build at most
  ``ACC_ALIGN``, each fp32 weight-gradient stage 16 bytes but those of :data:`F32_STORES_32`;
* :func:`check_rule`: per op, row-table form, architecture, shape and ``out`` layout of
  :data:`LAYOUTS` (meta tensors): the launch copies exactly when ``out`` is less aligned than a
  stage the host would bind into it needs, but for the off-32 alternative (an fp32 ``out``
  16-byte aligned on ``F32_OFF32_FROM`` with tail splits: ``F32_OFF32_STAGES`` or the queue
  walk, into ``out`` where its stores fit it, else through the scratch) and for the 16-byte
  output twin (a forward pass or data gradient in one piece into an ``out`` 16-byte but not
  32-byte aligned binds the twin of its stage where the route serves it, into ``out``, with
  the stage's plan: on :data:`Y16_ARCHES` alone); an aligned ``out`` binds as without the rule,
  a copied one as a contiguous ``out`` does;
* :func:`check_row_copy`: the row copy on CPU tensors: the rows of the row table hold the
  scratch's words, every other element of ``out`` keeps its word (an empty table range too).

On a GPU, :func:`check_layout`: per op (with the accumulating weight gradient), ``out`` dtype,
row-table form (``[E]``, and an ``m_indptr`` device slice whose first entry is above 0) and
``out`` layout of :data:`GPU_LAYOUTS` (in a :data:`~cake_moe_device_slice.SENTINEL` buffer):
judged against the naive BF16 tier over the family's draws; the bits of the same call into a
contiguous ``out`` (but for a non-deterministic binding other than the contiguous ``out``'s, the
off-32 alternative's own plan); every element of the buffer the call does not write keeps the sentinel; a
second launch and two replays of a CUDA graph that captured the launch give the same bits.

On a GPU too, :func:`check_class`: each program class of :data:`CLASSES` forced at a moderate shape
(the weight gradient's ``main_halves`` with a split tail over trailing empty groups, the 512-wide k
tile's ``main_halves_k256t``, the forward and data gradient's wide stage in row chunks), into an
``out`` of each layout of :data:`GPU_LAYOUTS`: the call binds the class and copies exactly where a
stage it binds stores ``out`` in wider vectors than ``out`` is aligned to on its plan; checked as
:func:`check_layout` checks a call.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import Any

import pytest
import torch

from tests.cake.test_helpers import cake_moe_device_slice as ds
from tests.cake.test_helpers.cake_moe_judge import OUTPUT_NAMES, judge_draws

ARCHES = ("sm_100a", "sm_103a", "sm_107a")
SMS = {"sm_100a": 148, "sm_103a": 152, "sm_107a": 212}
#: The architectures whose routes serve the 16-byte output twins (``y16_stage``)  # O13MF(y16)
#: of the forward and data-gradient stages that :data:`SHAPES` ``[1]`` binds.  # O13MF(y16)
Y16_ARCHES = ("sm_103a",)  # O13MF(y16)


@dataclasses.dataclass(frozen=True)
class OutLayout:
    """An ``out`` in a buffer: its base ``base`` bytes past the buffer's, each row ``pitch`` bytes
    longer than its columns, and (a weight gradient) each expert ``expert`` bytes past its rows."""

    name: str
    base: int = 0
    pitch: int = 0
    expert: int = 0

    def fits(self, dtype: torch.dtype) -> bool:
        size = torch.empty((), dtype=dtype).element_size()
        return all(v % size == 0 for v in (self.base, self.pitch, self.expert))

    def aligned(self, align: int) -> bool:
        return all(v % align == 0 for v in (self.base, self.pitch, self.expert))


#: The layouts of the CPU sweep (:func:`check_rule`).
LAYOUTS = (
    OutLayout("contig"),
    *(OutLayout(f"off{b}", base=b) for b in (2, 4, 8, 16, 32)),
    *(OutLayout(f"pitch{b}", pitch=b) for b in (2, 4, 8, 16, 32, 128)),
    *(OutLayout(f"expert{b}", expert=b) for b in (4, 16, 32)),
)
#: The layouts of the GPU check (:func:`check_layout`; ``off2`` stands for ``off4`` at fp32).
GPU_LAYOUTS = ("contig", "off2", "off16", "pitch16", "pitch128", "expert16")
#: The shapes of the CPU sweep: (rows, groups, N, K).
SHAPES = ((1000, 3, 256, 512), (4096, 8, 2048, 2048), (131072, 4, 6144, 2048))
#: The groups of the GPU check (empty and one-row groups) and the rows past the last group.
GPU_SIZES = (37, 0, 300, 1, 150)
GPU_TAIL = 7
GPU_N, GPU_K = 512, 512
#: The calls of the row-chunk classes (:func:`check_class`): groups with empty and one-row groups, rows
#: of no group after them, the output columns and the reduction, and the rows per chunk (``int32_elems``
#: lowered to them at the output columns).
CHUNK_SIZES = (0, 700, 1, 2900, 0, 1500, 333, 1200)
CHUNK_TAIL = 1000
CHUNK_COLS = 1024
CHUNK_REDUCTION = 512
CHUNK_ROWS = 1000


def layout_named(name: str, dtype: torch.dtype) -> OutLayout:
    if name == "off2" and dtype == torch.float32:
        return OutLayout("off4", base=4)
    return {
        "contig": OutLayout("contig"),
        "off2": OutLayout("off2", base=2),
        "off16": OutLayout("off16", base=16),
        "pitch16": OutLayout("pitch16", pitch=16),
        "pitch128": OutLayout("pitch128", pitch=128),
        "expert16": OutLayout("expert16", expert=16),
    }[name]


def out_in(
    buffer: torch.Tensor,
    shape: tuple[int, ...],
    layout: OutLayout,
    size: int | None = None,
) -> torch.Tensor:
    """The view of ``layout`` and ``shape`` into ``buffer`` (1-D, large enough) for an ``out``
    of ``size``-byte elements (default: ``buffer``'s): a mask of the elements of an ``out``
    passes the element size of the ``out``, the layout being in bytes of it."""
    if size is None:
        size = buffer.element_size()
    cols = shape[-1]
    pitch = cols + layout.pitch // size
    if len(shape) == 2:
        strides: tuple[int, ...] = (pitch, 1)
    else:
        strides = (shape[1] * pitch + layout.expert // size, pitch, 1)
    return buffer.as_strided(shape, strides, layout.base // size)


def span(shape: tuple[int, ...], layout: OutLayout, size: int) -> int:
    """Elements a buffer needs for :func:`out_in` (and 64 more past the view)."""
    cols = shape[-1]
    pitch = cols + layout.pitch // size
    if len(shape) == 2:
        last = (shape[0] - 1) * pitch + cols
    else:
        last = (shape[0] - 1) * (shape[1] * pitch + layout.expert // size)
        last += (shape[1] - 1) * pitch + cols
    return layout.base // size + last + 64


# ---------------------------------------------------------------------------
# CPU: the source reader
# ---------------------------------------------------------------------------

_SOURCE = """
#include <cuda.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#if CAKE_WGRAD_OUT == 32
__device__ void store_c(float* p, float4 v) {
  asm volatile("red.global.add.noftz.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p));
  *reinterpret_cast<float4*>(p) = v;
}
#elif defined(CAKE_WGRAD_TILE)
__device__ void store_c(unsigned* p) { asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(p)); }
#else
__device__ void store_c(unsigned* p) {
  asm volatile("st.global.L2::evict_first.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" :: "l"(p));
}
#endif
__device__ void common(unsigned* s, const float4* q) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(s));
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0];");
  asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(*s));
  float4 v = *reinterpret_cast<const float4*>(q);
}
#endif
"""


#: A weight-gradient kernel: stores of its ``out`` (``C``) and of a workspace (``partials``); a block only a
#: plan with tail splits reaches (``mode`` is 0 when ``tail_splits`` is 1, through a shared slot); with
#: ``CAKE_SPLITS_WRITTEN`` the kernel writes ``tail_splits``, with ``CAKE_UNKNOWN_BASE`` a store's address
#: is formed by a call.
_KERNEL = """
#include <cuda.h>
__device__ float* pick(float* a, float* b);
__global__ void __launch_bounds__(128, 1) wgrad(
    float* __restrict__ C, float* __restrict__ partials, const int* offs, int tail_splits, int ldc) {
  __shared__ int plan_s[2];
  int ok = 0;
  if (tail_splits > 1) {
    if (offs[0] > 0) {
      ok = 1;
    }
  }
  if (threadIdx.x == 0) {
    plan_s[0] = ok;
  }
  __syncthreads();
  int mode = plan_s[0];
  float* row = C + ldc;
  float* slot = reinterpret_cast<float*>(partials) + ldc;
  if (mode == 1) {
    asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(row));
  } else if (ldc > 4) {
    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(row));
  } else {
    *reinterpret_cast<float2*>(row) = make_float2(0.0f, 0.0f);
  }
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(slot));
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"((void*)(C + ldc)), "f"(1.0f));
#if defined(CAKE_SPLITS_WRITTEN)
  tail_splits = 2;
#endif
#if defined(CAKE_UNKNOWN_BASE)
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(pick(C, partials)));
#endif
}
"""
#: A kernel without an ``out`` parameter: each of its stores may write ``out``.
_KERNEL_NO_OUT = """
__global__ void reduce(float* partials, int tail_splits) {
  if (tail_splits > 1) {
    asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(partials));
  }
}
"""


def _check_expressions(cb) -> None:
    """The reader's C expressions (``_c_value``): known operands decide, anything else is not known."""
    value = cb._c_value
    assert value("(int)(a + 2) * 3", {"a": 1}) == 9
    assert value("a > 1 && b", {"a": 1}) == 0
    assert value("a || b", {"a": 1}) == 1
    assert value("a && b", {"a": 1}) is None
    assert value("x[0] == 1", {"x[0]": 0}) == 0
    assert value("c ? 4 : 4", {}) == 4
    assert value("f(a)", {"a": 0}) is None
    assert value("s.x == 0", {"s": 0}) is None
    assert value("a - 2", {"a": 1}) is None
    assert value("a / 0", {"a": 1}) is None


def _check_kernel(monkeypatch, tmp_path, cb) -> None:
    """The stores of :data:`_KERNEL`: only those that may write ``out`` count, the 32-byte one only on a
    plan with tail splits; a kernel that writes ``tail_splits`` or forms an address the reader cannot
    follow counts every store it may reach; a kernel without ``out`` counts each store."""
    stores = cb._source_stores(cb._live_source(_KERNEL, {}))
    got = [(s.nbytes, s.out, s.split_only) for s in stores]
    assert got == [
        (32, True, True),
        (16, True, False),
        (8, True, False),
        (32, False, False),
        (4, True, False),
    ], got
    first = _KERNEL.splitlines().index(
        '    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(row));'
    )
    assert (stores[1].first, stores[1].last) == (first + 1, first + 1), stores[1]
    stores = cb._source_stores(_KERNEL_NO_OUT)
    assert [(s.nbytes, s.out, s.split_only) for s in stores] == [(32, True, True)], (
        stores
    )
    (tmp_path / "w_kernel.cu").write_text(_KERNEL)
    entries = {
        name: {"arch": "sm_100a", "sources": ["w_kernel.cu"], "nvcc_flags": flags}
        for name, flags in (
            ("plain_sm_100a", []),
            ("written_sm_100a", ["-DCAKE_SPLITS_WRITTEN"]),
            ("unknown_sm_100a", ["-DCAKE_UNKNOWN_BASE"]),
        )
    }
    with monkeypatch.context() as m:
        m.setattr(cb, "libraries_by_name", lambda: entries)
        m.setattr(cb, "_PACKAGE_DIR", tmp_path)
        cb._build_stores.cache_clear()
        cb.build_store_bytes.cache_clear()
        try:
            got = {
                name: (
                    cb.build_store_bytes(name, False),
                    cb.build_store_bytes(name, True),
                )
                for name in entries
            }
        finally:
            cb._build_stores.cache_clear()
            cb.build_store_bytes.cache_clear()
    assert got == {
        "plain_sm_100a": (16, 32),
        "written_sm_100a": (32, 32),
        "unknown_sm_100a": (32, 32),
    }, got


def check_reader(monkeypatch, tmp_path, P: ds.Package) -> None:
    """The reader on :data:`_SOURCE`, :data:`_KERNEL` and :data:`_KERNEL_NO_OUT`, and on written
    ``build.json`` entries."""
    cb = P.cb
    _check_expressions(cb)
    _check_kernel(monkeypatch, tmp_path, cb)
    assert cb._condition("defined(X) && X >= 1000", {"X": "1030"}) is True
    assert cb._condition("CAKE_WGRAD_OUT == 32", {}) is False
    assert cb._condition("UNKNOWN_NAME", {}) is None
    assert cb._condition("!defined(__CUDACC_RTC__) || 0", {}) is True
    write = cb._ptx_write_bytes
    assert write("st", ["global", "v8", "b32"]) == 32
    assert write("st", ["global", "L2::evict_first", "v8", "b32"]) == 32
    assert write("red", ["global", "add", "noftz", "v4", "f32"]) == 16
    assert write("st", ["shared", "v4", "b32"]) == 0
    assert write("st", ["async", "shared::cluster", "b32"]) == 0
    assert write("atom", ["global", "add", "u32"]) == 4
    assert write("cp.async.bulk", ["tensor", "3d", "shared::cluster", "global"]) == 0
    assert write("cp.async.bulk", ["tensor", "2d", "global", "shared::cta"]) == 16
    assert write("st", ["v4", "f32"]) == 16  # the generic space
    assert cb._cxx_write_bytes("*reinterpret_cast<float4*>(p) = v;") == 16
    assert cb._cxx_write_bytes("reinterpret_cast<int2*>(p)[i] = v;") == 8
    assert cb._cxx_write_bytes("v = *reinterpret_cast<const float4*>(p);") == 0
    assert cb._cxx_write_bytes("if (*reinterpret_cast<float4*>(p) == v) {}") == 0
    (tmp_path / "k_kernel.cu").write_text(_SOURCE)
    (tmp_path / "k_binding.cu").write_text(
        'asm volatile("st.global.v8.b32 [%0], {};");'
    )
    entries = {
        name: {
            "arch": arch,
            "sources": ["k_kernel.cu", "k_binding.cu"],
            "nvcc_flags": flags,
        }
        for name, arch, flags in (
            ("bf16_sm_100a", "sm_100a", []),
            ("f32_sm_103a", "sm_103a", ["-DCAKE_WGRAD_OUT=32"]),
            ("tile_sm_107a", "sm_107a", ["-DCAKE_WGRAD_TILE=512"]),
            (
                "f32_tile_sm_100a",
                "sm_100a",
                ["-DCAKE_WGRAD_OUT=32", "-DCAKE_WGRAD_TILE"],
            ),
        )
    }
    monkeypatch.setattr(cb, "libraries_by_name", lambda: entries)
    monkeypatch.setattr(cb, "_PACKAGE_DIR", tmp_path)
    cb._build_stores.cache_clear()
    cb.build_store_bytes.cache_clear()
    try:
        got = {name: cb.build_store_bytes(name) for name in entries}
        split = {name: cb.build_store_bytes(name, True) for name in entries}
        missing = cb.build_store_bytes("not_an_entry")
    finally:
        cb._build_stores.cache_clear()
        cb.build_store_bytes.cache_clear()
    # the binding source is not read (a ``*_kernel.cu`` source is listed)
    assert got == {
        "bf16_sm_100a": 32,
        "f32_sm_103a": 16,
        "tile_sm_107a": 8,
        "f32_tile_sm_100a": 16,
    }, got
    # no ``__global__`` function: every store may write ``out``, none needs tail splits
    assert split == got, split
    assert missing == cb.C_STORE_MAX


# ---------------------------------------------------------------------------
# CPU: the package's builds
# ---------------------------------------------------------------------------


def _stage_builds(P: ds.Package):
    """``(route, stage, arch, op, library)`` of every stage of every route (and lead twin)."""
    jit = P.jit
    for name, route in jit.ROUTES.items():
        for item in route["stages"]:
            for arch in jit.PROGRAMS[item["program"]]["arches"]:
                library = jit.library_name(
                    item["program"], arch, item.get("specializations")
                )
                yield name, item["name"], arch, route["op"], library


#: The fp32 weight-gradient overwrite stages whose builds store ``out`` in vectors of 32 bytes, on a plan
#: without tail splits and on one with: (package mode, architecture, stage) -> (bytes, bytes).  An fp32
#: ``main_halves`` build stores an empty group's exact zeros before a split tail in vectors of 32 bytes;
#: every other fp32 overwrite stage stores ``out`` in vectors of 16 bytes (:func:`check_store_bytes`).
F32_STORES_32 = {
    ("det", "sm_100a", "main_halves"): (16, 32),
    ("det", "sm_103a", "main_halves"): (16, 32),
    ("det", "sm_107a", "main_halves_k256t"): (32, 32),
    ("nondet", "sm_100a", "main_halves"): (16, 32),
    ("nondet", "sm_103a", "main_halves"): (16, 32),
    ("nondet", "sm_107a", "main_halves"): (16, 32),
}


def check_store_bytes(P: ds.Package) -> None:
    """Every build of ``build.json`` stores ``out`` at a width found in its source, on a plan without
    tail splits and on one with: a power of two from 4 to ``C_STORE_MAX`` (no build falls back to it
    for want of a store), the first at most the second; each stage has its build's widths; the
    forward and data-gradient builds store 16 or 32 bytes (``main_r64``: 16); an accumulate build at most ``ACC_ALIGN``, the alignment the accumulate
    route needs of ``out``; an fp32 weight-gradient overwrite stage 16 bytes, but those of
    :data:`F32_STORES_32`; the non-deterministic package's copy of a deterministic
    overwrite stage (``DET_COPY_SUFFIX``) as the deterministic stage it copies."""
    cb = P.cb
    names = list(P.build.libraries_by_name())
    assert names
    widths = {
        name: (cb.build_store_bytes(name), cb.build_store_bytes(name, True))
        for name in names
    }
    bad = {
        n: w for n, w in widths.items() if not set(w) <= {4, 8, 16, 32} or w[0] > w[1]
    }
    assert not bad, bad
    f32 = {
        P.jit.record_name("wgrad", out_dtype=P.dtype_name(torch.float32), tile_k=tile)
        for tile in (256, 512)
    }
    f32 |= {P.jit.lead_route(route) for route in f32}
    seen = wide = 0
    for name, stage, arch, op, library in _stage_builds(P):
        assert library in widths, (name, stage, arch, library)
        got = (
            cb.stage_store_bytes(name, stage, arch),
            cb.stage_store_bytes(name, stage, arch, tail_splits=True),
        )
        assert got == widths[library], (name, stage, arch, got, widths[library])
        if op in ("fwd", "dgrad"):
            assert got in ((16, 16), (32, 32)), (name, stage, arch, got)
        if stage.endswith(cb.ACC_SUFFIX):
            assert max(got) <= cb.ACC_ALIGN, (name, stage, arch)
        elif name in f32:
            key = (P.mode, arch, stage)
            copied = getattr(cb, "DET_COPY_SUFFIX", None)
            if copied and stage.endswith(copied):
                key = ("det", arch, stage.removesuffix(copied))
            want = F32_STORES_32.get(key, (16, 16))
            assert got == want, (name, stage, arch, got, want)
            wide += want != (16, 16)
        seen += 1
    assert seen > 0 and wide > 0, (seen, wide)


# ---------------------------------------------------------------------------
# CPU: the rule
# ---------------------------------------------------------------------------


def _binding(launch) -> tuple:
    plan = repr(sorted(launch.plan.items()))
    return tuple(launch.stages), tuple(launch.bound_programs), plan


def _needs(P: ds.Package, launch, arch: str) -> int:
    """The widest store that may write ``out`` of the stages ``launch`` binds, on its plan (with tail
    splits or without; a tail reduce runs on a plan with them only)."""
    tail = int(launch.plan.get("tail_splits", 1) or 1) > 1
    widths = [
        P.cb.stage_store_bytes(route, stage, arch, tail_splits=tail)
        for route, stage in zip(launch.bound_routes, launch.stages, strict=True)
    ]
    return max(widths, default=0)


def _meta_call(P: ds.Package, op: str, form: str, shape, out, dtype):
    rows, e, n, k = shape
    meta = torch.device("meta")
    table = torch.empty(e + 1 if form == "L" else e, dtype=torch.int32, device=meta)
    if op == "wgrad":
        g = torch.empty(rows, n, dtype=torch.bfloat16, device=meta)
        x = torch.empty(rows, k, dtype=torch.bfloat16, device=meta)
        extra = {"num_groups": e} if form == "L" else {}
        return P.prepare["wgrad"](g, x, table, out=out, out_dtype=dtype, **extra)
    a = torch.empty(rows, k if op == "fwd" else n, dtype=torch.bfloat16, device=meta)
    w = torch.empty(e, n, k, dtype=torch.bfloat16, device=meta)
    return P.prepare[op](a, w, table, out=out)


def check_rule(monkeypatch, P: ds.Package, arch: str) -> None:
    """Per op (and wgrad dtype), form, shape and layout of :data:`LAYOUTS` on ``arch``: copied
    exactly when ``out`` is less aligned than the widest store of ``out`` of the stages the host
    binds into it without the rule, on its plan (``_out_aligned`` forced true), but for the off-32 alternative (module
    docstring; into ``out`` where its stores fit it, else through the scratch); an aligned ``out``
    binds exactly as without the rule; a copied one binds as a contiguous ``out`` and copies
    (rows for ``fwd`` / ``dgrad``).  The non-deterministic package's
    ``det_copy_overwrite_rules`` (copies chosen by the storage class of ``out``, with their own
    tests) are left out."""
    ds.fake_device(monkeypatch, P, arch, SMS[arch])
    if "det_copy_overwrite_rules" in P.constants:
        monkeypatch.setitem(P.constants, "det_copy_overwrite_rules", [])
    meta = torch.device("meta")
    cases = copied = off32 = y16 = 0  # O13MF(y16)
    for op, dtype in (
        ("fwd", torch.bfloat16),
        ("dgrad", torch.bfloat16),
        ("wgrad", torch.bfloat16),
        ("wgrad", torch.float32),
    ):
        for rows, e, n, k in SHAPES:
            shape = (e, n, k) if op == "wgrad" else (rows, n if op == "fwd" else k)
            size = torch.empty((), dtype=dtype).element_size()
            for form in ("E", "L"):
                dense = torch.empty(shape, dtype=dtype, device=meta)
                with ds.quiet():
                    base = _meta_call(P, op, form, (rows, e, n, k), dense, dtype)
                for layout in LAYOUTS:
                    if not layout.fits(dtype) or (layout.expert and op != "wgrad"):
                        continue
                    buffer = torch.empty(
                        span(shape, layout, size), dtype=dtype, device=meta
                    )
                    out = out_in(buffer, shape, layout)
                    what = (op, str(dtype), form, (rows, e, n, k), layout.name, arch)
                    with monkeypatch.context() as m, ds.quiet():
                        m.setattr(P.cb, "_out_aligned", lambda out, align: True)
                        bare = _meta_call(P, op, form, (rows, e, n, k), out, dtype)
                    with ds.quiet():
                        launch = _meta_call(P, op, form, (rows, e, n, k), out, dtype)
                    need = _needs(P, bare, arch)
                    assert need >= 4, what
                    assert launch.out is out, what
                    cases += 1
                    if layout.aligned(need):
                        assert launch.copy_from is None, what
                        assert launch.row_copy is None, what
                        assert _binding(launch) == _binding(bare), what
                        continue
                    twin = None  # O13MF(y16)
                    if op != "wgrad" and "row_chunks" not in bare.plan:  # O13MF(y16)
                        route = bare.bound_routes[0]  # O13MF(y16)
                        stage = bare.stages[0]  # O13MF(y16)
                        twin = P.cb.y16_stage(route, stage, arch)  # O13MF(y16)
                    if twin and layout.aligned(P.cb.Y16_ALIGN):  # O13MF(y16)
                        # The 16-byte output twin: into out, the stage's plan.  # O13MF(y16)
                        y16 += 1  # O13MF(y16)
                        assert arch in Y16_ARCHES, what  # O13MF(y16)
                        assert launch.copy_from is None, what  # O13MF(y16)
                        assert launch.row_copy is None, what  # O13MF(y16)
                        assert twin == stage + P.cb.Y16_SUFFIX, what  # O13MF(y16)
                        assert launch.stages == (twin,), what  # O13MF(y16)
                        assert launch.bound_routes[0] == route, what  # O13MF(y16)
                        assert launch.plan == bare.plan, what  # O13MF(y16)
                        continue  # O13MF(y16)
                    if op == "wgrad" and launch.copy_from is None:
                        # The off-32 alternative: into out, by a stage whose stores fit it.
                        off32 += 1
                        assert dtype == torch.float32, what
                        assert layout.aligned(P.cb.F32_OUT_ALIGN), what
                        assert bare.stages[0] == P.cb.F32_OFF32_FROM, what
                        assert bare.plan["tail_splits"] > 1, what
                        alt = (P.cb.F32_OFF32_STAGES.get(arch), P.cb.QUEUE_STAGE)
                        assert launch.stages[0] in alt, what
                        assert layout.aligned(_needs(P, launch, arch)), what
                        continue
                    if op == "wgrad" and launch.stages[0] != bare.stages[0]:
                        # The off-32 alternative through the scratch: its stores do not fit out.
                        off32 += 1
                        assert dtype == torch.float32, what
                        assert layout.aligned(P.cb.F32_OUT_ALIGN), what
                        assert bare.stages[0] == P.cb.F32_OFF32_FROM, what
                        assert bare.plan["tail_splits"] > 1, what
                        alt = (P.cb.F32_OFF32_STAGES.get(arch), P.cb.QUEUE_STAGE)
                        assert launch.stages[0] in alt, what
                        assert not layout.aligned(_needs(P, launch, arch)), what
                        scratch = launch.copy_from
                        assert scratch.is_contiguous(), what
                        assert scratch.shape == out.shape, what
                        continue
                    copied += 1
                    scratch = launch.copy_from
                    assert scratch is not None, what
                    assert scratch.is_contiguous() and scratch.shape == out.shape, what
                    assert scratch.dtype == out.dtype, what
                    assert (launch.row_copy is not None) == (op != "wgrad"), what
                    assert _binding(launch) == _binding(base), what
    assert cases > 0 and copied > 0, (cases, copied, off32, y16)  # O13MF(y16)
    assert (y16 > 0) == (arch in Y16_ARCHES), (arch, y16)  # O13MF(y16)


def check_anchors(monkeypatch, P: ds.Package, arch: str) -> None:
    """Facts of the shipped builds: an ``out`` off by two bytes (bf16) or four (fp32) is always
    copied, one 32-byte aligned never; a 16-byte aligned bf16 ``out`` of a forward or data gradient
    is copied (32-byte stores), but on :data:`Y16_ARCHES`, where the call binds the 16-byte output
    twin of its stage into ``out``."""
    ds.fake_device(monkeypatch, P, arch, SMS[arch])
    meta = torch.device("meta")
    rows, e, n, k = SHAPES[1]
    for op, dtype in (
        ("fwd", torch.bfloat16),
        ("dgrad", torch.bfloat16),
        ("wgrad", torch.bfloat16),
        ("wgrad", torch.float32),
    ):
        shape = (e, n, k) if op == "wgrad" else (rows, n if op == "fwd" else k)
        size = torch.empty((), dtype=dtype).element_size()
        y16 = arch in Y16_ARCHES  # O13MF(y16)
        for layout, want in (
            (OutLayout("off", base=size), True),
            (OutLayout("pitch", pitch=size), True),
            (OutLayout("off32", base=32), False),
            (OutLayout("pitch32", pitch=32), False),
            *(
                (
                    (OutLayout("off16", base=16), not y16),  # O13MF(y16)
                    (OutLayout("p16", pitch=16), not y16),  # O13MF(y16)
                )
                if op != "wgrad"
                else ()
            ),
        ):
            buffer = torch.empty(span(shape, layout, size), dtype=dtype, device=meta)
            out = out_in(buffer, shape, layout)
            with ds.quiet():
                launch = _meta_call(P, op, "E", (rows, e, n, k), out, dtype)
            assert (launch.copy_from is not None) == want, (op, dtype, layout, arch)
            twin = launch.stages[0].endswith(P.cb.Y16_SUFFIX)  # O13MF(y16)
            want_twin = y16 and layout.name in ("off16", "p16")  # O13MF(y16)
            assert twin == want_twin, (op, layout, arch, launch.stages)  # O13MF(y16)


# ---------------------------------------------------------------------------
# CPU: the row copy
# ---------------------------------------------------------------------------


def check_row_copy(P: ds.Package) -> None:
    """``_RowCopy`` on CPU tensors, with each word of ``_ROW_WORDS`` (``out`` 2, 4 and 8 bytes past its
    buffer, whose word ``_row_word`` picks): rows ``[0, offs[-1])`` (an ``[E]`` table) or
    ``[m_indptr[0], m_indptr[-1])`` (an ``m_indptr``) of ``out`` hold the scratch's words, every other
    element of ``out`` (rows, padding) keeps its word; an empty range writes nothing."""
    cb = P.cb
    rows, cols = 9, 8
    gen = torch.Generator().manual_seed(5)
    scratch = torch.randn(rows, cols, generator=gen).to(torch.bfloat16)
    tables = (
        ([2, 5, 7], False, 0, 7),
        ([0, 9], False, 0, 9),
        ([3, 3, 6], True, 3, 6),
        ([4, 4], True, 4, 4),
        ([0], False, 0, 0),
    )
    words = ((torch.int16, 1, 3), (torch.int32, 2, 2), (torch.int64, 4, 4))
    assert {word for word, _, _ in words} == set(cb._ROW_WORDS)
    for (word, offset, pad), (table, lead, lo, hi) in itertools.product(words, tables):
        span = rows * (cols + pad) + offset
        buffer = ds.fill_word(torch.empty(span, dtype=torch.bfloat16), 0x7F81)
        out = buffer[offset:].view(rows, cols + pad)[:, :cols]
        assert cb._row_word(out) == word, (word, cb._row_word(out))
        copy = cb._RowCopy(
            table=torch.tensor(table, dtype=torch.int32),
            lead=lead,
            scratch=scratch.clone(),
            rows=torch.arange(rows, dtype=torch.int64).unsqueeze(1),
            outside=torch.empty(rows, 1, dtype=torch.bool),
            above=torch.empty(rows, 1, dtype=torch.bool),
            words=torch.empty(rows, 1, dtype=word),
        )
        copy.copy(out)
        want = ds.fill_word(torch.empty(rows, cols, dtype=torch.bfloat16), 0x7F81)
        want[lo:hi] = scratch[lo:hi]
        ds.assert_same_bits(out, want, f"{word} table {table}")
        rest = torch.ones(buffer.numel(), dtype=torch.bool)
        rest[offset:].view(rows, cols + pad)[:, :cols] = False
        ds.assert_all_word(buffer[rest], 0x7F81, f"{word} table {table}: padding")


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


def _gpu_case(op: str, form: str):
    """``(sizes of the call, first row, end row, table, e0, e1)`` of the GPU check: the ``[E]``
    table of :data:`GPU_SIZES` (rows past its last group: :data:`GPU_TAIL`), or the device slice
    of groups ``[1, E - 1)`` of its ``m_indptr``."""
    sizes = list(GPU_SIZES)
    ends = [sum(sizes[: i + 1]) for i in range(len(sizes))]
    if form == "E":
        return sizes, 0, ends[-1], ends, 0, len(sizes)
    table = [0, *ends]
    e0, e1 = 1, len(sizes) - 1
    return sizes[e0:e1], table[e0], table[e1], table, e0, e1


#: The cases of :func:`check_layout`: (op, out dtype, accumulate, form, layout name).
GPU_CASES = tuple(
    (op, dtype, acc, form, name)
    for op, dtype, acc in (
        ("fwd", torch.bfloat16, False),
        ("dgrad", torch.bfloat16, False),
        ("wgrad", torch.bfloat16, False),
        ("wgrad", torch.float32, False),
        ("wgrad", torch.bfloat16, True),
        ("wgrad", torch.float32, True),
    )
    for form in ("E", "L")
    for name in GPU_LAYOUTS
    if op == "wgrad" or name != "expert16"
)


def gpu_case_id(case) -> str:
    op, dtype, acc, form, name = case
    dt = "bf16" if dtype == torch.bfloat16 else "f32"
    return f"{op}{'_acc' if acc else ''}-{dt}-{form}-{name}"


def check_layout(
    P: ds.Package,
    op: str,
    dtype: torch.dtype,
    accumulate: bool,
    form: str,
    name: str,
    record_property,
) -> None:
    """:func:`check_layout` of the module docstring for one case of :data:`GPU_CASES`."""
    device = ds.require(P, op, out_dtype=dtype)
    sizes, r0, r1, table_list, e0, e1 = _gpu_case(op, form)
    rows = sum(GPU_SIZES) + GPU_TAIL
    seed = 7100 + 10 * GPU_LAYOUTS.index(name) + (1 if form == "L" else 0)
    _check_draws(
        P,
        device,
        op,
        dtype,
        accumulate,
        layout_named(name, dtype),
        _Call(sizes, rows, GPU_N, GPU_K, table_list, form, e0, e1, r0, r1),
        seed,
        record_property,
    )


@dataclasses.dataclass(frozen=True)
class _Call:
    """A call of the GPU checks: the sizes of its groups, the rows of its row operand, ``N`` and
    ``K``, its row table (the ``[E]`` ends, or the ``m_indptr`` of groups ``[e0, e1)``), the rows
    ``[r0, r1)`` of its groups."""

    sizes: list[int]
    rows: int
    n: int
    k: int
    table: list[int]
    form: str
    e0: int
    e1: int
    r0: int
    r1: int


def _check_draws(
    P: ds.Package,
    device,
    op: str,
    dtype: torch.dtype,
    accumulate: bool,
    layout: OutLayout,
    call: _Call,
    seed: int,
    record_property,
    bound=None,
) -> None:
    """The call of ``call`` into ``out`` of ``layout``: judged against the naive BF16 tier over the
    family's draws; the bits of the same call into a contiguous ``out`` (but for a non-deterministic
    binding other than the contiguous ``out``'s, the off-32 alternative's own plan); every element of the buffer
    the call does not write keeps the sentinel; a second launch and two replays of a CUDA graph that
    captured the launch give the same bits.  ``bound(launch)`` checks the binding of the call."""
    n, k, rows = call.n, call.k, call.rows
    e = call.e1 - call.e0
    r0, r1 = call.r0, call.r1
    shape = (e, n, k) if op == "wgrad" else (rows, n if op == "fwd" else k)
    size = torch.empty((), dtype=dtype).element_size()
    word = ds.SENTINEL[dtype]
    table_all = torch.tensor(call.table, dtype=torch.int32, device=device)
    table = table_all[call.e0 : call.e1 + 1] if call.form == "L" else table_all
    state: dict[str, Any] = {}

    def operands(seed: int):
        gen = torch.Generator(device=device).manual_seed(seed)
        if op == "wgrad":
            a = torch.randn(rows, n, generator=gen, device=device).to(torch.bfloat16)
            b = torch.randn(rows, k, generator=gen, device=device).to(torch.bfloat16)
        else:
            cols = k if op == "fwd" else n
            a = torch.randn(rows, cols, generator=gen, device=device).to(torch.bfloat16)
            b = (torch.randn(call.e1, n, k, generator=gen, device=device) / k**0.5).to(
                torch.bfloat16
            )
            b = b[call.e0 : call.e1]
        start = None
        if accumulate:
            start = torch.randn(shape, generator=gen, device=device).to(dtype)
        return a, b, start

    def prepare(a, b, out):
        if op == "wgrad":
            extra = {"num_groups": e} if call.form == "L" else {}
            with ds.quiet():
                return P.prepare["wgrad"](
                    a, b, table, out=out, accumulate=accumulate, **extra
                )
        return P.prepare[op](a, b, table, out=out)

    def fresh(view: torch.Tensor, start: torch.Tensor | None) -> None:
        if start is not None:
            view.copy_(start)
        else:
            ds.fill_word(view, word)

    def draw(d) -> None:
        a, b, start = operands(d.seed)
        buffer = ds.sentinel((span(shape, layout, size),), dtype, device)
        view = out_in(buffer, shape, layout)
        fresh(view, start)
        launch = prepare(a, b, view)
        launch.launch()
        torch.cuda.synchronize(device)
        if op == "wgrad":
            d.op(
                OUTPUT_NAMES[op],
                view.clone(),
                op,
                a[r0:r1],
                b[r0:r1],
                call.sizes,
                start=start,
            )
        else:
            d.op(OUTPUT_NAMES[op], view[r0:r1].clone(), op, a[r0:r1], b, call.sizes)
        state.update(a=a, b=b, start=start, buffer=buffer, view=view, launch=launch)

    def then() -> None:
        a, b, start = state["a"], state["b"], state["start"]
        buffer, view, launch = state["buffer"], state["view"], state["launch"]
        record_property("binding", ds.launch_record(launch))
        record_property("copied", launch.copy_from is not None)
        if layout.name == "contig":
            assert launch.copy_from is None
        if accumulate and not layout.aligned(P.cb.ACC_ALIGN):
            assert launch.plan["accumulate"] == "composed"
        if bound is not None:
            bound(launch)
        got = view.clone()
        # every element of the buffer the call does not write keeps the sentinel
        mask = torch.zeros(buffer.numel(), dtype=torch.bool, device=device)
        inside = out_in(mask, shape, layout, size)
        if op == "wgrad":
            inside.fill_(True)
        else:
            inside[r0:r1] = True
        ds.assert_all_word(buffer[~mask], word, "elements the call does not write")
        # the bits of the same call into a contiguous out
        dense = torch.empty(shape, dtype=dtype, device=device)
        fresh(dense, start)
        contiguous = prepare(a, b, dense)
        contiguous.launch()
        torch.cuda.synchronize(device)
        # A 16-byte output twin gives the bits of its stage.  # O13MF(y16)
        sfx = P.cb.Y16_SUFFIX  # O13MF(y16)
        plain = tuple(s.removesuffix(sfx) for s in launch.stages)  # O13MF(y16)
        own = P.nondet and plain != contiguous.stages  # O13MF(y16)
        record_property("own_plan", own)
        if not own:
            ds.assert_same_bits(got, dense, "a contiguous out")
        # a second launch (no host synchronisation), then two replays of a CUDA graph that
        # captured the launch
        fresh(view, start)
        torch.cuda.synchronize(device)
        with ds.no_host_sync():
            launch.launch()
        torch.cuda.synchronize(device)
        ds.assert_same_bits(view, got, "a second launch")
        graph = torch.cuda.CUDAGraph()
        fresh(view, start)
        torch.cuda.synchronize(device)
        with torch.cuda.graph(graph):
            launch.launch()
        for replay in range(2):
            fresh(view, start)
            graph.replay()
            torch.cuda.synchronize(device)
            ds.assert_same_bits(view, got, f"graph replay {replay}")
        ds.assert_all_word(buffer[~mask], word, "after the replays")

    judge_draws(record_property, draw, seed=seed, then=then)


# ---------------------------------------------------------------------------
# GPU: program classes
# ---------------------------------------------------------------------------

#: The program classes of :func:`check_class`.
CLASSES = ("split_zeros", "k256t", "fwd_chunks", "dgrad_chunks")
#: The cases of :func:`check_class`: (class, out dtype, layout name).
CLASS_CASES = tuple(
    (cls, dtype, name)
    for cls, dtypes in (
        ("split_zeros", (torch.float32,)),
        ("k256t", (torch.bfloat16, torch.float32)),
        ("fwd_chunks", (torch.bfloat16,)),
        ("dgrad_chunks", (torch.bfloat16,)),
    )
    for dtype in dtypes
    for name in GPU_LAYOUTS
    if not cls.endswith("_chunks") or name != "expert16"
)
#: The calls :func:`_split_zeros_call` tries (rows per group, group counts), and the groups of ``k256t``
#: (an empty one among them).
CLASS_ROWS_PER_GROUP = (1024, 2048, 4096, 8192)
CLASS_GROUPS = (4, 8, 16)
K256T_SIZES = (1024, 0, 2048, 1024)


def class_case_id(case) -> str:
    cls, dtype, name = case
    return f"{cls}-{'bf16' if dtype == torch.bfloat16 else 'f32'}-{name}"


def _split_zeros_call(P: ds.Package, arch: str, sms: int, dtype) -> _Call | None:
    """The weight gradient of fewest multiply-adds on ``main_halves`` (forced) whose plan splits its tail
    and whose groups past the first ``used`` are empty, with ``used`` groups' tiles at least one wave of
    the clusters and fewer than the tiles of the full waves: the program stores those empty groups'
    exact zeros before the tail (``tail_splits > 1``; an fp32 build in vectors of 32 bytes).  Tried:
    :data:`CLASS_ROWS_PER_GROUP` rows over :data:`CLASS_GROUPS` groups, ``K`` of ``k512_main_halves``
    and ``N = 256 * b`` (``b <= 48``) within the 32-bit output span; None when none is one."""
    c = P.constants
    block_n, span = int(c["block_n"]), int(c["int32_elems"])
    best: tuple[int, _Call] | None = None
    for groups, per_rows, k in itertools.product(
        CLASS_GROUPS, CLASS_ROWS_PER_GROUP, ds.form_ks(P, "k512_main_halves")
    ):
        sum_m = per_rows * groups
        for blocks in range(1, 49):
            n = 256 * blocks
            if groups * n * k > span or (best and sum_m * n * k >= best[0]):
                break
            stage, plan = ds.wgrad_plan(P, arch, sms, sum_m, groups, n, k, dtype)
            if stage != "main_halves" or plan["tail_splits"] < 2:
                continue
            clusters = plan["clusters"]
            per_group = (n // block_n) * (k // plan["tile_k"])
            full = groups * per_group - plan["num_tail"]
            used = next(
                (u for u in range(1, groups) if clusters <= u * per_group < full), None
            )
            if clusters > 128 or used is None:
                continue
            sizes = [sum_m // used] * used + [0] * (groups - used)
            sizes[0] += sum_m - sum(sizes)
            ends = list(itertools.accumulate(sizes))
            best = (
                sum_m * n * k,
                _Call(sizes, sum_m, n, k, ends, "E", 0, groups, 0, sum_m),
            )
    return None if best is None else best[1]


def _class_op(cls: str) -> str:
    return "wgrad" if cls in ("split_zeros", "k256t") else cls.split("_")[0]


def _class_call(monkeypatch, P: ds.Package, cls: str, arch: str, sms: int, dtype):
    """``(stage, call)`` of program class ``cls`` (:data:`CLASSES`) on ``arch`` with ``sms`` SMs, the host
    constants it forces set through ``monkeypatch``; a string (why) where ``arch`` has no such class."""
    op = _class_op(cls)
    c = P.constants
    if cls == "split_zeros":
        if ds.force_wgrad_form(monkeypatch, P, "k512_main_halves", arch) is None:
            return f"no main_halves on {arch}"
        call = _split_zeros_call(P, arch, sms, dtype)
        assert call is not None, ("no split_zeros shape", arch)
        return "main_halves", call
    if cls == "k256t":
        form = "k512_main_halves_k256t"
        if ds.force_wgrad_form(monkeypatch, P, form, arch) is None:
            return f"no main_halves_k256t on {arch}"
        sizes = list(K256T_SIZES)
        rows = sum(sizes)
        ends = list(itertools.accumulate(sizes))
        k = ds.form_k(P, form)
        return "main_halves_k256t", _Call(
            sizes, rows, 1024, k, ends, "E", 0, len(sizes), 0, rows
        )
    stage = ds.TS22_STAGE if arch in ds.ts22_arches(P, op) else "main_wide"
    if not ds.force_row_form(monkeypatch, P, op, stage, arch):
        return f"no {stage} {op} form on {arch}"
    if not P.jit.stage_served(P.jit.select_module(op, arch), stage, arch):
        return f"the {op} route serves no {stage} stage on {arch}"
    if arch not in c["wide_rows_archs"]:
        monkeypatch.setitem(c, "wide_rows_archs", [*c["wide_rows_archs"], arch])
    for key in ("rows64_stages", "rows64_main_bands"):
        if key in c:
            # no 64-bit row twin in place of the row chunks (a package that has them)
            monkeypatch.setitem(c, key, {})
    monkeypatch.setitem(c, "int32_elems", CHUNK_ROWS * CHUNK_COLS)
    sizes = list(CHUNK_SIZES)
    rows = sum(sizes) + CHUNK_TAIL
    ends = list(itertools.accumulate(sizes))
    n, k = (CHUNK_COLS, CHUNK_REDUCTION)
    if op == "dgrad":
        n, k = k, n
    return stage, _Call(sizes, rows, n, k, ends, "E", 0, len(sizes), 0, sum(sizes))


def _class_bound(
    P: ds.Package, cls: str, arch: str, stage: str, layout: OutLayout, dtype, launch
) -> int:
    """Check that ``launch`` binds class ``cls`` (its stage; a split tail; two or more row chunks of the
    stage) and copies exactly when ``out`` (``layout``) is less aligned than a stage it binds stores
    ``out`` on its plan (:func:`_needs`); that width.  A package with an off-32 alternative
    (``F32_OFF32_STAGES``) may bind it in place of ``main_halves`` for an fp32 ``out`` 16 bytes off 32."""
    off32 = getattr(P.cb, "F32_OFF32_STAGES", None)
    if cls == "split_zeros" and off32 is not None and launch.stages[0] != stage:
        alt = (off32.get(arch), P.cb.QUEUE_STAGE)
        assert launch.stages[0] in alt, (cls, arch, launch.stages)
        assert dtype == torch.float32, (cls, arch, dtype)
        assert layout.aligned(16) and not layout.aligned(32), (cls, arch, layout)
    else:
        assert launch.stages[0] == stage, (cls, arch, launch.stages)
        if cls == "split_zeros":
            assert launch.plan["tail_splits"] > 1, (cls, arch, launch.plan)
    if cls.endswith("_chunks"):
        chunks = launch.plan["row_chunks"]
        assert len(chunks) >= 2, (cls, arch, launch.plan)
        assert tuple(launch.stages) == (stage,) * len(chunks), (
            cls,
            arch,
            launch.stages,
        )
    need = _needs(P, launch, arch)
    copied = launch.copy_from is not None
    assert copied == (not layout.aligned(need)), (cls, arch, layout, need, copied)
    return need


def check_class(
    monkeypatch, P: ds.Package, cls: str, dtype, name: str, record_property
) -> None:
    """One program class of :data:`CLASSES` forced at a moderate shape (host constants: the stage, the
    32-bit span), its ``out`` of layout ``name``, as :func:`check_layout` checks a call; the call binds
    the class and copies exactly when ``out`` is less aligned than a stage it binds stores ``out`` on
    its plan (:func:`_class_bound`):

    * ``split_zeros``: the weight gradient's ``main_halves`` with a split tail over groups whose last
      ones are empty (:func:`_split_zeros_call`; an fp32 build stores those groups' zeros in vectors of
      32 bytes before the tail);
    * ``k256t``: the 512-wide k tile's ``main_halves_k256t`` (an architecture of ``k256_tail_archs``);
    * ``fwd_chunks`` / ``dgrad_chunks``: the wide stage (``main_wide_ts22`` where a rule of the
      architecture names the op, else ``main_wide``) in row chunks (``int32_elems`` lowered; no 64-bit
      row twin in their place)."""
    op = _class_op(cls)
    device = ds.require(P, op, out_dtype=dtype)
    arch = ds.arch_of(P, device)
    got = _class_call(monkeypatch, P, cls, arch, P.cb.sm_count(device), dtype)
    if isinstance(got, str):
        pytest.skip(got)
    stage, call = got
    layout = layout_named(name, dtype)

    def bound(launch) -> None:
        record_property("class", cls)
        need = _class_bound(P, cls, arch, stage, layout, dtype, launch)
        record_property("need", need)

    seed = 7300 + 10 * CLASSES.index(cls) + GPU_LAYOUTS.index(name)
    _check_draws(
        P, device, op, dtype, False, layout, call, seed, record_property, bound
    )
