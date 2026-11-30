# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION
"""Output alignment of the ragged MoE grouped GEMM packages: the checks the deterministic and
the non-deterministic suites share
(``tests/experimental/test_cake_moe_grouped_gemm_{det,nondet}_train_alignment.py``).

A program stores ``out`` in vectors of up to 32 bytes.  The host reads the widest store of each
build from its kernel source (``cake_backend.build_store_bytes``) and prepares an overwrite whose
``out`` is less aligned than a bound stage needs into a contiguous scratch, which the launch copies
into ``out`` (``cake_backend`` module docstring, output alignment).

On the CPU:

* :func:`check_reader`: the source reader on written sources (conditions, PTX writes, C++ stores
  through a cast pointer) and on a written ``build.json`` entry;
* :func:`check_store_bytes`: every build of the package's ``build.json`` stores at a width the
  reader found in its source; each forward and data-gradient build stores 32 bytes, each
  accumulate build at most ``ACC_ALIGN``;
* :func:`check_rule`: per op, row-table form, architecture, shape and ``out`` layout of
  :data:`LAYOUTS` (meta tensors): the launch copies exactly when ``out`` is less aligned than a
  stage the host would bind into it needs; an aligned ``out`` binds as without the rule, a copied
  one as a contiguous ``out`` does;
* :func:`check_row_copy`: the row copy on CPU tensors: the rows of the row table hold the
  scratch's words, every other element of ``out`` keeps its word (an empty table range too).

On a GPU, :func:`check_layout`: per op (with the accumulating weight gradient), ``out`` dtype,
row-table form (``[E]``, and an ``m_indptr`` device slice whose first entry is above 0) and
``out`` layout of :data:`GPU_LAYOUTS` (in a :data:`~cake_moe_device_slice.SENTINEL` buffer):
judged against the naive BF16 tier over the family's draws; the bits of the same call into a
contiguous ``out``; every element of the buffer the call does not write keeps the sentinel; a
second launch and two replays of a CUDA graph that captured the launch give the same bits.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import Any

import torch

from tests.cake.test_helpers import cake_moe_device_slice as ds
from tests.cake.test_helpers.cake_moe_judge import OUTPUT_NAMES, judge_draws

ARCHES = ("sm_100a", "sm_103a", "sm_107a")
SMS = {"sm_100a": 148, "sm_103a": 152, "sm_107a": 212}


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


def check_reader(monkeypatch, tmp_path, P: ds.Package) -> None:
    """The reader on :data:`_SOURCE` and on written ``build.json`` entries."""
    cb = P.cb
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
    cb.build_store_bytes.cache_clear()
    try:
        got = {name: cb.build_store_bytes(name) for name in entries}
        missing = cb.build_store_bytes("not_an_entry")
    finally:
        cb.build_store_bytes.cache_clear()
    # the binding source is not read (a ``*_kernel.cu`` source is listed)
    assert got == {
        "bf16_sm_100a": 32,
        "f32_sm_103a": 16,
        "tile_sm_107a": 8,
        "f32_tile_sm_100a": 16,
    }, got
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


def check_store_bytes(P: ds.Package) -> None:
    """Every build of ``build.json`` stores at a width found in its source: a power of two from 4
    to ``C_STORE_MAX`` (no build falls back to it for want of a store); the forward and
    data-gradient builds store 32 bytes (``st.global.v8.b32``); an accumulate build at most
    ``ACC_ALIGN``, the alignment the accumulate route needs of ``out``."""
    cb = P.cb
    names = list(P.build.libraries_by_name())
    assert names
    widths = {name: cb.build_store_bytes(name) for name in names}
    bad = {n: w for n, w in widths.items() if w not in (4, 8, 16, 32)}
    assert not bad, bad
    seen = 0
    for name, stage, arch, op, library in _stage_builds(P):
        assert library in widths, (name, stage, arch, library)
        assert widths[library] == cb.stage_store_bytes(name, stage, arch)
        if op in ("fwd", "dgrad"):
            assert widths[library] == 32, (name, stage, arch, widths[library])
        if stage.endswith(cb.ACC_SUFFIX):
            assert widths[library] <= cb.ACC_ALIGN, (name, stage, arch)
        seen += 1
    assert seen > 0


# ---------------------------------------------------------------------------
# CPU: the rule
# ---------------------------------------------------------------------------


def _binding(launch) -> tuple:
    plan = repr(sorted(launch.plan.items()))
    return tuple(launch.stages), tuple(launch.bound_programs), plan


def _needs(P: ds.Package, launch, arch: str) -> int:
    """The widest store of the stages ``launch`` binds."""
    widths = [
        P.cb.stage_store_bytes(route, stage, arch)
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
    exactly when ``out`` is less aligned than the widest store of the stages the host binds into
    it without the rule (``_out_aligned`` forced true); an aligned ``out`` binds exactly as without
    the rule; a copied one binds as a contiguous ``out`` and copies (rows for ``fwd`` / ``dgrad``)."""
    ds.fake_device(monkeypatch, P, arch, SMS[arch])
    meta = torch.device("meta")
    cases = copied = 0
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
                    copied += 1
                    scratch = launch.copy_from
                    assert scratch is not None, what
                    assert scratch.is_contiguous() and scratch.shape == out.shape, what
                    assert scratch.dtype == out.dtype, what
                    assert (launch.row_copy is not None) == (op != "wgrad"), what
                    assert _binding(launch) == _binding(base), what
    assert cases > 0 and copied > 0, (cases, copied)


def check_anchors(monkeypatch, P: ds.Package, arch: str) -> None:
    """Facts of the shipped builds: an ``out`` off by two bytes (bf16) or four (fp32) is always
    copied, one 32-byte aligned never; a 16-byte aligned bf16 ``out`` of a forward or data gradient
    is copied (32-byte stores)."""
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
        for layout, want in (
            (OutLayout("off", base=size), True),
            (OutLayout("pitch", pitch=size), True),
            (OutLayout("off32", base=32), False),
            (OutLayout("pitch32", pitch=32), False),
            *(
                (
                    (OutLayout("off16", base=16), True),
                    (OutLayout("p16", pitch=16), True),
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
    layout = layout_named(name, dtype)
    sizes, r0, r1, table_list, e0, e1 = _gpu_case(op, form)
    rows = sum(GPU_SIZES) + GPU_TAIL
    n, k = GPU_N, GPU_K
    e = e1 - e0
    shape = (e, n, k) if op == "wgrad" else (rows, n if op == "fwd" else k)
    size = torch.empty((), dtype=dtype).element_size()
    word = ds.SENTINEL[dtype]
    table_all = torch.tensor(table_list, dtype=torch.int32, device=device)
    table = table_all[e0 : e1 + 1] if form == "L" else table_all
    state: dict[str, Any] = {}

    def operands(seed: int):
        gen = torch.Generator(device=device).manual_seed(seed)
        if op == "wgrad":
            a = torch.randn(rows, n, generator=gen, device=device).to(torch.bfloat16)
            b = torch.randn(rows, k, generator=gen, device=device).to(torch.bfloat16)
        else:
            cols = k if op == "fwd" else n
            a = torch.randn(rows, cols, generator=gen, device=device).to(torch.bfloat16)
            b = (torch.randn(e1, n, k, generator=gen, device=device) / k**0.5).to(
                torch.bfloat16
            )
            b = b[e0:e1]
        start = None
        if accumulate:
            start = torch.randn(shape, generator=gen, device=device).to(dtype)
        return a, b, start

    def prepare(a, b, out):
        if op == "wgrad":
            extra = {"num_groups": e} if form == "L" else {}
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
                sizes,
                start=start,
            )
        else:
            d.op(OUTPUT_NAMES[op], view[r0:r1].clone(), op, a[r0:r1], b, sizes)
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
        prepare(a, b, dense).launch()
        torch.cuda.synchronize(device)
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

    seed = 7100 + 10 * GPU_LAYOUTS.index(name) + (1 if form == "L" else 0)
    judge_draws(record_property, draw, seed=seed, then=then)
