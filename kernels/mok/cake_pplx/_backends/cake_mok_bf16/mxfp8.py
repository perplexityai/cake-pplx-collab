# Copyright 2026 Cursor Research
# Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch MoK MXFP8 quantization for caller-prequantized routed weights.

Recipe (MoK ``mxfp8_quantize``): 32 consecutive elements along the quantized
(K, last) dimension share one UE8M0 scale byte,
``round_up(max(amax * 0.002232142857f, 1e-12f))`` saturated to 254; data is
``cvt.rn.satfinite.e4m3(x * 2**(127 - byte))``. Scale tiles cover 128 rows x
128 K, stored as ``[rows // 128, K // 128, 32, 16]`` bytes with byte
``(row % 32) * 16 + (row // 32) * 4 + k_block`` (tensor-core scale layout);
experts are concatenated along the first dimension.

Every layout is quantized with PyTorch operations (no Triton dependency) on
the BF16 input, without an FP32 copy: the block maximum of ``|x|`` is exact in
BF16, and ``x * 2**(127 - byte)`` is exact in BF16 (a power-of-two factor of a
BF16 value, at most 448 in magnitude; a product below the BF16 normal range
is below the smallest E4M3 value either way), so the bytes equal those of the
FP32 form of the recipe. The transposed layout takes its 32-element blocks
along M of the input as stored and transposes the E4M3 result.

Routed weights have two block shapes. ``"1x32"`` (default) is the recipe
above in each layout. ``"32x32"`` gives each 32 x 32 block of a weight one
byte, the recipe's byte of the block's largest magnitude, and converts every
element of the block with it: ``data`` holds those codes and ``data_t`` is
``data`` transposed (the same codes), so both layouts dequantize to the same
values. ``scales`` and ``scales_t`` keep the tile layout above, each block's
byte repeated for its 32 rows (``scales``) or its 32 columns (``scales_t``).
"""

import functools
from pathlib import Path

import torch

_BLOCK = 32
# The FP32 ``1 / 448`` factor of the recipe.
_SCALE_FACTOR = 0.002232142857
# Temporaries of one quantization pass stay below this many bytes (at most four
# per element): experts are quantized together in chunks of this size.
_CHUNK_BYTES = 1 << 30
_QUANTIZE_32X32_SRC = Path(__file__).resolve().parent / "csrc" / "cake_mok_quantize_32x32.cu"
_DIRECTION_TO_MODE = {"forward": 0, "transposed": 1, "both": 2}
MXFP8_QUANTIZE_MODES = ("forward", "recompute", "backward", "both")
MXFP8_STACK_DIRECTIONS = ("forward", "transposed", "both")


@functools.lru_cache(maxsize=8)
def _load_quantize_32x32(capability):
    """Compile and cache the single-pass fused CUDA 32x32 weight quantizer for ``capability``."""
    from ._cake_pplx_jit import JitSpec

    major, minor = capability
    arch = f"sm_{major}{minor}a" if (major, minor) in ((10, 0), (10, 3), (10, 7)) else f"sm_{major}{minor}"
    spec = JitSpec(
        name=f"cake_mok_quantize_32x32_{arch}",
        sources=[_QUANTIZE_32X32_SRC],
        extra_cflags=[],
        extra_cuda_cflags=[f"-gencode=arch=compute_{arch.removeprefix('sm_')},code={arch}"],
        extra_ldflags=[],
        extra_include_paths=[],
        use_fast_math=False,
    )
    return spec.build_and_load()


@functools.cache
def _dummy_u8(device):
    """Single-byte placeholder for unused output slots in ``cake_mok_quantize_32x32``."""
    return torch.empty(1, dtype=torch.uint8, device=device)


def _quantize_square_cuda(matrices, direction="both"):
    """Single-pass fused CUDA 32x32 quantization of contiguous BF16 or FP32 ``[E, M, N]`` CUDA matrices."""
    if not matrices.is_contiguous():
        matrices = matrices.contiguous()
    experts, rows, cols = matrices.shape
    device = matrices.device
    mode = _DIRECTION_TO_MODE[direction]
    mod = _load_quantize_32x32(torch.cuda.get_device_capability(device))
    dummy = _dummy_u8(device)
    if mode in (0, 2):
        data = torch.empty((experts, rows, cols), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.empty((experts * (rows // 128), cols // 128, 32, 16), dtype=torch.uint8, device=device)
        d_arg, sc_arg = data.view(torch.uint8), scales
    else:
        data, scales = None, None
        d_arg, sc_arg = dummy, dummy
    if mode in (1, 2):
        data_t = torch.empty((experts, cols, rows), dtype=torch.float8_e4m3fn, device=device)
        scales_t = torch.empty((experts * (cols // 128), rows // 128, 32, 16), dtype=torch.uint8, device=device)
        dt_arg, sct_arg = data_t.view(torch.uint8), scales_t
    else:
        data_t, scales_t = None, None
        dt_arg, sct_arg = dummy, dummy
    mod.run(matrices, d_arg, sc_arg, dt_arg, sct_arg, mode)
    return data, scales, data_t, scales_t


@functools.cache
def _scale_factor(device):
    """The FP32 ``1 / 448`` factor of the recipe, created once per device."""
    return torch.tensor(_SCALE_FACTOR, dtype=torch.float32, device=device)


def _e8m0_round_up(scale):
    """FP32 -> UE8M0 byte, rounding toward +inf and saturating to 254."""
    bits = scale.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    byte = exponent + (mantissa != 0).to(torch.int32)
    return byte.clamp(max=254).to(torch.uint8)


def _amax_scales(amax):
    """UE8M0 bytes of the BF16 block maxima of ``|x|`` ``amax`` and the BF16
    factors ``2**(127 - byte)`` (0 for byte 254, which only a NaN or infinite
    block takes)."""
    scale = torch.clamp(amax.float() * _scale_factor(amax.device), min=1e-12)
    byte = _e8m0_round_up(scale)
    inverse = ((254 - byte.to(torch.int32)) << 23).view(torch.float32)
    return byte, inverse.to(torch.bfloat16)


def _block_scales(blocks, dim):
    """UE8M0 bytes of the 32-element blocks of BF16 ``blocks`` along ``dim`` and
    their BF16 factors (:func:`_amax_scales`). The block maximum of ``|x|``
    comes from the block's minimum and maximum; a NaN propagates."""
    low, high = torch.aminmax(blocks, dim=dim)
    return _amax_scales(torch.maximum(high, low.neg()))


def _scaled_codes(blocks, inverse):
    """E4M3 codes of BF16 ``blocks`` times the broadcast BF16 factors."""
    scaled = blocks * inverse
    scaled.clamp_(-448.0, 448.0)
    return scaled.to(torch.float8_e4m3fn)


def _scale_tiles(byte):
    """[E, R, K/32] bytes -> [E * R/128, K/128, 32, 16] tensor-core scale tiles."""
    experts, rows, kb = byte.shape
    tiles = byte.reshape(
        experts, rows // 128, 4, 32, kb // 4, 4
    )  # [e, rb, row//32, row%32, kt, kb%4]
    return tiles.permute(0, 1, 4, 3, 2, 5).reshape(
        experts * rows // 128, kb // 4, 32, 16
    )


def _quantize_layout_torch(matrices, transposed):
    """One layout of ``[E, M, N]`` matrices with PyTorch operations: experts are
    quantized together in chunks that bound the temporaries to
    ``_CHUNK_BYTES``; the result does not depend on the chunking. The
    transposed layout quantizes 32-element blocks along M of the input as
    stored and transposes the E4M3 codes and the scale bytes."""
    experts, rows, cols = matrices.shape
    chunk = max(1, _CHUNK_BYTES // (rows * cols * 4))
    shape = (experts, cols, rows) if transposed else (experts, rows, cols)
    data = torch.empty(shape, dtype=torch.float8_e4m3fn, device=matrices.device)
    scales = []
    for start in range(0, experts, chunk):
        part = matrices[start : start + chunk]
        count = part.shape[0]
        if transposed:
            blocks = part.reshape(count, rows // _BLOCK, _BLOCK, cols)
            byte, inverse = _block_scales(blocks, 2)
            codes = _scaled_codes(blocks, inverse[:, :, None, :])
            codes = codes.reshape(count, rows, cols)
            data[start : start + chunk] = codes.transpose(1, 2)
            byte = byte.transpose(1, 2).contiguous()
        else:
            blocks = part.reshape(count, rows, cols // _BLOCK, _BLOCK)
            byte, inverse = _block_scales(blocks, 3)
            codes = _scaled_codes(blocks, inverse[..., None])
            data[start : start + chunk] = codes.reshape(count, rows, cols)
        scales.append(_scale_tiles(byte))
    return data, torch.cat(scales)


def _square_chunk(part):
    """E4M3 codes ``[count, M, N]`` and UE8M0 bytes ``[count, M/32, N/32]`` of
    one chunk of BF16 ``[count, M, N]`` matrices with one byte per 32 x 32
    block: the recipe's byte of the block's largest magnitude (from the
    minima and maxima of its 32-element rows; a NaN propagates), every element
    of the block converted with it."""
    count, rows, cols = part.shape
    blocks = part.reshape(count, rows // _BLOCK, _BLOCK, cols // _BLOCK, _BLOCK)
    low, high = torch.aminmax(blocks, dim=4)
    amax = torch.maximum(high.amax(dim=2), low.amin(dim=2).neg())
    del low, high
    byte, inverse = _amax_scales(amax)
    codes = _scaled_codes(blocks, inverse[:, :, None, :, None])
    return codes.reshape(count, rows, cols), byte


def _quantize_square_torch(matrices):
    """``(data, scales, data_t, scales_t)`` of ``[E, M, N]`` matrices with one
    byte per 32 x 32 block (:func:`_square_chunk`): ``data_t`` is ``data``
    transposed, and the tiles repeat each block's byte for its 32 rows
    (``scales``) or its 32 columns (``scales_t``). Experts are quantized
    together in chunks that bound the temporaries to ``_CHUNK_BYTES``, as in
    :func:`_quantize_layout_torch`; the result does not depend on the
    chunking."""
    experts, rows, cols = matrices.shape
    chunk = max(1, _CHUNK_BYTES // (rows * cols * 4))
    options = dict(dtype=torch.float8_e4m3fn, device=matrices.device)
    data = torch.empty((experts, rows, cols), **options)
    data_t = torch.empty((experts, cols, rows), **options)
    scales, scales_t = [], []
    for start in range(0, experts, chunk):
        end = start + chunk
        codes, byte = _square_chunk(matrices[start:end])
        data[start:end] = codes
        data_t[start:end] = codes.transpose(1, 2)
        del codes
        scales.append(_scale_tiles(byte.repeat_interleave(_BLOCK, dim=1)))
        byte_t = byte.transpose(1, 2).repeat_interleave(_BLOCK, dim=1)
        scales_t.append(_scale_tiles(byte_t))
    return data, torch.cat(scales), data_t, torch.cat(scales_t)


def _check_matrices(x, *, allow_fp32=False):
    """The input checks of :func:`mxfp8_quantize`: BF16 (or FP32 when ``allow_fp32``) ``[M, N]`` or
    ``[E, M, N]`` with M and N positive multiples of 128."""
    allowed = (torch.bfloat16, torch.float32) if allow_fp32 else (torch.bfloat16,)
    if not isinstance(x, torch.Tensor) or x.dtype not in allowed:
        raise ValueError("x must be a BF16 or FP32 tensor" if allow_fp32 else "x must be a BF16 tensor")
    if x.ndim not in (2, 3) or any(size <= 0 for size in x.shape):
        raise ValueError("x must have positive shape (M, N) or (E, M, N)")
    if x.shape[-2] % 128 or x.shape[-1] % 128:
        raise ValueError("x M and N dimensions must be divisible by 128")


def _quantize_square_dispatch(matrices, direction="both"):
    """Quantize ``[E, M, N]`` BF16 or FP32 matrices with 32x32 blocks; uses the single-pass fused CUDA kernel on CUDA
    devices and falls back to PyTorch on CPU."""
    if matrices.is_cuda:
        return _quantize_square_cuda(matrices, direction=direction)
    bf16 = matrices.bfloat16() if matrices.dtype == torch.float32 else matrices
    data, scales, data_t, scales_t = _quantize_square_torch(bf16)
    if direction == "forward":
        return data, scales, None, None
    if direction == "transposed":
        return None, None, data_t, scales_t
    return data, scales, data_t, scales_t


def quantize_stack(weight, *, blocks="32x32", direction="both"):
    """Quantize one ``[M, N]`` or ``[E, M, N]`` routed-weight stack in the MoK MXFP8 recipe.

    ``blocks`` is ``"32x32"`` (accepts BF16 or FP32; single-pass fused CUDA kernel on GPU) or ``"1x32"`` (BF16).
    ``direction`` is ``"forward"`` -> ``(data, scales)``, ``"transposed"`` -> ``(data_t, scales_t)``, or
    ``"both"`` -> ``(data, scales, data_t, scales_t)``.
    """
    if not isinstance(direction, str):
        raise TypeError("direction must be a string")
    if direction not in MXFP8_STACK_DIRECTIONS:
        raise ValueError(f"direction must be one of {MXFP8_STACK_DIRECTIONS!r}, got {direction!r}")
    _check_matrices(weight, allow_fp32=(blocks == "32x32"))
    matrices = weight.unsqueeze(0) if weight.ndim == 2 else weight
    if blocks == "32x32":
        data, scales, data_t, scales_t = _quantize_square_dispatch(matrices, direction=direction)
    else:
        data, scales, data_t, scales_t = mxfp8_quantize(
            matrices,
            return_normal=direction in ("forward", "both"),
            return_transposed=direction in ("transposed", "both"),
        )
    if weight.ndim == 2:
        if data is not None:
            data = data[0]
        if data_t is not None:
            data_t = data_t[0]
    if direction == "forward":
        return data, scales
    if direction == "transposed":
        return data_t, scales_t
    return data, scales, data_t, scales_t


def mxfp8_quantize(x, return_normal=True, return_transposed=True):
    """MoK ``mxfp8_quantize`` for BF16 ``[M, N]`` or ``[E, M, N]`` matrices.

    Returns ``(fp8, scales, fp8_t, scales_t)``; entries not requested are
    ``None``. ``fp8`` is E4M3 with the input shape and ``scales`` is uint8
    ``[E * M // 128, N // 128, 32, 16]``; the transposed pair quantizes
    ``x.transpose(-1, -2)`` the same way. M and N must be multiples of 128.
    Each requested layout is quantized with PyTorch operations on the BF16
    input, experts in chunks that bound the temporaries; the bytes do not
    depend on the chunking.
    """
    _check_matrices(x)
    if type(return_normal) is not bool or type(return_transposed) is not bool:
        raise TypeError("return_normal and return_transposed must be booleans")
    if not return_normal and not return_transposed:
        raise ValueError("At least one quantized layout must be requested")
    matrices = x.unsqueeze(0) if x.ndim == 2 else x
    outputs = []
    for transposed in (False, True):
        if not (return_transposed if transposed else return_normal):
            outputs += [None, None]
            continue
        data, scales = _quantize_layout_torch(matrices, transposed)
        outputs += [data[0] if x.ndim == 2 else data, scales]
    return tuple(outputs)


def quantize_routed_weights(gate, up, down=None, blocks="1x32", mode="both"):
    """Prequantize routed expert weights in the MoK MXFP8 recipe.

    ``gate``/``up`` are ``[E, I, H]`` and ``down`` is ``[E, H, I]`` (optional when ``mode="recompute"``).
    ``blocks`` is ``"1x32"`` (BF16) or ``"32x32"`` (BF16 or FP32; single-pass fused CUDA kernel on GPU).
    ``mode`` selects the layouts materialized:
    - ``"both"`` (default): returns ``(forward_weights, backward_weights)``.
    - ``"forward"``: returns ``((g, gs), (u, us), (d, ds))`` (no transposed tensors).
    - ``"recompute"``: returns ``((g, gs), (u, us))`` (gate/up forward only, no ``down``, no transposes).
    - ``"backward"``: returns ``((g, gs, gt, gst), (u, us, ut, ust), (dt, dst))`` (no unused forward ``down``).
    """
    if not isinstance(mode, str):
        raise TypeError("mode must be a string")
    if mode not in MXFP8_QUANTIZE_MODES:
        raise ValueError(f"mode must be one of {MXFP8_QUANTIZE_MODES!r}, got {mode!r}")
    if mode == "recompute":
        if any(not isinstance(w, torch.Tensor) or w.ndim != 3 for w in (gate, up)) or gate.shape != up.shape:
            raise ValueError("Expected gate/up [E, I, H] weights")
        if blocks == "32x32":
            for w in (gate, up):
                _check_matrices(w, allow_fp32=True)
            qg = _quantize_square_dispatch(gate, direction="forward")
            qu = _quantize_square_dispatch(up, direction="forward")
        else:
            qg = mxfp8_quantize(gate, return_normal=True, return_transposed=False)
            qu = mxfp8_quantize(up, return_normal=True, return_transposed=False)
        return ((qg[0], qg[1]), (qu[0], qu[1]))
    if (
        any(not isinstance(w, torch.Tensor) or w.ndim != 3 for w in (gate, up, down))
        or gate.shape != up.shape
        or down.shape != (gate.shape[0], gate.shape[2], gate.shape[1])
    ):
        raise ValueError("Expected gate/up [E, I, H] and down [E, H, I] weights")
    if blocks == "32x32":
        for w in (gate, up, down):
            _check_matrices(w, allow_fp32=True)
        if mode == "forward":
            qg, qu, qd = (_quantize_square_dispatch(w, direction="forward") for w in (gate, up, down))
            return ((qg[0], qg[1]), (qu[0], qu[1]), (qd[0], qd[1]))
        if mode == "backward":
            qg = _quantize_square_dispatch(gate, direction="both")
            qu = _quantize_square_dispatch(up, direction="both")
            qd = _quantize_square_dispatch(down, direction="transposed")
            return (qg, qu, (qd[2], qd[3]))
        qg, qu, qd = (_quantize_square_dispatch(w, direction="both") for w in (gate, up, down))
    else:
        if mode == "forward":
            qg, qu, qd = (mxfp8_quantize(w, return_normal=True, return_transposed=False) for w in (gate, up, down))
            return ((qg[0], qg[1]), (qu[0], qu[1]), (qd[0], qd[1]))
        if mode == "backward":
            qg = mxfp8_quantize(gate, return_normal=True, return_transposed=True)
            qu = mxfp8_quantize(up, return_normal=True, return_transposed=True)
            qd = mxfp8_quantize(down, return_normal=False, return_transposed=True)
            return (qg, qu, (qd[2], qd[3]))
        qg, qu, qd = (mxfp8_quantize(w) for w in (gate, up, down))
    forward = ((qg[0], qg[1]), (qu[0], qu[1]), (qd[0], qd[1]))
    backward = (qg, qu, (qd[2], qd[3]))
    return forward, backward
