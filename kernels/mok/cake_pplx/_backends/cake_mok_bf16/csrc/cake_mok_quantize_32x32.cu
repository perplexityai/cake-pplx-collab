/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Single-pass fused CUDA 32x32 MXFP8 routed-weight quantizer, coalesced E4M3
 * transposer, and MoK [E * R / 128, K / 128, 32, 16] UE8M0 scale-tile writer.
 *
 * Supports contiguous BF16 and FP32 [E, M, N] inputs (M, N multiples of 128;
 * FP32 inputs round to BF16 in registers before the 32x32 recipe), and three
 * phase-selective output modes:
 *   mode = 0 ("forward"):    writes (data, scales) only
 *   mode = 1 ("transposed"): writes (data_t, scales_t) only
 *   mode = 2 ("both"):       writes (data, scales, data_t, scales_t) in one pass
 *
 * Byte-for-byte identical to mxfp8._quantize_square_torch across normal,
 * subnormal, zero, +/-Inf, and NaN blocks.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/c_api.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#include <cstdint>

namespace cake_mok_quantize_32x32 {

static __device__ __forceinline__ uint16_t bf16x2_to_e4m3x2(uint32_t pair) {
  uint16_t out;
#if defined(__CUDACC_VER_MAJOR__) &&                                              \
    (__CUDACC_VER_MAJOR__ > 13 ||                                                 \
     (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) &&                \
    defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(out) : "r"(pair));
#else
  const float lo = __uint_as_float(pair << 16);
  const float hi = __uint_as_float(pair & 0xFFFF0000u);
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
#endif
  return out;
}

static __device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

static __device__ __forceinline__ uint32_t f32x2_to_bf16x2(float f0, float f1) {
  __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(f0, f1));
  return *reinterpret_cast<const uint32_t*>(&b2);
}

static __device__ __forceinline__ uint32_t compute_ue8m0_byte(uint32_t max_abs, uint32_t has_nan) {
  if (has_nan) {
    return 254u;
  }
  const float amax = __uint_as_float(max_abs << 16);
  const float prod = __fmul_rn(amax, 0.002232142857f);
  const float scale = prod < 1e-12f ? 1e-12f : prod;
  const uint32_t bits = __float_as_uint(scale);
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  uint32_t byte = exp + (mant != 0u ? 1u : 0u);
  if (byte > 254u) {
    byte = 254u;
  }
  return byte;
}

static __device__ __forceinline__ void st_global_cs_u2(void* ptr, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" : : "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

static __device__ __forceinline__ void st_global_cs_u4(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// 1 CTA = 128 x 128 super-tile (4 x 4 blocks of 32 x 32), 4 warps = 128 threads.
// Warp w (0..3) owns the 32-row strip m0 + [0..31] and loops nb = 0..3 across the 128 cols.
// Lane l (0..31): lr = l >> 2 (0..7), lc = (l & 3) * 8 (0, 8, 16, 24).
// Across g = 0..3, lane l holds 4 rows x 8 cols = 32 elements of the 32 x 32 block in registers.
template <bool IS_FP32, bool NEED_NORMAL, bool NEED_TRANSPOSED>
__global__ __launch_bounds__(128, 4) void kernel_quantize_32x32(
    const void* __restrict__ src_ptr,
    uint8_t* __restrict__ data_out,
    uint8_t* __restrict__ scales_out,
    uint8_t* __restrict__ data_t_out,
    uint8_t* __restrict__ scales_t_out,
    int64_t M,
    int64_t N) {
  __shared__ uint8_t sbytes[4][4];
  // 32-bit aligned padded 32 x 36 bytes per warp (9 u32 words/row -> bank stride 9, gcd(9,32)=1 -> 0 bank conflicts!).
  __shared__ uint32_t tbuf[NEED_TRANSPOSED ? 4 : 1][32][9];

  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lr = lane >> 2;
  const int lc = (lane & 3) * 8;
  const int lc_w = (lane & 3) * 2;

  const int64_t tile_n = blockIdx.x;
  const int64_t tile_m = blockIdx.y;
  const int64_t e = blockIdx.z;
  const int64_t m0 = tile_m * 128 + w * 32;
  const int64_t e_base = e * M * N;

  const uint16_t* __restrict__ src_bf16 = static_cast<const uint16_t*>(src_ptr);
  const float* __restrict__ src_f32 = static_cast<const float*>(src_ptr);

  #pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int64_t n0 = tile_n * 128 + nb * 32;
    uint32_t raw[4][4];  // [g][pair]: 4 rows x 4 bf16x2 pairs = 32 BF16 values
    uint32_t max_abs = 0u;
    uint32_t has_nan = 0u;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int64_t r = g * 8 + lr;
      const int64_t idx = e_base + (m0 + r) * N + (n0 + lc);
      if constexpr (IS_FP32) {
        const float4 f_lo = *reinterpret_cast<const float4*>(src_f32 + idx);
        const float4 f_hi = *reinterpret_cast<const float4*>(src_f32 + idx + 4);
        raw[g][0] = f32x2_to_bf16x2(f_lo.x, f_lo.y);
        raw[g][1] = f32x2_to_bf16x2(f_lo.z, f_lo.w);
        raw[g][2] = f32x2_to_bf16x2(f_hi.x, f_hi.y);
        raw[g][3] = f32x2_to_bf16x2(f_hi.z, f_hi.w);
      } else {
        const uint4 v = *reinterpret_cast<const uint4*>(src_bf16 + idx);
        raw[g][0] = v.x;
        raw[g][1] = v.y;
        raw[g][2] = v.z;
        raw[g][3] = v.w;
      }
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t a0 = raw[g][p] & 0x7FFFu;
        const uint32_t a1 = (raw[g][p] >> 16) & 0x7FFFu;
        if (a0 > 0x7F80u || a1 > 0x7F80u) {
          has_nan = 1u;
        }
        max_abs = max(max_abs, max(a0, a1));
      }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = max(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, off));
      has_nan |= __shfl_xor_sync(0xffffffffu, has_nan, off);
    }

    const uint32_t byte = compute_ue8m0_byte(max_abs, has_nan);
    if (lane == 0) {
      sbytes[w][nb] = static_cast<uint8_t>(byte);
    }
    const uint32_t inv_lane = ((254u - byte) << 7) & 0xFFFFu;
    const uint32_t inv_pair = inv_lane | (inv_lane << 16);

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint16_t e0 = bf16x2_to_e4m3x2(mul_bf16x2(raw[g][0], inv_pair));
      const uint16_t e1 = bf16x2_to_e4m3x2(mul_bf16x2(raw[g][1], inv_pair));
      const uint16_t e2 = bf16x2_to_e4m3x2(mul_bf16x2(raw[g][2], inv_pair));
      const uint16_t e3 = bf16x2_to_e4m3x2(mul_bf16x2(raw[g][3], inv_pair));
      const uint2 packed = make_uint2(uint32_t(e0) | (uint32_t(e1) << 16),
                                      uint32_t(e2) | (uint32_t(e3) << 16));
      const int r = g * 8 + lr;
      if constexpr (NEED_NORMAL) {
        const int64_t dst_idx = e_base + (m0 + r) * N + (n0 + lc);
        st_global_cs_u2(data_out + dst_idx, packed);
      }
      if constexpr (NEED_TRANSPOSED) {
        tbuf[w][r][lc_w + 0] = packed.x;
        tbuf[w][r][lc_w + 1] = packed.y;
      }
    }

    if constexpr (NEED_TRANSPOSED) {
      __syncwarp();
      const uint8_t* tbytes = reinterpret_cast<const uint8_t*>(&tbuf[w][0][0]);
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int tc = g * 8 + lr;
        const uint32_t w0 = uint32_t(tbytes[(lc + 0) * 36 + tc]) |
                            (uint32_t(tbytes[(lc + 1) * 36 + tc]) << 8) |
                            (uint32_t(tbytes[(lc + 2) * 36 + tc]) << 16) |
                            (uint32_t(tbytes[(lc + 3) * 36 + tc]) << 24);
        const uint32_t w1 = uint32_t(tbytes[(lc + 4) * 36 + tc]) |
                            (uint32_t(tbytes[(lc + 5) * 36 + tc]) << 8) |
                            (uint32_t(tbytes[(lc + 6) * 36 + tc]) << 16) |
                            (uint32_t(tbytes[(lc + 7) * 36 + tc]) << 24);
        const int64_t dst_t_idx = e_base + (n0 + tc) * M + (m0 + lc);
        st_global_cs_u2(data_t_out + dst_t_idx, make_uint2(w0, w1));
      }
      __syncwarp();
    }
  }

  __syncthreads();

  const int64_t M_tiles = M >> 7;
  const int64_t N_tiles = N >> 7;
  if constexpr (NEED_NORMAL) {
    if (w == 0) {
      uint4 row_bytes;
      row_bytes.x = uint32_t(sbytes[0][0]) | (uint32_t(sbytes[0][1]) << 8) |
                    (uint32_t(sbytes[0][2]) << 16) | (uint32_t(sbytes[0][3]) << 24);
      row_bytes.y = uint32_t(sbytes[1][0]) | (uint32_t(sbytes[1][1]) << 8) |
                    (uint32_t(sbytes[1][2]) << 16) | (uint32_t(sbytes[1][3]) << 24);
      row_bytes.z = uint32_t(sbytes[2][0]) | (uint32_t(sbytes[2][1]) << 8) |
                    (uint32_t(sbytes[2][2]) << 16) | (uint32_t(sbytes[2][3]) << 24);
      row_bytes.w = uint32_t(sbytes[3][0]) | (uint32_t(sbytes[3][1]) << 8) |
                    (uint32_t(sbytes[3][2]) << 16) | (uint32_t(sbytes[3][3]) << 24);
      const int64_t tile_off = ((e * M_tiles + tile_m) * N_tiles + tile_n) * 512;
      st_global_cs_u4(scales_out + tile_off + lane * 16, row_bytes);
    }
  }
  if constexpr (NEED_TRANSPOSED) {
    if (w == 1) {
      uint4 row_bytes_t;
      row_bytes_t.x = uint32_t(sbytes[0][0]) | (uint32_t(sbytes[1][0]) << 8) |
                      (uint32_t(sbytes[2][0]) << 16) | (uint32_t(sbytes[3][0]) << 24);
      row_bytes_t.y = uint32_t(sbytes[0][1]) | (uint32_t(sbytes[1][1]) << 8) |
                      (uint32_t(sbytes[2][1]) << 16) | (uint32_t(sbytes[3][1]) << 24);
      row_bytes_t.z = uint32_t(sbytes[0][2]) | (uint32_t(sbytes[1][2]) << 8) |
                      (uint32_t(sbytes[2][2]) << 16) | (uint32_t(sbytes[3][2]) << 24);
      row_bytes_t.w = uint32_t(sbytes[0][3]) | (uint32_t(sbytes[1][3]) << 8) |
                      (uint32_t(sbytes[2][3]) << 16) | (uint32_t(sbytes[3][3]) << 24);
      const int64_t tile_off_t = ((e * N_tiles + tile_n) * M_tiles + tile_m) * 512;
      st_global_cs_u4(scales_t_out + tile_off_t + lane * 16, row_bytes_t);
    }
  }
}

using tvm::ffi::TensorView;

static void* DataPtr(const TensorView& t) {
  return static_cast<char*>(t.data_ptr()) + t.byte_offset();
}

void Run(TensorView src,
         TensorView data_out,
         TensorView scales_out,
         TensorView data_t_out,
         TensorView scales_t_out,
         int64_t mode) {
  DLDevice dev = src.device();
  TVM_FFI_CHECK(dev.device_type == kDLCUDA, ValueError) << "src must be a CUDA tensor";
  TVM_FFI_CHECK(src.ndim() == 3, ValueError) << "src must be [E, M, N]";
  const int64_t E = src.size(0);
  const int64_t M = src.size(1);
  const int64_t N = src.size(2);
  TVM_FFI_CHECK(E > 0 && M > 0 && N > 0 && (M % 128 == 0) && (N % 128 == 0), ValueError)
      << "src [E, M, N] must have positive dims with M and N divisible by 128";
  TVM_FFI_CHECK(src.stride(2) == 1 && src.stride(1) == N && src.stride(0) == M * N, ValueError)
      << "src must be contiguous";
  const DLDataType dt = src.dtype();
  const bool is_bf16 = (dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1);
  const bool is_f32 = (dt.code == kDLFloat && dt.bits == 32 && dt.lanes == 1);
  TVM_FFI_CHECK(is_bf16 || is_f32, ValueError) << "src must be BF16 or FP32";
  TVM_FFI_CHECK(mode == 0 || mode == 1 || mode == 2, ValueError) << "mode must be 0, 1, or 2";

  tvm::ffi::CUDADeviceGuard guard(dev.device_id);
  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(dev.device_type, dev.device_id));

  const dim3 grid(static_cast<unsigned>(N >> 7),
                  static_cast<unsigned>(M >> 7),
                  static_cast<unsigned>(E));
  const dim3 block(128, 1, 1);

  const void* s_ptr = DataPtr(src);
  uint8_t* d_ptr = static_cast<uint8_t*>(DataPtr(data_out));
  uint8_t* sc_ptr = static_cast<uint8_t*>(DataPtr(scales_out));
  uint8_t* dt_ptr = static_cast<uint8_t*>(DataPtr(data_t_out));
  uint8_t* sct_ptr = static_cast<uint8_t*>(DataPtr(scales_t_out));

  if (is_bf16) {
    if (mode == 0) {
      kernel_quantize_32x32<false, true, false><<<grid, block, 0, stream>>>(s_ptr, d_ptr, sc_ptr, dt_ptr, sct_ptr, M, N);
    } else if (mode == 1) {
      kernel_quantize_32x32<false, false, true><<<grid, block, 0, stream>>>(s_ptr, d_ptr, sc_ptr, dt_ptr, sct_ptr, M, N);
    } else {
      kernel_quantize_32x32<false, true, true><<<grid, block, 0, stream>>>(s_ptr, d_ptr, sc_ptr, dt_ptr, sct_ptr, M, N);
    }
  } else {
    if (mode == 0) {
      kernel_quantize_32x32<true, true, false><<<grid, block, 0, stream>>>(s_ptr, d_ptr, sc_ptr, dt_ptr, sct_ptr, M, N);
    } else if (mode == 1) {
      kernel_quantize_32x32<true, false, true><<<grid, block, 0, stream>>>(s_ptr, d_ptr, sc_ptr, dt_ptr, sct_ptr, M, N);
    } else {
      kernel_quantize_32x32<true, true, true><<<grid, block, 0, stream>>>(s_ptr, d_ptr, sc_ptr, dt_ptr, sct_ptr, M, N);
    }
  }
  cudaError_t err = cudaGetLastError();
  TVM_FFI_CHECK(err == cudaSuccess, RuntimeError)
      << "kernel_quantize_32x32 launch failed: " << cudaGetErrorString(err);
}

}  // namespace cake_mok_quantize_32x32

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, cake_mok_quantize_32x32::Run);
