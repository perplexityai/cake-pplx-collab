/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
#if defined(__CUDACC_RTC__) || defined(_MSC_VER)
typedef unsigned long long uint64_t;
#else
typedef unsigned long      uint64_t;
#endif
static_assert(sizeof(uint64_t) == 8, "Cake requires an LP64 CUDA host ABI");
typedef signed int         int32_t;
typedef short int          int16_t;
struct __align__(64) CakeTensorMap64 { uint64_t opaque[16]; };
static_assert(sizeof(CakeTensorMap64) == 128, "64-aligned tensor-map ABI size");
static_assert(alignof(CakeTensorMap64) == 64, "64-aligned tensor-map ABI alignment");

#if defined(__CUDACC_RTC__)
typedef struct __align__(128) { uint64_t opaque[16]; } CUtensorMap;
#else
#include <cuda.h>
#endif

static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap CUDA ABI must be 128 bytes");
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

#define LAUNCH_MIN_BLOCKS 2

#include <math_constants.h>


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)

__device__ __forceinline__ float2 fma_f32x2_rn_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_rmsnorm_det_train_5ad5f0962d5c5e8f63ac(__nv_bfloat16* __restrict__ g, __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ w, float* __restrict__ r, __nv_bfloat16* __restrict__ dx, float* __restrict__ dw, float* __restrict__ partial, unsigned int* __restrict__ counters, __nv_bfloat16* __restrict__ g_h, int T, int n_chunks, int rows_per_chunk, long long g_stride_p0, long long x_stride_p0, long long g_h_stride_p0)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
#if __CUDA_ARCH__ == 1000
    asm volatile("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; cvt.u32.u64 %0, smem_ptr; }" : "=r"(smem) : "l"(smem_raw));
    smem = make_warp_uniform(smem);
#else
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);
#endif

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    int* flags = reinterpret_cast<int*>(smem_raw + 0);
    const int flags_addr = smem + 0;
    float* dots = reinterpret_cast<float*>(smem_raw + 32);
    const int dots_addr = smem + 32;
    float* sums = reinterpret_cast<float*>(smem_raw + 96);
    const int sums_addr = smem + 96;
    float* dwbuf = reinterpret_cast<float*>(smem_raw + 96);
    const int dwbuf_addr = smem + 96;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    unsigned int nxt = 0;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    long long g_stride = g_stride_p0;
    long long x_stride = x_stride_p0;
    long long gh_stride = g_h_stride_p0;
    int rg = warp / 2;
    int tir = tid - rg * 64;
    alignas(8) unsigned int ww[8];
    {
        const uint4* _vptr_0 = reinterpret_cast<const uint4*>(w + (unsigned long long)(tir * 8));
        uint4* _vdst_0 = reinterpret_cast<uint4*>(&ww[0]);
        #pragma unroll
        for (int _blk = 0; _blk < 1; _blk++) {
            _vdst_0[_blk] = _vptr_0[_blk];
        }
    }
    {
        const uint4* _vptr_1 = reinterpret_cast<const uint4*>(w + (unsigned long long)((64 + tir) * 8));
        uint4* _vdst_1 = reinterpret_cast<uint4*>(&ww[4]);
        #pragma unroll
        for (int _blk = 0; _blk < 1; _blk++) {
            _vdst_1[_blk] = _vptr_1[_blk];
        }
    }
    alignas(8) float acc[16];
    acc[0] = 0.0f;
    acc[1] = 0.0f;
    acc[2] = 0.0f;
    acc[3] = 0.0f;
    acc[4] = 0.0f;
    acc[5] = 0.0f;
    acc[6] = 0.0f;
    acc[7] = 0.0f;
    acc[8] = 0.0f;
    acc[9] = 0.0f;
    acc[10] = 0.0f;
    acc[11] = 0.0f;
    acc[12] = 0.0f;
    acc[13] = 0.0f;
    acc[14] = 0.0f;
    acc[15] = 0.0f;
    int c = 0;
    int first_c = 0;
    alignas(8) unsigned int gw[8];
    alignas(8) unsigned int xw[8];
    alignas(8) unsigned int hw[1];
    alignas(8) float rr[1];
    alignas(8) float dot[1];
    int n_rows = (T + 3) / 4;
    int n_items = n_rows + 32;
    if (T == 1) {
        n_items = n_rows;
        n_items = 0;
        if ((int)bid == 0) {
            if (rg == 0) {
                unsigned long long g_base = 0ull * (unsigned long long)g_stride;
                unsigned long long x_base = 0ull * (unsigned long long)x_stride;
                rr[0] = r[0];
                {
                    const uint4* _vptr_2 = reinterpret_cast<const uint4*>(g + g_base + (unsigned long long)(tir * 8));
                    uint4* _vdst_2 = reinterpret_cast<uint4*>(&gw[0]);
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                            : "=r"(_vdst_2[_blk].x), "=r"(_vdst_2[_blk].y), "=r"(_vdst_2[_blk].z), "=r"(_vdst_2[_blk].w) : "l"((const void*)(_vptr_2 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                    }
                }
                {
                    const uint4* _vptr_3 = reinterpret_cast<const uint4*>(x + x_base + (unsigned long long)(tir * 8));
                    uint4* _vdst_3 = reinterpret_cast<uint4*>(&xw[0]);
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                            : "=r"(_vdst_3[_blk].x), "=r"(_vdst_3[_blk].y), "=r"(_vdst_3[_blk].z), "=r"(_vdst_3[_blk].w) : "l"((const void*)(_vptr_3 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                    }
                }
                {
                    const uint4* _vptr_4 = reinterpret_cast<const uint4*>(g + g_base + (unsigned long long)((64 + tir) * 8));
                    uint4* _vdst_4 = reinterpret_cast<uint4*>(&gw[4]);
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                            : "=r"(_vdst_4[_blk].x), "=r"(_vdst_4[_blk].y), "=r"(_vdst_4[_blk].z), "=r"(_vdst_4[_blk].w) : "l"((const void*)(_vptr_4 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                    }
                }
                {
                    const uint4* _vptr_5 = reinterpret_cast<const uint4*>(x + x_base + (unsigned long long)((64 + tir) * 8));
                    uint4* _vdst_5 = reinterpret_cast<uint4*>(&xw[4]);
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                            : "=r"(_vdst_5[_blk].x), "=r"(_vdst_5[_blk].y), "=r"(_vdst_5[_blk].z), "=r"(_vdst_5[_blk].w) : "l"((const void*)(_vptr_5 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                    }
                }
                float dq = 0.0f;
                dq = __fmaf_rn(__uint_as_float(gw[0] << 16) * __uint_as_float(ww[0] << 16), __uint_as_float(xw[0] << 16), dq);
                dq = __fmaf_rn(__uint_as_float(gw[0] & 4294901760u) * __uint_as_float(ww[0] & 4294901760u), __uint_as_float(xw[0] & 4294901760u), dq);
                dq = __fmaf_rn(__uint_as_float(gw[1] << 16) * __uint_as_float(ww[1] << 16), __uint_as_float(xw[1] << 16), dq);
                dq = __fmaf_rn(__uint_as_float(gw[1] & 4294901760u) * __uint_as_float(ww[1] & 4294901760u), __uint_as_float(xw[1] & 4294901760u), dq);
                dq = __fmaf_rn(__uint_as_float(gw[2] << 16) * __uint_as_float(ww[2] << 16), __uint_as_float(xw[2] << 16), dq);
                dq = __fmaf_rn(__uint_as_float(gw[2] & 4294901760u) * __uint_as_float(ww[2] & 4294901760u), __uint_as_float(xw[2] & 4294901760u), dq);
                dq = __fmaf_rn(__uint_as_float(gw[3] << 16) * __uint_as_float(ww[3] << 16), __uint_as_float(xw[3] << 16), dq);
                dq = __fmaf_rn(__uint_as_float(gw[3] & 4294901760u) * __uint_as_float(ww[3] & 4294901760u), __uint_as_float(xw[3] & 4294901760u), dq);
                dq = __fmaf_rn(__uint_as_float(gw[4] << 16) * __uint_as_float(ww[4] << 16), __uint_as_float(xw[4] << 16), dq);
                dq = __fmaf_rn(__uint_as_float(gw[4] & 4294901760u) * __uint_as_float(ww[4] & 4294901760u), __uint_as_float(xw[4] & 4294901760u), dq);
                dq = __fmaf_rn(__uint_as_float(gw[5] << 16) * __uint_as_float(ww[5] << 16), __uint_as_float(xw[5] << 16), dq);
                dq = __fmaf_rn(__uint_as_float(gw[5] & 4294901760u) * __uint_as_float(ww[5] & 4294901760u), __uint_as_float(xw[5] & 4294901760u), dq);
                dq = __fmaf_rn(__uint_as_float(gw[6] << 16) * __uint_as_float(ww[6] << 16), __uint_as_float(xw[6] << 16), dq);
                dq = __fmaf_rn(__uint_as_float(gw[6] & 4294901760u) * __uint_as_float(ww[6] & 4294901760u), __uint_as_float(xw[6] & 4294901760u), dq);
                dq = __fmaf_rn(__uint_as_float(gw[7] << 16) * __uint_as_float(ww[7] << 16), __uint_as_float(xw[7] << 16), dq);
                dq = __fmaf_rn(__uint_as_float(gw[7] & 4294901760u) * __uint_as_float(ww[7] & 4294901760u), __uint_as_float(xw[7] & 4294901760u), dq);
                float _warp_reduce_6 = dq;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_6 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_6, offset);
                dot[0] = _warp_reduce_6;
                if (lane == 0) {
                    dots[warp] = dot[0];
                }
                asm volatile("barrier.sync 1, 64;" ::: "memory");
                float tot = 0.0f;
                tot += dots[rg * 2];
                tot += dots[rg * 2 + 1];
                dot[0] = tot;
                float rq = rr[0];
                float cq = __fdiv_rn(dot[0], 1024.0f);
                float kx = rq * rq * rq * cq;
                float nkx = -kx;
                {
                    alignas(8) float out_0[8];
                    float g0_0 = __uint_as_float(gw[0] << 16);
                    float g1_0 = __uint_as_float(gw[0] & 4294901760u);
                    float x0_0 = __uint_as_float(xw[0] << 16);
                    float x1_0 = __uint_as_float(xw[0] & 4294901760u);
                    float y0_0 = __fmaf_rn(nkx, x0_0, rq * (g0_0 * __uint_as_float(ww[0] << 16)));
                    float y1_0 = __fmaf_rn(nkx, x1_0, rq * (g1_0 * __uint_as_float(ww[0] & 4294901760u)));
                    out_0[0] = y0_0;
                    out_0[1] = y1_0;
                    float g0_1 = __uint_as_float(gw[1] << 16);
                    float g1_1 = __uint_as_float(gw[1] & 4294901760u);
                    float x0_1 = __uint_as_float(xw[1] << 16);
                    float x1_1 = __uint_as_float(xw[1] & 4294901760u);
                    float y0_1 = __fmaf_rn(nkx, x0_1, rq * (g0_1 * __uint_as_float(ww[1] << 16)));
                    float y1_1 = __fmaf_rn(nkx, x1_1, rq * (g1_1 * __uint_as_float(ww[1] & 4294901760u)));
                    out_0[2] = y0_1;
                    out_0[3] = y1_1;
                    float g0_2 = __uint_as_float(gw[2] << 16);
                    float g1_2 = __uint_as_float(gw[2] & 4294901760u);
                    float x0_2 = __uint_as_float(xw[2] << 16);
                    float x1_2 = __uint_as_float(xw[2] & 4294901760u);
                    float y0_2 = __fmaf_rn(nkx, x0_2, rq * (g0_2 * __uint_as_float(ww[2] << 16)));
                    float y1_2 = __fmaf_rn(nkx, x1_2, rq * (g1_2 * __uint_as_float(ww[2] & 4294901760u)));
                    out_0[4] = y0_2;
                    out_0[5] = y1_2;
                    float g0_3 = __uint_as_float(gw[3] << 16);
                    float g1_3 = __uint_as_float(gw[3] & 4294901760u);
                    float x0_3 = __uint_as_float(xw[3] << 16);
                    float x1_3 = __uint_as_float(xw[3] & 4294901760u);
                    float y0_3 = __fmaf_rn(nkx, x0_3, rq * (g0_3 * __uint_as_float(ww[3] << 16)));
                    float y1_3 = __fmaf_rn(nkx, x1_3, rq * (g1_3 * __uint_as_float(ww[3] & 4294901760u)));
                    out_0[6] = y0_3;
                    out_0[7] = y1_3;
                    alignas(8) unsigned int packed_0[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(out_0[_lp*2 + 0], out_0[_lp*2+1 + 0]));
                        packed_0[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(dx + (0ull * 1024ull + (unsigned long long)(tir * 8)))[0] = reinterpret_cast<int4*>(packed_0)[0];
                    alignas(8) float out_1[8];
                    float g0_4 = __uint_as_float(gw[4] << 16);
                    float g1_4 = __uint_as_float(gw[4] & 4294901760u);
                    float x0_4 = __uint_as_float(xw[4] << 16);
                    float x1_4 = __uint_as_float(xw[4] & 4294901760u);
                    float y0_4 = __fmaf_rn(nkx, x0_4, rq * (g0_4 * __uint_as_float(ww[4] << 16)));
                    float y1_4 = __fmaf_rn(nkx, x1_4, rq * (g1_4 * __uint_as_float(ww[4] & 4294901760u)));
                    out_1[0] = y0_4;
                    out_1[1] = y1_4;
                    float g0_5 = __uint_as_float(gw[5] << 16);
                    float g1_5 = __uint_as_float(gw[5] & 4294901760u);
                    float x0_5 = __uint_as_float(xw[5] << 16);
                    float x1_5 = __uint_as_float(xw[5] & 4294901760u);
                    float y0_5 = __fmaf_rn(nkx, x0_5, rq * (g0_5 * __uint_as_float(ww[5] << 16)));
                    float y1_5 = __fmaf_rn(nkx, x1_5, rq * (g1_5 * __uint_as_float(ww[5] & 4294901760u)));
                    out_1[2] = y0_5;
                    out_1[3] = y1_5;
                    float g0_6 = __uint_as_float(gw[6] << 16);
                    float g1_6 = __uint_as_float(gw[6] & 4294901760u);
                    float x0_6 = __uint_as_float(xw[6] << 16);
                    float x1_6 = __uint_as_float(xw[6] & 4294901760u);
                    float y0_6 = __fmaf_rn(nkx, x0_6, rq * (g0_6 * __uint_as_float(ww[6] << 16)));
                    float y1_6 = __fmaf_rn(nkx, x1_6, rq * (g1_6 * __uint_as_float(ww[6] & 4294901760u)));
                    out_1[4] = y0_6;
                    out_1[5] = y1_6;
                    float g0_7 = __uint_as_float(gw[7] << 16);
                    float g1_7 = __uint_as_float(gw[7] & 4294901760u);
                    float x0_7 = __uint_as_float(xw[7] << 16);
                    float x1_7 = __uint_as_float(xw[7] & 4294901760u);
                    float y0_7 = __fmaf_rn(nkx, x0_7, rq * (g0_7 * __uint_as_float(ww[7] << 16)));
                    float y1_7 = __fmaf_rn(nkx, x1_7, rq * (g1_7 * __uint_as_float(ww[7] & 4294901760u)));
                    out_1[6] = y0_7;
                    out_1[7] = y1_7;
                    alignas(8) unsigned int packed_1[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(out_1[_lp*2 + 0], out_1[_lp*2+1 + 0]));
                        packed_1[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(dx + (0ull * 1024ull + (unsigned long long)((64 + tir) * 8)))[0] = reinterpret_cast<int4*>(packed_1)[0];
                }
                float2 rr2 = make_float2(rr[0], rr[0]);
                alignas(8) float o4_0[4];
                o4_0[0] = 0.0f;
                o4_0[1] = 0.0f;
                o4_0[2] = 0.0f;
                o4_0[3] = 0.0f;
                float2 _f32x2_mul_a_7 = make_float2(__uint_as_float(gw[0] << 16), __uint_as_float(gw[0] & 4294901760u));
                float2 _f32x2_mul_b_8 = make_float2(__uint_as_float(xw[0] << 16), __uint_as_float(xw[0] & 4294901760u));
                float2 gx;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx) : "l"(*(const unsigned long long*)&_f32x2_mul_a_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_8));
                float2 a = fma_f32x2_rn_noftz(gx, rr2, make_float2(o4_0[0], o4_0[1]));
                o4_0[0] = a.x;
                o4_0[1] = a.y;
                float2 _f32x2_mul_a_9 = make_float2(__uint_as_float(gw[1] << 16), __uint_as_float(gw[1] & 4294901760u));
                float2 _f32x2_mul_b_10 = make_float2(__uint_as_float(xw[1] << 16), __uint_as_float(xw[1] & 4294901760u));
                float2 gx_0;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_10));
                float2 a_0 = fma_f32x2_rn_noftz(gx_0, rr2, make_float2(o4_0[2], o4_0[3]));
                o4_0[2] = a_0.x;
                o4_0[3] = a_0.y;
                {
                    float4 _v4 = make_float4(o4_0[0 + 0], o4_0[0 + 1], o4_0[0 + 2], o4_0[0 + 3]);
                    *reinterpret_cast<float4*>(dw + tir * 8) = _v4;
                }
                alignas(8) float o4_1[4];
                o4_1[0] = 0.0f;
                o4_1[1] = 0.0f;
                o4_1[2] = 0.0f;
                o4_1[3] = 0.0f;
                float2 _f32x2_mul_a_11 = make_float2(__uint_as_float(gw[2] << 16), __uint_as_float(gw[2] & 4294901760u));
                float2 _f32x2_mul_b_12 = make_float2(__uint_as_float(xw[2] << 16), __uint_as_float(xw[2] & 4294901760u));
                float2 gx_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_12));
                float2 a_1 = fma_f32x2_rn_noftz(gx_1, rr2, make_float2(o4_1[0], o4_1[1]));
                o4_1[0] = a_1.x;
                o4_1[1] = a_1.y;
                float2 _f32x2_mul_a_13 = make_float2(__uint_as_float(gw[3] << 16), __uint_as_float(gw[3] & 4294901760u));
                float2 _f32x2_mul_b_14 = make_float2(__uint_as_float(xw[3] << 16), __uint_as_float(xw[3] & 4294901760u));
                float2 gx_2;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_14));
                float2 a_2 = fma_f32x2_rn_noftz(gx_2, rr2, make_float2(o4_1[2], o4_1[3]));
                o4_1[2] = a_2.x;
                o4_1[3] = a_2.y;
                {
                    float4 _v4 = make_float4(o4_1[0 + 0], o4_1[0 + 1], o4_1[0 + 2], o4_1[0 + 3]);
                    *reinterpret_cast<float4*>(dw + tir * 8 + 4) = _v4;
                }
                alignas(8) float o4_2[4];
                o4_2[0] = 0.0f;
                o4_2[1] = 0.0f;
                o4_2[2] = 0.0f;
                o4_2[3] = 0.0f;
                float2 _f32x2_mul_a_15 = make_float2(__uint_as_float(gw[4] << 16), __uint_as_float(gw[4] & 4294901760u));
                float2 _f32x2_mul_b_16 = make_float2(__uint_as_float(xw[4] << 16), __uint_as_float(xw[4] & 4294901760u));
                float2 gx_3;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_16));
                float2 a_3 = fma_f32x2_rn_noftz(gx_3, rr2, make_float2(o4_2[0], o4_2[1]));
                o4_2[0] = a_3.x;
                o4_2[1] = a_3.y;
                float2 _f32x2_mul_a_17 = make_float2(__uint_as_float(gw[5] << 16), __uint_as_float(gw[5] & 4294901760u));
                float2 _f32x2_mul_b_18 = make_float2(__uint_as_float(xw[5] << 16), __uint_as_float(xw[5] & 4294901760u));
                float2 gx_4;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_18));
                float2 a_4 = fma_f32x2_rn_noftz(gx_4, rr2, make_float2(o4_2[2], o4_2[3]));
                o4_2[2] = a_4.x;
                o4_2[3] = a_4.y;
                {
                    float4 _v4 = make_float4(o4_2[0 + 0], o4_2[0 + 1], o4_2[0 + 2], o4_2[0 + 3]);
                    *reinterpret_cast<float4*>(dw + (64 + tir) * 8) = _v4;
                }
                alignas(8) float o4_3[4];
                o4_3[0] = 0.0f;
                o4_3[1] = 0.0f;
                o4_3[2] = 0.0f;
                o4_3[3] = 0.0f;
                float2 _f32x2_mul_a_19 = make_float2(__uint_as_float(gw[6] << 16), __uint_as_float(gw[6] & 4294901760u));
                float2 _f32x2_mul_b_20 = make_float2(__uint_as_float(xw[6] << 16), __uint_as_float(xw[6] & 4294901760u));
                float2 gx_5;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_20));
                float2 a_5 = fma_f32x2_rn_noftz(gx_5, rr2, make_float2(o4_3[0], o4_3[1]));
                o4_3[0] = a_5.x;
                o4_3[1] = a_5.y;
                float2 _f32x2_mul_a_21 = make_float2(__uint_as_float(gw[7] << 16), __uint_as_float(gw[7] & 4294901760u));
                float2 _f32x2_mul_b_22 = make_float2(__uint_as_float(xw[7] << 16), __uint_as_float(xw[7] & 4294901760u));
                float2 gx_6;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_22));
                float2 a_6 = fma_f32x2_rn_noftz(gx_6, rr2, make_float2(o4_3[2], o4_3[3]));
                o4_3[2] = a_6.x;
                o4_3[3] = a_6.y;
                {
                    float4 _v4 = make_float4(o4_3[0 + 0], o4_3[0 + 1], o4_3[0 + 2], o4_3[0 + 3]);
                    *reinterpret_cast<float4*>(dw + (64 + tir) * 8 + 4) = _v4;
                }
            }
        }
    }
    if (n_items > 0) {
        #pragma unroll 1
        for (int k = 0; k < n_rows + 32; k++) {
            int it = (int)bid + k * (int)gridDim.x;
            if (it >= n_items) {
                break;
            }
            if (it < n_rows) {
                int row = it * 4 + rg;
                int _min_23 = ((row) < (T - 1) ? (row) : (T - 1));
                unsigned long long g_base_1 = (unsigned long long)_min_23 * (unsigned long long)g_stride;
                int _min_24 = ((row) < (T - 1) ? (row) : (T - 1));
                unsigned long long x_base_1 = (unsigned long long)_min_24 * (unsigned long long)x_stride;
                int _min_25 = ((row) < (T - 1) ? (row) : (T - 1));
                rr[0] = r[_min_25];
                {
                    const uint4* _vptr_26 = reinterpret_cast<const uint4*>(g + g_base_1 + (unsigned long long)(tir * 8));
                    uint4* _vdst_26 = reinterpret_cast<uint4*>(&gw[0]);
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                            : "=r"(_vdst_26[_blk].x), "=r"(_vdst_26[_blk].y), "=r"(_vdst_26[_blk].z), "=r"(_vdst_26[_blk].w) : "l"((const void*)(_vptr_26 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                    }
                }
                {
                    const uint4* _vptr_27 = reinterpret_cast<const uint4*>(x + x_base_1 + (unsigned long long)(tir * 8));
                    uint4* _vdst_27 = reinterpret_cast<uint4*>(&xw[0]);
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                            : "=r"(_vdst_27[_blk].x), "=r"(_vdst_27[_blk].y), "=r"(_vdst_27[_blk].z), "=r"(_vdst_27[_blk].w) : "l"((const void*)(_vptr_27 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                    }
                }
                {
                    const uint4* _vptr_28 = reinterpret_cast<const uint4*>(g + g_base_1 + (unsigned long long)((64 + tir) * 8));
                    uint4* _vdst_28 = reinterpret_cast<uint4*>(&gw[4]);
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                            : "=r"(_vdst_28[_blk].x), "=r"(_vdst_28[_blk].y), "=r"(_vdst_28[_blk].z), "=r"(_vdst_28[_blk].w) : "l"((const void*)(_vptr_28 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                    }
                }
                {
                    const uint4* _vptr_29 = reinterpret_cast<const uint4*>(x + x_base_1 + (unsigned long long)((64 + tir) * 8));
                    uint4* _vdst_29 = reinterpret_cast<uint4*>(&xw[4]);
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                            : "=r"(_vdst_29[_blk].x), "=r"(_vdst_29[_blk].y), "=r"(_vdst_29[_blk].z), "=r"(_vdst_29[_blk].w) : "l"((const void*)(_vptr_29 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                    }
                }
                float dq_1 = 0.0f;
                dq_1 = __fmaf_rn(__uint_as_float(gw[0] << 16) * __uint_as_float(ww[0] << 16), __uint_as_float(xw[0] << 16), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[0] & 4294901760u) * __uint_as_float(ww[0] & 4294901760u), __uint_as_float(xw[0] & 4294901760u), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[1] << 16) * __uint_as_float(ww[1] << 16), __uint_as_float(xw[1] << 16), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[1] & 4294901760u) * __uint_as_float(ww[1] & 4294901760u), __uint_as_float(xw[1] & 4294901760u), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[2] << 16) * __uint_as_float(ww[2] << 16), __uint_as_float(xw[2] << 16), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[2] & 4294901760u) * __uint_as_float(ww[2] & 4294901760u), __uint_as_float(xw[2] & 4294901760u), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[3] << 16) * __uint_as_float(ww[3] << 16), __uint_as_float(xw[3] << 16), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[3] & 4294901760u) * __uint_as_float(ww[3] & 4294901760u), __uint_as_float(xw[3] & 4294901760u), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[4] << 16) * __uint_as_float(ww[4] << 16), __uint_as_float(xw[4] << 16), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[4] & 4294901760u) * __uint_as_float(ww[4] & 4294901760u), __uint_as_float(xw[4] & 4294901760u), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[5] << 16) * __uint_as_float(ww[5] << 16), __uint_as_float(xw[5] << 16), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[5] & 4294901760u) * __uint_as_float(ww[5] & 4294901760u), __uint_as_float(xw[5] & 4294901760u), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[6] << 16) * __uint_as_float(ww[6] << 16), __uint_as_float(xw[6] << 16), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[6] & 4294901760u) * __uint_as_float(ww[6] & 4294901760u), __uint_as_float(xw[6] & 4294901760u), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[7] << 16) * __uint_as_float(ww[7] << 16), __uint_as_float(xw[7] << 16), dq_1);
                dq_1 = __fmaf_rn(__uint_as_float(gw[7] & 4294901760u) * __uint_as_float(ww[7] & 4294901760u), __uint_as_float(xw[7] & 4294901760u), dq_1);
                float _warp_reduce_30 = dq_1;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_30 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_30, offset);
                dot[0] = _warp_reduce_30;
                if (lane == 0) {
                    dots[(k & 1) * 8 + warp] = dot[0];
                }
                __syncthreads();
                float tot_1 = 0.0f;
                tot_1 += dots[(k & 1) * 8 + rg * 2];
                tot_1 += dots[(k & 1) * 8 + rg * 2 + 1];
                dot[0] = tot_1;
                float rq_1 = rr[0];
                float cq_1 = __fdiv_rn(dot[0], 1024.0f);
                float kx_1 = rq_1 * rq_1 * rq_1 * cq_1;
                float nkx_1 = -kx_1;
                if (row < T) {
                    alignas(8) float out_2[8];
                    float g0_8 = __uint_as_float(gw[0] << 16);
                    float g1_8 = __uint_as_float(gw[0] & 4294901760u);
                    float x0_8 = __uint_as_float(xw[0] << 16);
                    float x1_8 = __uint_as_float(xw[0] & 4294901760u);
                    float y0_8 = __fmaf_rn(nkx_1, x0_8, rq_1 * (g0_8 * __uint_as_float(ww[0] << 16)));
                    float y1_8 = __fmaf_rn(nkx_1, x1_8, rq_1 * (g1_8 * __uint_as_float(ww[0] & 4294901760u)));
                    out_2[0] = y0_8;
                    out_2[1] = y1_8;
                    float g0_9 = __uint_as_float(gw[1] << 16);
                    float g1_9 = __uint_as_float(gw[1] & 4294901760u);
                    float x0_9 = __uint_as_float(xw[1] << 16);
                    float x1_9 = __uint_as_float(xw[1] & 4294901760u);
                    float y0_9 = __fmaf_rn(nkx_1, x0_9, rq_1 * (g0_9 * __uint_as_float(ww[1] << 16)));
                    float y1_9 = __fmaf_rn(nkx_1, x1_9, rq_1 * (g1_9 * __uint_as_float(ww[1] & 4294901760u)));
                    out_2[2] = y0_9;
                    out_2[3] = y1_9;
                    float g0_10 = __uint_as_float(gw[2] << 16);
                    float g1_10 = __uint_as_float(gw[2] & 4294901760u);
                    float x0_10 = __uint_as_float(xw[2] << 16);
                    float x1_10 = __uint_as_float(xw[2] & 4294901760u);
                    float y0_10 = __fmaf_rn(nkx_1, x0_10, rq_1 * (g0_10 * __uint_as_float(ww[2] << 16)));
                    float y1_10 = __fmaf_rn(nkx_1, x1_10, rq_1 * (g1_10 * __uint_as_float(ww[2] & 4294901760u)));
                    out_2[4] = y0_10;
                    out_2[5] = y1_10;
                    float g0_11 = __uint_as_float(gw[3] << 16);
                    float g1_11 = __uint_as_float(gw[3] & 4294901760u);
                    float x0_11 = __uint_as_float(xw[3] << 16);
                    float x1_11 = __uint_as_float(xw[3] & 4294901760u);
                    float y0_11 = __fmaf_rn(nkx_1, x0_11, rq_1 * (g0_11 * __uint_as_float(ww[3] << 16)));
                    float y1_11 = __fmaf_rn(nkx_1, x1_11, rq_1 * (g1_11 * __uint_as_float(ww[3] & 4294901760u)));
                    out_2[6] = y0_11;
                    out_2[7] = y1_11;
                    alignas(8) unsigned int packed_2[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(out_2[_lp*2 + 0], out_2[_lp*2+1 + 0]));
                        packed_2[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(dx + ((unsigned long long)row * 1024ull + (unsigned long long)(tir * 8)))[0] = reinterpret_cast<int4*>(packed_2)[0];
                    alignas(8) float out_3[8];
                    float g0_12 = __uint_as_float(gw[4] << 16);
                    float g1_12 = __uint_as_float(gw[4] & 4294901760u);
                    float x0_12 = __uint_as_float(xw[4] << 16);
                    float x1_12 = __uint_as_float(xw[4] & 4294901760u);
                    float y0_12 = __fmaf_rn(nkx_1, x0_12, rq_1 * (g0_12 * __uint_as_float(ww[4] << 16)));
                    float y1_12 = __fmaf_rn(nkx_1, x1_12, rq_1 * (g1_12 * __uint_as_float(ww[4] & 4294901760u)));
                    out_3[0] = y0_12;
                    out_3[1] = y1_12;
                    float g0_13 = __uint_as_float(gw[5] << 16);
                    float g1_13 = __uint_as_float(gw[5] & 4294901760u);
                    float x0_13 = __uint_as_float(xw[5] << 16);
                    float x1_13 = __uint_as_float(xw[5] & 4294901760u);
                    float y0_13 = __fmaf_rn(nkx_1, x0_13, rq_1 * (g0_13 * __uint_as_float(ww[5] << 16)));
                    float y1_13 = __fmaf_rn(nkx_1, x1_13, rq_1 * (g1_13 * __uint_as_float(ww[5] & 4294901760u)));
                    out_3[2] = y0_13;
                    out_3[3] = y1_13;
                    float g0_14 = __uint_as_float(gw[6] << 16);
                    float g1_14 = __uint_as_float(gw[6] & 4294901760u);
                    float x0_14 = __uint_as_float(xw[6] << 16);
                    float x1_14 = __uint_as_float(xw[6] & 4294901760u);
                    float y0_14 = __fmaf_rn(nkx_1, x0_14, rq_1 * (g0_14 * __uint_as_float(ww[6] << 16)));
                    float y1_14 = __fmaf_rn(nkx_1, x1_14, rq_1 * (g1_14 * __uint_as_float(ww[6] & 4294901760u)));
                    out_3[4] = y0_14;
                    out_3[5] = y1_14;
                    float g0_15 = __uint_as_float(gw[7] << 16);
                    float g1_15 = __uint_as_float(gw[7] & 4294901760u);
                    float x0_15 = __uint_as_float(xw[7] << 16);
                    float x1_15 = __uint_as_float(xw[7] & 4294901760u);
                    float y0_15 = __fmaf_rn(nkx_1, x0_15, rq_1 * (g0_15 * __uint_as_float(ww[7] << 16)));
                    float y1_15 = __fmaf_rn(nkx_1, x1_15, rq_1 * (g1_15 * __uint_as_float(ww[7] & 4294901760u)));
                    out_3[6] = y0_15;
                    out_3[7] = y1_15;
                    alignas(8) unsigned int packed_3[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(out_3[_lp*2 + 0], out_3[_lp*2+1 + 0]));
                        packed_3[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(dx + ((unsigned long long)row * 1024ull + (unsigned long long)((64 + tir) * 8)))[0] = reinterpret_cast<int4*>(packed_3)[0];
                }
                if (T == 1) {
                    if (row < T) {
                        float2 rr2_1 = make_float2(rr[0], rr[0]);
                        alignas(8) float o4_4[4];
                        o4_4[0] = 0.0f;
                        o4_4[1] = 0.0f;
                        o4_4[2] = 0.0f;
                        o4_4[3] = 0.0f;
                        float2 _f32x2_mul_a_31 = make_float2(__uint_as_float(gw[0] << 16), __uint_as_float(gw[0] & 4294901760u));
                        float2 _f32x2_mul_b_32 = make_float2(__uint_as_float(xw[0] << 16), __uint_as_float(xw[0] & 4294901760u));
                        float2 gx_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_31), "l"(*(const unsigned long long*)&_f32x2_mul_b_32));
                        float2 a_7 = fma_f32x2_rn_noftz(gx_7, rr2_1, make_float2(o4_4[0], o4_4[1]));
                        o4_4[0] = a_7.x;
                        o4_4[1] = a_7.y;
                        float2 _f32x2_mul_a_33 = make_float2(__uint_as_float(gw[1] << 16), __uint_as_float(gw[1] & 4294901760u));
                        float2 _f32x2_mul_b_34 = make_float2(__uint_as_float(xw[1] << 16), __uint_as_float(xw[1] & 4294901760u));
                        float2 gx_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_33), "l"(*(const unsigned long long*)&_f32x2_mul_b_34));
                        float2 a_7_1 = fma_f32x2_rn_noftz(gx_7_1, rr2_1, make_float2(o4_4[2], o4_4[3]));
                        o4_4[2] = a_7_1.x;
                        o4_4[3] = a_7_1.y;
                        {
                            float4 _v4 = make_float4(o4_4[0 + 0], o4_4[0 + 1], o4_4[0 + 2], o4_4[0 + 3]);
                            *reinterpret_cast<float4*>(dw + tir * 8) = _v4;
                        }
                        alignas(8) float o4_5[4];
                        o4_5[0] = 0.0f;
                        o4_5[1] = 0.0f;
                        o4_5[2] = 0.0f;
                        o4_5[3] = 0.0f;
                        float2 _f32x2_mul_a_35 = make_float2(__uint_as_float(gw[2] << 16), __uint_as_float(gw[2] & 4294901760u));
                        float2 _f32x2_mul_b_36 = make_float2(__uint_as_float(xw[2] << 16), __uint_as_float(xw[2] & 4294901760u));
                        float2 gx_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_35), "l"(*(const unsigned long long*)&_f32x2_mul_b_36));
                        float2 a_8 = fma_f32x2_rn_noftz(gx_8, rr2_1, make_float2(o4_5[0], o4_5[1]));
                        o4_5[0] = a_8.x;
                        o4_5[1] = a_8.y;
                        float2 _f32x2_mul_a_37 = make_float2(__uint_as_float(gw[3] << 16), __uint_as_float(gw[3] & 4294901760u));
                        float2 _f32x2_mul_b_38 = make_float2(__uint_as_float(xw[3] << 16), __uint_as_float(xw[3] & 4294901760u));
                        float2 gx_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_37), "l"(*(const unsigned long long*)&_f32x2_mul_b_38));
                        float2 a_9 = fma_f32x2_rn_noftz(gx_9, rr2_1, make_float2(o4_5[2], o4_5[3]));
                        o4_5[2] = a_9.x;
                        o4_5[3] = a_9.y;
                        {
                            float4 _v4 = make_float4(o4_5[0 + 0], o4_5[0 + 1], o4_5[0 + 2], o4_5[0 + 3]);
                            *reinterpret_cast<float4*>(dw + tir * 8 + 4) = _v4;
                        }
                        alignas(8) float o4_6[4];
                        o4_6[0] = 0.0f;
                        o4_6[1] = 0.0f;
                        o4_6[2] = 0.0f;
                        o4_6[3] = 0.0f;
                        float2 _f32x2_mul_a_39 = make_float2(__uint_as_float(gw[4] << 16), __uint_as_float(gw[4] & 4294901760u));
                        float2 _f32x2_mul_b_40 = make_float2(__uint_as_float(xw[4] << 16), __uint_as_float(xw[4] & 4294901760u));
                        float2 gx_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_39), "l"(*(const unsigned long long*)&_f32x2_mul_b_40));
                        float2 a_10 = fma_f32x2_rn_noftz(gx_10, rr2_1, make_float2(o4_6[0], o4_6[1]));
                        o4_6[0] = a_10.x;
                        o4_6[1] = a_10.y;
                        float2 _f32x2_mul_a_41 = make_float2(__uint_as_float(gw[5] << 16), __uint_as_float(gw[5] & 4294901760u));
                        float2 _f32x2_mul_b_42 = make_float2(__uint_as_float(xw[5] << 16), __uint_as_float(xw[5] & 4294901760u));
                        float2 gx_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_41), "l"(*(const unsigned long long*)&_f32x2_mul_b_42));
                        float2 a_11 = fma_f32x2_rn_noftz(gx_11, rr2_1, make_float2(o4_6[2], o4_6[3]));
                        o4_6[2] = a_11.x;
                        o4_6[3] = a_11.y;
                        {
                            float4 _v4 = make_float4(o4_6[0 + 0], o4_6[0 + 1], o4_6[0 + 2], o4_6[0 + 3]);
                            *reinterpret_cast<float4*>(dw + (64 + tir) * 8) = _v4;
                        }
                        alignas(8) float o4_7[4];
                        o4_7[0] = 0.0f;
                        o4_7[1] = 0.0f;
                        o4_7[2] = 0.0f;
                        o4_7[3] = 0.0f;
                        float2 _f32x2_mul_a_43 = make_float2(__uint_as_float(gw[6] << 16), __uint_as_float(gw[6] & 4294901760u));
                        float2 _f32x2_mul_b_44 = make_float2(__uint_as_float(xw[6] << 16), __uint_as_float(xw[6] & 4294901760u));
                        float2 gx_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_43), "l"(*(const unsigned long long*)&_f32x2_mul_b_44));
                        float2 a_12 = fma_f32x2_rn_noftz(gx_12, rr2_1, make_float2(o4_7[0], o4_7[1]));
                        o4_7[0] = a_12.x;
                        o4_7[1] = a_12.y;
                        float2 _f32x2_mul_a_45 = make_float2(__uint_as_float(gw[7] << 16), __uint_as_float(gw[7] & 4294901760u));
                        float2 _f32x2_mul_b_46 = make_float2(__uint_as_float(xw[7] << 16), __uint_as_float(xw[7] & 4294901760u));
                        float2 gx_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_45), "l"(*(const unsigned long long*)&_f32x2_mul_b_46));
                        float2 a_13 = fma_f32x2_rn_noftz(gx_13, rr2_1, make_float2(o4_7[2], o4_7[3]));
                        o4_7[2] = a_13.x;
                        o4_7[3] = a_13.y;
                        {
                            float4 _v4 = make_float4(o4_7[0 + 0], o4_7[0 + 1], o4_7[0 + 2], o4_7[0 + 3]);
                            *reinterpret_cast<float4*>(dw + (64 + tir) * 8 + 4) = _v4;
                        }
                    }
                }
            } else {
                int vl = tid % 4;
                int rl = tid / 4;
                alignas(8) unsigned int gw_0[8];
                alignas(8) unsigned int xw_0[8];
                alignas(8) unsigned int hw_0[1];
                alignas(8) float rr_0[2];
                alignas(8) float acc_0[8];
                acc_0[0] = 0.0f;
                acc_0[1] = 0.0f;
                acc_0[2] = 0.0f;
                acc_0[3] = 0.0f;
                acc_0[4] = 0.0f;
                acc_0[5] = 0.0f;
                acc_0[6] = 0.0f;
                acc_0[7] = 0.0f;
                #pragma unroll 1
                for (int t0 = rl; t0 < T; t0 += 128) {
                    if (t0 < T) {
                        unsigned long long g_base_2 = (unsigned long long)t0 * (unsigned long long)g_stride;
                        unsigned long long x_base_2 = (unsigned long long)t0 * (unsigned long long)x_stride;
                        rr_0[0] = r[t0];
                        {
                            const uint4* _vptr_47 = reinterpret_cast<const uint4*>(g + g_base_2 + (unsigned long long)(((it - n_rows) * 4 + vl) * 8));
                            uint4* _vdst_47 = reinterpret_cast<uint4*>(&gw_0[0]);
                            #pragma unroll
                            for (int _blk = 0; _blk < 1; _blk++) {
                                asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                                    : "=r"(_vdst_47[_blk].x), "=r"(_vdst_47[_blk].y), "=r"(_vdst_47[_blk].z), "=r"(_vdst_47[_blk].w) : "l"((const void*)(_vptr_47 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                            }
                        }
                        {
                            const uint4* _vptr_48 = reinterpret_cast<const uint4*>(x + x_base_2 + (unsigned long long)(((it - n_rows) * 4 + vl) * 8));
                            uint4* _vdst_48 = reinterpret_cast<uint4*>(&xw_0[0]);
                            #pragma unroll
                            for (int _blk = 0; _blk < 1; _blk++) {
                                asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                                    : "=r"(_vdst_48[_blk].x), "=r"(_vdst_48[_blk].y), "=r"(_vdst_48[_blk].z), "=r"(_vdst_48[_blk].w) : "l"((const void*)(_vptr_48 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                            }
                        }
                    }
                    if (t0 + 64 < T) {
                        unsigned long long g_base_3 = (unsigned long long)(t0 + 64) * (unsigned long long)g_stride;
                        unsigned long long x_base_3 = (unsigned long long)(t0 + 64) * (unsigned long long)x_stride;
                        rr_0[1] = r[t0 + 64];
                        {
                            const uint4* _vptr_49 = reinterpret_cast<const uint4*>(g + g_base_3 + (unsigned long long)(((it - n_rows) * 4 + vl) * 8));
                            uint4* _vdst_49 = reinterpret_cast<uint4*>(&gw_0[4]);
                            #pragma unroll
                            for (int _blk = 0; _blk < 1; _blk++) {
                                asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                                    : "=r"(_vdst_49[_blk].x), "=r"(_vdst_49[_blk].y), "=r"(_vdst_49[_blk].z), "=r"(_vdst_49[_blk].w) : "l"((const void*)(_vptr_49 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                            }
                        }
                        {
                            const uint4* _vptr_50 = reinterpret_cast<const uint4*>(x + x_base_3 + (unsigned long long)(((it - n_rows) * 4 + vl) * 8));
                            uint4* _vdst_50 = reinterpret_cast<uint4*>(&xw_0[4]);
                            #pragma unroll
                            for (int _blk = 0; _blk < 1; _blk++) {
                                asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                                    : "=r"(_vdst_50[_blk].x), "=r"(_vdst_50[_blk].y), "=r"(_vdst_50[_blk].z), "=r"(_vdst_50[_blk].w) : "l"((const void*)(_vptr_50 + _blk)), "l"(0x14F0000000000000ULL) : "memory");
                            }
                        }
                    }
                    if (t0 < T) {
                        float2 rr2_0 = make_float2(rr_0[0], rr_0[0]);
                        float2 _f32x2_mul_a_51 = make_float2(__uint_as_float(gw_0[0] << 16), __uint_as_float(gw_0[0] & 4294901760u));
                        float2 _f32x2_mul_b_52 = make_float2(__uint_as_float(xw_0[0] << 16), __uint_as_float(xw_0[0] & 4294901760u));
                        float2 gx_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_51), "l"(*(const unsigned long long*)&_f32x2_mul_b_52));
                        float2 a_14 = fma_f32x2_rn_noftz(gx_14, rr2_0, make_float2(acc_0[0], acc_0[1]));
                        acc_0[0] = a_14.x;
                        acc_0[1] = a_14.y;
                        float2 _f32x2_mul_a_53 = make_float2(__uint_as_float(gw_0[1] << 16), __uint_as_float(gw_0[1] & 4294901760u));
                        float2 _f32x2_mul_b_54 = make_float2(__uint_as_float(xw_0[1] << 16), __uint_as_float(xw_0[1] & 4294901760u));
                        float2 gx_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_14_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_53), "l"(*(const unsigned long long*)&_f32x2_mul_b_54));
                        float2 a_14_1 = fma_f32x2_rn_noftz(gx_14_1, rr2_0, make_float2(acc_0[2], acc_0[3]));
                        acc_0[2] = a_14_1.x;
                        acc_0[3] = a_14_1.y;
                        float2 _f32x2_mul_a_55 = make_float2(__uint_as_float(gw_0[2] << 16), __uint_as_float(gw_0[2] & 4294901760u));
                        float2 _f32x2_mul_b_56 = make_float2(__uint_as_float(xw_0[2] << 16), __uint_as_float(xw_0[2] & 4294901760u));
                        float2 gx_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_55), "l"(*(const unsigned long long*)&_f32x2_mul_b_56));
                        float2 a_15 = fma_f32x2_rn_noftz(gx_15, rr2_0, make_float2(acc_0[4], acc_0[5]));
                        acc_0[4] = a_15.x;
                        acc_0[5] = a_15.y;
                        float2 _f32x2_mul_a_57 = make_float2(__uint_as_float(gw_0[3] << 16), __uint_as_float(gw_0[3] & 4294901760u));
                        float2 _f32x2_mul_b_58 = make_float2(__uint_as_float(xw_0[3] << 16), __uint_as_float(xw_0[3] & 4294901760u));
                        float2 gx_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_16) : "l"(*(const unsigned long long*)&_f32x2_mul_a_57), "l"(*(const unsigned long long*)&_f32x2_mul_b_58));
                        float2 a_16 = fma_f32x2_rn_noftz(gx_16, rr2_0, make_float2(acc_0[6], acc_0[7]));
                        acc_0[6] = a_16.x;
                        acc_0[7] = a_16.y;
                    }
                    if (t0 + 64 < T) {
                        float2 rr2_1_1 = make_float2(rr_0[1], rr_0[1]);
                        float2 _f32x2_mul_a_59 = make_float2(__uint_as_float(gw_0[4] << 16), __uint_as_float(gw_0[4] & 4294901760u));
                        float2 _f32x2_mul_b_60 = make_float2(__uint_as_float(xw_0[4] << 16), __uint_as_float(xw_0[4] & 4294901760u));
                        float2 gx_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_59), "l"(*(const unsigned long long*)&_f32x2_mul_b_60));
                        float2 a_17 = fma_f32x2_rn_noftz(gx_17, rr2_1_1, make_float2(acc_0[0], acc_0[1]));
                        acc_0[0] = a_17.x;
                        acc_0[1] = a_17.y;
                        float2 _f32x2_mul_a_61 = make_float2(__uint_as_float(gw_0[5] << 16), __uint_as_float(gw_0[5] & 4294901760u));
                        float2 _f32x2_mul_b_62 = make_float2(__uint_as_float(xw_0[5] << 16), __uint_as_float(xw_0[5] & 4294901760u));
                        float2 gx_17_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_17_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_61), "l"(*(const unsigned long long*)&_f32x2_mul_b_62));
                        float2 a_17_1 = fma_f32x2_rn_noftz(gx_17_1, rr2_1_1, make_float2(acc_0[2], acc_0[3]));
                        acc_0[2] = a_17_1.x;
                        acc_0[3] = a_17_1.y;
                        float2 _f32x2_mul_a_63 = make_float2(__uint_as_float(gw_0[6] << 16), __uint_as_float(gw_0[6] & 4294901760u));
                        float2 _f32x2_mul_b_64 = make_float2(__uint_as_float(xw_0[6] << 16), __uint_as_float(xw_0[6] & 4294901760u));
                        float2 gx_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_63), "l"(*(const unsigned long long*)&_f32x2_mul_b_64));
                        float2 a_18 = fma_f32x2_rn_noftz(gx_18, rr2_1_1, make_float2(acc_0[4], acc_0[5]));
                        acc_0[4] = a_18.x;
                        acc_0[5] = a_18.y;
                        float2 _f32x2_mul_a_65 = make_float2(__uint_as_float(gw_0[7] << 16), __uint_as_float(gw_0[7] & 4294901760u));
                        float2 _f32x2_mul_b_66 = make_float2(__uint_as_float(xw_0[7] << 16), __uint_as_float(xw_0[7] & 4294901760u));
                        float2 gx_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gx_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_65), "l"(*(const unsigned long long*)&_f32x2_mul_b_66));
                        float2 a_19 = fma_f32x2_rn_noftz(gx_19, rr2_1_1, make_float2(acc_0[6], acc_0[7]));
                        acc_0[6] = a_19.x;
                        acc_0[7] = a_19.y;
                    }
                }
                if (rl < T) {
                    sums[rl * 32 + vl * 8] = acc_0[0];
                    sums[rl * 32 + vl * 8 + 1] = acc_0[1];
                    sums[rl * 32 + vl * 8 + 2] = acc_0[2];
                    sums[rl * 32 + vl * 8 + 3] = acc_0[3];
                    sums[rl * 32 + vl * 8 + 4] = acc_0[4];
                    sums[rl * 32 + vl * 8 + 5] = acc_0[5];
                    sums[rl * 32 + vl * 8 + 6] = acc_0[6];
                    sums[rl * 32 + vl * 8 + 7] = acc_0[7];
                }
                __syncthreads();
                int cl = tid % 32;
                int s8 = tid / 32 * 8;
                if (s8 < T) {
                    alignas(8) float lv8[8];
                    lv8[0] = 0.0f;
                    if (s8 < T) {
                        lv8[0] = sums[s8 * 32 + cl];
                    }
                    lv8[1] = 0.0f;
                    if (s8 + 1 < T) {
                        lv8[1] = sums[(s8 + 1) * 32 + cl];
                    }
                    lv8[2] = 0.0f;
                    if (s8 + 2 < T) {
                        lv8[2] = sums[(s8 + 2) * 32 + cl];
                    }
                    lv8[3] = 0.0f;
                    if (s8 + 3 < T) {
                        lv8[3] = sums[(s8 + 3) * 32 + cl];
                    }
                    lv8[4] = 0.0f;
                    if (s8 + 4 < T) {
                        lv8[4] = sums[(s8 + 4) * 32 + cl];
                    }
                    lv8[5] = 0.0f;
                    if (s8 + 5 < T) {
                        lv8[5] = sums[(s8 + 5) * 32 + cl];
                    }
                    lv8[6] = 0.0f;
                    if (s8 + 6 < T) {
                        lv8[6] = sums[(s8 + 6) * 32 + cl];
                    }
                    lv8[7] = 0.0f;
                    if (s8 + 7 < T) {
                        lv8[7] = sums[(s8 + 7) * 32 + cl];
                    }
                    if (s8 + 1 < T) {
                        lv8[0] = lv8[0] + lv8[1];
                    }
                    if (s8 + 3 < T) {
                        lv8[2] = lv8[2] + lv8[3];
                    }
                    if (s8 + 5 < T) {
                        lv8[4] = lv8[4] + lv8[5];
                    }
                    if (s8 + 7 < T) {
                        lv8[6] = lv8[6] + lv8[7];
                    }
                    if (s8 + 2 < T) {
                        lv8[0] = lv8[0] + lv8[2];
                    }
                    if (s8 + 6 < T) {
                        lv8[4] = lv8[4] + lv8[6];
                    }
                    if (s8 + 4 < T) {
                        lv8[0] = lv8[0] + lv8[4];
                    }
                    sums[s8 * 32 + cl] = lv8[0];
                }
                __syncthreads();
                if (tid < 32) {
                    alignas(8) float gv[8];
                    gv[0] = 0.0f;
                    if (0 < T) {
                        gv[0] = sums[cl];
                    }
                    gv[1] = 0.0f;
                    if (8 < T) {
                        gv[1] = sums[256 + cl];
                    }
                    gv[2] = 0.0f;
                    if (16 < T) {
                        gv[2] = sums[512 + cl];
                    }
                    gv[3] = 0.0f;
                    if (24 < T) {
                        gv[3] = sums[768 + cl];
                    }
                    gv[4] = 0.0f;
                    if (32 < T) {
                        gv[4] = sums[1024 + cl];
                    }
                    gv[5] = 0.0f;
                    if (40 < T) {
                        gv[5] = sums[1280 + cl];
                    }
                    gv[6] = 0.0f;
                    if (48 < T) {
                        gv[6] = sums[1536 + cl];
                    }
                    gv[7] = 0.0f;
                    if (56 < T) {
                        gv[7] = sums[1792 + cl];
                    }
                    if (8 < T) {
                        gv[0] = gv[0] + gv[1];
                    }
                    if (24 < T) {
                        gv[2] = gv[2] + gv[3];
                    }
                    if (40 < T) {
                        gv[4] = gv[4] + gv[5];
                    }
                    if (56 < T) {
                        gv[6] = gv[6] + gv[7];
                    }
                    if (16 < T) {
                        gv[0] = gv[0] + gv[2];
                    }
                    if (48 < T) {
                        gv[4] = gv[4] + gv[6];
                    }
                    if (32 < T) {
                        gv[0] = gv[0] + gv[4];
                    }
                    *(reinterpret_cast<float*>(dw) + ((it - n_rows) * 32 + cl)) = gv[0];
                }
            }
            __syncthreads();
        }
    }
}

} // extern "C"
