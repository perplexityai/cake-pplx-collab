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

#include <math_constants.h>

__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ unsigned int __as_u32(float v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "f"(v));
    return u;
}
__device__ __forceinline__ unsigned int __as_u32(__nv_bfloat162 v) {
    return *reinterpret_cast<const unsigned int*>(&v);
}
__device__ __forceinline__ unsigned int __as_u32(unsigned int v) { return v; }
__device__ __forceinline__ unsigned int __as_u32(int v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(v));
    return u;
}

__device__ __forceinline__ __nv_bfloat162 __as_bf16x2(unsigned int v) {
    __nv_bfloat162_raw raw;
    raw.x = static_cast<unsigned short>(v);
    raw.y = static_cast<unsigned short>(v >> 16);
    return __nv_bfloat162(raw);
}

__device__ __forceinline__ float2 cake_bf16x2_to_f32x2(__nv_bfloat162 v) {
    const unsigned int w = *reinterpret_cast<const unsigned int*>(&v);
    return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}

__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256) void
kernel_cake_rmsnorm_det_train_3d619cd1e3ae638cce3d(__nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ u, float* __restrict__ w, __nv_bfloat16* __restrict__ y, __nv_bfloat16* __restrict__ h_new, float* __restrict__ r, int T, float eps, long long x_stride_p0, long long u_stride_p0)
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
    float* partials = reinterpret_cast<float*>(smem_raw + 0);
    const int partials_addr = smem + 0;
#if __CUDA_ARCH__ == 1070
    float* w_sm = reinterpret_cast<float*>(smem_raw + 128);
    const int w_sm_addr = smem + 128;
#endif

    // === Task calls (declaration order) ===
    int warp_0 = warp;
    int group = tid / 256;
    int gtid = tid - group * 256;
    float h_f = 6144.0f;
    int it = 0;
    int stride = num_bids * 1;
    alignas(8) unsigned int cur[12];
    alignas(8) unsigned int nxt[12];
    int first = bid * 1 + group;
    #pragma unroll
    for (int i = 0; i < 12; i++) {
        cur[i] = 0;
    }
    if (first < T) {
        long long fbase = (long long)first * x_stride_p0;
        #pragma unroll
        for (int v = 0; v < 3; v++) {
            {
                const uint4* _vptr_0 = reinterpret_cast<const uint4*>(x + (fbase + (long long)(gtid * 8 + v * (256 * 8))) + 0);
                uint4* _vdst_0 = reinterpret_cast<uint4*>(&cur[v * 4]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_0[_blk] = _vptr_0[_blk];
                }
            }
        }
    }
#if __CUDA_ARCH__ == 1070
    int staged = 0;
    if (num_bids < T) {
        staged = 1;
    }
    if (staged == 1) {
        if (group == 0) {
            #pragma unroll
            for (int v_1 = 0; v_1 < 3; v_1++) {
                alignas(8) float wst[8];
                {
                    unsigned _ldv8_1_0;
                    unsigned _ldv8_1_1;
                    unsigned _ldv8_1_2;
                    unsigned _ldv8_1_3;
                    unsigned _ldv8_1_4;
                    unsigned _ldv8_1_5;
                    unsigned _ldv8_1_6;
                    unsigned _ldv8_1_7;
                    asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                        : "=r"(_ldv8_1_0), "=r"(_ldv8_1_1), "=r"(_ldv8_1_2), "=r"(_ldv8_1_3), "=r"(_ldv8_1_4), "=r"(_ldv8_1_5), "=r"(_ldv8_1_6), "=r"(_ldv8_1_7) : "l"((const void*)(w + (gtid * 8 + v_1 * (256 * 8)) + (0))) : "memory");
                    wst[0 + 0] = __uint_as_float(_ldv8_1_0);
                    wst[0 + 1] = __uint_as_float(_ldv8_1_1);
                    wst[0 + 2] = __uint_as_float(_ldv8_1_2);
                    wst[0 + 3] = __uint_as_float(_ldv8_1_3);
                    wst[0 + 4] = __uint_as_float(_ldv8_1_4);
                    wst[0 + 5] = __uint_as_float(_ldv8_1_5);
                    wst[0 + 6] = __uint_as_float(_ldv8_1_6);
                    wst[0 + 7] = __uint_as_float(_ldv8_1_7);
                }
                #pragma unroll
                for (int q = 0; q < 2; q++) {
                    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(w_sm_addr + (unsigned int)(((v_1 * 2 + q) * 256 + gtid) * 16)), "f"(wst[4 * q]), "f"(wst[4 * q + 1]), "f"(wst[4 * q + 2]), "f"(wst[4 * q + 3]) : "memory");
                }
            }
        }
        __syncthreads();
    }
#endif
    #pragma unroll 1
    for (int row0 = bid * 1; row0 < T; row0 += num_bids * 1) {
        int row = row0 + group;
        int nrow = row + stride;
        if (nrow < T) {
            long long nbase = (long long)nrow * x_stride_p0;
            #pragma unroll
#if __CUDA_ARCH__ == 1070
            for (int v_2 = 0; v_2 < 3; v_2++) {
#else
            for (int v_1 = 0; v_1 < 3; v_1++) {
#endif
                {
#if __CUDA_ARCH__ == 1070
                    const uint4* _vptr_2 = reinterpret_cast<const uint4*>(x + (nbase + (long long)(gtid * 8 + v_2 * (256 * 8))) + 0);
                    uint4* _vdst_2 = reinterpret_cast<uint4*>(&nxt[v_2 * 4]);
#else
                    const uint4* _vptr_1 = reinterpret_cast<const uint4*>(x + (nbase + (long long)(gtid * 8 + v_1 * (256 * 8))) + 0);
                    uint4* _vdst_1 = reinterpret_cast<uint4*>(&nxt[v_1 * 4]);
#endif
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
#if __CUDA_ARCH__ == 1070
                        _vdst_2[_blk] = _vptr_2[_blk];
#else
                        _vdst_1[_blk] = _vptr_1[_blk];
#endif
                    }
                }
            }
        }
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i_1 = 0; i_1 < 12; i_1++) {
#if __CUDA_ARCH__ == 1070
            float _dot_3;
#else
            float _dot_2;
#endif
            asm volatile(
                "{\n\t"
                ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                "mov.b32 {a_lo, a_hi}, %1;\n\t"
                "mov.b32 {b_lo, b_hi}, %2;\n\t"
                "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                "}\n"
#if __CUDA_ARCH__ == 1070
                : "=f"(_dot_3) : "r"(cur[i_1]), "r"(cur[i_1]), "f"(sum_sq));
            sum_sq = _dot_3;
#else
                : "=f"(_dot_2) : "r"(cur[i_1]), "r"(cur[i_1]), "f"(sum_sq));
            sum_sq = _dot_2;
#endif
        }
#if __CUDA_ARCH__ == 1070
        float _warp_reduce_4 = sum_sq;
#else
        float _warp_reduce_3 = sum_sq;
#endif
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
#if __CUDA_ARCH__ == 1070
            _warp_reduce_4 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_4, offset);
        sum_sq = _warp_reduce_4;
#else
            _warp_reduce_3 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_3, offset);
        sum_sq = _warp_reduce_3;
#endif
        int par = (it & 1) * 8;
        if (lane == 0) {
            partials[par + warp_0] = sum_sq;
        }
        __syncthreads();
        float total = partials[par + group * 8];
        #pragma unroll
        for (int k = 1; k < 8; k++) {
            total += partials[par + group * 8 + k];
        }
        it += 1;
        float mean = __fdiv_rn(total, h_f);
        float rs_a = mean + eps;
        unsigned int rs_ab = __as_u32(rs_a);
        float rs_y;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rs_y) : "f"(rs_a));
        float rs_t;
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(rs_t) : "f"(rs_a), "f"(rs_y));
#if __CUDA_ARCH__ != 1070
        float _neg_4;
        asm("neg.f32 %0, %1;" : "=f"(_neg_4) : "f"(rs_t));
        float rs_tl;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rs_tl) : "f"(rs_a), "f"(rs_y), "f"(_neg_4));
#endif
        float _neg_5;
        asm("neg.f32 %0, %1;" : "=f"(_neg_5) : "f"(rs_t));
#if __CUDA_ARCH__ == 1070
        float rs_tl;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rs_tl) : "f"(rs_a), "f"(rs_y), "f"(_neg_5));
        float _neg_6;
        asm("neg.f32 %0, %1;" : "=f"(_neg_6) : "f"(rs_t));
#endif
        float rs_e;
#if __CUDA_ARCH__ == 1070
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rs_e) : "f"(_neg_6), "f"(rs_y), "f"(1.0f));
        float _neg_8;
        asm("neg.f32 %0, %1;" : "=f"(_neg_8) : "f"(rs_tl));
        float _fma_7;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_7) : "f"(_neg_8), "f"(rs_y), "f"(rs_e));
        rs_e = _fma_7;
#else
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rs_e) : "f"(_neg_5), "f"(rs_y), "f"(1.0f));
        float _neg_7;
        asm("neg.f32 %0, %1;" : "=f"(_neg_7) : "f"(rs_tl));
        float _fma_6;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_6) : "f"(_neg_7), "f"(rs_y), "f"(rs_e));
        rs_e = _fma_6;
#endif
        float rs_h;
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(rs_h) : "f"(rs_y), "f"(0.5f));
#if __CUDA_ARCH__ == 1070
        float _sub_9;
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_9) : "f"(rs_e), "f"(3.637979e-12f));
#else
        float _sub_8;
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_8) : "f"(rs_e), "f"(3.637979e-12f));
#endif
        float rs_lo;
#if __CUDA_ARCH__ == 1070
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rs_lo) : "f"(_sub_9), "f"(rs_h), "f"(rs_y));
        float _add_10;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_10) : "f"(rs_e), "f"(3.637979e-12f));
#else
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rs_lo) : "f"(_sub_8), "f"(rs_h), "f"(rs_y));
        float _add_9;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_9) : "f"(rs_e), "f"(3.637979e-12f));
#endif
        float rs_hi;
#if __CUDA_ARCH__ == 1070
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rs_hi) : "f"(_add_10), "f"(rs_h), "f"(rs_y));
#else
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rs_hi) : "f"(_add_9), "f"(rs_h), "f"(rs_y));
#endif
        float rs_r = rs_lo;
        unsigned int rs_slow = ((rs_ab - 8388608 >= 2130706432) ? 1 : 0);
        if (__as_u32(rs_lo) != __as_u32(rs_hi)) {
            rs_slow = 1;
        }
        if (rs_slow != 0) {
#if __CUDA_ARCH__ == 1070
            float _sqrt_12;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_12) : "f"(rs_a));
            float _rcp_11 = approx_rcp(_sqrt_12);
            rs_y = _rcp_11;
#else
            float _sqrt_11;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_11) : "f"(rs_a));
            float _rcp_10 = approx_rcp(_sqrt_11);
            rs_y = _rcp_10;
#endif
            rs_t = mul_f32_rn_noftz(rs_a, rs_y);
#if __CUDA_ARCH__ == 1070
            float _neg_14;
            asm("neg.f32 %0, %1;" : "=f"(_neg_14) : "f"(rs_t));
            float _fma_13;
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_13) : "f"(rs_a), "f"(rs_y), "f"(_neg_14));
            rs_tl = _fma_13;
            float _neg_16;
            asm("neg.f32 %0, %1;" : "=f"(_neg_16) : "f"(rs_t));
            float _fma_15;
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_15) : "f"(_neg_16), "f"(rs_y), "f"(1.0f));
            rs_e = _fma_15;
            float _neg_18;
            asm("neg.f32 %0, %1;" : "=f"(_neg_18) : "f"(rs_tl));
            float _fma_17;
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_17) : "f"(_neg_18), "f"(rs_y), "f"(rs_e));
            rs_e = _fma_17;
            float _fma_19;
            asm("fma.rz.f32 %0, %1, %2, %3;" : "=f"(_fma_19) : "f"(rs_e), "f"(mul_f32_rn_noftz(rs_y, 0.5f)), "f"(rs_y));
            unsigned int rs_fb = __as_u32(_fma_19);
#else
            float _neg_13;
            asm("neg.f32 %0, %1;" : "=f"(_neg_13) : "f"(rs_t));
            float _fma_12;
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_12) : "f"(rs_a), "f"(rs_y), "f"(_neg_13));
            rs_tl = _fma_12;
            float _neg_15;
            asm("neg.f32 %0, %1;" : "=f"(_neg_15) : "f"(rs_t));
            float _fma_14;
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_14) : "f"(_neg_15), "f"(rs_y), "f"(1.0f));
            rs_e = _fma_14;
            float _neg_17;
            asm("neg.f32 %0, %1;" : "=f"(_neg_17) : "f"(rs_tl));
            float _fma_16;
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_16) : "f"(_neg_17), "f"(rs_y), "f"(rs_e));
            rs_e = _fma_16;
            float _fma_18;
            asm("fma.rz.f32 %0, %1, %2, %3;" : "=f"(_fma_18) : "f"(rs_e), "f"(mul_f32_rn_noftz(rs_y, 0.5f)), "f"(rs_y));
            unsigned int rs_fb = __as_u32(_fma_18);
#endif
            unsigned long long rs_m = (unsigned long long)((rs_fb & 8388607) << 1 | 16777217);
            unsigned int rs_an = ((rs_ab < 8388608) ? __as_u32((float)rs_ab) : rs_ab);
            unsigned long long rs_p = rs_m * rs_m * (unsigned long long)(rs_an & 8388607 | 8388608);
            rs_r = ((rs_ab - 1 < 2139095039) ? __uint_as_float(rs_fb + (unsigned int)(rs_p >> 63ull)) : rs_y);
        }
        float rstd = rs_r;
        if (row < T) {
            if (gtid == 0) {
                r[row] = rstd;
            }
            long long obase = (long long)row * 6144ll;
            #pragma unroll
#if __CUDA_ARCH__ == 1070
            for (int v_3 = 0; v_3 < 3; v_3++) {
#else
            for (int v_2 = 0; v_2 < 3; v_2++) {
#endif
                alignas(8) float wf[8];
#if __CUDA_ARCH__ == 1070
                if (staged == 1) {
                    #pragma unroll
                    for (int q_1 = 0; q_1 < 2; q_1++) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&wf[4 * q_1])), "=r"(*reinterpret_cast<uint32_t*>(&wf[(4 * q_1) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wf[(4 * q_1) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wf[(4 * q_1) + 3]))
                            : "r"(w_sm_addr + (unsigned int)(((v_3 * 2 + q_1) * 256 + gtid) * 16)));
                    }
                } else {
                    {
                        unsigned _ldv8_20_0;
                        unsigned _ldv8_20_1;
                        unsigned _ldv8_20_2;
                        unsigned _ldv8_20_3;
                        unsigned _ldv8_20_4;
                        unsigned _ldv8_20_5;
                        unsigned _ldv8_20_6;
                        unsigned _ldv8_20_7;
                        asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                            : "=r"(_ldv8_20_0), "=r"(_ldv8_20_1), "=r"(_ldv8_20_2), "=r"(_ldv8_20_3), "=r"(_ldv8_20_4), "=r"(_ldv8_20_5), "=r"(_ldv8_20_6), "=r"(_ldv8_20_7) : "l"((const void*)(w + (gtid * 8 + v_3 * (256 * 8)) + (0))) : "memory");
                        wf[0 + 0] = __uint_as_float(_ldv8_20_0);
                        wf[0 + 1] = __uint_as_float(_ldv8_20_1);
                        wf[0 + 2] = __uint_as_float(_ldv8_20_2);
                        wf[0 + 3] = __uint_as_float(_ldv8_20_3);
                        wf[0 + 4] = __uint_as_float(_ldv8_20_4);
                        wf[0 + 5] = __uint_as_float(_ldv8_20_5);
                        wf[0 + 6] = __uint_as_float(_ldv8_20_6);
                        wf[0 + 7] = __uint_as_float(_ldv8_20_7);
                    }
#else
                {
                    unsigned _ldv8_19_0;
                    unsigned _ldv8_19_1;
                    unsigned _ldv8_19_2;
                    unsigned _ldv8_19_3;
                    unsigned _ldv8_19_4;
                    unsigned _ldv8_19_5;
                    unsigned _ldv8_19_6;
                    unsigned _ldv8_19_7;
                    asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                        : "=r"(_ldv8_19_0), "=r"(_ldv8_19_1), "=r"(_ldv8_19_2), "=r"(_ldv8_19_3), "=r"(_ldv8_19_4), "=r"(_ldv8_19_5), "=r"(_ldv8_19_6), "=r"(_ldv8_19_7) : "l"((const void*)(w + (gtid * 8 + v_2 * (256 * 8)) + (0))) : "memory");
                    wf[0 + 0] = __uint_as_float(_ldv8_19_0);
                    wf[0 + 1] = __uint_as_float(_ldv8_19_1);
                    wf[0 + 2] = __uint_as_float(_ldv8_19_2);
                    wf[0 + 3] = __uint_as_float(_ldv8_19_3);
                    wf[0 + 4] = __uint_as_float(_ldv8_19_4);
                    wf[0 + 5] = __uint_as_float(_ldv8_19_5);
                    wf[0 + 6] = __uint_as_float(_ldv8_19_6);
                    wf[0 + 7] = __uint_as_float(_ldv8_19_7);
#endif
                }
                alignas(8) float out[8];
                #pragma unroll
                for (int k_1 = 0; k_1 < 4; k_1++) {
#if __CUDA_ARCH__ == 1070
                    float2 _cvt_f32_0 = cake_bf16x2_to_f32x2(__as_bf16x2(cur[v_3 * 4 + k_1]));
#else
                    float2 _cvt_f32_0 = cake_bf16x2_to_f32x2(__as_bf16x2(cur[v_2 * 4 + k_1]));
#endif
                    out[2 * k_1] = _cvt_f32_0.x * rstd * wf[2 * k_1];
                    out[2 * k_1 + 1] = _cvt_f32_0.y * rstd * wf[2 * k_1 + 1];
                }
                alignas(8) unsigned int _packed_0[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(out[_lp*2 + 0], out[_lp*2+1 + 0]));
                    _packed_0[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(out[_lp*2 + 2], out[_lp*2+1 + 2]));
                    _packed_0[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(out[_lp*2 + 4], out[_lp*2+1 + 4]));
                    _packed_0[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(out[_lp*2 + 6], out[_lp*2+1 + 6]));
                    _packed_0[_lp + 3] = *(uint32_t*)&_bf2;
                }
#if __CUDA_ARCH__ == 1070
                reinterpret_cast<int4*>(y + (obase + (long long)(gtid * 8 + v_3 * (256 * 8))))[0] = reinterpret_cast<int4*>(_packed_0)[0];
#else
                reinterpret_cast<int4*>(y + (obase + (long long)(gtid * 8 + v_2 * (256 * 8))))[0] = reinterpret_cast<int4*>(_packed_0)[0];
#endif
            }
        }
        #pragma unroll
        for (int i_2 = 0; i_2 < 12; i_2++) {
            cur[i_2] = nxt[i_2];
        }
    }
}

} // extern "C"
