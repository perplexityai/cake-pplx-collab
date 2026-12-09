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

__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}


__device__ __forceinline__ float2 mul_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}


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

__global__ __launch_bounds__(224, LAUNCH_MIN_BLOCKS) void
kernel_cake_attn_res_det_train_74b5d8b8ee1701be59e4(__nv_bfloat16* __restrict__ dout, __nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, __nv_bfloat16* __restrict__ dv0, __nv_bfloat16* __restrict__ dv1, __nv_bfloat16* __restrict__ dv2, __nv_bfloat16* __restrict__ dv3, __nv_bfloat16* __restrict__ dv4, __nv_bfloat16* __restrict__ dv5, __nv_bfloat16* __restrict__ dv6, __nv_bfloat16* __restrict__ dv7, __nv_bfloat16* __restrict__ dv8, float* __restrict__ dw_rows, int T, int n)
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
    float* wtab = reinterpret_cast<float*>(smem_raw + 0);
    const int wtab_addr = smem + 0;
    unsigned int* stg = reinterpret_cast<unsigned int*>(smem_raw + 224);
    const int stage_addr = smem + 224;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (1) ? (lane) : (1));
    int act = ((lane < n) ? 1 : 0);
    unsigned int my_at = stage_addr + (unsigned int)(16 * tid);
    alignas(8) unsigned int gw[4];
    alignas(8) unsigned int vw[4];
    alignas(8) float tk_w[8];
    alignas(8) float st[3];
    alignas(8) float sn[3];
    alignas(8) float ga[3];
    alignas(8) float pj4[4];
    alignas(8) float q[1];
    #pragma unroll
    for (int i = 0; i < 1; i++) {
        q[i] = 0.0f;
    }
    alignas(8) float dpa[2];
    alignas(8) float blk[32];
    #pragma unroll
    for (int i_1 = 0; i_1 < 32; i_1++) {
        blk[i_1] = 0.0f;
    }
    alignas(8) float f4[4];
    int nclosed = 0;
    int nblk = 0;
    int xs = 0;
    unsigned int rb = 0;
    alignas(8) float wf[32];
    #pragma unroll
    for (int half_0 = 0; half_0 < 2; half_0++) {
        {
            unsigned _v4_0_0;
            unsigned _v4_0_1;
            unsigned _v4_0_2;
            unsigned _v4_0_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_0_0), "=r"(_v4_0_1), "=r"(_v4_0_2), "=r"(_v4_0_3) : "l"((const void*)(w + (base + 4 * half_0) + (0))) : "memory");
            wf[4 * half_0 + 0] = __uint_as_float(_v4_0_0);
            wf[4 * half_0 + 1] = __uint_as_float(_v4_0_1);
            wf[4 * half_0 + 2] = __uint_as_float(_v4_0_2);
            wf[4 * half_0 + 3] = __uint_as_float(_v4_0_3);
        }
    }
    #pragma unroll
    for (int half_1 = 0; half_1 < 2; half_1++) {
        {
            unsigned _v4_1_0;
            unsigned _v4_1_1;
            unsigned _v4_1_2;
            unsigned _v4_1_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_1_0), "=r"(_v4_1_1), "=r"(_v4_1_2), "=r"(_v4_1_3) : "l"((const void*)(w + (base + (1792 + 4 * half_1)) + (0))) : "memory");
            wf[8 + 4 * half_1 + 0] = __uint_as_float(_v4_1_0);
            wf[8 + 4 * half_1 + 1] = __uint_as_float(_v4_1_1);
            wf[8 + 4 * half_1 + 2] = __uint_as_float(_v4_1_2);
            wf[8 + 4 * half_1 + 3] = __uint_as_float(_v4_1_3);
        }
    }
    #pragma unroll
    for (int half_2 = 0; half_2 < 2; half_2++) {
        {
            unsigned _v4_2_0;
            unsigned _v4_2_1;
            unsigned _v4_2_2;
            unsigned _v4_2_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_2_0), "=r"(_v4_2_1), "=r"(_v4_2_2), "=r"(_v4_2_3) : "l"((const void*)(w + (base + (3584 + 4 * half_2)) + (0))) : "memory");
            wf[16 + 4 * half_2 + 0] = __uint_as_float(_v4_2_0);
            wf[16 + 4 * half_2 + 1] = __uint_as_float(_v4_2_1);
            wf[16 + 4 * half_2 + 2] = __uint_as_float(_v4_2_2);
            wf[16 + 4 * half_2 + 3] = __uint_as_float(_v4_2_3);
        }
    }
    #pragma unroll
    for (int half_3 = 0; half_3 < 2; half_3++) {
        {
            unsigned _v4_3_0;
            unsigned _v4_3_1;
            unsigned _v4_3_2;
            unsigned _v4_3_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_3_0), "=r"(_v4_3_1), "=r"(_v4_3_2), "=r"(_v4_3_3) : "l"((const void*)(w + (base + (5376 + 4 * half_3)) + (0))) : "memory");
            wf[24 + 4 * half_3 + 0] = __uint_as_float(_v4_3_0);
            wf[24 + 4 * half_3 + 1] = __uint_as_float(_v4_3_1);
            wf[24 + 4 * half_3 + 2] = __uint_as_float(_v4_3_2);
            wf[24 + 4 * half_3 + 3] = __uint_as_float(_v4_3_3);
        }
    }
    int ip_tok = first;
    if (ip_tok < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 0 + 0), "l"(dout + ((long long)ip_tok * 7168ll + (long long)base)));
    }
    int ip_tok_0 = first;
    if (ip_tok_0 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 0 + 3584), "l"(dout + ((long long)ip_tok_0 * 7168ll + (long long)(base + 1792))));
    }
    int ip_tok_1 = first;
    if (ip_tok_1 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 0 + 7168), "l"(dout + ((long long)ip_tok_1 * 7168ll + (long long)(base + 3584))));
    }
    int ip_tok_2 = first;
    if (ip_tok_2 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 0 + 10752), "l"(dout + ((long long)ip_tok_2 * 7168ll + (long long)(base + 5376))));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_3 = first;
    if (0 < n) {
        if (ip_tok_3 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 14336 + 0), "l"(v0 + ((long long)ip_tok_3 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_4 = first;
    if (0 < n) {
        if (ip_tok_4 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 14336 + 3584), "l"(v0 + ((long long)ip_tok_4 * 7168ll + (long long)(base + 1792))));
        }
    }
    int ip_tok_5 = first;
    if (0 < n) {
        if (ip_tok_5 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 14336 + 7168), "l"(v0 + ((long long)ip_tok_5 * 7168ll + (long long)(base + 3584))));
        }
    }
    int ip_tok_6 = first;
    if (0 < n) {
        if (ip_tok_6 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 14336 + 10752), "l"(v0 + ((long long)ip_tok_6 * 7168ll + (long long)(base + 5376))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_7 = first;
    if (1 < n) {
        if (ip_tok_7 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 28672 + 0), "l"(v1 + ((long long)ip_tok_7 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_8 = first;
    if (1 < n) {
        if (ip_tok_8 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 28672 + 3584), "l"(v1 + ((long long)ip_tok_8 * 7168ll + (long long)(base + 1792))));
        }
    }
    int ip_tok_9 = first;
    if (1 < n) {
        if (ip_tok_9 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 28672 + 7168), "l"(v1 + ((long long)ip_tok_9 * 7168ll + (long long)(base + 3584))));
        }
    }
    int ip_tok_10 = first;
    if (1 < n) {
        if (ip_tok_10 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 28672 + 10752), "l"(v1 + ((long long)ip_tok_10 * 7168ll + (long long)(base + 5376))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_11 = first + step;
    if (ip_tok_11 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 43008 + 0), "l"(dout + ((long long)ip_tok_11 * 7168ll + (long long)base)));
    }
    int ip_tok_12 = first + step;
    if (ip_tok_12 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 43008 + 3584), "l"(dout + ((long long)ip_tok_12 * 7168ll + (long long)(base + 1792))));
    }
    int ip_tok_13 = first + step;
    if (ip_tok_13 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 43008 + 7168), "l"(dout + ((long long)ip_tok_13 * 7168ll + (long long)(base + 3584))));
    }
    int ip_tok_14 = first + step;
    if (ip_tok_14 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 43008 + 10752), "l"(dout + ((long long)ip_tok_14 * 7168ll + (long long)(base + 5376))));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_15 = first + step;
    if (0 < n) {
        if (ip_tok_15 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 57344 + 0), "l"(v0 + ((long long)ip_tok_15 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_16 = first + step;
    if (0 < n) {
        if (ip_tok_16 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 57344 + 3584), "l"(v0 + ((long long)ip_tok_16 * 7168ll + (long long)(base + 1792))));
        }
    }
    int ip_tok_17 = first + step;
    if (0 < n) {
        if (ip_tok_17 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 57344 + 7168), "l"(v0 + ((long long)ip_tok_17 * 7168ll + (long long)(base + 3584))));
        }
    }
    int ip_tok_18 = first + step;
    if (0 < n) {
        if (ip_tok_18 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 57344 + 10752), "l"(v0 + ((long long)ip_tok_18 * 7168ll + (long long)(base + 5376))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_19 = first + step;
    if (1 < n) {
        if (ip_tok_19 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 0), "l"(v1 + ((long long)ip_tok_19 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_20 = first + step;
    if (1 < n) {
        if (ip_tok_20 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 3584), "l"(v1 + ((long long)ip_tok_20 * 7168ll + (long long)(base + 1792))));
        }
    }
    int ip_tok_21 = first + step;
    if (1 < n) {
        if (ip_tok_21 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 7168), "l"(v1 + ((long long)ip_tok_21 * 7168ll + (long long)(base + 3584))));
        }
    }
    int ip_tok_22 = first + step;
    if (1 < n) {
        if (ip_tok_22 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 10752), "l"(v1 + ((long long)ip_tok_22 * 7168ll + (long long)(base + 5376))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_23 = first + 2 * step;
    if (ip_tok_23 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 86016 + 0), "l"(dout + ((long long)ip_tok_23 * 7168ll + (long long)base)));
    }
    int ip_tok_24 = first + 2 * step;
    if (ip_tok_24 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 86016 + 3584), "l"(dout + ((long long)ip_tok_24 * 7168ll + (long long)(base + 1792))));
    }
    int ip_tok_25 = first + 2 * step;
    if (ip_tok_25 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 86016 + 7168), "l"(dout + ((long long)ip_tok_25 * 7168ll + (long long)(base + 3584))));
    }
    int ip_tok_26 = first + 2 * step;
    if (ip_tok_26 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 86016 + 10752), "l"(dout + ((long long)ip_tok_26 * 7168ll + (long long)(base + 5376))));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_27 = first + 2 * step;
    if (0 < n) {
        if (ip_tok_27 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 0), "l"(v0 + ((long long)ip_tok_27 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_28 = first + 2 * step;
    if (0 < n) {
        if (ip_tok_28 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 3584), "l"(v0 + ((long long)ip_tok_28 * 7168ll + (long long)(base + 1792))));
        }
    }
    int ip_tok_29 = first + 2 * step;
    if (0 < n) {
        if (ip_tok_29 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 7168), "l"(v0 + ((long long)ip_tok_29 * 7168ll + (long long)(base + 3584))));
        }
    }
    int ip_tok_30 = first + 2 * step;
    if (0 < n) {
        if (ip_tok_30 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 10752), "l"(v0 + ((long long)ip_tok_30 * 7168ll + (long long)(base + 5376))));
        }
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll
    for (int i_2 = 0; i_2 < 3; i_2++) {
        st[i_2] = 0.0f;
    }
    if (act != 0) {
        int _min_4 = ((first) < (T - 1) ? (first) : (T - 1));
        long long sc_at = (long long)_min_4 * (long long)n + (long long)jl;
        st[0] = p[sc_at];
        st[1] = r[sc_at];
        st[2] = d[sc_at];
    }
    #pragma unroll 1
    for (int t = first; t < T; t += step) {
        #pragma unroll
        for (int i_3 = 0; i_3 < 3; i_3++) {
            sn[i_3] = 0.0f;
        }
        if (t + step < T) {
            #pragma unroll
            for (int i_4 = 0; i_4 < 3; i_4++) {
                sn[i_4] = 0.0f;
            }
            if (act != 0) {
                long long sc_at_1 = (long long)(t + step) * (long long)n + (long long)jl;
                sn[0] = p[sc_at_1];
                sn[1] = r[sc_at_1];
                sn[2] = d[sc_at_1];
            }
        }
        float dm_p = st[0];
        float dm_pm = ((act != 0) ? dm_p : -1.0f);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            dm_pm = max_noftz(dm_pm, __shfl_xor_sync(0xFFFFFFFF, dm_pm, offset));
        int dm_cl = ((act != 0) ? ((dm_p == dm_pm) ? lane : 32) : 32);
        int dm_c;
        asm volatile("redux.sync.min.s32 %0, %1, 0xFFFFFFFF;" : "=r"(dm_c) : "r"(dm_cl));
        int tc_c = dm_c;
        unsigned int ra_o = rb + 0;
        ra_o = ((ra_o < 114688) ? ra_o : ra_o - 114688);
        unsigned int ra_a = my_at + ra_o;
        unsigned int tc_g_0 = ra_a;
        asm volatile("cp.async.wait_group 7;");
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_g_0 + 0));
        dpa[0] = 0.0f;
        if (0 < n) {
            unsigned int ra_o_0 = rb + 14336;
            ra_o_0 = ((ra_o_0 < 114688) ? ra_o_0 : ra_o_0 - 114688);
            unsigned int ra_a_0 = my_at + ra_o_0;
            unsigned int cd_at = ra_a_0;
            asm volatile("cp.async.wait_group 6;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at + 0));
            float c4_s = 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                float _dot_5;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_5) : "r"(gw[m]), "r"(vw[m]), "f"(c4_s));
                c4_s = _dot_5;
            }
            float cd_s = c4_s;
            dpa[0] = cd_s;
        }
        dpa[1] = 0.0f;
        if (1 < n) {
            unsigned int ra_o_1 = rb + 28672;
            ra_o_1 = ((ra_o_1 < 114688) ? ra_o_1 : ra_o_1 - 114688);
            unsigned int ra_a_1 = my_at + ra_o_1;
            unsigned int cd_at_1 = ra_a_1;
            asm volatile("cp.async.wait_group 5;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_1 + 0));
            float c4_s_1 = 0.0f;
            #pragma unroll
            for (int m_1 = 0; m_1 < 4; m_1++) {
                float _dot_6;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_6) : "r"(gw[m_1]), "r"(vw[m_1]), "f"(c4_s_1));
                c4_s_1 = _dot_6;
            }
            float cd_s_1 = c4_s_1;
            dpa[1] = cd_s_1;
        }
        unsigned int ra_o_2 = rb + 0;
        ra_o_2 = ((ra_o_2 < 114688) ? ra_o_2 : ra_o_2 - 114688);
        unsigned int ra_a_2 = my_at + ra_o_2;
        unsigned int tc_g_1 = ra_a_2;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_g_1 + 3584));
        if (0 < n) {
            unsigned int ra_o_3 = rb + 14336;
            ra_o_3 = ((ra_o_3 < 114688) ? ra_o_3 : ra_o_3 - 114688);
            unsigned int ra_a_3 = my_at + ra_o_3;
            unsigned int cd_at_2 = ra_a_3;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_2 + 3584));
            float c4_s_2 = 0.0f;
            #pragma unroll
            for (int m_2 = 0; m_2 < 4; m_2++) {
                float _dot_7;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_7) : "r"(gw[m_2]), "r"(vw[m_2]), "f"(c4_s_2));
                c4_s_2 = _dot_7;
            }
            float cd_s_2 = c4_s_2;
            float _add_8;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_8) : "f"(dpa[0]), "f"(cd_s_2));
            dpa[0] = _add_8;
        }
        if (1 < n) {
            unsigned int ra_o_4 = rb + 28672;
            ra_o_4 = ((ra_o_4 < 114688) ? ra_o_4 : ra_o_4 - 114688);
            unsigned int ra_a_4 = my_at + ra_o_4;
            unsigned int cd_at_3 = ra_a_4;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_3 + 3584));
            float c4_s_3 = 0.0f;
            #pragma unroll
            for (int m_3 = 0; m_3 < 4; m_3++) {
                float _dot_9;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_9) : "r"(gw[m_3]), "r"(vw[m_3]), "f"(c4_s_3));
                c4_s_3 = _dot_9;
            }
            float cd_s_3 = c4_s_3;
            float _add_10;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_10) : "f"(dpa[1]), "f"(cd_s_3));
            dpa[1] = _add_10;
        }
        unsigned int ra_o_5 = rb + 0;
        ra_o_5 = ((ra_o_5 < 114688) ? ra_o_5 : ra_o_5 - 114688);
        unsigned int ra_a_5 = my_at + ra_o_5;
        unsigned int tc_g_2 = ra_a_5;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_g_2 + 7168));
        if (0 < n) {
            unsigned int ra_o_6 = rb + 14336;
            ra_o_6 = ((ra_o_6 < 114688) ? ra_o_6 : ra_o_6 - 114688);
            unsigned int ra_a_6 = my_at + ra_o_6;
            unsigned int cd_at_4 = ra_a_6;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_4 + 7168));
            float c4_s_4 = 0.0f;
            #pragma unroll
            for (int m_4 = 0; m_4 < 4; m_4++) {
                float _dot_11;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_11) : "r"(gw[m_4]), "r"(vw[m_4]), "f"(c4_s_4));
                c4_s_4 = _dot_11;
            }
            float cd_s_4 = c4_s_4;
            float _add_12;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_12) : "f"(dpa[0]), "f"(cd_s_4));
            dpa[0] = _add_12;
        }
        if (1 < n) {
            unsigned int ra_o_7 = rb + 28672;
            ra_o_7 = ((ra_o_7 < 114688) ? ra_o_7 : ra_o_7 - 114688);
            unsigned int ra_a_7 = my_at + ra_o_7;
            unsigned int cd_at_5 = ra_a_7;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_5 + 7168));
            float c4_s_5 = 0.0f;
            #pragma unroll
            for (int m_5 = 0; m_5 < 4; m_5++) {
                float _dot_13;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_13) : "r"(gw[m_5]), "r"(vw[m_5]), "f"(c4_s_5));
                c4_s_5 = _dot_13;
            }
            float cd_s_5 = c4_s_5;
            float _add_14;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_14) : "f"(dpa[1]), "f"(cd_s_5));
            dpa[1] = _add_14;
        }
        unsigned int ra_o_8 = rb + 0;
        ra_o_8 = ((ra_o_8 < 114688) ? ra_o_8 : ra_o_8 - 114688);
        unsigned int ra_a_8 = my_at + ra_o_8;
        unsigned int tc_g_3 = ra_a_8;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_g_3 + 10752));
        if (0 < n) {
            unsigned int ra_o_9 = rb + 14336;
            ra_o_9 = ((ra_o_9 < 114688) ? ra_o_9 : ra_o_9 - 114688);
            unsigned int ra_a_9 = my_at + ra_o_9;
            unsigned int cd_at_6 = ra_a_9;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_6 + 10752));
            float c4_s_6 = 0.0f;
            #pragma unroll
            for (int m_6 = 0; m_6 < 4; m_6++) {
                float _dot_15;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_15) : "r"(gw[m_6]), "r"(vw[m_6]), "f"(c4_s_6));
                c4_s_6 = _dot_15;
            }
            float cd_s_6 = c4_s_6;
            float _add_16;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_16) : "f"(dpa[0]), "f"(cd_s_6));
            dpa[0] = _add_16;
        }
        if (1 < n) {
            unsigned int ra_o_10 = rb + 28672;
            ra_o_10 = ((ra_o_10 < 114688) ? ra_o_10 : ra_o_10 - 114688);
            unsigned int ra_a_10 = my_at + ra_o_10;
            unsigned int cd_at_7 = ra_a_10;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_7 + 10752));
            float c4_s_7 = 0.0f;
            #pragma unroll
            for (int m_7 = 0; m_7 < 4; m_7++) {
                float _dot_17;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_17) : "r"(gw[m_7]), "r"(vw[m_7]), "f"(c4_s_7));
                c4_s_7 = _dot_17;
            }
            float cd_s_7 = c4_s_7;
            float _add_18;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_18) : "f"(dpa[1]), "f"(cd_s_7));
            dpa[1] = _add_18;
        }
        q[0] = dpa[0];
        int pf_upper = lane & 16;
        float pf_keep = ((pf_upper != 0) ? dpa[1] : q[0]);
        float pf_send = ((pf_upper != 0) ? q[0] : dpa[1]);
        float _shfl_xor_sync_19 = __shfl_xor_sync(0xFFFFFFFF, pf_send, 16);
        q[0] = pf_keep + _shfl_xor_sync_19;
        float ps_own = q[0];
        float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 8);
        ps_own = ps_own + _shfl_xor_sync_20;
        float _shfl_xor_sync_21 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 4);
        ps_own = ps_own + _shfl_xor_sync_21;
        float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 2);
        ps_own = ps_own + _shfl_xor_sync_22;
        float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 1);
        ps_own = ps_own + _shfl_xor_sync_23;
        float lg_word = ps_own;
        int lg_row = xs * 28;
        if ((lane & 15) == 0) {
            wtab[lg_row + warp * 4 + (lane >> 4) + (lane >> 4 & 0)] = lg_word;
        }
        __syncthreads();
        alignas(8) float tr_w[7];
        #pragma unroll
        for (int wi = 0; wi < 7; wi++) {
            tr_w[wi] = wtab[lg_row + jl + wi * 4];
        }
        tr_w[0] = tr_w[0] + tr_w[1];
        tr_w[2] = tr_w[2] + tr_w[3];
        tr_w[4] = tr_w[4] + tr_w[5];
        tr_w[0] = tr_w[0] + tr_w[2];
        tr_w[4] = tr_w[4] + tr_w[6];
        tr_w[0] = tr_w[0] + tr_w[4];
        float lg_dp = tr_w[0];
        xs = 1 - xs;
        float lg_p = st[0];
        float lg_r = st[1];
        float _shfl_sync_24 = __shfl_sync(0xFFFFFFFF, lg_dp, tc_c);
        float lg_q = lg_dp - _shfl_sync_24;
        float lg_pq = ((act != 0) ? mul_f32_rn_noftz(lg_p, lg_q) : 0.0f);
        float lg_S = lg_pq;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            lg_S += __shfl_xor_sync(0xFFFFFFFF, lg_S, offset);
        float lg_ds = lg_p * (lg_q - lg_S);
        ga[0] = lg_p;
        ga[1] = lg_ds * lg_r;
        float _fdiv_25 = __fdiv_rn(lg_ds * st[2] * (lg_r * lg_r * lg_r), 7168.0f);
        ga[2] = _fdiv_25;
        unsigned int ra_o_11 = rb + 0;
        ra_o_11 = ((ra_o_11 < 114688) ? ra_o_11 : ra_o_11 - 114688);
        unsigned int ra_a_11 = my_at + ra_o_11;
        unsigned int tc_ga_0 = ra_a_11;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_ga_0 + 0));
        #pragma unroll
        for (int i_0 = 0; i_0 < 8; i_0++) {
            tk_w[i_0] = 0.0f;
        }
        unsigned int ra_o_12 = rb + 14336;
        ra_o_12 = ((ra_o_12 < 114688) ? ra_o_12 : ra_o_12 - 114688);
        unsigned int ra_a_12 = my_at + ra_o_12;
        unsigned int tc_va_0 = ra_a_12;
        if (0 < n) {
            float _shfl_sync_26 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_26;
            float _shfl_sync_27 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_27;
            float _shfl_sync_29 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_28;
            asm("neg.f32 %0, %1;" : "=f"(_neg_28) : "f"(_shfl_sync_29));
            pj4[2] = _neg_28;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_0 + 0));
            float2 ds_p2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv[8];
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float2 ds_v = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_8]));
                float2 ds_g = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_8]));
                float2 ds_wv = make_float2(wf[2 * m_8], wf[2 * m_8 + 1]);
                float2 ds_o = fma_f32x2_rn_noftz(ds_b2, ds_v, fma_f32x2_rn_noftz(ds_p2, ds_g, mul_f32x2_noftz(ds_a2, ds_wv)));
                float2 ds_t = fma_f32x2_rn_noftz(ds_a2, ds_v, make_float2(tk_w[2 * m_8], tk_w[2 * m_8 + 1]));
                ds_dv[2 * m_8] = ds_o.x;
                tk_w[2 * m_8] = ds_t.x;
                ds_dv[2 * m_8 + 1] = ds_o.y;
                tk_w[2 * m_8 + 1] = ds_t.y;
            }
            alignas(8) unsigned int ss_packed[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv[_lp*2 + 0], ds_dv[_lp*2+1 + 0]));
                ss_packed[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed)[0];
        }
        int ip_tok_31 = t + 2 * step;
        if (1 < n) {
            if (ip_tok_31 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_ga_0 + 0), "l"(v1 + ((long long)ip_tok_31 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_32 = t + 3 * step;
        if (ip_tok_32 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tc_va_0 + 0), "l"(dout + ((long long)ip_tok_32 * 7168ll + (long long)base)));
        }
        unsigned int ra_o_13 = rb + 28672;
        ra_o_13 = ((ra_o_13 < 114688) ? ra_o_13 : ra_o_13 - 114688);
        unsigned int ra_a_13 = my_at + ra_o_13;
        unsigned int tc_va_1 = ra_a_13;
        if (1 < n) {
            float _shfl_sync_30 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_30;
            float _shfl_sync_31 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_31;
            float _shfl_sync_33 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_32;
            asm("neg.f32 %0, %1;" : "=f"(_neg_32) : "f"(_shfl_sync_33));
            pj4[2] = _neg_32;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_1 + 0));
            float2 ds_p2_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_1[8];
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float2 ds_v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_9]));
                float2 ds_g_1 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_9]));
                float2 ds_wv_1 = make_float2(wf[2 * m_9], wf[2 * m_9 + 1]);
                float2 ds_o_1 = fma_f32x2_rn_noftz(ds_b2_1, ds_v_1, fma_f32x2_rn_noftz(ds_p2_1, ds_g_1, mul_f32x2_noftz(ds_a2_1, ds_wv_1)));
                float2 ds_t_1 = fma_f32x2_rn_noftz(ds_a2_1, ds_v_1, make_float2(tk_w[2 * m_9], tk_w[2 * m_9 + 1]));
                ds_dv_1[2 * m_9] = ds_o_1.x;
                tk_w[2 * m_9] = ds_t_1.x;
                ds_dv_1[2 * m_9 + 1] = ds_o_1.y;
                tk_w[2 * m_9 + 1] = ds_t_1.y;
            }
            alignas(8) unsigned int ss_packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_1[_lp*2 + 0], ds_dv_1[_lp*2+1 + 0]));
                ss_packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_1)[0];
        }
        int ip_tok_33 = t + 3 * step;
        if (0 < n) {
            if (ip_tok_33 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_1 + 0), "l"(v0 + ((long long)ip_tok_33 * 7168ll + (long long)base)));
            }
        }
        #pragma unroll
        for (int i_1_1 = 0; i_1_1 < 8; i_1_1++) {
            float _add_34;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_34) : "f"(blk[i_1_1]), "f"(tk_w[i_1_1]));
            blk[i_1_1] = _add_34;
        }
        unsigned int ra_o_14 = rb + 0;
        ra_o_14 = ((ra_o_14 < 114688) ? ra_o_14 : ra_o_14 - 114688);
        unsigned int ra_a_14 = my_at + ra_o_14;
        unsigned int tc_ga_1 = ra_a_14;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_ga_1 + 3584));
        #pragma unroll
        for (int i_2_1 = 0; i_2_1 < 8; i_2_1++) {
            tk_w[i_2_1] = 0.0f;
        }
        unsigned int ra_o_15 = rb + 14336;
        ra_o_15 = ((ra_o_15 < 114688) ? ra_o_15 : ra_o_15 - 114688);
        unsigned int ra_a_15 = my_at + ra_o_15;
        unsigned int tc_va_2 = ra_a_15;
        if (0 < n) {
            float _shfl_sync_35 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_35;
            float _shfl_sync_36 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_36;
            float _shfl_sync_38 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_37;
            asm("neg.f32 %0, %1;" : "=f"(_neg_37) : "f"(_shfl_sync_38));
            pj4[2] = _neg_37;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_2 + 3584));
            float2 ds_p2_2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_2[8];
            #pragma unroll
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float2 ds_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_10]));
                float2 ds_g_2 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_10]));
                float2 ds_wv_2 = make_float2(wf[8 + 2 * m_10], wf[8 + 2 * m_10 + 1]);
                float2 ds_o_2 = fma_f32x2_rn_noftz(ds_b2_2, ds_v_2, fma_f32x2_rn_noftz(ds_p2_2, ds_g_2, mul_f32x2_noftz(ds_a2_2, ds_wv_2)));
                float2 ds_t_2 = fma_f32x2_rn_noftz(ds_a2_2, ds_v_2, make_float2(tk_w[2 * m_10], tk_w[2 * m_10 + 1]));
                ds_dv_2[2 * m_10] = ds_o_2.x;
                tk_w[2 * m_10] = ds_t_2.x;
                ds_dv_2[2 * m_10 + 1] = ds_o_2.y;
                tk_w[2 * m_10 + 1] = ds_t_2.y;
            }
            alignas(8) unsigned int ss_packed_2[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_2[_lp*2 + 0], ds_dv_2[_lp*2+1 + 0]));
                ss_packed_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(base + 1792)))[0] = reinterpret_cast<int4*>(ss_packed_2)[0];
        }
        int ip_tok_34 = t + 2 * step;
        if (1 < n) {
            if (ip_tok_34 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_ga_1 + 3584), "l"(v1 + ((long long)ip_tok_34 * 7168ll + (long long)(base + 1792))));
            }
        }
        int ip_tok_35 = t + 3 * step;
        if (ip_tok_35 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tc_va_2 + 3584), "l"(dout + ((long long)ip_tok_35 * 7168ll + (long long)(base + 1792))));
        }
        unsigned int ra_o_16 = rb + 28672;
        ra_o_16 = ((ra_o_16 < 114688) ? ra_o_16 : ra_o_16 - 114688);
        unsigned int ra_a_16 = my_at + ra_o_16;
        unsigned int tc_va_3 = ra_a_16;
        if (1 < n) {
            float _shfl_sync_39 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_39;
            float _shfl_sync_40 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_40;
            float _shfl_sync_42 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_41;
            asm("neg.f32 %0, %1;" : "=f"(_neg_41) : "f"(_shfl_sync_42));
            pj4[2] = _neg_41;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_3 + 3584));
            float2 ds_p2_3 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_3 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_3 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_3[8];
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float2 ds_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_11]));
                float2 ds_g_3 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_11]));
                float2 ds_wv_3 = make_float2(wf[8 + 2 * m_11], wf[8 + 2 * m_11 + 1]);
                float2 ds_o_3 = fma_f32x2_rn_noftz(ds_b2_3, ds_v_3, fma_f32x2_rn_noftz(ds_p2_3, ds_g_3, mul_f32x2_noftz(ds_a2_3, ds_wv_3)));
                float2 ds_t_3 = fma_f32x2_rn_noftz(ds_a2_3, ds_v_3, make_float2(tk_w[2 * m_11], tk_w[2 * m_11 + 1]));
                ds_dv_3[2 * m_11] = ds_o_3.x;
                tk_w[2 * m_11] = ds_t_3.x;
                ds_dv_3[2 * m_11 + 1] = ds_o_3.y;
                tk_w[2 * m_11 + 1] = ds_t_3.y;
            }
            alignas(8) unsigned int ss_packed_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_3[_lp*2 + 0], ds_dv_3[_lp*2+1 + 0]));
                ss_packed_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(base + 1792)))[0] = reinterpret_cast<int4*>(ss_packed_3)[0];
        }
        int ip_tok_36 = t + 3 * step;
        if (0 < n) {
            if (ip_tok_36 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_3 + 3584), "l"(v0 + ((long long)ip_tok_36 * 7168ll + (long long)(base + 1792))));
            }
        }
        #pragma unroll
        for (int i_3_1 = 0; i_3_1 < 8; i_3_1++) {
            float _add_43;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_43) : "f"(blk[8 + i_3_1]), "f"(tk_w[i_3_1]));
            blk[8 + i_3_1] = _add_43;
        }
        unsigned int ra_o_17 = rb + 0;
        ra_o_17 = ((ra_o_17 < 114688) ? ra_o_17 : ra_o_17 - 114688);
        unsigned int ra_a_17 = my_at + ra_o_17;
        unsigned int tc_ga_2 = ra_a_17;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_ga_2 + 7168));
        #pragma unroll
        for (int i_4_1 = 0; i_4_1 < 8; i_4_1++) {
            tk_w[i_4_1] = 0.0f;
        }
        unsigned int ra_o_18 = rb + 14336;
        ra_o_18 = ((ra_o_18 < 114688) ? ra_o_18 : ra_o_18 - 114688);
        unsigned int ra_a_18 = my_at + ra_o_18;
        unsigned int tc_va_4 = ra_a_18;
        if (0 < n) {
            float _shfl_sync_44 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_44;
            float _shfl_sync_45 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_45;
            float _shfl_sync_47 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_46;
            asm("neg.f32 %0, %1;" : "=f"(_neg_46) : "f"(_shfl_sync_47));
            pj4[2] = _neg_46;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_4 + 7168));
            float2 ds_p2_4 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_4 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_4 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_4[8];
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 ds_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_12]));
                float2 ds_g_4 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_12]));
                float2 ds_wv_4 = make_float2(wf[16 + 2 * m_12], wf[16 + 2 * m_12 + 1]);
                float2 ds_o_4 = fma_f32x2_rn_noftz(ds_b2_4, ds_v_4, fma_f32x2_rn_noftz(ds_p2_4, ds_g_4, mul_f32x2_noftz(ds_a2_4, ds_wv_4)));
                float2 ds_t_4 = fma_f32x2_rn_noftz(ds_a2_4, ds_v_4, make_float2(tk_w[2 * m_12], tk_w[2 * m_12 + 1]));
                ds_dv_4[2 * m_12] = ds_o_4.x;
                tk_w[2 * m_12] = ds_t_4.x;
                ds_dv_4[2 * m_12 + 1] = ds_o_4.y;
                tk_w[2 * m_12 + 1] = ds_t_4.y;
            }
            alignas(8) unsigned int ss_packed_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_4[_lp*2 + 0], ds_dv_4[_lp*2+1 + 0]));
                ss_packed_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_4)[0];
        }
        int ip_tok_37 = t + 2 * step;
        if (1 < n) {
            if (ip_tok_37 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_ga_2 + 7168), "l"(v1 + ((long long)ip_tok_37 * 7168ll + (long long)(base + 3584))));
            }
        }
        int ip_tok_38 = t + 3 * step;
        if (ip_tok_38 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tc_va_4 + 7168), "l"(dout + ((long long)ip_tok_38 * 7168ll + (long long)(base + 3584))));
        }
        unsigned int ra_o_19 = rb + 28672;
        ra_o_19 = ((ra_o_19 < 114688) ? ra_o_19 : ra_o_19 - 114688);
        unsigned int ra_a_19 = my_at + ra_o_19;
        unsigned int tc_va_5 = ra_a_19;
        if (1 < n) {
            float _shfl_sync_48 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_48;
            float _shfl_sync_49 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_49;
            float _shfl_sync_51 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_50;
            asm("neg.f32 %0, %1;" : "=f"(_neg_50) : "f"(_shfl_sync_51));
            pj4[2] = _neg_50;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_5 + 7168));
            float2 ds_p2_5 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_5 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_5 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_5[8];
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float2 ds_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_13]));
                float2 ds_g_5 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_13]));
                float2 ds_wv_5 = make_float2(wf[16 + 2 * m_13], wf[16 + 2 * m_13 + 1]);
                float2 ds_o_5 = fma_f32x2_rn_noftz(ds_b2_5, ds_v_5, fma_f32x2_rn_noftz(ds_p2_5, ds_g_5, mul_f32x2_noftz(ds_a2_5, ds_wv_5)));
                float2 ds_t_5 = fma_f32x2_rn_noftz(ds_a2_5, ds_v_5, make_float2(tk_w[2 * m_13], tk_w[2 * m_13 + 1]));
                ds_dv_5[2 * m_13] = ds_o_5.x;
                tk_w[2 * m_13] = ds_t_5.x;
                ds_dv_5[2 * m_13 + 1] = ds_o_5.y;
                tk_w[2 * m_13 + 1] = ds_t_5.y;
            }
            alignas(8) unsigned int ss_packed_5[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_5[_lp*2 + 0], ds_dv_5[_lp*2+1 + 0]));
                ss_packed_5[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_5)[0];
        }
        int ip_tok_39 = t + 3 * step;
        if (0 < n) {
            if (ip_tok_39 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_5 + 7168), "l"(v0 + ((long long)ip_tok_39 * 7168ll + (long long)(base + 3584))));
            }
        }
        #pragma unroll
        for (int i_5 = 0; i_5 < 8; i_5++) {
            float _add_52;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_52) : "f"(blk[16 + i_5]), "f"(tk_w[i_5]));
            blk[16 + i_5] = _add_52;
        }
        unsigned int ra_o_20 = rb + 0;
        ra_o_20 = ((ra_o_20 < 114688) ? ra_o_20 : ra_o_20 - 114688);
        unsigned int ra_a_20 = my_at + ra_o_20;
        unsigned int tc_ga_3 = ra_a_20;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_ga_3 + 10752));
        #pragma unroll
        for (int i_6 = 0; i_6 < 8; i_6++) {
            tk_w[i_6] = 0.0f;
        }
        unsigned int ra_o_21 = rb + 14336;
        ra_o_21 = ((ra_o_21 < 114688) ? ra_o_21 : ra_o_21 - 114688);
        unsigned int ra_a_21 = my_at + ra_o_21;
        unsigned int tc_va_6 = ra_a_21;
        if (0 < n) {
            float _shfl_sync_53 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_53;
            float _shfl_sync_54 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_54;
            float _shfl_sync_56 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_55;
            asm("neg.f32 %0, %1;" : "=f"(_neg_55) : "f"(_shfl_sync_56));
            pj4[2] = _neg_55;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_6 + 10752));
            float2 ds_p2_6 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_6 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_6 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_6[8];
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 ds_v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_14]));
                float2 ds_g_6 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_14]));
                float2 ds_wv_6 = make_float2(wf[24 + 2 * m_14], wf[24 + 2 * m_14 + 1]);
                float2 ds_o_6 = fma_f32x2_rn_noftz(ds_b2_6, ds_v_6, fma_f32x2_rn_noftz(ds_p2_6, ds_g_6, mul_f32x2_noftz(ds_a2_6, ds_wv_6)));
                float2 ds_t_6 = fma_f32x2_rn_noftz(ds_a2_6, ds_v_6, make_float2(tk_w[2 * m_14], tk_w[2 * m_14 + 1]));
                ds_dv_6[2 * m_14] = ds_o_6.x;
                tk_w[2 * m_14] = ds_t_6.x;
                ds_dv_6[2 * m_14 + 1] = ds_o_6.y;
                tk_w[2 * m_14 + 1] = ds_t_6.y;
            }
            alignas(8) unsigned int ss_packed_6[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_6[_lp*2 + 0], ds_dv_6[_lp*2+1 + 0]));
                ss_packed_6[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(base + 5376)))[0] = reinterpret_cast<int4*>(ss_packed_6)[0];
        }
        int ip_tok_40 = t + 2 * step;
        if (1 < n) {
            if (ip_tok_40 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_ga_3 + 10752), "l"(v1 + ((long long)ip_tok_40 * 7168ll + (long long)(base + 5376))));
            }
        }
        asm volatile("cp.async.commit_group;");
        int ip_tok_41 = t + 3 * step;
        if (ip_tok_41 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tc_va_6 + 10752), "l"(dout + ((long long)ip_tok_41 * 7168ll + (long long)(base + 5376))));
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_22 = rb + 28672;
        ra_o_22 = ((ra_o_22 < 114688) ? ra_o_22 : ra_o_22 - 114688);
        unsigned int ra_a_22 = my_at + ra_o_22;
        unsigned int tc_va_7 = ra_a_22;
        if (1 < n) {
            float _shfl_sync_57 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_57;
            float _shfl_sync_58 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_58;
            float _shfl_sync_60 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_59;
            asm("neg.f32 %0, %1;" : "=f"(_neg_59) : "f"(_shfl_sync_60));
            pj4[2] = _neg_59;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_7 + 10752));
            float2 ds_p2_7 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_7 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_7 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_7[8];
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float2 ds_v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_15]));
                float2 ds_g_7 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_15]));
                float2 ds_wv_7 = make_float2(wf[24 + 2 * m_15], wf[24 + 2 * m_15 + 1]);
                float2 ds_o_7 = fma_f32x2_rn_noftz(ds_b2_7, ds_v_7, fma_f32x2_rn_noftz(ds_p2_7, ds_g_7, mul_f32x2_noftz(ds_a2_7, ds_wv_7)));
                float2 ds_t_7 = fma_f32x2_rn_noftz(ds_a2_7, ds_v_7, make_float2(tk_w[2 * m_15], tk_w[2 * m_15 + 1]));
                ds_dv_7[2 * m_15] = ds_o_7.x;
                tk_w[2 * m_15] = ds_t_7.x;
                ds_dv_7[2 * m_15 + 1] = ds_o_7.y;
                tk_w[2 * m_15 + 1] = ds_t_7.y;
            }
            alignas(8) unsigned int ss_packed_7[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_7[_lp*2 + 0], ds_dv_7[_lp*2+1 + 0]));
                ss_packed_7[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(base + 5376)))[0] = reinterpret_cast<int4*>(ss_packed_7)[0];
        }
        int ip_tok_42 = t + 3 * step;
        if (0 < n) {
            if (ip_tok_42 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_7 + 10752), "l"(v0 + ((long long)ip_tok_42 * 7168ll + (long long)(base + 5376))));
            }
        }
        asm volatile("cp.async.commit_group;");
        #pragma unroll
        for (int i_7 = 0; i_7 < 8; i_7++) {
            float _add_61;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_61) : "f"(blk[24 + i_7]), "f"(tk_w[i_7]));
            blk[24 + i_7] = _add_61;
        }
        nblk = nblk + 1;
        if (nblk == 64) {
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)base) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_8 = 0; i_8 < 4; i_8++) {
                    float _add_63;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_63) : "f"(f4[i_8]), "f"(blk[i_8]));
                    f4[i_8] = _add_63;
                }
            } else {
                #pragma unroll
                for (int i_9 = 0; i_9 < 4; i_9++) {
                    f4[i_9] = blk[i_9];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)base)) + 0) = _v4;
            }
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 4)) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_10 = 0; i_10 < 4; i_10++) {
                    float _add_65;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_65) : "f"(f4[i_10]), "f"(blk[4 + i_10]));
                    f4[i_10] = _add_65;
                }
            } else {
                #pragma unroll
                for (int i_11 = 0; i_11 < 4; i_11++) {
                    f4[i_11] = blk[4 + i_11];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 4))) + 0) = _v4;
            }
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 1792)) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_12 = 0; i_12 < 4; i_12++) {
                    float _add_67;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_67) : "f"(f4[i_12]), "f"(blk[8 + i_12]));
                    f4[i_12] = _add_67;
                }
            } else {
                #pragma unroll
                for (int i_13 = 0; i_13 < 4; i_13++) {
                    f4[i_13] = blk[8 + i_13];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 1792))) + 0) = _v4;
            }
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 1792 + 4)) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_14 = 0; i_14 < 4; i_14++) {
                    float _add_69;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_69) : "f"(f4[i_14]), "f"(blk[12 + i_14]));
                    f4[i_14] = _add_69;
                }
            } else {
                #pragma unroll
                for (int i_15 = 0; i_15 < 4; i_15++) {
                    f4[i_15] = blk[12 + i_15];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 1792 + 4))) + 0) = _v4;
            }
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 3584)) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_16 = 0; i_16 < 4; i_16++) {
                    float _add_71;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_71) : "f"(f4[i_16]), "f"(blk[16 + i_16]));
                    f4[i_16] = _add_71;
                }
            } else {
                #pragma unroll
                for (int i_17 = 0; i_17 < 4; i_17++) {
                    f4[i_17] = blk[16 + i_17];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 3584))) + 0) = _v4;
            }
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 3584 + 4)) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_18 = 0; i_18 < 4; i_18++) {
                    float _add_73;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_73) : "f"(f4[i_18]), "f"(blk[20 + i_18]));
                    f4[i_18] = _add_73;
                }
            } else {
                #pragma unroll
                for (int i_19 = 0; i_19 < 4; i_19++) {
                    f4[i_19] = blk[20 + i_19];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 3584 + 4))) + 0) = _v4;
            }
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 5376)) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_20 = 0; i_20 < 4; i_20++) {
                    float _add_75;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_75) : "f"(f4[i_20]), "f"(blk[24 + i_20]));
                    f4[i_20] = _add_75;
                }
            } else {
                #pragma unroll
                for (int i_21 = 0; i_21 < 4; i_21++) {
                    f4[i_21] = blk[24 + i_21];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 5376))) + 0) = _v4;
            }
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 5376 + 4)) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_22 = 0; i_22 < 4; i_22++) {
                    float _add_77;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_77) : "f"(f4[i_22]), "f"(blk[28 + i_22]));
                    f4[i_22] = _add_77;
                }
            } else {
                #pragma unroll
                for (int i_23 = 0; i_23 < 4; i_23++) {
                    f4[i_23] = blk[28 + i_23];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 5376 + 4))) + 0) = _v4;
            }
            #pragma unroll
            for (int i_24 = 0; i_24 < 32; i_24++) {
                blk[i_24] = 0.0f;
            }
            nclosed = 1;
            nblk = 0;
        }
        #pragma unroll
        for (int i_25 = 0; i_25 < 3; i_25++) {
            st[i_25] = sn[i_25];
        }
        rb = rb + 43008;
        rb = ((rb < 114688) ? rb : rb - 114688);
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)base) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_24_1 = 0; i_24_1 < 4; i_24_1++) {
            float _add_79;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_79) : "f"(f4[i_24_1]), "f"(blk[i_24_1]));
            f4[i_24_1] = _add_79;
        }
    } else {
        #pragma unroll
        for (int i_25_1 = 0; i_25_1 < 4; i_25_1++) {
            f4[i_25_1] = blk[i_25_1];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)base)) + 0) = _v4;
    }
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 4)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_26 = 0; i_26 < 4; i_26++) {
            float _add_81;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_81) : "f"(f4[i_26]), "f"(blk[4 + i_26]));
            f4[i_26] = _add_81;
        }
    } else {
        #pragma unroll
        for (int i_27 = 0; i_27 < 4; i_27++) {
            f4[i_27] = blk[4 + i_27];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 4))) + 0) = _v4;
    }
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 1792)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_28 = 0; i_28 < 4; i_28++) {
            float _add_83;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_83) : "f"(f4[i_28]), "f"(blk[8 + i_28]));
            f4[i_28] = _add_83;
        }
    } else {
        #pragma unroll
        for (int i_29 = 0; i_29 < 4; i_29++) {
            f4[i_29] = blk[8 + i_29];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 1792))) + 0) = _v4;
    }
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 1792 + 4)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_30 = 0; i_30 < 4; i_30++) {
            float _add_85;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_85) : "f"(f4[i_30]), "f"(blk[12 + i_30]));
            f4[i_30] = _add_85;
        }
    } else {
        #pragma unroll
        for (int i_31 = 0; i_31 < 4; i_31++) {
            f4[i_31] = blk[12 + i_31];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 1792 + 4))) + 0) = _v4;
    }
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 3584)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_32 = 0; i_32 < 4; i_32++) {
            float _add_87;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_87) : "f"(f4[i_32]), "f"(blk[16 + i_32]));
            f4[i_32] = _add_87;
        }
    } else {
        #pragma unroll
        for (int i_33 = 0; i_33 < 4; i_33++) {
            f4[i_33] = blk[16 + i_33];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 3584))) + 0) = _v4;
    }
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 3584 + 4)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_34 = 0; i_34 < 4; i_34++) {
            float _add_89;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_89) : "f"(f4[i_34]), "f"(blk[20 + i_34]));
            f4[i_34] = _add_89;
        }
    } else {
        #pragma unroll
        for (int i_35 = 0; i_35 < 4; i_35++) {
            f4[i_35] = blk[20 + i_35];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 3584 + 4))) + 0) = _v4;
    }
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 5376)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_36 = 0; i_36 < 4; i_36++) {
            float _add_91;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_91) : "f"(f4[i_36]), "f"(blk[24 + i_36]));
            f4[i_36] = _add_91;
        }
    } else {
        #pragma unroll
        for (int i_37 = 0; i_37 < 4; i_37++) {
            f4[i_37] = blk[24 + i_37];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 5376))) + 0) = _v4;
    }
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 5376 + 4)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_38 = 0; i_38 < 4; i_38++) {
            float _add_93;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_93) : "f"(f4[i_38]), "f"(blk[28 + i_38]));
            f4[i_38] = _add_93;
        }
    } else {
        #pragma unroll
        for (int i_39 = 0; i_39 < 4; i_39++) {
            f4[i_39] = blk[28 + i_39];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 5376 + 4))) + 0) = _v4;
    }
}

} // extern "C"
