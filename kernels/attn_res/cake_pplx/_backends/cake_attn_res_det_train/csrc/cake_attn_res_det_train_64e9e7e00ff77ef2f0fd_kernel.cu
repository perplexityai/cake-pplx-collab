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
kernel_cake_attn_res_det_train_64e9e7e00ff77ef2f0fd(__nv_bfloat16* __restrict__ dout, __nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, __nv_bfloat16* __restrict__ dv0, __nv_bfloat16* __restrict__ dv1, __nv_bfloat16* __restrict__ dv2, __nv_bfloat16* __restrict__ dv3, __nv_bfloat16* __restrict__ dv4, __nv_bfloat16* __restrict__ dv5, __nv_bfloat16* __restrict__ dv6, __nv_bfloat16* __restrict__ dv7, __nv_bfloat16* __restrict__ dv8, float* __restrict__ dw_rows, int T, int n)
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
    int jl = ((lane) < (2) ? (lane) : (2));
    int act = ((lane < n) ? 1 : 0);
    unsigned int my_at = stage_addr + (unsigned int)(16 * tid);
    alignas(8) unsigned int gw[4];
    alignas(8) unsigned int vw[4];
    alignas(8) float tk_w[8];
    alignas(8) float st[3];
    alignas(8) float sn[3];
    alignas(8) float ga[3];
    alignas(8) float pj4[4];
    alignas(8) float q[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        q[i] = 0.0f;
    }
    alignas(8) float dpa[3];
    alignas(8) float blk[32];
    #pragma unroll
    for (int i_1 = 0; i_1 < 32; i_1++) {
        blk[i_1] = 0.0f;
    }
    alignas(8) float f4[4];
    int nclosed = 0;
    int nblk = 0;
    int xs = 0;
    unsigned int rq = 0;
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
    int ip_tok_11 = first;
    if (2 < n) {
        if (ip_tok_11 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 43008 + 0), "l"(v2 + ((long long)ip_tok_11 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_12 = first;
    if (2 < n) {
        if (ip_tok_12 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 43008 + 3584), "l"(v2 + ((long long)ip_tok_12 * 7168ll + (long long)(base + 1792))));
        }
    }
    int ip_tok_13 = first;
    if (2 < n) {
        if (ip_tok_13 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 43008 + 7168), "l"(v2 + ((long long)ip_tok_13 * 7168ll + (long long)(base + 3584))));
        }
    }
    int ip_tok_14 = first;
    if (2 < n) {
        if (ip_tok_14 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 43008 + 10752), "l"(v2 + ((long long)ip_tok_14 * 7168ll + (long long)(base + 5376))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_15 = first + step;
    if (ip_tok_15 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 57344 + 0), "l"(dout + ((long long)ip_tok_15 * 7168ll + (long long)base)));
    }
    int ip_tok_16 = first + step;
    if (ip_tok_16 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 57344 + 3584), "l"(dout + ((long long)ip_tok_16 * 7168ll + (long long)(base + 1792))));
    }
    int ip_tok_17 = first + step;
    if (ip_tok_17 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 57344 + 7168), "l"(dout + ((long long)ip_tok_17 * 7168ll + (long long)(base + 3584))));
    }
    int ip_tok_18 = first + step;
    if (ip_tok_18 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 57344 + 10752), "l"(dout + ((long long)ip_tok_18 * 7168ll + (long long)(base + 5376))));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_19 = first + step;
    if (0 < n) {
        if (ip_tok_19 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 0), "l"(v0 + ((long long)ip_tok_19 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_20 = first + step;
    if (0 < n) {
        if (ip_tok_20 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 3584), "l"(v0 + ((long long)ip_tok_20 * 7168ll + (long long)(base + 1792))));
        }
    }
    int ip_tok_21 = first + step;
    if (0 < n) {
        if (ip_tok_21 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 7168), "l"(v0 + ((long long)ip_tok_21 * 7168ll + (long long)(base + 3584))));
        }
    }
    int ip_tok_22 = first + step;
    if (0 < n) {
        if (ip_tok_22 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 10752), "l"(v0 + ((long long)ip_tok_22 * 7168ll + (long long)(base + 5376))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_23 = first + step;
    if (1 < n) {
        if (ip_tok_23 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 0), "l"(v1 + ((long long)ip_tok_23 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_24 = first + step;
    if (1 < n) {
        if (ip_tok_24 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 3584), "l"(v1 + ((long long)ip_tok_24 * 7168ll + (long long)(base + 1792))));
        }
    }
    int ip_tok_25 = first + step;
    if (1 < n) {
        if (ip_tok_25 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 7168), "l"(v1 + ((long long)ip_tok_25 * 7168ll + (long long)(base + 3584))));
        }
    }
    int ip_tok_26 = first + step;
    if (1 < n) {
        if (ip_tok_26 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 10752), "l"(v1 + ((long long)ip_tok_26 * 7168ll + (long long)(base + 5376))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_27 = first + step;
    if (2 < n) {
        if (ip_tok_27 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 0), "l"(v2 + ((long long)ip_tok_27 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_28 = first + step;
    if (2 < n) {
        if (ip_tok_28 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 3584), "l"(v2 + ((long long)ip_tok_28 * 7168ll + (long long)(base + 1792))));
        }
    }
    int ip_tok_29 = first + step;
    if (2 < n) {
        if (ip_tok_29 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 7168), "l"(v2 + ((long long)ip_tok_29 * 7168ll + (long long)(base + 3584))));
        }
    }
    int ip_tok_30 = first + step;
    if (2 < n) {
        if (ip_tok_30 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 10752), "l"(v2 + ((long long)ip_tok_30 * 7168ll + (long long)(base + 5376))));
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
        unsigned int ra_a = my_at + rq % 8 * 14336;
        unsigned int tc_g_0 = ra_a;
        asm volatile("cp.async.wait_group 7;");
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_g_0 + 0));
        dpa[0] = 0.0f;
        if (0 < n) {
            unsigned int ra_a_0 = my_at + (rq + 1) % 8 * 14336;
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
            unsigned int ra_a_1 = my_at + (rq + 2) % 8 * 14336;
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
        dpa[2] = 0.0f;
        if (2 < n) {
            unsigned int ra_a_2 = my_at + (rq + 3) % 8 * 14336;
            unsigned int cd_at_2 = ra_a_2;
            asm volatile("cp.async.wait_group 4;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_2 + 0));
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
            dpa[2] = cd_s_2;
        }
        unsigned int ra_a_3 = my_at + rq % 8 * 14336;
        unsigned int tc_g_1 = ra_a_3;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_g_1 + 3584));
        if (0 < n) {
            unsigned int ra_a_4 = my_at + (rq + 1) % 8 * 14336;
            unsigned int cd_at_3 = ra_a_4;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_3 + 3584));
            float c4_s_3 = 0.0f;
            #pragma unroll
            for (int m_3 = 0; m_3 < 4; m_3++) {
                float _dot_8;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_8) : "r"(gw[m_3]), "r"(vw[m_3]), "f"(c4_s_3));
                c4_s_3 = _dot_8;
            }
            float cd_s_3 = c4_s_3;
            float _add_9;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_9) : "f"(dpa[0]), "f"(cd_s_3));
            dpa[0] = _add_9;
        }
        if (1 < n) {
            unsigned int ra_a_5 = my_at + (rq + 2) % 8 * 14336;
            unsigned int cd_at_4 = ra_a_5;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_4 + 3584));
            float c4_s_4 = 0.0f;
            #pragma unroll
            for (int m_4 = 0; m_4 < 4; m_4++) {
                float _dot_10;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_10) : "r"(gw[m_4]), "r"(vw[m_4]), "f"(c4_s_4));
                c4_s_4 = _dot_10;
            }
            float cd_s_4 = c4_s_4;
            float _add_11;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_11) : "f"(dpa[1]), "f"(cd_s_4));
            dpa[1] = _add_11;
        }
        if (2 < n) {
            unsigned int ra_a_6 = my_at + (rq + 3) % 8 * 14336;
            unsigned int cd_at_5 = ra_a_6;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_5 + 3584));
            float c4_s_5 = 0.0f;
            #pragma unroll
            for (int m_5 = 0; m_5 < 4; m_5++) {
                float _dot_12;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_12) : "r"(gw[m_5]), "r"(vw[m_5]), "f"(c4_s_5));
                c4_s_5 = _dot_12;
            }
            float cd_s_5 = c4_s_5;
            float _add_13;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_13) : "f"(dpa[2]), "f"(cd_s_5));
            dpa[2] = _add_13;
        }
        unsigned int ra_a_7 = my_at + rq % 8 * 14336;
        unsigned int tc_g_2 = ra_a_7;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_g_2 + 7168));
        if (0 < n) {
            unsigned int ra_a_8 = my_at + (rq + 1) % 8 * 14336;
            unsigned int cd_at_6 = ra_a_8;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_6 + 7168));
            float c4_s_6 = 0.0f;
            #pragma unroll
            for (int m_6 = 0; m_6 < 4; m_6++) {
                float _dot_14;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_14) : "r"(gw[m_6]), "r"(vw[m_6]), "f"(c4_s_6));
                c4_s_6 = _dot_14;
            }
            float cd_s_6 = c4_s_6;
            float _add_15;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_15) : "f"(dpa[0]), "f"(cd_s_6));
            dpa[0] = _add_15;
        }
        if (1 < n) {
            unsigned int ra_a_9 = my_at + (rq + 2) % 8 * 14336;
            unsigned int cd_at_7 = ra_a_9;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_7 + 7168));
            float c4_s_7 = 0.0f;
            #pragma unroll
            for (int m_7 = 0; m_7 < 4; m_7++) {
                float _dot_16;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_16) : "r"(gw[m_7]), "r"(vw[m_7]), "f"(c4_s_7));
                c4_s_7 = _dot_16;
            }
            float cd_s_7 = c4_s_7;
            float _add_17;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_17) : "f"(dpa[1]), "f"(cd_s_7));
            dpa[1] = _add_17;
        }
        if (2 < n) {
            unsigned int ra_a_10 = my_at + (rq + 3) % 8 * 14336;
            unsigned int cd_at_8 = ra_a_10;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_8 + 7168));
            float c4_s_8 = 0.0f;
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float _dot_18;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_18) : "r"(gw[m_8]), "r"(vw[m_8]), "f"(c4_s_8));
                c4_s_8 = _dot_18;
            }
            float cd_s_8 = c4_s_8;
            float _add_19;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_19) : "f"(dpa[2]), "f"(cd_s_8));
            dpa[2] = _add_19;
        }
        unsigned int ra_a_11 = my_at + rq % 8 * 14336;
        unsigned int tc_g_3 = ra_a_11;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_g_3 + 10752));
        if (0 < n) {
            unsigned int ra_a_12 = my_at + (rq + 1) % 8 * 14336;
            unsigned int cd_at_9 = ra_a_12;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_9 + 10752));
            float c4_s_9 = 0.0f;
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float _dot_20;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_20) : "r"(gw[m_9]), "r"(vw[m_9]), "f"(c4_s_9));
                c4_s_9 = _dot_20;
            }
            float cd_s_9 = c4_s_9;
            float _add_21;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_21) : "f"(dpa[0]), "f"(cd_s_9));
            dpa[0] = _add_21;
        }
        if (1 < n) {
            unsigned int ra_a_13 = my_at + (rq + 2) % 8 * 14336;
            unsigned int cd_at_10 = ra_a_13;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_10 + 10752));
            float c4_s_10 = 0.0f;
            #pragma unroll
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float _dot_22;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_22) : "r"(gw[m_10]), "r"(vw[m_10]), "f"(c4_s_10));
                c4_s_10 = _dot_22;
            }
            float cd_s_10 = c4_s_10;
            float _add_23;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_23) : "f"(dpa[1]), "f"(cd_s_10));
            dpa[1] = _add_23;
        }
        if (2 < n) {
            unsigned int ra_a_14 = my_at + (rq + 3) % 8 * 14336;
            unsigned int cd_at_11 = ra_a_14;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cd_at_11 + 10752));
            float c4_s_11 = 0.0f;
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float _dot_24;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_24) : "r"(gw[m_11]), "r"(vw[m_11]), "f"(c4_s_11));
                c4_s_11 = _dot_24;
            }
            float cd_s_11 = c4_s_11;
            float _add_25;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_25) : "f"(dpa[2]), "f"(cd_s_11));
            dpa[2] = _add_25;
        }
        q[0] = dpa[0];
        q[1] = dpa[1];
        int pf_upper = lane & 16;
        float pf_keep = ((pf_upper != 0) ? 0.0f : q[1]);
        float pf_send = ((pf_upper != 0) ? q[1] : 0.0f);
        float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, pf_send, 16);
        q[1] = pf_keep + _shfl_xor_sync_26;
        int pf_upper_0 = lane & 16;
        float pf_keep_0 = ((pf_upper_0 != 0) ? dpa[2] : q[0]);
        float pf_send_0 = ((pf_upper_0 != 0) ? q[0] : dpa[2]);
        float _shfl_xor_sync_27 = __shfl_xor_sync(0xFFFFFFFF, pf_send_0, 16);
        q[0] = pf_keep_0 + _shfl_xor_sync_27;
        #pragma unroll
        for (int i_0 = 0; i_0 < 1; i_0++) {
            int ps_upper_0 = lane & 8;
            float ps_keep_0 = ((ps_upper_0 != 0) ? q[1 + i_0] : q[i_0]);
            float ps_send_0 = ((ps_upper_0 != 0) ? q[i_0] : q[1 + i_0]);
            float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, ps_send_0, 8);
            q[i_0] = ps_keep_0 + _shfl_xor_sync_28;
        }
        float ps_own = q[0];
        float _shfl_xor_sync_29 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 4);
        ps_own = ps_own + _shfl_xor_sync_29;
        float _shfl_xor_sync_30 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 2);
        ps_own = ps_own + _shfl_xor_sync_30;
        float _shfl_xor_sync_31 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 1);
        ps_own = ps_own + _shfl_xor_sync_31;
        float lg_word = ps_own;
        int lg_row = xs * 28;
        if ((lane & 7) == 0) {
            wtab[lg_row + warp * 4 + (lane >> 4) * 2 + (lane >> 3 & 1)] = lg_word;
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
        float _shfl_sync_32 = __shfl_sync(0xFFFFFFFF, lg_dp, tc_c);
        float lg_q = lg_dp - _shfl_sync_32;
        float lg_pq = ((act != 0) ? mul_f32_rn_noftz(lg_p, lg_q) : 0.0f);
        float lg_S = lg_pq;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            lg_S += __shfl_xor_sync(0xFFFFFFFF, lg_S, offset);
        float lg_ds = lg_p * (lg_q - lg_S);
        ga[0] = lg_p;
        ga[1] = lg_ds * lg_r;
        float _fdiv_33 = __fdiv_rn(lg_ds * st[2] * (lg_r * lg_r * lg_r), 7168.0f);
        ga[2] = _fdiv_33;
        unsigned int ra_a_15 = my_at + rq % 8 * 14336;
        unsigned int tc_ga_0 = ra_a_15;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_ga_0 + 0));
        #pragma unroll
        for (int i_1_1 = 0; i_1_1 < 8; i_1_1++) {
            tk_w[i_1_1] = 0.0f;
        }
        unsigned int ra_a_16 = my_at + (rq + 1) % 8 * 14336;
        unsigned int tc_va_0 = ra_a_16;
        if (0 < n) {
            float _shfl_sync_34 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_34;
            float _shfl_sync_35 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_35;
            float _shfl_sync_37 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_36;
            asm("neg.f32 %0, %1;" : "=f"(_neg_36) : "f"(_shfl_sync_37));
            pj4[2] = _neg_36;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_0 + 0));
            float2 ds_p2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv[8];
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 ds_v = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_12]));
                float2 ds_g = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_12]));
                float2 ds_wv = make_float2(wf[2 * m_12], wf[2 * m_12 + 1]);
                float2 ds_o = fma_f32x2_rn_noftz(ds_b2, ds_v, fma_f32x2_rn_noftz(ds_p2, ds_g, mul_f32x2_noftz(ds_a2, ds_wv)));
                float2 ds_t = fma_f32x2_rn_noftz(ds_a2, ds_v, make_float2(tk_w[2 * m_12], tk_w[2 * m_12 + 1]));
                ds_dv[2 * m_12] = ds_o.x;
                tk_w[2 * m_12] = ds_t.x;
                ds_dv[2 * m_12 + 1] = ds_o.y;
                tk_w[2 * m_12 + 1] = ds_t.y;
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
        if (ip_tok_31 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tc_ga_0 + 0), "l"(dout + ((long long)ip_tok_31 * 7168ll + (long long)base)));
        }
        int ip_tok_32 = t + 2 * step;
        if (0 < n) {
            if (ip_tok_32 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_0 + 0), "l"(v0 + ((long long)ip_tok_32 * 7168ll + (long long)base)));
            }
        }
        unsigned int ra_a_17 = my_at + (rq + 2) % 8 * 14336;
        unsigned int tc_va_1 = ra_a_17;
        if (1 < n) {
            float _shfl_sync_38 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_38;
            float _shfl_sync_39 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_39;
            float _shfl_sync_41 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_40;
            asm("neg.f32 %0, %1;" : "=f"(_neg_40) : "f"(_shfl_sync_41));
            pj4[2] = _neg_40;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_1 + 0));
            float2 ds_p2_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_1[8];
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float2 ds_v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_13]));
                float2 ds_g_1 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_13]));
                float2 ds_wv_1 = make_float2(wf[2 * m_13], wf[2 * m_13 + 1]);
                float2 ds_o_1 = fma_f32x2_rn_noftz(ds_b2_1, ds_v_1, fma_f32x2_rn_noftz(ds_p2_1, ds_g_1, mul_f32x2_noftz(ds_a2_1, ds_wv_1)));
                float2 ds_t_1 = fma_f32x2_rn_noftz(ds_a2_1, ds_v_1, make_float2(tk_w[2 * m_13], tk_w[2 * m_13 + 1]));
                ds_dv_1[2 * m_13] = ds_o_1.x;
                tk_w[2 * m_13] = ds_t_1.x;
                ds_dv_1[2 * m_13 + 1] = ds_o_1.y;
                tk_w[2 * m_13 + 1] = ds_t_1.y;
            }
            alignas(8) unsigned int ss_packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_1[_lp*2 + 0], ds_dv_1[_lp*2+1 + 0]));
                ss_packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_1)[0];
        }
        int ip_tok_33 = t + 2 * step;
        if (1 < n) {
            if (ip_tok_33 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_1 + 0), "l"(v1 + ((long long)ip_tok_33 * 7168ll + (long long)base)));
            }
        }
        unsigned int ra_a_18 = my_at + (rq + 3) % 8 * 14336;
        unsigned int tc_va_2 = ra_a_18;
        if (2 < n) {
            float _shfl_sync_42 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_42;
            float _shfl_sync_43 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_43;
            float _shfl_sync_45 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_44;
            asm("neg.f32 %0, %1;" : "=f"(_neg_44) : "f"(_shfl_sync_45));
            pj4[2] = _neg_44;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_2 + 0));
            float2 ds_p2_2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_2[8];
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 ds_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_14]));
                float2 ds_g_2 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_14]));
                float2 ds_wv_2 = make_float2(wf[2 * m_14], wf[2 * m_14 + 1]);
                float2 ds_o_2 = fma_f32x2_rn_noftz(ds_b2_2, ds_v_2, fma_f32x2_rn_noftz(ds_p2_2, ds_g_2, mul_f32x2_noftz(ds_a2_2, ds_wv_2)));
                float2 ds_t_2 = fma_f32x2_rn_noftz(ds_a2_2, ds_v_2, make_float2(tk_w[2 * m_14], tk_w[2 * m_14 + 1]));
                ds_dv_2[2 * m_14] = ds_o_2.x;
                tk_w[2 * m_14] = ds_t_2.x;
                ds_dv_2[2 * m_14 + 1] = ds_o_2.y;
                tk_w[2 * m_14 + 1] = ds_t_2.y;
            }
            alignas(8) unsigned int ss_packed_2[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_2[_lp*2 + 0], ds_dv_2[_lp*2+1 + 0]));
                ss_packed_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_2)[0];
        }
        int ip_tok_34 = t + 2 * step;
        if (2 < n) {
            if (ip_tok_34 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_2 + 0), "l"(v2 + ((long long)ip_tok_34 * 7168ll + (long long)base)));
            }
        }
        #pragma unroll
        for (int i_2_1 = 0; i_2_1 < 8; i_2_1++) {
            float _add_46;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_46) : "f"(blk[i_2_1]), "f"(tk_w[i_2_1]));
            blk[i_2_1] = _add_46;
        }
        unsigned int ra_a_19 = my_at + rq % 8 * 14336;
        unsigned int tc_ga_1 = ra_a_19;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_ga_1 + 3584));
        #pragma unroll
        for (int i_3_1 = 0; i_3_1 < 8; i_3_1++) {
            tk_w[i_3_1] = 0.0f;
        }
        unsigned int ra_a_20 = my_at + (rq + 1) % 8 * 14336;
        unsigned int tc_va_3 = ra_a_20;
        if (0 < n) {
            float _shfl_sync_47 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_47;
            float _shfl_sync_48 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_48;
            float _shfl_sync_50 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_49;
            asm("neg.f32 %0, %1;" : "=f"(_neg_49) : "f"(_shfl_sync_50));
            pj4[2] = _neg_49;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_3 + 3584));
            float2 ds_p2_3 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_3 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_3 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_3[8];
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float2 ds_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_15]));
                float2 ds_g_3 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_15]));
                float2 ds_wv_3 = make_float2(wf[8 + 2 * m_15], wf[8 + 2 * m_15 + 1]);
                float2 ds_o_3 = fma_f32x2_rn_noftz(ds_b2_3, ds_v_3, fma_f32x2_rn_noftz(ds_p2_3, ds_g_3, mul_f32x2_noftz(ds_a2_3, ds_wv_3)));
                float2 ds_t_3 = fma_f32x2_rn_noftz(ds_a2_3, ds_v_3, make_float2(tk_w[2 * m_15], tk_w[2 * m_15 + 1]));
                ds_dv_3[2 * m_15] = ds_o_3.x;
                tk_w[2 * m_15] = ds_t_3.x;
                ds_dv_3[2 * m_15 + 1] = ds_o_3.y;
                tk_w[2 * m_15 + 1] = ds_t_3.y;
            }
            alignas(8) unsigned int ss_packed_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_3[_lp*2 + 0], ds_dv_3[_lp*2+1 + 0]));
                ss_packed_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(base + 1792)))[0] = reinterpret_cast<int4*>(ss_packed_3)[0];
        }
        int ip_tok_35 = t + 2 * step;
        if (ip_tok_35 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tc_ga_1 + 3584), "l"(dout + ((long long)ip_tok_35 * 7168ll + (long long)(base + 1792))));
        }
        int ip_tok_36 = t + 2 * step;
        if (0 < n) {
            if (ip_tok_36 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_3 + 3584), "l"(v0 + ((long long)ip_tok_36 * 7168ll + (long long)(base + 1792))));
            }
        }
        unsigned int ra_a_21 = my_at + (rq + 2) % 8 * 14336;
        unsigned int tc_va_4 = ra_a_21;
        if (1 < n) {
            float _shfl_sync_51 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_51;
            float _shfl_sync_52 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_52;
            float _shfl_sync_54 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_53;
            asm("neg.f32 %0, %1;" : "=f"(_neg_53) : "f"(_shfl_sync_54));
            pj4[2] = _neg_53;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_4 + 3584));
            float2 ds_p2_4 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_4 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_4 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_4[8];
            #pragma unroll
            for (int m_16 = 0; m_16 < 4; m_16++) {
                float2 ds_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_16]));
                float2 ds_g_4 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_16]));
                float2 ds_wv_4 = make_float2(wf[8 + 2 * m_16], wf[8 + 2 * m_16 + 1]);
                float2 ds_o_4 = fma_f32x2_rn_noftz(ds_b2_4, ds_v_4, fma_f32x2_rn_noftz(ds_p2_4, ds_g_4, mul_f32x2_noftz(ds_a2_4, ds_wv_4)));
                float2 ds_t_4 = fma_f32x2_rn_noftz(ds_a2_4, ds_v_4, make_float2(tk_w[2 * m_16], tk_w[2 * m_16 + 1]));
                ds_dv_4[2 * m_16] = ds_o_4.x;
                tk_w[2 * m_16] = ds_t_4.x;
                ds_dv_4[2 * m_16 + 1] = ds_o_4.y;
                tk_w[2 * m_16 + 1] = ds_t_4.y;
            }
            alignas(8) unsigned int ss_packed_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_4[_lp*2 + 0], ds_dv_4[_lp*2+1 + 0]));
                ss_packed_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(base + 1792)))[0] = reinterpret_cast<int4*>(ss_packed_4)[0];
        }
        int ip_tok_37 = t + 2 * step;
        if (1 < n) {
            if (ip_tok_37 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_4 + 3584), "l"(v1 + ((long long)ip_tok_37 * 7168ll + (long long)(base + 1792))));
            }
        }
        unsigned int ra_a_22 = my_at + (rq + 3) % 8 * 14336;
        unsigned int tc_va_5 = ra_a_22;
        if (2 < n) {
            float _shfl_sync_55 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_55;
            float _shfl_sync_56 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_56;
            float _shfl_sync_58 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_57;
            asm("neg.f32 %0, %1;" : "=f"(_neg_57) : "f"(_shfl_sync_58));
            pj4[2] = _neg_57;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_5 + 3584));
            float2 ds_p2_5 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_5 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_5 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_5[8];
            #pragma unroll
            for (int m_17 = 0; m_17 < 4; m_17++) {
                float2 ds_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_17]));
                float2 ds_g_5 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_17]));
                float2 ds_wv_5 = make_float2(wf[8 + 2 * m_17], wf[8 + 2 * m_17 + 1]);
                float2 ds_o_5 = fma_f32x2_rn_noftz(ds_b2_5, ds_v_5, fma_f32x2_rn_noftz(ds_p2_5, ds_g_5, mul_f32x2_noftz(ds_a2_5, ds_wv_5)));
                float2 ds_t_5 = fma_f32x2_rn_noftz(ds_a2_5, ds_v_5, make_float2(tk_w[2 * m_17], tk_w[2 * m_17 + 1]));
                ds_dv_5[2 * m_17] = ds_o_5.x;
                tk_w[2 * m_17] = ds_t_5.x;
                ds_dv_5[2 * m_17 + 1] = ds_o_5.y;
                tk_w[2 * m_17 + 1] = ds_t_5.y;
            }
            alignas(8) unsigned int ss_packed_5[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_5[_lp*2 + 0], ds_dv_5[_lp*2+1 + 0]));
                ss_packed_5[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)(base + 1792)))[0] = reinterpret_cast<int4*>(ss_packed_5)[0];
        }
        int ip_tok_38 = t + 2 * step;
        if (2 < n) {
            if (ip_tok_38 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_5 + 3584), "l"(v2 + ((long long)ip_tok_38 * 7168ll + (long long)(base + 1792))));
            }
        }
        #pragma unroll
        for (int i_4_1 = 0; i_4_1 < 8; i_4_1++) {
            float _add_59;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_59) : "f"(blk[8 + i_4_1]), "f"(tk_w[i_4_1]));
            blk[8 + i_4_1] = _add_59;
        }
        unsigned int ra_a_23 = my_at + rq % 8 * 14336;
        unsigned int tc_ga_2 = ra_a_23;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_ga_2 + 7168));
        #pragma unroll
        for (int i_5 = 0; i_5 < 8; i_5++) {
            tk_w[i_5] = 0.0f;
        }
        unsigned int ra_a_24 = my_at + (rq + 1) % 8 * 14336;
        unsigned int tc_va_6 = ra_a_24;
        if (0 < n) {
            float _shfl_sync_60 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_60;
            float _shfl_sync_61 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_61;
            float _shfl_sync_63 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_62;
            asm("neg.f32 %0, %1;" : "=f"(_neg_62) : "f"(_shfl_sync_63));
            pj4[2] = _neg_62;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_6 + 7168));
            float2 ds_p2_6 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_6 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_6 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_6[8];
            #pragma unroll
            for (int m_18 = 0; m_18 < 4; m_18++) {
                float2 ds_v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_18]));
                float2 ds_g_6 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_18]));
                float2 ds_wv_6 = make_float2(wf[16 + 2 * m_18], wf[16 + 2 * m_18 + 1]);
                float2 ds_o_6 = fma_f32x2_rn_noftz(ds_b2_6, ds_v_6, fma_f32x2_rn_noftz(ds_p2_6, ds_g_6, mul_f32x2_noftz(ds_a2_6, ds_wv_6)));
                float2 ds_t_6 = fma_f32x2_rn_noftz(ds_a2_6, ds_v_6, make_float2(tk_w[2 * m_18], tk_w[2 * m_18 + 1]));
                ds_dv_6[2 * m_18] = ds_o_6.x;
                tk_w[2 * m_18] = ds_t_6.x;
                ds_dv_6[2 * m_18 + 1] = ds_o_6.y;
                tk_w[2 * m_18 + 1] = ds_t_6.y;
            }
            alignas(8) unsigned int ss_packed_6[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_6[_lp*2 + 0], ds_dv_6[_lp*2+1 + 0]));
                ss_packed_6[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_6)[0];
        }
        int ip_tok_39 = t + 2 * step;
        if (ip_tok_39 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tc_ga_2 + 7168), "l"(dout + ((long long)ip_tok_39 * 7168ll + (long long)(base + 3584))));
        }
        int ip_tok_40 = t + 2 * step;
        if (0 < n) {
            if (ip_tok_40 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_6 + 7168), "l"(v0 + ((long long)ip_tok_40 * 7168ll + (long long)(base + 3584))));
            }
        }
        unsigned int ra_a_25 = my_at + (rq + 2) % 8 * 14336;
        unsigned int tc_va_7 = ra_a_25;
        if (1 < n) {
            float _shfl_sync_64 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_64;
            float _shfl_sync_65 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_65;
            float _shfl_sync_67 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_66;
            asm("neg.f32 %0, %1;" : "=f"(_neg_66) : "f"(_shfl_sync_67));
            pj4[2] = _neg_66;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_7 + 7168));
            float2 ds_p2_7 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_7 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_7 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_7[8];
            #pragma unroll
            for (int m_19 = 0; m_19 < 4; m_19++) {
                float2 ds_v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_19]));
                float2 ds_g_7 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_19]));
                float2 ds_wv_7 = make_float2(wf[16 + 2 * m_19], wf[16 + 2 * m_19 + 1]);
                float2 ds_o_7 = fma_f32x2_rn_noftz(ds_b2_7, ds_v_7, fma_f32x2_rn_noftz(ds_p2_7, ds_g_7, mul_f32x2_noftz(ds_a2_7, ds_wv_7)));
                float2 ds_t_7 = fma_f32x2_rn_noftz(ds_a2_7, ds_v_7, make_float2(tk_w[2 * m_19], tk_w[2 * m_19 + 1]));
                ds_dv_7[2 * m_19] = ds_o_7.x;
                tk_w[2 * m_19] = ds_t_7.x;
                ds_dv_7[2 * m_19 + 1] = ds_o_7.y;
                tk_w[2 * m_19 + 1] = ds_t_7.y;
            }
            alignas(8) unsigned int ss_packed_7[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_7[_lp*2 + 0], ds_dv_7[_lp*2+1 + 0]));
                ss_packed_7[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_7)[0];
        }
        int ip_tok_41 = t + 2 * step;
        if (1 < n) {
            if (ip_tok_41 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_7 + 7168), "l"(v1 + ((long long)ip_tok_41 * 7168ll + (long long)(base + 3584))));
            }
        }
        unsigned int ra_a_26 = my_at + (rq + 3) % 8 * 14336;
        unsigned int tc_va_8 = ra_a_26;
        if (2 < n) {
            float _shfl_sync_68 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_68;
            float _shfl_sync_69 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_69;
            float _shfl_sync_71 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_70;
            asm("neg.f32 %0, %1;" : "=f"(_neg_70) : "f"(_shfl_sync_71));
            pj4[2] = _neg_70;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_8 + 7168));
            float2 ds_p2_8 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_8 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_8 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_8[8];
            #pragma unroll
            for (int m_20 = 0; m_20 < 4; m_20++) {
                float2 ds_v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_20]));
                float2 ds_g_8 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_20]));
                float2 ds_wv_8 = make_float2(wf[16 + 2 * m_20], wf[16 + 2 * m_20 + 1]);
                float2 ds_o_8 = fma_f32x2_rn_noftz(ds_b2_8, ds_v_8, fma_f32x2_rn_noftz(ds_p2_8, ds_g_8, mul_f32x2_noftz(ds_a2_8, ds_wv_8)));
                float2 ds_t_8 = fma_f32x2_rn_noftz(ds_a2_8, ds_v_8, make_float2(tk_w[2 * m_20], tk_w[2 * m_20 + 1]));
                ds_dv_8[2 * m_20] = ds_o_8.x;
                tk_w[2 * m_20] = ds_t_8.x;
                ds_dv_8[2 * m_20 + 1] = ds_o_8.y;
                tk_w[2 * m_20 + 1] = ds_t_8.y;
            }
            alignas(8) unsigned int ss_packed_8[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_8[_lp*2 + 0], ds_dv_8[_lp*2+1 + 0]));
                ss_packed_8[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_8)[0];
        }
        int ip_tok_42 = t + 2 * step;
        if (2 < n) {
            if (ip_tok_42 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_8 + 7168), "l"(v2 + ((long long)ip_tok_42 * 7168ll + (long long)(base + 3584))));
            }
        }
        #pragma unroll
        for (int i_6 = 0; i_6 < 8; i_6++) {
            float _add_72;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_72) : "f"(blk[16 + i_6]), "f"(tk_w[i_6]));
            blk[16 + i_6] = _add_72;
        }
        unsigned int ra_a_27 = my_at + rq % 8 * 14336;
        unsigned int tc_ga_3 = ra_a_27;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tc_ga_3 + 10752));
        #pragma unroll
        for (int i_7 = 0; i_7 < 8; i_7++) {
            tk_w[i_7] = 0.0f;
        }
        unsigned int ra_a_28 = my_at + (rq + 1) % 8 * 14336;
        unsigned int tc_va_9 = ra_a_28;
        if (0 < n) {
            float _shfl_sync_73 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_73;
            float _shfl_sync_74 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_74;
            float _shfl_sync_76 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_75;
            asm("neg.f32 %0, %1;" : "=f"(_neg_75) : "f"(_shfl_sync_76));
            pj4[2] = _neg_75;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_9 + 10752));
            float2 ds_p2_9 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_9 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_9 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_9[8];
            #pragma unroll
            for (int m_21 = 0; m_21 < 4; m_21++) {
                float2 ds_v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_21]));
                float2 ds_g_9 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_21]));
                float2 ds_wv_9 = make_float2(wf[24 + 2 * m_21], wf[24 + 2 * m_21 + 1]);
                float2 ds_o_9 = fma_f32x2_rn_noftz(ds_b2_9, ds_v_9, fma_f32x2_rn_noftz(ds_p2_9, ds_g_9, mul_f32x2_noftz(ds_a2_9, ds_wv_9)));
                float2 ds_t_9 = fma_f32x2_rn_noftz(ds_a2_9, ds_v_9, make_float2(tk_w[2 * m_21], tk_w[2 * m_21 + 1]));
                ds_dv_9[2 * m_21] = ds_o_9.x;
                tk_w[2 * m_21] = ds_t_9.x;
                ds_dv_9[2 * m_21 + 1] = ds_o_9.y;
                tk_w[2 * m_21 + 1] = ds_t_9.y;
            }
            alignas(8) unsigned int ss_packed_9[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_9[_lp*2 + 0], ds_dv_9[_lp*2+1 + 0]));
                ss_packed_9[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(base + 5376)))[0] = reinterpret_cast<int4*>(ss_packed_9)[0];
        }
        int ip_tok_43 = t + 2 * step;
        if (ip_tok_43 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tc_ga_3 + 10752), "l"(dout + ((long long)ip_tok_43 * 7168ll + (long long)(base + 5376))));
        }
        asm volatile("cp.async.commit_group;");
        int ip_tok_44 = t + 2 * step;
        if (0 < n) {
            if (ip_tok_44 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_9 + 10752), "l"(v0 + ((long long)ip_tok_44 * 7168ll + (long long)(base + 5376))));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_a_29 = my_at + (rq + 2) % 8 * 14336;
        unsigned int tc_va_10 = ra_a_29;
        if (1 < n) {
            float _shfl_sync_77 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_77;
            float _shfl_sync_78 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_78;
            float _shfl_sync_80 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_79;
            asm("neg.f32 %0, %1;" : "=f"(_neg_79) : "f"(_shfl_sync_80));
            pj4[2] = _neg_79;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_10 + 10752));
            float2 ds_p2_10 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_10 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_10 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_10[8];
            #pragma unroll
            for (int m_22 = 0; m_22 < 4; m_22++) {
                float2 ds_v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_22]));
                float2 ds_g_10 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_22]));
                float2 ds_wv_10 = make_float2(wf[24 + 2 * m_22], wf[24 + 2 * m_22 + 1]);
                float2 ds_o_10 = fma_f32x2_rn_noftz(ds_b2_10, ds_v_10, fma_f32x2_rn_noftz(ds_p2_10, ds_g_10, mul_f32x2_noftz(ds_a2_10, ds_wv_10)));
                float2 ds_t_10 = fma_f32x2_rn_noftz(ds_a2_10, ds_v_10, make_float2(tk_w[2 * m_22], tk_w[2 * m_22 + 1]));
                ds_dv_10[2 * m_22] = ds_o_10.x;
                tk_w[2 * m_22] = ds_t_10.x;
                ds_dv_10[2 * m_22 + 1] = ds_o_10.y;
                tk_w[2 * m_22 + 1] = ds_t_10.y;
            }
            alignas(8) unsigned int ss_packed_10[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_10[_lp*2 + 0], ds_dv_10[_lp*2+1 + 0]));
                ss_packed_10[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(base + 5376)))[0] = reinterpret_cast<int4*>(ss_packed_10)[0];
        }
        int ip_tok_45 = t + 2 * step;
        if (1 < n) {
            if (ip_tok_45 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_10 + 10752), "l"(v1 + ((long long)ip_tok_45 * 7168ll + (long long)(base + 5376))));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_a_30 = my_at + (rq + 3) % 8 * 14336;
        unsigned int tc_va_11 = ra_a_30;
        if (2 < n) {
            float _shfl_sync_81 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_81;
            float _shfl_sync_82 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_82;
            float _shfl_sync_84 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_83;
            asm("neg.f32 %0, %1;" : "=f"(_neg_83) : "f"(_shfl_sync_84));
            pj4[2] = _neg_83;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tc_va_11 + 10752));
            float2 ds_p2_11 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_11 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_11 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_11[8];
            #pragma unroll
            for (int m_23 = 0; m_23 < 4; m_23++) {
                float2 ds_v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_23]));
                float2 ds_g_11 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_23]));
                float2 ds_wv_11 = make_float2(wf[24 + 2 * m_23], wf[24 + 2 * m_23 + 1]);
                float2 ds_o_11 = fma_f32x2_rn_noftz(ds_b2_11, ds_v_11, fma_f32x2_rn_noftz(ds_p2_11, ds_g_11, mul_f32x2_noftz(ds_a2_11, ds_wv_11)));
                float2 ds_t_11 = fma_f32x2_rn_noftz(ds_a2_11, ds_v_11, make_float2(tk_w[2 * m_23], tk_w[2 * m_23 + 1]));
                ds_dv_11[2 * m_23] = ds_o_11.x;
                tk_w[2 * m_23] = ds_t_11.x;
                ds_dv_11[2 * m_23 + 1] = ds_o_11.y;
                tk_w[2 * m_23 + 1] = ds_t_11.y;
            }
            alignas(8) unsigned int ss_packed_11[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_11[_lp*2 + 0], ds_dv_11[_lp*2+1 + 0]));
                ss_packed_11[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)(base + 5376)))[0] = reinterpret_cast<int4*>(ss_packed_11)[0];
        }
        int ip_tok_46 = t + 2 * step;
        if (2 < n) {
            if (ip_tok_46 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tc_va_11 + 10752), "l"(v2 + ((long long)ip_tok_46 * 7168ll + (long long)(base + 5376))));
            }
        }
        asm volatile("cp.async.commit_group;");
        #pragma unroll
        for (int i_8 = 0; i_8 < 8; i_8++) {
            float _add_85;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_85) : "f"(blk[24 + i_8]), "f"(tk_w[i_8]));
            blk[24 + i_8] = _add_85;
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
                for (int i_9 = 0; i_9 < 4; i_9++) {
                    float _add_87;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_87) : "f"(f4[i_9]), "f"(blk[i_9]));
                    f4[i_9] = _add_87;
                }
            } else {
                #pragma unroll
                for (int i_10 = 0; i_10 < 4; i_10++) {
                    f4[i_10] = blk[i_10];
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
                for (int i_11 = 0; i_11 < 4; i_11++) {
                    float _add_89;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_89) : "f"(f4[i_11]), "f"(blk[4 + i_11]));
                    f4[i_11] = _add_89;
                }
            } else {
                #pragma unroll
                for (int i_12 = 0; i_12 < 4; i_12++) {
                    f4[i_12] = blk[4 + i_12];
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
                for (int i_13 = 0; i_13 < 4; i_13++) {
                    float _add_91;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_91) : "f"(f4[i_13]), "f"(blk[8 + i_13]));
                    f4[i_13] = _add_91;
                }
            } else {
                #pragma unroll
                for (int i_14 = 0; i_14 < 4; i_14++) {
                    f4[i_14] = blk[8 + i_14];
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
                for (int i_15 = 0; i_15 < 4; i_15++) {
                    float _add_93;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_93) : "f"(f4[i_15]), "f"(blk[12 + i_15]));
                    f4[i_15] = _add_93;
                }
            } else {
                #pragma unroll
                for (int i_16 = 0; i_16 < 4; i_16++) {
                    f4[i_16] = blk[12 + i_16];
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
                for (int i_17 = 0; i_17 < 4; i_17++) {
                    float _add_95;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_95) : "f"(f4[i_17]), "f"(blk[16 + i_17]));
                    f4[i_17] = _add_95;
                }
            } else {
                #pragma unroll
                for (int i_18 = 0; i_18 < 4; i_18++) {
                    f4[i_18] = blk[16 + i_18];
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
                for (int i_19 = 0; i_19 < 4; i_19++) {
                    float _add_97;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_97) : "f"(f4[i_19]), "f"(blk[20 + i_19]));
                    f4[i_19] = _add_97;
                }
            } else {
                #pragma unroll
                for (int i_20 = 0; i_20 < 4; i_20++) {
                    f4[i_20] = blk[20 + i_20];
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
                for (int i_21 = 0; i_21 < 4; i_21++) {
                    float _add_99;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_99) : "f"(f4[i_21]), "f"(blk[24 + i_21]));
                    f4[i_21] = _add_99;
                }
            } else {
                #pragma unroll
                for (int i_22 = 0; i_22 < 4; i_22++) {
                    f4[i_22] = blk[24 + i_22];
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
                for (int i_23 = 0; i_23 < 4; i_23++) {
                    float _add_101;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_101) : "f"(f4[i_23]), "f"(blk[28 + i_23]));
                    f4[i_23] = _add_101;
                }
            } else {
                #pragma unroll
                for (int i_24 = 0; i_24 < 4; i_24++) {
                    f4[i_24] = blk[28 + i_24];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 5376 + 4))) + 0) = _v4;
            }
            #pragma unroll
            for (int i_25 = 0; i_25 < 32; i_25++) {
                blk[i_25] = 0.0f;
            }
            nclosed = 1;
            nblk = 0;
        }
        #pragma unroll
        for (int i_26 = 0; i_26 < 3; i_26++) {
            st[i_26] = sn[i_26];
        }
        rq += 4;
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
        for (int i_25_1 = 0; i_25_1 < 4; i_25_1++) {
            float _add_103;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_103) : "f"(f4[i_25_1]), "f"(blk[i_25_1]));
            f4[i_25_1] = _add_103;
        }
    } else {
        #pragma unroll
        for (int i_26_1 = 0; i_26_1 < 4; i_26_1++) {
            f4[i_26_1] = blk[i_26_1];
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
        for (int i_27 = 0; i_27 < 4; i_27++) {
            float _add_105;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_105) : "f"(f4[i_27]), "f"(blk[4 + i_27]));
            f4[i_27] = _add_105;
        }
    } else {
        #pragma unroll
        for (int i_28 = 0; i_28 < 4; i_28++) {
            f4[i_28] = blk[4 + i_28];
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
        for (int i_29 = 0; i_29 < 4; i_29++) {
            float _add_107;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_107) : "f"(f4[i_29]), "f"(blk[8 + i_29]));
            f4[i_29] = _add_107;
        }
    } else {
        #pragma unroll
        for (int i_30 = 0; i_30 < 4; i_30++) {
            f4[i_30] = blk[8 + i_30];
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
        for (int i_31 = 0; i_31 < 4; i_31++) {
            float _add_109;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_109) : "f"(f4[i_31]), "f"(blk[12 + i_31]));
            f4[i_31] = _add_109;
        }
    } else {
        #pragma unroll
        for (int i_32 = 0; i_32 < 4; i_32++) {
            f4[i_32] = blk[12 + i_32];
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
        for (int i_33 = 0; i_33 < 4; i_33++) {
            float _add_111;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_111) : "f"(f4[i_33]), "f"(blk[16 + i_33]));
            f4[i_33] = _add_111;
        }
    } else {
        #pragma unroll
        for (int i_34 = 0; i_34 < 4; i_34++) {
            f4[i_34] = blk[16 + i_34];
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
        for (int i_35 = 0; i_35 < 4; i_35++) {
            float _add_113;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_113) : "f"(f4[i_35]), "f"(blk[20 + i_35]));
            f4[i_35] = _add_113;
        }
    } else {
        #pragma unroll
        for (int i_36 = 0; i_36 < 4; i_36++) {
            f4[i_36] = blk[20 + i_36];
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
        for (int i_37 = 0; i_37 < 4; i_37++) {
            float _add_115;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_115) : "f"(f4[i_37]), "f"(blk[24 + i_37]));
            f4[i_37] = _add_115;
        }
    } else {
        #pragma unroll
        for (int i_38 = 0; i_38 < 4; i_38++) {
            f4[i_38] = blk[24 + i_38];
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
        for (int i_39 = 0; i_39 < 4; i_39++) {
            float _add_117;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_117) : "f"(f4[i_39]), "f"(blk[28 + i_39]));
            f4[i_39] = _add_117;
        }
    } else {
        #pragma unroll
        for (int i_40 = 0; i_40 < 4; i_40++) {
            f4[i_40] = blk[28 + i_40];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 5376 + 4))) + 0) = _v4;
    }
}

} // extern "C"
