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

#define LAUNCH_MIN_BLOCKS 1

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

__global__ __launch_bounds__(448, LAUNCH_MIN_BLOCKS) void
kernel_cake_attn_res_det_train_b8df29b2dc9eba3729e7(__nv_bfloat16* __restrict__ dout, __nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, __nv_bfloat16* __restrict__ dv0, __nv_bfloat16* __restrict__ dv1, __nv_bfloat16* __restrict__ dv2, __nv_bfloat16* __restrict__ dv3, __nv_bfloat16* __restrict__ dv4, __nv_bfloat16* __restrict__ dv5, __nv_bfloat16* __restrict__ dv6, __nv_bfloat16* __restrict__ dv7, __nv_bfloat16* __restrict__ dv8, float* __restrict__ dw_rows, int T, int n)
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
    unsigned int* stg = reinterpret_cast<unsigned int*>(smem_raw + 896);
    const int stage_addr = smem + 896;

    // === Task calls (declaration order) ===
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (6) ? (lane) : (6));
    int act = ((lane < n) ? 1 : 0);
    unsigned int my_at = stage_addr + (unsigned int)(16 * tid);
    alignas(8) unsigned int gw[8];
    alignas(8) unsigned int vw[8];
    alignas(8) float gf[16];
    alignas(8) float tk_w[16];
    alignas(8) float st[3];
    alignas(8) float sn[3];
    alignas(8) float ga[3];
    alignas(8) float pj4[4];
    alignas(8) float q[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        q[i] = 0.0f;
    }
    alignas(8) float blk[16];
    #pragma unroll
    for (int i_1 = 0; i_1 < 16; i_1++) {
        blk[i_1] = 0.0f;
    }
    alignas(8) float f4[4];
    int nblk = 0;
    int xs = 0;
    unsigned int rb = 0;
    alignas(8) float wf[16];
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
                : "=r"(_v4_1_0), "=r"(_v4_1_1), "=r"(_v4_1_2), "=r"(_v4_1_3) : "l"((const void*)(w + (base + (3584 + 4 * half_1)) + (0))) : "memory");
            wf[8 + 4 * half_1 + 0] = __uint_as_float(_v4_1_0);
            wf[8 + 4 * half_1 + 1] = __uint_as_float(_v4_1_1);
            wf[8 + 4 * half_1 + 2] = __uint_as_float(_v4_1_2);
            wf[8 + 4 * half_1 + 3] = __uint_as_float(_v4_1_3);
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
            :: "r"(my_at + 0 + 7168), "l"(dout + ((long long)ip_tok_0 * 7168ll + (long long)(base + 3584))));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_1 = first;
    if (0 < n) {
        if (ip_tok_1 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 14336 + 0), "l"(v0 + ((long long)ip_tok_1 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_2 = first;
    if (0 < n) {
        if (ip_tok_2 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 14336 + 7168), "l"(v0 + ((long long)ip_tok_2 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_3 = first;
    if (1 < n) {
        if (ip_tok_3 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 28672 + 0), "l"(v1 + ((long long)ip_tok_3 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_4 = first;
    if (1 < n) {
        if (ip_tok_4 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 28672 + 7168), "l"(v1 + ((long long)ip_tok_4 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_5 = first;
    if (2 < n) {
        if (ip_tok_5 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 43008 + 0), "l"(v2 + ((long long)ip_tok_5 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_6 = first;
    if (2 < n) {
        if (ip_tok_6 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 43008 + 7168), "l"(v2 + ((long long)ip_tok_6 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_7 = first;
    if (3 < n) {
        if (ip_tok_7 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 57344 + 0), "l"(v3 + ((long long)ip_tok_7 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_8 = first;
    if (3 < n) {
        if (ip_tok_8 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 57344 + 7168), "l"(v3 + ((long long)ip_tok_8 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_9 = first;
    if (4 < n) {
        if (ip_tok_9 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 0), "l"(v4 + ((long long)ip_tok_9 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_10 = first;
    if (4 < n) {
        if (ip_tok_10 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 7168), "l"(v4 + ((long long)ip_tok_10 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_11 = first;
    if (5 < n) {
        if (ip_tok_11 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 0), "l"(v5 + ((long long)ip_tok_11 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_12 = first;
    if (5 < n) {
        if (ip_tok_12 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 7168), "l"(v5 + ((long long)ip_tok_12 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_13 = first;
    if (6 < n) {
        if (ip_tok_13 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 0), "l"(v6 + ((long long)ip_tok_13 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_14 = first;
    if (6 < n) {
        if (ip_tok_14 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 7168), "l"(v6 + ((long long)ip_tok_14 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_15 = first + step;
    if (ip_tok_15 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 114688 + 0), "l"(dout + ((long long)ip_tok_15 * 7168ll + (long long)base)));
    }
    int ip_tok_16 = first + step;
    if (ip_tok_16 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 114688 + 7168), "l"(dout + ((long long)ip_tok_16 * 7168ll + (long long)(base + 3584))));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_17 = first + step;
    if (0 < n) {
        if (ip_tok_17 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 129024 + 0), "l"(v0 + ((long long)ip_tok_17 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_18 = first + step;
    if (0 < n) {
        if (ip_tok_18 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 129024 + 7168), "l"(v0 + ((long long)ip_tok_18 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_19 = first + step;
    if (1 < n) {
        if (ip_tok_19 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 143360 + 0), "l"(v1 + ((long long)ip_tok_19 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_20 = first + step;
    if (1 < n) {
        if (ip_tok_20 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 143360 + 7168), "l"(v1 + ((long long)ip_tok_20 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_21 = first + step;
    if (2 < n) {
        if (ip_tok_21 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 157696 + 0), "l"(v2 + ((long long)ip_tok_21 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_22 = first + step;
    if (2 < n) {
        if (ip_tok_22 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 157696 + 7168), "l"(v2 + ((long long)ip_tok_22 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_23 = first + step;
    if (3 < n) {
        if (ip_tok_23 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 172032 + 0), "l"(v3 + ((long long)ip_tok_23 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_24 = first + step;
    if (3 < n) {
        if (ip_tok_24 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 172032 + 7168), "l"(v3 + ((long long)ip_tok_24 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_25 = first + step;
    if (4 < n) {
        if (ip_tok_25 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 186368 + 0), "l"(v4 + ((long long)ip_tok_25 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_26 = first + step;
    if (4 < n) {
        if (ip_tok_26 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 186368 + 7168), "l"(v4 + ((long long)ip_tok_26 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_27 = first + step;
    if (5 < n) {
        if (ip_tok_27 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 200704 + 0), "l"(v5 + ((long long)ip_tok_27 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_28 = first + step;
    if (5 < n) {
        if (ip_tok_28 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 200704 + 7168), "l"(v5 + ((long long)ip_tok_28 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_29 = first + step;
    if (6 < n) {
        if (ip_tok_29 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 215040 + 0), "l"(v6 + ((long long)ip_tok_29 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_30 = first + step;
    if (6 < n) {
        if (ip_tok_30 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 215040 + 7168), "l"(v6 + ((long long)ip_tok_30 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll
    for (int i_2 = 0; i_2 < 3; i_2++) {
        st[i_2] = 0.0f;
    }
    uint32_t _read_special_reg_2;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(_read_special_reg_2));
    int la_l = (int)_read_special_reg_2;
    int la_j = ((la_l) < (6) ? (la_l) : (6));
    int la_a = ((la_l < n) ? 1 : 0);
    if (la_a != 0) {
        int _min_3 = ((first) < (T - 1) ? (first) : (T - 1));
        long long sc_at = (long long)_min_3 * (long long)n + (long long)la_j;
        st[0] = p[sc_at];
        st[1] = r[sc_at];
        st[2] = d[sc_at];
    }
    if (n == 7) {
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
                uint32_t _read_special_reg_4;
                asm volatile("mov.u32 %0, %%laneid;" : "=r"(_read_special_reg_4));
                int la_l_0 = (int)_read_special_reg_4;
                int la_j_0 = ((la_l_0) < (6) ? (la_l_0) : (6));
                int la_a_0 = ((la_l_0 < n) ? 1 : 0);
                if (la_a_0 != 0) {
                    long long sc_at_1 = (long long)(t + step) * (long long)n + (long long)la_j_0;
                    sn[0] = p[sc_at_1];
                    sn[1] = r[sc_at_1];
                    sn[2] = d[sc_at_1];
                }
            }
            float dm_p = st[0];
            uint32_t _read_special_reg_5;
            asm volatile("mov.u32 %0, %%laneid;" : "=r"(_read_special_reg_5));
            int la_l_1 = (int)_read_special_reg_5;
            int la_j_1 = ((la_l_1) < (6) ? (la_l_1) : (6));
            int la_a_1 = ((la_l_1 < n) ? 1 : 0);
            float dm_pm = ((la_a_1 != 0) ? dm_p : -1.0f);
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                dm_pm = max_noftz(dm_pm, __shfl_xor_sync(0xFFFFFFFF, dm_pm, offset));
            int dm_cl = ((la_a_1 != 0) ? ((dm_p == dm_pm) ? la_l_1 : 32) : 32);
            int dm_c;
            asm volatile("redux.sync.min.s32 %0, %1, 0xFFFFFFFF;" : "=r"(dm_c) : "r"(dm_cl));
            int tr_c = dm_c;
            uint32_t th_t;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t));
            unsigned int th_a = stage_addr + 16 * th_t;
            int th_c = (int)th_t * 8;
            unsigned int ra_o = rb + 0;
            ra_o = ((ra_o < 229376) ? ra_o : ra_o - 229376);
            unsigned int ra_a = th_a + ra_o;
            unsigned int tr_g = ra_a;
            asm volatile("cp.async.wait_group 15;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
                : "r"(tr_g + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&gw[4])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 3]))
                : "r"(tr_g + 7168));
            unsigned int ra_o_0 = rb + 14336;
            ra_o_0 = ((ra_o_0 < 229376) ? ra_o_0 : ra_o_0 - 229376);
            unsigned int ra_a_0 = th_a + ra_o_0;
            unsigned int tr_v = ra_a_0;
            asm volatile("cp.async.wait_group 14;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_v + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_v + 7168));
            float c4_s = 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                float _dot_6;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_6) : "r"(gw[m]), "r"(vw[m]), "f"(c4_s));
                c4_s = _dot_6;
            }
            float dc_s = c4_s;
            float c4_s_0 = 0.0f;
            #pragma unroll
            for (int m_1 = 0; m_1 < 4; m_1++) {
                float _dot_7;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_7) : "r"(gw[4 + m_1]), "r"(vw[4 + m_1]), "f"(c4_s_0));
                c4_s_0 = _dot_7;
            }
            float dc_c_0 = c4_s_0;
            float _add_8;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_8) : "f"(dc_s), "f"(dc_c_0));
            dc_s = _add_8;
            float tr_d = dc_s;
            q[0] = tr_d;
            int ip_tok_31 = t + 2 * step;
            if (ip_tok_31 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_g + 0), "l"(dout + ((long long)ip_tok_31 * 7168ll + (long long)th_c)));
            }
            int ip_tok_32 = t + 2 * step;
            if (ip_tok_32 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_g + 7168), "l"(dout + ((long long)ip_tok_32 * 7168ll + (long long)(th_c + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            float vd_s = 0.0f;
            unsigned int ra_o_1 = rb + 28672;
            ra_o_1 = ((ra_o_1 < 229376) ? ra_o_1 : ra_o_1 - 229376);
            unsigned int ra_a_1 = th_a + ra_o_1;
            unsigned int vd_at = ra_a_1;
            asm volatile("cp.async.wait_group 14;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at + 7168));
            float c4_s_1 = 0.0f;
            #pragma unroll
            for (int m_2 = 0; m_2 < 4; m_2++) {
                float _dot_9;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_9) : "r"(gw[m_2]), "r"(vw[m_2]), "f"(c4_s_1));
                c4_s_1 = _dot_9;
            }
            float dc_s_0 = c4_s_1;
            float c4_s_2 = 0.0f;
            #pragma unroll
            for (int m_3 = 0; m_3 < 4; m_3++) {
                float _dot_10;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_10) : "r"(gw[4 + m_3]), "r"(vw[4 + m_3]), "f"(c4_s_2));
                c4_s_2 = _dot_10;
            }
            float dc_c_1 = c4_s_2;
            float _add_11;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_11) : "f"(dc_s_0), "f"(dc_c_1));
            dc_s_0 = _add_11;
            float vd_c = dc_s_0;
            vd_s = vd_c;
            q[1] = vd_s;
            float vd_s_0 = 0.0f;
            unsigned int ra_o_2 = rb + 43008;
            ra_o_2 = ((ra_o_2 < 229376) ? ra_o_2 : ra_o_2 - 229376);
            unsigned int ra_a_2 = th_a + ra_o_2;
            unsigned int vd_at_0 = ra_a_2;
            asm volatile("cp.async.wait_group 13;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_0 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_0 + 7168));
            float c4_s_3 = 0.0f;
            #pragma unroll
            for (int m_4 = 0; m_4 < 4; m_4++) {
                float _dot_12;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_12) : "r"(gw[m_4]), "r"(vw[m_4]), "f"(c4_s_3));
                c4_s_3 = _dot_12;
            }
            float dc_s_1 = c4_s_3;
            float c4_s_4 = 0.0f;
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
                    : "=f"(_dot_13) : "r"(gw[4 + m_5]), "r"(vw[4 + m_5]), "f"(c4_s_4));
                c4_s_4 = _dot_13;
            }
            float dc_c_2 = c4_s_4;
            float _add_14;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_14) : "f"(dc_s_1), "f"(dc_c_2));
            dc_s_1 = _add_14;
            float vd_c_0 = dc_s_1;
            vd_s_0 = vd_c_0;
            q[2] = vd_s_0;
            float vd_s_1 = 0.0f;
            unsigned int ra_o_3 = rb + 57344;
            ra_o_3 = ((ra_o_3 < 229376) ? ra_o_3 : ra_o_3 - 229376);
            unsigned int ra_a_3 = th_a + ra_o_3;
            unsigned int vd_at_1 = ra_a_3;
            asm volatile("cp.async.wait_group 12;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_1 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_1 + 7168));
            float c4_s_5 = 0.0f;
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
                    : "=f"(_dot_15) : "r"(gw[m_6]), "r"(vw[m_6]), "f"(c4_s_5));
                c4_s_5 = _dot_15;
            }
            float dc_s_2 = c4_s_5;
            float c4_s_6 = 0.0f;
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
                    : "=f"(_dot_16) : "r"(gw[4 + m_7]), "r"(vw[4 + m_7]), "f"(c4_s_6));
                c4_s_6 = _dot_16;
            }
            float dc_c_3 = c4_s_6;
            float _add_17;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_17) : "f"(dc_s_2), "f"(dc_c_3));
            dc_s_2 = _add_17;
            float vd_c_1 = dc_s_2;
            vd_s_1 = vd_c_1;
            q[3] = vd_s_1;
            int pf_upper = lane & 16;
            float pf_keep = ((pf_upper != 0) ? 0.0f : q[3]);
            float pf_send = ((pf_upper != 0) ? q[3] : 0.0f);
            float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, pf_send, 16);
            q[3] = pf_keep + _shfl_xor_sync_18;
            float vd_s_2 = 0.0f;
            unsigned int ra_o_4 = rb + 71680;
            ra_o_4 = ((ra_o_4 < 229376) ? ra_o_4 : ra_o_4 - 229376);
            unsigned int ra_a_4 = th_a + ra_o_4;
            unsigned int vd_at_2 = ra_a_4;
            asm volatile("cp.async.wait_group 11;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_2 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_2 + 7168));
            float c4_s_7 = 0.0f;
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float _dot_19;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_19) : "r"(gw[m_8]), "r"(vw[m_8]), "f"(c4_s_7));
                c4_s_7 = _dot_19;
            }
            float dc_s_3 = c4_s_7;
            float c4_s_8 = 0.0f;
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
                    : "=f"(_dot_20) : "r"(gw[4 + m_9]), "r"(vw[4 + m_9]), "f"(c4_s_8));
                c4_s_8 = _dot_20;
            }
            float dc_c_4 = c4_s_8;
            float _add_21;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_21) : "f"(dc_s_3), "f"(dc_c_4));
            dc_s_3 = _add_21;
            float vd_c_2 = dc_s_3;
            vd_s_2 = vd_c_2;
            int pf_upper_0 = lane & 16;
            float pf_keep_0 = ((pf_upper_0 != 0) ? vd_s_2 : q[0]);
            float pf_send_0 = ((pf_upper_0 != 0) ? q[0] : vd_s_2);
            float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, pf_send_0, 16);
            q[0] = pf_keep_0 + _shfl_xor_sync_22;
            float vd_s_3 = 0.0f;
            unsigned int ra_o_5 = rb + 86016;
            ra_o_5 = ((ra_o_5 < 229376) ? ra_o_5 : ra_o_5 - 229376);
            unsigned int ra_a_5 = th_a + ra_o_5;
            unsigned int vd_at_3 = ra_a_5;
            asm volatile("cp.async.wait_group 10;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_3 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_3 + 7168));
            float c4_s_9 = 0.0f;
            #pragma unroll
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float _dot_23;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_23) : "r"(gw[m_10]), "r"(vw[m_10]), "f"(c4_s_9));
                c4_s_9 = _dot_23;
            }
            float dc_s_4 = c4_s_9;
            float c4_s_10 = 0.0f;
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
                    : "=f"(_dot_24) : "r"(gw[4 + m_11]), "r"(vw[4 + m_11]), "f"(c4_s_10));
                c4_s_10 = _dot_24;
            }
            float dc_c_5 = c4_s_10;
            float _add_25;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_25) : "f"(dc_s_4), "f"(dc_c_5));
            dc_s_4 = _add_25;
            float vd_c_3 = dc_s_4;
            vd_s_3 = vd_c_3;
            int pf_upper_1 = lane & 16;
            float pf_keep_1 = ((pf_upper_1 != 0) ? vd_s_3 : q[1]);
            float pf_send_1 = ((pf_upper_1 != 0) ? q[1] : vd_s_3);
            float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, pf_send_1, 16);
            q[1] = pf_keep_1 + _shfl_xor_sync_26;
            float vd_s_4 = 0.0f;
            unsigned int ra_o_6 = rb + 100352;
            ra_o_6 = ((ra_o_6 < 229376) ? ra_o_6 : ra_o_6 - 229376);
            unsigned int ra_a_6 = th_a + ra_o_6;
            unsigned int vd_at_4 = ra_a_6;
            asm volatile("cp.async.wait_group 9;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_4 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_4 + 7168));
            float c4_s_11 = 0.0f;
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float _dot_27;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_27) : "r"(gw[m_12]), "r"(vw[m_12]), "f"(c4_s_11));
                c4_s_11 = _dot_27;
            }
            float dc_s_5 = c4_s_11;
            float c4_s_12 = 0.0f;
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float _dot_28;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_28) : "r"(gw[4 + m_13]), "r"(vw[4 + m_13]), "f"(c4_s_12));
                c4_s_12 = _dot_28;
            }
            float dc_c_6 = c4_s_12;
            float _add_29;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_29) : "f"(dc_s_5), "f"(dc_c_6));
            dc_s_5 = _add_29;
            float vd_c_4 = dc_s_5;
            vd_s_4 = vd_c_4;
            int pf_upper_2 = lane & 16;
            float pf_keep_2 = ((pf_upper_2 != 0) ? vd_s_4 : q[2]);
            float pf_send_2 = ((pf_upper_2 != 0) ? q[2] : vd_s_4);
            float _shfl_xor_sync_30 = __shfl_xor_sync(0xFFFFFFFF, pf_send_2, 16);
            q[2] = pf_keep_2 + _shfl_xor_sync_30;
            #pragma unroll
            for (int i_0 = 0; i_0 < 2; i_0++) {
                int ps_upper_0 = lane & 8;
                float ps_keep_0 = ((ps_upper_0 != 0) ? q[2 + i_0] : q[i_0]);
                float ps_send_0 = ((ps_upper_0 != 0) ? q[i_0] : q[2 + i_0]);
                float _shfl_xor_sync_31 = __shfl_xor_sync(0xFFFFFFFF, ps_send_0, 8);
                q[i_0] = ps_keep_0 + _shfl_xor_sync_31;
            }
            #pragma unroll
            for (int i_1_1 = 0; i_1_1 < 1; i_1_1++) {
                int ps_upper_1 = lane & 4;
                float ps_keep_1 = ((ps_upper_1 != 0) ? q[1 + i_1_1] : q[i_1_1]);
                float ps_send_1 = ((ps_upper_1 != 0) ? q[i_1_1] : q[1 + i_1_1]);
                float _shfl_xor_sync_32 = __shfl_xor_sync(0xFFFFFFFF, ps_send_1, 4);
                q[i_1_1] = ps_keep_1 + _shfl_xor_sync_32;
            }
            float ps_own = q[0];
            float _shfl_xor_sync_33 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 2);
            ps_own = ps_own + _shfl_xor_sync_33;
            float _shfl_xor_sync_34 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 1);
            ps_own = ps_own + _shfl_xor_sync_34;
            float lg_word = ps_own;
            int lg_row = xs * 112;
            uint32_t _read_special_reg_35;
            asm volatile("mov.u32 %0, %%laneid;" : "=r"(_read_special_reg_35));
            int la_l_2 = (int)_read_special_reg_35;
            int la_j_2 = ((la_l_2) < (6) ? (la_l_2) : (6));
            int la_a_2 = ((la_l_2 < n) ? 1 : 0);
            uint32_t _read_special_reg_36;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(_read_special_reg_36));
            int lg_w = (int)(_read_special_reg_36 >> 5);
            if ((la_l_2 & 3) == 0) {
                wtab[lg_row + lg_w * 8 + (la_l_2 >> 4) * 4 + (la_l_2 >> 2 & 3)] = lg_word;
            }
            __syncthreads();
            alignas(8) float tr_w[14];
            #pragma unroll
            for (int wi = 0; wi < 14; wi++) {
                tr_w[wi] = wtab[lg_row + la_j_2 + wi * 8];
            }
            tr_w[0] = tr_w[0] + tr_w[1];
            tr_w[2] = tr_w[2] + tr_w[3];
            tr_w[4] = tr_w[4] + tr_w[5];
            tr_w[6] = tr_w[6] + tr_w[7];
            tr_w[8] = tr_w[8] + tr_w[9];
            tr_w[10] = tr_w[10] + tr_w[11];
            tr_w[12] = tr_w[12] + tr_w[13];
            tr_w[0] = tr_w[0] + tr_w[2];
            tr_w[4] = tr_w[4] + tr_w[6];
            tr_w[8] = tr_w[8] + tr_w[10];
            tr_w[0] = tr_w[0] + tr_w[4];
            tr_w[8] = tr_w[8] + tr_w[12];
            tr_w[0] = tr_w[0] + tr_w[8];
            float lg_dp = tr_w[0];
            xs = 1 - xs;
            float lg_p = st[0];
            float lg_r = st[1];
            float _shfl_sync_37 = __shfl_sync(0xFFFFFFFF, lg_dp, tr_c);
            float lg_q = lg_dp - _shfl_sync_37;
            float lg_pq = ((la_a_2 != 0) ? mul_f32_rn_noftz(lg_p, lg_q) : 0.0f);
            float lg_S = lg_pq;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                lg_S += __shfl_xor_sync(0xFFFFFFFF, lg_S, offset);
            float lg_ds = lg_p * (lg_q - lg_S);
            ga[0] = lg_p;
            ga[1] = lg_ds * lg_r;
            float _fdiv_38 = __fdiv_rn(lg_ds * st[2] * (lg_r * lg_r * lg_r), 7168.0f);
            ga[2] = _fdiv_38;
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 up_g = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_14]));
                gf[2 * m_14] = up_g.x;
                gf[2 * m_14 + 1] = up_g.y;
            }
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float2 up_g_1 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_15]));
                gf[8 + 2 * m_15] = up_g_1.x;
                gf[8 + 2 * m_15 + 1] = up_g_1.y;
            }
            #pragma unroll
            for (int i_5 = 0; i_5 < 16; i_5++) {
                tk_w[i_5] = 0.0f;
            }
            uint32_t th_t_0;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_0));
            unsigned int th_a_0 = stage_addr + 16 * th_t_0;
            int th_c_0 = (int)th_t_0 * 8;
            unsigned int ra_o_7 = rb + 14336;
            ra_o_7 = ((ra_o_7 < 229376) ? ra_o_7 : ra_o_7 - 229376);
            unsigned int ra_a_7 = th_a_0 + ra_o_7;
            unsigned int tr_at_0 = ra_a_7;
            float _shfl_sync_39 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_39;
            float _shfl_sync_40 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_40;
            float _shfl_sync_42 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_41;
            asm("neg.f32 %0, %1;" : "=f"(_neg_41) : "f"(_shfl_sync_42));
            pj4[2] = _neg_41;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_0 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_0 + 7168));
            float2 ds_p2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv[8];
            #pragma unroll
            for (int m_16 = 0; m_16 < 4; m_16++) {
                float2 ds_v = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_16]));
                float2 ds_g = make_float2(gf[2 * m_16], gf[2 * m_16 + 1]);
                float2 ds_wv = make_float2(wf[2 * m_16], wf[2 * m_16 + 1]);
                float2 ds_o = fma_f32x2_rn_noftz(ds_b2, ds_v, fma_f32x2_rn_noftz(ds_p2, ds_g, mul_f32x2_noftz(ds_a2, ds_wv)));
                float2 ds_t = fma_f32x2_rn_noftz(ds_a2, ds_v, make_float2(tk_w[2 * m_16], tk_w[2 * m_16 + 1]));
                ds_dv[2 * m_16] = ds_o.x;
                tk_w[2 * m_16] = ds_t.x;
                ds_dv[2 * m_16 + 1] = ds_o.y;
                tk_w[2 * m_16 + 1] = ds_t.y;
            }
            alignas(8) unsigned int ss_packed[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv[_lp*2 + 0], ds_dv[_lp*2+1 + 0]));
                ss_packed[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)th_c_0))[0] = reinterpret_cast<int4*>(ss_packed)[0];
            float2 ds_p2_0 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_0 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_0 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_0[8];
            #pragma unroll
            for (int m_17 = 0; m_17 < 4; m_17++) {
                float2 ds_v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_17]));
                float2 ds_g_1 = make_float2(gf[8 + 2 * m_17], gf[8 + 2 * m_17 + 1]);
                float2 ds_wv_1 = make_float2(wf[8 + 2 * m_17], wf[8 + 2 * m_17 + 1]);
                float2 ds_o_1 = fma_f32x2_rn_noftz(ds_b2_0, ds_v_1, fma_f32x2_rn_noftz(ds_p2_0, ds_g_1, mul_f32x2_noftz(ds_a2_0, ds_wv_1)));
                float2 ds_t_1 = fma_f32x2_rn_noftz(ds_a2_0, ds_v_1, make_float2(tk_w[8 + 2 * m_17], tk_w[8 + 2 * m_17 + 1]));
                ds_dv_0[2 * m_17] = ds_o_1.x;
                tk_w[8 + 2 * m_17] = ds_t_1.x;
                ds_dv_0[2 * m_17 + 1] = ds_o_1.y;
                tk_w[8 + 2 * m_17 + 1] = ds_t_1.y;
            }
            alignas(8) unsigned int ss_packed_0[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_0[_lp*2 + 0], ds_dv_0[_lp*2+1 + 0]));
                ss_packed_0[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(th_c_0 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_0)[0];
            int ip_tok_33 = t + 2 * step;
            if (ip_tok_33 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_0 + 0), "l"(v0 + ((long long)ip_tok_33 * 7168ll + (long long)th_c_0)));
            }
            int ip_tok_34 = t + 2 * step;
            if (ip_tok_34 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_0 + 7168), "l"(v0 + ((long long)ip_tok_34 * 7168ll + (long long)(th_c_0 + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_1;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_1));
            unsigned int th_a_1 = stage_addr + 16 * th_t_1;
            int th_c_1 = (int)th_t_1 * 8;
            unsigned int ra_o_8 = rb + 28672;
            ra_o_8 = ((ra_o_8 < 229376) ? ra_o_8 : ra_o_8 - 229376);
            unsigned int ra_a_8 = th_a_1 + ra_o_8;
            unsigned int tr_at_1 = ra_a_8;
            float _shfl_sync_43 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_43;
            float _shfl_sync_44 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_44;
            float _shfl_sync_46 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_45;
            asm("neg.f32 %0, %1;" : "=f"(_neg_45) : "f"(_shfl_sync_46));
            pj4[2] = _neg_45;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_1 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_1 + 7168));
            float2 ds_p2_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_1[8];
            #pragma unroll
            for (int m_18 = 0; m_18 < 4; m_18++) {
                float2 ds_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_18]));
                float2 ds_g_2 = make_float2(gf[2 * m_18], gf[2 * m_18 + 1]);
                float2 ds_wv_2 = make_float2(wf[2 * m_18], wf[2 * m_18 + 1]);
                float2 ds_o_2 = fma_f32x2_rn_noftz(ds_b2_1, ds_v_2, fma_f32x2_rn_noftz(ds_p2_1, ds_g_2, mul_f32x2_noftz(ds_a2_1, ds_wv_2)));
                float2 ds_t_2 = fma_f32x2_rn_noftz(ds_a2_1, ds_v_2, make_float2(tk_w[2 * m_18], tk_w[2 * m_18 + 1]));
                ds_dv_1[2 * m_18] = ds_o_2.x;
                tk_w[2 * m_18] = ds_t_2.x;
                ds_dv_1[2 * m_18 + 1] = ds_o_2.y;
                tk_w[2 * m_18 + 1] = ds_t_2.y;
            }
            alignas(8) unsigned int ss_packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_1[_lp*2 + 0], ds_dv_1[_lp*2+1 + 0]));
                ss_packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)th_c_1))[0] = reinterpret_cast<int4*>(ss_packed_1)[0];
            float2 ds_p2_2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_2[8];
            #pragma unroll
            for (int m_19 = 0; m_19 < 4; m_19++) {
                float2 ds_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_19]));
                float2 ds_g_3 = make_float2(gf[8 + 2 * m_19], gf[8 + 2 * m_19 + 1]);
                float2 ds_wv_3 = make_float2(wf[8 + 2 * m_19], wf[8 + 2 * m_19 + 1]);
                float2 ds_o_3 = fma_f32x2_rn_noftz(ds_b2_2, ds_v_3, fma_f32x2_rn_noftz(ds_p2_2, ds_g_3, mul_f32x2_noftz(ds_a2_2, ds_wv_3)));
                float2 ds_t_3 = fma_f32x2_rn_noftz(ds_a2_2, ds_v_3, make_float2(tk_w[8 + 2 * m_19], tk_w[8 + 2 * m_19 + 1]));
                ds_dv_2[2 * m_19] = ds_o_3.x;
                tk_w[8 + 2 * m_19] = ds_t_3.x;
                ds_dv_2[2 * m_19 + 1] = ds_o_3.y;
                tk_w[8 + 2 * m_19 + 1] = ds_t_3.y;
            }
            alignas(8) unsigned int ss_packed_2[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_2[_lp*2 + 0], ds_dv_2[_lp*2+1 + 0]));
                ss_packed_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(th_c_1 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_2)[0];
            int ip_tok_35 = t + 2 * step;
            if (ip_tok_35 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_1 + 0), "l"(v1 + ((long long)ip_tok_35 * 7168ll + (long long)th_c_1)));
            }
            int ip_tok_36 = t + 2 * step;
            if (ip_tok_36 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_1 + 7168), "l"(v1 + ((long long)ip_tok_36 * 7168ll + (long long)(th_c_1 + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_2;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_2));
            unsigned int th_a_2 = stage_addr + 16 * th_t_2;
            int th_c_2 = (int)th_t_2 * 8;
            unsigned int ra_o_9 = rb + 43008;
            ra_o_9 = ((ra_o_9 < 229376) ? ra_o_9 : ra_o_9 - 229376);
            unsigned int ra_a_9 = th_a_2 + ra_o_9;
            unsigned int tr_at_2 = ra_a_9;
            float _shfl_sync_47 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_47;
            float _shfl_sync_48 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_48;
            float _shfl_sync_50 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_49;
            asm("neg.f32 %0, %1;" : "=f"(_neg_49) : "f"(_shfl_sync_50));
            pj4[2] = _neg_49;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_2 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_2 + 7168));
            float2 ds_p2_3 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_3 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_3 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_3[8];
            #pragma unroll
            for (int m_20 = 0; m_20 < 4; m_20++) {
                float2 ds_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_20]));
                float2 ds_g_4 = make_float2(gf[2 * m_20], gf[2 * m_20 + 1]);
                float2 ds_wv_4 = make_float2(wf[2 * m_20], wf[2 * m_20 + 1]);
                float2 ds_o_4 = fma_f32x2_rn_noftz(ds_b2_3, ds_v_4, fma_f32x2_rn_noftz(ds_p2_3, ds_g_4, mul_f32x2_noftz(ds_a2_3, ds_wv_4)));
                float2 ds_t_4 = fma_f32x2_rn_noftz(ds_a2_3, ds_v_4, make_float2(tk_w[2 * m_20], tk_w[2 * m_20 + 1]));
                ds_dv_3[2 * m_20] = ds_o_4.x;
                tk_w[2 * m_20] = ds_t_4.x;
                ds_dv_3[2 * m_20 + 1] = ds_o_4.y;
                tk_w[2 * m_20 + 1] = ds_t_4.y;
            }
            alignas(8) unsigned int ss_packed_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_3[_lp*2 + 0], ds_dv_3[_lp*2+1 + 0]));
                ss_packed_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)th_c_2))[0] = reinterpret_cast<int4*>(ss_packed_3)[0];
            float2 ds_p2_4 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_4 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_4 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_4[8];
            #pragma unroll
            for (int m_21 = 0; m_21 < 4; m_21++) {
                float2 ds_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_21]));
                float2 ds_g_5 = make_float2(gf[8 + 2 * m_21], gf[8 + 2 * m_21 + 1]);
                float2 ds_wv_5 = make_float2(wf[8 + 2 * m_21], wf[8 + 2 * m_21 + 1]);
                float2 ds_o_5 = fma_f32x2_rn_noftz(ds_b2_4, ds_v_5, fma_f32x2_rn_noftz(ds_p2_4, ds_g_5, mul_f32x2_noftz(ds_a2_4, ds_wv_5)));
                float2 ds_t_5 = fma_f32x2_rn_noftz(ds_a2_4, ds_v_5, make_float2(tk_w[8 + 2 * m_21], tk_w[8 + 2 * m_21 + 1]));
                ds_dv_4[2 * m_21] = ds_o_5.x;
                tk_w[8 + 2 * m_21] = ds_t_5.x;
                ds_dv_4[2 * m_21 + 1] = ds_o_5.y;
                tk_w[8 + 2 * m_21 + 1] = ds_t_5.y;
            }
            alignas(8) unsigned int ss_packed_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_4[_lp*2 + 0], ds_dv_4[_lp*2+1 + 0]));
                ss_packed_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)(th_c_2 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_4)[0];
            int ip_tok_37 = t + 2 * step;
            if (ip_tok_37 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_2 + 0), "l"(v2 + ((long long)ip_tok_37 * 7168ll + (long long)th_c_2)));
            }
            int ip_tok_38 = t + 2 * step;
            if (ip_tok_38 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_2 + 7168), "l"(v2 + ((long long)ip_tok_38 * 7168ll + (long long)(th_c_2 + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_3;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_3));
            unsigned int th_a_3 = stage_addr + 16 * th_t_3;
            int th_c_3 = (int)th_t_3 * 8;
            unsigned int ra_o_10 = rb + 57344;
            ra_o_10 = ((ra_o_10 < 229376) ? ra_o_10 : ra_o_10 - 229376);
            unsigned int ra_a_10 = th_a_3 + ra_o_10;
            unsigned int tr_at_3 = ra_a_10;
            float _shfl_sync_51 = __shfl_sync(0xFFFFFFFF, ga[0], 3);
            pj4[0] = _shfl_sync_51;
            float _shfl_sync_52 = __shfl_sync(0xFFFFFFFF, ga[1], 3);
            pj4[1] = _shfl_sync_52;
            float _shfl_sync_54 = __shfl_sync(0xFFFFFFFF, ga[2], 3);
            float _neg_53;
            asm("neg.f32 %0, %1;" : "=f"(_neg_53) : "f"(_shfl_sync_54));
            pj4[2] = _neg_53;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_3 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_3 + 7168));
            float2 ds_p2_5 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_5 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_5 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_5[8];
            #pragma unroll
            for (int m_22 = 0; m_22 < 4; m_22++) {
                float2 ds_v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_22]));
                float2 ds_g_6 = make_float2(gf[2 * m_22], gf[2 * m_22 + 1]);
                float2 ds_wv_6 = make_float2(wf[2 * m_22], wf[2 * m_22 + 1]);
                float2 ds_o_6 = fma_f32x2_rn_noftz(ds_b2_5, ds_v_6, fma_f32x2_rn_noftz(ds_p2_5, ds_g_6, mul_f32x2_noftz(ds_a2_5, ds_wv_6)));
                float2 ds_t_6 = fma_f32x2_rn_noftz(ds_a2_5, ds_v_6, make_float2(tk_w[2 * m_22], tk_w[2 * m_22 + 1]));
                ds_dv_5[2 * m_22] = ds_o_6.x;
                tk_w[2 * m_22] = ds_t_6.x;
                ds_dv_5[2 * m_22 + 1] = ds_o_6.y;
                tk_w[2 * m_22 + 1] = ds_t_6.y;
            }
            alignas(8) unsigned int ss_packed_5[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_5[_lp*2 + 0], ds_dv_5[_lp*2+1 + 0]));
                ss_packed_5[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + ((long long)t * 7168ll + (long long)th_c_3))[0] = reinterpret_cast<int4*>(ss_packed_5)[0];
            float2 ds_p2_6 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_6 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_6 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_6[8];
            #pragma unroll
            for (int m_23 = 0; m_23 < 4; m_23++) {
                float2 ds_v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_23]));
                float2 ds_g_7 = make_float2(gf[8 + 2 * m_23], gf[8 + 2 * m_23 + 1]);
                float2 ds_wv_7 = make_float2(wf[8 + 2 * m_23], wf[8 + 2 * m_23 + 1]);
                float2 ds_o_7 = fma_f32x2_rn_noftz(ds_b2_6, ds_v_7, fma_f32x2_rn_noftz(ds_p2_6, ds_g_7, mul_f32x2_noftz(ds_a2_6, ds_wv_7)));
                float2 ds_t_7 = fma_f32x2_rn_noftz(ds_a2_6, ds_v_7, make_float2(tk_w[8 + 2 * m_23], tk_w[8 + 2 * m_23 + 1]));
                ds_dv_6[2 * m_23] = ds_o_7.x;
                tk_w[8 + 2 * m_23] = ds_t_7.x;
                ds_dv_6[2 * m_23 + 1] = ds_o_7.y;
                tk_w[8 + 2 * m_23 + 1] = ds_t_7.y;
            }
            alignas(8) unsigned int ss_packed_6[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_6[_lp*2 + 0], ds_dv_6[_lp*2+1 + 0]));
                ss_packed_6[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + ((long long)t * 7168ll + (long long)(th_c_3 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_6)[0];
            int ip_tok_39 = t + 2 * step;
            if (ip_tok_39 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_3 + 0), "l"(v3 + ((long long)ip_tok_39 * 7168ll + (long long)th_c_3)));
            }
            int ip_tok_40 = t + 2 * step;
            if (ip_tok_40 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_3 + 7168), "l"(v3 + ((long long)ip_tok_40 * 7168ll + (long long)(th_c_3 + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_4;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_4));
            unsigned int th_a_4 = stage_addr + 16 * th_t_4;
            int th_c_4 = (int)th_t_4 * 8;
            unsigned int ra_o_11 = rb + 71680;
            ra_o_11 = ((ra_o_11 < 229376) ? ra_o_11 : ra_o_11 - 229376);
            unsigned int ra_a_11 = th_a_4 + ra_o_11;
            unsigned int tr_at_4 = ra_a_11;
            float _shfl_sync_55 = __shfl_sync(0xFFFFFFFF, ga[0], 4);
            pj4[0] = _shfl_sync_55;
            float _shfl_sync_56 = __shfl_sync(0xFFFFFFFF, ga[1], 4);
            pj4[1] = _shfl_sync_56;
            float _shfl_sync_58 = __shfl_sync(0xFFFFFFFF, ga[2], 4);
            float _neg_57;
            asm("neg.f32 %0, %1;" : "=f"(_neg_57) : "f"(_shfl_sync_58));
            pj4[2] = _neg_57;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_4 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_4 + 7168));
            float2 ds_p2_7 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_7 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_7 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_7[8];
            #pragma unroll
            for (int m_24 = 0; m_24 < 4; m_24++) {
                float2 ds_v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_24]));
                float2 ds_g_8 = make_float2(gf[2 * m_24], gf[2 * m_24 + 1]);
                float2 ds_wv_8 = make_float2(wf[2 * m_24], wf[2 * m_24 + 1]);
                float2 ds_o_8 = fma_f32x2_rn_noftz(ds_b2_7, ds_v_8, fma_f32x2_rn_noftz(ds_p2_7, ds_g_8, mul_f32x2_noftz(ds_a2_7, ds_wv_8)));
                float2 ds_t_8 = fma_f32x2_rn_noftz(ds_a2_7, ds_v_8, make_float2(tk_w[2 * m_24], tk_w[2 * m_24 + 1]));
                ds_dv_7[2 * m_24] = ds_o_8.x;
                tk_w[2 * m_24] = ds_t_8.x;
                ds_dv_7[2 * m_24 + 1] = ds_o_8.y;
                tk_w[2 * m_24 + 1] = ds_t_8.y;
            }
            alignas(8) unsigned int ss_packed_7[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_7[_lp*2 + 0], ds_dv_7[_lp*2+1 + 0]));
                ss_packed_7[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv4 + ((long long)t * 7168ll + (long long)th_c_4))[0] = reinterpret_cast<int4*>(ss_packed_7)[0];
            float2 ds_p2_8 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_8 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_8 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_8[8];
            #pragma unroll
            for (int m_25 = 0; m_25 < 4; m_25++) {
                float2 ds_v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_25]));
                float2 ds_g_9 = make_float2(gf[8 + 2 * m_25], gf[8 + 2 * m_25 + 1]);
                float2 ds_wv_9 = make_float2(wf[8 + 2 * m_25], wf[8 + 2 * m_25 + 1]);
                float2 ds_o_9 = fma_f32x2_rn_noftz(ds_b2_8, ds_v_9, fma_f32x2_rn_noftz(ds_p2_8, ds_g_9, mul_f32x2_noftz(ds_a2_8, ds_wv_9)));
                float2 ds_t_9 = fma_f32x2_rn_noftz(ds_a2_8, ds_v_9, make_float2(tk_w[8 + 2 * m_25], tk_w[8 + 2 * m_25 + 1]));
                ds_dv_8[2 * m_25] = ds_o_9.x;
                tk_w[8 + 2 * m_25] = ds_t_9.x;
                ds_dv_8[2 * m_25 + 1] = ds_o_9.y;
                tk_w[8 + 2 * m_25 + 1] = ds_t_9.y;
            }
            alignas(8) unsigned int ss_packed_8[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_8[_lp*2 + 0], ds_dv_8[_lp*2+1 + 0]));
                ss_packed_8[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv4 + ((long long)t * 7168ll + (long long)(th_c_4 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_8)[0];
            int ip_tok_41 = t + 2 * step;
            if (ip_tok_41 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_4 + 0), "l"(v4 + ((long long)ip_tok_41 * 7168ll + (long long)th_c_4)));
            }
            int ip_tok_42 = t + 2 * step;
            if (ip_tok_42 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_4 + 7168), "l"(v4 + ((long long)ip_tok_42 * 7168ll + (long long)(th_c_4 + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_5;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_5));
            unsigned int th_a_5 = stage_addr + 16 * th_t_5;
            int th_c_5 = (int)th_t_5 * 8;
            unsigned int ra_o_12 = rb + 86016;
            ra_o_12 = ((ra_o_12 < 229376) ? ra_o_12 : ra_o_12 - 229376);
            unsigned int ra_a_12 = th_a_5 + ra_o_12;
            unsigned int tr_at_5 = ra_a_12;
            float _shfl_sync_59 = __shfl_sync(0xFFFFFFFF, ga[0], 5);
            pj4[0] = _shfl_sync_59;
            float _shfl_sync_60 = __shfl_sync(0xFFFFFFFF, ga[1], 5);
            pj4[1] = _shfl_sync_60;
            float _shfl_sync_62 = __shfl_sync(0xFFFFFFFF, ga[2], 5);
            float _neg_61;
            asm("neg.f32 %0, %1;" : "=f"(_neg_61) : "f"(_shfl_sync_62));
            pj4[2] = _neg_61;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_5 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_5 + 7168));
            float2 ds_p2_9 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_9 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_9 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_9[8];
            #pragma unroll
            for (int m_26 = 0; m_26 < 4; m_26++) {
                float2 ds_v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_26]));
                float2 ds_g_10 = make_float2(gf[2 * m_26], gf[2 * m_26 + 1]);
                float2 ds_wv_10 = make_float2(wf[2 * m_26], wf[2 * m_26 + 1]);
                float2 ds_o_10 = fma_f32x2_rn_noftz(ds_b2_9, ds_v_10, fma_f32x2_rn_noftz(ds_p2_9, ds_g_10, mul_f32x2_noftz(ds_a2_9, ds_wv_10)));
                float2 ds_t_10 = fma_f32x2_rn_noftz(ds_a2_9, ds_v_10, make_float2(tk_w[2 * m_26], tk_w[2 * m_26 + 1]));
                ds_dv_9[2 * m_26] = ds_o_10.x;
                tk_w[2 * m_26] = ds_t_10.x;
                ds_dv_9[2 * m_26 + 1] = ds_o_10.y;
                tk_w[2 * m_26 + 1] = ds_t_10.y;
            }
            alignas(8) unsigned int ss_packed_9[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_9[_lp*2 + 0], ds_dv_9[_lp*2+1 + 0]));
                ss_packed_9[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv5 + ((long long)t * 7168ll + (long long)th_c_5))[0] = reinterpret_cast<int4*>(ss_packed_9)[0];
            float2 ds_p2_10 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_10 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_10 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_10[8];
            #pragma unroll
            for (int m_27 = 0; m_27 < 4; m_27++) {
                float2 ds_v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_27]));
                float2 ds_g_11 = make_float2(gf[8 + 2 * m_27], gf[8 + 2 * m_27 + 1]);
                float2 ds_wv_11 = make_float2(wf[8 + 2 * m_27], wf[8 + 2 * m_27 + 1]);
                float2 ds_o_11 = fma_f32x2_rn_noftz(ds_b2_10, ds_v_11, fma_f32x2_rn_noftz(ds_p2_10, ds_g_11, mul_f32x2_noftz(ds_a2_10, ds_wv_11)));
                float2 ds_t_11 = fma_f32x2_rn_noftz(ds_a2_10, ds_v_11, make_float2(tk_w[8 + 2 * m_27], tk_w[8 + 2 * m_27 + 1]));
                ds_dv_10[2 * m_27] = ds_o_11.x;
                tk_w[8 + 2 * m_27] = ds_t_11.x;
                ds_dv_10[2 * m_27 + 1] = ds_o_11.y;
                tk_w[8 + 2 * m_27 + 1] = ds_t_11.y;
            }
            alignas(8) unsigned int ss_packed_10[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_10[_lp*2 + 0], ds_dv_10[_lp*2+1 + 0]));
                ss_packed_10[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv5 + ((long long)t * 7168ll + (long long)(th_c_5 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_10)[0];
            int ip_tok_43 = t + 2 * step;
            if (ip_tok_43 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_5 + 0), "l"(v5 + ((long long)ip_tok_43 * 7168ll + (long long)th_c_5)));
            }
            int ip_tok_44 = t + 2 * step;
            if (ip_tok_44 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_5 + 7168), "l"(v5 + ((long long)ip_tok_44 * 7168ll + (long long)(th_c_5 + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_6;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_6));
            unsigned int th_a_6 = stage_addr + 16 * th_t_6;
            int th_c_6 = (int)th_t_6 * 8;
            unsigned int ra_o_13 = rb + 100352;
            ra_o_13 = ((ra_o_13 < 229376) ? ra_o_13 : ra_o_13 - 229376);
            unsigned int ra_a_13 = th_a_6 + ra_o_13;
            unsigned int tr_at_6 = ra_a_13;
            float _shfl_sync_63 = __shfl_sync(0xFFFFFFFF, ga[0], 6);
            pj4[0] = _shfl_sync_63;
            float _shfl_sync_64 = __shfl_sync(0xFFFFFFFF, ga[1], 6);
            pj4[1] = _shfl_sync_64;
            float _shfl_sync_66 = __shfl_sync(0xFFFFFFFF, ga[2], 6);
            float _neg_65;
            asm("neg.f32 %0, %1;" : "=f"(_neg_65) : "f"(_shfl_sync_66));
            pj4[2] = _neg_65;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_6 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_6 + 7168));
            float2 ds_p2_11 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_11 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_11 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_11[8];
            #pragma unroll
            for (int m_28 = 0; m_28 < 4; m_28++) {
                float2 ds_v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_28]));
                float2 ds_g_12 = make_float2(gf[2 * m_28], gf[2 * m_28 + 1]);
                float2 ds_wv_12 = make_float2(wf[2 * m_28], wf[2 * m_28 + 1]);
                float2 ds_o_12 = fma_f32x2_rn_noftz(ds_b2_11, ds_v_12, fma_f32x2_rn_noftz(ds_p2_11, ds_g_12, mul_f32x2_noftz(ds_a2_11, ds_wv_12)));
                float2 ds_t_12 = fma_f32x2_rn_noftz(ds_a2_11, ds_v_12, make_float2(tk_w[2 * m_28], tk_w[2 * m_28 + 1]));
                ds_dv_11[2 * m_28] = ds_o_12.x;
                tk_w[2 * m_28] = ds_t_12.x;
                ds_dv_11[2 * m_28 + 1] = ds_o_12.y;
                tk_w[2 * m_28 + 1] = ds_t_12.y;
            }
            alignas(8) unsigned int ss_packed_11[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_11[_lp*2 + 0], ds_dv_11[_lp*2+1 + 0]));
                ss_packed_11[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv6 + ((long long)t * 7168ll + (long long)th_c_6))[0] = reinterpret_cast<int4*>(ss_packed_11)[0];
            float2 ds_p2_12 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_12 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_12 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_12[8];
            #pragma unroll
            for (int m_29 = 0; m_29 < 4; m_29++) {
                float2 ds_v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_29]));
                float2 ds_g_13 = make_float2(gf[8 + 2 * m_29], gf[8 + 2 * m_29 + 1]);
                float2 ds_wv_13 = make_float2(wf[8 + 2 * m_29], wf[8 + 2 * m_29 + 1]);
                float2 ds_o_13 = fma_f32x2_rn_noftz(ds_b2_12, ds_v_13, fma_f32x2_rn_noftz(ds_p2_12, ds_g_13, mul_f32x2_noftz(ds_a2_12, ds_wv_13)));
                float2 ds_t_13 = fma_f32x2_rn_noftz(ds_a2_12, ds_v_13, make_float2(tk_w[8 + 2 * m_29], tk_w[8 + 2 * m_29 + 1]));
                ds_dv_12[2 * m_29] = ds_o_13.x;
                tk_w[8 + 2 * m_29] = ds_t_13.x;
                ds_dv_12[2 * m_29 + 1] = ds_o_13.y;
                tk_w[8 + 2 * m_29 + 1] = ds_t_13.y;
            }
            alignas(8) unsigned int ss_packed_12[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_12[_lp*2 + 0], ds_dv_12[_lp*2+1 + 0]));
                ss_packed_12[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv6 + ((long long)t * 7168ll + (long long)(th_c_6 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_12)[0];
            int ip_tok_45 = t + 2 * step;
            if (ip_tok_45 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_6 + 0), "l"(v6 + ((long long)ip_tok_45 * 7168ll + (long long)th_c_6)));
            }
            int ip_tok_46 = t + 2 * step;
            if (ip_tok_46 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_6 + 7168), "l"(v6 + ((long long)ip_tok_46 * 7168ll + (long long)(th_c_6 + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            #pragma unroll
            for (int i_6 = 0; i_6 < 16; i_6++) {
                float _add_67;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_67) : "f"(blk[i_6]), "f"(tk_w[i_6]));
                blk[i_6] = _add_67;
            }
            nblk = nblk + 1;
            if (nblk % 64 == 0) {
                uint32_t th_t_7;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_7));
                unsigned int th_a_7 = stage_addr + 16 * th_t_7;
                int th_c_7 = (int)th_t_7 * 8;
                if (nblk > 64) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)th_c_7) + 0);
                        f4[0 + 0] = _v4.x;
                        f4[0 + 1] = _v4.y;
                        f4[0 + 2] = _v4.z;
                        f4[0 + 3] = _v4.w;
                    }
                    #pragma unroll
                    for (int i_2_1 = 0; i_2_1 < 4; i_2_1++) {
                        float _add_69;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_69) : "f"(f4[i_2_1]), "f"(blk[i_2_1]));
                        f4[i_2_1] = _add_69;
                    }
                } else {
                    #pragma unroll
                    for (int i_3_1 = 0; i_3_1 < 4; i_3_1++) {
                        f4[i_3_1] = blk[i_3_1];
                    }
                }
                {
                    float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                    *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)th_c_7)) + 0) = _v4;
                }
                if (nblk > 64) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(th_c_7 + 4)) + 0);
                        f4[0 + 0] = _v4.x;
                        f4[0 + 1] = _v4.y;
                        f4[0 + 2] = _v4.z;
                        f4[0 + 3] = _v4.w;
                    }
                    #pragma unroll
                    for (int i_4_1 = 0; i_4_1 < 4; i_4_1++) {
                        float _add_71;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_71) : "f"(f4[i_4_1]), "f"(blk[4 + i_4_1]));
                        f4[i_4_1] = _add_71;
                    }
                } else {
                    #pragma unroll
                    for (int i_5_1 = 0; i_5_1 < 4; i_5_1++) {
                        f4[i_5_1] = blk[4 + i_5_1];
                    }
                }
                {
                    float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                    *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(th_c_7 + 4))) + 0) = _v4;
                }
                if (nblk > 64) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(th_c_7 + 3584)) + 0);
                        f4[0 + 0] = _v4.x;
                        f4[0 + 1] = _v4.y;
                        f4[0 + 2] = _v4.z;
                        f4[0 + 3] = _v4.w;
                    }
                    #pragma unroll
                    for (int i_6_1 = 0; i_6_1 < 4; i_6_1++) {
                        float _add_73;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_73) : "f"(f4[i_6_1]), "f"(blk[8 + i_6_1]));
                        f4[i_6_1] = _add_73;
                    }
                } else {
                    #pragma unroll
                    for (int i_7 = 0; i_7 < 4; i_7++) {
                        f4[i_7] = blk[8 + i_7];
                    }
                }
                {
                    float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                    *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(th_c_7 + 3584))) + 0) = _v4;
                }
                if (nblk > 64) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(th_c_7 + 3584 + 4)) + 0);
                        f4[0 + 0] = _v4.x;
                        f4[0 + 1] = _v4.y;
                        f4[0 + 2] = _v4.z;
                        f4[0 + 3] = _v4.w;
                    }
                    #pragma unroll
                    for (int i_8 = 0; i_8 < 4; i_8++) {
                        float _add_75;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_75) : "f"(f4[i_8]), "f"(blk[12 + i_8]));
                        f4[i_8] = _add_75;
                    }
                } else {
                    #pragma unroll
                    for (int i_9 = 0; i_9 < 4; i_9++) {
                        f4[i_9] = blk[12 + i_9];
                    }
                }
                {
                    float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                    *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(th_c_7 + 3584 + 4))) + 0) = _v4;
                }
                #pragma unroll
                for (int i_10 = 0; i_10 < 16; i_10++) {
                    blk[i_10] = 0.0f;
                }
            }
            #pragma unroll
            for (int i_11 = 0; i_11 < 3; i_11++) {
                st[i_11] = sn[i_11];
            }
            rb = rb + 114688;
            rb = ((rb < 229376) ? rb : rb - 229376);
        }
    } else {
        #pragma unroll 1
        for (int t_1 = first; t_1 < T; t_1 += step) {
            #pragma unroll
            for (int i_12 = 0; i_12 < 3; i_12++) {
                sn[i_12] = 0.0f;
            }
            if (t_1 + step < T) {
                #pragma unroll
                for (int i_13 = 0; i_13 < 3; i_13++) {
                    sn[i_13] = 0.0f;
                }
                uint32_t _read_special_reg_76;
                asm volatile("mov.u32 %0, %%laneid;" : "=r"(_read_special_reg_76));
                int la_l_3 = (int)_read_special_reg_76;
                int la_j_3 = ((la_l_3) < (6) ? (la_l_3) : (6));
                int la_a_3 = ((la_l_3 < n) ? 1 : 0);
                if (la_a_3 != 0) {
                    long long sc_at_2 = (long long)(t_1 + step) * (long long)n + (long long)la_j_3;
                    sn[0] = p[sc_at_2];
                    sn[1] = r[sc_at_2];
                    sn[2] = d[sc_at_2];
                }
            }
            float dm_p_1 = st[0];
            uint32_t _read_special_reg_77;
            asm volatile("mov.u32 %0, %%laneid;" : "=r"(_read_special_reg_77));
            int la_l_4 = (int)_read_special_reg_77;
            int la_j_4 = ((la_l_4) < (6) ? (la_l_4) : (6));
            int la_a_4 = ((la_l_4 < n) ? 1 : 0);
            float dm_pm_1 = ((la_a_4 != 0) ? dm_p_1 : -1.0f);
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                dm_pm_1 = max_noftz(dm_pm_1, __shfl_xor_sync(0xFFFFFFFF, dm_pm_1, offset));
            int dm_cl_1 = ((la_a_4 != 0) ? ((dm_p_1 == dm_pm_1) ? la_l_4 : 32) : 32);
            int dm_c_1;
            asm volatile("redux.sync.min.s32 %0, %1, 0xFFFFFFFF;" : "=r"(dm_c_1) : "r"(dm_cl_1));
            int tr_c_1 = dm_c_1;
            uint32_t th_t_8;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_8));
            unsigned int th_a_8 = stage_addr + 16 * th_t_8;
            int th_c_8 = (int)th_t_8 * 8;
            unsigned int ra_o_14 = rb + 0;
            ra_o_14 = ((ra_o_14 < 229376) ? ra_o_14 : ra_o_14 - 229376);
            unsigned int ra_a_14 = th_a_8 + ra_o_14;
            unsigned int tr_g_1 = ra_a_14;
            asm volatile("cp.async.wait_group 15;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
                : "r"(tr_g_1 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&gw[4])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 3]))
                : "r"(tr_g_1 + 7168));
            unsigned int ra_o_14_1 = rb + 14336;
            ra_o_14_1 = ((ra_o_14_1 < 229376) ? ra_o_14_1 : ra_o_14_1 - 229376);
            unsigned int ra_a_14_1 = th_a_8 + ra_o_14_1;
            unsigned int tr_v_1 = ra_a_14_1;
            asm volatile("cp.async.wait_group 14;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_v_1 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_v_1 + 7168));
            float c4_s_13 = 0.0f;
            #pragma unroll
            for (int m_30 = 0; m_30 < 4; m_30++) {
                float _dot_78;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_78) : "r"(gw[m_30]), "r"(vw[m_30]), "f"(c4_s_13));
                c4_s_13 = _dot_78;
            }
            float dc_s_6 = c4_s_13;
            float c4_s_13_1 = 0.0f;
            #pragma unroll
            for (int m_31 = 0; m_31 < 4; m_31++) {
                float _dot_79;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_79) : "r"(gw[4 + m_31]), "r"(vw[4 + m_31]), "f"(c4_s_13_1));
                c4_s_13_1 = _dot_79;
            }
            float dc_c_7 = c4_s_13_1;
            float _add_80;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_80) : "f"(dc_s_6), "f"(dc_c_7));
            dc_s_6 = _add_80;
            float tr_d_1 = dc_s_6;
            q[0] = tr_d_1;
            int ip_tok_47 = t_1 + 2 * step;
            if (ip_tok_47 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_g_1 + 0), "l"(dout + ((long long)ip_tok_47 * 7168ll + (long long)th_c_8)));
            }
            int ip_tok_48 = t_1 + 2 * step;
            if (ip_tok_48 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_g_1 + 7168), "l"(dout + ((long long)ip_tok_48 * 7168ll + (long long)(th_c_8 + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            float vd_s_5 = 0.0f;
            if (1 < n) {
                unsigned int ra_o_15 = rb + 28672;
                ra_o_15 = ((ra_o_15 < 229376) ? ra_o_15 : ra_o_15 - 229376);
                unsigned int ra_a_15 = th_a_8 + ra_o_15;
                unsigned int vd_at_5 = ra_a_15;
                asm volatile("cp.async.wait_group 14;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(vd_at_5 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(vd_at_5 + 7168));
                float c4_s_14 = 0.0f;
                #pragma unroll
                for (int m_32 = 0; m_32 < 4; m_32++) {
                    float _dot_81;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_81) : "r"(gw[m_32]), "r"(vw[m_32]), "f"(c4_s_14));
                    c4_s_14 = _dot_81;
                }
                float dc_s_6_1 = c4_s_14;
                float c4_s_15 = 0.0f;
                #pragma unroll
                for (int m_33 = 0; m_33 < 4; m_33++) {
                    float _dot_82;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_82) : "r"(gw[4 + m_33]), "r"(vw[4 + m_33]), "f"(c4_s_15));
                    c4_s_15 = _dot_82;
                }
                float dc_c_8 = c4_s_15;
                float _add_83;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_83) : "f"(dc_s_6_1), "f"(dc_c_8));
                dc_s_6_1 = _add_83;
                float vd_c_5 = dc_s_6_1;
                vd_s_5 = vd_c_5;
            }
            q[1] = vd_s_5;
            float vd_s_5_1 = 0.0f;
            if (2 < n) {
                unsigned int ra_o_16 = rb + 43008;
                ra_o_16 = ((ra_o_16 < 229376) ? ra_o_16 : ra_o_16 - 229376);
                unsigned int ra_a_16 = th_a_8 + ra_o_16;
                unsigned int vd_at_6 = ra_a_16;
                asm volatile("cp.async.wait_group 13;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(vd_at_6 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(vd_at_6 + 7168));
                float c4_s_16 = 0.0f;
                #pragma unroll
                for (int m_34 = 0; m_34 < 4; m_34++) {
                    float _dot_84;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_84) : "r"(gw[m_34]), "r"(vw[m_34]), "f"(c4_s_16));
                    c4_s_16 = _dot_84;
                }
                float dc_s_7 = c4_s_16;
                float c4_s_17 = 0.0f;
                #pragma unroll
                for (int m_35 = 0; m_35 < 4; m_35++) {
                    float _dot_85;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_85) : "r"(gw[4 + m_35]), "r"(vw[4 + m_35]), "f"(c4_s_17));
                    c4_s_17 = _dot_85;
                }
                float dc_c_9 = c4_s_17;
                float _add_86;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_86) : "f"(dc_s_7), "f"(dc_c_9));
                dc_s_7 = _add_86;
                float vd_c_6 = dc_s_7;
                vd_s_5_1 = vd_c_6;
            }
            q[2] = vd_s_5_1;
            float vd_s_6 = 0.0f;
            if (3 < n) {
                unsigned int ra_o_17 = rb + 57344;
                ra_o_17 = ((ra_o_17 < 229376) ? ra_o_17 : ra_o_17 - 229376);
                unsigned int ra_a_17 = th_a_8 + ra_o_17;
                unsigned int vd_at_7 = ra_a_17;
                asm volatile("cp.async.wait_group 12;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(vd_at_7 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(vd_at_7 + 7168));
                float c4_s_18 = 0.0f;
                #pragma unroll
                for (int m_36 = 0; m_36 < 4; m_36++) {
                    float _dot_87;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_87) : "r"(gw[m_36]), "r"(vw[m_36]), "f"(c4_s_18));
                    c4_s_18 = _dot_87;
                }
                float dc_s_8 = c4_s_18;
                float c4_s_19 = 0.0f;
                #pragma unroll
                for (int m_37 = 0; m_37 < 4; m_37++) {
                    float _dot_88;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_88) : "r"(gw[4 + m_37]), "r"(vw[4 + m_37]), "f"(c4_s_19));
                    c4_s_19 = _dot_88;
                }
                float dc_c_10 = c4_s_19;
                float _add_89;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_89) : "f"(dc_s_8), "f"(dc_c_10));
                dc_s_8 = _add_89;
                float vd_c_7 = dc_s_8;
                vd_s_6 = vd_c_7;
            }
            q[3] = vd_s_6;
            int pf_upper_3 = lane & 16;
            float pf_keep_3 = ((pf_upper_3 != 0) ? 0.0f : q[3]);
            float pf_send_3 = ((pf_upper_3 != 0) ? q[3] : 0.0f);
            float _shfl_xor_sync_90 = __shfl_xor_sync(0xFFFFFFFF, pf_send_3, 16);
            q[3] = pf_keep_3 + _shfl_xor_sync_90;
            float vd_s_7 = 0.0f;
            if (4 < n) {
                unsigned int ra_o_18 = rb + 71680;
                ra_o_18 = ((ra_o_18 < 229376) ? ra_o_18 : ra_o_18 - 229376);
                unsigned int ra_a_18 = th_a_8 + ra_o_18;
                unsigned int vd_at_8 = ra_a_18;
                asm volatile("cp.async.wait_group 11;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(vd_at_8 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(vd_at_8 + 7168));
                float c4_s_20 = 0.0f;
                #pragma unroll
                for (int m_38 = 0; m_38 < 4; m_38++) {
                    float _dot_91;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_91) : "r"(gw[m_38]), "r"(vw[m_38]), "f"(c4_s_20));
                    c4_s_20 = _dot_91;
                }
                float dc_s_9 = c4_s_20;
                float c4_s_21 = 0.0f;
                #pragma unroll
                for (int m_39 = 0; m_39 < 4; m_39++) {
                    float _dot_92;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_92) : "r"(gw[4 + m_39]), "r"(vw[4 + m_39]), "f"(c4_s_21));
                    c4_s_21 = _dot_92;
                }
                float dc_c_11 = c4_s_21;
                float _add_93;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_93) : "f"(dc_s_9), "f"(dc_c_11));
                dc_s_9 = _add_93;
                float vd_c_8 = dc_s_9;
                vd_s_7 = vd_c_8;
            }
            int pf_upper_3_1 = lane & 16;
            float pf_keep_3_1 = ((pf_upper_3_1 != 0) ? vd_s_7 : q[0]);
            float pf_send_3_1 = ((pf_upper_3_1 != 0) ? q[0] : vd_s_7);
            float _shfl_xor_sync_94 = __shfl_xor_sync(0xFFFFFFFF, pf_send_3_1, 16);
            q[0] = pf_keep_3_1 + _shfl_xor_sync_94;
            float vd_s_8 = 0.0f;
            if (5 < n) {
                unsigned int ra_o_19 = rb + 86016;
                ra_o_19 = ((ra_o_19 < 229376) ? ra_o_19 : ra_o_19 - 229376);
                unsigned int ra_a_19 = th_a_8 + ra_o_19;
                unsigned int vd_at_9 = ra_a_19;
                asm volatile("cp.async.wait_group 10;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(vd_at_9 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(vd_at_9 + 7168));
                float c4_s_22 = 0.0f;
                #pragma unroll
                for (int m_40 = 0; m_40 < 4; m_40++) {
                    float _dot_95;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_95) : "r"(gw[m_40]), "r"(vw[m_40]), "f"(c4_s_22));
                    c4_s_22 = _dot_95;
                }
                float dc_s_10 = c4_s_22;
                float c4_s_23 = 0.0f;
                #pragma unroll
                for (int m_41 = 0; m_41 < 4; m_41++) {
                    float _dot_96;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_96) : "r"(gw[4 + m_41]), "r"(vw[4 + m_41]), "f"(c4_s_23));
                    c4_s_23 = _dot_96;
                }
                float dc_c_12 = c4_s_23;
                float _add_97;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_97) : "f"(dc_s_10), "f"(dc_c_12));
                dc_s_10 = _add_97;
                float vd_c_9 = dc_s_10;
                vd_s_8 = vd_c_9;
            }
            int pf_upper_4 = lane & 16;
            float pf_keep_4 = ((pf_upper_4 != 0) ? vd_s_8 : q[1]);
            float pf_send_4 = ((pf_upper_4 != 0) ? q[1] : vd_s_8);
            float _shfl_xor_sync_98 = __shfl_xor_sync(0xFFFFFFFF, pf_send_4, 16);
            q[1] = pf_keep_4 + _shfl_xor_sync_98;
            float vd_s_9 = 0.0f;
            if (6 < n) {
                unsigned int ra_o_20 = rb + 100352;
                ra_o_20 = ((ra_o_20 < 229376) ? ra_o_20 : ra_o_20 - 229376);
                unsigned int ra_a_20 = th_a_8 + ra_o_20;
                unsigned int vd_at_10 = ra_a_20;
                asm volatile("cp.async.wait_group 9;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(vd_at_10 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(vd_at_10 + 7168));
                float c4_s_24 = 0.0f;
                #pragma unroll
                for (int m_42 = 0; m_42 < 4; m_42++) {
                    float _dot_99;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_99) : "r"(gw[m_42]), "r"(vw[m_42]), "f"(c4_s_24));
                    c4_s_24 = _dot_99;
                }
                float dc_s_11 = c4_s_24;
                float c4_s_25 = 0.0f;
                #pragma unroll
                for (int m_43 = 0; m_43 < 4; m_43++) {
                    float _dot_100;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_100) : "r"(gw[4 + m_43]), "r"(vw[4 + m_43]), "f"(c4_s_25));
                    c4_s_25 = _dot_100;
                }
                float dc_c_13 = c4_s_25;
                float _add_101;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_101) : "f"(dc_s_11), "f"(dc_c_13));
                dc_s_11 = _add_101;
                float vd_c_10 = dc_s_11;
                vd_s_9 = vd_c_10;
            }
            int pf_upper_5 = lane & 16;
            float pf_keep_5 = ((pf_upper_5 != 0) ? vd_s_9 : q[2]);
            float pf_send_5 = ((pf_upper_5 != 0) ? q[2] : vd_s_9);
            float _shfl_xor_sync_102 = __shfl_xor_sync(0xFFFFFFFF, pf_send_5, 16);
            q[2] = pf_keep_5 + _shfl_xor_sync_102;
            #pragma unroll
            for (int i_10_1 = 0; i_10_1 < 2; i_10_1++) {
                int ps_upper_2 = lane & 8;
                float ps_keep_2 = ((ps_upper_2 != 0) ? q[2 + i_10_1] : q[i_10_1]);
                float ps_send_2 = ((ps_upper_2 != 0) ? q[i_10_1] : q[2 + i_10_1]);
                float _shfl_xor_sync_103 = __shfl_xor_sync(0xFFFFFFFF, ps_send_2, 8);
                q[i_10_1] = ps_keep_2 + _shfl_xor_sync_103;
            }
            #pragma unroll
            for (int i_11_1 = 0; i_11_1 < 1; i_11_1++) {
                int ps_upper_3 = lane & 4;
                float ps_keep_3 = ((ps_upper_3 != 0) ? q[1 + i_11_1] : q[i_11_1]);
                float ps_send_3 = ((ps_upper_3 != 0) ? q[i_11_1] : q[1 + i_11_1]);
                float _shfl_xor_sync_104 = __shfl_xor_sync(0xFFFFFFFF, ps_send_3, 4);
                q[i_11_1] = ps_keep_3 + _shfl_xor_sync_104;
            }
            float ps_own_1 = q[0];
            float _shfl_xor_sync_105 = __shfl_xor_sync(0xFFFFFFFF, ps_own_1, 2);
            ps_own_1 = ps_own_1 + _shfl_xor_sync_105;
            float _shfl_xor_sync_106 = __shfl_xor_sync(0xFFFFFFFF, ps_own_1, 1);
            ps_own_1 = ps_own_1 + _shfl_xor_sync_106;
            float lg_word_1 = ps_own_1;
            int lg_row_1 = xs * 112;
            uint32_t _read_special_reg_107;
            asm volatile("mov.u32 %0, %%laneid;" : "=r"(_read_special_reg_107));
            int la_l_5 = (int)_read_special_reg_107;
            int la_j_5 = ((la_l_5) < (6) ? (la_l_5) : (6));
            int la_a_5 = ((la_l_5 < n) ? 1 : 0);
            uint32_t _read_special_reg_108;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(_read_special_reg_108));
            int lg_w_1 = (int)(_read_special_reg_108 >> 5);
            if ((la_l_5 & 3) == 0) {
                wtab[lg_row_1 + lg_w_1 * 8 + (la_l_5 >> 4) * 4 + (la_l_5 >> 2 & 3)] = lg_word_1;
            }
            __syncthreads();
            alignas(8) float tr_w_1[14];
            #pragma unroll
            for (int wi_1 = 0; wi_1 < 14; wi_1++) {
                tr_w_1[wi_1] = wtab[lg_row_1 + la_j_5 + wi_1 * 8];
            }
            tr_w_1[0] = tr_w_1[0] + tr_w_1[1];
            tr_w_1[2] = tr_w_1[2] + tr_w_1[3];
            tr_w_1[4] = tr_w_1[4] + tr_w_1[5];
            tr_w_1[6] = tr_w_1[6] + tr_w_1[7];
            tr_w_1[8] = tr_w_1[8] + tr_w_1[9];
            tr_w_1[10] = tr_w_1[10] + tr_w_1[11];
            tr_w_1[12] = tr_w_1[12] + tr_w_1[13];
            tr_w_1[0] = tr_w_1[0] + tr_w_1[2];
            tr_w_1[4] = tr_w_1[4] + tr_w_1[6];
            tr_w_1[8] = tr_w_1[8] + tr_w_1[10];
            tr_w_1[0] = tr_w_1[0] + tr_w_1[4];
            tr_w_1[8] = tr_w_1[8] + tr_w_1[12];
            tr_w_1[0] = tr_w_1[0] + tr_w_1[8];
            float lg_dp_1 = tr_w_1[0];
            xs = 1 - xs;
            float lg_p_1 = st[0];
            float lg_r_1 = st[1];
            float _shfl_sync_109 = __shfl_sync(0xFFFFFFFF, lg_dp_1, tr_c_1);
            float lg_q_1 = lg_dp_1 - _shfl_sync_109;
            float lg_pq_1 = ((la_a_5 != 0) ? mul_f32_rn_noftz(lg_p_1, lg_q_1) : 0.0f);
            float lg_S_1 = lg_pq_1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                lg_S_1 += __shfl_xor_sync(0xFFFFFFFF, lg_S_1, offset);
            float lg_ds_1 = lg_p_1 * (lg_q_1 - lg_S_1);
            ga[0] = lg_p_1;
            ga[1] = lg_ds_1 * lg_r_1;
            float _fdiv_110 = __fdiv_rn(lg_ds_1 * st[2] * (lg_r_1 * lg_r_1 * lg_r_1), 7168.0f);
            ga[2] = _fdiv_110;
            #pragma unroll
            for (int m_44 = 0; m_44 < 4; m_44++) {
                float2 up_g_2 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_44]));
                gf[2 * m_44] = up_g_2.x;
                gf[2 * m_44 + 1] = up_g_2.y;
            }
            #pragma unroll
            for (int m_45 = 0; m_45 < 4; m_45++) {
                float2 up_g_3 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_45]));
                gf[8 + 2 * m_45] = up_g_3.x;
                gf[8 + 2 * m_45 + 1] = up_g_3.y;
            }
            #pragma unroll
            for (int i_14 = 0; i_14 < 16; i_14++) {
                tk_w[i_14] = 0.0f;
            }
            uint32_t th_t_8_1;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_8_1));
            unsigned int th_a_8_1 = stage_addr + 16 * th_t_8_1;
            int th_c_8_1 = (int)th_t_8_1 * 8;
            unsigned int ra_o_21 = rb + 14336;
            ra_o_21 = ((ra_o_21 < 229376) ? ra_o_21 : ra_o_21 - 229376);
            unsigned int ra_a_21 = th_a_8_1 + ra_o_21;
            unsigned int tr_at_7 = ra_a_21;
            if (0 < n) {
                float _shfl_sync_111 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
                pj4[0] = _shfl_sync_111;
                float _shfl_sync_112 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
                pj4[1] = _shfl_sync_112;
                float _shfl_sync_114 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
                float _neg_113;
                asm("neg.f32 %0, %1;" : "=f"(_neg_113) : "f"(_shfl_sync_114));
                pj4[2] = _neg_113;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_7 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_7 + 7168));
                float2 ds_p2_13 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_13 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_13 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_13[8];
                #pragma unroll
                for (int m_46 = 0; m_46 < 4; m_46++) {
                    float2 ds_v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_46]));
                    float2 ds_g_14 = make_float2(gf[2 * m_46], gf[2 * m_46 + 1]);
                    float2 ds_wv_14 = make_float2(wf[2 * m_46], wf[2 * m_46 + 1]);
                    float2 ds_o_14 = fma_f32x2_rn_noftz(ds_b2_13, ds_v_14, fma_f32x2_rn_noftz(ds_p2_13, ds_g_14, mul_f32x2_noftz(ds_a2_13, ds_wv_14)));
                    float2 ds_t_14 = fma_f32x2_rn_noftz(ds_a2_13, ds_v_14, make_float2(tk_w[2 * m_46], tk_w[2 * m_46 + 1]));
                    ds_dv_13[2 * m_46] = ds_o_14.x;
                    tk_w[2 * m_46] = ds_t_14.x;
                    ds_dv_13[2 * m_46 + 1] = ds_o_14.y;
                    tk_w[2 * m_46 + 1] = ds_t_14.y;
                }
                alignas(8) unsigned int ss_packed_13[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_13[_lp*2 + 0], ds_dv_13[_lp*2+1 + 0]));
                    ss_packed_13[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv0 + ((long long)t_1 * 7168ll + (long long)th_c_8_1))[0] = reinterpret_cast<int4*>(ss_packed_13)[0];
                float2 ds_p2_13_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_13_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_13_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_13_1[8];
                #pragma unroll
                for (int m_47 = 0; m_47 < 4; m_47++) {
                    float2 ds_v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_47]));
                    float2 ds_g_15 = make_float2(gf[8 + 2 * m_47], gf[8 + 2 * m_47 + 1]);
                    float2 ds_wv_15 = make_float2(wf[8 + 2 * m_47], wf[8 + 2 * m_47 + 1]);
                    float2 ds_o_15 = fma_f32x2_rn_noftz(ds_b2_13_1, ds_v_15, fma_f32x2_rn_noftz(ds_p2_13_1, ds_g_15, mul_f32x2_noftz(ds_a2_13_1, ds_wv_15)));
                    float2 ds_t_15 = fma_f32x2_rn_noftz(ds_a2_13_1, ds_v_15, make_float2(tk_w[8 + 2 * m_47], tk_w[8 + 2 * m_47 + 1]));
                    ds_dv_13_1[2 * m_47] = ds_o_15.x;
                    tk_w[8 + 2 * m_47] = ds_t_15.x;
                    ds_dv_13_1[2 * m_47 + 1] = ds_o_15.y;
                    tk_w[8 + 2 * m_47 + 1] = ds_t_15.y;
                }
                alignas(8) unsigned int ss_packed_13_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_13_1[_lp*2 + 0], ds_dv_13_1[_lp*2+1 + 0]));
                    ss_packed_13_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv0 + ((long long)t_1 * 7168ll + (long long)(th_c_8_1 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_13_1)[0];
            }
            int ip_tok_49 = t_1 + 2 * step;
            if (0 < n) {
                if (ip_tok_49 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_7 + 0), "l"(v0 + ((long long)ip_tok_49 * 7168ll + (long long)th_c_8_1)));
                }
            }
            int ip_tok_50 = t_1 + 2 * step;
            if (0 < n) {
                if (ip_tok_50 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_7 + 7168), "l"(v0 + ((long long)ip_tok_50 * 7168ll + (long long)(th_c_8_1 + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_9;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_9));
            unsigned int th_a_9 = stage_addr + 16 * th_t_9;
            int th_c_9 = (int)th_t_9 * 8;
            unsigned int ra_o_22 = rb + 28672;
            ra_o_22 = ((ra_o_22 < 229376) ? ra_o_22 : ra_o_22 - 229376);
            unsigned int ra_a_22 = th_a_9 + ra_o_22;
            unsigned int tr_at_8 = ra_a_22;
            if (1 < n) {
                float _shfl_sync_115 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
                pj4[0] = _shfl_sync_115;
                float _shfl_sync_116 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
                pj4[1] = _shfl_sync_116;
                float _shfl_sync_118 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
                float _neg_117;
                asm("neg.f32 %0, %1;" : "=f"(_neg_117) : "f"(_shfl_sync_118));
                pj4[2] = _neg_117;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_8 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_8 + 7168));
                float2 ds_p2_14 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_14 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_14 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_14[8];
                #pragma unroll
                for (int m_48 = 0; m_48 < 4; m_48++) {
                    float2 ds_v_16 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_48]));
                    float2 ds_g_16 = make_float2(gf[2 * m_48], gf[2 * m_48 + 1]);
                    float2 ds_wv_16 = make_float2(wf[2 * m_48], wf[2 * m_48 + 1]);
                    float2 ds_o_16 = fma_f32x2_rn_noftz(ds_b2_14, ds_v_16, fma_f32x2_rn_noftz(ds_p2_14, ds_g_16, mul_f32x2_noftz(ds_a2_14, ds_wv_16)));
                    float2 ds_t_16 = fma_f32x2_rn_noftz(ds_a2_14, ds_v_16, make_float2(tk_w[2 * m_48], tk_w[2 * m_48 + 1]));
                    ds_dv_14[2 * m_48] = ds_o_16.x;
                    tk_w[2 * m_48] = ds_t_16.x;
                    ds_dv_14[2 * m_48 + 1] = ds_o_16.y;
                    tk_w[2 * m_48 + 1] = ds_t_16.y;
                }
                alignas(8) unsigned int ss_packed_14[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_14[_lp*2 + 0], ds_dv_14[_lp*2+1 + 0]));
                    ss_packed_14[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv1 + ((long long)t_1 * 7168ll + (long long)th_c_9))[0] = reinterpret_cast<int4*>(ss_packed_14)[0];
                float2 ds_p2_14_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_14_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_14_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_14_1[8];
                #pragma unroll
                for (int m_49 = 0; m_49 < 4; m_49++) {
                    float2 ds_v_17 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_49]));
                    float2 ds_g_17 = make_float2(gf[8 + 2 * m_49], gf[8 + 2 * m_49 + 1]);
                    float2 ds_wv_17 = make_float2(wf[8 + 2 * m_49], wf[8 + 2 * m_49 + 1]);
                    float2 ds_o_17 = fma_f32x2_rn_noftz(ds_b2_14_1, ds_v_17, fma_f32x2_rn_noftz(ds_p2_14_1, ds_g_17, mul_f32x2_noftz(ds_a2_14_1, ds_wv_17)));
                    float2 ds_t_17 = fma_f32x2_rn_noftz(ds_a2_14_1, ds_v_17, make_float2(tk_w[8 + 2 * m_49], tk_w[8 + 2 * m_49 + 1]));
                    ds_dv_14_1[2 * m_49] = ds_o_17.x;
                    tk_w[8 + 2 * m_49] = ds_t_17.x;
                    ds_dv_14_1[2 * m_49 + 1] = ds_o_17.y;
                    tk_w[8 + 2 * m_49 + 1] = ds_t_17.y;
                }
                alignas(8) unsigned int ss_packed_14_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_14_1[_lp*2 + 0], ds_dv_14_1[_lp*2+1 + 0]));
                    ss_packed_14_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv1 + ((long long)t_1 * 7168ll + (long long)(th_c_9 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_14_1)[0];
            }
            int ip_tok_51 = t_1 + 2 * step;
            if (1 < n) {
                if (ip_tok_51 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_8 + 0), "l"(v1 + ((long long)ip_tok_51 * 7168ll + (long long)th_c_9)));
                }
            }
            int ip_tok_52 = t_1 + 2 * step;
            if (1 < n) {
                if (ip_tok_52 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_8 + 7168), "l"(v1 + ((long long)ip_tok_52 * 7168ll + (long long)(th_c_9 + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_10;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_10));
            unsigned int th_a_10 = stage_addr + 16 * th_t_10;
            int th_c_10 = (int)th_t_10 * 8;
            unsigned int ra_o_23 = rb + 43008;
            ra_o_23 = ((ra_o_23 < 229376) ? ra_o_23 : ra_o_23 - 229376);
            unsigned int ra_a_23 = th_a_10 + ra_o_23;
            unsigned int tr_at_9 = ra_a_23;
            if (2 < n) {
                float _shfl_sync_119 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
                pj4[0] = _shfl_sync_119;
                float _shfl_sync_120 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
                pj4[1] = _shfl_sync_120;
                float _shfl_sync_122 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
                float _neg_121;
                asm("neg.f32 %0, %1;" : "=f"(_neg_121) : "f"(_shfl_sync_122));
                pj4[2] = _neg_121;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_9 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_9 + 7168));
                float2 ds_p2_15 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_15 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_15 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_15[8];
                #pragma unroll
                for (int m_50 = 0; m_50 < 4; m_50++) {
                    float2 ds_v_18 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_50]));
                    float2 ds_g_18 = make_float2(gf[2 * m_50], gf[2 * m_50 + 1]);
                    float2 ds_wv_18 = make_float2(wf[2 * m_50], wf[2 * m_50 + 1]);
                    float2 ds_o_18 = fma_f32x2_rn_noftz(ds_b2_15, ds_v_18, fma_f32x2_rn_noftz(ds_p2_15, ds_g_18, mul_f32x2_noftz(ds_a2_15, ds_wv_18)));
                    float2 ds_t_18 = fma_f32x2_rn_noftz(ds_a2_15, ds_v_18, make_float2(tk_w[2 * m_50], tk_w[2 * m_50 + 1]));
                    ds_dv_15[2 * m_50] = ds_o_18.x;
                    tk_w[2 * m_50] = ds_t_18.x;
                    ds_dv_15[2 * m_50 + 1] = ds_o_18.y;
                    tk_w[2 * m_50 + 1] = ds_t_18.y;
                }
                alignas(8) unsigned int ss_packed_15[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_15[_lp*2 + 0], ds_dv_15[_lp*2+1 + 0]));
                    ss_packed_15[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv2 + ((long long)t_1 * 7168ll + (long long)th_c_10))[0] = reinterpret_cast<int4*>(ss_packed_15)[0];
                float2 ds_p2_15_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_15_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_15_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_15_1[8];
                #pragma unroll
                for (int m_51 = 0; m_51 < 4; m_51++) {
                    float2 ds_v_19 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_51]));
                    float2 ds_g_19 = make_float2(gf[8 + 2 * m_51], gf[8 + 2 * m_51 + 1]);
                    float2 ds_wv_19 = make_float2(wf[8 + 2 * m_51], wf[8 + 2 * m_51 + 1]);
                    float2 ds_o_19 = fma_f32x2_rn_noftz(ds_b2_15_1, ds_v_19, fma_f32x2_rn_noftz(ds_p2_15_1, ds_g_19, mul_f32x2_noftz(ds_a2_15_1, ds_wv_19)));
                    float2 ds_t_19 = fma_f32x2_rn_noftz(ds_a2_15_1, ds_v_19, make_float2(tk_w[8 + 2 * m_51], tk_w[8 + 2 * m_51 + 1]));
                    ds_dv_15_1[2 * m_51] = ds_o_19.x;
                    tk_w[8 + 2 * m_51] = ds_t_19.x;
                    ds_dv_15_1[2 * m_51 + 1] = ds_o_19.y;
                    tk_w[8 + 2 * m_51 + 1] = ds_t_19.y;
                }
                alignas(8) unsigned int ss_packed_15_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_15_1[_lp*2 + 0], ds_dv_15_1[_lp*2+1 + 0]));
                    ss_packed_15_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv2 + ((long long)t_1 * 7168ll + (long long)(th_c_10 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_15_1)[0];
            }
            int ip_tok_53 = t_1 + 2 * step;
            if (2 < n) {
                if (ip_tok_53 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_9 + 0), "l"(v2 + ((long long)ip_tok_53 * 7168ll + (long long)th_c_10)));
                }
            }
            int ip_tok_54 = t_1 + 2 * step;
            if (2 < n) {
                if (ip_tok_54 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_9 + 7168), "l"(v2 + ((long long)ip_tok_54 * 7168ll + (long long)(th_c_10 + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_11;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_11));
            unsigned int th_a_11 = stage_addr + 16 * th_t_11;
            int th_c_11 = (int)th_t_11 * 8;
            unsigned int ra_o_24 = rb + 57344;
            ra_o_24 = ((ra_o_24 < 229376) ? ra_o_24 : ra_o_24 - 229376);
            unsigned int ra_a_24 = th_a_11 + ra_o_24;
            unsigned int tr_at_10 = ra_a_24;
            if (3 < n) {
                float _shfl_sync_123 = __shfl_sync(0xFFFFFFFF, ga[0], 3);
                pj4[0] = _shfl_sync_123;
                float _shfl_sync_124 = __shfl_sync(0xFFFFFFFF, ga[1], 3);
                pj4[1] = _shfl_sync_124;
                float _shfl_sync_126 = __shfl_sync(0xFFFFFFFF, ga[2], 3);
                float _neg_125;
                asm("neg.f32 %0, %1;" : "=f"(_neg_125) : "f"(_shfl_sync_126));
                pj4[2] = _neg_125;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_10 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_10 + 7168));
                float2 ds_p2_16 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_16 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_16 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_16[8];
                #pragma unroll
                for (int m_52 = 0; m_52 < 4; m_52++) {
                    float2 ds_v_20 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_52]));
                    float2 ds_g_20 = make_float2(gf[2 * m_52], gf[2 * m_52 + 1]);
                    float2 ds_wv_20 = make_float2(wf[2 * m_52], wf[2 * m_52 + 1]);
                    float2 ds_o_20 = fma_f32x2_rn_noftz(ds_b2_16, ds_v_20, fma_f32x2_rn_noftz(ds_p2_16, ds_g_20, mul_f32x2_noftz(ds_a2_16, ds_wv_20)));
                    float2 ds_t_20 = fma_f32x2_rn_noftz(ds_a2_16, ds_v_20, make_float2(tk_w[2 * m_52], tk_w[2 * m_52 + 1]));
                    ds_dv_16[2 * m_52] = ds_o_20.x;
                    tk_w[2 * m_52] = ds_t_20.x;
                    ds_dv_16[2 * m_52 + 1] = ds_o_20.y;
                    tk_w[2 * m_52 + 1] = ds_t_20.y;
                }
                alignas(8) unsigned int ss_packed_16[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_16[_lp*2 + 0], ds_dv_16[_lp*2+1 + 0]));
                    ss_packed_16[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv3 + ((long long)t_1 * 7168ll + (long long)th_c_11))[0] = reinterpret_cast<int4*>(ss_packed_16)[0];
                float2 ds_p2_16_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_16_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_16_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_16_1[8];
                #pragma unroll
                for (int m_53 = 0; m_53 < 4; m_53++) {
                    float2 ds_v_21 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_53]));
                    float2 ds_g_21 = make_float2(gf[8 + 2 * m_53], gf[8 + 2 * m_53 + 1]);
                    float2 ds_wv_21 = make_float2(wf[8 + 2 * m_53], wf[8 + 2 * m_53 + 1]);
                    float2 ds_o_21 = fma_f32x2_rn_noftz(ds_b2_16_1, ds_v_21, fma_f32x2_rn_noftz(ds_p2_16_1, ds_g_21, mul_f32x2_noftz(ds_a2_16_1, ds_wv_21)));
                    float2 ds_t_21 = fma_f32x2_rn_noftz(ds_a2_16_1, ds_v_21, make_float2(tk_w[8 + 2 * m_53], tk_w[8 + 2 * m_53 + 1]));
                    ds_dv_16_1[2 * m_53] = ds_o_21.x;
                    tk_w[8 + 2 * m_53] = ds_t_21.x;
                    ds_dv_16_1[2 * m_53 + 1] = ds_o_21.y;
                    tk_w[8 + 2 * m_53 + 1] = ds_t_21.y;
                }
                alignas(8) unsigned int ss_packed_16_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_16_1[_lp*2 + 0], ds_dv_16_1[_lp*2+1 + 0]));
                    ss_packed_16_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv3 + ((long long)t_1 * 7168ll + (long long)(th_c_11 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_16_1)[0];
            }
            int ip_tok_55 = t_1 + 2 * step;
            if (3 < n) {
                if (ip_tok_55 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_10 + 0), "l"(v3 + ((long long)ip_tok_55 * 7168ll + (long long)th_c_11)));
                }
            }
            int ip_tok_56 = t_1 + 2 * step;
            if (3 < n) {
                if (ip_tok_56 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_10 + 7168), "l"(v3 + ((long long)ip_tok_56 * 7168ll + (long long)(th_c_11 + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_12;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_12));
            unsigned int th_a_12 = stage_addr + 16 * th_t_12;
            int th_c_12 = (int)th_t_12 * 8;
            unsigned int ra_o_25 = rb + 71680;
            ra_o_25 = ((ra_o_25 < 229376) ? ra_o_25 : ra_o_25 - 229376);
            unsigned int ra_a_25 = th_a_12 + ra_o_25;
            unsigned int tr_at_11 = ra_a_25;
            if (4 < n) {
                float _shfl_sync_127 = __shfl_sync(0xFFFFFFFF, ga[0], 4);
                pj4[0] = _shfl_sync_127;
                float _shfl_sync_128 = __shfl_sync(0xFFFFFFFF, ga[1], 4);
                pj4[1] = _shfl_sync_128;
                float _shfl_sync_130 = __shfl_sync(0xFFFFFFFF, ga[2], 4);
                float _neg_129;
                asm("neg.f32 %0, %1;" : "=f"(_neg_129) : "f"(_shfl_sync_130));
                pj4[2] = _neg_129;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_11 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_11 + 7168));
                float2 ds_p2_17 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_17 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_17 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_17[8];
                #pragma unroll
                for (int m_54 = 0; m_54 < 4; m_54++) {
                    float2 ds_v_22 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_54]));
                    float2 ds_g_22 = make_float2(gf[2 * m_54], gf[2 * m_54 + 1]);
                    float2 ds_wv_22 = make_float2(wf[2 * m_54], wf[2 * m_54 + 1]);
                    float2 ds_o_22 = fma_f32x2_rn_noftz(ds_b2_17, ds_v_22, fma_f32x2_rn_noftz(ds_p2_17, ds_g_22, mul_f32x2_noftz(ds_a2_17, ds_wv_22)));
                    float2 ds_t_22 = fma_f32x2_rn_noftz(ds_a2_17, ds_v_22, make_float2(tk_w[2 * m_54], tk_w[2 * m_54 + 1]));
                    ds_dv_17[2 * m_54] = ds_o_22.x;
                    tk_w[2 * m_54] = ds_t_22.x;
                    ds_dv_17[2 * m_54 + 1] = ds_o_22.y;
                    tk_w[2 * m_54 + 1] = ds_t_22.y;
                }
                alignas(8) unsigned int ss_packed_17[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_17[_lp*2 + 0], ds_dv_17[_lp*2+1 + 0]));
                    ss_packed_17[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv4 + ((long long)t_1 * 7168ll + (long long)th_c_12))[0] = reinterpret_cast<int4*>(ss_packed_17)[0];
                float2 ds_p2_17_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_17_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_17_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_17_1[8];
                #pragma unroll
                for (int m_55 = 0; m_55 < 4; m_55++) {
                    float2 ds_v_23 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_55]));
                    float2 ds_g_23 = make_float2(gf[8 + 2 * m_55], gf[8 + 2 * m_55 + 1]);
                    float2 ds_wv_23 = make_float2(wf[8 + 2 * m_55], wf[8 + 2 * m_55 + 1]);
                    float2 ds_o_23 = fma_f32x2_rn_noftz(ds_b2_17_1, ds_v_23, fma_f32x2_rn_noftz(ds_p2_17_1, ds_g_23, mul_f32x2_noftz(ds_a2_17_1, ds_wv_23)));
                    float2 ds_t_23 = fma_f32x2_rn_noftz(ds_a2_17_1, ds_v_23, make_float2(tk_w[8 + 2 * m_55], tk_w[8 + 2 * m_55 + 1]));
                    ds_dv_17_1[2 * m_55] = ds_o_23.x;
                    tk_w[8 + 2 * m_55] = ds_t_23.x;
                    ds_dv_17_1[2 * m_55 + 1] = ds_o_23.y;
                    tk_w[8 + 2 * m_55 + 1] = ds_t_23.y;
                }
                alignas(8) unsigned int ss_packed_17_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_17_1[_lp*2 + 0], ds_dv_17_1[_lp*2+1 + 0]));
                    ss_packed_17_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv4 + ((long long)t_1 * 7168ll + (long long)(th_c_12 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_17_1)[0];
            }
            int ip_tok_57 = t_1 + 2 * step;
            if (4 < n) {
                if (ip_tok_57 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_11 + 0), "l"(v4 + ((long long)ip_tok_57 * 7168ll + (long long)th_c_12)));
                }
            }
            int ip_tok_58 = t_1 + 2 * step;
            if (4 < n) {
                if (ip_tok_58 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_11 + 7168), "l"(v4 + ((long long)ip_tok_58 * 7168ll + (long long)(th_c_12 + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_13;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_13));
            unsigned int th_a_13 = stage_addr + 16 * th_t_13;
            int th_c_13 = (int)th_t_13 * 8;
            unsigned int ra_o_26 = rb + 86016;
            ra_o_26 = ((ra_o_26 < 229376) ? ra_o_26 : ra_o_26 - 229376);
            unsigned int ra_a_26 = th_a_13 + ra_o_26;
            unsigned int tr_at_12 = ra_a_26;
            if (5 < n) {
                float _shfl_sync_131 = __shfl_sync(0xFFFFFFFF, ga[0], 5);
                pj4[0] = _shfl_sync_131;
                float _shfl_sync_132 = __shfl_sync(0xFFFFFFFF, ga[1], 5);
                pj4[1] = _shfl_sync_132;
                float _shfl_sync_134 = __shfl_sync(0xFFFFFFFF, ga[2], 5);
                float _neg_133;
                asm("neg.f32 %0, %1;" : "=f"(_neg_133) : "f"(_shfl_sync_134));
                pj4[2] = _neg_133;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_12 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_12 + 7168));
                float2 ds_p2_18 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_18 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_18 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_18[8];
                #pragma unroll
                for (int m_56 = 0; m_56 < 4; m_56++) {
                    float2 ds_v_24 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_56]));
                    float2 ds_g_24 = make_float2(gf[2 * m_56], gf[2 * m_56 + 1]);
                    float2 ds_wv_24 = make_float2(wf[2 * m_56], wf[2 * m_56 + 1]);
                    float2 ds_o_24 = fma_f32x2_rn_noftz(ds_b2_18, ds_v_24, fma_f32x2_rn_noftz(ds_p2_18, ds_g_24, mul_f32x2_noftz(ds_a2_18, ds_wv_24)));
                    float2 ds_t_24 = fma_f32x2_rn_noftz(ds_a2_18, ds_v_24, make_float2(tk_w[2 * m_56], tk_w[2 * m_56 + 1]));
                    ds_dv_18[2 * m_56] = ds_o_24.x;
                    tk_w[2 * m_56] = ds_t_24.x;
                    ds_dv_18[2 * m_56 + 1] = ds_o_24.y;
                    tk_w[2 * m_56 + 1] = ds_t_24.y;
                }
                alignas(8) unsigned int ss_packed_18[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_18[_lp*2 + 0], ds_dv_18[_lp*2+1 + 0]));
                    ss_packed_18[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv5 + ((long long)t_1 * 7168ll + (long long)th_c_13))[0] = reinterpret_cast<int4*>(ss_packed_18)[0];
                float2 ds_p2_18_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_18_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_18_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_18_1[8];
                #pragma unroll
                for (int m_57 = 0; m_57 < 4; m_57++) {
                    float2 ds_v_25 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_57]));
                    float2 ds_g_25 = make_float2(gf[8 + 2 * m_57], gf[8 + 2 * m_57 + 1]);
                    float2 ds_wv_25 = make_float2(wf[8 + 2 * m_57], wf[8 + 2 * m_57 + 1]);
                    float2 ds_o_25 = fma_f32x2_rn_noftz(ds_b2_18_1, ds_v_25, fma_f32x2_rn_noftz(ds_p2_18_1, ds_g_25, mul_f32x2_noftz(ds_a2_18_1, ds_wv_25)));
                    float2 ds_t_25 = fma_f32x2_rn_noftz(ds_a2_18_1, ds_v_25, make_float2(tk_w[8 + 2 * m_57], tk_w[8 + 2 * m_57 + 1]));
                    ds_dv_18_1[2 * m_57] = ds_o_25.x;
                    tk_w[8 + 2 * m_57] = ds_t_25.x;
                    ds_dv_18_1[2 * m_57 + 1] = ds_o_25.y;
                    tk_w[8 + 2 * m_57 + 1] = ds_t_25.y;
                }
                alignas(8) unsigned int ss_packed_18_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_18_1[_lp*2 + 0], ds_dv_18_1[_lp*2+1 + 0]));
                    ss_packed_18_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv5 + ((long long)t_1 * 7168ll + (long long)(th_c_13 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_18_1)[0];
            }
            int ip_tok_59 = t_1 + 2 * step;
            if (5 < n) {
                if (ip_tok_59 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_12 + 0), "l"(v5 + ((long long)ip_tok_59 * 7168ll + (long long)th_c_13)));
                }
            }
            int ip_tok_60 = t_1 + 2 * step;
            if (5 < n) {
                if (ip_tok_60 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_12 + 7168), "l"(v5 + ((long long)ip_tok_60 * 7168ll + (long long)(th_c_13 + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            uint32_t th_t_14;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_14));
            unsigned int th_a_14 = stage_addr + 16 * th_t_14;
            int th_c_14 = (int)th_t_14 * 8;
            unsigned int ra_o_27 = rb + 100352;
            ra_o_27 = ((ra_o_27 < 229376) ? ra_o_27 : ra_o_27 - 229376);
            unsigned int ra_a_27 = th_a_14 + ra_o_27;
            unsigned int tr_at_13 = ra_a_27;
            if (6 < n) {
                float _shfl_sync_135 = __shfl_sync(0xFFFFFFFF, ga[0], 6);
                pj4[0] = _shfl_sync_135;
                float _shfl_sync_136 = __shfl_sync(0xFFFFFFFF, ga[1], 6);
                pj4[1] = _shfl_sync_136;
                float _shfl_sync_138 = __shfl_sync(0xFFFFFFFF, ga[2], 6);
                float _neg_137;
                asm("neg.f32 %0, %1;" : "=f"(_neg_137) : "f"(_shfl_sync_138));
                pj4[2] = _neg_137;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_13 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_13 + 7168));
                float2 ds_p2_19 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_19 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_19 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_19[8];
                #pragma unroll
                for (int m_58 = 0; m_58 < 4; m_58++) {
                    float2 ds_v_26 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_58]));
                    float2 ds_g_26 = make_float2(gf[2 * m_58], gf[2 * m_58 + 1]);
                    float2 ds_wv_26 = make_float2(wf[2 * m_58], wf[2 * m_58 + 1]);
                    float2 ds_o_26 = fma_f32x2_rn_noftz(ds_b2_19, ds_v_26, fma_f32x2_rn_noftz(ds_p2_19, ds_g_26, mul_f32x2_noftz(ds_a2_19, ds_wv_26)));
                    float2 ds_t_26 = fma_f32x2_rn_noftz(ds_a2_19, ds_v_26, make_float2(tk_w[2 * m_58], tk_w[2 * m_58 + 1]));
                    ds_dv_19[2 * m_58] = ds_o_26.x;
                    tk_w[2 * m_58] = ds_t_26.x;
                    ds_dv_19[2 * m_58 + 1] = ds_o_26.y;
                    tk_w[2 * m_58 + 1] = ds_t_26.y;
                }
                alignas(8) unsigned int ss_packed_19[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_19[_lp*2 + 0], ds_dv_19[_lp*2+1 + 0]));
                    ss_packed_19[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv6 + ((long long)t_1 * 7168ll + (long long)th_c_14))[0] = reinterpret_cast<int4*>(ss_packed_19)[0];
                float2 ds_p2_19_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_19_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_19_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_19_1[8];
                #pragma unroll
                for (int m_59 = 0; m_59 < 4; m_59++) {
                    float2 ds_v_27 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_59]));
                    float2 ds_g_27 = make_float2(gf[8 + 2 * m_59], gf[8 + 2 * m_59 + 1]);
                    float2 ds_wv_27 = make_float2(wf[8 + 2 * m_59], wf[8 + 2 * m_59 + 1]);
                    float2 ds_o_27 = fma_f32x2_rn_noftz(ds_b2_19_1, ds_v_27, fma_f32x2_rn_noftz(ds_p2_19_1, ds_g_27, mul_f32x2_noftz(ds_a2_19_1, ds_wv_27)));
                    float2 ds_t_27 = fma_f32x2_rn_noftz(ds_a2_19_1, ds_v_27, make_float2(tk_w[8 + 2 * m_59], tk_w[8 + 2 * m_59 + 1]));
                    ds_dv_19_1[2 * m_59] = ds_o_27.x;
                    tk_w[8 + 2 * m_59] = ds_t_27.x;
                    ds_dv_19_1[2 * m_59 + 1] = ds_o_27.y;
                    tk_w[8 + 2 * m_59 + 1] = ds_t_27.y;
                }
                alignas(8) unsigned int ss_packed_19_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_19_1[_lp*2 + 0], ds_dv_19_1[_lp*2+1 + 0]));
                    ss_packed_19_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv6 + ((long long)t_1 * 7168ll + (long long)(th_c_14 + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_19_1)[0];
            }
            int ip_tok_61 = t_1 + 2 * step;
            if (6 < n) {
                if (ip_tok_61 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_13 + 0), "l"(v6 + ((long long)ip_tok_61 * 7168ll + (long long)th_c_14)));
                }
            }
            int ip_tok_62 = t_1 + 2 * step;
            if (6 < n) {
                if (ip_tok_62 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_13 + 7168), "l"(v6 + ((long long)ip_tok_62 * 7168ll + (long long)(th_c_14 + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            #pragma unroll
            for (int i_15 = 0; i_15 < 16; i_15++) {
                float _add_139;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_139) : "f"(blk[i_15]), "f"(tk_w[i_15]));
                blk[i_15] = _add_139;
            }
            nblk = nblk + 1;
            if (nblk % 64 == 0) {
                uint32_t th_t_15;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_15));
                unsigned int th_a_15 = stage_addr + 16 * th_t_15;
                int th_c_15 = (int)th_t_15 * 8;
                if (nblk > 64) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)th_c_15) + 0);
                        f4[0 + 0] = _v4.x;
                        f4[0 + 1] = _v4.y;
                        f4[0 + 2] = _v4.z;
                        f4[0 + 3] = _v4.w;
                    }
                    #pragma unroll
                    for (int i_12_1 = 0; i_12_1 < 4; i_12_1++) {
                        float _add_141;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_141) : "f"(f4[i_12_1]), "f"(blk[i_12_1]));
                        f4[i_12_1] = _add_141;
                    }
                } else {
                    #pragma unroll
                    for (int i_13_1 = 0; i_13_1 < 4; i_13_1++) {
                        f4[i_13_1] = blk[i_13_1];
                    }
                }
                {
                    float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                    *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)th_c_15)) + 0) = _v4;
                }
                if (nblk > 64) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(th_c_15 + 4)) + 0);
                        f4[0 + 0] = _v4.x;
                        f4[0 + 1] = _v4.y;
                        f4[0 + 2] = _v4.z;
                        f4[0 + 3] = _v4.w;
                    }
                    #pragma unroll
                    for (int i_14_1 = 0; i_14_1 < 4; i_14_1++) {
                        float _add_143;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_143) : "f"(f4[i_14_1]), "f"(blk[4 + i_14_1]));
                        f4[i_14_1] = _add_143;
                    }
                } else {
                    #pragma unroll
                    for (int i_15_1 = 0; i_15_1 < 4; i_15_1++) {
                        f4[i_15_1] = blk[4 + i_15_1];
                    }
                }
                {
                    float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                    *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(th_c_15 + 4))) + 0) = _v4;
                }
                if (nblk > 64) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(th_c_15 + 3584)) + 0);
                        f4[0 + 0] = _v4.x;
                        f4[0 + 1] = _v4.y;
                        f4[0 + 2] = _v4.z;
                        f4[0 + 3] = _v4.w;
                    }
                    #pragma unroll
                    for (int i_16 = 0; i_16 < 4; i_16++) {
                        float _add_145;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_145) : "f"(f4[i_16]), "f"(blk[8 + i_16]));
                        f4[i_16] = _add_145;
                    }
                } else {
                    #pragma unroll
                    for (int i_17 = 0; i_17 < 4; i_17++) {
                        f4[i_17] = blk[8 + i_17];
                    }
                }
                {
                    float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                    *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(th_c_15 + 3584))) + 0) = _v4;
                }
                if (nblk > 64) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(th_c_15 + 3584 + 4)) + 0);
                        f4[0 + 0] = _v4.x;
                        f4[0 + 1] = _v4.y;
                        f4[0 + 2] = _v4.z;
                        f4[0 + 3] = _v4.w;
                    }
                    #pragma unroll
                    for (int i_18 = 0; i_18 < 4; i_18++) {
                        float _add_147;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_147) : "f"(f4[i_18]), "f"(blk[12 + i_18]));
                        f4[i_18] = _add_147;
                    }
                } else {
                    #pragma unroll
                    for (int i_19 = 0; i_19 < 4; i_19++) {
                        f4[i_19] = blk[12 + i_19];
                    }
                }
                {
                    float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                    *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(th_c_15 + 3584 + 4))) + 0) = _v4;
                }
                #pragma unroll
                for (int i_20 = 0; i_20 < 16; i_20++) {
                    blk[i_20] = 0.0f;
                }
            }
            #pragma unroll
            for (int i_21 = 0; i_21 < 3; i_21++) {
                st[i_21] = sn[i_21];
            }
            rb = rb + 114688;
            rb = ((rb < 229376) ? rb : rb - 229376);
        }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    uint32_t th_t_16;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(th_t_16));
    unsigned int th_a_16 = stage_addr + 16 * th_t_16;
    int th_c_16 = (int)th_t_16 * 8;
    if (nblk > 63) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)th_c_16) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_20_1 = 0; i_20_1 < 4; i_20_1++) {
            float _add_149;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_149) : "f"(f4[i_20_1]), "f"(blk[i_20_1]));
            f4[i_20_1] = _add_149;
        }
    } else {
        #pragma unroll
        for (int i_21_1 = 0; i_21_1 < 4; i_21_1++) {
            f4[i_21_1] = blk[i_21_1];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)th_c_16)) + 0) = _v4;
    }
    if (nblk > 63) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(th_c_16 + 4)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_22 = 0; i_22 < 4; i_22++) {
            float _add_151;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_151) : "f"(f4[i_22]), "f"(blk[4 + i_22]));
            f4[i_22] = _add_151;
        }
    } else {
        #pragma unroll
        for (int i_23 = 0; i_23 < 4; i_23++) {
            f4[i_23] = blk[4 + i_23];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(th_c_16 + 4))) + 0) = _v4;
    }
    if (nblk > 63) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(th_c_16 + 3584)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_24 = 0; i_24 < 4; i_24++) {
            float _add_153;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_153) : "f"(f4[i_24]), "f"(blk[8 + i_24]));
            f4[i_24] = _add_153;
        }
    } else {
        #pragma unroll
        for (int i_25 = 0; i_25 < 4; i_25++) {
            f4[i_25] = blk[8 + i_25];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(th_c_16 + 3584))) + 0) = _v4;
    }
    if (nblk > 63) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(th_c_16 + 3584 + 4)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_26 = 0; i_26 < 4; i_26++) {
            float _add_155;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_155) : "f"(f4[i_26]), "f"(blk[12 + i_26]));
            f4[i_26] = _add_155;
        }
    } else {
        #pragma unroll
        for (int i_27 = 0; i_27 < 4; i_27++) {
            f4[i_27] = blk[12 + i_27];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(th_c_16 + 3584 + 4))) + 0) = _v4;
    }
}

} // extern "C"
