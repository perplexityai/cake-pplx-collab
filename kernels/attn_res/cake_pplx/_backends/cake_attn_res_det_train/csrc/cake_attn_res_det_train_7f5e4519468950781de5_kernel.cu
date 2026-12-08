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
kernel_cake_attn_res_det_train_7f5e4519468950781de5(__nv_bfloat16* __restrict__ dout, __nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, __nv_bfloat16* __restrict__ dv0, __nv_bfloat16* __restrict__ dv1, __nv_bfloat16* __restrict__ dv2, __nv_bfloat16* __restrict__ dv3, __nv_bfloat16* __restrict__ dv4, __nv_bfloat16* __restrict__ dv5, __nv_bfloat16* __restrict__ dv6, __nv_bfloat16* __restrict__ dv7, __nv_bfloat16* __restrict__ dv8, float* __restrict__ dw_rows, int T, int n)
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
    unsigned int* stg = reinterpret_cast<unsigned int*>(smem_raw + 448);
    const int stage_addr = smem + 448;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (3) ? (lane) : (3));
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
    alignas(8) float q[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        q[i] = 0.0f;
    }
    alignas(8) float blk[16];
    #pragma unroll
    for (int i_1 = 0; i_1 < 16; i_1++) {
        blk[i_1] = 0.0f;
    }
    alignas(8) float tot[16];
    #pragma unroll
    for (int i_2 = 0; i_2 < 16; i_2++) {
        tot[i_2] = 0.0f;
    }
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
    int ip_tok_9 = first + step;
    if (ip_tok_9 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 71680 + 0), "l"(dout + ((long long)ip_tok_9 * 7168ll + (long long)base)));
    }
    int ip_tok_10 = first + step;
    if (ip_tok_10 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 71680 + 7168), "l"(dout + ((long long)ip_tok_10 * 7168ll + (long long)(base + 3584))));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_11 = first + step;
    if (0 < n) {
        if (ip_tok_11 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 0), "l"(v0 + ((long long)ip_tok_11 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_12 = first + step;
    if (0 < n) {
        if (ip_tok_12 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 7168), "l"(v0 + ((long long)ip_tok_12 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_13 = first + step;
    if (1 < n) {
        if (ip_tok_13 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 0), "l"(v1 + ((long long)ip_tok_13 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_14 = first + step;
    if (1 < n) {
        if (ip_tok_14 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 7168), "l"(v1 + ((long long)ip_tok_14 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_15 = first + step;
    if (2 < n) {
        if (ip_tok_15 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 114688 + 0), "l"(v2 + ((long long)ip_tok_15 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_16 = first + step;
    if (2 < n) {
        if (ip_tok_16 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 114688 + 7168), "l"(v2 + ((long long)ip_tok_16 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_17 = first + step;
    if (3 < n) {
        if (ip_tok_17 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 129024 + 0), "l"(v3 + ((long long)ip_tok_17 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_18 = first + step;
    if (3 < n) {
        if (ip_tok_18 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 129024 + 7168), "l"(v3 + ((long long)ip_tok_18 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_19 = first + 2 * step;
    if (ip_tok_19 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 143360 + 0), "l"(dout + ((long long)ip_tok_19 * 7168ll + (long long)base)));
    }
    int ip_tok_20 = first + 2 * step;
    if (ip_tok_20 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 143360 + 7168), "l"(dout + ((long long)ip_tok_20 * 7168ll + (long long)(base + 3584))));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_21 = first + 2 * step;
    if (0 < n) {
        if (ip_tok_21 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 157696 + 0), "l"(v0 + ((long long)ip_tok_21 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_22 = first + 2 * step;
    if (0 < n) {
        if (ip_tok_22 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 157696 + 7168), "l"(v0 + ((long long)ip_tok_22 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_23 = first + 2 * step;
    if (1 < n) {
        if (ip_tok_23 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 172032 + 0), "l"(v1 + ((long long)ip_tok_23 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_24 = first + 2 * step;
    if (1 < n) {
        if (ip_tok_24 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 172032 + 7168), "l"(v1 + ((long long)ip_tok_24 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_25 = first + 2 * step;
    if (2 < n) {
        if (ip_tok_25 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 186368 + 0), "l"(v2 + ((long long)ip_tok_25 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_26 = first + 2 * step;
    if (2 < n) {
        if (ip_tok_26 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 186368 + 7168), "l"(v2 + ((long long)ip_tok_26 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_27 = first + 2 * step;
    if (3 < n) {
        if (ip_tok_27 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 200704 + 0), "l"(v3 + ((long long)ip_tok_27 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_28 = first + 2 * step;
    if (3 < n) {
        if (ip_tok_28 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 200704 + 7168), "l"(v3 + ((long long)ip_tok_28 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_29 = first + 3 * step;
    if (ip_tok_29 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 215040 + 0), "l"(dout + ((long long)ip_tok_29 * 7168ll + (long long)base)));
    }
    int ip_tok_30 = first + 3 * step;
    if (ip_tok_30 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 215040 + 7168), "l"(dout + ((long long)ip_tok_30 * 7168ll + (long long)(base + 3584))));
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll
    for (int i_3 = 0; i_3 < 3; i_3++) {
        st[i_3] = 0.0f;
    }
    if (act != 0) {
        int _min_2 = ((first) < (T - 1) ? (first) : (T - 1));
        long long sc_at = (long long)_min_2 * (long long)n + (long long)jl;
        st[0] = p[sc_at];
        st[1] = r[sc_at];
        st[2] = d[sc_at];
    }
    if (n == 4) {
        #pragma unroll 1
        for (int t = first; t < T; t += step) {
            #pragma unroll
            for (int i_4 = 0; i_4 < 3; i_4++) {
                sn[i_4] = 0.0f;
            }
            if (t + step < T) {
                #pragma unroll
                for (int i_5 = 0; i_5 < 3; i_5++) {
                    sn[i_5] = 0.0f;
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
            int tr_c = dm_c;
            unsigned int ra_o = rb + 0;
            ra_o = ((ra_o < 229376) ? ra_o : ra_o - 229376);
            unsigned int ra_a = my_at + ra_o;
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
            unsigned int ra_a_0 = my_at + ra_o_0;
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
                float _dot_3;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_3) : "r"(gw[m]), "r"(vw[m]), "f"(c4_s));
                c4_s = _dot_3;
            }
            float dc_s = c4_s;
            float c4_s_0 = 0.0f;
            #pragma unroll
            for (int m_1 = 0; m_1 < 4; m_1++) {
                float _dot_4;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_4) : "r"(gw[4 + m_1]), "r"(vw[4 + m_1]), "f"(c4_s_0));
                c4_s_0 = _dot_4;
            }
            float dc_c_0 = c4_s_0;
            float _add_5;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_5) : "f"(dc_s), "f"(dc_c_0));
            dc_s = _add_5;
            float tr_d = dc_s;
            q[0] = tr_d;
            int ip_tok_31 = t + 3 * step;
            if (ip_tok_31 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_g + 0), "l"(v0 + ((long long)ip_tok_31 * 7168ll + (long long)base)));
            }
            int ip_tok_32 = t + 3 * step;
            if (ip_tok_32 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_g + 7168), "l"(v0 + ((long long)ip_tok_32 * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            float vd_s = 0.0f;
            unsigned int ra_o_1 = rb + 28672;
            ra_o_1 = ((ra_o_1 < 229376) ? ra_o_1 : ra_o_1 - 229376);
            unsigned int ra_a_1 = my_at + ra_o_1;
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
                float _dot_6;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_6) : "r"(gw[m_2]), "r"(vw[m_2]), "f"(c4_s_1));
                c4_s_1 = _dot_6;
            }
            float dc_s_0 = c4_s_1;
            float c4_s_2 = 0.0f;
            #pragma unroll
            for (int m_3 = 0; m_3 < 4; m_3++) {
                float _dot_7;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_7) : "r"(gw[4 + m_3]), "r"(vw[4 + m_3]), "f"(c4_s_2));
                c4_s_2 = _dot_7;
            }
            float dc_c_1 = c4_s_2;
            float _add_8;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_8) : "f"(dc_s_0), "f"(dc_c_1));
            dc_s_0 = _add_8;
            float vd_c = dc_s_0;
            vd_s = vd_c;
            q[1] = vd_s;
            float vd_s_0 = 0.0f;
            unsigned int ra_o_2 = rb + 43008;
            ra_o_2 = ((ra_o_2 < 229376) ? ra_o_2 : ra_o_2 - 229376);
            unsigned int ra_a_2 = my_at + ra_o_2;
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
                float _dot_9;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_9) : "r"(gw[m_4]), "r"(vw[m_4]), "f"(c4_s_3));
                c4_s_3 = _dot_9;
            }
            float dc_s_1 = c4_s_3;
            float c4_s_4 = 0.0f;
            #pragma unroll
            for (int m_5 = 0; m_5 < 4; m_5++) {
                float _dot_10;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_10) : "r"(gw[4 + m_5]), "r"(vw[4 + m_5]), "f"(c4_s_4));
                c4_s_4 = _dot_10;
            }
            float dc_c_2 = c4_s_4;
            float _add_11;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_11) : "f"(dc_s_1), "f"(dc_c_2));
            dc_s_1 = _add_11;
            float vd_c_0 = dc_s_1;
            vd_s_0 = vd_c_0;
            int pf_upper = lane & 16;
            float pf_keep = ((pf_upper != 0) ? vd_s_0 : q[0]);
            float pf_send = ((pf_upper != 0) ? q[0] : vd_s_0);
            float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, pf_send, 16);
            q[0] = pf_keep + _shfl_xor_sync_12;
            float vd_s_1 = 0.0f;
            unsigned int ra_o_3 = rb + 57344;
            ra_o_3 = ((ra_o_3 < 229376) ? ra_o_3 : ra_o_3 - 229376);
            unsigned int ra_a_3 = my_at + ra_o_3;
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
                float _dot_13;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_13) : "r"(gw[m_6]), "r"(vw[m_6]), "f"(c4_s_5));
                c4_s_5 = _dot_13;
            }
            float dc_s_2 = c4_s_5;
            float c4_s_6 = 0.0f;
            #pragma unroll
            for (int m_7 = 0; m_7 < 4; m_7++) {
                float _dot_14;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_14) : "r"(gw[4 + m_7]), "r"(vw[4 + m_7]), "f"(c4_s_6));
                c4_s_6 = _dot_14;
            }
            float dc_c_3 = c4_s_6;
            float _add_15;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_15) : "f"(dc_s_2), "f"(dc_c_3));
            dc_s_2 = _add_15;
            float vd_c_1 = dc_s_2;
            vd_s_1 = vd_c_1;
            int pf_upper_0 = lane & 16;
            float pf_keep_0 = ((pf_upper_0 != 0) ? vd_s_1 : q[1]);
            float pf_send_0 = ((pf_upper_0 != 0) ? q[1] : vd_s_1);
            float _shfl_xor_sync_16 = __shfl_xor_sync(0xFFFFFFFF, pf_send_0, 16);
            q[1] = pf_keep_0 + _shfl_xor_sync_16;
            #pragma unroll
            for (int i_0 = 0; i_0 < 1; i_0++) {
                int ps_upper_0 = lane & 8;
                float ps_keep_0 = ((ps_upper_0 != 0) ? q[1 + i_0] : q[i_0]);
                float ps_send_0 = ((ps_upper_0 != 0) ? q[i_0] : q[1 + i_0]);
                float _shfl_xor_sync_17 = __shfl_xor_sync(0xFFFFFFFF, ps_send_0, 8);
                q[i_0] = ps_keep_0 + _shfl_xor_sync_17;
            }
            float ps_own = q[0];
            float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 4);
            ps_own = ps_own + _shfl_xor_sync_18;
            float _shfl_xor_sync_19 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 2);
            ps_own = ps_own + _shfl_xor_sync_19;
            float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 1);
            ps_own = ps_own + _shfl_xor_sync_20;
            float lg_word = ps_own;
            int lg_row = xs * 56;
            if ((lane & 7) == 0) {
                wtab[lg_row + warp * 4 + (lane >> 4) * 2 + (lane >> 3 & 1)] = lg_word;
            }
            __syncthreads();
            alignas(8) float tr_w[14];
            #pragma unroll
            for (int wi = 0; wi < 14; wi++) {
                tr_w[wi] = wtab[lg_row + jl + wi * 4];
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
            float _shfl_sync_21 = __shfl_sync(0xFFFFFFFF, lg_dp, tr_c);
            float lg_q = lg_dp - _shfl_sync_21;
            float lg_pq = ((act != 0) ? mul_f32_rn_noftz(lg_p, lg_q) : 0.0f);
            float lg_S = lg_pq;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                lg_S += __shfl_xor_sync(0xFFFFFFFF, lg_S, offset);
            float lg_ds = lg_p * (lg_q - lg_S);
            ga[0] = lg_p;
            ga[1] = lg_ds * lg_r;
            float _fdiv_22 = __fdiv_rn(lg_ds * st[2] * (lg_r * lg_r * lg_r), 7168.0f);
            ga[2] = _fdiv_22;
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float2 up_g = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_8]));
                gf[2 * m_8] = up_g.x;
                gf[2 * m_8 + 1] = up_g.y;
            }
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float2 up_g_1 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_9]));
                gf[8 + 2 * m_9] = up_g_1.x;
                gf[8 + 2 * m_9 + 1] = up_g_1.y;
            }
            #pragma unroll
            for (int i_6 = 0; i_6 < 16; i_6++) {
                tk_w[i_6] = 0.0f;
            }
            unsigned int ra_o_4 = rb + 14336;
            ra_o_4 = ((ra_o_4 < 229376) ? ra_o_4 : ra_o_4 - 229376);
            unsigned int ra_a_4 = my_at + ra_o_4;
            unsigned int tr_at_0 = ra_a_4;
            float _shfl_sync_23 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_23;
            float _shfl_sync_24 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_24;
            float _shfl_sync_26 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_25;
            asm("neg.f32 %0, %1;" : "=f"(_neg_25) : "f"(_shfl_sync_26));
            pj4[2] = _neg_25;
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
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float2 ds_v = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_10]));
                float2 ds_g = make_float2(gf[2 * m_10], gf[2 * m_10 + 1]);
                float2 ds_wv = make_float2(wf[2 * m_10], wf[2 * m_10 + 1]);
                float2 ds_o = fma_f32x2_rn_noftz(ds_b2, ds_v, fma_f32x2_rn_noftz(ds_p2, ds_g, mul_f32x2_noftz(ds_a2, ds_wv)));
                float2 ds_t = fma_f32x2_rn_noftz(ds_a2, ds_v, make_float2(tk_w[2 * m_10], tk_w[2 * m_10 + 1]));
                ds_dv[2 * m_10] = ds_o.x;
                tk_w[2 * m_10] = ds_t.x;
                ds_dv[2 * m_10 + 1] = ds_o.y;
                tk_w[2 * m_10 + 1] = ds_t.y;
            }
            alignas(8) unsigned int ss_packed[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv[_lp*2 + 0], ds_dv[_lp*2+1 + 0]));
                ss_packed[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed)[0];
            float2 ds_p2_0 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_0 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_0 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_0[8];
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float2 ds_v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_11]));
                float2 ds_g_1 = make_float2(gf[8 + 2 * m_11], gf[8 + 2 * m_11 + 1]);
                float2 ds_wv_1 = make_float2(wf[8 + 2 * m_11], wf[8 + 2 * m_11 + 1]);
                float2 ds_o_1 = fma_f32x2_rn_noftz(ds_b2_0, ds_v_1, fma_f32x2_rn_noftz(ds_p2_0, ds_g_1, mul_f32x2_noftz(ds_a2_0, ds_wv_1)));
                float2 ds_t_1 = fma_f32x2_rn_noftz(ds_a2_0, ds_v_1, make_float2(tk_w[8 + 2 * m_11], tk_w[8 + 2 * m_11 + 1]));
                ds_dv_0[2 * m_11] = ds_o_1.x;
                tk_w[8 + 2 * m_11] = ds_t_1.x;
                ds_dv_0[2 * m_11 + 1] = ds_o_1.y;
                tk_w[8 + 2 * m_11 + 1] = ds_t_1.y;
            }
            alignas(8) unsigned int ss_packed_0[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_0[_lp*2 + 0], ds_dv_0[_lp*2+1 + 0]));
                ss_packed_0[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_0)[0];
            int ip_tok_33 = t + 3 * step;
            if (ip_tok_33 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_0 + 0), "l"(v1 + ((long long)ip_tok_33 * 7168ll + (long long)base)));
            }
            int ip_tok_34 = t + 3 * step;
            if (ip_tok_34 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_0 + 7168), "l"(v1 + ((long long)ip_tok_34 * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            unsigned int ra_o_5 = rb + 28672;
            ra_o_5 = ((ra_o_5 < 229376) ? ra_o_5 : ra_o_5 - 229376);
            unsigned int ra_a_5 = my_at + ra_o_5;
            unsigned int tr_at_1 = ra_a_5;
            float _shfl_sync_27 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_27;
            float _shfl_sync_28 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_28;
            float _shfl_sync_30 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_29;
            asm("neg.f32 %0, %1;" : "=f"(_neg_29) : "f"(_shfl_sync_30));
            pj4[2] = _neg_29;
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
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 ds_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_12]));
                float2 ds_g_2 = make_float2(gf[2 * m_12], gf[2 * m_12 + 1]);
                float2 ds_wv_2 = make_float2(wf[2 * m_12], wf[2 * m_12 + 1]);
                float2 ds_o_2 = fma_f32x2_rn_noftz(ds_b2_1, ds_v_2, fma_f32x2_rn_noftz(ds_p2_1, ds_g_2, mul_f32x2_noftz(ds_a2_1, ds_wv_2)));
                float2 ds_t_2 = fma_f32x2_rn_noftz(ds_a2_1, ds_v_2, make_float2(tk_w[2 * m_12], tk_w[2 * m_12 + 1]));
                ds_dv_1[2 * m_12] = ds_o_2.x;
                tk_w[2 * m_12] = ds_t_2.x;
                ds_dv_1[2 * m_12 + 1] = ds_o_2.y;
                tk_w[2 * m_12 + 1] = ds_t_2.y;
            }
            alignas(8) unsigned int ss_packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_1[_lp*2 + 0], ds_dv_1[_lp*2+1 + 0]));
                ss_packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_1)[0];
            float2 ds_p2_2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_2[8];
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float2 ds_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_13]));
                float2 ds_g_3 = make_float2(gf[8 + 2 * m_13], gf[8 + 2 * m_13 + 1]);
                float2 ds_wv_3 = make_float2(wf[8 + 2 * m_13], wf[8 + 2 * m_13 + 1]);
                float2 ds_o_3 = fma_f32x2_rn_noftz(ds_b2_2, ds_v_3, fma_f32x2_rn_noftz(ds_p2_2, ds_g_3, mul_f32x2_noftz(ds_a2_2, ds_wv_3)));
                float2 ds_t_3 = fma_f32x2_rn_noftz(ds_a2_2, ds_v_3, make_float2(tk_w[8 + 2 * m_13], tk_w[8 + 2 * m_13 + 1]));
                ds_dv_2[2 * m_13] = ds_o_3.x;
                tk_w[8 + 2 * m_13] = ds_t_3.x;
                ds_dv_2[2 * m_13 + 1] = ds_o_3.y;
                tk_w[8 + 2 * m_13 + 1] = ds_t_3.y;
            }
            alignas(8) unsigned int ss_packed_2[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_2[_lp*2 + 0], ds_dv_2[_lp*2+1 + 0]));
                ss_packed_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_2)[0];
            int ip_tok_35 = t + 3 * step;
            if (ip_tok_35 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_1 + 0), "l"(v2 + ((long long)ip_tok_35 * 7168ll + (long long)base)));
            }
            int ip_tok_36 = t + 3 * step;
            if (ip_tok_36 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_1 + 7168), "l"(v2 + ((long long)ip_tok_36 * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            unsigned int ra_o_6 = rb + 43008;
            ra_o_6 = ((ra_o_6 < 229376) ? ra_o_6 : ra_o_6 - 229376);
            unsigned int ra_a_6 = my_at + ra_o_6;
            unsigned int tr_at_2 = ra_a_6;
            float _shfl_sync_31 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_31;
            float _shfl_sync_32 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_32;
            float _shfl_sync_34 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_33;
            asm("neg.f32 %0, %1;" : "=f"(_neg_33) : "f"(_shfl_sync_34));
            pj4[2] = _neg_33;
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
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 ds_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_14]));
                float2 ds_g_4 = make_float2(gf[2 * m_14], gf[2 * m_14 + 1]);
                float2 ds_wv_4 = make_float2(wf[2 * m_14], wf[2 * m_14 + 1]);
                float2 ds_o_4 = fma_f32x2_rn_noftz(ds_b2_3, ds_v_4, fma_f32x2_rn_noftz(ds_p2_3, ds_g_4, mul_f32x2_noftz(ds_a2_3, ds_wv_4)));
                float2 ds_t_4 = fma_f32x2_rn_noftz(ds_a2_3, ds_v_4, make_float2(tk_w[2 * m_14], tk_w[2 * m_14 + 1]));
                ds_dv_3[2 * m_14] = ds_o_4.x;
                tk_w[2 * m_14] = ds_t_4.x;
                ds_dv_3[2 * m_14 + 1] = ds_o_4.y;
                tk_w[2 * m_14 + 1] = ds_t_4.y;
            }
            alignas(8) unsigned int ss_packed_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_3[_lp*2 + 0], ds_dv_3[_lp*2+1 + 0]));
                ss_packed_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_3)[0];
            float2 ds_p2_4 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_4 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_4 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_4[8];
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float2 ds_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_15]));
                float2 ds_g_5 = make_float2(gf[8 + 2 * m_15], gf[8 + 2 * m_15 + 1]);
                float2 ds_wv_5 = make_float2(wf[8 + 2 * m_15], wf[8 + 2 * m_15 + 1]);
                float2 ds_o_5 = fma_f32x2_rn_noftz(ds_b2_4, ds_v_5, fma_f32x2_rn_noftz(ds_p2_4, ds_g_5, mul_f32x2_noftz(ds_a2_4, ds_wv_5)));
                float2 ds_t_5 = fma_f32x2_rn_noftz(ds_a2_4, ds_v_5, make_float2(tk_w[8 + 2 * m_15], tk_w[8 + 2 * m_15 + 1]));
                ds_dv_4[2 * m_15] = ds_o_5.x;
                tk_w[8 + 2 * m_15] = ds_t_5.x;
                ds_dv_4[2 * m_15 + 1] = ds_o_5.y;
                tk_w[8 + 2 * m_15 + 1] = ds_t_5.y;
            }
            alignas(8) unsigned int ss_packed_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_4[_lp*2 + 0], ds_dv_4[_lp*2+1 + 0]));
                ss_packed_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_4)[0];
            int ip_tok_37 = t + 3 * step;
            if (ip_tok_37 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_2 + 0), "l"(v3 + ((long long)ip_tok_37 * 7168ll + (long long)base)));
            }
            int ip_tok_38 = t + 3 * step;
            if (ip_tok_38 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_2 + 7168), "l"(v3 + ((long long)ip_tok_38 * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            unsigned int ra_o_7 = rb + 57344;
            ra_o_7 = ((ra_o_7 < 229376) ? ra_o_7 : ra_o_7 - 229376);
            unsigned int ra_a_7 = my_at + ra_o_7;
            unsigned int tr_at_3 = ra_a_7;
            float _shfl_sync_35 = __shfl_sync(0xFFFFFFFF, ga[0], 3);
            pj4[0] = _shfl_sync_35;
            float _shfl_sync_36 = __shfl_sync(0xFFFFFFFF, ga[1], 3);
            pj4[1] = _shfl_sync_36;
            float _shfl_sync_38 = __shfl_sync(0xFFFFFFFF, ga[2], 3);
            float _neg_37;
            asm("neg.f32 %0, %1;" : "=f"(_neg_37) : "f"(_shfl_sync_38));
            pj4[2] = _neg_37;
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
            for (int m_16 = 0; m_16 < 4; m_16++) {
                float2 ds_v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_16]));
                float2 ds_g_6 = make_float2(gf[2 * m_16], gf[2 * m_16 + 1]);
                float2 ds_wv_6 = make_float2(wf[2 * m_16], wf[2 * m_16 + 1]);
                float2 ds_o_6 = fma_f32x2_rn_noftz(ds_b2_5, ds_v_6, fma_f32x2_rn_noftz(ds_p2_5, ds_g_6, mul_f32x2_noftz(ds_a2_5, ds_wv_6)));
                float2 ds_t_6 = fma_f32x2_rn_noftz(ds_a2_5, ds_v_6, make_float2(tk_w[2 * m_16], tk_w[2 * m_16 + 1]));
                ds_dv_5[2 * m_16] = ds_o_6.x;
                tk_w[2 * m_16] = ds_t_6.x;
                ds_dv_5[2 * m_16 + 1] = ds_o_6.y;
                tk_w[2 * m_16 + 1] = ds_t_6.y;
            }
            alignas(8) unsigned int ss_packed_5[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_5[_lp*2 + 0], ds_dv_5[_lp*2+1 + 0]));
                ss_packed_5[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_5)[0];
            float2 ds_p2_6 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_6 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_6 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_6[8];
            #pragma unroll
            for (int m_17 = 0; m_17 < 4; m_17++) {
                float2 ds_v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_17]));
                float2 ds_g_7 = make_float2(gf[8 + 2 * m_17], gf[8 + 2 * m_17 + 1]);
                float2 ds_wv_7 = make_float2(wf[8 + 2 * m_17], wf[8 + 2 * m_17 + 1]);
                float2 ds_o_7 = fma_f32x2_rn_noftz(ds_b2_6, ds_v_7, fma_f32x2_rn_noftz(ds_p2_6, ds_g_7, mul_f32x2_noftz(ds_a2_6, ds_wv_7)));
                float2 ds_t_7 = fma_f32x2_rn_noftz(ds_a2_6, ds_v_7, make_float2(tk_w[8 + 2 * m_17], tk_w[8 + 2 * m_17 + 1]));
                ds_dv_6[2 * m_17] = ds_o_7.x;
                tk_w[8 + 2 * m_17] = ds_t_7.x;
                ds_dv_6[2 * m_17 + 1] = ds_o_7.y;
                tk_w[8 + 2 * m_17 + 1] = ds_t_7.y;
            }
            alignas(8) unsigned int ss_packed_6[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_6[_lp*2 + 0], ds_dv_6[_lp*2+1 + 0]));
                ss_packed_6[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_6)[0];
            int ip_tok_39 = t + 4 * step;
            if (ip_tok_39 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_3 + 0), "l"(dout + ((long long)ip_tok_39 * 7168ll + (long long)base)));
            }
            int ip_tok_40 = t + 4 * step;
            if (ip_tok_40 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_3 + 7168), "l"(dout + ((long long)ip_tok_40 * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            #pragma unroll
            for (int i_7 = 0; i_7 < 16; i_7++) {
                float _add_39;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_39) : "f"(blk[i_7]), "f"(tk_w[i_7]));
                blk[i_7] = _add_39;
            }
            nblk = nblk + 1;
            if (nblk == 64) {
                #pragma unroll
                for (int i_8 = 0; i_8 < 16; i_8++) {
                    float _add_40;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_40) : "f"(tot[i_8]), "f"(blk[i_8]));
                    tot[i_8] = _add_40;
                }
                #pragma unroll
                for (int i_9 = 0; i_9 < 16; i_9++) {
                    blk[i_9] = 0.0f;
                }
                nblk = 0;
            }
            #pragma unroll
            for (int i_10 = 0; i_10 < 3; i_10++) {
                st[i_10] = sn[i_10];
            }
            rb = rb + 71680;
            rb = ((rb < 229376) ? rb : rb - 229376);
        }
    } else {
        #pragma unroll 1
        for (int t_1 = first; t_1 < T; t_1 += step) {
            #pragma unroll
            for (int i_11 = 0; i_11 < 3; i_11++) {
                sn[i_11] = 0.0f;
            }
            if (t_1 + step < T) {
                #pragma unroll
                for (int i_12 = 0; i_12 < 3; i_12++) {
                    sn[i_12] = 0.0f;
                }
                if (act != 0) {
                    long long sc_at_2 = (long long)(t_1 + step) * (long long)n + (long long)jl;
                    sn[0] = p[sc_at_2];
                    sn[1] = r[sc_at_2];
                    sn[2] = d[sc_at_2];
                }
            }
            float dm_p_1 = st[0];
            float dm_pm_1 = ((act != 0) ? dm_p_1 : -1.0f);
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                dm_pm_1 = max_noftz(dm_pm_1, __shfl_xor_sync(0xFFFFFFFF, dm_pm_1, offset));
            int dm_cl_1 = ((act != 0) ? ((dm_p_1 == dm_pm_1) ? lane : 32) : 32);
            int dm_c_1;
            asm volatile("redux.sync.min.s32 %0, %1, 0xFFFFFFFF;" : "=r"(dm_c_1) : "r"(dm_cl_1));
            int tr_c_1 = dm_c_1;
            unsigned int ra_o_8 = rb + 0;
            ra_o_8 = ((ra_o_8 < 229376) ? ra_o_8 : ra_o_8 - 229376);
            unsigned int ra_a_8 = my_at + ra_o_8;
            unsigned int tr_g_1 = ra_a_8;
            asm volatile("cp.async.wait_group 15;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
                : "r"(tr_g_1 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&gw[4])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 3]))
                : "r"(tr_g_1 + 7168));
            unsigned int ra_o_8_1 = rb + 14336;
            ra_o_8_1 = ((ra_o_8_1 < 229376) ? ra_o_8_1 : ra_o_8_1 - 229376);
            unsigned int ra_a_8_1 = my_at + ra_o_8_1;
            unsigned int tr_v_1 = ra_a_8_1;
            asm volatile("cp.async.wait_group 14;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_v_1 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_v_1 + 7168));
            float c4_s_7 = 0.0f;
            #pragma unroll
            for (int m_18 = 0; m_18 < 4; m_18++) {
                float _dot_41;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_41) : "r"(gw[m_18]), "r"(vw[m_18]), "f"(c4_s_7));
                c4_s_7 = _dot_41;
            }
            float dc_s_3 = c4_s_7;
            float c4_s_7_1 = 0.0f;
            #pragma unroll
            for (int m_19 = 0; m_19 < 4; m_19++) {
                float _dot_42;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_42) : "r"(gw[4 + m_19]), "r"(vw[4 + m_19]), "f"(c4_s_7_1));
                c4_s_7_1 = _dot_42;
            }
            float dc_c_4 = c4_s_7_1;
            float _add_43;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_43) : "f"(dc_s_3), "f"(dc_c_4));
            dc_s_3 = _add_43;
            float tr_d_1 = dc_s_3;
            q[0] = tr_d_1;
            int ip_tok_41 = t_1 + 3 * step;
            if (0 < n) {
                if (ip_tok_41 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_g_1 + 0), "l"(v0 + ((long long)ip_tok_41 * 7168ll + (long long)base)));
                }
            }
            int ip_tok_42 = t_1 + 3 * step;
            if (0 < n) {
                if (ip_tok_42 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_g_1 + 7168), "l"(v0 + ((long long)ip_tok_42 * 7168ll + (long long)(base + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            float vd_s_2 = 0.0f;
            if (1 < n) {
                unsigned int ra_o_9 = rb + 28672;
                ra_o_9 = ((ra_o_9 < 229376) ? ra_o_9 : ra_o_9 - 229376);
                unsigned int ra_a_9 = my_at + ra_o_9;
                unsigned int vd_at_2 = ra_a_9;
                asm volatile("cp.async.wait_group 14;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(vd_at_2 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(vd_at_2 + 7168));
                float c4_s_8 = 0.0f;
                #pragma unroll
                for (int m_20 = 0; m_20 < 4; m_20++) {
                    float _dot_44;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_44) : "r"(gw[m_20]), "r"(vw[m_20]), "f"(c4_s_8));
                    c4_s_8 = _dot_44;
                }
                float dc_s_3_1 = c4_s_8;
                float c4_s_9 = 0.0f;
                #pragma unroll
                for (int m_21 = 0; m_21 < 4; m_21++) {
                    float _dot_45;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_45) : "r"(gw[4 + m_21]), "r"(vw[4 + m_21]), "f"(c4_s_9));
                    c4_s_9 = _dot_45;
                }
                float dc_c_5 = c4_s_9;
                float _add_46;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_46) : "f"(dc_s_3_1), "f"(dc_c_5));
                dc_s_3_1 = _add_46;
                float vd_c_2 = dc_s_3_1;
                vd_s_2 = vd_c_2;
            }
            q[1] = vd_s_2;
            float vd_s_2_1 = 0.0f;
            if (2 < n) {
                unsigned int ra_o_10 = rb + 43008;
                ra_o_10 = ((ra_o_10 < 229376) ? ra_o_10 : ra_o_10 - 229376);
                unsigned int ra_a_10 = my_at + ra_o_10;
                unsigned int vd_at_3 = ra_a_10;
                asm volatile("cp.async.wait_group 13;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(vd_at_3 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(vd_at_3 + 7168));
                float c4_s_10 = 0.0f;
                #pragma unroll
                for (int m_22 = 0; m_22 < 4; m_22++) {
                    float _dot_47;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_47) : "r"(gw[m_22]), "r"(vw[m_22]), "f"(c4_s_10));
                    c4_s_10 = _dot_47;
                }
                float dc_s_4 = c4_s_10;
                float c4_s_11 = 0.0f;
                #pragma unroll
                for (int m_23 = 0; m_23 < 4; m_23++) {
                    float _dot_48;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_48) : "r"(gw[4 + m_23]), "r"(vw[4 + m_23]), "f"(c4_s_11));
                    c4_s_11 = _dot_48;
                }
                float dc_c_6 = c4_s_11;
                float _add_49;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_49) : "f"(dc_s_4), "f"(dc_c_6));
                dc_s_4 = _add_49;
                float vd_c_3 = dc_s_4;
                vd_s_2_1 = vd_c_3;
            }
            int pf_upper_1 = lane & 16;
            float pf_keep_1 = ((pf_upper_1 != 0) ? vd_s_2_1 : q[0]);
            float pf_send_1 = ((pf_upper_1 != 0) ? q[0] : vd_s_2_1);
            float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, pf_send_1, 16);
            q[0] = pf_keep_1 + _shfl_xor_sync_50;
            float vd_s_3 = 0.0f;
            if (3 < n) {
                unsigned int ra_o_11 = rb + 57344;
                ra_o_11 = ((ra_o_11 < 229376) ? ra_o_11 : ra_o_11 - 229376);
                unsigned int ra_a_11 = my_at + ra_o_11;
                unsigned int vd_at_4 = ra_a_11;
                asm volatile("cp.async.wait_group 12;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(vd_at_4 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(vd_at_4 + 7168));
                float c4_s_12 = 0.0f;
                #pragma unroll
                for (int m_24 = 0; m_24 < 4; m_24++) {
                    float _dot_51;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_51) : "r"(gw[m_24]), "r"(vw[m_24]), "f"(c4_s_12));
                    c4_s_12 = _dot_51;
                }
                float dc_s_5 = c4_s_12;
                float c4_s_13 = 0.0f;
                #pragma unroll
                for (int m_25 = 0; m_25 < 4; m_25++) {
                    float _dot_52;
                    asm(
                        "{\n\t"
                        ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                        "mov.b32 {a_lo, a_hi}, %1;\n\t"
                        "mov.b32 {b_lo, b_hi}, %2;\n\t"
                        "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                        "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                        "}\n"
                        : "=f"(_dot_52) : "r"(gw[4 + m_25]), "r"(vw[4 + m_25]), "f"(c4_s_13));
                    c4_s_13 = _dot_52;
                }
                float dc_c_7 = c4_s_13;
                float _add_53;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_53) : "f"(dc_s_5), "f"(dc_c_7));
                dc_s_5 = _add_53;
                float vd_c_4 = dc_s_5;
                vd_s_3 = vd_c_4;
            }
            int pf_upper_1_1 = lane & 16;
            float pf_keep_1_1 = ((pf_upper_1_1 != 0) ? vd_s_3 : q[1]);
            float pf_send_1_1 = ((pf_upper_1_1 != 0) ? q[1] : vd_s_3);
            float _shfl_xor_sync_54 = __shfl_xor_sync(0xFFFFFFFF, pf_send_1_1, 16);
            q[1] = pf_keep_1_1 + _shfl_xor_sync_54;
            #pragma unroll
            for (int i_1_1 = 0; i_1_1 < 1; i_1_1++) {
                int ps_upper_1 = lane & 8;
                float ps_keep_1 = ((ps_upper_1 != 0) ? q[1 + i_1_1] : q[i_1_1]);
                float ps_send_1 = ((ps_upper_1 != 0) ? q[i_1_1] : q[1 + i_1_1]);
                float _shfl_xor_sync_55 = __shfl_xor_sync(0xFFFFFFFF, ps_send_1, 8);
                q[i_1_1] = ps_keep_1 + _shfl_xor_sync_55;
            }
            float ps_own_1 = q[0];
            float _shfl_xor_sync_56 = __shfl_xor_sync(0xFFFFFFFF, ps_own_1, 4);
            ps_own_1 = ps_own_1 + _shfl_xor_sync_56;
            float _shfl_xor_sync_57 = __shfl_xor_sync(0xFFFFFFFF, ps_own_1, 2);
            ps_own_1 = ps_own_1 + _shfl_xor_sync_57;
            float _shfl_xor_sync_58 = __shfl_xor_sync(0xFFFFFFFF, ps_own_1, 1);
            ps_own_1 = ps_own_1 + _shfl_xor_sync_58;
            float lg_word_1 = ps_own_1;
            int lg_row_1 = xs * 56;
            if ((lane & 7) == 0) {
                wtab[lg_row_1 + warp * 4 + (lane >> 4) * 2 + (lane >> 3 & 1)] = lg_word_1;
            }
            __syncthreads();
            alignas(8) float tr_w_1[14];
            #pragma unroll
            for (int wi_1 = 0; wi_1 < 14; wi_1++) {
                tr_w_1[wi_1] = wtab[lg_row_1 + jl + wi_1 * 4];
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
            float _shfl_sync_59 = __shfl_sync(0xFFFFFFFF, lg_dp_1, tr_c_1);
            float lg_q_1 = lg_dp_1 - _shfl_sync_59;
            float lg_pq_1 = ((act != 0) ? mul_f32_rn_noftz(lg_p_1, lg_q_1) : 0.0f);
            float lg_S_1 = lg_pq_1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                lg_S_1 += __shfl_xor_sync(0xFFFFFFFF, lg_S_1, offset);
            float lg_ds_1 = lg_p_1 * (lg_q_1 - lg_S_1);
            ga[0] = lg_p_1;
            ga[1] = lg_ds_1 * lg_r_1;
            float _fdiv_60 = __fdiv_rn(lg_ds_1 * st[2] * (lg_r_1 * lg_r_1 * lg_r_1), 7168.0f);
            ga[2] = _fdiv_60;
            #pragma unroll
            for (int m_26 = 0; m_26 < 4; m_26++) {
                float2 up_g_2 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_26]));
                gf[2 * m_26] = up_g_2.x;
                gf[2 * m_26 + 1] = up_g_2.y;
            }
            #pragma unroll
            for (int m_27 = 0; m_27 < 4; m_27++) {
                float2 up_g_3 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_27]));
                gf[8 + 2 * m_27] = up_g_3.x;
                gf[8 + 2 * m_27 + 1] = up_g_3.y;
            }
            #pragma unroll
            for (int i_13 = 0; i_13 < 16; i_13++) {
                tk_w[i_13] = 0.0f;
            }
            unsigned int ra_o_12 = rb + 14336;
            ra_o_12 = ((ra_o_12 < 229376) ? ra_o_12 : ra_o_12 - 229376);
            unsigned int ra_a_12 = my_at + ra_o_12;
            unsigned int tr_at_4 = ra_a_12;
            if (0 < n) {
                float _shfl_sync_61 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
                pj4[0] = _shfl_sync_61;
                float _shfl_sync_62 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
                pj4[1] = _shfl_sync_62;
                float _shfl_sync_64 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
                float _neg_63;
                asm("neg.f32 %0, %1;" : "=f"(_neg_63) : "f"(_shfl_sync_64));
                pj4[2] = _neg_63;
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
                for (int m_28 = 0; m_28 < 4; m_28++) {
                    float2 ds_v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_28]));
                    float2 ds_g_8 = make_float2(gf[2 * m_28], gf[2 * m_28 + 1]);
                    float2 ds_wv_8 = make_float2(wf[2 * m_28], wf[2 * m_28 + 1]);
                    float2 ds_o_8 = fma_f32x2_rn_noftz(ds_b2_7, ds_v_8, fma_f32x2_rn_noftz(ds_p2_7, ds_g_8, mul_f32x2_noftz(ds_a2_7, ds_wv_8)));
                    float2 ds_t_8 = fma_f32x2_rn_noftz(ds_a2_7, ds_v_8, make_float2(tk_w[2 * m_28], tk_w[2 * m_28 + 1]));
                    ds_dv_7[2 * m_28] = ds_o_8.x;
                    tk_w[2 * m_28] = ds_t_8.x;
                    ds_dv_7[2 * m_28 + 1] = ds_o_8.y;
                    tk_w[2 * m_28 + 1] = ds_t_8.y;
                }
                alignas(8) unsigned int ss_packed_7[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_7[_lp*2 + 0], ds_dv_7[_lp*2+1 + 0]));
                    ss_packed_7[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv0 + ((long long)t_1 * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_7)[0];
                float2 ds_p2_7_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_7_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_7_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_7_1[8];
                #pragma unroll
                for (int m_29 = 0; m_29 < 4; m_29++) {
                    float2 ds_v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_29]));
                    float2 ds_g_9 = make_float2(gf[8 + 2 * m_29], gf[8 + 2 * m_29 + 1]);
                    float2 ds_wv_9 = make_float2(wf[8 + 2 * m_29], wf[8 + 2 * m_29 + 1]);
                    float2 ds_o_9 = fma_f32x2_rn_noftz(ds_b2_7_1, ds_v_9, fma_f32x2_rn_noftz(ds_p2_7_1, ds_g_9, mul_f32x2_noftz(ds_a2_7_1, ds_wv_9)));
                    float2 ds_t_9 = fma_f32x2_rn_noftz(ds_a2_7_1, ds_v_9, make_float2(tk_w[8 + 2 * m_29], tk_w[8 + 2 * m_29 + 1]));
                    ds_dv_7_1[2 * m_29] = ds_o_9.x;
                    tk_w[8 + 2 * m_29] = ds_t_9.x;
                    ds_dv_7_1[2 * m_29 + 1] = ds_o_9.y;
                    tk_w[8 + 2 * m_29 + 1] = ds_t_9.y;
                }
                alignas(8) unsigned int ss_packed_7_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_7_1[_lp*2 + 0], ds_dv_7_1[_lp*2+1 + 0]));
                    ss_packed_7_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv0 + ((long long)t_1 * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_7_1)[0];
            }
            int ip_tok_43 = t_1 + 3 * step;
            if (1 < n) {
                if (ip_tok_43 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_4 + 0), "l"(v1 + ((long long)ip_tok_43 * 7168ll + (long long)base)));
                }
            }
            int ip_tok_44 = t_1 + 3 * step;
            if (1 < n) {
                if (ip_tok_44 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_4 + 7168), "l"(v1 + ((long long)ip_tok_44 * 7168ll + (long long)(base + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            unsigned int ra_o_13 = rb + 28672;
            ra_o_13 = ((ra_o_13 < 229376) ? ra_o_13 : ra_o_13 - 229376);
            unsigned int ra_a_13 = my_at + ra_o_13;
            unsigned int tr_at_5 = ra_a_13;
            if (1 < n) {
                float _shfl_sync_65 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
                pj4[0] = _shfl_sync_65;
                float _shfl_sync_66 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
                pj4[1] = _shfl_sync_66;
                float _shfl_sync_68 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
                float _neg_67;
                asm("neg.f32 %0, %1;" : "=f"(_neg_67) : "f"(_shfl_sync_68));
                pj4[2] = _neg_67;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_5 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_5 + 7168));
                float2 ds_p2_8 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_8 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_8 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_8[8];
                #pragma unroll
                for (int m_30 = 0; m_30 < 4; m_30++) {
                    float2 ds_v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_30]));
                    float2 ds_g_10 = make_float2(gf[2 * m_30], gf[2 * m_30 + 1]);
                    float2 ds_wv_10 = make_float2(wf[2 * m_30], wf[2 * m_30 + 1]);
                    float2 ds_o_10 = fma_f32x2_rn_noftz(ds_b2_8, ds_v_10, fma_f32x2_rn_noftz(ds_p2_8, ds_g_10, mul_f32x2_noftz(ds_a2_8, ds_wv_10)));
                    float2 ds_t_10 = fma_f32x2_rn_noftz(ds_a2_8, ds_v_10, make_float2(tk_w[2 * m_30], tk_w[2 * m_30 + 1]));
                    ds_dv_8[2 * m_30] = ds_o_10.x;
                    tk_w[2 * m_30] = ds_t_10.x;
                    ds_dv_8[2 * m_30 + 1] = ds_o_10.y;
                    tk_w[2 * m_30 + 1] = ds_t_10.y;
                }
                alignas(8) unsigned int ss_packed_8[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_8[_lp*2 + 0], ds_dv_8[_lp*2+1 + 0]));
                    ss_packed_8[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv1 + ((long long)t_1 * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_8)[0];
                float2 ds_p2_8_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_8_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_8_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_8_1[8];
                #pragma unroll
                for (int m_31 = 0; m_31 < 4; m_31++) {
                    float2 ds_v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_31]));
                    float2 ds_g_11 = make_float2(gf[8 + 2 * m_31], gf[8 + 2 * m_31 + 1]);
                    float2 ds_wv_11 = make_float2(wf[8 + 2 * m_31], wf[8 + 2 * m_31 + 1]);
                    float2 ds_o_11 = fma_f32x2_rn_noftz(ds_b2_8_1, ds_v_11, fma_f32x2_rn_noftz(ds_p2_8_1, ds_g_11, mul_f32x2_noftz(ds_a2_8_1, ds_wv_11)));
                    float2 ds_t_11 = fma_f32x2_rn_noftz(ds_a2_8_1, ds_v_11, make_float2(tk_w[8 + 2 * m_31], tk_w[8 + 2 * m_31 + 1]));
                    ds_dv_8_1[2 * m_31] = ds_o_11.x;
                    tk_w[8 + 2 * m_31] = ds_t_11.x;
                    ds_dv_8_1[2 * m_31 + 1] = ds_o_11.y;
                    tk_w[8 + 2 * m_31 + 1] = ds_t_11.y;
                }
                alignas(8) unsigned int ss_packed_8_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_8_1[_lp*2 + 0], ds_dv_8_1[_lp*2+1 + 0]));
                    ss_packed_8_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv1 + ((long long)t_1 * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_8_1)[0];
            }
            int ip_tok_45 = t_1 + 3 * step;
            if (2 < n) {
                if (ip_tok_45 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_5 + 0), "l"(v2 + ((long long)ip_tok_45 * 7168ll + (long long)base)));
                }
            }
            int ip_tok_46 = t_1 + 3 * step;
            if (2 < n) {
                if (ip_tok_46 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_5 + 7168), "l"(v2 + ((long long)ip_tok_46 * 7168ll + (long long)(base + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            unsigned int ra_o_14 = rb + 43008;
            ra_o_14 = ((ra_o_14 < 229376) ? ra_o_14 : ra_o_14 - 229376);
            unsigned int ra_a_14 = my_at + ra_o_14;
            unsigned int tr_at_6 = ra_a_14;
            if (2 < n) {
                float _shfl_sync_69 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
                pj4[0] = _shfl_sync_69;
                float _shfl_sync_70 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
                pj4[1] = _shfl_sync_70;
                float _shfl_sync_72 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
                float _neg_71;
                asm("neg.f32 %0, %1;" : "=f"(_neg_71) : "f"(_shfl_sync_72));
                pj4[2] = _neg_71;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_6 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_6 + 7168));
                float2 ds_p2_9 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_9 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_9 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_9[8];
                #pragma unroll
                for (int m_32 = 0; m_32 < 4; m_32++) {
                    float2 ds_v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_32]));
                    float2 ds_g_12 = make_float2(gf[2 * m_32], gf[2 * m_32 + 1]);
                    float2 ds_wv_12 = make_float2(wf[2 * m_32], wf[2 * m_32 + 1]);
                    float2 ds_o_12 = fma_f32x2_rn_noftz(ds_b2_9, ds_v_12, fma_f32x2_rn_noftz(ds_p2_9, ds_g_12, mul_f32x2_noftz(ds_a2_9, ds_wv_12)));
                    float2 ds_t_12 = fma_f32x2_rn_noftz(ds_a2_9, ds_v_12, make_float2(tk_w[2 * m_32], tk_w[2 * m_32 + 1]));
                    ds_dv_9[2 * m_32] = ds_o_12.x;
                    tk_w[2 * m_32] = ds_t_12.x;
                    ds_dv_9[2 * m_32 + 1] = ds_o_12.y;
                    tk_w[2 * m_32 + 1] = ds_t_12.y;
                }
                alignas(8) unsigned int ss_packed_9[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_9[_lp*2 + 0], ds_dv_9[_lp*2+1 + 0]));
                    ss_packed_9[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv2 + ((long long)t_1 * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_9)[0];
                float2 ds_p2_9_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_9_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_9_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_9_1[8];
                #pragma unroll
                for (int m_33 = 0; m_33 < 4; m_33++) {
                    float2 ds_v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_33]));
                    float2 ds_g_13 = make_float2(gf[8 + 2 * m_33], gf[8 + 2 * m_33 + 1]);
                    float2 ds_wv_13 = make_float2(wf[8 + 2 * m_33], wf[8 + 2 * m_33 + 1]);
                    float2 ds_o_13 = fma_f32x2_rn_noftz(ds_b2_9_1, ds_v_13, fma_f32x2_rn_noftz(ds_p2_9_1, ds_g_13, mul_f32x2_noftz(ds_a2_9_1, ds_wv_13)));
                    float2 ds_t_13 = fma_f32x2_rn_noftz(ds_a2_9_1, ds_v_13, make_float2(tk_w[8 + 2 * m_33], tk_w[8 + 2 * m_33 + 1]));
                    ds_dv_9_1[2 * m_33] = ds_o_13.x;
                    tk_w[8 + 2 * m_33] = ds_t_13.x;
                    ds_dv_9_1[2 * m_33 + 1] = ds_o_13.y;
                    tk_w[8 + 2 * m_33 + 1] = ds_t_13.y;
                }
                alignas(8) unsigned int ss_packed_9_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_9_1[_lp*2 + 0], ds_dv_9_1[_lp*2+1 + 0]));
                    ss_packed_9_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv2 + ((long long)t_1 * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_9_1)[0];
            }
            int ip_tok_47 = t_1 + 3 * step;
            if (3 < n) {
                if (ip_tok_47 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_6 + 0), "l"(v3 + ((long long)ip_tok_47 * 7168ll + (long long)base)));
                }
            }
            int ip_tok_48 = t_1 + 3 * step;
            if (3 < n) {
                if (ip_tok_48 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(tr_at_6 + 7168), "l"(v3 + ((long long)ip_tok_48 * 7168ll + (long long)(base + 3584))));
                }
            }
            asm volatile("cp.async.commit_group;");
            unsigned int ra_o_15 = rb + 57344;
            ra_o_15 = ((ra_o_15 < 229376) ? ra_o_15 : ra_o_15 - 229376);
            unsigned int ra_a_15 = my_at + ra_o_15;
            unsigned int tr_at_7 = ra_a_15;
            if (3 < n) {
                float _shfl_sync_73 = __shfl_sync(0xFFFFFFFF, ga[0], 3);
                pj4[0] = _shfl_sync_73;
                float _shfl_sync_74 = __shfl_sync(0xFFFFFFFF, ga[1], 3);
                pj4[1] = _shfl_sync_74;
                float _shfl_sync_76 = __shfl_sync(0xFFFFFFFF, ga[2], 3);
                float _neg_75;
                asm("neg.f32 %0, %1;" : "=f"(_neg_75) : "f"(_shfl_sync_76));
                pj4[2] = _neg_75;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(tr_at_7 + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(tr_at_7 + 7168));
                float2 ds_p2_10 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_10 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_10 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_10[8];
                #pragma unroll
                for (int m_34 = 0; m_34 < 4; m_34++) {
                    float2 ds_v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_34]));
                    float2 ds_g_14 = make_float2(gf[2 * m_34], gf[2 * m_34 + 1]);
                    float2 ds_wv_14 = make_float2(wf[2 * m_34], wf[2 * m_34 + 1]);
                    float2 ds_o_14 = fma_f32x2_rn_noftz(ds_b2_10, ds_v_14, fma_f32x2_rn_noftz(ds_p2_10, ds_g_14, mul_f32x2_noftz(ds_a2_10, ds_wv_14)));
                    float2 ds_t_14 = fma_f32x2_rn_noftz(ds_a2_10, ds_v_14, make_float2(tk_w[2 * m_34], tk_w[2 * m_34 + 1]));
                    ds_dv_10[2 * m_34] = ds_o_14.x;
                    tk_w[2 * m_34] = ds_t_14.x;
                    ds_dv_10[2 * m_34 + 1] = ds_o_14.y;
                    tk_w[2 * m_34 + 1] = ds_t_14.y;
                }
                alignas(8) unsigned int ss_packed_10[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_10[_lp*2 + 0], ds_dv_10[_lp*2+1 + 0]));
                    ss_packed_10[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv3 + ((long long)t_1 * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_10)[0];
                float2 ds_p2_10_1 = make_float2(pj4[0], pj4[0]);
                float2 ds_a2_10_1 = make_float2(pj4[1], pj4[1]);
                float2 ds_b2_10_1 = make_float2(pj4[2], pj4[2]);
                alignas(8) float ds_dv_10_1[8];
                #pragma unroll
                for (int m_35 = 0; m_35 < 4; m_35++) {
                    float2 ds_v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_35]));
                    float2 ds_g_15 = make_float2(gf[8 + 2 * m_35], gf[8 + 2 * m_35 + 1]);
                    float2 ds_wv_15 = make_float2(wf[8 + 2 * m_35], wf[8 + 2 * m_35 + 1]);
                    float2 ds_o_15 = fma_f32x2_rn_noftz(ds_b2_10_1, ds_v_15, fma_f32x2_rn_noftz(ds_p2_10_1, ds_g_15, mul_f32x2_noftz(ds_a2_10_1, ds_wv_15)));
                    float2 ds_t_15 = fma_f32x2_rn_noftz(ds_a2_10_1, ds_v_15, make_float2(tk_w[8 + 2 * m_35], tk_w[8 + 2 * m_35 + 1]));
                    ds_dv_10_1[2 * m_35] = ds_o_15.x;
                    tk_w[8 + 2 * m_35] = ds_t_15.x;
                    ds_dv_10_1[2 * m_35 + 1] = ds_o_15.y;
                    tk_w[8 + 2 * m_35 + 1] = ds_t_15.y;
                }
                alignas(8) unsigned int ss_packed_10_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_10_1[_lp*2 + 0], ds_dv_10_1[_lp*2+1 + 0]));
                    ss_packed_10_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(dv3 + ((long long)t_1 * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_10_1)[0];
            }
            int ip_tok_49 = t_1 + 4 * step;
            if (ip_tok_49 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_7 + 0), "l"(dout + ((long long)ip_tok_49 * 7168ll + (long long)base)));
            }
            int ip_tok_50 = t_1 + 4 * step;
            if (ip_tok_50 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_7 + 7168), "l"(dout + ((long long)ip_tok_50 * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            #pragma unroll
            for (int i_14 = 0; i_14 < 16; i_14++) {
                float _add_77;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_77) : "f"(blk[i_14]), "f"(tk_w[i_14]));
                blk[i_14] = _add_77;
            }
            nblk = nblk + 1;
            if (nblk == 64) {
                #pragma unroll
                for (int i_15 = 0; i_15 < 16; i_15++) {
                    float _add_78;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_78) : "f"(tot[i_15]), "f"(blk[i_15]));
                    tot[i_15] = _add_78;
                }
                #pragma unroll
                for (int i_16 = 0; i_16 < 16; i_16++) {
                    blk[i_16] = 0.0f;
                }
                nblk = 0;
            }
            #pragma unroll
            for (int i_17 = 0; i_17 < 3; i_17++) {
                st[i_17] = sn[i_17];
            }
            rb = rb + 71680;
            rb = ((rb < 229376) ? rb : rb - 229376);
        }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #pragma unroll
    for (int i_18 = 0; i_18 < 16; i_18++) {
        float _add_79;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_79) : "f"(tot[i_18]), "f"(blk[i_18]));
        tot[i_18] = _add_79;
    }
    {
        float4 _v4 = make_float4(tot[0 + 0], tot[0 + 1], tot[0 + 2], tot[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)base)) + 0) = _v4;
    }
    {
        float4 _v4 = make_float4(tot[4 + 0], tot[4 + 1], tot[4 + 2], tot[4 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 4))) + 0) = _v4;
    }
    {
        float4 _v4 = make_float4(tot[8 + 0], tot[8 + 1], tot[8 + 2], tot[8 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 3584))) + 0) = _v4;
    }
    {
        float4 _v4 = make_float4(tot[12 + 0], tot[12 + 1], tot[12 + 2], tot[12 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 3584 + 4))) + 0) = _v4;
    }
}

} // extern "C"
