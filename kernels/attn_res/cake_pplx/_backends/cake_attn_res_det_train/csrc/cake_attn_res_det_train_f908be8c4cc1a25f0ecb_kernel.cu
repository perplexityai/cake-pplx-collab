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
kernel_cake_attn_res_det_train_f908be8c4cc1a25f0ecb(__nv_bfloat16* __restrict__ dout, __nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, __nv_bfloat16* __restrict__ dv0, __nv_bfloat16* __restrict__ dv1, __nv_bfloat16* __restrict__ dv2, __nv_bfloat16* __restrict__ dv3, __nv_bfloat16* __restrict__ dv4, __nv_bfloat16* __restrict__ dv5, __nv_bfloat16* __restrict__ dv6, __nv_bfloat16* __restrict__ dv7, __nv_bfloat16* __restrict__ dv8, float* __restrict__ dw_rows, int T, int n)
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
    unsigned int* stg = reinterpret_cast<unsigned int*>(smem_raw + 1344);
    const int stage_addr = smem + 1344;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (8) ? (lane) : (8));
    int act = ((lane < n) ? 1 : 0);
    unsigned int my_at = stage_addr + (unsigned int)(16 * tid);
    alignas(8) unsigned int gw[8];
    alignas(8) unsigned int vw[8];
    alignas(8) float tk_w[16];
    alignas(8) float st[3];
    alignas(8) float sn[3];
    alignas(8) float ga[3];
    alignas(8) float pj4[4];
    alignas(8) float q[5];
    #pragma unroll
    for (int i = 0; i < 5; i++) {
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
    int ip_tok_15 = first;
    if (7 < n) {
        if (ip_tok_15 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 114688 + 0), "l"(v7 + ((long long)ip_tok_15 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_16 = first;
    if (7 < n) {
        if (ip_tok_16 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 114688 + 7168), "l"(v7 + ((long long)ip_tok_16 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_17 = first;
    if (8 < n) {
        if (ip_tok_17 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 129024 + 0), "l"(v8 + ((long long)ip_tok_17 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_18 = first;
    if (8 < n) {
        if (ip_tok_18 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 129024 + 7168), "l"(v8 + ((long long)ip_tok_18 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_19 = first + step;
    if (ip_tok_19 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 143360 + 0), "l"(dout + ((long long)ip_tok_19 * 7168ll + (long long)base)));
    }
    int ip_tok_20 = first + step;
    if (ip_tok_20 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 143360 + 7168), "l"(dout + ((long long)ip_tok_20 * 7168ll + (long long)(base + 3584))));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_21 = first + step;
    if (0 < n) {
        if (ip_tok_21 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 157696 + 0), "l"(v0 + ((long long)ip_tok_21 * 7168ll + (long long)base)));
        }
    }
    int ip_tok_22 = first + step;
    if (0 < n) {
        if (ip_tok_22 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 157696 + 7168), "l"(v0 + ((long long)ip_tok_22 * 7168ll + (long long)(base + 3584))));
        }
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
        ra_o = ((ra_o < 172032) ? ra_o : ra_o - 172032);
        unsigned int ra_a = my_at + ra_o;
        unsigned int tr_g = ra_a;
        asm volatile("cp.async.wait_group 11;");
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tr_g + 0));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[4])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 3]))
            : "r"(tr_g + 7168));
        unsigned int ra_o_0 = rb + 14336;
        ra_o_0 = ((ra_o_0 < 172032) ? ra_o_0 : ra_o_0 - 172032);
        unsigned int ra_a_0 = my_at + ra_o_0;
        unsigned int tr_v = ra_a_0;
        asm volatile("cp.async.wait_group 10;");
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
        int ip_tok_23 = t + step;
        if (1 < n) {
            if (ip_tok_23 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_g + 0), "l"(v1 + ((long long)ip_tok_23 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_24 = t + step;
        if (1 < n) {
            if (ip_tok_24 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_g + 7168), "l"(v1 + ((long long)ip_tok_24 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float vd_s = 0.0f;
        if (1 < n) {
            unsigned int ra_o_1 = rb + 28672;
            ra_o_1 = ((ra_o_1 < 172032) ? ra_o_1 : ra_o_1 - 172032);
            unsigned int ra_a_1 = my_at + ra_o_1;
            unsigned int vd_at = ra_a_1;
            asm volatile("cp.async.wait_group 10;");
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
        }
        q[1] = vd_s;
        float vd_s_0 = 0.0f;
        if (2 < n) {
            unsigned int ra_o_2 = rb + 43008;
            ra_o_2 = ((ra_o_2 < 172032) ? ra_o_2 : ra_o_2 - 172032);
            unsigned int ra_a_2 = my_at + ra_o_2;
            unsigned int vd_at_1 = ra_a_2;
            asm volatile("cp.async.wait_group 9;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_1 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_1 + 7168));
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
            float vd_c_1 = dc_s_1;
            vd_s_0 = vd_c_1;
        }
        q[2] = vd_s_0;
        float vd_s_1 = 0.0f;
        if (3 < n) {
            unsigned int ra_o_3 = rb + 57344;
            ra_o_3 = ((ra_o_3 < 172032) ? ra_o_3 : ra_o_3 - 172032);
            unsigned int ra_a_3 = my_at + ra_o_3;
            unsigned int vd_at_2 = ra_a_3;
            asm volatile("cp.async.wait_group 8;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_2 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_2 + 7168));
            float c4_s_5 = 0.0f;
            #pragma unroll
            for (int m_6 = 0; m_6 < 4; m_6++) {
                float _dot_12;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_12) : "r"(gw[m_6]), "r"(vw[m_6]), "f"(c4_s_5));
                c4_s_5 = _dot_12;
            }
            float dc_s_2 = c4_s_5;
            float c4_s_6 = 0.0f;
            #pragma unroll
            for (int m_7 = 0; m_7 < 4; m_7++) {
                float _dot_13;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_13) : "r"(gw[4 + m_7]), "r"(vw[4 + m_7]), "f"(c4_s_6));
                c4_s_6 = _dot_13;
            }
            float dc_c_3 = c4_s_6;
            float _add_14;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_14) : "f"(dc_s_2), "f"(dc_c_3));
            dc_s_2 = _add_14;
            float vd_c_2 = dc_s_2;
            vd_s_1 = vd_c_2;
        }
        q[3] = vd_s_1;
        float vd_s_2 = 0.0f;
        if (4 < n) {
            unsigned int ra_o_4 = rb + 71680;
            ra_o_4 = ((ra_o_4 < 172032) ? ra_o_4 : ra_o_4 - 172032);
            unsigned int ra_a_4 = my_at + ra_o_4;
            unsigned int vd_at_3 = ra_a_4;
            asm volatile("cp.async.wait_group 7;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_3 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_3 + 7168));
            float c4_s_7 = 0.0f;
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float _dot_15;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_15) : "r"(gw[m_8]), "r"(vw[m_8]), "f"(c4_s_7));
                c4_s_7 = _dot_15;
            }
            float dc_s_3 = c4_s_7;
            float c4_s_8 = 0.0f;
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float _dot_16;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_16) : "r"(gw[4 + m_9]), "r"(vw[4 + m_9]), "f"(c4_s_8));
                c4_s_8 = _dot_16;
            }
            float dc_c_4 = c4_s_8;
            float _add_17;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_17) : "f"(dc_s_3), "f"(dc_c_4));
            dc_s_3 = _add_17;
            float vd_c_3 = dc_s_3;
            vd_s_2 = vd_c_3;
        }
        q[4] = vd_s_2;
        int pf_upper = lane & 16;
        float pf_keep = ((pf_upper != 0) ? 0.0f : q[4]);
        float pf_send = ((pf_upper != 0) ? q[4] : 0.0f);
        float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, pf_send, 16);
        q[4] = pf_keep + _shfl_xor_sync_18;
        float vd_s_3 = 0.0f;
        if (5 < n) {
            unsigned int ra_o_5 = rb + 86016;
            ra_o_5 = ((ra_o_5 < 172032) ? ra_o_5 : ra_o_5 - 172032);
            unsigned int ra_a_5 = my_at + ra_o_5;
            unsigned int vd_at_4 = ra_a_5;
            asm volatile("cp.async.wait_group 6;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_4 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_4 + 7168));
            float c4_s_9 = 0.0f;
            #pragma unroll
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float _dot_19;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_19) : "r"(gw[m_10]), "r"(vw[m_10]), "f"(c4_s_9));
                c4_s_9 = _dot_19;
            }
            float dc_s_4 = c4_s_9;
            float c4_s_10 = 0.0f;
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float _dot_20;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_20) : "r"(gw[4 + m_11]), "r"(vw[4 + m_11]), "f"(c4_s_10));
                c4_s_10 = _dot_20;
            }
            float dc_c_5 = c4_s_10;
            float _add_21;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_21) : "f"(dc_s_4), "f"(dc_c_5));
            dc_s_4 = _add_21;
            float vd_c_4 = dc_s_4;
            vd_s_3 = vd_c_4;
        }
        int pf_upper_0 = lane & 16;
        float pf_keep_0 = ((pf_upper_0 != 0) ? vd_s_3 : q[0]);
        float pf_send_0 = ((pf_upper_0 != 0) ? q[0] : vd_s_3);
        float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, pf_send_0, 16);
        q[0] = pf_keep_0 + _shfl_xor_sync_22;
        float vd_s_4 = 0.0f;
        if (6 < n) {
            unsigned int ra_o_6 = rb + 100352;
            ra_o_6 = ((ra_o_6 < 172032) ? ra_o_6 : ra_o_6 - 172032);
            unsigned int ra_a_6 = my_at + ra_o_6;
            unsigned int vd_at_5 = ra_a_6;
            asm volatile("cp.async.wait_group 5;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_5 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_5 + 7168));
            float c4_s_11 = 0.0f;
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float _dot_23;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_23) : "r"(gw[m_12]), "r"(vw[m_12]), "f"(c4_s_11));
                c4_s_11 = _dot_23;
            }
            float dc_s_5 = c4_s_11;
            float c4_s_12 = 0.0f;
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float _dot_24;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_24) : "r"(gw[4 + m_13]), "r"(vw[4 + m_13]), "f"(c4_s_12));
                c4_s_12 = _dot_24;
            }
            float dc_c_6 = c4_s_12;
            float _add_25;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_25) : "f"(dc_s_5), "f"(dc_c_6));
            dc_s_5 = _add_25;
            float vd_c_5 = dc_s_5;
            vd_s_4 = vd_c_5;
        }
        int pf_upper_1 = lane & 16;
        float pf_keep_1 = ((pf_upper_1 != 0) ? vd_s_4 : q[1]);
        float pf_send_1 = ((pf_upper_1 != 0) ? q[1] : vd_s_4);
        float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, pf_send_1, 16);
        q[1] = pf_keep_1 + _shfl_xor_sync_26;
        float vd_s_5 = 0.0f;
        if (7 < n) {
            unsigned int ra_o_7 = rb + 114688;
            ra_o_7 = ((ra_o_7 < 172032) ? ra_o_7 : ra_o_7 - 172032);
            unsigned int ra_a_7 = my_at + ra_o_7;
            unsigned int vd_at_6 = ra_a_7;
            asm volatile("cp.async.wait_group 4;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_6 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_6 + 7168));
            float c4_s_13 = 0.0f;
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float _dot_27;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_27) : "r"(gw[m_14]), "r"(vw[m_14]), "f"(c4_s_13));
                c4_s_13 = _dot_27;
            }
            float dc_s_6 = c4_s_13;
            float c4_s_14 = 0.0f;
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float _dot_28;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_28) : "r"(gw[4 + m_15]), "r"(vw[4 + m_15]), "f"(c4_s_14));
                c4_s_14 = _dot_28;
            }
            float dc_c_7 = c4_s_14;
            float _add_29;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_29) : "f"(dc_s_6), "f"(dc_c_7));
            dc_s_6 = _add_29;
            float vd_c_6 = dc_s_6;
            vd_s_5 = vd_c_6;
        }
        int pf_upper_2 = lane & 16;
        float pf_keep_2 = ((pf_upper_2 != 0) ? vd_s_5 : q[2]);
        float pf_send_2 = ((pf_upper_2 != 0) ? q[2] : vd_s_5);
        float _shfl_xor_sync_30 = __shfl_xor_sync(0xFFFFFFFF, pf_send_2, 16);
        q[2] = pf_keep_2 + _shfl_xor_sync_30;
        float vd_s_6 = 0.0f;
        if (8 < n) {
            unsigned int ra_o_8 = rb + 129024;
            ra_o_8 = ((ra_o_8 < 172032) ? ra_o_8 : ra_o_8 - 172032);
            unsigned int ra_a_8 = my_at + ra_o_8;
            unsigned int vd_at_7 = ra_a_8;
            asm volatile("cp.async.wait_group 3;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_7 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(vd_at_7 + 7168));
            float c4_s_15 = 0.0f;
            #pragma unroll
            for (int m_16 = 0; m_16 < 4; m_16++) {
                float _dot_31;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_31) : "r"(gw[m_16]), "r"(vw[m_16]), "f"(c4_s_15));
                c4_s_15 = _dot_31;
            }
            float dc_s_7 = c4_s_15;
            float c4_s_16 = 0.0f;
            #pragma unroll
            for (int m_17 = 0; m_17 < 4; m_17++) {
                float _dot_32;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_32) : "r"(gw[4 + m_17]), "r"(vw[4 + m_17]), "f"(c4_s_16));
                c4_s_16 = _dot_32;
            }
            float dc_c_8 = c4_s_16;
            float _add_33;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_33) : "f"(dc_s_7), "f"(dc_c_8));
            dc_s_7 = _add_33;
            float vd_c_7 = dc_s_7;
            vd_s_6 = vd_c_7;
        }
        int pf_upper_3 = lane & 16;
        float pf_keep_3 = ((pf_upper_3 != 0) ? vd_s_6 : q[3]);
        float pf_send_3 = ((pf_upper_3 != 0) ? q[3] : vd_s_6);
        float _shfl_xor_sync_34 = __shfl_xor_sync(0xFFFFFFFF, pf_send_3, 16);
        q[3] = pf_keep_3 + _shfl_xor_sync_34;
        #pragma unroll
        for (int i_0 = 0; i_0 < 2; i_0++) {
            int ps_upper_0 = lane & 8;
            float ps_keep_0 = ((ps_upper_0 != 0) ? q[2 + i_0] : q[i_0]);
            float ps_send_0 = ((ps_upper_0 != 0) ? q[i_0] : q[2 + i_0]);
            float _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, ps_send_0, 8);
            q[i_0] = ps_keep_0 + _shfl_xor_sync_35;
        }
        #pragma unroll
        for (int i_1_1 = 0; i_1_1 < 1; i_1_1++) {
            int ps_upper_1 = lane & 4;
            float ps_keep_1 = ((ps_upper_1 != 0) ? q[1 + i_1_1] : q[i_1_1]);
            float ps_send_1 = ((ps_upper_1 != 0) ? q[i_1_1] : q[1 + i_1_1]);
            float _shfl_xor_sync_36 = __shfl_xor_sync(0xFFFFFFFF, ps_send_1, 4);
            q[i_1_1] = ps_keep_1 + _shfl_xor_sync_36;
        }
        float ps_own = q[0];
        float _shfl_xor_sync_37 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 2);
        ps_own = ps_own + _shfl_xor_sync_37;
        float _shfl_xor_sync_38 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 1);
        ps_own = ps_own + _shfl_xor_sync_38;
        float lg_word = ps_own;
        int lg_row = xs * 168;
        if ((lane & 3) == 0) {
            wtab[lg_row + warp * 12 + (lane >> 4) * 5 + (lane >> 2 & 3)] = lg_word;
        }
        float ps_own_0 = q[4];
        float _shfl_xor_sync_39 = __shfl_xor_sync(0xFFFFFFFF, ps_own_0, 8);
        ps_own_0 = ps_own_0 + _shfl_xor_sync_39;
        float _shfl_xor_sync_40 = __shfl_xor_sync(0xFFFFFFFF, ps_own_0, 4);
        ps_own_0 = ps_own_0 + _shfl_xor_sync_40;
        float _shfl_xor_sync_41 = __shfl_xor_sync(0xFFFFFFFF, ps_own_0, 2);
        ps_own_0 = ps_own_0 + _shfl_xor_sync_41;
        float _shfl_xor_sync_42 = __shfl_xor_sync(0xFFFFFFFF, ps_own_0, 1);
        ps_own_0 = ps_own_0 + _shfl_xor_sync_42;
        float lg_last = ps_own_0;
        if ((lane & 15) == 0) {
            wtab[lg_row + warp * 12 + (lane >> 4) * 5 + 4] = lg_last;
        }
        __syncthreads();
        alignas(8) float tr_w[14];
        #pragma unroll
        for (int wi = 0; wi < 14; wi++) {
            tr_w[wi] = wtab[lg_row + jl + wi * 12];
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
        float _shfl_sync_43 = __shfl_sync(0xFFFFFFFF, lg_dp, tr_c);
        float lg_q = lg_dp - _shfl_sync_43;
        float lg_pq = ((act != 0) ? mul_f32_rn_noftz(lg_p, lg_q) : 0.0f);
        float lg_S = lg_pq;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            lg_S += __shfl_xor_sync(0xFFFFFFFF, lg_S, offset);
        float lg_ds = lg_p * (lg_q - lg_S);
        ga[0] = lg_p;
        ga[1] = lg_ds * lg_r;
        float _fdiv_44 = __fdiv_rn(lg_ds * st[2] * (lg_r * lg_r * lg_r), 7168.0f);
        ga[2] = _fdiv_44;
        #pragma unroll
        for (int i_6 = 0; i_6 < 16; i_6++) {
            tk_w[i_6] = 0.0f;
        }
        unsigned int ra_o_9 = rb + 14336;
        ra_o_9 = ((ra_o_9 < 172032) ? ra_o_9 : ra_o_9 - 172032);
        unsigned int ra_a_9 = my_at + ra_o_9;
        unsigned int tr_at_0 = ra_a_9;
        if (0 < n) {
            float _shfl_sync_45 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_45;
            float _shfl_sync_46 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_46;
            float _shfl_sync_48 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_47;
            asm("neg.f32 %0, %1;" : "=f"(_neg_47) : "f"(_shfl_sync_48));
            pj4[2] = _neg_47;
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
            for (int m_18 = 0; m_18 < 4; m_18++) {
                float2 ds_v = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_18]));
                float2 ds_g = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_18]));
                float2 ds_wv = make_float2(wf[2 * m_18], wf[2 * m_18 + 1]);
                float2 ds_o = fma_f32x2_rn_noftz(ds_b2, ds_v, fma_f32x2_rn_noftz(ds_p2, ds_g, mul_f32x2_noftz(ds_a2, ds_wv)));
                float2 ds_t = fma_f32x2_rn_noftz(ds_a2, ds_v, make_float2(tk_w[2 * m_18], tk_w[2 * m_18 + 1]));
                ds_dv[2 * m_18] = ds_o.x;
                tk_w[2 * m_18] = ds_t.x;
                ds_dv[2 * m_18 + 1] = ds_o.y;
                tk_w[2 * m_18 + 1] = ds_t.y;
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
            for (int m_19 = 0; m_19 < 4; m_19++) {
                float2 ds_v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_19]));
                float2 ds_g_1 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_19]));
                float2 ds_wv_1 = make_float2(wf[8 + 2 * m_19], wf[8 + 2 * m_19 + 1]);
                float2 ds_o_1 = fma_f32x2_rn_noftz(ds_b2_0, ds_v_1, fma_f32x2_rn_noftz(ds_p2_0, ds_g_1, mul_f32x2_noftz(ds_a2_0, ds_wv_1)));
                float2 ds_t_1 = fma_f32x2_rn_noftz(ds_a2_0, ds_v_1, make_float2(tk_w[8 + 2 * m_19], tk_w[8 + 2 * m_19 + 1]));
                ds_dv_0[2 * m_19] = ds_o_1.x;
                tk_w[8 + 2 * m_19] = ds_t_1.x;
                ds_dv_0[2 * m_19 + 1] = ds_o_1.y;
                tk_w[8 + 2 * m_19 + 1] = ds_t_1.y;
            }
            alignas(8) unsigned int ss_packed_0[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_0[_lp*2 + 0], ds_dv_0[_lp*2+1 + 0]));
                ss_packed_0[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_0)[0];
        }
        int ip_tok_25 = t + step;
        if (2 < n) {
            if (ip_tok_25 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_0 + 0), "l"(v2 + ((long long)ip_tok_25 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_26 = t + step;
        if (2 < n) {
            if (ip_tok_26 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_0 + 7168), "l"(v2 + ((long long)ip_tok_26 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_10 = rb + 28672;
        ra_o_10 = ((ra_o_10 < 172032) ? ra_o_10 : ra_o_10 - 172032);
        unsigned int ra_a_10 = my_at + ra_o_10;
        unsigned int tr_at_1 = ra_a_10;
        if (1 < n) {
            float _shfl_sync_49 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_49;
            float _shfl_sync_50 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_50;
            float _shfl_sync_52 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_51;
            asm("neg.f32 %0, %1;" : "=f"(_neg_51) : "f"(_shfl_sync_52));
            pj4[2] = _neg_51;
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
            for (int m_20 = 0; m_20 < 4; m_20++) {
                float2 ds_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_20]));
                float2 ds_g_2 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_20]));
                float2 ds_wv_2 = make_float2(wf[2 * m_20], wf[2 * m_20 + 1]);
                float2 ds_o_2 = fma_f32x2_rn_noftz(ds_b2_1, ds_v_2, fma_f32x2_rn_noftz(ds_p2_1, ds_g_2, mul_f32x2_noftz(ds_a2_1, ds_wv_2)));
                float2 ds_t_2 = fma_f32x2_rn_noftz(ds_a2_1, ds_v_2, make_float2(tk_w[2 * m_20], tk_w[2 * m_20 + 1]));
                ds_dv_1[2 * m_20] = ds_o_2.x;
                tk_w[2 * m_20] = ds_t_2.x;
                ds_dv_1[2 * m_20 + 1] = ds_o_2.y;
                tk_w[2 * m_20 + 1] = ds_t_2.y;
            }
            alignas(8) unsigned int ss_packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_1[_lp*2 + 0], ds_dv_1[_lp*2+1 + 0]));
                ss_packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_1)[0];
            float2 ds_p2_1_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_1_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_1_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_1_1[8];
            #pragma unroll
            for (int m_21 = 0; m_21 < 4; m_21++) {
                float2 ds_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_21]));
                float2 ds_g_3 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_21]));
                float2 ds_wv_3 = make_float2(wf[8 + 2 * m_21], wf[8 + 2 * m_21 + 1]);
                float2 ds_o_3 = fma_f32x2_rn_noftz(ds_b2_1_1, ds_v_3, fma_f32x2_rn_noftz(ds_p2_1_1, ds_g_3, mul_f32x2_noftz(ds_a2_1_1, ds_wv_3)));
                float2 ds_t_3 = fma_f32x2_rn_noftz(ds_a2_1_1, ds_v_3, make_float2(tk_w[8 + 2 * m_21], tk_w[8 + 2 * m_21 + 1]));
                ds_dv_1_1[2 * m_21] = ds_o_3.x;
                tk_w[8 + 2 * m_21] = ds_t_3.x;
                ds_dv_1_1[2 * m_21 + 1] = ds_o_3.y;
                tk_w[8 + 2 * m_21 + 1] = ds_t_3.y;
            }
            alignas(8) unsigned int ss_packed_1_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_1_1[_lp*2 + 0], ds_dv_1_1[_lp*2+1 + 0]));
                ss_packed_1_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_1_1)[0];
        }
        int ip_tok_27 = t + step;
        if (3 < n) {
            if (ip_tok_27 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_1 + 0), "l"(v3 + ((long long)ip_tok_27 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_28 = t + step;
        if (3 < n) {
            if (ip_tok_28 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_1 + 7168), "l"(v3 + ((long long)ip_tok_28 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_11 = rb + 43008;
        ra_o_11 = ((ra_o_11 < 172032) ? ra_o_11 : ra_o_11 - 172032);
        unsigned int ra_a_11 = my_at + ra_o_11;
        unsigned int tr_at_2 = ra_a_11;
        if (2 < n) {
            float _shfl_sync_53 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_53;
            float _shfl_sync_54 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_54;
            float _shfl_sync_56 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_55;
            asm("neg.f32 %0, %1;" : "=f"(_neg_55) : "f"(_shfl_sync_56));
            pj4[2] = _neg_55;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_2 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_2 + 7168));
            float2 ds_p2_2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_2[8];
            #pragma unroll
            for (int m_22 = 0; m_22 < 4; m_22++) {
                float2 ds_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_22]));
                float2 ds_g_4 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_22]));
                float2 ds_wv_4 = make_float2(wf[2 * m_22], wf[2 * m_22 + 1]);
                float2 ds_o_4 = fma_f32x2_rn_noftz(ds_b2_2, ds_v_4, fma_f32x2_rn_noftz(ds_p2_2, ds_g_4, mul_f32x2_noftz(ds_a2_2, ds_wv_4)));
                float2 ds_t_4 = fma_f32x2_rn_noftz(ds_a2_2, ds_v_4, make_float2(tk_w[2 * m_22], tk_w[2 * m_22 + 1]));
                ds_dv_2[2 * m_22] = ds_o_4.x;
                tk_w[2 * m_22] = ds_t_4.x;
                ds_dv_2[2 * m_22 + 1] = ds_o_4.y;
                tk_w[2 * m_22 + 1] = ds_t_4.y;
            }
            alignas(8) unsigned int ss_packed_2[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_2[_lp*2 + 0], ds_dv_2[_lp*2+1 + 0]));
                ss_packed_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_2)[0];
            float2 ds_p2_2_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_2_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_2_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_2_1[8];
            #pragma unroll
            for (int m_23 = 0; m_23 < 4; m_23++) {
                float2 ds_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_23]));
                float2 ds_g_5 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_23]));
                float2 ds_wv_5 = make_float2(wf[8 + 2 * m_23], wf[8 + 2 * m_23 + 1]);
                float2 ds_o_5 = fma_f32x2_rn_noftz(ds_b2_2_1, ds_v_5, fma_f32x2_rn_noftz(ds_p2_2_1, ds_g_5, mul_f32x2_noftz(ds_a2_2_1, ds_wv_5)));
                float2 ds_t_5 = fma_f32x2_rn_noftz(ds_a2_2_1, ds_v_5, make_float2(tk_w[8 + 2 * m_23], tk_w[8 + 2 * m_23 + 1]));
                ds_dv_2_1[2 * m_23] = ds_o_5.x;
                tk_w[8 + 2 * m_23] = ds_t_5.x;
                ds_dv_2_1[2 * m_23 + 1] = ds_o_5.y;
                tk_w[8 + 2 * m_23 + 1] = ds_t_5.y;
            }
            alignas(8) unsigned int ss_packed_2_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_2_1[_lp*2 + 0], ds_dv_2_1[_lp*2+1 + 0]));
                ss_packed_2_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_2_1)[0];
        }
        int ip_tok_29 = t + step;
        if (4 < n) {
            if (ip_tok_29 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_2 + 0), "l"(v4 + ((long long)ip_tok_29 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_30 = t + step;
        if (4 < n) {
            if (ip_tok_30 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_2 + 7168), "l"(v4 + ((long long)ip_tok_30 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_12 = rb + 57344;
        ra_o_12 = ((ra_o_12 < 172032) ? ra_o_12 : ra_o_12 - 172032);
        unsigned int ra_a_12 = my_at + ra_o_12;
        unsigned int tr_at_3 = ra_a_12;
        if (3 < n) {
            float _shfl_sync_57 = __shfl_sync(0xFFFFFFFF, ga[0], 3);
            pj4[0] = _shfl_sync_57;
            float _shfl_sync_58 = __shfl_sync(0xFFFFFFFF, ga[1], 3);
            pj4[1] = _shfl_sync_58;
            float _shfl_sync_60 = __shfl_sync(0xFFFFFFFF, ga[2], 3);
            float _neg_59;
            asm("neg.f32 %0, %1;" : "=f"(_neg_59) : "f"(_shfl_sync_60));
            pj4[2] = _neg_59;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_3 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_3 + 7168));
            float2 ds_p2_3 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_3 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_3 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_3[8];
            #pragma unroll
            for (int m_24 = 0; m_24 < 4; m_24++) {
                float2 ds_v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_24]));
                float2 ds_g_6 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_24]));
                float2 ds_wv_6 = make_float2(wf[2 * m_24], wf[2 * m_24 + 1]);
                float2 ds_o_6 = fma_f32x2_rn_noftz(ds_b2_3, ds_v_6, fma_f32x2_rn_noftz(ds_p2_3, ds_g_6, mul_f32x2_noftz(ds_a2_3, ds_wv_6)));
                float2 ds_t_6 = fma_f32x2_rn_noftz(ds_a2_3, ds_v_6, make_float2(tk_w[2 * m_24], tk_w[2 * m_24 + 1]));
                ds_dv_3[2 * m_24] = ds_o_6.x;
                tk_w[2 * m_24] = ds_t_6.x;
                ds_dv_3[2 * m_24 + 1] = ds_o_6.y;
                tk_w[2 * m_24 + 1] = ds_t_6.y;
            }
            alignas(8) unsigned int ss_packed_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_3[_lp*2 + 0], ds_dv_3[_lp*2+1 + 0]));
                ss_packed_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_3)[0];
            float2 ds_p2_3_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_3_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_3_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_3_1[8];
            #pragma unroll
            for (int m_25 = 0; m_25 < 4; m_25++) {
                float2 ds_v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_25]));
                float2 ds_g_7 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_25]));
                float2 ds_wv_7 = make_float2(wf[8 + 2 * m_25], wf[8 + 2 * m_25 + 1]);
                float2 ds_o_7 = fma_f32x2_rn_noftz(ds_b2_3_1, ds_v_7, fma_f32x2_rn_noftz(ds_p2_3_1, ds_g_7, mul_f32x2_noftz(ds_a2_3_1, ds_wv_7)));
                float2 ds_t_7 = fma_f32x2_rn_noftz(ds_a2_3_1, ds_v_7, make_float2(tk_w[8 + 2 * m_25], tk_w[8 + 2 * m_25 + 1]));
                ds_dv_3_1[2 * m_25] = ds_o_7.x;
                tk_w[8 + 2 * m_25] = ds_t_7.x;
                ds_dv_3_1[2 * m_25 + 1] = ds_o_7.y;
                tk_w[8 + 2 * m_25 + 1] = ds_t_7.y;
            }
            alignas(8) unsigned int ss_packed_3_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_3_1[_lp*2 + 0], ds_dv_3_1[_lp*2+1 + 0]));
                ss_packed_3_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_3_1)[0];
        }
        int ip_tok_31 = t + step;
        if (5 < n) {
            if (ip_tok_31 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_3 + 0), "l"(v5 + ((long long)ip_tok_31 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_32 = t + step;
        if (5 < n) {
            if (ip_tok_32 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_3 + 7168), "l"(v5 + ((long long)ip_tok_32 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_13 = rb + 71680;
        ra_o_13 = ((ra_o_13 < 172032) ? ra_o_13 : ra_o_13 - 172032);
        unsigned int ra_a_13 = my_at + ra_o_13;
        unsigned int tr_at_4 = ra_a_13;
        if (4 < n) {
            float _shfl_sync_61 = __shfl_sync(0xFFFFFFFF, ga[0], 4);
            pj4[0] = _shfl_sync_61;
            float _shfl_sync_62 = __shfl_sync(0xFFFFFFFF, ga[1], 4);
            pj4[1] = _shfl_sync_62;
            float _shfl_sync_64 = __shfl_sync(0xFFFFFFFF, ga[2], 4);
            float _neg_63;
            asm("neg.f32 %0, %1;" : "=f"(_neg_63) : "f"(_shfl_sync_64));
            pj4[2] = _neg_63;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_4 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_4 + 7168));
            float2 ds_p2_4 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_4 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_4 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_4[8];
            #pragma unroll
            for (int m_26 = 0; m_26 < 4; m_26++) {
                float2 ds_v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_26]));
                float2 ds_g_8 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_26]));
                float2 ds_wv_8 = make_float2(wf[2 * m_26], wf[2 * m_26 + 1]);
                float2 ds_o_8 = fma_f32x2_rn_noftz(ds_b2_4, ds_v_8, fma_f32x2_rn_noftz(ds_p2_4, ds_g_8, mul_f32x2_noftz(ds_a2_4, ds_wv_8)));
                float2 ds_t_8 = fma_f32x2_rn_noftz(ds_a2_4, ds_v_8, make_float2(tk_w[2 * m_26], tk_w[2 * m_26 + 1]));
                ds_dv_4[2 * m_26] = ds_o_8.x;
                tk_w[2 * m_26] = ds_t_8.x;
                ds_dv_4[2 * m_26 + 1] = ds_o_8.y;
                tk_w[2 * m_26 + 1] = ds_t_8.y;
            }
            alignas(8) unsigned int ss_packed_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_4[_lp*2 + 0], ds_dv_4[_lp*2+1 + 0]));
                ss_packed_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv4 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_4)[0];
            float2 ds_p2_4_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_4_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_4_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_4_1[8];
            #pragma unroll
            for (int m_27 = 0; m_27 < 4; m_27++) {
                float2 ds_v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_27]));
                float2 ds_g_9 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_27]));
                float2 ds_wv_9 = make_float2(wf[8 + 2 * m_27], wf[8 + 2 * m_27 + 1]);
                float2 ds_o_9 = fma_f32x2_rn_noftz(ds_b2_4_1, ds_v_9, fma_f32x2_rn_noftz(ds_p2_4_1, ds_g_9, mul_f32x2_noftz(ds_a2_4_1, ds_wv_9)));
                float2 ds_t_9 = fma_f32x2_rn_noftz(ds_a2_4_1, ds_v_9, make_float2(tk_w[8 + 2 * m_27], tk_w[8 + 2 * m_27 + 1]));
                ds_dv_4_1[2 * m_27] = ds_o_9.x;
                tk_w[8 + 2 * m_27] = ds_t_9.x;
                ds_dv_4_1[2 * m_27 + 1] = ds_o_9.y;
                tk_w[8 + 2 * m_27 + 1] = ds_t_9.y;
            }
            alignas(8) unsigned int ss_packed_4_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_4_1[_lp*2 + 0], ds_dv_4_1[_lp*2+1 + 0]));
                ss_packed_4_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv4 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_4_1)[0];
        }
        int ip_tok_33 = t + step;
        if (6 < n) {
            if (ip_tok_33 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_4 + 0), "l"(v6 + ((long long)ip_tok_33 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_34 = t + step;
        if (6 < n) {
            if (ip_tok_34 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_4 + 7168), "l"(v6 + ((long long)ip_tok_34 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_14 = rb + 86016;
        ra_o_14 = ((ra_o_14 < 172032) ? ra_o_14 : ra_o_14 - 172032);
        unsigned int ra_a_14 = my_at + ra_o_14;
        unsigned int tr_at_5 = ra_a_14;
        if (5 < n) {
            float _shfl_sync_65 = __shfl_sync(0xFFFFFFFF, ga[0], 5);
            pj4[0] = _shfl_sync_65;
            float _shfl_sync_66 = __shfl_sync(0xFFFFFFFF, ga[1], 5);
            pj4[1] = _shfl_sync_66;
            float _shfl_sync_68 = __shfl_sync(0xFFFFFFFF, ga[2], 5);
            float _neg_67;
            asm("neg.f32 %0, %1;" : "=f"(_neg_67) : "f"(_shfl_sync_68));
            pj4[2] = _neg_67;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_5 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_5 + 7168));
            float2 ds_p2_5 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_5 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_5 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_5[8];
            #pragma unroll
            for (int m_28 = 0; m_28 < 4; m_28++) {
                float2 ds_v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_28]));
                float2 ds_g_10 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_28]));
                float2 ds_wv_10 = make_float2(wf[2 * m_28], wf[2 * m_28 + 1]);
                float2 ds_o_10 = fma_f32x2_rn_noftz(ds_b2_5, ds_v_10, fma_f32x2_rn_noftz(ds_p2_5, ds_g_10, mul_f32x2_noftz(ds_a2_5, ds_wv_10)));
                float2 ds_t_10 = fma_f32x2_rn_noftz(ds_a2_5, ds_v_10, make_float2(tk_w[2 * m_28], tk_w[2 * m_28 + 1]));
                ds_dv_5[2 * m_28] = ds_o_10.x;
                tk_w[2 * m_28] = ds_t_10.x;
                ds_dv_5[2 * m_28 + 1] = ds_o_10.y;
                tk_w[2 * m_28 + 1] = ds_t_10.y;
            }
            alignas(8) unsigned int ss_packed_5[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_5[_lp*2 + 0], ds_dv_5[_lp*2+1 + 0]));
                ss_packed_5[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv5 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_5)[0];
            float2 ds_p2_5_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_5_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_5_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_5_1[8];
            #pragma unroll
            for (int m_29 = 0; m_29 < 4; m_29++) {
                float2 ds_v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_29]));
                float2 ds_g_11 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_29]));
                float2 ds_wv_11 = make_float2(wf[8 + 2 * m_29], wf[8 + 2 * m_29 + 1]);
                float2 ds_o_11 = fma_f32x2_rn_noftz(ds_b2_5_1, ds_v_11, fma_f32x2_rn_noftz(ds_p2_5_1, ds_g_11, mul_f32x2_noftz(ds_a2_5_1, ds_wv_11)));
                float2 ds_t_11 = fma_f32x2_rn_noftz(ds_a2_5_1, ds_v_11, make_float2(tk_w[8 + 2 * m_29], tk_w[8 + 2 * m_29 + 1]));
                ds_dv_5_1[2 * m_29] = ds_o_11.x;
                tk_w[8 + 2 * m_29] = ds_t_11.x;
                ds_dv_5_1[2 * m_29 + 1] = ds_o_11.y;
                tk_w[8 + 2 * m_29 + 1] = ds_t_11.y;
            }
            alignas(8) unsigned int ss_packed_5_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_5_1[_lp*2 + 0], ds_dv_5_1[_lp*2+1 + 0]));
                ss_packed_5_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv5 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_5_1)[0];
        }
        int ip_tok_35 = t + step;
        if (7 < n) {
            if (ip_tok_35 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_5 + 0), "l"(v7 + ((long long)ip_tok_35 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_36 = t + step;
        if (7 < n) {
            if (ip_tok_36 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_5 + 7168), "l"(v7 + ((long long)ip_tok_36 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_15 = rb + 100352;
        ra_o_15 = ((ra_o_15 < 172032) ? ra_o_15 : ra_o_15 - 172032);
        unsigned int ra_a_15 = my_at + ra_o_15;
        unsigned int tr_at_6 = ra_a_15;
        if (6 < n) {
            float _shfl_sync_69 = __shfl_sync(0xFFFFFFFF, ga[0], 6);
            pj4[0] = _shfl_sync_69;
            float _shfl_sync_70 = __shfl_sync(0xFFFFFFFF, ga[1], 6);
            pj4[1] = _shfl_sync_70;
            float _shfl_sync_72 = __shfl_sync(0xFFFFFFFF, ga[2], 6);
            float _neg_71;
            asm("neg.f32 %0, %1;" : "=f"(_neg_71) : "f"(_shfl_sync_72));
            pj4[2] = _neg_71;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_6 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_6 + 7168));
            float2 ds_p2_6 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_6 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_6 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_6[8];
            #pragma unroll
            for (int m_30 = 0; m_30 < 4; m_30++) {
                float2 ds_v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_30]));
                float2 ds_g_12 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_30]));
                float2 ds_wv_12 = make_float2(wf[2 * m_30], wf[2 * m_30 + 1]);
                float2 ds_o_12 = fma_f32x2_rn_noftz(ds_b2_6, ds_v_12, fma_f32x2_rn_noftz(ds_p2_6, ds_g_12, mul_f32x2_noftz(ds_a2_6, ds_wv_12)));
                float2 ds_t_12 = fma_f32x2_rn_noftz(ds_a2_6, ds_v_12, make_float2(tk_w[2 * m_30], tk_w[2 * m_30 + 1]));
                ds_dv_6[2 * m_30] = ds_o_12.x;
                tk_w[2 * m_30] = ds_t_12.x;
                ds_dv_6[2 * m_30 + 1] = ds_o_12.y;
                tk_w[2 * m_30 + 1] = ds_t_12.y;
            }
            alignas(8) unsigned int ss_packed_6[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_6[_lp*2 + 0], ds_dv_6[_lp*2+1 + 0]));
                ss_packed_6[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv6 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_6)[0];
            float2 ds_p2_6_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_6_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_6_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_6_1[8];
            #pragma unroll
            for (int m_31 = 0; m_31 < 4; m_31++) {
                float2 ds_v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_31]));
                float2 ds_g_13 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_31]));
                float2 ds_wv_13 = make_float2(wf[8 + 2 * m_31], wf[8 + 2 * m_31 + 1]);
                float2 ds_o_13 = fma_f32x2_rn_noftz(ds_b2_6_1, ds_v_13, fma_f32x2_rn_noftz(ds_p2_6_1, ds_g_13, mul_f32x2_noftz(ds_a2_6_1, ds_wv_13)));
                float2 ds_t_13 = fma_f32x2_rn_noftz(ds_a2_6_1, ds_v_13, make_float2(tk_w[8 + 2 * m_31], tk_w[8 + 2 * m_31 + 1]));
                ds_dv_6_1[2 * m_31] = ds_o_13.x;
                tk_w[8 + 2 * m_31] = ds_t_13.x;
                ds_dv_6_1[2 * m_31 + 1] = ds_o_13.y;
                tk_w[8 + 2 * m_31 + 1] = ds_t_13.y;
            }
            alignas(8) unsigned int ss_packed_6_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_6_1[_lp*2 + 0], ds_dv_6_1[_lp*2+1 + 0]));
                ss_packed_6_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv6 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_6_1)[0];
        }
        int ip_tok_37 = t + step;
        if (8 < n) {
            if (ip_tok_37 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_6 + 0), "l"(v8 + ((long long)ip_tok_37 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_38 = t + step;
        if (8 < n) {
            if (ip_tok_38 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_6 + 7168), "l"(v8 + ((long long)ip_tok_38 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_16 = rb + 114688;
        ra_o_16 = ((ra_o_16 < 172032) ? ra_o_16 : ra_o_16 - 172032);
        unsigned int ra_a_16 = my_at + ra_o_16;
        unsigned int tr_at_7 = ra_a_16;
        if (7 < n) {
            float _shfl_sync_73 = __shfl_sync(0xFFFFFFFF, ga[0], 7);
            pj4[0] = _shfl_sync_73;
            float _shfl_sync_74 = __shfl_sync(0xFFFFFFFF, ga[1], 7);
            pj4[1] = _shfl_sync_74;
            float _shfl_sync_76 = __shfl_sync(0xFFFFFFFF, ga[2], 7);
            float _neg_75;
            asm("neg.f32 %0, %1;" : "=f"(_neg_75) : "f"(_shfl_sync_76));
            pj4[2] = _neg_75;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_7 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_7 + 7168));
            float2 ds_p2_7 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_7 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_7 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_7[8];
            #pragma unroll
            for (int m_32 = 0; m_32 < 4; m_32++) {
                float2 ds_v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_32]));
                float2 ds_g_14 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_32]));
                float2 ds_wv_14 = make_float2(wf[2 * m_32], wf[2 * m_32 + 1]);
                float2 ds_o_14 = fma_f32x2_rn_noftz(ds_b2_7, ds_v_14, fma_f32x2_rn_noftz(ds_p2_7, ds_g_14, mul_f32x2_noftz(ds_a2_7, ds_wv_14)));
                float2 ds_t_14 = fma_f32x2_rn_noftz(ds_a2_7, ds_v_14, make_float2(tk_w[2 * m_32], tk_w[2 * m_32 + 1]));
                ds_dv_7[2 * m_32] = ds_o_14.x;
                tk_w[2 * m_32] = ds_t_14.x;
                ds_dv_7[2 * m_32 + 1] = ds_o_14.y;
                tk_w[2 * m_32 + 1] = ds_t_14.y;
            }
            alignas(8) unsigned int ss_packed_7[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_7[_lp*2 + 0], ds_dv_7[_lp*2+1 + 0]));
                ss_packed_7[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv7 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_7)[0];
            float2 ds_p2_7_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_7_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_7_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_7_1[8];
            #pragma unroll
            for (int m_33 = 0; m_33 < 4; m_33++) {
                float2 ds_v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_33]));
                float2 ds_g_15 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_33]));
                float2 ds_wv_15 = make_float2(wf[8 + 2 * m_33], wf[8 + 2 * m_33 + 1]);
                float2 ds_o_15 = fma_f32x2_rn_noftz(ds_b2_7_1, ds_v_15, fma_f32x2_rn_noftz(ds_p2_7_1, ds_g_15, mul_f32x2_noftz(ds_a2_7_1, ds_wv_15)));
                float2 ds_t_15 = fma_f32x2_rn_noftz(ds_a2_7_1, ds_v_15, make_float2(tk_w[8 + 2 * m_33], tk_w[8 + 2 * m_33 + 1]));
                ds_dv_7_1[2 * m_33] = ds_o_15.x;
                tk_w[8 + 2 * m_33] = ds_t_15.x;
                ds_dv_7_1[2 * m_33 + 1] = ds_o_15.y;
                tk_w[8 + 2 * m_33 + 1] = ds_t_15.y;
            }
            alignas(8) unsigned int ss_packed_7_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_7_1[_lp*2 + 0], ds_dv_7_1[_lp*2+1 + 0]));
                ss_packed_7_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv7 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_7_1)[0];
        }
        int ip_tok_39 = t + 2 * step;
        if (ip_tok_39 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tr_at_7 + 0), "l"(dout + ((long long)ip_tok_39 * 7168ll + (long long)base)));
        }
        int ip_tok_40 = t + 2 * step;
        if (ip_tok_40 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tr_at_7 + 7168), "l"(dout + ((long long)ip_tok_40 * 7168ll + (long long)(base + 3584))));
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_17 = rb + 129024;
        ra_o_17 = ((ra_o_17 < 172032) ? ra_o_17 : ra_o_17 - 172032);
        unsigned int ra_a_17 = my_at + ra_o_17;
        unsigned int tr_at_8 = ra_a_17;
        if (8 < n) {
            float _shfl_sync_77 = __shfl_sync(0xFFFFFFFF, ga[0], 8);
            pj4[0] = _shfl_sync_77;
            float _shfl_sync_78 = __shfl_sync(0xFFFFFFFF, ga[1], 8);
            pj4[1] = _shfl_sync_78;
            float _shfl_sync_80 = __shfl_sync(0xFFFFFFFF, ga[2], 8);
            float _neg_79;
            asm("neg.f32 %0, %1;" : "=f"(_neg_79) : "f"(_shfl_sync_80));
            pj4[2] = _neg_79;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_8 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(tr_at_8 + 7168));
            float2 ds_p2_8 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_8 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_8 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_8[8];
            #pragma unroll
            for (int m_34 = 0; m_34 < 4; m_34++) {
                float2 ds_v_16 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_34]));
                float2 ds_g_16 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_34]));
                float2 ds_wv_16 = make_float2(wf[2 * m_34], wf[2 * m_34 + 1]);
                float2 ds_o_16 = fma_f32x2_rn_noftz(ds_b2_8, ds_v_16, fma_f32x2_rn_noftz(ds_p2_8, ds_g_16, mul_f32x2_noftz(ds_a2_8, ds_wv_16)));
                float2 ds_t_16 = fma_f32x2_rn_noftz(ds_a2_8, ds_v_16, make_float2(tk_w[2 * m_34], tk_w[2 * m_34 + 1]));
                ds_dv_8[2 * m_34] = ds_o_16.x;
                tk_w[2 * m_34] = ds_t_16.x;
                ds_dv_8[2 * m_34 + 1] = ds_o_16.y;
                tk_w[2 * m_34 + 1] = ds_t_16.y;
            }
            alignas(8) unsigned int ss_packed_8[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_8[_lp*2 + 0], ds_dv_8[_lp*2+1 + 0]));
                ss_packed_8[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv8 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_8)[0];
            float2 ds_p2_8_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_8_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_8_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_8_1[8];
            #pragma unroll
            for (int m_35 = 0; m_35 < 4; m_35++) {
                float2 ds_v_17 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_35]));
                float2 ds_g_17 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_35]));
                float2 ds_wv_17 = make_float2(wf[8 + 2 * m_35], wf[8 + 2 * m_35 + 1]);
                float2 ds_o_17 = fma_f32x2_rn_noftz(ds_b2_8_1, ds_v_17, fma_f32x2_rn_noftz(ds_p2_8_1, ds_g_17, mul_f32x2_noftz(ds_a2_8_1, ds_wv_17)));
                float2 ds_t_17 = fma_f32x2_rn_noftz(ds_a2_8_1, ds_v_17, make_float2(tk_w[8 + 2 * m_35], tk_w[8 + 2 * m_35 + 1]));
                ds_dv_8_1[2 * m_35] = ds_o_17.x;
                tk_w[8 + 2 * m_35] = ds_t_17.x;
                ds_dv_8_1[2 * m_35 + 1] = ds_o_17.y;
                tk_w[8 + 2 * m_35 + 1] = ds_t_17.y;
            }
            alignas(8) unsigned int ss_packed_8_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_8_1[_lp*2 + 0], ds_dv_8_1[_lp*2+1 + 0]));
                ss_packed_8_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv8 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_8_1)[0];
        }
        int ip_tok_41 = t + 2 * step;
        if (0 < n) {
            if (ip_tok_41 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_8 + 0), "l"(v0 + ((long long)ip_tok_41 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_42 = t + 2 * step;
        if (0 < n) {
            if (ip_tok_42 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_8 + 7168), "l"(v0 + ((long long)ip_tok_42 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        #pragma unroll
        for (int i_7 = 0; i_7 < 16; i_7++) {
            float _add_81;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_81) : "f"(blk[i_7]), "f"(tk_w[i_7]));
            blk[i_7] = _add_81;
        }
        nblk = nblk + 1;
        if (nblk == 64) {
            #pragma unroll
            for (int i_8 = 0; i_8 < 16; i_8++) {
                float _add_82;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_82) : "f"(tot[i_8]), "f"(blk[i_8]));
                tot[i_8] = _add_82;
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
        rb = rb + 143360;
        rb = ((rb < 172032) ? rb : rb - 172032);
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #pragma unroll
    for (int i_11 = 0; i_11 < 16; i_11++) {
        float _add_83;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_83) : "f"(tot[i_11]), "f"(blk[i_11]));
        tot[i_11] = _add_83;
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
