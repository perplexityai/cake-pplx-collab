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

__global__ __launch_bounds__(896, LAUNCH_MIN_BLOCKS) void
kernel_cake_attn_res_det_train_888ba5c14b229333c6d3(__nv_bfloat16* __restrict__ dout, __nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, __nv_bfloat16* __restrict__ dv0, __nv_bfloat16* __restrict__ dv1, __nv_bfloat16* __restrict__ dv2, __nv_bfloat16* __restrict__ dv3, __nv_bfloat16* __restrict__ dv4, __nv_bfloat16* __restrict__ dv5, __nv_bfloat16* __restrict__ dv6, __nv_bfloat16* __restrict__ dv7, __nv_bfloat16* __restrict__ dv8, float* __restrict__ dw_rows, int T, int n)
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
    unsigned int* stg = reinterpret_cast<unsigned int*>(smem_raw + 1792);
    const int stage_addr = smem + 1792;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (5) ? (lane) : (5));
    int act = ((lane < n) ? 1 : 0);
    unsigned int my_at = stage_addr + (unsigned int)(16 * tid);
    alignas(8) unsigned int gw[4];
    alignas(8) unsigned int vw[4];
    alignas(8) float gf[8];
    alignas(8) float tk_w[8];
    alignas(8) float st[3];
    alignas(8) float sn[3];
    alignas(8) float ga[3];
    alignas(8) float pj4[4];
    alignas(8) float q[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        q[i] = 0.0f;
    }
    alignas(8) float blk[8];
    #pragma unroll
    for (int i_1 = 0; i_1 < 8; i_1++) {
        blk[i_1] = 0.0f;
    }
    alignas(8) float f4[4];
    int nclosed = 0;
    int nblk = 0;
    int xs = 0;
    unsigned int rb = 0;
    alignas(8) float wf[8];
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
    int ip_tok = first;
    if (ip_tok < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 0 + 0), "l"(dout + ((long long)ip_tok * 7168ll + (long long)base)));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_0 = first;
    if (0 < n) {
        if (ip_tok_0 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 14336 + 0), "l"(v0 + ((long long)ip_tok_0 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_1 = first;
    if (1 < n) {
        if (ip_tok_1 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 28672 + 0), "l"(v1 + ((long long)ip_tok_1 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_2 = first;
    if (2 < n) {
        if (ip_tok_2 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 43008 + 0), "l"(v2 + ((long long)ip_tok_2 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_3 = first;
    if (3 < n) {
        if (ip_tok_3 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 57344 + 0), "l"(v3 + ((long long)ip_tok_3 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_4 = first;
    if (4 < n) {
        if (ip_tok_4 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 0), "l"(v4 + ((long long)ip_tok_4 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_5 = first;
    if (5 < n) {
        if (ip_tok_5 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 0), "l"(v5 + ((long long)ip_tok_5 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_6 = first + step;
    if (ip_tok_6 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 100352 + 0), "l"(dout + ((long long)ip_tok_6 * 7168ll + (long long)base)));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_7 = first + step;
    if (0 < n) {
        if (ip_tok_7 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 114688 + 0), "l"(v0 + ((long long)ip_tok_7 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_8 = first + step;
    if (1 < n) {
        if (ip_tok_8 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 129024 + 0), "l"(v1 + ((long long)ip_tok_8 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_9 = first + step;
    if (2 < n) {
        if (ip_tok_9 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 143360 + 0), "l"(v2 + ((long long)ip_tok_9 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_10 = first + step;
    if (3 < n) {
        if (ip_tok_10 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 157696 + 0), "l"(v3 + ((long long)ip_tok_10 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_11 = first + step;
    if (4 < n) {
        if (ip_tok_11 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 172032 + 0), "l"(v4 + ((long long)ip_tok_11 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_12 = first + step;
    if (5 < n) {
        if (ip_tok_12 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 186368 + 0), "l"(v5 + ((long long)ip_tok_12 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_13 = first + 2 * step;
    if (ip_tok_13 < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 200704 + 0), "l"(dout + ((long long)ip_tok_13 * 7168ll + (long long)base)));
    }
    asm volatile("cp.async.commit_group;");
    int ip_tok_14 = first + 2 * step;
    if (0 < n) {
        if (ip_tok_14 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 215040 + 0), "l"(v0 + ((long long)ip_tok_14 * 7168ll + (long long)base)));
        }
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll
    for (int i_2 = 0; i_2 < 3; i_2++) {
        st[i_2] = 0.0f;
    }
    if (act != 0) {
        int _min_1 = ((first) < (T - 1) ? (first) : (T - 1));
        long long sc_at = (long long)_min_1 * (long long)n + (long long)jl;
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
        int tr_c = dm_c;
        unsigned int ra_o = rb + 0;
        ra_o = ((ra_o < 229376) ? ra_o : ra_o - 229376);
        unsigned int ra_a = my_at + ra_o;
        unsigned int tr_g = ra_a;
        asm volatile("cp.async.wait_group 15;");
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(tr_g + 0));
        unsigned int ra_o_0 = rb + 14336;
        ra_o_0 = ((ra_o_0 < 229376) ? ra_o_0 : ra_o_0 - 229376);
        unsigned int ra_a_0 = my_at + ra_o_0;
        unsigned int tr_v = ra_a_0;
        asm volatile("cp.async.wait_group 14;");
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
            : "r"(tr_v + 0));
        float c4_s = 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            float _dot_2;
            asm(
                "{\n\t"
                ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                "mov.b32 {a_lo, a_hi}, %1;\n\t"
                "mov.b32 {b_lo, b_hi}, %2;\n\t"
                "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                "}\n"
                : "=f"(_dot_2) : "r"(gw[m]), "r"(vw[m]), "f"(c4_s));
            c4_s = _dot_2;
        }
        float dc_s = c4_s;
        float tr_d = dc_s;
        q[0] = tr_d;
        int ip_tok_15 = t + 2 * step;
        if (1 < n) {
            if (ip_tok_15 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_g + 0), "l"(v1 + ((long long)ip_tok_15 * 7168ll + (long long)base)));
            }
        }
        asm volatile("cp.async.commit_group;");
        float vd_s = 0.0f;
        if (1 < n) {
            unsigned int ra_o_1 = rb + 28672;
            ra_o_1 = ((ra_o_1 < 229376) ? ra_o_1 : ra_o_1 - 229376);
            unsigned int ra_a_1 = my_at + ra_o_1;
            unsigned int vd_at = ra_a_1;
            asm volatile("cp.async.wait_group 14;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at + 0));
            float c4_s_0 = 0.0f;
            #pragma unroll
            for (int m_1 = 0; m_1 < 4; m_1++) {
                float _dot_3;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_3) : "r"(gw[m_1]), "r"(vw[m_1]), "f"(c4_s_0));
                c4_s_0 = _dot_3;
            }
            float dc_s_0 = c4_s_0;
            float vd_c = dc_s_0;
            vd_s = vd_c;
        }
        q[1] = vd_s;
        float vd_s_0 = 0.0f;
        if (2 < n) {
            unsigned int ra_o_2 = rb + 43008;
            ra_o_2 = ((ra_o_2 < 229376) ? ra_o_2 : ra_o_2 - 229376);
            unsigned int ra_a_2 = my_at + ra_o_2;
            unsigned int vd_at_1 = ra_a_2;
            asm volatile("cp.async.wait_group 13;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_1 + 0));
            float c4_s_1 = 0.0f;
            #pragma unroll
            for (int m_2 = 0; m_2 < 4; m_2++) {
                float _dot_4;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_4) : "r"(gw[m_2]), "r"(vw[m_2]), "f"(c4_s_1));
                c4_s_1 = _dot_4;
            }
            float dc_s_1 = c4_s_1;
            float vd_c_1 = dc_s_1;
            vd_s_0 = vd_c_1;
        }
        q[2] = vd_s_0;
        float vd_s_1 = 0.0f;
        if (3 < n) {
            unsigned int ra_o_3 = rb + 57344;
            ra_o_3 = ((ra_o_3 < 229376) ? ra_o_3 : ra_o_3 - 229376);
            unsigned int ra_a_3 = my_at + ra_o_3;
            unsigned int vd_at_2 = ra_a_3;
            asm volatile("cp.async.wait_group 12;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_2 + 0));
            float c4_s_2 = 0.0f;
            #pragma unroll
            for (int m_3 = 0; m_3 < 4; m_3++) {
                float _dot_5;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_5) : "r"(gw[m_3]), "r"(vw[m_3]), "f"(c4_s_2));
                c4_s_2 = _dot_5;
            }
            float dc_s_2 = c4_s_2;
            float vd_c_2 = dc_s_2;
            vd_s_1 = vd_c_2;
        }
        int pf_upper = lane & 16;
        float pf_keep = ((pf_upper != 0) ? vd_s_1 : q[0]);
        float pf_send = ((pf_upper != 0) ? q[0] : vd_s_1);
        float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, pf_send, 16);
        q[0] = pf_keep + _shfl_xor_sync_6;
        float vd_s_2 = 0.0f;
        if (4 < n) {
            unsigned int ra_o_4 = rb + 71680;
            ra_o_4 = ((ra_o_4 < 229376) ? ra_o_4 : ra_o_4 - 229376);
            unsigned int ra_a_4 = my_at + ra_o_4;
            unsigned int vd_at_3 = ra_a_4;
            asm volatile("cp.async.wait_group 11;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_3 + 0));
            float c4_s_3 = 0.0f;
            #pragma unroll
            for (int m_4 = 0; m_4 < 4; m_4++) {
                float _dot_7;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_7) : "r"(gw[m_4]), "r"(vw[m_4]), "f"(c4_s_3));
                c4_s_3 = _dot_7;
            }
            float dc_s_3 = c4_s_3;
            float vd_c_3 = dc_s_3;
            vd_s_2 = vd_c_3;
        }
        int pf_upper_0 = lane & 16;
        float pf_keep_0 = ((pf_upper_0 != 0) ? vd_s_2 : q[1]);
        float pf_send_0 = ((pf_upper_0 != 0) ? q[1] : vd_s_2);
        float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, pf_send_0, 16);
        q[1] = pf_keep_0 + _shfl_xor_sync_8;
        float vd_s_3 = 0.0f;
        if (5 < n) {
            unsigned int ra_o_5 = rb + 86016;
            ra_o_5 = ((ra_o_5 < 229376) ? ra_o_5 : ra_o_5 - 229376);
            unsigned int ra_a_5 = my_at + ra_o_5;
            unsigned int vd_at_4 = ra_a_5;
            asm volatile("cp.async.wait_group 10;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(vd_at_4 + 0));
            float c4_s_4 = 0.0f;
            #pragma unroll
            for (int m_5 = 0; m_5 < 4; m_5++) {
                float _dot_9;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_9) : "r"(gw[m_5]), "r"(vw[m_5]), "f"(c4_s_4));
                c4_s_4 = _dot_9;
            }
            float dc_s_4 = c4_s_4;
            float vd_c_4 = dc_s_4;
            vd_s_3 = vd_c_4;
        }
        int pf_upper_1 = lane & 16;
        float pf_keep_1 = ((pf_upper_1 != 0) ? vd_s_3 : q[2]);
        float pf_send_1 = ((pf_upper_1 != 0) ? q[2] : vd_s_3);
        float _shfl_xor_sync_10 = __shfl_xor_sync(0xFFFFFFFF, pf_send_1, 16);
        q[2] = pf_keep_1 + _shfl_xor_sync_10;
        #pragma unroll
        for (int i_0 = 0; i_0 < 2; i_0++) {
            int ps_upper_0 = lane & 8;
            float ps_keep_0 = ((ps_upper_0 != 0) ? q[2 + i_0] : q[i_0]);
            float ps_send_0 = ((ps_upper_0 != 0) ? q[i_0] : q[2 + i_0]);
            float _shfl_xor_sync_11 = __shfl_xor_sync(0xFFFFFFFF, ps_send_0, 8);
            q[i_0] = ps_keep_0 + _shfl_xor_sync_11;
        }
        #pragma unroll
        for (int i_1_1 = 0; i_1_1 < 1; i_1_1++) {
            int ps_upper_1 = lane & 4;
            float ps_keep_1 = ((ps_upper_1 != 0) ? q[1 + i_1_1] : q[i_1_1]);
            float ps_send_1 = ((ps_upper_1 != 0) ? q[i_1_1] : q[1 + i_1_1]);
            float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, ps_send_1, 4);
            q[i_1_1] = ps_keep_1 + _shfl_xor_sync_12;
        }
        float ps_own = q[0];
        float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 2);
        ps_own = ps_own + _shfl_xor_sync_13;
        float _shfl_xor_sync_14 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 1);
        ps_own = ps_own + _shfl_xor_sync_14;
        float lg_word = ps_own;
        int lg_row = xs * 224;
        if ((lane & 3) == 0) {
            if ((lane >> 2 & 3) < 3) {
                wtab[lg_row + warp * 8 + (lane >> 4) * 3 + (lane >> 2 & 3)] = lg_word;
            }
        }
        __syncthreads();
        alignas(8) float tr_w[28];
        #pragma unroll
        for (int wi = 0; wi < 28; wi++) {
            tr_w[wi] = wtab[lg_row + jl + wi * 8];
        }
        tr_w[0] = tr_w[0] + tr_w[1];
        tr_w[2] = tr_w[2] + tr_w[3];
        tr_w[4] = tr_w[4] + tr_w[5];
        tr_w[6] = tr_w[6] + tr_w[7];
        tr_w[8] = tr_w[8] + tr_w[9];
        tr_w[10] = tr_w[10] + tr_w[11];
        tr_w[12] = tr_w[12] + tr_w[13];
        tr_w[14] = tr_w[14] + tr_w[15];
        tr_w[16] = tr_w[16] + tr_w[17];
        tr_w[18] = tr_w[18] + tr_w[19];
        tr_w[20] = tr_w[20] + tr_w[21];
        tr_w[22] = tr_w[22] + tr_w[23];
        tr_w[24] = tr_w[24] + tr_w[25];
        tr_w[26] = tr_w[26] + tr_w[27];
        tr_w[0] = tr_w[0] + tr_w[2];
        tr_w[4] = tr_w[4] + tr_w[6];
        tr_w[8] = tr_w[8] + tr_w[10];
        tr_w[12] = tr_w[12] + tr_w[14];
        tr_w[16] = tr_w[16] + tr_w[18];
        tr_w[20] = tr_w[20] + tr_w[22];
        tr_w[24] = tr_w[24] + tr_w[26];
        tr_w[0] = tr_w[0] + tr_w[4];
        tr_w[8] = tr_w[8] + tr_w[12];
        tr_w[16] = tr_w[16] + tr_w[20];
        tr_w[0] = tr_w[0] + tr_w[8];
        tr_w[16] = tr_w[16] + tr_w[24];
        tr_w[0] = tr_w[0] + tr_w[16];
        float lg_dp = tr_w[0];
        xs = 1 - xs;
        float lg_p = st[0];
        float lg_r = st[1];
        float _shfl_sync_15 = __shfl_sync(0xFFFFFFFF, lg_dp, tr_c);
        float lg_q = lg_dp - _shfl_sync_15;
        float lg_pq = ((act != 0) ? mul_f32_rn_noftz(lg_p, lg_q) : 0.0f);
        float lg_S = lg_pq;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            lg_S += __shfl_xor_sync(0xFFFFFFFF, lg_S, offset);
        float lg_ds = lg_p * (lg_q - lg_S);
        ga[0] = lg_p;
        ga[1] = lg_ds * lg_r;
        float _fdiv_16 = __fdiv_rn(lg_ds * st[2] * (lg_r * lg_r * lg_r), 7168.0f);
        ga[2] = _fdiv_16;
        #pragma unroll
        for (int m_6 = 0; m_6 < 4; m_6++) {
            float2 up_g = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_6]));
            gf[2 * m_6] = up_g.x;
            gf[2 * m_6 + 1] = up_g.y;
        }
        #pragma unroll
        for (int i_5 = 0; i_5 < 8; i_5++) {
            tk_w[i_5] = 0.0f;
        }
        unsigned int ra_o_6 = rb + 14336;
        ra_o_6 = ((ra_o_6 < 229376) ? ra_o_6 : ra_o_6 - 229376);
        unsigned int ra_a_6 = my_at + ra_o_6;
        unsigned int tr_at_0 = ra_a_6;
        if (0 < n) {
            float _shfl_sync_17 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_17;
            float _shfl_sync_18 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_18;
            float _shfl_sync_20 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_19;
            asm("neg.f32 %0, %1;" : "=f"(_neg_19) : "f"(_shfl_sync_20));
            pj4[2] = _neg_19;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_0 + 0));
            float2 ds_p2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv[8];
            #pragma unroll
            for (int m_7 = 0; m_7 < 4; m_7++) {
                float2 ds_v = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_7]));
                float2 ds_g = make_float2(gf[2 * m_7], gf[2 * m_7 + 1]);
                float2 ds_wv = make_float2(wf[2 * m_7], wf[2 * m_7 + 1]);
                float2 ds_o = fma_f32x2_rn_noftz(ds_b2, ds_v, fma_f32x2_rn_noftz(ds_p2, ds_g, mul_f32x2_noftz(ds_a2, ds_wv)));
                float2 ds_t = fma_f32x2_rn_noftz(ds_a2, ds_v, make_float2(tk_w[2 * m_7], tk_w[2 * m_7 + 1]));
                ds_dv[2 * m_7] = ds_o.x;
                tk_w[2 * m_7] = ds_t.x;
                ds_dv[2 * m_7 + 1] = ds_o.y;
                tk_w[2 * m_7 + 1] = ds_t.y;
            }
            alignas(8) unsigned int ss_packed[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv[_lp*2 + 0], ds_dv[_lp*2+1 + 0]));
                ss_packed[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed)[0];
        }
        int ip_tok_16 = t + 2 * step;
        if (2 < n) {
            if (ip_tok_16 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_0 + 0), "l"(v2 + ((long long)ip_tok_16 * 7168ll + (long long)base)));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_7 = rb + 28672;
        ra_o_7 = ((ra_o_7 < 229376) ? ra_o_7 : ra_o_7 - 229376);
        unsigned int ra_a_7 = my_at + ra_o_7;
        unsigned int tr_at_1 = ra_a_7;
        if (1 < n) {
            float _shfl_sync_21 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_21;
            float _shfl_sync_22 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_22;
            float _shfl_sync_24 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_23;
            asm("neg.f32 %0, %1;" : "=f"(_neg_23) : "f"(_shfl_sync_24));
            pj4[2] = _neg_23;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_1 + 0));
            float2 ds_p2_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_1[8];
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float2 ds_v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_8]));
                float2 ds_g_1 = make_float2(gf[2 * m_8], gf[2 * m_8 + 1]);
                float2 ds_wv_1 = make_float2(wf[2 * m_8], wf[2 * m_8 + 1]);
                float2 ds_o_1 = fma_f32x2_rn_noftz(ds_b2_1, ds_v_1, fma_f32x2_rn_noftz(ds_p2_1, ds_g_1, mul_f32x2_noftz(ds_a2_1, ds_wv_1)));
                float2 ds_t_1 = fma_f32x2_rn_noftz(ds_a2_1, ds_v_1, make_float2(tk_w[2 * m_8], tk_w[2 * m_8 + 1]));
                ds_dv_1[2 * m_8] = ds_o_1.x;
                tk_w[2 * m_8] = ds_t_1.x;
                ds_dv_1[2 * m_8 + 1] = ds_o_1.y;
                tk_w[2 * m_8 + 1] = ds_t_1.y;
            }
            alignas(8) unsigned int ss_packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_1[_lp*2 + 0], ds_dv_1[_lp*2+1 + 0]));
                ss_packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_1)[0];
        }
        int ip_tok_17 = t + 2 * step;
        if (3 < n) {
            if (ip_tok_17 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_1 + 0), "l"(v3 + ((long long)ip_tok_17 * 7168ll + (long long)base)));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_8 = rb + 43008;
        ra_o_8 = ((ra_o_8 < 229376) ? ra_o_8 : ra_o_8 - 229376);
        unsigned int ra_a_8 = my_at + ra_o_8;
        unsigned int tr_at_2 = ra_a_8;
        if (2 < n) {
            float _shfl_sync_25 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_25;
            float _shfl_sync_26 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_26;
            float _shfl_sync_28 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_27;
            asm("neg.f32 %0, %1;" : "=f"(_neg_27) : "f"(_shfl_sync_28));
            pj4[2] = _neg_27;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_2 + 0));
            float2 ds_p2_2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_2[8];
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float2 ds_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_9]));
                float2 ds_g_2 = make_float2(gf[2 * m_9], gf[2 * m_9 + 1]);
                float2 ds_wv_2 = make_float2(wf[2 * m_9], wf[2 * m_9 + 1]);
                float2 ds_o_2 = fma_f32x2_rn_noftz(ds_b2_2, ds_v_2, fma_f32x2_rn_noftz(ds_p2_2, ds_g_2, mul_f32x2_noftz(ds_a2_2, ds_wv_2)));
                float2 ds_t_2 = fma_f32x2_rn_noftz(ds_a2_2, ds_v_2, make_float2(tk_w[2 * m_9], tk_w[2 * m_9 + 1]));
                ds_dv_2[2 * m_9] = ds_o_2.x;
                tk_w[2 * m_9] = ds_t_2.x;
                ds_dv_2[2 * m_9 + 1] = ds_o_2.y;
                tk_w[2 * m_9 + 1] = ds_t_2.y;
            }
            alignas(8) unsigned int ss_packed_2[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_2[_lp*2 + 0], ds_dv_2[_lp*2+1 + 0]));
                ss_packed_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_2)[0];
        }
        int ip_tok_18 = t + 2 * step;
        if (4 < n) {
            if (ip_tok_18 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_2 + 0), "l"(v4 + ((long long)ip_tok_18 * 7168ll + (long long)base)));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_9 = rb + 57344;
        ra_o_9 = ((ra_o_9 < 229376) ? ra_o_9 : ra_o_9 - 229376);
        unsigned int ra_a_9 = my_at + ra_o_9;
        unsigned int tr_at_3 = ra_a_9;
        if (3 < n) {
            float _shfl_sync_29 = __shfl_sync(0xFFFFFFFF, ga[0], 3);
            pj4[0] = _shfl_sync_29;
            float _shfl_sync_30 = __shfl_sync(0xFFFFFFFF, ga[1], 3);
            pj4[1] = _shfl_sync_30;
            float _shfl_sync_32 = __shfl_sync(0xFFFFFFFF, ga[2], 3);
            float _neg_31;
            asm("neg.f32 %0, %1;" : "=f"(_neg_31) : "f"(_shfl_sync_32));
            pj4[2] = _neg_31;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_3 + 0));
            float2 ds_p2_3 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_3 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_3 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_3[8];
            #pragma unroll
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float2 ds_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_10]));
                float2 ds_g_3 = make_float2(gf[2 * m_10], gf[2 * m_10 + 1]);
                float2 ds_wv_3 = make_float2(wf[2 * m_10], wf[2 * m_10 + 1]);
                float2 ds_o_3 = fma_f32x2_rn_noftz(ds_b2_3, ds_v_3, fma_f32x2_rn_noftz(ds_p2_3, ds_g_3, mul_f32x2_noftz(ds_a2_3, ds_wv_3)));
                float2 ds_t_3 = fma_f32x2_rn_noftz(ds_a2_3, ds_v_3, make_float2(tk_w[2 * m_10], tk_w[2 * m_10 + 1]));
                ds_dv_3[2 * m_10] = ds_o_3.x;
                tk_w[2 * m_10] = ds_t_3.x;
                ds_dv_3[2 * m_10 + 1] = ds_o_3.y;
                tk_w[2 * m_10 + 1] = ds_t_3.y;
            }
            alignas(8) unsigned int ss_packed_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_3[_lp*2 + 0], ds_dv_3[_lp*2+1 + 0]));
                ss_packed_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_3)[0];
        }
        int ip_tok_19 = t + 2 * step;
        if (5 < n) {
            if (ip_tok_19 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_3 + 0), "l"(v5 + ((long long)ip_tok_19 * 7168ll + (long long)base)));
            }
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_10 = rb + 71680;
        ra_o_10 = ((ra_o_10 < 229376) ? ra_o_10 : ra_o_10 - 229376);
        unsigned int ra_a_10 = my_at + ra_o_10;
        unsigned int tr_at_4 = ra_a_10;
        if (4 < n) {
            float _shfl_sync_33 = __shfl_sync(0xFFFFFFFF, ga[0], 4);
            pj4[0] = _shfl_sync_33;
            float _shfl_sync_34 = __shfl_sync(0xFFFFFFFF, ga[1], 4);
            pj4[1] = _shfl_sync_34;
            float _shfl_sync_36 = __shfl_sync(0xFFFFFFFF, ga[2], 4);
            float _neg_35;
            asm("neg.f32 %0, %1;" : "=f"(_neg_35) : "f"(_shfl_sync_36));
            pj4[2] = _neg_35;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_4 + 0));
            float2 ds_p2_4 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_4 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_4 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_4[8];
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float2 ds_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_11]));
                float2 ds_g_4 = make_float2(gf[2 * m_11], gf[2 * m_11 + 1]);
                float2 ds_wv_4 = make_float2(wf[2 * m_11], wf[2 * m_11 + 1]);
                float2 ds_o_4 = fma_f32x2_rn_noftz(ds_b2_4, ds_v_4, fma_f32x2_rn_noftz(ds_p2_4, ds_g_4, mul_f32x2_noftz(ds_a2_4, ds_wv_4)));
                float2 ds_t_4 = fma_f32x2_rn_noftz(ds_a2_4, ds_v_4, make_float2(tk_w[2 * m_11], tk_w[2 * m_11 + 1]));
                ds_dv_4[2 * m_11] = ds_o_4.x;
                tk_w[2 * m_11] = ds_t_4.x;
                ds_dv_4[2 * m_11 + 1] = ds_o_4.y;
                tk_w[2 * m_11 + 1] = ds_t_4.y;
            }
            alignas(8) unsigned int ss_packed_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_4[_lp*2 + 0], ds_dv_4[_lp*2+1 + 0]));
                ss_packed_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv4 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_4)[0];
        }
        int ip_tok_20 = t + 3 * step;
        if (ip_tok_20 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(tr_at_4 + 0), "l"(dout + ((long long)ip_tok_20 * 7168ll + (long long)base)));
        }
        asm volatile("cp.async.commit_group;");
        unsigned int ra_o_11 = rb + 86016;
        ra_o_11 = ((ra_o_11 < 229376) ? ra_o_11 : ra_o_11 - 229376);
        unsigned int ra_a_11 = my_at + ra_o_11;
        unsigned int tr_at_5 = ra_a_11;
        if (5 < n) {
            float _shfl_sync_37 = __shfl_sync(0xFFFFFFFF, ga[0], 5);
            pj4[0] = _shfl_sync_37;
            float _shfl_sync_38 = __shfl_sync(0xFFFFFFFF, ga[1], 5);
            pj4[1] = _shfl_sync_38;
            float _shfl_sync_40 = __shfl_sync(0xFFFFFFFF, ga[2], 5);
            float _neg_39;
            asm("neg.f32 %0, %1;" : "=f"(_neg_39) : "f"(_shfl_sync_40));
            pj4[2] = _neg_39;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(tr_at_5 + 0));
            float2 ds_p2_5 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_5 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_5 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_5[8];
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 ds_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_12]));
                float2 ds_g_5 = make_float2(gf[2 * m_12], gf[2 * m_12 + 1]);
                float2 ds_wv_5 = make_float2(wf[2 * m_12], wf[2 * m_12 + 1]);
                float2 ds_o_5 = fma_f32x2_rn_noftz(ds_b2_5, ds_v_5, fma_f32x2_rn_noftz(ds_p2_5, ds_g_5, mul_f32x2_noftz(ds_a2_5, ds_wv_5)));
                float2 ds_t_5 = fma_f32x2_rn_noftz(ds_a2_5, ds_v_5, make_float2(tk_w[2 * m_12], tk_w[2 * m_12 + 1]));
                ds_dv_5[2 * m_12] = ds_o_5.x;
                tk_w[2 * m_12] = ds_t_5.x;
                ds_dv_5[2 * m_12 + 1] = ds_o_5.y;
                tk_w[2 * m_12 + 1] = ds_t_5.y;
            }
            alignas(8) unsigned int ss_packed_5[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_5[_lp*2 + 0], ds_dv_5[_lp*2+1 + 0]));
                ss_packed_5[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv5 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_5)[0];
        }
        int ip_tok_21 = t + 3 * step;
        if (0 < n) {
            if (ip_tok_21 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(tr_at_5 + 0), "l"(v0 + ((long long)ip_tok_21 * 7168ll + (long long)base)));
            }
        }
        asm volatile("cp.async.commit_group;");
        #pragma unroll
        for (int i_6 = 0; i_6 < 8; i_6++) {
            float _add_41;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_41) : "f"(blk[i_6]), "f"(tk_w[i_6]));
            blk[i_6] = _add_41;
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
                for (int i_2_1 = 0; i_2_1 < 4; i_2_1++) {
                    float _add_43;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_43) : "f"(f4[i_2_1]), "f"(blk[i_2_1]));
                    f4[i_2_1] = _add_43;
                }
            } else {
                #pragma unroll
                for (int i_3_1 = 0; i_3_1 < 4; i_3_1++) {
                    f4[i_3_1] = blk[i_3_1];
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
                for (int i_4_1 = 0; i_4_1 < 4; i_4_1++) {
                    float _add_45;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_45) : "f"(f4[i_4_1]), "f"(blk[4 + i_4_1]));
                    f4[i_4_1] = _add_45;
                }
            } else {
                #pragma unroll
                for (int i_5_1 = 0; i_5_1 < 4; i_5_1++) {
                    f4[i_5_1] = blk[4 + i_5_1];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 4))) + 0) = _v4;
            }
            #pragma unroll
            for (int i_7 = 0; i_7 < 8; i_7++) {
                blk[i_7] = 0.0f;
            }
            nclosed = 1;
            nblk = 0;
        }
        #pragma unroll
        for (int i_8 = 0; i_8 < 3; i_8++) {
            st[i_8] = sn[i_8];
        }
        rb = rb + 100352;
        rb = ((rb < 229376) ? rb : rb - 229376);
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
        for (int i_6_1 = 0; i_6_1 < 4; i_6_1++) {
            float _add_47;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_47) : "f"(f4[i_6_1]), "f"(blk[i_6_1]));
            f4[i_6_1] = _add_47;
        }
    } else {
        #pragma unroll
        for (int i_7_1 = 0; i_7_1 < 4; i_7_1++) {
            f4[i_7_1] = blk[i_7_1];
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
        for (int i_8_1 = 0; i_8_1 < 4; i_8_1++) {
            float _add_49;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_49) : "f"(f4[i_8_1]), "f"(blk[4 + i_8_1]));
            f4[i_8_1] = _add_49;
        }
    } else {
        #pragma unroll
        for (int i_9 = 0; i_9 < 4; i_9++) {
            f4[i_9] = blk[4 + i_9];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 4))) + 0) = _v4;
    }
}

} // extern "C"
