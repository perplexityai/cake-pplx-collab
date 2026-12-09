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
kernel_cake_attn_res_det_train_a0aea1aff98865b89fcc(__nv_bfloat16* __restrict__ dout, __nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, __nv_bfloat16* __restrict__ dv0, __nv_bfloat16* __restrict__ dv1, __nv_bfloat16* __restrict__ dv2, __nv_bfloat16* __restrict__ dv3, __nv_bfloat16* __restrict__ dv4, __nv_bfloat16* __restrict__ dv5, __nv_bfloat16* __restrict__ dv6, __nv_bfloat16* __restrict__ dv7, __nv_bfloat16* __restrict__ dv8, float* __restrict__ dw_rows, int T, int n)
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
    float* wsm = reinterpret_cast<float*>(smem_raw + 896);
    const int wsm_addr = smem + 896;
    float* bsm = reinterpret_cast<float*>(smem_raw + 29568);
    const int bsm_addr = smem + 29568;
    unsigned int* stg = reinterpret_cast<unsigned int*>(smem_raw + 58240);
    const int stage_addr = smem + 58240;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (4) ? (lane) : (4));
    int act = ((lane < n) ? 1 : 0);
    unsigned int my_at = stage_addr + (unsigned int)(16 * tid);
    alignas(8) unsigned int gw[8];
    alignas(8) unsigned int vw[40];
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
    alignas(8) unsigned int vt[8];
    alignas(8) float w8[8];
    alignas(8) float bk8[8];
    unsigned int wsm_at = wsm_addr + (unsigned int)(16 * tid);
    unsigned int bsm_at = bsm_addr + (unsigned int)(16 * tid);
    alignas(8) float f4[4];
    int nclosed = 0;
    int nblk = 0;
    int xs = 0;
    #pragma unroll
    for (int half_0 = 0; half_0 < 2; half_0++) {
        {
            unsigned _v4_0_0;
            unsigned _v4_0_1;
            unsigned _v4_0_2;
            unsigned _v4_0_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_0_0), "=r"(_v4_0_1), "=r"(_v4_0_2), "=r"(_v4_0_3) : "l"((const void*)(w + (base + 4 * half_0) + (0))) : "memory");
            w8[4 * half_0 + 0] = __uint_as_float(_v4_0_0);
            w8[4 * half_0 + 1] = __uint_as_float(_v4_0_1);
            w8[4 * half_0 + 2] = __uint_as_float(_v4_0_2);
            w8[4 * half_0 + 3] = __uint_as_float(_v4_0_3);
        }
    }
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(wsm_at + 0), "f"(w8[0]), "f"(w8[1]), "f"(w8[2]), "f"(w8[3]) : "memory");
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(wsm_at + 7168), "f"(w8[4]), "f"(w8[5]), "f"(w8[6]), "f"(w8[7]) : "memory");
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 0), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f) : "memory");
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 7168), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f) : "memory");
    #pragma unroll
    for (int half_1 = 0; half_1 < 2; half_1++) {
        {
            unsigned _v4_1_0;
            unsigned _v4_1_1;
            unsigned _v4_1_2;
            unsigned _v4_1_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_1_0), "=r"(_v4_1_1), "=r"(_v4_1_2), "=r"(_v4_1_3) : "l"((const void*)(w + (base + (3584 + 4 * half_1)) + (0))) : "memory");
            w8[4 * half_1 + 0] = __uint_as_float(_v4_1_0);
            w8[4 * half_1 + 1] = __uint_as_float(_v4_1_1);
            w8[4 * half_1 + 2] = __uint_as_float(_v4_1_2);
            w8[4 * half_1 + 3] = __uint_as_float(_v4_1_3);
        }
    }
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(wsm_at + 14336), "f"(w8[0]), "f"(w8[1]), "f"(w8[2]), "f"(w8[3]) : "memory");
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(wsm_at + 21504), "f"(w8[4]), "f"(w8[5]), "f"(w8[6]), "f"(w8[7]) : "memory");
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 14336), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f) : "memory");
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 21504), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f) : "memory");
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
    #pragma unroll
    for (int i_1 = 0; i_1 < 3; i_1++) {
        st[i_1] = 0.0f;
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
        for (int i_2 = 0; i_2 < 3; i_2++) {
            sn[i_2] = 0.0f;
        }
        if (t + step < T) {
            #pragma unroll
            for (int i_3 = 0; i_3 < 3; i_3++) {
                sn[i_3] = 0.0f;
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
        int ta_c = dm_c;
        unsigned int ra_o = 0;
        unsigned int ra_a = my_at + ra_o;
        unsigned int ta_g = ra_a;
        asm volatile("cp.async.wait_group 5;");
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[0])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(0) + 3]))
            : "r"(ta_g + 0));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gw[4])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gw[(4) + 3]))
            : "r"(ta_g + 7168));
        unsigned int ra_o_0 = 14336;
        unsigned int ra_a_0 = my_at + ra_o_0;
        unsigned int ta_v = ra_a_0;
        asm volatile("cp.async.wait_group 4;");
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
            : "r"(ta_v + 0));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
            : "r"(ta_v + 7168));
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
        float ta_d = dc_s;
        q[0] = ta_d;
        int ip_tok_11 = t + step;
        if (ip_tok_11 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(ta_g + 0), "l"(dout + ((long long)ip_tok_11 * 7168ll + (long long)base)));
        }
        int ip_tok_12 = t + step;
        if (ip_tok_12 < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(ta_g + 7168), "l"(dout + ((long long)ip_tok_12 * 7168ll + (long long)(base + 3584))));
        }
        asm volatile("cp.async.commit_group;");
        int ip_tok_13 = t + step;
        if (0 < n) {
            if (ip_tok_13 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_v + 0), "l"(v0 + ((long long)ip_tok_13 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_14 = t + step;
        if (0 < n) {
            if (ip_tok_14 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_v + 7168), "l"(v0 + ((long long)ip_tok_14 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float vd_s = 0.0f;
        if (1 < n) {
            unsigned int ra_o_1 = 28672;
            unsigned int ra_a_1 = my_at + ra_o_1;
            unsigned int vd_at = ra_a_1;
            asm volatile("cp.async.wait_group 5;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[8])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 3]))
                : "r"(vd_at + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[12])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 3]))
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
                    : "=f"(_dot_6) : "r"(gw[m_2]), "r"(vw[8 + m_2]), "f"(c4_s_1));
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
                    : "=f"(_dot_7) : "r"(gw[4 + m_3]), "r"(vw[12 + m_3]), "f"(c4_s_2));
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
        unsigned int ra_o_2 = 28672;
        unsigned int ra_a_2 = my_at + ra_o_2;
        unsigned int ta_r_0 = ra_a_2;
        int ip_tok_15 = t + step;
        if (1 < n) {
            if (ip_tok_15 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_r_0 + 0), "l"(v1 + ((long long)ip_tok_15 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_16 = t + step;
        if (1 < n) {
            if (ip_tok_16 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_r_0 + 7168), "l"(v1 + ((long long)ip_tok_16 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float vd_s_0 = 0.0f;
        if (2 < n) {
            unsigned int ra_o_3 = 43008;
            unsigned int ra_a_3 = my_at + ra_o_3;
            unsigned int vd_at_1 = ra_a_3;
            asm volatile("cp.async.wait_group 5;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[16])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 3]))
                : "r"(vd_at_1 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[20])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 3]))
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
                    : "=f"(_dot_9) : "r"(gw[m_4]), "r"(vw[16 + m_4]), "f"(c4_s_3));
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
                    : "=f"(_dot_10) : "r"(gw[4 + m_5]), "r"(vw[20 + m_5]), "f"(c4_s_4));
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
        int pf_upper = lane & 16;
        float pf_keep = ((pf_upper != 0) ? 0.0f : q[2]);
        float pf_send = ((pf_upper != 0) ? q[2] : 0.0f);
        float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, pf_send, 16);
        q[2] = pf_keep + _shfl_xor_sync_12;
        unsigned int ra_o_4 = 43008;
        unsigned int ra_a_4 = my_at + ra_o_4;
        unsigned int ta_r_1 = ra_a_4;
        int ip_tok_17 = t + step;
        if (2 < n) {
            if (ip_tok_17 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_r_1 + 0), "l"(v2 + ((long long)ip_tok_17 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_18 = t + step;
        if (2 < n) {
            if (ip_tok_18 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_r_1 + 7168), "l"(v2 + ((long long)ip_tok_18 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float vd_s_1 = 0.0f;
        if (3 < n) {
            unsigned int ra_o_5 = 57344;
            unsigned int ra_a_5 = my_at + ra_o_5;
            unsigned int vd_at_2 = ra_a_5;
            asm volatile("cp.async.wait_group 5;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[24])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 3]))
                : "r"(vd_at_2 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[28])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 3]))
                : "r"(vd_at_2 + 7168));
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
                    : "=f"(_dot_13) : "r"(gw[m_6]), "r"(vw[24 + m_6]), "f"(c4_s_5));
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
                    : "=f"(_dot_14) : "r"(gw[4 + m_7]), "r"(vw[28 + m_7]), "f"(c4_s_6));
                c4_s_6 = _dot_14;
            }
            float dc_c_3 = c4_s_6;
            float _add_15;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_15) : "f"(dc_s_2), "f"(dc_c_3));
            dc_s_2 = _add_15;
            float vd_c_2 = dc_s_2;
            vd_s_1 = vd_c_2;
        }
        int pf_upper_0 = lane & 16;
        float pf_keep_0 = ((pf_upper_0 != 0) ? vd_s_1 : q[0]);
        float pf_send_0 = ((pf_upper_0 != 0) ? q[0] : vd_s_1);
        float _shfl_xor_sync_16 = __shfl_xor_sync(0xFFFFFFFF, pf_send_0, 16);
        q[0] = pf_keep_0 + _shfl_xor_sync_16;
        unsigned int ra_o_6 = 57344;
        unsigned int ra_a_6 = my_at + ra_o_6;
        unsigned int ta_r_2 = ra_a_6;
        int ip_tok_19 = t + step;
        if (3 < n) {
            if (ip_tok_19 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_r_2 + 0), "l"(v3 + ((long long)ip_tok_19 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_20 = t + step;
        if (3 < n) {
            if (ip_tok_20 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_r_2 + 7168), "l"(v3 + ((long long)ip_tok_20 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float vd_s_2 = 0.0f;
        if (4 < n) {
            unsigned int ra_o_7 = 71680;
            unsigned int ra_a_7 = my_at + ra_o_7;
            unsigned int vd_at_3 = ra_a_7;
            asm volatile("cp.async.wait_group 5;");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[32])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 3]))
                : "r"(vd_at_3 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[36])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 3]))
                : "r"(vd_at_3 + 7168));
            float c4_s_7 = 0.0f;
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float _dot_17;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_17) : "r"(gw[m_8]), "r"(vw[32 + m_8]), "f"(c4_s_7));
                c4_s_7 = _dot_17;
            }
            float dc_s_3 = c4_s_7;
            float c4_s_8 = 0.0f;
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float _dot_18;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_18) : "r"(gw[4 + m_9]), "r"(vw[36 + m_9]), "f"(c4_s_8));
                c4_s_8 = _dot_18;
            }
            float dc_c_4 = c4_s_8;
            float _add_19;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_19) : "f"(dc_s_3), "f"(dc_c_4));
            dc_s_3 = _add_19;
            float vd_c_3 = dc_s_3;
            vd_s_2 = vd_c_3;
        }
        int pf_upper_1 = lane & 16;
        float pf_keep_1 = ((pf_upper_1 != 0) ? vd_s_2 : q[1]);
        float pf_send_1 = ((pf_upper_1 != 0) ? q[1] : vd_s_2);
        float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, pf_send_1, 16);
        q[1] = pf_keep_1 + _shfl_xor_sync_20;
        unsigned int ra_o_8 = 71680;
        unsigned int ra_a_8 = my_at + ra_o_8;
        unsigned int ta_r_3 = ra_a_8;
        int ip_tok_21 = t + step;
        if (4 < n) {
            if (ip_tok_21 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_r_3 + 0), "l"(v4 + ((long long)ip_tok_21 * 7168ll + (long long)base)));
            }
        }
        int ip_tok_22 = t + step;
        if (4 < n) {
            if (ip_tok_22 < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(ta_r_3 + 7168), "l"(v4 + ((long long)ip_tok_22 * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        #pragma unroll
        for (int i_0 = 0; i_0 < 2; i_0++) {
            int ps_upper_0 = lane & 8;
            float ps_keep_0 = ((ps_upper_0 != 0) ? q[2 + i_0] : q[i_0]);
            float ps_send_0 = ((ps_upper_0 != 0) ? q[i_0] : q[2 + i_0]);
            float _shfl_xor_sync_21 = __shfl_xor_sync(0xFFFFFFFF, ps_send_0, 8);
            q[i_0] = ps_keep_0 + _shfl_xor_sync_21;
        }
        #pragma unroll
        for (int i_1_1 = 0; i_1_1 < 1; i_1_1++) {
            int ps_upper_1 = lane & 4;
            float ps_keep_1 = ((ps_upper_1 != 0) ? q[1 + i_1_1] : q[i_1_1]);
            float ps_send_1 = ((ps_upper_1 != 0) ? q[i_1_1] : q[1 + i_1_1]);
            float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, ps_send_1, 4);
            q[i_1_1] = ps_keep_1 + _shfl_xor_sync_22;
        }
        float ps_own = q[0];
        float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 2);
        ps_own = ps_own + _shfl_xor_sync_23;
        float _shfl_xor_sync_24 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 1);
        ps_own = ps_own + _shfl_xor_sync_24;
        float lg_word = ps_own;
        int lg_row = xs * 112;
        if ((lane & 3) == 0) {
            if ((lane >> 2 & 3) < 3) {
                wtab[lg_row + warp * 8 + (lane >> 4) * 3 + (lane >> 2 & 3)] = lg_word;
            }
        }
        __syncthreads();
        alignas(8) float tr_w[14];
        #pragma unroll
        for (int wi = 0; wi < 14; wi++) {
            tr_w[wi] = wtab[lg_row + jl + wi * 8];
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
        float _shfl_sync_25 = __shfl_sync(0xFFFFFFFF, lg_dp, ta_c);
        float lg_q = lg_dp - _shfl_sync_25;
        float lg_pq = ((act != 0) ? mul_f32_rn_noftz(lg_p, lg_q) : 0.0f);
        float lg_S = lg_pq;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            lg_S += __shfl_xor_sync(0xFFFFFFFF, lg_S, offset);
        float lg_ds = lg_p * (lg_q - lg_S);
        ga[0] = lg_p;
        ga[1] = lg_ds * lg_r;
        float _fdiv_26 = __fdiv_rn(lg_ds * st[2] * (lg_r * lg_r * lg_r), 7168.0f);
        ga[2] = _fdiv_26;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&w8[0])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(0) + 3]))
            : "r"(wsm_at + 0));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&w8[4])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(4) + 3]))
            : "r"(wsm_at + 7168));
        #pragma unroll
        for (int m_10 = 0; m_10 < 4; m_10++) {
            float2 up_g = cake_bf16x2_to_f32x2(__as_bf16x2(gw[m_10]));
            gf[2 * m_10] = up_g.x;
            gf[2 * m_10 + 1] = up_g.y;
        }
        #pragma unroll
        for (int i_2_1 = 0; i_2_1 < 8; i_2_1++) {
            tk_w[i_2_1] = 0.0f;
        }
        if (0 < n) {
            float _shfl_sync_27 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_27;
            float _shfl_sync_28 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_28;
            float _shfl_sync_30 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_29;
            asm("neg.f32 %0, %1;" : "=f"(_neg_29) : "f"(_shfl_sync_30));
            pj4[2] = _neg_29;
            float2 ds_p2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv[8];
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float2 ds_v = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_11]));
                float2 ds_g = make_float2(gf[2 * m_11], gf[2 * m_11 + 1]);
                float2 ds_wv = make_float2(w8[2 * m_11], w8[2 * m_11 + 1]);
                float2 ds_o = fma_f32x2_rn_noftz(ds_b2, ds_v, fma_f32x2_rn_noftz(ds_p2, ds_g, mul_f32x2_noftz(ds_a2, ds_wv)));
                float2 ds_t = fma_f32x2_rn_noftz(ds_a2, ds_v, make_float2(tk_w[2 * m_11], tk_w[2 * m_11 + 1]));
                ds_dv[2 * m_11] = ds_o.x;
                tk_w[2 * m_11] = ds_t.x;
                ds_dv[2 * m_11 + 1] = ds_o.y;
                tk_w[2 * m_11 + 1] = ds_t.y;
            }
            alignas(8) unsigned int ss_packed[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv[_lp*2 + 0], ds_dv[_lp*2+1 + 0]));
                ss_packed[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed)[0];
        }
        if (1 < n) {
            float _shfl_sync_31 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_31;
            float _shfl_sync_32 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_32;
            float _shfl_sync_34 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_33;
            asm("neg.f32 %0, %1;" : "=f"(_neg_33) : "f"(_shfl_sync_34));
            pj4[2] = _neg_33;
            float2 ds_p2_1 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_1 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_1 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_1[8];
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 ds_v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_12]));
                float2 ds_g_1 = make_float2(gf[2 * m_12], gf[2 * m_12 + 1]);
                float2 ds_wv_1 = make_float2(w8[2 * m_12], w8[2 * m_12 + 1]);
                float2 ds_o_1 = fma_f32x2_rn_noftz(ds_b2_1, ds_v_1, fma_f32x2_rn_noftz(ds_p2_1, ds_g_1, mul_f32x2_noftz(ds_a2_1, ds_wv_1)));
                float2 ds_t_1 = fma_f32x2_rn_noftz(ds_a2_1, ds_v_1, make_float2(tk_w[2 * m_12], tk_w[2 * m_12 + 1]));
                ds_dv_1[2 * m_12] = ds_o_1.x;
                tk_w[2 * m_12] = ds_t_1.x;
                ds_dv_1[2 * m_12 + 1] = ds_o_1.y;
                tk_w[2 * m_12 + 1] = ds_t_1.y;
            }
            alignas(8) unsigned int ss_packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_1[_lp*2 + 0], ds_dv_1[_lp*2+1 + 0]));
                ss_packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_1)[0];
        }
        if (2 < n) {
            float _shfl_sync_35 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_35;
            float _shfl_sync_36 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_36;
            float _shfl_sync_38 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_37;
            asm("neg.f32 %0, %1;" : "=f"(_neg_37) : "f"(_shfl_sync_38));
            pj4[2] = _neg_37;
            float2 ds_p2_2 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_2 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_2 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_2[8];
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float2 ds_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_13]));
                float2 ds_g_2 = make_float2(gf[2 * m_13], gf[2 * m_13 + 1]);
                float2 ds_wv_2 = make_float2(w8[2 * m_13], w8[2 * m_13 + 1]);
                float2 ds_o_2 = fma_f32x2_rn_noftz(ds_b2_2, ds_v_2, fma_f32x2_rn_noftz(ds_p2_2, ds_g_2, mul_f32x2_noftz(ds_a2_2, ds_wv_2)));
                float2 ds_t_2 = fma_f32x2_rn_noftz(ds_a2_2, ds_v_2, make_float2(tk_w[2 * m_13], tk_w[2 * m_13 + 1]));
                ds_dv_2[2 * m_13] = ds_o_2.x;
                tk_w[2 * m_13] = ds_t_2.x;
                ds_dv_2[2 * m_13 + 1] = ds_o_2.y;
                tk_w[2 * m_13 + 1] = ds_t_2.y;
            }
            alignas(8) unsigned int ss_packed_2[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_2[_lp*2 + 0], ds_dv_2[_lp*2+1 + 0]));
                ss_packed_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_2)[0];
        }
        if (3 < n) {
            float _shfl_sync_39 = __shfl_sync(0xFFFFFFFF, ga[0], 3);
            pj4[0] = _shfl_sync_39;
            float _shfl_sync_40 = __shfl_sync(0xFFFFFFFF, ga[1], 3);
            pj4[1] = _shfl_sync_40;
            float _shfl_sync_42 = __shfl_sync(0xFFFFFFFF, ga[2], 3);
            float _neg_41;
            asm("neg.f32 %0, %1;" : "=f"(_neg_41) : "f"(_shfl_sync_42));
            pj4[2] = _neg_41;
            float2 ds_p2_3 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_3 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_3 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_3[8];
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 ds_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_14]));
                float2 ds_g_3 = make_float2(gf[2 * m_14], gf[2 * m_14 + 1]);
                float2 ds_wv_3 = make_float2(w8[2 * m_14], w8[2 * m_14 + 1]);
                float2 ds_o_3 = fma_f32x2_rn_noftz(ds_b2_3, ds_v_3, fma_f32x2_rn_noftz(ds_p2_3, ds_g_3, mul_f32x2_noftz(ds_a2_3, ds_wv_3)));
                float2 ds_t_3 = fma_f32x2_rn_noftz(ds_a2_3, ds_v_3, make_float2(tk_w[2 * m_14], tk_w[2 * m_14 + 1]));
                ds_dv_3[2 * m_14] = ds_o_3.x;
                tk_w[2 * m_14] = ds_t_3.x;
                ds_dv_3[2 * m_14 + 1] = ds_o_3.y;
                tk_w[2 * m_14 + 1] = ds_t_3.y;
            }
            alignas(8) unsigned int ss_packed_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_3[_lp*2 + 0], ds_dv_3[_lp*2+1 + 0]));
                ss_packed_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_3)[0];
        }
        if (4 < n) {
            float _shfl_sync_43 = __shfl_sync(0xFFFFFFFF, ga[0], 4);
            pj4[0] = _shfl_sync_43;
            float _shfl_sync_44 = __shfl_sync(0xFFFFFFFF, ga[1], 4);
            pj4[1] = _shfl_sync_44;
            float _shfl_sync_46 = __shfl_sync(0xFFFFFFFF, ga[2], 4);
            float _neg_45;
            asm("neg.f32 %0, %1;" : "=f"(_neg_45) : "f"(_shfl_sync_46));
            pj4[2] = _neg_45;
            float2 ds_p2_4 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_4 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_4 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_4[8];
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float2 ds_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_15]));
                float2 ds_g_4 = make_float2(gf[2 * m_15], gf[2 * m_15 + 1]);
                float2 ds_wv_4 = make_float2(w8[2 * m_15], w8[2 * m_15 + 1]);
                float2 ds_o_4 = fma_f32x2_rn_noftz(ds_b2_4, ds_v_4, fma_f32x2_rn_noftz(ds_p2_4, ds_g_4, mul_f32x2_noftz(ds_a2_4, ds_wv_4)));
                float2 ds_t_4 = fma_f32x2_rn_noftz(ds_a2_4, ds_v_4, make_float2(tk_w[2 * m_15], tk_w[2 * m_15 + 1]));
                ds_dv_4[2 * m_15] = ds_o_4.x;
                tk_w[2 * m_15] = ds_t_4.x;
                ds_dv_4[2 * m_15 + 1] = ds_o_4.y;
                tk_w[2 * m_15 + 1] = ds_t_4.y;
            }
            alignas(8) unsigned int ss_packed_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds_dv_4[_lp*2 + 0], ds_dv_4[_lp*2+1 + 0]));
                ss_packed_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv4 + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_packed_4)[0];
        }
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&bk8[0])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 3]))
            : "r"(bsm_at + 0));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&bk8[4])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 3]))
            : "r"(bsm_at + 7168));
        #pragma unroll
        for (int i_3_1 = 0; i_3_1 < 8; i_3_1++) {
            float _add_47;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_47) : "f"(bk8[i_3_1]), "f"(tk_w[i_3_1]));
            bk8[i_3_1] = _add_47;
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 0), "f"(bk8[0]), "f"(bk8[1]), "f"(bk8[2]), "f"(bk8[3]) : "memory");
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 7168), "f"(bk8[4]), "f"(bk8[5]), "f"(bk8[6]), "f"(bk8[7]) : "memory");
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&w8[0])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(0) + 3]))
            : "r"(wsm_at + 14336));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&w8[4])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&w8[(4) + 3]))
            : "r"(wsm_at + 21504));
        #pragma unroll
        for (int m_16 = 0; m_16 < 4; m_16++) {
            float2 up_g_1 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4 + m_16]));
            gf[2 * m_16] = up_g_1.x;
            gf[2 * m_16 + 1] = up_g_1.y;
        }
        #pragma unroll
        for (int i_4 = 0; i_4 < 8; i_4++) {
            tk_w[i_4] = 0.0f;
        }
        if (0 < n) {
            float _shfl_sync_48 = __shfl_sync(0xFFFFFFFF, ga[0], 0);
            pj4[0] = _shfl_sync_48;
            float _shfl_sync_49 = __shfl_sync(0xFFFFFFFF, ga[1], 0);
            pj4[1] = _shfl_sync_49;
            float _shfl_sync_51 = __shfl_sync(0xFFFFFFFF, ga[2], 0);
            float _neg_50;
            asm("neg.f32 %0, %1;" : "=f"(_neg_50) : "f"(_shfl_sync_51));
            pj4[2] = _neg_50;
            float2 ds_p2_5 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_5 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_5 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_5[8];
            #pragma unroll
            for (int m_17 = 0; m_17 < 4; m_17++) {
                float2 ds_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_17]));
                float2 ds_g_5 = make_float2(gf[2 * m_17], gf[2 * m_17 + 1]);
                float2 ds_wv_5 = make_float2(w8[2 * m_17], w8[2 * m_17 + 1]);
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
            reinterpret_cast<int4*>(dv0 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_5)[0];
        }
        if (1 < n) {
            float _shfl_sync_52 = __shfl_sync(0xFFFFFFFF, ga[0], 1);
            pj4[0] = _shfl_sync_52;
            float _shfl_sync_53 = __shfl_sync(0xFFFFFFFF, ga[1], 1);
            pj4[1] = _shfl_sync_53;
            float _shfl_sync_55 = __shfl_sync(0xFFFFFFFF, ga[2], 1);
            float _neg_54;
            asm("neg.f32 %0, %1;" : "=f"(_neg_54) : "f"(_shfl_sync_55));
            pj4[2] = _neg_54;
            float2 ds_p2_6 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_6 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_6 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_6[8];
            #pragma unroll
            for (int m_18 = 0; m_18 < 4; m_18++) {
                float2 ds_v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_18]));
                float2 ds_g_6 = make_float2(gf[2 * m_18], gf[2 * m_18 + 1]);
                float2 ds_wv_6 = make_float2(w8[2 * m_18], w8[2 * m_18 + 1]);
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
            reinterpret_cast<int4*>(dv1 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_6)[0];
        }
        if (2 < n) {
            float _shfl_sync_56 = __shfl_sync(0xFFFFFFFF, ga[0], 2);
            pj4[0] = _shfl_sync_56;
            float _shfl_sync_57 = __shfl_sync(0xFFFFFFFF, ga[1], 2);
            pj4[1] = _shfl_sync_57;
            float _shfl_sync_59 = __shfl_sync(0xFFFFFFFF, ga[2], 2);
            float _neg_58;
            asm("neg.f32 %0, %1;" : "=f"(_neg_58) : "f"(_shfl_sync_59));
            pj4[2] = _neg_58;
            float2 ds_p2_7 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_7 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_7 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_7[8];
            #pragma unroll
            for (int m_19 = 0; m_19 < 4; m_19++) {
                float2 ds_v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_19]));
                float2 ds_g_7 = make_float2(gf[2 * m_19], gf[2 * m_19 + 1]);
                float2 ds_wv_7 = make_float2(w8[2 * m_19], w8[2 * m_19 + 1]);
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
            reinterpret_cast<int4*>(dv2 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_7)[0];
        }
        if (3 < n) {
            float _shfl_sync_60 = __shfl_sync(0xFFFFFFFF, ga[0], 3);
            pj4[0] = _shfl_sync_60;
            float _shfl_sync_61 = __shfl_sync(0xFFFFFFFF, ga[1], 3);
            pj4[1] = _shfl_sync_61;
            float _shfl_sync_63 = __shfl_sync(0xFFFFFFFF, ga[2], 3);
            float _neg_62;
            asm("neg.f32 %0, %1;" : "=f"(_neg_62) : "f"(_shfl_sync_63));
            pj4[2] = _neg_62;
            float2 ds_p2_8 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_8 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_8 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_8[8];
            #pragma unroll
            for (int m_20 = 0; m_20 < 4; m_20++) {
                float2 ds_v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_20]));
                float2 ds_g_8 = make_float2(gf[2 * m_20], gf[2 * m_20 + 1]);
                float2 ds_wv_8 = make_float2(w8[2 * m_20], w8[2 * m_20 + 1]);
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
            reinterpret_cast<int4*>(dv3 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_8)[0];
        }
        if (4 < n) {
            float _shfl_sync_64 = __shfl_sync(0xFFFFFFFF, ga[0], 4);
            pj4[0] = _shfl_sync_64;
            float _shfl_sync_65 = __shfl_sync(0xFFFFFFFF, ga[1], 4);
            pj4[1] = _shfl_sync_65;
            float _shfl_sync_67 = __shfl_sync(0xFFFFFFFF, ga[2], 4);
            float _neg_66;
            asm("neg.f32 %0, %1;" : "=f"(_neg_66) : "f"(_shfl_sync_67));
            pj4[2] = _neg_66;
            float2 ds_p2_9 = make_float2(pj4[0], pj4[0]);
            float2 ds_a2_9 = make_float2(pj4[1], pj4[1]);
            float2 ds_b2_9 = make_float2(pj4[2], pj4[2]);
            alignas(8) float ds_dv_9[8];
            #pragma unroll
            for (int m_21 = 0; m_21 < 4; m_21++) {
                float2 ds_v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_21]));
                float2 ds_g_9 = make_float2(gf[2 * m_21], gf[2 * m_21 + 1]);
                float2 ds_wv_9 = make_float2(w8[2 * m_21], w8[2 * m_21 + 1]);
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
            reinterpret_cast<int4*>(dv4 + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_packed_9)[0];
        }
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&bk8[0])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 3]))
            : "r"(bsm_at + 14336));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&bk8[4])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 3]))
            : "r"(bsm_at + 21504));
        #pragma unroll
        for (int i_5 = 0; i_5 < 8; i_5++) {
            float _add_68;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_68) : "f"(bk8[i_5]), "f"(tk_w[i_5]));
            bk8[i_5] = _add_68;
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 14336), "f"(bk8[0]), "f"(bk8[1]), "f"(bk8[2]), "f"(bk8[3]) : "memory");
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 21504), "f"(bk8[4]), "f"(bk8[5]), "f"(bk8[6]), "f"(bk8[7]) : "memory");
        nblk = nblk + 1;
        if (nblk == 64) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&bk8[0])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 3]))
                : "r"(bsm_at + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&bk8[4])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 3]))
                : "r"(bsm_at + 7168));
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)base) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_6 = 0; i_6 < 4; i_6++) {
                    float _add_70;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_70) : "f"(f4[i_6]), "f"(bk8[i_6]));
                    f4[i_6] = _add_70;
                }
            } else {
                #pragma unroll
                for (int i_7 = 0; i_7 < 4; i_7++) {
                    f4[i_7] = bk8[i_7];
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
                for (int i_8 = 0; i_8 < 4; i_8++) {
                    float _add_72;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_72) : "f"(f4[i_8]), "f"(bk8[4 + i_8]));
                    f4[i_8] = _add_72;
                }
            } else {
                #pragma unroll
                for (int i_9 = 0; i_9 < 4; i_9++) {
                    f4[i_9] = bk8[4 + i_9];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 4))) + 0) = _v4;
            }
            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 0), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f) : "memory");
            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 7168), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f) : "memory");
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&bk8[0])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 3]))
                : "r"(bsm_at + 14336));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&bk8[4])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 3]))
                : "r"(bsm_at + 21504));
            if (nclosed != 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 3584)) + 0);
                    f4[0 + 0] = _v4.x;
                    f4[0 + 1] = _v4.y;
                    f4[0 + 2] = _v4.z;
                    f4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int i_10 = 0; i_10 < 4; i_10++) {
                    float _add_74;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_74) : "f"(f4[i_10]), "f"(bk8[i_10]));
                    f4[i_10] = _add_74;
                }
            } else {
                #pragma unroll
                for (int i_11 = 0; i_11 < 4; i_11++) {
                    f4[i_11] = bk8[i_11];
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
                for (int i_12 = 0; i_12 < 4; i_12++) {
                    float _add_76;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_76) : "f"(f4[i_12]), "f"(bk8[4 + i_12]));
                    f4[i_12] = _add_76;
                }
            } else {
                #pragma unroll
                for (int i_13 = 0; i_13 < 4; i_13++) {
                    f4[i_13] = bk8[4 + i_13];
                }
            }
            {
                float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
                *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 3584 + 4))) + 0) = _v4;
            }
            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 14336), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f) : "memory");
            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(bsm_at + 21504), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f) : "memory");
            nclosed = 1;
            nblk = 0;
        }
        #pragma unroll
        for (int i_14 = 0; i_14 < 3; i_14++) {
            st[i_14] = sn[i_14];
        }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&bk8[0])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 3]))
        : "r"(bsm_at + 0));
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&bk8[4])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 3]))
        : "r"(bsm_at + 7168));
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)base) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_14_1 = 0; i_14_1 < 4; i_14_1++) {
            float _add_78;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_78) : "f"(f4[i_14_1]), "f"(bk8[i_14_1]));
            f4[i_14_1] = _add_78;
        }
    } else {
        #pragma unroll
        for (int i_15 = 0; i_15 < 4; i_15++) {
            f4[i_15] = bk8[i_15];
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
        for (int i_16 = 0; i_16 < 4; i_16++) {
            float _add_80;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_80) : "f"(f4[i_16]), "f"(bk8[4 + i_16]));
            f4[i_16] = _add_80;
        }
    } else {
        #pragma unroll
        for (int i_17 = 0; i_17 < 4; i_17++) {
            f4[i_17] = bk8[4 + i_17];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 4))) + 0) = _v4;
    }
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&bk8[0])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(0) + 3]))
        : "r"(bsm_at + 14336));
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&bk8[4])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk8[(4) + 3]))
        : "r"(bsm_at + 21504));
    if (nclosed != 0) {
        {
            float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + ((long long)first * 7168ll + (long long)(base + 3584)) + 0);
            f4[0 + 0] = _v4.x;
            f4[0 + 1] = _v4.y;
            f4[0 + 2] = _v4.z;
            f4[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int i_18 = 0; i_18 < 4; i_18++) {
            float _add_82;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_82) : "f"(f4[i_18]), "f"(bk8[i_18]));
            f4[i_18] = _add_82;
        }
    } else {
        #pragma unroll
        for (int i_19 = 0; i_19 < 4; i_19++) {
            f4[i_19] = bk8[i_19];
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
        for (int i_20 = 0; i_20 < 4; i_20++) {
            float _add_84;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_84) : "f"(f4[i_20]), "f"(bk8[4 + i_20]));
            f4[i_20] = _add_84;
        }
    } else {
        #pragma unroll
        for (int i_21 = 0; i_21 < 4; i_21++) {
            f4[i_21] = bk8[4 + i_21];
        }
    }
    {
        float4 _v4 = make_float4(f4[0 + 0], f4[0 + 1], f4[0 + 2], f4[0 + 3]);
        *reinterpret_cast<float4*>((dw_rows + ((long long)first * 7168ll + (long long)(base + 3584 + 4))) + 0) = _v4;
    }
}

} // extern "C"
