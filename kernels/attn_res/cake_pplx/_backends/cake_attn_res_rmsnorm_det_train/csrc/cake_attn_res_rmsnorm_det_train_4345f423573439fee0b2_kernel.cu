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

extern "C" {

__global__ __launch_bounds__(448, LAUNCH_MIN_BLOCKS) void
kernel_cake_attn_res_rmsnorm_det_train_4345f423573439fee0b2(__nv_bfloat16* __restrict__ dout, __nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ norm_w, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, float* __restrict__ r_norm, __nv_bfloat16* __restrict__ dv0, __nv_bfloat16* __restrict__ dv1, __nv_bfloat16* __restrict__ dv2, __nv_bfloat16* __restrict__ dv3, __nv_bfloat16* __restrict__ dv4, __nv_bfloat16* __restrict__ dv5, __nv_bfloat16* __restrict__ dv6, __nv_bfloat16* __restrict__ dv7, __nv_bfloat16* __restrict__ dv8, float* __restrict__ dw_out, float* __restrict__ dnorm_w_out, int T, int n)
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
    const int _wtab_addr = smem + 0;
    unsigned int* _wsm = reinterpret_cast<unsigned int*>(smem_raw + 1008);
    const int wsm_addr = smem + 1008;
    unsigned int* _nwm = reinterpret_cast<unsigned int*>(smem_raw + 29680);
    const int nwm_addr = smem + 29680;
    unsigned int* _ring = reinterpret_cast<unsigned int*>(smem_raw + 58352);
    const int ring_addr = smem + 58352;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (8) ? (lane) : (8));
    int act = ((lane < n) ? 1 : 0);
    unsigned int my_at = ring_addr + (unsigned int)(16 * tid);
    unsigned int my_wsm = wsm_addr + (unsigned int)(16 * tid);
    alignas(8) float w_tmp_0[8];
    #pragma unroll
    for (int half_0 = 0; half_0 < 2; half_0++) {
        {
            unsigned _v4_0_0;
            unsigned _v4_0_1;
            unsigned _v4_0_2;
            unsigned _v4_0_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_0_0), "=r"(_v4_0_1), "=r"(_v4_0_2), "=r"(_v4_0_3) : "l"((const void*)(w + (base + 4 * half_0) + (0))) : "memory");
            w_tmp_0[4 * half_0 + 0] = __uint_as_float(_v4_0_0);
            w_tmp_0[4 * half_0 + 1] = __uint_as_float(_v4_0_1);
            w_tmp_0[4 * half_0 + 2] = __uint_as_float(_v4_0_2);
            w_tmp_0[4 * half_0 + 3] = __uint_as_float(_v4_0_3);
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(my_wsm + (unsigned int)(7168 * half_0)), "f"(w_tmp_0[4 * half_0]), "f"(w_tmp_0[4 * half_0 + 1]), "f"(w_tmp_0[4 * half_0 + 2]), "f"(w_tmp_0[4 * half_0 + 3]) : "memory");
    }
    alignas(8) float w_tmp_1[8];
    #pragma unroll
    for (int half_1 = 0; half_1 < 2; half_1++) {
        {
            unsigned _v4_1_0;
            unsigned _v4_1_1;
            unsigned _v4_1_2;
            unsigned _v4_1_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_1_0), "=r"(_v4_1_1), "=r"(_v4_1_2), "=r"(_v4_1_3) : "l"((const void*)(w + (base + (3584 + 4 * half_1)) + (0))) : "memory");
            w_tmp_1[4 * half_1 + 0] = __uint_as_float(_v4_1_0);
            w_tmp_1[4 * half_1 + 1] = __uint_as_float(_v4_1_1);
            w_tmp_1[4 * half_1 + 2] = __uint_as_float(_v4_1_2);
            w_tmp_1[4 * half_1 + 3] = __uint_as_float(_v4_1_3);
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(my_wsm + (unsigned int)(7168 * (2 + half_1))), "f"(w_tmp_1[4 * half_1]), "f"(w_tmp_1[4 * half_1 + 1]), "f"(w_tmp_1[4 * half_1 + 2]), "f"(w_tmp_1[4 * half_1 + 3]) : "memory");
    }
    unsigned int my_nwm = nwm_addr + (unsigned int)(16 * tid);
    alignas(8) float nw_tmp_0[8];
    #pragma unroll
    for (int half_2 = 0; half_2 < 2; half_2++) {
        {
            unsigned _v4_2_0;
            unsigned _v4_2_1;
            unsigned _v4_2_2;
            unsigned _v4_2_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_2_0), "=r"(_v4_2_1), "=r"(_v4_2_2), "=r"(_v4_2_3) : "l"((const void*)(norm_w + (base + 4 * half_2) + (0))) : "memory");
            nw_tmp_0[4 * half_2 + 0] = __uint_as_float(_v4_2_0);
            nw_tmp_0[4 * half_2 + 1] = __uint_as_float(_v4_2_1);
            nw_tmp_0[4 * half_2 + 2] = __uint_as_float(_v4_2_2);
            nw_tmp_0[4 * half_2 + 3] = __uint_as_float(_v4_2_3);
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(my_nwm + (unsigned int)(7168 * half_2)), "f"(nw_tmp_0[4 * half_2]), "f"(nw_tmp_0[4 * half_2 + 1]), "f"(nw_tmp_0[4 * half_2 + 2]), "f"(nw_tmp_0[4 * half_2 + 3]) : "memory");
    }
    alignas(8) float nw_tmp_1[8];
    #pragma unroll
    for (int half_3 = 0; half_3 < 2; half_3++) {
        {
            unsigned _v4_3_0;
            unsigned _v4_3_1;
            unsigned _v4_3_2;
            unsigned _v4_3_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_3_0), "=r"(_v4_3_1), "=r"(_v4_3_2), "=r"(_v4_3_3) : "l"((const void*)(norm_w + (base + (3584 + 4 * half_3)) + (0))) : "memory");
            nw_tmp_1[4 * half_3 + 0] = __uint_as_float(_v4_3_0);
            nw_tmp_1[4 * half_3 + 1] = __uint_as_float(_v4_3_1);
            nw_tmp_1[4 * half_3 + 2] = __uint_as_float(_v4_3_2);
            nw_tmp_1[4 * half_3 + 3] = __uint_as_float(_v4_3_3);
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(my_nwm + (unsigned int)(7168 * (2 + half_3))), "f"(nw_tmp_1[4 * half_3]), "f"(nw_tmp_1[4 * half_3 + 1]), "f"(nw_tmp_1[4 * half_3 + 2]), "f"(nw_tmp_1[4 * half_3 + 3]) : "memory");
    }
    alignas(8) float dw_acc[16];
    alignas(8) float dnw_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        dw_acc[i] = 0.0f;
        dnw_acc[i] = 0.0f;
    }
    alignas(8) float h_reg[16];
    alignas(8) float gw_reg[16];
    alignas(8) unsigned int dy_w[8];
    alignas(8) unsigned int v_w[8];
    alignas(8) float part[16];
    int xs = 0;
    if (first < T) {
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 0 + 0), "l"(dout + ((long long)first * 7168ll + (long long)base)));
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(my_at + 0 + 7168), "l"(dout + ((long long)first * 7168ll + (long long)(base + 3584))));
    }
    asm volatile("cp.async.commit_group;");
    if (0 < n) {
        if (first < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 14336 + 0), "l"(v0 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 14336 + 7168), "l"(v0 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (1 < n) {
        if (first < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 28672 + 0), "l"(v1 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 28672 + 7168), "l"(v1 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (2 < n) {
        if (first < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 43008 + 0), "l"(v2 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 43008 + 7168), "l"(v2 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (3 < n) {
        if (first < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 57344 + 0), "l"(v3 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 57344 + 7168), "l"(v3 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (4 < n) {
        if (first < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 0), "l"(v4 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 71680 + 7168), "l"(v4 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (5 < n) {
        if (first < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 0), "l"(v5 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 86016 + 7168), "l"(v5 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (6 < n) {
        if (first < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 0), "l"(v6 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 100352 + 7168), "l"(v6 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (7 < n) {
        if (first < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 114688 + 0), "l"(v7 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 114688 + 7168), "l"(v7 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (8 < n) {
        if (first < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 129024 + 0), "l"(v8 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(my_at + 129024 + 7168), "l"(v8 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll 1
    for (int t = first; t < T; t += step) {
        unsigned int cur_at = my_at;
        int nxt = t + step;
        float tp_l = 0.0f;
        float tr_l = 0.0f;
        float td_l = 0.0f;
        if (act != 0) {
            long long sc_at = (long long)t * (long long)n + (long long)jl;
            tp_l = p[sc_at];
            tr_l = r[sc_at];
            td_l = d[sc_at];
        }
        float rn_t = r_norm[(long long)t];
        asm volatile("cp.async.wait_group 9;");
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&dy_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&dy_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&dy_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&dy_w[(0) + 3]))
            : "r"(cur_at + 0));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&dy_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&dy_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&dy_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&dy_w[(4) + 3]))
            : "r"(cur_at + 7168));
        if (nxt < T) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(cur_at + 0), "l"(dout + ((long long)nxt * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(cur_at + 7168), "l"(dout + ((long long)nxt * 7168ll + (long long)(base + 3584))));
        }
        asm volatile("cp.async.commit_group;");
        alignas(8) float nw_f_0[8];
        #pragma unroll
        for (int half_4 = 0; half_4 < 2; half_4++) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[4 * half_4])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[(4 * half_4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[(4 * half_4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[(4 * half_4) + 3]))
                : "r"(my_nwm + (unsigned int)(7168 * half_4)));
        }
        #pragma unroll
        for (int m_0 = 0; m_0 < 4; m_0++) {
            float2 dy_f2_0 = cake_bf16x2_to_f32x2(__as_bf16x2(dy_w[m_0]));
            float2 nw_f2_0 = make_float2(nw_f_0[2 * m_0], nw_f_0[2 * m_0 + 1]);
            float2 gw_f2_0;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gw_f2_0) : "l"(*(const unsigned long long*)&dy_f2_0), "l"(*(const unsigned long long*)&nw_f2_0));
            gw_reg[2 * m_0] = gw_f2_0.x;
            gw_reg[2 * m_0 + 1] = gw_f2_0.y;
        }
        alignas(8) float nw_f_1[8];
        #pragma unroll
        for (int half_5 = 0; half_5 < 2; half_5++) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[4 * half_5])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[(4 * half_5) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[(4 * half_5) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[(4 * half_5) + 3]))
                : "r"(my_nwm + (unsigned int)(7168 * (2 + half_5))));
        }
        #pragma unroll
        for (int m_1 = 0; m_1 < 4; m_1++) {
            float2 dy_f2_1 = cake_bf16x2_to_f32x2(__as_bf16x2(dy_w[4 + m_1]));
            float2 nw_f2_1 = make_float2(nw_f_1[2 * m_1], nw_f_1[2 * m_1 + 1]);
            float2 gw_f2_1;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&gw_f2_1) : "l"(*(const unsigned long long*)&dy_f2_1), "l"(*(const unsigned long long*)&nw_f2_1));
            gw_reg[8 + 2 * m_1] = gw_f2_1.x;
            gw_reg[8 + 2 * m_1 + 1] = gw_f2_1.y;
        }
        #pragma unroll
        for (int i_1 = 0; i_1 < 16; i_1++) {
            h_reg[i_1] = 0.0f;
        }
        #pragma unroll
        for (int i_2 = 0; i_2 < 16; i_2++) {
            part[i_2] = 0.0f;
        }
        asm volatile("cp.async.wait_group 9;");
        float pj_s_0 = __shfl_sync(0xFFFFFFFF, tp_l, 0);
        if (0 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 14336 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 14336 + 7168));
            float2 pj2_0 = make_float2(pj_s_0, pj_s_0);
            alignas(8) float u_sum_0[4];
            u_sum_0[0] = 0.0f;
            u_sum_0[1] = 0.0f;
            #pragma unroll
            for (int m_2 = 0; m_2 < 4; m_2++) {
                float2 vf2_0 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_2]));
                float2 hf2_0 = fma_f32x2_rn_noftz(pj2_0, vf2_0, make_float2(h_reg[2 * m_2], h_reg[2 * m_2 + 1]));
                h_reg[2 * m_2] = hf2_0.x;
                h_reg[2 * m_2 + 1] = hf2_0.y;
                float2 uf2_0 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_2], gw_reg[2 * m_2 + 1]), vf2_0, make_float2(u_sum_0[0], u_sum_0[1]));
                u_sum_0[0] = uf2_0.x;
                u_sum_0[1] = uf2_0.y;
            }
            u_sum_0[2] = 0.0f;
            u_sum_0[3] = 0.0f;
            #pragma unroll
            for (int m_3 = 0; m_3 < 4; m_3++) {
                float2 vf2_1 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_3]));
                float2 hf2_1 = fma_f32x2_rn_noftz(pj2_0, vf2_1, make_float2(h_reg[8 + 2 * m_3], h_reg[8 + 2 * m_3 + 1]));
                h_reg[8 + 2 * m_3] = hf2_1.x;
                h_reg[8 + 2 * m_3 + 1] = hf2_1.y;
                float2 uf2_1 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_3], gw_reg[8 + 2 * m_3 + 1]), vf2_1, make_float2(u_sum_0[2], u_sum_0[3]));
                u_sum_0[2] = uf2_1.x;
                u_sum_0[3] = uf2_1.y;
            }
            float _add_5;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_5) : "f"(u_sum_0[0]), "f"(u_sum_0[1]));
            float _add_6;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_6) : "f"(u_sum_0[2]), "f"(u_sum_0[3]));
            float _add_4;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_4) : "f"(_add_5), "f"(_add_6));
            part[0] = _add_4;
        }
        asm volatile("cp.async.wait_group 8;");
        float pj_s_1 = __shfl_sync(0xFFFFFFFF, tp_l, 1);
        if (1 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 28672 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 28672 + 7168));
            float2 pj2_1 = make_float2(pj_s_1, pj_s_1);
            alignas(8) float u_sum_1[4];
            u_sum_1[0] = 0.0f;
            u_sum_1[1] = 0.0f;
            #pragma unroll
            for (int m_4 = 0; m_4 < 4; m_4++) {
                float2 vf2_2 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_4]));
                float2 hf2_2 = fma_f32x2_rn_noftz(pj2_1, vf2_2, make_float2(h_reg[2 * m_4], h_reg[2 * m_4 + 1]));
                h_reg[2 * m_4] = hf2_2.x;
                h_reg[2 * m_4 + 1] = hf2_2.y;
                float2 uf2_2 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_4], gw_reg[2 * m_4 + 1]), vf2_2, make_float2(u_sum_1[0], u_sum_1[1]));
                u_sum_1[0] = uf2_2.x;
                u_sum_1[1] = uf2_2.y;
            }
            u_sum_1[2] = 0.0f;
            u_sum_1[3] = 0.0f;
            #pragma unroll
            for (int m_5 = 0; m_5 < 4; m_5++) {
                float2 vf2_3 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_5]));
                float2 hf2_3 = fma_f32x2_rn_noftz(pj2_1, vf2_3, make_float2(h_reg[8 + 2 * m_5], h_reg[8 + 2 * m_5 + 1]));
                h_reg[8 + 2 * m_5] = hf2_3.x;
                h_reg[8 + 2 * m_5 + 1] = hf2_3.y;
                float2 uf2_3 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_5], gw_reg[8 + 2 * m_5 + 1]), vf2_3, make_float2(u_sum_1[2], u_sum_1[3]));
                u_sum_1[2] = uf2_3.x;
                u_sum_1[3] = uf2_3.y;
            }
            float _add_8;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_8) : "f"(u_sum_1[0]), "f"(u_sum_1[1]));
            float _add_9;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_9) : "f"(u_sum_1[2]), "f"(u_sum_1[3]));
            float _add_7;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_7) : "f"(_add_8), "f"(_add_9));
            part[1] = _add_7;
        }
        asm volatile("cp.async.wait_group 7;");
        float pj_s_2 = __shfl_sync(0xFFFFFFFF, tp_l, 2);
        if (2 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 43008 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 43008 + 7168));
            float2 pj2_2 = make_float2(pj_s_2, pj_s_2);
            alignas(8) float u_sum_2[4];
            u_sum_2[0] = 0.0f;
            u_sum_2[1] = 0.0f;
            #pragma unroll
            for (int m_6 = 0; m_6 < 4; m_6++) {
                float2 vf2_4 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_6]));
                float2 hf2_4 = fma_f32x2_rn_noftz(pj2_2, vf2_4, make_float2(h_reg[2 * m_6], h_reg[2 * m_6 + 1]));
                h_reg[2 * m_6] = hf2_4.x;
                h_reg[2 * m_6 + 1] = hf2_4.y;
                float2 uf2_4 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_6], gw_reg[2 * m_6 + 1]), vf2_4, make_float2(u_sum_2[0], u_sum_2[1]));
                u_sum_2[0] = uf2_4.x;
                u_sum_2[1] = uf2_4.y;
            }
            u_sum_2[2] = 0.0f;
            u_sum_2[3] = 0.0f;
            #pragma unroll
            for (int m_7 = 0; m_7 < 4; m_7++) {
                float2 vf2_5 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_7]));
                float2 hf2_5 = fma_f32x2_rn_noftz(pj2_2, vf2_5, make_float2(h_reg[8 + 2 * m_7], h_reg[8 + 2 * m_7 + 1]));
                h_reg[8 + 2 * m_7] = hf2_5.x;
                h_reg[8 + 2 * m_7 + 1] = hf2_5.y;
                float2 uf2_5 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_7], gw_reg[8 + 2 * m_7 + 1]), vf2_5, make_float2(u_sum_2[2], u_sum_2[3]));
                u_sum_2[2] = uf2_5.x;
                u_sum_2[3] = uf2_5.y;
            }
            float _add_11;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_11) : "f"(u_sum_2[0]), "f"(u_sum_2[1]));
            float _add_12;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_12) : "f"(u_sum_2[2]), "f"(u_sum_2[3]));
            float _add_10;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_10) : "f"(_add_11), "f"(_add_12));
            part[2] = _add_10;
        }
        asm volatile("cp.async.wait_group 6;");
        float pj_s_3 = __shfl_sync(0xFFFFFFFF, tp_l, 3);
        if (3 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 57344 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 57344 + 7168));
            float2 pj2_3 = make_float2(pj_s_3, pj_s_3);
            alignas(8) float u_sum_3[4];
            u_sum_3[0] = 0.0f;
            u_sum_3[1] = 0.0f;
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float2 vf2_6 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_8]));
                float2 hf2_6 = fma_f32x2_rn_noftz(pj2_3, vf2_6, make_float2(h_reg[2 * m_8], h_reg[2 * m_8 + 1]));
                h_reg[2 * m_8] = hf2_6.x;
                h_reg[2 * m_8 + 1] = hf2_6.y;
                float2 uf2_6 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_8], gw_reg[2 * m_8 + 1]), vf2_6, make_float2(u_sum_3[0], u_sum_3[1]));
                u_sum_3[0] = uf2_6.x;
                u_sum_3[1] = uf2_6.y;
            }
            u_sum_3[2] = 0.0f;
            u_sum_3[3] = 0.0f;
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float2 vf2_7 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_9]));
                float2 hf2_7 = fma_f32x2_rn_noftz(pj2_3, vf2_7, make_float2(h_reg[8 + 2 * m_9], h_reg[8 + 2 * m_9 + 1]));
                h_reg[8 + 2 * m_9] = hf2_7.x;
                h_reg[8 + 2 * m_9 + 1] = hf2_7.y;
                float2 uf2_7 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_9], gw_reg[8 + 2 * m_9 + 1]), vf2_7, make_float2(u_sum_3[2], u_sum_3[3]));
                u_sum_3[2] = uf2_7.x;
                u_sum_3[3] = uf2_7.y;
            }
            float _add_14;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_14) : "f"(u_sum_3[0]), "f"(u_sum_3[1]));
            float _add_15;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_15) : "f"(u_sum_3[2]), "f"(u_sum_3[3]));
            float _add_13;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_13) : "f"(_add_14), "f"(_add_15));
            part[3] = _add_13;
        }
        asm volatile("cp.async.wait_group 5;");
        float pj_s_4 = __shfl_sync(0xFFFFFFFF, tp_l, 4);
        if (4 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 71680 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 71680 + 7168));
            float2 pj2_4 = make_float2(pj_s_4, pj_s_4);
            alignas(8) float u_sum_4[4];
            u_sum_4[0] = 0.0f;
            u_sum_4[1] = 0.0f;
            #pragma unroll
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float2 vf2_8 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_10]));
                float2 hf2_8 = fma_f32x2_rn_noftz(pj2_4, vf2_8, make_float2(h_reg[2 * m_10], h_reg[2 * m_10 + 1]));
                h_reg[2 * m_10] = hf2_8.x;
                h_reg[2 * m_10 + 1] = hf2_8.y;
                float2 uf2_8 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_10], gw_reg[2 * m_10 + 1]), vf2_8, make_float2(u_sum_4[0], u_sum_4[1]));
                u_sum_4[0] = uf2_8.x;
                u_sum_4[1] = uf2_8.y;
            }
            u_sum_4[2] = 0.0f;
            u_sum_4[3] = 0.0f;
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float2 vf2_9 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_11]));
                float2 hf2_9 = fma_f32x2_rn_noftz(pj2_4, vf2_9, make_float2(h_reg[8 + 2 * m_11], h_reg[8 + 2 * m_11 + 1]));
                h_reg[8 + 2 * m_11] = hf2_9.x;
                h_reg[8 + 2 * m_11 + 1] = hf2_9.y;
                float2 uf2_9 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_11], gw_reg[8 + 2 * m_11 + 1]), vf2_9, make_float2(u_sum_4[2], u_sum_4[3]));
                u_sum_4[2] = uf2_9.x;
                u_sum_4[3] = uf2_9.y;
            }
            float _add_17;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_17) : "f"(u_sum_4[0]), "f"(u_sum_4[1]));
            float _add_18;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_18) : "f"(u_sum_4[2]), "f"(u_sum_4[3]));
            float _add_16;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_16) : "f"(_add_17), "f"(_add_18));
            part[4] = _add_16;
        }
        asm volatile("cp.async.wait_group 4;");
        float pj_s_5 = __shfl_sync(0xFFFFFFFF, tp_l, 5);
        if (5 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 86016 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 86016 + 7168));
            float2 pj2_5 = make_float2(pj_s_5, pj_s_5);
            alignas(8) float u_sum_5[4];
            u_sum_5[0] = 0.0f;
            u_sum_5[1] = 0.0f;
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 vf2_10 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_12]));
                float2 hf2_10 = fma_f32x2_rn_noftz(pj2_5, vf2_10, make_float2(h_reg[2 * m_12], h_reg[2 * m_12 + 1]));
                h_reg[2 * m_12] = hf2_10.x;
                h_reg[2 * m_12 + 1] = hf2_10.y;
                float2 uf2_10 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_12], gw_reg[2 * m_12 + 1]), vf2_10, make_float2(u_sum_5[0], u_sum_5[1]));
                u_sum_5[0] = uf2_10.x;
                u_sum_5[1] = uf2_10.y;
            }
            u_sum_5[2] = 0.0f;
            u_sum_5[3] = 0.0f;
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float2 vf2_11 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_13]));
                float2 hf2_11 = fma_f32x2_rn_noftz(pj2_5, vf2_11, make_float2(h_reg[8 + 2 * m_13], h_reg[8 + 2 * m_13 + 1]));
                h_reg[8 + 2 * m_13] = hf2_11.x;
                h_reg[8 + 2 * m_13 + 1] = hf2_11.y;
                float2 uf2_11 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_13], gw_reg[8 + 2 * m_13 + 1]), vf2_11, make_float2(u_sum_5[2], u_sum_5[3]));
                u_sum_5[2] = uf2_11.x;
                u_sum_5[3] = uf2_11.y;
            }
            float _add_20;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_20) : "f"(u_sum_5[0]), "f"(u_sum_5[1]));
            float _add_21;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_21) : "f"(u_sum_5[2]), "f"(u_sum_5[3]));
            float _add_19;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_19) : "f"(_add_20), "f"(_add_21));
            part[5] = _add_19;
        }
        asm volatile("cp.async.wait_group 3;");
        float pj_s_6 = __shfl_sync(0xFFFFFFFF, tp_l, 6);
        if (6 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 100352 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 100352 + 7168));
            float2 pj2_6 = make_float2(pj_s_6, pj_s_6);
            alignas(8) float u_sum_6[4];
            u_sum_6[0] = 0.0f;
            u_sum_6[1] = 0.0f;
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 vf2_12 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_14]));
                float2 hf2_12 = fma_f32x2_rn_noftz(pj2_6, vf2_12, make_float2(h_reg[2 * m_14], h_reg[2 * m_14 + 1]));
                h_reg[2 * m_14] = hf2_12.x;
                h_reg[2 * m_14 + 1] = hf2_12.y;
                float2 uf2_12 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_14], gw_reg[2 * m_14 + 1]), vf2_12, make_float2(u_sum_6[0], u_sum_6[1]));
                u_sum_6[0] = uf2_12.x;
                u_sum_6[1] = uf2_12.y;
            }
            u_sum_6[2] = 0.0f;
            u_sum_6[3] = 0.0f;
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float2 vf2_13 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_15]));
                float2 hf2_13 = fma_f32x2_rn_noftz(pj2_6, vf2_13, make_float2(h_reg[8 + 2 * m_15], h_reg[8 + 2 * m_15 + 1]));
                h_reg[8 + 2 * m_15] = hf2_13.x;
                h_reg[8 + 2 * m_15 + 1] = hf2_13.y;
                float2 uf2_13 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_15], gw_reg[8 + 2 * m_15 + 1]), vf2_13, make_float2(u_sum_6[2], u_sum_6[3]));
                u_sum_6[2] = uf2_13.x;
                u_sum_6[3] = uf2_13.y;
            }
            float _add_23;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_23) : "f"(u_sum_6[0]), "f"(u_sum_6[1]));
            float _add_24;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_24) : "f"(u_sum_6[2]), "f"(u_sum_6[3]));
            float _add_22;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_22) : "f"(_add_23), "f"(_add_24));
            part[6] = _add_22;
        }
        asm volatile("cp.async.wait_group 2;");
        float pj_s_7 = __shfl_sync(0xFFFFFFFF, tp_l, 7);
        if (7 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 114688 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 114688 + 7168));
            float2 pj2_7 = make_float2(pj_s_7, pj_s_7);
            alignas(8) float u_sum_7[4];
            u_sum_7[0] = 0.0f;
            u_sum_7[1] = 0.0f;
            #pragma unroll
            for (int m_16 = 0; m_16 < 4; m_16++) {
                float2 vf2_14 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_16]));
                float2 hf2_14 = fma_f32x2_rn_noftz(pj2_7, vf2_14, make_float2(h_reg[2 * m_16], h_reg[2 * m_16 + 1]));
                h_reg[2 * m_16] = hf2_14.x;
                h_reg[2 * m_16 + 1] = hf2_14.y;
                float2 uf2_14 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_16], gw_reg[2 * m_16 + 1]), vf2_14, make_float2(u_sum_7[0], u_sum_7[1]));
                u_sum_7[0] = uf2_14.x;
                u_sum_7[1] = uf2_14.y;
            }
            u_sum_7[2] = 0.0f;
            u_sum_7[3] = 0.0f;
            #pragma unroll
            for (int m_17 = 0; m_17 < 4; m_17++) {
                float2 vf2_15 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_17]));
                float2 hf2_15 = fma_f32x2_rn_noftz(pj2_7, vf2_15, make_float2(h_reg[8 + 2 * m_17], h_reg[8 + 2 * m_17 + 1]));
                h_reg[8 + 2 * m_17] = hf2_15.x;
                h_reg[8 + 2 * m_17 + 1] = hf2_15.y;
                float2 uf2_15 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_17], gw_reg[8 + 2 * m_17 + 1]), vf2_15, make_float2(u_sum_7[2], u_sum_7[3]));
                u_sum_7[2] = uf2_15.x;
                u_sum_7[3] = uf2_15.y;
            }
            float _add_26;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_26) : "f"(u_sum_7[0]), "f"(u_sum_7[1]));
            float _add_27;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_27) : "f"(u_sum_7[2]), "f"(u_sum_7[3]));
            float _add_25;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_25) : "f"(_add_26), "f"(_add_27));
            part[7] = _add_25;
        }
        asm volatile("cp.async.wait_group 1;");
        float pj_s_8 = __shfl_sync(0xFFFFFFFF, tp_l, 8);
        if (8 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 129024 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 129024 + 7168));
            float2 pj2_8 = make_float2(pj_s_8, pj_s_8);
            alignas(8) float u_sum_8[4];
            u_sum_8[0] = 0.0f;
            u_sum_8[1] = 0.0f;
            #pragma unroll
            for (int m_18 = 0; m_18 < 4; m_18++) {
                float2 vf2_16 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_18]));
                float2 hf2_16 = fma_f32x2_rn_noftz(pj2_8, vf2_16, make_float2(h_reg[2 * m_18], h_reg[2 * m_18 + 1]));
                h_reg[2 * m_18] = hf2_16.x;
                h_reg[2 * m_18 + 1] = hf2_16.y;
                float2 uf2_16 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_18], gw_reg[2 * m_18 + 1]), vf2_16, make_float2(u_sum_8[0], u_sum_8[1]));
                u_sum_8[0] = uf2_16.x;
                u_sum_8[1] = uf2_16.y;
            }
            u_sum_8[2] = 0.0f;
            u_sum_8[3] = 0.0f;
            #pragma unroll
            for (int m_19 = 0; m_19 < 4; m_19++) {
                float2 vf2_17 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_19]));
                float2 hf2_17 = fma_f32x2_rn_noftz(pj2_8, vf2_17, make_float2(h_reg[8 + 2 * m_19], h_reg[8 + 2 * m_19 + 1]));
                h_reg[8 + 2 * m_19] = hf2_17.x;
                h_reg[8 + 2 * m_19 + 1] = hf2_17.y;
                float2 uf2_17 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_19], gw_reg[8 + 2 * m_19 + 1]), vf2_17, make_float2(u_sum_8[2], u_sum_8[3]));
                u_sum_8[2] = uf2_17.x;
                u_sum_8[3] = uf2_17.y;
            }
            float _add_29;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_29) : "f"(u_sum_8[0]), "f"(u_sum_8[1]));
            float _add_30;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_30) : "f"(u_sum_8[2]), "f"(u_sum_8[3]));
            float _add_28;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_28) : "f"(_add_29), "f"(_add_30));
            part[8] = _add_28;
        }
        float2 rn_t2 = make_float2(rn_t, rn_t);
        #pragma unroll
        for (int m_20 = 0; m_20 < 4; m_20++) {
            float2 dy_f2_2 = cake_bf16x2_to_f32x2(__as_bf16x2(dy_w[m_20]));
            float2 _f32x2_mul_a_31 = make_float2(h_reg[2 * m_20], h_reg[2 * m_20 + 1]);
            float2 hn_f2_0;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&hn_f2_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_31), "l"(*(const unsigned long long*)&rn_t2));
            float2 dnw_f2_0 = fma_f32x2_rn_noftz(dy_f2_2, hn_f2_0, make_float2(dnw_acc[2 * m_20], dnw_acc[2 * m_20 + 1]));
            dnw_acc[2 * m_20] = dnw_f2_0.x;
            dnw_acc[2 * m_20 + 1] = dnw_f2_0.y;
        }
        #pragma unroll
        for (int m_21 = 0; m_21 < 4; m_21++) {
            float2 dy_f2_3 = cake_bf16x2_to_f32x2(__as_bf16x2(dy_w[4 + m_21]));
            float2 _f32x2_mul_a_32 = make_float2(h_reg[8 + 2 * m_21], h_reg[8 + 2 * m_21 + 1]);
            float2 hn_f2_1;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&hn_f2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_32), "l"(*(const unsigned long long*)&rn_t2));
            float2 dnw_f2_1 = fma_f32x2_rn_noftz(dy_f2_3, hn_f2_1, make_float2(dnw_acc[8 + 2 * m_21], dnw_acc[8 + 2 * m_21 + 1]));
            dnw_acc[8 + 2 * m_21] = dnw_f2_1.x;
            dnw_acc[8 + 2 * m_21 + 1] = dnw_f2_1.y;
        }
        #pragma unroll
        for (int i_0 = 0; i_0 < 8; i_0++) {
            int ws_upper_0 = lane & 16;
            float ws_keep_0 = ((ws_upper_0 != 0) ? part[8 + i_0] : part[i_0]);
            float ws_send_0 = ((ws_upper_0 != 0) ? part[i_0] : part[8 + i_0]);
            float _shfl_xor_sync_33 = __shfl_xor_sync(0xFFFFFFFF, ws_send_0, 16);
            part[i_0] = ws_keep_0 + _shfl_xor_sync_33;
        }
        #pragma unroll
        for (int i_1_1 = 0; i_1_1 < 4; i_1_1++) {
            int ws_upper_1 = lane & 8;
            float ws_keep_1 = ((ws_upper_1 != 0) ? part[4 + i_1_1] : part[i_1_1]);
            float ws_send_1 = ((ws_upper_1 != 0) ? part[i_1_1] : part[4 + i_1_1]);
            float _shfl_xor_sync_34 = __shfl_xor_sync(0xFFFFFFFF, ws_send_1, 8);
            part[i_1_1] = ws_keep_1 + _shfl_xor_sync_34;
        }
        #pragma unroll
        for (int i_2_1 = 0; i_2_1 < 2; i_2_1++) {
            int ws_upper_2 = lane & 4;
            float ws_keep_2 = ((ws_upper_2 != 0) ? part[2 + i_2_1] : part[i_2_1]);
            float ws_send_2 = ((ws_upper_2 != 0) ? part[i_2_1] : part[2 + i_2_1]);
            float _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, ws_send_2, 4);
            part[i_2_1] = ws_keep_2 + _shfl_xor_sync_35;
        }
        #pragma unroll
        for (int i_3 = 0; i_3 < 1; i_3++) {
            int ws_upper_3 = lane & 2;
            float ws_keep_3 = ((ws_upper_3 != 0) ? part[1 + i_3] : part[i_3]);
            float ws_send_3 = ((ws_upper_3 != 0) ? part[i_3] : part[1 + i_3]);
            float _shfl_xor_sync_36 = __shfl_xor_sync(0xFFFFFFFF, ws_send_3, 2);
            part[i_3] = ws_keep_3 + _shfl_xor_sync_36;
        }
        float ws_own = part[0];
        float _shfl_xor_sync_37 = __shfl_xor_sync(0xFFFFFFFF, ws_own, 1);
        ws_own = ws_own + _shfl_xor_sync_37;
        float rn_word = ws_own;
        int rn_row = xs * 126;
        if ((lane & 1) == 0) {
            if (lane >> 1 < 9) {
                wtab[rn_row + warp * 9 + (lane >> 1)] = rn_word;
            }
        }
        __syncthreads();
        alignas(8) float tr_w[14];
        #pragma unroll
        for (int wi = 0; wi < 14; wi++) {
            tr_w[wi] = wtab[rn_row + jl + wi * 9];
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
        float rn_tot = tr_w[0];
        xs = 1 - xs;
        float u_tot = rn_tot;
        float pu_sum = ((act != 0) ? tp_l * u_tot : 0.0f);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            pu_sum += __shfl_xor_sync(0xFFFFFFFF, pu_sum, offset);
        float c_norm = rn_t * rn_t * 0.00013950893f * pu_sum;
        float2 cn2 = make_float2(-c_norm, -c_norm);
        #pragma unroll
        for (int m_22 = 0; m_22 < 4; m_22++) {
            float2 _f32x2_mul_b_38 = fma_f32x2_rn_noftz(cn2, make_float2(h_reg[2 * m_22], h_reg[2 * m_22 + 1]), make_float2(gw_reg[2 * m_22], gw_reg[2 * m_22 + 1]));
            float2 dh_f2_0;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dh_f2_0) : "l"(*(const unsigned long long*)&rn_t2), "l"(*(const unsigned long long*)&_f32x2_mul_b_38));
            gw_reg[2 * m_22] = dh_f2_0.x;
            gw_reg[2 * m_22 + 1] = dh_f2_0.y;
        }
        #pragma unroll
        for (int m_23 = 0; m_23 < 4; m_23++) {
            float2 _f32x2_mul_b_39 = fma_f32x2_rn_noftz(cn2, make_float2(h_reg[8 + 2 * m_23], h_reg[8 + 2 * m_23 + 1]), make_float2(gw_reg[8 + 2 * m_23], gw_reg[8 + 2 * m_23 + 1]));
            float2 dh_f2_1;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dh_f2_1) : "l"(*(const unsigned long long*)&rn_t2), "l"(*(const unsigned long long*)&_f32x2_mul_b_39));
            gw_reg[8 + 2 * m_23] = dh_f2_1.x;
            gw_reg[8 + 2 * m_23 + 1] = dh_f2_1.y;
        }
        #pragma unroll
        for (int i_4 = 0; i_4 < 16; i_4++) {
            part[i_4] = 0.0f;
        }
        if (0 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 14336 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 14336 + 7168));
            alignas(8) float dp_sum_0[4];
            dp_sum_0[0] = 0.0f;
            dp_sum_0[1] = 0.0f;
            #pragma unroll
            for (int m_24 = 0; m_24 < 4; m_24++) {
                float2 vf2_18 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_24]));
                float2 df2_0 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_24], gw_reg[2 * m_24 + 1]), vf2_18, make_float2(dp_sum_0[0], dp_sum_0[1]));
                dp_sum_0[0] = df2_0.x;
                dp_sum_0[1] = df2_0.y;
            }
            dp_sum_0[2] = 0.0f;
            dp_sum_0[3] = 0.0f;
            #pragma unroll
            for (int m_25 = 0; m_25 < 4; m_25++) {
                float2 vf2_19 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_25]));
                float2 df2_1 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_25], gw_reg[8 + 2 * m_25 + 1]), vf2_19, make_float2(dp_sum_0[2], dp_sum_0[3]));
                dp_sum_0[2] = df2_1.x;
                dp_sum_0[3] = df2_1.y;
            }
            float _add_41;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_41) : "f"(dp_sum_0[0]), "f"(dp_sum_0[1]));
            float _add_42;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_42) : "f"(dp_sum_0[2]), "f"(dp_sum_0[3]));
            float _add_40;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_40) : "f"(_add_41), "f"(_add_42));
            part[0] = _add_40;
        }
        if (1 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 28672 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 28672 + 7168));
            alignas(8) float dp_sum_1[4];
            dp_sum_1[0] = 0.0f;
            dp_sum_1[1] = 0.0f;
            #pragma unroll
            for (int m_26 = 0; m_26 < 4; m_26++) {
                float2 vf2_20 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_26]));
                float2 df2_2 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_26], gw_reg[2 * m_26 + 1]), vf2_20, make_float2(dp_sum_1[0], dp_sum_1[1]));
                dp_sum_1[0] = df2_2.x;
                dp_sum_1[1] = df2_2.y;
            }
            dp_sum_1[2] = 0.0f;
            dp_sum_1[3] = 0.0f;
            #pragma unroll
            for (int m_27 = 0; m_27 < 4; m_27++) {
                float2 vf2_21 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_27]));
                float2 df2_3 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_27], gw_reg[8 + 2 * m_27 + 1]), vf2_21, make_float2(dp_sum_1[2], dp_sum_1[3]));
                dp_sum_1[2] = df2_3.x;
                dp_sum_1[3] = df2_3.y;
            }
            float _add_44;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_44) : "f"(dp_sum_1[0]), "f"(dp_sum_1[1]));
            float _add_45;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_45) : "f"(dp_sum_1[2]), "f"(dp_sum_1[3]));
            float _add_43;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_43) : "f"(_add_44), "f"(_add_45));
            part[1] = _add_43;
        }
        if (2 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 43008 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 43008 + 7168));
            alignas(8) float dp_sum_2[4];
            dp_sum_2[0] = 0.0f;
            dp_sum_2[1] = 0.0f;
            #pragma unroll
            for (int m_28 = 0; m_28 < 4; m_28++) {
                float2 vf2_22 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_28]));
                float2 df2_4 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_28], gw_reg[2 * m_28 + 1]), vf2_22, make_float2(dp_sum_2[0], dp_sum_2[1]));
                dp_sum_2[0] = df2_4.x;
                dp_sum_2[1] = df2_4.y;
            }
            dp_sum_2[2] = 0.0f;
            dp_sum_2[3] = 0.0f;
            #pragma unroll
            for (int m_29 = 0; m_29 < 4; m_29++) {
                float2 vf2_23 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_29]));
                float2 df2_5 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_29], gw_reg[8 + 2 * m_29 + 1]), vf2_23, make_float2(dp_sum_2[2], dp_sum_2[3]));
                dp_sum_2[2] = df2_5.x;
                dp_sum_2[3] = df2_5.y;
            }
            float _add_47;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_47) : "f"(dp_sum_2[0]), "f"(dp_sum_2[1]));
            float _add_48;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_48) : "f"(dp_sum_2[2]), "f"(dp_sum_2[3]));
            float _add_46;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_46) : "f"(_add_47), "f"(_add_48));
            part[2] = _add_46;
        }
        if (3 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 57344 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 57344 + 7168));
            alignas(8) float dp_sum_3[4];
            dp_sum_3[0] = 0.0f;
            dp_sum_3[1] = 0.0f;
            #pragma unroll
            for (int m_30 = 0; m_30 < 4; m_30++) {
                float2 vf2_24 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_30]));
                float2 df2_6 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_30], gw_reg[2 * m_30 + 1]), vf2_24, make_float2(dp_sum_3[0], dp_sum_3[1]));
                dp_sum_3[0] = df2_6.x;
                dp_sum_3[1] = df2_6.y;
            }
            dp_sum_3[2] = 0.0f;
            dp_sum_3[3] = 0.0f;
            #pragma unroll
            for (int m_31 = 0; m_31 < 4; m_31++) {
                float2 vf2_25 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_31]));
                float2 df2_7 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_31], gw_reg[8 + 2 * m_31 + 1]), vf2_25, make_float2(dp_sum_3[2], dp_sum_3[3]));
                dp_sum_3[2] = df2_7.x;
                dp_sum_3[3] = df2_7.y;
            }
            float _add_50;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_50) : "f"(dp_sum_3[0]), "f"(dp_sum_3[1]));
            float _add_51;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_51) : "f"(dp_sum_3[2]), "f"(dp_sum_3[3]));
            float _add_49;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_49) : "f"(_add_50), "f"(_add_51));
            part[3] = _add_49;
        }
        if (4 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 71680 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 71680 + 7168));
            alignas(8) float dp_sum_4[4];
            dp_sum_4[0] = 0.0f;
            dp_sum_4[1] = 0.0f;
            #pragma unroll
            for (int m_32 = 0; m_32 < 4; m_32++) {
                float2 vf2_26 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_32]));
                float2 df2_8 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_32], gw_reg[2 * m_32 + 1]), vf2_26, make_float2(dp_sum_4[0], dp_sum_4[1]));
                dp_sum_4[0] = df2_8.x;
                dp_sum_4[1] = df2_8.y;
            }
            dp_sum_4[2] = 0.0f;
            dp_sum_4[3] = 0.0f;
            #pragma unroll
            for (int m_33 = 0; m_33 < 4; m_33++) {
                float2 vf2_27 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_33]));
                float2 df2_9 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_33], gw_reg[8 + 2 * m_33 + 1]), vf2_27, make_float2(dp_sum_4[2], dp_sum_4[3]));
                dp_sum_4[2] = df2_9.x;
                dp_sum_4[3] = df2_9.y;
            }
            float _add_53;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_53) : "f"(dp_sum_4[0]), "f"(dp_sum_4[1]));
            float _add_54;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_54) : "f"(dp_sum_4[2]), "f"(dp_sum_4[3]));
            float _add_52;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_52) : "f"(_add_53), "f"(_add_54));
            part[4] = _add_52;
        }
        if (5 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 86016 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 86016 + 7168));
            alignas(8) float dp_sum_5[4];
            dp_sum_5[0] = 0.0f;
            dp_sum_5[1] = 0.0f;
            #pragma unroll
            for (int m_34 = 0; m_34 < 4; m_34++) {
                float2 vf2_28 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_34]));
                float2 df2_10 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_34], gw_reg[2 * m_34 + 1]), vf2_28, make_float2(dp_sum_5[0], dp_sum_5[1]));
                dp_sum_5[0] = df2_10.x;
                dp_sum_5[1] = df2_10.y;
            }
            dp_sum_5[2] = 0.0f;
            dp_sum_5[3] = 0.0f;
            #pragma unroll
            for (int m_35 = 0; m_35 < 4; m_35++) {
                float2 vf2_29 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_35]));
                float2 df2_11 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_35], gw_reg[8 + 2 * m_35 + 1]), vf2_29, make_float2(dp_sum_5[2], dp_sum_5[3]));
                dp_sum_5[2] = df2_11.x;
                dp_sum_5[3] = df2_11.y;
            }
            float _add_56;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_56) : "f"(dp_sum_5[0]), "f"(dp_sum_5[1]));
            float _add_57;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_57) : "f"(dp_sum_5[2]), "f"(dp_sum_5[3]));
            float _add_55;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_55) : "f"(_add_56), "f"(_add_57));
            part[5] = _add_55;
        }
        if (6 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 100352 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 100352 + 7168));
            alignas(8) float dp_sum_6[4];
            dp_sum_6[0] = 0.0f;
            dp_sum_6[1] = 0.0f;
            #pragma unroll
            for (int m_36 = 0; m_36 < 4; m_36++) {
                float2 vf2_30 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_36]));
                float2 df2_12 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_36], gw_reg[2 * m_36 + 1]), vf2_30, make_float2(dp_sum_6[0], dp_sum_6[1]));
                dp_sum_6[0] = df2_12.x;
                dp_sum_6[1] = df2_12.y;
            }
            dp_sum_6[2] = 0.0f;
            dp_sum_6[3] = 0.0f;
            #pragma unroll
            for (int m_37 = 0; m_37 < 4; m_37++) {
                float2 vf2_31 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_37]));
                float2 df2_13 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_37], gw_reg[8 + 2 * m_37 + 1]), vf2_31, make_float2(dp_sum_6[2], dp_sum_6[3]));
                dp_sum_6[2] = df2_13.x;
                dp_sum_6[3] = df2_13.y;
            }
            float _add_59;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_59) : "f"(dp_sum_6[0]), "f"(dp_sum_6[1]));
            float _add_60;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_60) : "f"(dp_sum_6[2]), "f"(dp_sum_6[3]));
            float _add_58;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_58) : "f"(_add_59), "f"(_add_60));
            part[6] = _add_58;
        }
        if (7 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 114688 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 114688 + 7168));
            alignas(8) float dp_sum_7[4];
            dp_sum_7[0] = 0.0f;
            dp_sum_7[1] = 0.0f;
            #pragma unroll
            for (int m_38 = 0; m_38 < 4; m_38++) {
                float2 vf2_32 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_38]));
                float2 df2_14 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_38], gw_reg[2 * m_38 + 1]), vf2_32, make_float2(dp_sum_7[0], dp_sum_7[1]));
                dp_sum_7[0] = df2_14.x;
                dp_sum_7[1] = df2_14.y;
            }
            dp_sum_7[2] = 0.0f;
            dp_sum_7[3] = 0.0f;
            #pragma unroll
            for (int m_39 = 0; m_39 < 4; m_39++) {
                float2 vf2_33 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_39]));
                float2 df2_15 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_39], gw_reg[8 + 2 * m_39 + 1]), vf2_33, make_float2(dp_sum_7[2], dp_sum_7[3]));
                dp_sum_7[2] = df2_15.x;
                dp_sum_7[3] = df2_15.y;
            }
            float _add_62;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_62) : "f"(dp_sum_7[0]), "f"(dp_sum_7[1]));
            float _add_63;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_63) : "f"(dp_sum_7[2]), "f"(dp_sum_7[3]));
            float _add_61;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_61) : "f"(_add_62), "f"(_add_63));
            part[7] = _add_61;
        }
        if (8 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(cur_at + 129024 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(cur_at + 129024 + 7168));
            alignas(8) float dp_sum_8[4];
            dp_sum_8[0] = 0.0f;
            dp_sum_8[1] = 0.0f;
            #pragma unroll
            for (int m_40 = 0; m_40 < 4; m_40++) {
                float2 vf2_34 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_40]));
                float2 df2_16 = fma_f32x2_rn_noftz(make_float2(gw_reg[2 * m_40], gw_reg[2 * m_40 + 1]), vf2_34, make_float2(dp_sum_8[0], dp_sum_8[1]));
                dp_sum_8[0] = df2_16.x;
                dp_sum_8[1] = df2_16.y;
            }
            dp_sum_8[2] = 0.0f;
            dp_sum_8[3] = 0.0f;
            #pragma unroll
            for (int m_41 = 0; m_41 < 4; m_41++) {
                float2 vf2_35 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_41]));
                float2 df2_17 = fma_f32x2_rn_noftz(make_float2(gw_reg[8 + 2 * m_41], gw_reg[8 + 2 * m_41 + 1]), vf2_35, make_float2(dp_sum_8[2], dp_sum_8[3]));
                dp_sum_8[2] = df2_17.x;
                dp_sum_8[3] = df2_17.y;
            }
            float _add_65;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_65) : "f"(dp_sum_8[0]), "f"(dp_sum_8[1]));
            float _add_66;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_66) : "f"(dp_sum_8[2]), "f"(dp_sum_8[3]));
            float _add_64;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_64) : "f"(_add_65), "f"(_add_66));
            part[8] = _add_64;
        }
        #pragma unroll
        for (int i_4_1 = 0; i_4_1 < 8; i_4_1++) {
            int ws_upper_4 = lane & 16;
            float ws_keep_4 = ((ws_upper_4 != 0) ? part[8 + i_4_1] : part[i_4_1]);
            float ws_send_4 = ((ws_upper_4 != 0) ? part[i_4_1] : part[8 + i_4_1]);
            float _shfl_xor_sync_67 = __shfl_xor_sync(0xFFFFFFFF, ws_send_4, 16);
            part[i_4_1] = ws_keep_4 + _shfl_xor_sync_67;
        }
        #pragma unroll
        for (int i_5 = 0; i_5 < 4; i_5++) {
            int ws_upper_5 = lane & 8;
            float ws_keep_5 = ((ws_upper_5 != 0) ? part[4 + i_5] : part[i_5]);
            float ws_send_5 = ((ws_upper_5 != 0) ? part[i_5] : part[4 + i_5]);
            float _shfl_xor_sync_68 = __shfl_xor_sync(0xFFFFFFFF, ws_send_5, 8);
            part[i_5] = ws_keep_5 + _shfl_xor_sync_68;
        }
        #pragma unroll
        for (int i_6 = 0; i_6 < 2; i_6++) {
            int ws_upper_6 = lane & 4;
            float ws_keep_6 = ((ws_upper_6 != 0) ? part[2 + i_6] : part[i_6]);
            float ws_send_6 = ((ws_upper_6 != 0) ? part[i_6] : part[2 + i_6]);
            float _shfl_xor_sync_69 = __shfl_xor_sync(0xFFFFFFFF, ws_send_6, 4);
            part[i_6] = ws_keep_6 + _shfl_xor_sync_69;
        }
        #pragma unroll
        for (int i_7 = 0; i_7 < 1; i_7++) {
            int ws_upper_7 = lane & 2;
            float ws_keep_7 = ((ws_upper_7 != 0) ? part[1 + i_7] : part[i_7]);
            float ws_send_7 = ((ws_upper_7 != 0) ? part[i_7] : part[1 + i_7]);
            float _shfl_xor_sync_70 = __shfl_xor_sync(0xFFFFFFFF, ws_send_7, 2);
            part[i_7] = ws_keep_7 + _shfl_xor_sync_70;
        }
        float ws_own_0 = part[0];
        float _shfl_xor_sync_71 = __shfl_xor_sync(0xFFFFFFFF, ws_own_0, 1);
        ws_own_0 = ws_own_0 + _shfl_xor_sync_71;
        float rn_word_0 = ws_own_0;
        int rn_row_0 = xs * 126;
        if ((lane & 1) == 0) {
            if (lane >> 1 < 9) {
                wtab[rn_row_0 + warp * 9 + (lane >> 1)] = rn_word_0;
            }
        }
        __syncthreads();
        alignas(8) float tr_w_0[14];
        #pragma unroll
        for (int wi_1 = 0; wi_1 < 14; wi_1++) {
            tr_w_0[wi_1] = wtab[rn_row_0 + jl + wi_1 * 9];
        }
        tr_w_0[0] = tr_w_0[0] + tr_w_0[1];
        tr_w_0[2] = tr_w_0[2] + tr_w_0[3];
        tr_w_0[4] = tr_w_0[4] + tr_w_0[5];
        tr_w_0[6] = tr_w_0[6] + tr_w_0[7];
        tr_w_0[8] = tr_w_0[8] + tr_w_0[9];
        tr_w_0[10] = tr_w_0[10] + tr_w_0[11];
        tr_w_0[12] = tr_w_0[12] + tr_w_0[13];
        tr_w_0[0] = tr_w_0[0] + tr_w_0[2];
        tr_w_0[4] = tr_w_0[4] + tr_w_0[6];
        tr_w_0[8] = tr_w_0[8] + tr_w_0[10];
        tr_w_0[0] = tr_w_0[0] + tr_w_0[4];
        tr_w_0[8] = tr_w_0[8] + tr_w_0[12];
        tr_w_0[0] = tr_w_0[0] + tr_w_0[8];
        float rn_tot_0 = tr_w_0[0];
        xs = 1 - xs;
        float dp_tot = rn_tot_0;
        float p_max = ((act != 0) ? tp_l : -1.0f);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            p_max = max_noftz(p_max, __shfl_xor_sync(0xFFFFFFFF, p_max, offset));
        float _warp_reduce_72 = ((act != 0 && tp_l == p_max) ? lane : 32);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            _warp_reduce_72 = fminf(_warp_reduce_72, __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_72, offset));
        int c_lane = _warp_reduce_72;
        float dp_c = __shfl_sync(0xFFFFFFFF, dp_tot, c_lane);
        float q_l = dp_tot - dp_c;
        float s_prime = ((act != 0) ? tp_l * q_l : 0.0f);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            s_prime += __shfl_xor_sync(0xFFFFFFFF, s_prime, offset);
        float ds_l = tp_l * (q_l - s_prime);
        float a_l = ds_l * tr_l;
        float b_l = ds_l * td_l * (tr_l * tr_l * tr_l) * 0.00013950893f;
        #pragma unroll
        for (int half_6 = 0; half_6 < 2; half_6++) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&h_reg[4 * half_6])), "=r"(*reinterpret_cast<uint32_t*>(&h_reg[(4 * half_6) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&h_reg[(4 * half_6) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&h_reg[(4 * half_6) + 3]))
                : "r"(my_wsm + (unsigned int)(7168 * half_6)));
        }
        #pragma unroll
        for (int half_7 = 0; half_7 < 2; half_7++) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&h_reg[8 + 4 * half_7])), "=r"(*reinterpret_cast<uint32_t*>(&h_reg[(8 + 4 * half_7) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&h_reg[(8 + 4 * half_7) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&h_reg[(8 + 4 * half_7) + 3]))
                : "r"(my_wsm + (unsigned int)(7168 * (2 + half_7))));
        }
        unsigned int vj_at_0 = cur_at + 14336;
        if (0 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(vj_at_0 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(vj_at_0 + 7168));
        }
        if (0 < n) {
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_0 + 0), "l"(v0 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_0 + 7168), "l"(v0 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float pj_s2_0 = __shfl_sync(0xFFFFFFFF, tp_l, 0);
        float aj_s_0 = __shfl_sync(0xFFFFFFFF, a_l, 0);
        float bj_s_0 = __shfl_sync(0xFFFFFFFF, b_l, 0);
        if (0 < n) {
            float2 pj2_9 = make_float2(pj_s2_0, pj_s2_0);
            float2 aj2_0 = make_float2(aj_s_0, aj_s_0);
            float2 nbj2_0 = make_float2(-bj_s_0, -bj_s_0);
            alignas(8) float dv_f_0[8];
            #pragma unroll
            for (int m_42 = 0; m_42 < 4; m_42++) {
                float2 vf2_36 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_42]));
                float2 dw_f2_0 = fma_f32x2_rn_noftz(aj2_0, vf2_36, make_float2(dw_acc[2 * m_42], dw_acc[2 * m_42 + 1]));
                dw_acc[2 * m_42] = dw_f2_0.x;
                dw_acc[2 * m_42 + 1] = dw_f2_0.y;
                float2 w_f2_0 = make_float2(h_reg[2 * m_42], h_reg[2 * m_42 + 1]);
                float2 dv_t_0 = fma_f32x2_rn_noftz(aj2_0, w_f2_0, mul_f32x2_noftz(pj2_9, make_float2(gw_reg[2 * m_42], gw_reg[2 * m_42 + 1])));
                float2 dv_o_0 = fma_f32x2_rn_noftz(nbj2_0, vf2_36, dv_t_0);
                dv_f_0[2 * m_42] = dv_o_0.x;
                dv_f_0[2 * m_42 + 1] = dv_o_0.y;
            }
            long long dv_off_0 = (long long)t * 7168ll + (long long)base;
            alignas(8) float prev_f_0[8];
            {
                const uint4* _vptr_73 = reinterpret_cast<const uint4*>(dv0 + dv_off_0 + 0);
                uint4 _vld_73[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_73[_blk] = _vptr_73[_blk];
                    uint32_t* _vpairs_73 = reinterpret_cast<uint32_t*>(&_vld_73[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_0[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_73[_pair]) << 16);
                        (&prev_f_0[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_73[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_8 = 0; i_8 < 8; i_8++) {
                float _add_74;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_74) : "f"(prev_f_0[i_8]), "f"(dv_f_0[i_8]));
                prev_f_0[i_8] = _add_74;
            }
            alignas(8) unsigned int out_pk_0[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_0[_lp*2 + 0], prev_f_0[_lp*2+1 + 0]));
                out_pk_0[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + dv_off_0)[0] = reinterpret_cast<int4*>(out_pk_0)[0];
            alignas(8) float dv_f_1[8];
            #pragma unroll
            for (int m_43 = 0; m_43 < 4; m_43++) {
                float2 vf2_37 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_43]));
                float2 dw_f2_1 = fma_f32x2_rn_noftz(aj2_0, vf2_37, make_float2(dw_acc[8 + 2 * m_43], dw_acc[8 + 2 * m_43 + 1]));
                dw_acc[8 + 2 * m_43] = dw_f2_1.x;
                dw_acc[8 + 2 * m_43 + 1] = dw_f2_1.y;
                float2 w_f2_1 = make_float2(h_reg[8 + 2 * m_43], h_reg[8 + 2 * m_43 + 1]);
                float2 dv_t_1 = fma_f32x2_rn_noftz(aj2_0, w_f2_1, mul_f32x2_noftz(pj2_9, make_float2(gw_reg[8 + 2 * m_43], gw_reg[8 + 2 * m_43 + 1])));
                float2 dv_o_1 = fma_f32x2_rn_noftz(nbj2_0, vf2_37, dv_t_1);
                dv_f_1[2 * m_43] = dv_o_1.x;
                dv_f_1[2 * m_43 + 1] = dv_o_1.y;
            }
            long long dv_off_1 = (long long)t * 7168ll + (long long)(base + 3584);
            alignas(8) float prev_f_1[8];
            {
                const uint4* _vptr_75 = reinterpret_cast<const uint4*>(dv0 + dv_off_1 + 0);
                uint4 _vld_75[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_75[_blk] = _vptr_75[_blk];
                    uint32_t* _vpairs_75 = reinterpret_cast<uint32_t*>(&_vld_75[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_1[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_75[_pair]) << 16);
                        (&prev_f_1[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_75[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_9 = 0; i_9 < 8; i_9++) {
                float _add_76;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_76) : "f"(prev_f_1[i_9]), "f"(dv_f_1[i_9]));
                prev_f_1[i_9] = _add_76;
            }
            alignas(8) unsigned int out_pk_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_1[_lp*2 + 0], prev_f_1[_lp*2+1 + 0]));
                out_pk_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv0 + dv_off_1)[0] = reinterpret_cast<int4*>(out_pk_1)[0];
        }
        unsigned int vj_at_1 = cur_at + 28672;
        if (1 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(vj_at_1 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(vj_at_1 + 7168));
        }
        if (1 < n) {
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_1 + 0), "l"(v1 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_1 + 7168), "l"(v1 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float pj_s2_1 = __shfl_sync(0xFFFFFFFF, tp_l, 1);
        float aj_s_1 = __shfl_sync(0xFFFFFFFF, a_l, 1);
        float bj_s_1 = __shfl_sync(0xFFFFFFFF, b_l, 1);
        if (1 < n) {
            float2 pj2_10 = make_float2(pj_s2_1, pj_s2_1);
            float2 aj2_1 = make_float2(aj_s_1, aj_s_1);
            float2 nbj2_1 = make_float2(-bj_s_1, -bj_s_1);
            alignas(8) float dv_f_2[8];
            #pragma unroll
            for (int m_44 = 0; m_44 < 4; m_44++) {
                float2 vf2_38 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_44]));
                float2 dw_f2_2 = fma_f32x2_rn_noftz(aj2_1, vf2_38, make_float2(dw_acc[2 * m_44], dw_acc[2 * m_44 + 1]));
                dw_acc[2 * m_44] = dw_f2_2.x;
                dw_acc[2 * m_44 + 1] = dw_f2_2.y;
                float2 w_f2_2 = make_float2(h_reg[2 * m_44], h_reg[2 * m_44 + 1]);
                float2 dv_t_2 = fma_f32x2_rn_noftz(aj2_1, w_f2_2, mul_f32x2_noftz(pj2_10, make_float2(gw_reg[2 * m_44], gw_reg[2 * m_44 + 1])));
                float2 dv_o_2 = fma_f32x2_rn_noftz(nbj2_1, vf2_38, dv_t_2);
                dv_f_2[2 * m_44] = dv_o_2.x;
                dv_f_2[2 * m_44 + 1] = dv_o_2.y;
            }
            long long dv_off_2 = (long long)t * 7168ll + (long long)base;
            alignas(8) float prev_f_2[8];
            {
                const uint4* _vptr_77 = reinterpret_cast<const uint4*>(dv1 + dv_off_2 + 0);
                uint4 _vld_77[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_77[_blk] = _vptr_77[_blk];
                    uint32_t* _vpairs_77 = reinterpret_cast<uint32_t*>(&_vld_77[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_2[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_77[_pair]) << 16);
                        (&prev_f_2[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_77[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_10 = 0; i_10 < 8; i_10++) {
                float _add_78;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_78) : "f"(prev_f_2[i_10]), "f"(dv_f_2[i_10]));
                prev_f_2[i_10] = _add_78;
            }
            alignas(8) unsigned int out_pk_2[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_2[_lp*2 + 0], prev_f_2[_lp*2+1 + 0]));
                out_pk_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + dv_off_2)[0] = reinterpret_cast<int4*>(out_pk_2)[0];
            alignas(8) float dv_f_3[8];
            #pragma unroll
            for (int m_45 = 0; m_45 < 4; m_45++) {
                float2 vf2_39 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_45]));
                float2 dw_f2_3 = fma_f32x2_rn_noftz(aj2_1, vf2_39, make_float2(dw_acc[8 + 2 * m_45], dw_acc[8 + 2 * m_45 + 1]));
                dw_acc[8 + 2 * m_45] = dw_f2_3.x;
                dw_acc[8 + 2 * m_45 + 1] = dw_f2_3.y;
                float2 w_f2_3 = make_float2(h_reg[8 + 2 * m_45], h_reg[8 + 2 * m_45 + 1]);
                float2 dv_t_3 = fma_f32x2_rn_noftz(aj2_1, w_f2_3, mul_f32x2_noftz(pj2_10, make_float2(gw_reg[8 + 2 * m_45], gw_reg[8 + 2 * m_45 + 1])));
                float2 dv_o_3 = fma_f32x2_rn_noftz(nbj2_1, vf2_39, dv_t_3);
                dv_f_3[2 * m_45] = dv_o_3.x;
                dv_f_3[2 * m_45 + 1] = dv_o_3.y;
            }
            long long dv_off_3 = (long long)t * 7168ll + (long long)(base + 3584);
            alignas(8) float prev_f_3[8];
            {
                const uint4* _vptr_79 = reinterpret_cast<const uint4*>(dv1 + dv_off_3 + 0);
                uint4 _vld_79[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_79[_blk] = _vptr_79[_blk];
                    uint32_t* _vpairs_79 = reinterpret_cast<uint32_t*>(&_vld_79[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_3[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_79[_pair]) << 16);
                        (&prev_f_3[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_79[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_11 = 0; i_11 < 8; i_11++) {
                float _add_80;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_80) : "f"(prev_f_3[i_11]), "f"(dv_f_3[i_11]));
                prev_f_3[i_11] = _add_80;
            }
            alignas(8) unsigned int out_pk_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_3[_lp*2 + 0], prev_f_3[_lp*2+1 + 0]));
                out_pk_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv1 + dv_off_3)[0] = reinterpret_cast<int4*>(out_pk_3)[0];
        }
        unsigned int vj_at_2 = cur_at + 43008;
        if (2 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(vj_at_2 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(vj_at_2 + 7168));
        }
        if (2 < n) {
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_2 + 0), "l"(v2 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_2 + 7168), "l"(v2 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float pj_s2_2 = __shfl_sync(0xFFFFFFFF, tp_l, 2);
        float aj_s_2 = __shfl_sync(0xFFFFFFFF, a_l, 2);
        float bj_s_2 = __shfl_sync(0xFFFFFFFF, b_l, 2);
        if (2 < n) {
            float2 pj2_11 = make_float2(pj_s2_2, pj_s2_2);
            float2 aj2_2 = make_float2(aj_s_2, aj_s_2);
            float2 nbj2_2 = make_float2(-bj_s_2, -bj_s_2);
            alignas(8) float dv_f_4[8];
            #pragma unroll
            for (int m_46 = 0; m_46 < 4; m_46++) {
                float2 vf2_40 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_46]));
                float2 dw_f2_4 = fma_f32x2_rn_noftz(aj2_2, vf2_40, make_float2(dw_acc[2 * m_46], dw_acc[2 * m_46 + 1]));
                dw_acc[2 * m_46] = dw_f2_4.x;
                dw_acc[2 * m_46 + 1] = dw_f2_4.y;
                float2 w_f2_4 = make_float2(h_reg[2 * m_46], h_reg[2 * m_46 + 1]);
                float2 dv_t_4 = fma_f32x2_rn_noftz(aj2_2, w_f2_4, mul_f32x2_noftz(pj2_11, make_float2(gw_reg[2 * m_46], gw_reg[2 * m_46 + 1])));
                float2 dv_o_4 = fma_f32x2_rn_noftz(nbj2_2, vf2_40, dv_t_4);
                dv_f_4[2 * m_46] = dv_o_4.x;
                dv_f_4[2 * m_46 + 1] = dv_o_4.y;
            }
            long long dv_off_4 = (long long)t * 7168ll + (long long)base;
            alignas(8) float prev_f_4[8];
            {
                const uint4* _vptr_81 = reinterpret_cast<const uint4*>(dv2 + dv_off_4 + 0);
                uint4 _vld_81[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_81[_blk] = _vptr_81[_blk];
                    uint32_t* _vpairs_81 = reinterpret_cast<uint32_t*>(&_vld_81[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_4[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_81[_pair]) << 16);
                        (&prev_f_4[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_81[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_12 = 0; i_12 < 8; i_12++) {
                float _add_82;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_82) : "f"(prev_f_4[i_12]), "f"(dv_f_4[i_12]));
                prev_f_4[i_12] = _add_82;
            }
            alignas(8) unsigned int out_pk_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_4[_lp*2 + 0], prev_f_4[_lp*2+1 + 0]));
                out_pk_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + dv_off_4)[0] = reinterpret_cast<int4*>(out_pk_4)[0];
            alignas(8) float dv_f_5[8];
            #pragma unroll
            for (int m_47 = 0; m_47 < 4; m_47++) {
                float2 vf2_41 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_47]));
                float2 dw_f2_5 = fma_f32x2_rn_noftz(aj2_2, vf2_41, make_float2(dw_acc[8 + 2 * m_47], dw_acc[8 + 2 * m_47 + 1]));
                dw_acc[8 + 2 * m_47] = dw_f2_5.x;
                dw_acc[8 + 2 * m_47 + 1] = dw_f2_5.y;
                float2 w_f2_5 = make_float2(h_reg[8 + 2 * m_47], h_reg[8 + 2 * m_47 + 1]);
                float2 dv_t_5 = fma_f32x2_rn_noftz(aj2_2, w_f2_5, mul_f32x2_noftz(pj2_11, make_float2(gw_reg[8 + 2 * m_47], gw_reg[8 + 2 * m_47 + 1])));
                float2 dv_o_5 = fma_f32x2_rn_noftz(nbj2_2, vf2_41, dv_t_5);
                dv_f_5[2 * m_47] = dv_o_5.x;
                dv_f_5[2 * m_47 + 1] = dv_o_5.y;
            }
            long long dv_off_5 = (long long)t * 7168ll + (long long)(base + 3584);
            alignas(8) float prev_f_5[8];
            {
                const uint4* _vptr_83 = reinterpret_cast<const uint4*>(dv2 + dv_off_5 + 0);
                uint4 _vld_83[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_83[_blk] = _vptr_83[_blk];
                    uint32_t* _vpairs_83 = reinterpret_cast<uint32_t*>(&_vld_83[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_5[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_83[_pair]) << 16);
                        (&prev_f_5[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_83[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_13 = 0; i_13 < 8; i_13++) {
                float _add_84;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_84) : "f"(prev_f_5[i_13]), "f"(dv_f_5[i_13]));
                prev_f_5[i_13] = _add_84;
            }
            alignas(8) unsigned int out_pk_5[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_5[_lp*2 + 0], prev_f_5[_lp*2+1 + 0]));
                out_pk_5[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv2 + dv_off_5)[0] = reinterpret_cast<int4*>(out_pk_5)[0];
        }
        unsigned int vj_at_3 = cur_at + 57344;
        if (3 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(vj_at_3 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(vj_at_3 + 7168));
        }
        if (3 < n) {
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_3 + 0), "l"(v3 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_3 + 7168), "l"(v3 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float pj_s2_3 = __shfl_sync(0xFFFFFFFF, tp_l, 3);
        float aj_s_3 = __shfl_sync(0xFFFFFFFF, a_l, 3);
        float bj_s_3 = __shfl_sync(0xFFFFFFFF, b_l, 3);
        if (3 < n) {
            float2 pj2_12 = make_float2(pj_s2_3, pj_s2_3);
            float2 aj2_3 = make_float2(aj_s_3, aj_s_3);
            float2 nbj2_3 = make_float2(-bj_s_3, -bj_s_3);
            alignas(8) float dv_f_6[8];
            #pragma unroll
            for (int m_48 = 0; m_48 < 4; m_48++) {
                float2 vf2_42 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_48]));
                float2 dw_f2_6 = fma_f32x2_rn_noftz(aj2_3, vf2_42, make_float2(dw_acc[2 * m_48], dw_acc[2 * m_48 + 1]));
                dw_acc[2 * m_48] = dw_f2_6.x;
                dw_acc[2 * m_48 + 1] = dw_f2_6.y;
                float2 w_f2_6 = make_float2(h_reg[2 * m_48], h_reg[2 * m_48 + 1]);
                float2 dv_t_6 = fma_f32x2_rn_noftz(aj2_3, w_f2_6, mul_f32x2_noftz(pj2_12, make_float2(gw_reg[2 * m_48], gw_reg[2 * m_48 + 1])));
                float2 dv_o_6 = fma_f32x2_rn_noftz(nbj2_3, vf2_42, dv_t_6);
                dv_f_6[2 * m_48] = dv_o_6.x;
                dv_f_6[2 * m_48 + 1] = dv_o_6.y;
            }
            long long dv_off_6 = (long long)t * 7168ll + (long long)base;
            alignas(8) float prev_f_6[8];
            {
                const uint4* _vptr_85 = reinterpret_cast<const uint4*>(dv3 + dv_off_6 + 0);
                uint4 _vld_85[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_85[_blk] = _vptr_85[_blk];
                    uint32_t* _vpairs_85 = reinterpret_cast<uint32_t*>(&_vld_85[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_6[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_85[_pair]) << 16);
                        (&prev_f_6[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_85[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_14 = 0; i_14 < 8; i_14++) {
                float _add_86;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_86) : "f"(prev_f_6[i_14]), "f"(dv_f_6[i_14]));
                prev_f_6[i_14] = _add_86;
            }
            alignas(8) unsigned int out_pk_6[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_6[_lp*2 + 0], prev_f_6[_lp*2+1 + 0]));
                out_pk_6[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + dv_off_6)[0] = reinterpret_cast<int4*>(out_pk_6)[0];
            alignas(8) float dv_f_7[8];
            #pragma unroll
            for (int m_49 = 0; m_49 < 4; m_49++) {
                float2 vf2_43 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_49]));
                float2 dw_f2_7 = fma_f32x2_rn_noftz(aj2_3, vf2_43, make_float2(dw_acc[8 + 2 * m_49], dw_acc[8 + 2 * m_49 + 1]));
                dw_acc[8 + 2 * m_49] = dw_f2_7.x;
                dw_acc[8 + 2 * m_49 + 1] = dw_f2_7.y;
                float2 w_f2_7 = make_float2(h_reg[8 + 2 * m_49], h_reg[8 + 2 * m_49 + 1]);
                float2 dv_t_7 = fma_f32x2_rn_noftz(aj2_3, w_f2_7, mul_f32x2_noftz(pj2_12, make_float2(gw_reg[8 + 2 * m_49], gw_reg[8 + 2 * m_49 + 1])));
                float2 dv_o_7 = fma_f32x2_rn_noftz(nbj2_3, vf2_43, dv_t_7);
                dv_f_7[2 * m_49] = dv_o_7.x;
                dv_f_7[2 * m_49 + 1] = dv_o_7.y;
            }
            long long dv_off_7 = (long long)t * 7168ll + (long long)(base + 3584);
            alignas(8) float prev_f_7[8];
            {
                const uint4* _vptr_87 = reinterpret_cast<const uint4*>(dv3 + dv_off_7 + 0);
                uint4 _vld_87[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_87[_blk] = _vptr_87[_blk];
                    uint32_t* _vpairs_87 = reinterpret_cast<uint32_t*>(&_vld_87[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_7[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_87[_pair]) << 16);
                        (&prev_f_7[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_87[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_15 = 0; i_15 < 8; i_15++) {
                float _add_88;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_88) : "f"(prev_f_7[i_15]), "f"(dv_f_7[i_15]));
                prev_f_7[i_15] = _add_88;
            }
            alignas(8) unsigned int out_pk_7[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_7[_lp*2 + 0], prev_f_7[_lp*2+1 + 0]));
                out_pk_7[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv3 + dv_off_7)[0] = reinterpret_cast<int4*>(out_pk_7)[0];
        }
        unsigned int vj_at_4 = cur_at + 71680;
        if (4 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(vj_at_4 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(vj_at_4 + 7168));
        }
        if (4 < n) {
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_4 + 0), "l"(v4 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_4 + 7168), "l"(v4 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float pj_s2_4 = __shfl_sync(0xFFFFFFFF, tp_l, 4);
        float aj_s_4 = __shfl_sync(0xFFFFFFFF, a_l, 4);
        float bj_s_4 = __shfl_sync(0xFFFFFFFF, b_l, 4);
        if (4 < n) {
            float2 pj2_13 = make_float2(pj_s2_4, pj_s2_4);
            float2 aj2_4 = make_float2(aj_s_4, aj_s_4);
            float2 nbj2_4 = make_float2(-bj_s_4, -bj_s_4);
            alignas(8) float dv_f_8[8];
            #pragma unroll
            for (int m_50 = 0; m_50 < 4; m_50++) {
                float2 vf2_44 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_50]));
                float2 dw_f2_8 = fma_f32x2_rn_noftz(aj2_4, vf2_44, make_float2(dw_acc[2 * m_50], dw_acc[2 * m_50 + 1]));
                dw_acc[2 * m_50] = dw_f2_8.x;
                dw_acc[2 * m_50 + 1] = dw_f2_8.y;
                float2 w_f2_8 = make_float2(h_reg[2 * m_50], h_reg[2 * m_50 + 1]);
                float2 dv_t_8 = fma_f32x2_rn_noftz(aj2_4, w_f2_8, mul_f32x2_noftz(pj2_13, make_float2(gw_reg[2 * m_50], gw_reg[2 * m_50 + 1])));
                float2 dv_o_8 = fma_f32x2_rn_noftz(nbj2_4, vf2_44, dv_t_8);
                dv_f_8[2 * m_50] = dv_o_8.x;
                dv_f_8[2 * m_50 + 1] = dv_o_8.y;
            }
            long long dv_off_8 = (long long)t * 7168ll + (long long)base;
            alignas(8) float prev_f_8[8];
            {
                const uint4* _vptr_89 = reinterpret_cast<const uint4*>(dv4 + dv_off_8 + 0);
                uint4 _vld_89[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_89[_blk] = _vptr_89[_blk];
                    uint32_t* _vpairs_89 = reinterpret_cast<uint32_t*>(&_vld_89[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_8[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_89[_pair]) << 16);
                        (&prev_f_8[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_89[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_16 = 0; i_16 < 8; i_16++) {
                float _add_90;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_90) : "f"(prev_f_8[i_16]), "f"(dv_f_8[i_16]));
                prev_f_8[i_16] = _add_90;
            }
            alignas(8) unsigned int out_pk_8[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_8[_lp*2 + 0], prev_f_8[_lp*2+1 + 0]));
                out_pk_8[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv4 + dv_off_8)[0] = reinterpret_cast<int4*>(out_pk_8)[0];
            alignas(8) float dv_f_9[8];
            #pragma unroll
            for (int m_51 = 0; m_51 < 4; m_51++) {
                float2 vf2_45 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_51]));
                float2 dw_f2_9 = fma_f32x2_rn_noftz(aj2_4, vf2_45, make_float2(dw_acc[8 + 2 * m_51], dw_acc[8 + 2 * m_51 + 1]));
                dw_acc[8 + 2 * m_51] = dw_f2_9.x;
                dw_acc[8 + 2 * m_51 + 1] = dw_f2_9.y;
                float2 w_f2_9 = make_float2(h_reg[8 + 2 * m_51], h_reg[8 + 2 * m_51 + 1]);
                float2 dv_t_9 = fma_f32x2_rn_noftz(aj2_4, w_f2_9, mul_f32x2_noftz(pj2_13, make_float2(gw_reg[8 + 2 * m_51], gw_reg[8 + 2 * m_51 + 1])));
                float2 dv_o_9 = fma_f32x2_rn_noftz(nbj2_4, vf2_45, dv_t_9);
                dv_f_9[2 * m_51] = dv_o_9.x;
                dv_f_9[2 * m_51 + 1] = dv_o_9.y;
            }
            long long dv_off_9 = (long long)t * 7168ll + (long long)(base + 3584);
            alignas(8) float prev_f_9[8];
            {
                const uint4* _vptr_91 = reinterpret_cast<const uint4*>(dv4 + dv_off_9 + 0);
                uint4 _vld_91[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_91[_blk] = _vptr_91[_blk];
                    uint32_t* _vpairs_91 = reinterpret_cast<uint32_t*>(&_vld_91[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_9[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_91[_pair]) << 16);
                        (&prev_f_9[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_91[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_17 = 0; i_17 < 8; i_17++) {
                float _add_92;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_92) : "f"(prev_f_9[i_17]), "f"(dv_f_9[i_17]));
                prev_f_9[i_17] = _add_92;
            }
            alignas(8) unsigned int out_pk_9[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_9[_lp*2 + 0], prev_f_9[_lp*2+1 + 0]));
                out_pk_9[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv4 + dv_off_9)[0] = reinterpret_cast<int4*>(out_pk_9)[0];
        }
        unsigned int vj_at_5 = cur_at + 86016;
        if (5 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(vj_at_5 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(vj_at_5 + 7168));
        }
        if (5 < n) {
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_5 + 0), "l"(v5 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_5 + 7168), "l"(v5 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float pj_s2_5 = __shfl_sync(0xFFFFFFFF, tp_l, 5);
        float aj_s_5 = __shfl_sync(0xFFFFFFFF, a_l, 5);
        float bj_s_5 = __shfl_sync(0xFFFFFFFF, b_l, 5);
        if (5 < n) {
            float2 pj2_14 = make_float2(pj_s2_5, pj_s2_5);
            float2 aj2_5 = make_float2(aj_s_5, aj_s_5);
            float2 nbj2_5 = make_float2(-bj_s_5, -bj_s_5);
            alignas(8) float dv_f_10[8];
            #pragma unroll
            for (int m_52 = 0; m_52 < 4; m_52++) {
                float2 vf2_46 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_52]));
                float2 dw_f2_10 = fma_f32x2_rn_noftz(aj2_5, vf2_46, make_float2(dw_acc[2 * m_52], dw_acc[2 * m_52 + 1]));
                dw_acc[2 * m_52] = dw_f2_10.x;
                dw_acc[2 * m_52 + 1] = dw_f2_10.y;
                float2 w_f2_10 = make_float2(h_reg[2 * m_52], h_reg[2 * m_52 + 1]);
                float2 dv_t_10 = fma_f32x2_rn_noftz(aj2_5, w_f2_10, mul_f32x2_noftz(pj2_14, make_float2(gw_reg[2 * m_52], gw_reg[2 * m_52 + 1])));
                float2 dv_o_10 = fma_f32x2_rn_noftz(nbj2_5, vf2_46, dv_t_10);
                dv_f_10[2 * m_52] = dv_o_10.x;
                dv_f_10[2 * m_52 + 1] = dv_o_10.y;
            }
            long long dv_off_10 = (long long)t * 7168ll + (long long)base;
            alignas(8) float prev_f_10[8];
            {
                const uint4* _vptr_93 = reinterpret_cast<const uint4*>(dv5 + dv_off_10 + 0);
                uint4 _vld_93[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_93[_blk] = _vptr_93[_blk];
                    uint32_t* _vpairs_93 = reinterpret_cast<uint32_t*>(&_vld_93[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_10[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_93[_pair]) << 16);
                        (&prev_f_10[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_93[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_18 = 0; i_18 < 8; i_18++) {
                float _add_94;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_94) : "f"(prev_f_10[i_18]), "f"(dv_f_10[i_18]));
                prev_f_10[i_18] = _add_94;
            }
            alignas(8) unsigned int out_pk_10[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_10[_lp*2 + 0], prev_f_10[_lp*2+1 + 0]));
                out_pk_10[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv5 + dv_off_10)[0] = reinterpret_cast<int4*>(out_pk_10)[0];
            alignas(8) float dv_f_11[8];
            #pragma unroll
            for (int m_53 = 0; m_53 < 4; m_53++) {
                float2 vf2_47 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_53]));
                float2 dw_f2_11 = fma_f32x2_rn_noftz(aj2_5, vf2_47, make_float2(dw_acc[8 + 2 * m_53], dw_acc[8 + 2 * m_53 + 1]));
                dw_acc[8 + 2 * m_53] = dw_f2_11.x;
                dw_acc[8 + 2 * m_53 + 1] = dw_f2_11.y;
                float2 w_f2_11 = make_float2(h_reg[8 + 2 * m_53], h_reg[8 + 2 * m_53 + 1]);
                float2 dv_t_11 = fma_f32x2_rn_noftz(aj2_5, w_f2_11, mul_f32x2_noftz(pj2_14, make_float2(gw_reg[8 + 2 * m_53], gw_reg[8 + 2 * m_53 + 1])));
                float2 dv_o_11 = fma_f32x2_rn_noftz(nbj2_5, vf2_47, dv_t_11);
                dv_f_11[2 * m_53] = dv_o_11.x;
                dv_f_11[2 * m_53 + 1] = dv_o_11.y;
            }
            long long dv_off_11 = (long long)t * 7168ll + (long long)(base + 3584);
            alignas(8) float prev_f_11[8];
            {
                const uint4* _vptr_95 = reinterpret_cast<const uint4*>(dv5 + dv_off_11 + 0);
                uint4 _vld_95[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_95[_blk] = _vptr_95[_blk];
                    uint32_t* _vpairs_95 = reinterpret_cast<uint32_t*>(&_vld_95[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_11[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_95[_pair]) << 16);
                        (&prev_f_11[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_95[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_19 = 0; i_19 < 8; i_19++) {
                float _add_96;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_96) : "f"(prev_f_11[i_19]), "f"(dv_f_11[i_19]));
                prev_f_11[i_19] = _add_96;
            }
            alignas(8) unsigned int out_pk_11[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_11[_lp*2 + 0], prev_f_11[_lp*2+1 + 0]));
                out_pk_11[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv5 + dv_off_11)[0] = reinterpret_cast<int4*>(out_pk_11)[0];
        }
        unsigned int vj_at_6 = cur_at + 100352;
        if (6 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(vj_at_6 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(vj_at_6 + 7168));
        }
        if (6 < n) {
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_6 + 0), "l"(v6 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_6 + 7168), "l"(v6 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float pj_s2_6 = __shfl_sync(0xFFFFFFFF, tp_l, 6);
        float aj_s_6 = __shfl_sync(0xFFFFFFFF, a_l, 6);
        float bj_s_6 = __shfl_sync(0xFFFFFFFF, b_l, 6);
        if (6 < n) {
            float2 pj2_15 = make_float2(pj_s2_6, pj_s2_6);
            float2 aj2_6 = make_float2(aj_s_6, aj_s_6);
            float2 nbj2_6 = make_float2(-bj_s_6, -bj_s_6);
            alignas(8) float dv_f_12[8];
            #pragma unroll
            for (int m_54 = 0; m_54 < 4; m_54++) {
                float2 vf2_48 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_54]));
                float2 dw_f2_12 = fma_f32x2_rn_noftz(aj2_6, vf2_48, make_float2(dw_acc[2 * m_54], dw_acc[2 * m_54 + 1]));
                dw_acc[2 * m_54] = dw_f2_12.x;
                dw_acc[2 * m_54 + 1] = dw_f2_12.y;
                float2 w_f2_12 = make_float2(h_reg[2 * m_54], h_reg[2 * m_54 + 1]);
                float2 dv_t_12 = fma_f32x2_rn_noftz(aj2_6, w_f2_12, mul_f32x2_noftz(pj2_15, make_float2(gw_reg[2 * m_54], gw_reg[2 * m_54 + 1])));
                float2 dv_o_12 = fma_f32x2_rn_noftz(nbj2_6, vf2_48, dv_t_12);
                dv_f_12[2 * m_54] = dv_o_12.x;
                dv_f_12[2 * m_54 + 1] = dv_o_12.y;
            }
            long long dv_off_12 = (long long)t * 7168ll + (long long)base;
            alignas(8) float prev_f_12[8];
            {
                const uint4* _vptr_97 = reinterpret_cast<const uint4*>(dv6 + dv_off_12 + 0);
                uint4 _vld_97[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_97[_blk] = _vptr_97[_blk];
                    uint32_t* _vpairs_97 = reinterpret_cast<uint32_t*>(&_vld_97[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_12[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_97[_pair]) << 16);
                        (&prev_f_12[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_97[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_20 = 0; i_20 < 8; i_20++) {
                float _add_98;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_98) : "f"(prev_f_12[i_20]), "f"(dv_f_12[i_20]));
                prev_f_12[i_20] = _add_98;
            }
            alignas(8) unsigned int out_pk_12[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_12[_lp*2 + 0], prev_f_12[_lp*2+1 + 0]));
                out_pk_12[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv6 + dv_off_12)[0] = reinterpret_cast<int4*>(out_pk_12)[0];
            alignas(8) float dv_f_13[8];
            #pragma unroll
            for (int m_55 = 0; m_55 < 4; m_55++) {
                float2 vf2_49 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_55]));
                float2 dw_f2_13 = fma_f32x2_rn_noftz(aj2_6, vf2_49, make_float2(dw_acc[8 + 2 * m_55], dw_acc[8 + 2 * m_55 + 1]));
                dw_acc[8 + 2 * m_55] = dw_f2_13.x;
                dw_acc[8 + 2 * m_55 + 1] = dw_f2_13.y;
                float2 w_f2_13 = make_float2(h_reg[8 + 2 * m_55], h_reg[8 + 2 * m_55 + 1]);
                float2 dv_t_13 = fma_f32x2_rn_noftz(aj2_6, w_f2_13, mul_f32x2_noftz(pj2_15, make_float2(gw_reg[8 + 2 * m_55], gw_reg[8 + 2 * m_55 + 1])));
                float2 dv_o_13 = fma_f32x2_rn_noftz(nbj2_6, vf2_49, dv_t_13);
                dv_f_13[2 * m_55] = dv_o_13.x;
                dv_f_13[2 * m_55 + 1] = dv_o_13.y;
            }
            long long dv_off_13 = (long long)t * 7168ll + (long long)(base + 3584);
            alignas(8) float prev_f_13[8];
            {
                const uint4* _vptr_99 = reinterpret_cast<const uint4*>(dv6 + dv_off_13 + 0);
                uint4 _vld_99[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_99[_blk] = _vptr_99[_blk];
                    uint32_t* _vpairs_99 = reinterpret_cast<uint32_t*>(&_vld_99[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_13[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_99[_pair]) << 16);
                        (&prev_f_13[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_99[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_21 = 0; i_21 < 8; i_21++) {
                float _add_100;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_100) : "f"(prev_f_13[i_21]), "f"(dv_f_13[i_21]));
                prev_f_13[i_21] = _add_100;
            }
            alignas(8) unsigned int out_pk_13[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_13[_lp*2 + 0], prev_f_13[_lp*2+1 + 0]));
                out_pk_13[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv6 + dv_off_13)[0] = reinterpret_cast<int4*>(out_pk_13)[0];
        }
        unsigned int vj_at_7 = cur_at + 114688;
        if (7 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(vj_at_7 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(vj_at_7 + 7168));
        }
        if (7 < n) {
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_7 + 0), "l"(v7 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_7 + 7168), "l"(v7 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float pj_s2_7 = __shfl_sync(0xFFFFFFFF, tp_l, 7);
        float aj_s_7 = __shfl_sync(0xFFFFFFFF, a_l, 7);
        float bj_s_7 = __shfl_sync(0xFFFFFFFF, b_l, 7);
        if (7 < n) {
            float2 pj2_16 = make_float2(pj_s2_7, pj_s2_7);
            float2 aj2_7 = make_float2(aj_s_7, aj_s_7);
            float2 nbj2_7 = make_float2(-bj_s_7, -bj_s_7);
            alignas(8) float dv_f_14[8];
            #pragma unroll
            for (int m_56 = 0; m_56 < 4; m_56++) {
                float2 vf2_50 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_56]));
                float2 dw_f2_14 = fma_f32x2_rn_noftz(aj2_7, vf2_50, make_float2(dw_acc[2 * m_56], dw_acc[2 * m_56 + 1]));
                dw_acc[2 * m_56] = dw_f2_14.x;
                dw_acc[2 * m_56 + 1] = dw_f2_14.y;
                float2 w_f2_14 = make_float2(h_reg[2 * m_56], h_reg[2 * m_56 + 1]);
                float2 dv_t_14 = fma_f32x2_rn_noftz(aj2_7, w_f2_14, mul_f32x2_noftz(pj2_16, make_float2(gw_reg[2 * m_56], gw_reg[2 * m_56 + 1])));
                float2 dv_o_14 = fma_f32x2_rn_noftz(nbj2_7, vf2_50, dv_t_14);
                dv_f_14[2 * m_56] = dv_o_14.x;
                dv_f_14[2 * m_56 + 1] = dv_o_14.y;
            }
            long long dv_off_14 = (long long)t * 7168ll + (long long)base;
            alignas(8) float prev_f_14[8];
            {
                const uint4* _vptr_101 = reinterpret_cast<const uint4*>(dv7 + dv_off_14 + 0);
                uint4 _vld_101[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_101[_blk] = _vptr_101[_blk];
                    uint32_t* _vpairs_101 = reinterpret_cast<uint32_t*>(&_vld_101[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_14[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_101[_pair]) << 16);
                        (&prev_f_14[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_101[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_22 = 0; i_22 < 8; i_22++) {
                float _add_102;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_102) : "f"(prev_f_14[i_22]), "f"(dv_f_14[i_22]));
                prev_f_14[i_22] = _add_102;
            }
            alignas(8) unsigned int out_pk_14[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_14[_lp*2 + 0], prev_f_14[_lp*2+1 + 0]));
                out_pk_14[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv7 + dv_off_14)[0] = reinterpret_cast<int4*>(out_pk_14)[0];
            alignas(8) float dv_f_15[8];
            #pragma unroll
            for (int m_57 = 0; m_57 < 4; m_57++) {
                float2 vf2_51 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_57]));
                float2 dw_f2_15 = fma_f32x2_rn_noftz(aj2_7, vf2_51, make_float2(dw_acc[8 + 2 * m_57], dw_acc[8 + 2 * m_57 + 1]));
                dw_acc[8 + 2 * m_57] = dw_f2_15.x;
                dw_acc[8 + 2 * m_57 + 1] = dw_f2_15.y;
                float2 w_f2_15 = make_float2(h_reg[8 + 2 * m_57], h_reg[8 + 2 * m_57 + 1]);
                float2 dv_t_15 = fma_f32x2_rn_noftz(aj2_7, w_f2_15, mul_f32x2_noftz(pj2_16, make_float2(gw_reg[8 + 2 * m_57], gw_reg[8 + 2 * m_57 + 1])));
                float2 dv_o_15 = fma_f32x2_rn_noftz(nbj2_7, vf2_51, dv_t_15);
                dv_f_15[2 * m_57] = dv_o_15.x;
                dv_f_15[2 * m_57 + 1] = dv_o_15.y;
            }
            long long dv_off_15 = (long long)t * 7168ll + (long long)(base + 3584);
            alignas(8) float prev_f_15[8];
            {
                const uint4* _vptr_103 = reinterpret_cast<const uint4*>(dv7 + dv_off_15 + 0);
                uint4 _vld_103[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_103[_blk] = _vptr_103[_blk];
                    uint32_t* _vpairs_103 = reinterpret_cast<uint32_t*>(&_vld_103[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_15[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_103[_pair]) << 16);
                        (&prev_f_15[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_103[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_23 = 0; i_23 < 8; i_23++) {
                float _add_104;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_104) : "f"(prev_f_15[i_23]), "f"(dv_f_15[i_23]));
                prev_f_15[i_23] = _add_104;
            }
            alignas(8) unsigned int out_pk_15[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_15[_lp*2 + 0], prev_f_15[_lp*2+1 + 0]));
                out_pk_15[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv7 + dv_off_15)[0] = reinterpret_cast<int4*>(out_pk_15)[0];
        }
        unsigned int vj_at_8 = cur_at + 129024;
        if (8 < n) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(0) + 3]))
                : "r"(vj_at_8 + 0));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&v_w[4])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_w[(4) + 3]))
                : "r"(vj_at_8 + 7168));
        }
        if (8 < n) {
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_8 + 0), "l"(v8 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(vj_at_8 + 7168), "l"(v8 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
        }
        asm volatile("cp.async.commit_group;");
        float pj_s2_8 = __shfl_sync(0xFFFFFFFF, tp_l, 8);
        float aj_s_8 = __shfl_sync(0xFFFFFFFF, a_l, 8);
        float bj_s_8 = __shfl_sync(0xFFFFFFFF, b_l, 8);
        if (8 < n) {
            float2 pj2_17 = make_float2(pj_s2_8, pj_s2_8);
            float2 aj2_8 = make_float2(aj_s_8, aj_s_8);
            float2 nbj2_8 = make_float2(-bj_s_8, -bj_s_8);
            alignas(8) float dv_f_16[8];
            #pragma unroll
            for (int m_58 = 0; m_58 < 4; m_58++) {
                float2 vf2_52 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[m_58]));
                float2 dw_f2_16 = fma_f32x2_rn_noftz(aj2_8, vf2_52, make_float2(dw_acc[2 * m_58], dw_acc[2 * m_58 + 1]));
                dw_acc[2 * m_58] = dw_f2_16.x;
                dw_acc[2 * m_58 + 1] = dw_f2_16.y;
                float2 w_f2_16 = make_float2(h_reg[2 * m_58], h_reg[2 * m_58 + 1]);
                float2 dv_t_16 = fma_f32x2_rn_noftz(aj2_8, w_f2_16, mul_f32x2_noftz(pj2_17, make_float2(gw_reg[2 * m_58], gw_reg[2 * m_58 + 1])));
                float2 dv_o_16 = fma_f32x2_rn_noftz(nbj2_8, vf2_52, dv_t_16);
                dv_f_16[2 * m_58] = dv_o_16.x;
                dv_f_16[2 * m_58 + 1] = dv_o_16.y;
            }
            long long dv_off_16 = (long long)t * 7168ll + (long long)base;
            alignas(8) float prev_f_16[8];
            {
                const uint4* _vptr_105 = reinterpret_cast<const uint4*>(dv8 + dv_off_16 + 0);
                uint4 _vld_105[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_105[_blk] = _vptr_105[_blk];
                    uint32_t* _vpairs_105 = reinterpret_cast<uint32_t*>(&_vld_105[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_16[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_105[_pair]) << 16);
                        (&prev_f_16[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_105[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_24 = 0; i_24 < 8; i_24++) {
                float _add_106;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_106) : "f"(prev_f_16[i_24]), "f"(dv_f_16[i_24]));
                prev_f_16[i_24] = _add_106;
            }
            alignas(8) unsigned int out_pk_16[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_16[_lp*2 + 0], prev_f_16[_lp*2+1 + 0]));
                out_pk_16[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv8 + dv_off_16)[0] = reinterpret_cast<int4*>(out_pk_16)[0];
            alignas(8) float dv_f_17[8];
            #pragma unroll
            for (int m_59 = 0; m_59 < 4; m_59++) {
                float2 vf2_53 = cake_bf16x2_to_f32x2(__as_bf16x2(v_w[4 + m_59]));
                float2 dw_f2_17 = fma_f32x2_rn_noftz(aj2_8, vf2_53, make_float2(dw_acc[8 + 2 * m_59], dw_acc[8 + 2 * m_59 + 1]));
                dw_acc[8 + 2 * m_59] = dw_f2_17.x;
                dw_acc[8 + 2 * m_59 + 1] = dw_f2_17.y;
                float2 w_f2_17 = make_float2(h_reg[8 + 2 * m_59], h_reg[8 + 2 * m_59 + 1]);
                float2 dv_t_17 = fma_f32x2_rn_noftz(aj2_8, w_f2_17, mul_f32x2_noftz(pj2_17, make_float2(gw_reg[8 + 2 * m_59], gw_reg[8 + 2 * m_59 + 1])));
                float2 dv_o_17 = fma_f32x2_rn_noftz(nbj2_8, vf2_53, dv_t_17);
                dv_f_17[2 * m_59] = dv_o_17.x;
                dv_f_17[2 * m_59 + 1] = dv_o_17.y;
            }
            long long dv_off_17 = (long long)t * 7168ll + (long long)(base + 3584);
            alignas(8) float prev_f_17[8];
            {
                const uint4* _vptr_107 = reinterpret_cast<const uint4*>(dv8 + dv_off_17 + 0);
                uint4 _vld_107[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_107[_blk] = _vptr_107[_blk];
                    uint32_t* _vpairs_107 = reinterpret_cast<uint32_t*>(&_vld_107[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&prev_f_17[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_107[_pair]) << 16);
                        (&prev_f_17[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_107[_pair]) & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i_25 = 0; i_25 < 8; i_25++) {
                float _add_108;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_108) : "f"(prev_f_17[i_25]), "f"(dv_f_17[i_25]));
                prev_f_17[i_25] = _add_108;
            }
            alignas(8) unsigned int out_pk_17[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(prev_f_17[_lp*2 + 0], prev_f_17[_lp*2+1 + 0]));
                out_pk_17[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(dv8 + dv_off_17)[0] = reinterpret_cast<int4*>(out_pk_17)[0];
        }
    }
    asm volatile("cp.async.wait_group 0;");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    long long row_off = (long long)bid * 7168ll;
    #pragma unroll
    for (int half_8 = 0; half_8 < 2; half_8++) {
        long long c_off_0 = row_off + (long long)(base + 4 * half_8);
        {
            float4 _v4 = make_float4(dw_acc[4 * half_8 + 0], dw_acc[4 * half_8 + 1], dw_acc[4 * half_8 + 2], dw_acc[4 * half_8 + 3]);
            *reinterpret_cast<float4*>((dw_out + c_off_0) + 0) = _v4;
        }
        {
            float4 _v4 = make_float4(dnw_acc[4 * half_8 + 0], dnw_acc[4 * half_8 + 1], dnw_acc[4 * half_8 + 2], dnw_acc[4 * half_8 + 3]);
            *reinterpret_cast<float4*>((dnorm_w_out + c_off_0) + 0) = _v4;
        }
    }
    #pragma unroll
    for (int half_9 = 0; half_9 < 2; half_9++) {
        long long c_off_1 = row_off + (long long)(base + 3584 + 4 * half_9);
        {
            float4 _v4 = make_float4(dw_acc[8 + 4 * half_9 + 0], dw_acc[8 + 4 * half_9 + 1], dw_acc[8 + 4 * half_9 + 2], dw_acc[8 + 4 * half_9 + 3]);
            *reinterpret_cast<float4*>((dw_out + c_off_1) + 0) = _v4;
        }
        {
            float4 _v4 = make_float4(dnw_acc[8 + 4 * half_9 + 0], dnw_acc[8 + 4 * half_9 + 1], dnw_acc[8 + 4 * half_9 + 2], dnw_acc[8 + 4 * half_9 + 3]);
            *reinterpret_cast<float4*>((dnorm_w_out + c_off_1) + 0) = _v4;
        }
    }
}

} // extern "C"
