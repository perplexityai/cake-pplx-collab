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


extern "C" __device__ float __nv_expf(float);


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
kernel_cake_attn_res_rmsnorm_det_train_2ca0d415cbeb118df2eb(__nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, __nv_bfloat16* __restrict__ res_out, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, float* __restrict__ r_norm, int T, int n, float eps, float norm_eps, int store_res)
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
    float* ntab = reinterpret_cast<float*>(smem_raw + 1456);
    const int _ntab_addr = smem + 1456;
    unsigned int* _nwm = reinterpret_cast<unsigned int*>(smem_raw + 1568);
    const int nwm_addr = smem + 1568;
    unsigned int* _stage = reinterpret_cast<unsigned int*>(smem_raw + 30240);
    const int stage_addr = smem + 30240;

    // === Task calls (declaration order) ===
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (5) ? (lane) : (5));
    int act = ((lane < n) ? 1 : 0);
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
    alignas(8) unsigned int vw[48];
    alignas(8) float pj[6];
    alignas(8) float q[8];
    #pragma unroll
    for (int i = 6; i < 8; i++) {
        q[i] = 0.0f;
    }
    int xs = 0;
    int st = 0;
    int nxs = 0;
    int p_tok_0 = first;
    if (p_tok_0 < T) {
        if (0 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * tid)), "l"(v0 + ((long long)p_tok_0 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (448 + tid))), "l"(v0 + ((long long)p_tok_0 * 7168ll + (long long)(base + 3584))));
        }
        if (1 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (896 + tid))), "l"(v1 + ((long long)p_tok_0 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (1344 + tid))), "l"(v1 + ((long long)p_tok_0 * 7168ll + (long long)(base + 3584))));
        }
        if (2 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (1792 + tid))), "l"(v2 + ((long long)p_tok_0 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (2240 + tid))), "l"(v2 + ((long long)p_tok_0 * 7168ll + (long long)(base + 3584))));
        }
        if (3 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (2688 + tid))), "l"(v3 + ((long long)p_tok_0 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (3136 + tid))), "l"(v3 + ((long long)p_tok_0 * 7168ll + (long long)(base + 3584))));
        }
        if (4 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (3584 + tid))), "l"(v4 + ((long long)p_tok_0 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (4032 + tid))), "l"(v4 + ((long long)p_tok_0 * 7168ll + (long long)(base + 3584))));
        }
        if (5 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (4480 + tid))), "l"(v5 + ((long long)p_tok_0 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 0 + (unsigned int)(16 * (4928 + tid))), "l"(v5 + ((long long)p_tok_0 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    int p_tok_1 = first + step;
    if (p_tok_1 < T) {
        if (0 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * tid)), "l"(v0 + ((long long)p_tok_1 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (448 + tid))), "l"(v0 + ((long long)p_tok_1 * 7168ll + (long long)(base + 3584))));
        }
        if (1 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (896 + tid))), "l"(v1 + ((long long)p_tok_1 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (1344 + tid))), "l"(v1 + ((long long)p_tok_1 * 7168ll + (long long)(base + 3584))));
        }
        if (2 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (1792 + tid))), "l"(v2 + ((long long)p_tok_1 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (2240 + tid))), "l"(v2 + ((long long)p_tok_1 * 7168ll + (long long)(base + 3584))));
        }
        if (3 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (2688 + tid))), "l"(v3 + ((long long)p_tok_1 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (3136 + tid))), "l"(v3 + ((long long)p_tok_1 * 7168ll + (long long)(base + 3584))));
        }
        if (4 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (3584 + tid))), "l"(v4 + ((long long)p_tok_1 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (4032 + tid))), "l"(v4 + ((long long)p_tok_1 * 7168ll + (long long)(base + 3584))));
        }
        if (5 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (4480 + tid))), "l"(v5 + ((long long)p_tok_1 * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + 86016 + (unsigned int)(16 * (4928 + tid))), "l"(v5 + ((long long)p_tok_1 * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (n == 6) {
        #pragma unroll 1
        for (int t = first; t < T; t += step) {
            asm volatile("cp.async.wait_group 1;");
            unsigned int cur_at = stage_addr + (unsigned int)(st * 86016);
            int nxt = t + 2 * step;
            alignas(8) float vv[4];
            #pragma unroll
            for (int i_1 = 0; i_1 < 4; i_1++) {
                vv[i_1] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(cur_at + (unsigned int)(16 * tid)));
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                float2 sl_v = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m]));
                float2 sl_s = fma_f32x2_rn_noftz(sl_v, sl_v, make_float2(vv[0], vv[1]));
                vv[0] = sl_s.x;
                vv[1] = sl_s.y;
                float2 sl_d = fma_f32x2_rn_noftz(make_float2(wf[2 * m], wf[2 * m + 1]), sl_v, make_float2(vv[2], vv[3]));
                vv[2] = sl_d.x;
                vv[3] = sl_d.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (448 + tid))));
            #pragma unroll
            for (int m_1 = 0; m_1 < 4; m_1++) {
                float2 sl_v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_1]));
                float2 sl_s_1 = fma_f32x2_rn_noftz(sl_v_1, sl_v_1, make_float2(vv[0], vv[1]));
                vv[0] = sl_s_1.x;
                vv[1] = sl_s_1.y;
                float2 sl_d_1 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_1], wf[8 + 2 * m_1 + 1]), sl_v_1, make_float2(vv[2], vv[3]));
                vv[2] = sl_d_1.x;
                vv[3] = sl_d_1.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * tid)), "l"(v0 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (448 + tid))), "l"(v0 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            int pf_upper = lane & 16;
            float _add_4;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_4) : "f"(vv[2]), "f"(vv[3]));
            float _add_5;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_5) : "f"(vv[0]), "f"(vv[1]));
            float pf_keep = ((pf_upper != 0) ? _add_4 : _add_5);
            float _add_6;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_6) : "f"(vv[0]), "f"(vv[1]));
            float _add_7;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_7) : "f"(vv[2]), "f"(vv[3]));
            float pf_send = ((pf_upper != 0) ? _add_6 : _add_7);
            float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, pf_send, 16);
            q[0] = pf_keep + _shfl_xor_sync_8;
            alignas(8) float vv_0[4];
            #pragma unroll
            for (int i_2 = 0; i_2 < 4; i_2++) {
                vv_0[i_2] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[8])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (896 + tid))));
            #pragma unroll
            for (int m_2 = 0; m_2 < 4; m_2++) {
                float2 sl_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_2]));
                float2 sl_s_2 = fma_f32x2_rn_noftz(sl_v_2, sl_v_2, make_float2(vv_0[0], vv_0[1]));
                vv_0[0] = sl_s_2.x;
                vv_0[1] = sl_s_2.y;
                float2 sl_d_2 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_2], wf[2 * m_2 + 1]), sl_v_2, make_float2(vv_0[2], vv_0[3]));
                vv_0[2] = sl_d_2.x;
                vv_0[3] = sl_d_2.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[12])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (1344 + tid))));
            #pragma unroll
            for (int m_3 = 0; m_3 < 4; m_3++) {
                float2 sl_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_3]));
                float2 sl_s_3 = fma_f32x2_rn_noftz(sl_v_3, sl_v_3, make_float2(vv_0[0], vv_0[1]));
                vv_0[0] = sl_s_3.x;
                vv_0[1] = sl_s_3.y;
                float2 sl_d_3 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_3], wf[8 + 2 * m_3 + 1]), sl_v_3, make_float2(vv_0[2], vv_0[3]));
                vv_0[2] = sl_d_3.x;
                vv_0[3] = sl_d_3.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (896 + tid))), "l"(v1 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (1344 + tid))), "l"(v1 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            int pf_upper_0 = lane & 16;
            float _add_9;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_9) : "f"(vv_0[2]), "f"(vv_0[3]));
            float _add_10;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_10) : "f"(vv_0[0]), "f"(vv_0[1]));
            float pf_keep_0 = ((pf_upper_0 != 0) ? _add_9 : _add_10);
            float _add_11;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_11) : "f"(vv_0[0]), "f"(vv_0[1]));
            float _add_12;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_12) : "f"(vv_0[2]), "f"(vv_0[3]));
            float pf_send_0 = ((pf_upper_0 != 0) ? _add_11 : _add_12);
            float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, pf_send_0, 16);
            q[1] = pf_keep_0 + _shfl_xor_sync_13;
            alignas(8) float vv_1[4];
            #pragma unroll
            for (int i_3 = 0; i_3 < 4; i_3++) {
                vv_1[i_3] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[16])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (1792 + tid))));
            #pragma unroll
            for (int m_4 = 0; m_4 < 4; m_4++) {
                float2 sl_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_4]));
                float2 sl_s_4 = fma_f32x2_rn_noftz(sl_v_4, sl_v_4, make_float2(vv_1[0], vv_1[1]));
                vv_1[0] = sl_s_4.x;
                vv_1[1] = sl_s_4.y;
                float2 sl_d_4 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_4], wf[2 * m_4 + 1]), sl_v_4, make_float2(vv_1[2], vv_1[3]));
                vv_1[2] = sl_d_4.x;
                vv_1[3] = sl_d_4.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[20])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (2240 + tid))));
            #pragma unroll
            for (int m_5 = 0; m_5 < 4; m_5++) {
                float2 sl_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_5]));
                float2 sl_s_5 = fma_f32x2_rn_noftz(sl_v_5, sl_v_5, make_float2(vv_1[0], vv_1[1]));
                vv_1[0] = sl_s_5.x;
                vv_1[1] = sl_s_5.y;
                float2 sl_d_5 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_5], wf[8 + 2 * m_5 + 1]), sl_v_5, make_float2(vv_1[2], vv_1[3]));
                vv_1[2] = sl_d_5.x;
                vv_1[3] = sl_d_5.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (1792 + tid))), "l"(v2 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (2240 + tid))), "l"(v2 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            int pf_upper_1 = lane & 16;
            float _add_14;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_14) : "f"(vv_1[2]), "f"(vv_1[3]));
            float _add_15;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_15) : "f"(vv_1[0]), "f"(vv_1[1]));
            float pf_keep_1 = ((pf_upper_1 != 0) ? _add_14 : _add_15);
            float _add_16;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_16) : "f"(vv_1[0]), "f"(vv_1[1]));
            float _add_17;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_17) : "f"(vv_1[2]), "f"(vv_1[3]));
            float pf_send_1 = ((pf_upper_1 != 0) ? _add_16 : _add_17);
            float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, pf_send_1, 16);
            q[2] = pf_keep_1 + _shfl_xor_sync_18;
            alignas(8) float vv_2[4];
            #pragma unroll
            for (int i_4 = 0; i_4 < 4; i_4++) {
                vv_2[i_4] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[24])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (2688 + tid))));
            #pragma unroll
            for (int m_6 = 0; m_6 < 4; m_6++) {
                float2 sl_v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_6]));
                float2 sl_s_6 = fma_f32x2_rn_noftz(sl_v_6, sl_v_6, make_float2(vv_2[0], vv_2[1]));
                vv_2[0] = sl_s_6.x;
                vv_2[1] = sl_s_6.y;
                float2 sl_d_6 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_6], wf[2 * m_6 + 1]), sl_v_6, make_float2(vv_2[2], vv_2[3]));
                vv_2[2] = sl_d_6.x;
                vv_2[3] = sl_d_6.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[28])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (3136 + tid))));
            #pragma unroll
            for (int m_7 = 0; m_7 < 4; m_7++) {
                float2 sl_v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_7]));
                float2 sl_s_7 = fma_f32x2_rn_noftz(sl_v_7, sl_v_7, make_float2(vv_2[0], vv_2[1]));
                vv_2[0] = sl_s_7.x;
                vv_2[1] = sl_s_7.y;
                float2 sl_d_7 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_7], wf[8 + 2 * m_7 + 1]), sl_v_7, make_float2(vv_2[2], vv_2[3]));
                vv_2[2] = sl_d_7.x;
                vv_2[3] = sl_d_7.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (2688 + tid))), "l"(v3 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (3136 + tid))), "l"(v3 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            int pf_upper_2 = lane & 16;
            float _add_19;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_19) : "f"(vv_2[2]), "f"(vv_2[3]));
            float _add_20;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_20) : "f"(vv_2[0]), "f"(vv_2[1]));
            float pf_keep_2 = ((pf_upper_2 != 0) ? _add_19 : _add_20);
            float _add_21;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_21) : "f"(vv_2[0]), "f"(vv_2[1]));
            float _add_22;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_22) : "f"(vv_2[2]), "f"(vv_2[3]));
            float pf_send_2 = ((pf_upper_2 != 0) ? _add_21 : _add_22);
            float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, pf_send_2, 16);
            q[3] = pf_keep_2 + _shfl_xor_sync_23;
            alignas(8) float vv_3[4];
            #pragma unroll
            for (int i_5 = 0; i_5 < 4; i_5++) {
                vv_3[i_5] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[32])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (3584 + tid))));
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float2 sl_v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_8]));
                float2 sl_s_8 = fma_f32x2_rn_noftz(sl_v_8, sl_v_8, make_float2(vv_3[0], vv_3[1]));
                vv_3[0] = sl_s_8.x;
                vv_3[1] = sl_s_8.y;
                float2 sl_d_8 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_8], wf[2 * m_8 + 1]), sl_v_8, make_float2(vv_3[2], vv_3[3]));
                vv_3[2] = sl_d_8.x;
                vv_3[3] = sl_d_8.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[36])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (4032 + tid))));
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float2 sl_v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_9]));
                float2 sl_s_9 = fma_f32x2_rn_noftz(sl_v_9, sl_v_9, make_float2(vv_3[0], vv_3[1]));
                vv_3[0] = sl_s_9.x;
                vv_3[1] = sl_s_9.y;
                float2 sl_d_9 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_9], wf[8 + 2 * m_9 + 1]), sl_v_9, make_float2(vv_3[2], vv_3[3]));
                vv_3[2] = sl_d_9.x;
                vv_3[3] = sl_d_9.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (3584 + tid))), "l"(v4 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (4032 + tid))), "l"(v4 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            int pf_upper_3 = lane & 16;
            float _add_24;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_24) : "f"(vv_3[2]), "f"(vv_3[3]));
            float _add_25;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_25) : "f"(vv_3[0]), "f"(vv_3[1]));
            float pf_keep_3 = ((pf_upper_3 != 0) ? _add_24 : _add_25);
            float _add_26;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_26) : "f"(vv_3[0]), "f"(vv_3[1]));
            float _add_27;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_27) : "f"(vv_3[2]), "f"(vv_3[3]));
            float pf_send_3 = ((pf_upper_3 != 0) ? _add_26 : _add_27);
            float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, pf_send_3, 16);
            q[4] = pf_keep_3 + _shfl_xor_sync_28;
            alignas(8) float vv_4[4];
            #pragma unroll
            for (int i_6 = 0; i_6 < 4; i_6++) {
                vv_4[i_6] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[40])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (4480 + tid))));
            #pragma unroll
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float2 sl_v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_10]));
                float2 sl_s_10 = fma_f32x2_rn_noftz(sl_v_10, sl_v_10, make_float2(vv_4[0], vv_4[1]));
                vv_4[0] = sl_s_10.x;
                vv_4[1] = sl_s_10.y;
                float2 sl_d_10 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_10], wf[2 * m_10 + 1]), sl_v_10, make_float2(vv_4[2], vv_4[3]));
                vv_4[2] = sl_d_10.x;
                vv_4[3] = sl_d_10.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[44])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (4928 + tid))));
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float2 sl_v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_11]));
                float2 sl_s_11 = fma_f32x2_rn_noftz(sl_v_11, sl_v_11, make_float2(vv_4[0], vv_4[1]));
                vv_4[0] = sl_s_11.x;
                vv_4[1] = sl_s_11.y;
                float2 sl_d_11 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_11], wf[8 + 2 * m_11 + 1]), sl_v_11, make_float2(vv_4[2], vv_4[3]));
                vv_4[2] = sl_d_11.x;
                vv_4[3] = sl_d_11.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (4480 + tid))), "l"(v5 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (4928 + tid))), "l"(v5 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            int pf_upper_4 = lane & 16;
            float _add_29;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_29) : "f"(vv_4[2]), "f"(vv_4[3]));
            float _add_30;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_30) : "f"(vv_4[0]), "f"(vv_4[1]));
            float pf_keep_4 = ((pf_upper_4 != 0) ? _add_29 : _add_30);
            float _add_31;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_31) : "f"(vv_4[0]), "f"(vv_4[1]));
            float _add_32;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_32) : "f"(vv_4[2]), "f"(vv_4[3]));
            float pf_send_4 = ((pf_upper_4 != 0) ? _add_31 : _add_32);
            float _shfl_xor_sync_33 = __shfl_xor_sync(0xFFFFFFFF, pf_send_4, 16);
            q[5] = pf_keep_4 + _shfl_xor_sync_33;
            asm volatile("cp.async.commit_group;");
            st = 1 - st;
            #pragma unroll
            for (int i_0 = 0; i_0 < 4; i_0++) {
                int ps_upper_0 = lane & 8;
                float ps_keep_0 = ((ps_upper_0 != 0) ? q[4 + i_0] : q[i_0]);
                float ps_send_0 = ((ps_upper_0 != 0) ? q[i_0] : q[4 + i_0]);
                float _shfl_xor_sync_34 = __shfl_xor_sync(0xFFFFFFFF, ps_send_0, 8);
                q[i_0] = ps_keep_0 + _shfl_xor_sync_34;
            }
            #pragma unroll
            for (int i_1_1 = 0; i_1_1 < 2; i_1_1++) {
                int ps_upper_1 = lane & 4;
                float ps_keep_1 = ((ps_upper_1 != 0) ? q[2 + i_1_1] : q[i_1_1]);
                float ps_send_1 = ((ps_upper_1 != 0) ? q[i_1_1] : q[2 + i_1_1]);
                float _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, ps_send_1, 4);
                q[i_1_1] = ps_keep_1 + _shfl_xor_sync_35;
            }
            #pragma unroll
            for (int i_2_1 = 0; i_2_1 < 1; i_2_1++) {
                int ps_upper_2 = lane & 2;
                float ps_keep_2 = ((ps_upper_2 != 0) ? q[1 + i_2_1] : q[i_2_1]);
                float ps_send_2 = ((ps_upper_2 != 0) ? q[i_2_1] : q[1 + i_2_1]);
                float _shfl_xor_sync_36 = __shfl_xor_sync(0xFFFFFFFF, ps_send_2, 2);
                q[i_2_1] = ps_keep_2 + _shfl_xor_sync_36;
            }
            float ps_own = q[0];
            float _shfl_xor_sync_37 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 1);
            ps_own = ps_own + _shfl_xor_sync_37;
            float tx_word = ps_own;
            int tx_row = xs * 182;
            if ((lane & 1) == 0) {
                if ((lane >> 1 & 7) < 6) {
                    wtab[tx_row + warp * 13 + (lane >> 4) * 6 + (lane >> 1 & 7)] = tx_word;
                }
            }
            __syncthreads();
            alignas(8) float tr_w[14];
            #pragma unroll
            for (int wi = 0; wi < 14; wi++) {
                tr_w[wi] = wtab[tx_row + jl + wi * 13];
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
            float tk_ss = tr_w[0];
            alignas(8) float tr_w_0[14];
            #pragma unroll
            for (int wi_1 = 0; wi_1 < 14; wi_1++) {
                tr_w_0[wi_1] = wtab[tx_row + 6 + jl + wi_1 * 13];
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
            float tk_d = tr_w_0[0];
            xs = 1 - xs;
            float _fdiv_39 = __fdiv_rn(tk_ss, 7168.0f);
            float _sqrt_38;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_38) : "f"(_fdiv_39 + eps));
            float tk_r = __frcp_rn(_sqrt_38);
            float tk_s = tk_r * tk_d;
            float tk_m = ((act != 0) ? tk_s : -1e+30f);
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                tk_m = max_noftz(tk_m, __shfl_xor_sync(0xFFFFFFFF, tk_m, offset));
            float _exp_40 = __nv_expf(tk_s - tk_m);
            float tk_e = ((act != 0) ? _exp_40 : 0.0f);
            float tk_z = tk_e;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                tk_z += __shfl_xor_sync(0xFFFFFFFF, tk_z, offset);
            float tk_p = __fdiv_rn(tk_e, tk_z);
            if (warp == 0) {
                if (act != 0) {
                    long long tk_at = (long long)t * (long long)n + (long long)lane;
                    p[tk_at] = tk_p;
                    r[tk_at] = tk_r;
                    d[tk_at] = tk_d;
                }
            }
            float _shfl_sync_41 = __shfl_sync(0xFFFFFFFF, tk_p, 0);
            pj[0] = _shfl_sync_41;
            float _shfl_sync_42 = __shfl_sync(0xFFFFFFFF, tk_p, 1);
            pj[1] = _shfl_sync_42;
            float _shfl_sync_43 = __shfl_sync(0xFFFFFFFF, tk_p, 2);
            pj[2] = _shfl_sync_43;
            float _shfl_sync_44 = __shfl_sync(0xFFFFFFFF, tk_p, 3);
            pj[3] = _shfl_sync_44;
            float _shfl_sync_45 = __shfl_sync(0xFFFFFFFF, tk_p, 4);
            pj[4] = _shfl_sync_45;
            float _shfl_sync_46 = __shfl_sync(0xFFFFFFFF, tk_p, 5);
            pj[5] = _shfl_sync_46;
            float _tk_p = tk_p;
            alignas(8) float ho[16];
            alignas(8) float h_ss[4];
            h_ss[0] = 0.0f;
            h_ss[1] = 0.0f;
            #pragma unroll
            for (int i_3_1 = 0; i_3_1 < 8; i_3_1++) {
                ho[i_3_1] = 0.0f;
            }
            float2 tj_p2_0 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_0 = 0; m_0 < 4; m_0++) {
                float2 tj_o_0 = fma_f32x2_rn_noftz(tj_p2_0, cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_0])), make_float2(ho[2 * m_0], ho[2 * m_0 + 1]));
                ho[2 * m_0] = tj_o_0.x;
                ho[2 * m_0 + 1] = tj_o_0.y;
            }
            float2 tj_p2_1 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_1_1 = 0; m_1_1 < 4; m_1_1++) {
                float2 tj_o_1 = fma_f32x2_rn_noftz(tj_p2_1, cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_1_1])), make_float2(ho[2 * m_1_1], ho[2 * m_1_1 + 1]));
                ho[2 * m_1_1] = tj_o_1.x;
                ho[2 * m_1_1 + 1] = tj_o_1.y;
            }
            float2 tj_p2_2 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_2_1 = 0; m_2_1 < 4; m_2_1++) {
                float2 tj_o_2 = fma_f32x2_rn_noftz(tj_p2_2, cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_2_1])), make_float2(ho[2 * m_2_1], ho[2 * m_2_1 + 1]));
                ho[2 * m_2_1] = tj_o_2.x;
                ho[2 * m_2_1 + 1] = tj_o_2.y;
            }
            float2 tj_p2_3 = make_float2(pj[3], pj[3]);
            #pragma unroll
            for (int m_3_1 = 0; m_3_1 < 4; m_3_1++) {
                float2 tj_o_3 = fma_f32x2_rn_noftz(tj_p2_3, cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_3_1])), make_float2(ho[2 * m_3_1], ho[2 * m_3_1 + 1]));
                ho[2 * m_3_1] = tj_o_3.x;
                ho[2 * m_3_1 + 1] = tj_o_3.y;
            }
            float2 tj_p2_4 = make_float2(pj[4], pj[4]);
            #pragma unroll
            for (int m_4_1 = 0; m_4_1 < 4; m_4_1++) {
                float2 tj_o_4 = fma_f32x2_rn_noftz(tj_p2_4, cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_4_1])), make_float2(ho[2 * m_4_1], ho[2 * m_4_1 + 1]));
                ho[2 * m_4_1] = tj_o_4.x;
                ho[2 * m_4_1 + 1] = tj_o_4.y;
            }
            float2 tj_p2_5 = make_float2(pj[5], pj[5]);
            #pragma unroll
            for (int m_5_1 = 0; m_5_1 < 4; m_5_1++) {
                float2 tj_o_5 = fma_f32x2_rn_noftz(tj_p2_5, cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_5_1])), make_float2(ho[2 * m_5_1], ho[2 * m_5_1 + 1]));
                ho[2 * m_5_1] = tj_o_5.x;
                ho[2 * m_5_1 + 1] = tj_o_5.y;
            }
            #pragma unroll
            for (int m_6_1 = 0; m_6_1 < 4; m_6_1++) {
                float2 hm_v_0 = make_float2(ho[2 * m_6_1], ho[2 * m_6_1 + 1]);
                float2 hm_s_0 = fma_f32x2_rn_noftz(hm_v_0, hm_v_0, make_float2(h_ss[0], h_ss[1]));
                h_ss[0] = hm_s_0.x;
                h_ss[1] = hm_s_0.y;
            }
            h_ss[2] = 0.0f;
            h_ss[3] = 0.0f;
            #pragma unroll
            for (int i_4_1 = 0; i_4_1 < 8; i_4_1++) {
                ho[8 + i_4_1] = 0.0f;
            }
            float2 tj_p2_6 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_7_1 = 0; m_7_1 < 4; m_7_1++) {
                float2 tj_o_6 = fma_f32x2_rn_noftz(tj_p2_6, cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_7_1])), make_float2(ho[8 + 2 * m_7_1], ho[8 + 2 * m_7_1 + 1]));
                ho[8 + 2 * m_7_1] = tj_o_6.x;
                ho[8 + 2 * m_7_1 + 1] = tj_o_6.y;
            }
            float2 tj_p2_7 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_8_1 = 0; m_8_1 < 4; m_8_1++) {
                float2 tj_o_7 = fma_f32x2_rn_noftz(tj_p2_7, cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_8_1])), make_float2(ho[8 + 2 * m_8_1], ho[8 + 2 * m_8_1 + 1]));
                ho[8 + 2 * m_8_1] = tj_o_7.x;
                ho[8 + 2 * m_8_1 + 1] = tj_o_7.y;
            }
            float2 tj_p2_8 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_9_1 = 0; m_9_1 < 4; m_9_1++) {
                float2 tj_o_8 = fma_f32x2_rn_noftz(tj_p2_8, cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_9_1])), make_float2(ho[8 + 2 * m_9_1], ho[8 + 2 * m_9_1 + 1]));
                ho[8 + 2 * m_9_1] = tj_o_8.x;
                ho[8 + 2 * m_9_1 + 1] = tj_o_8.y;
            }
            float2 tj_p2_9 = make_float2(pj[3], pj[3]);
            #pragma unroll
            for (int m_10_1 = 0; m_10_1 < 4; m_10_1++) {
                float2 tj_o_9 = fma_f32x2_rn_noftz(tj_p2_9, cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_10_1])), make_float2(ho[8 + 2 * m_10_1], ho[8 + 2 * m_10_1 + 1]));
                ho[8 + 2 * m_10_1] = tj_o_9.x;
                ho[8 + 2 * m_10_1 + 1] = tj_o_9.y;
            }
            float2 tj_p2_10 = make_float2(pj[4], pj[4]);
            #pragma unroll
            for (int m_11_1 = 0; m_11_1 < 4; m_11_1++) {
                float2 tj_o_10 = fma_f32x2_rn_noftz(tj_p2_10, cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_11_1])), make_float2(ho[8 + 2 * m_11_1], ho[8 + 2 * m_11_1 + 1]));
                ho[8 + 2 * m_11_1] = tj_o_10.x;
                ho[8 + 2 * m_11_1 + 1] = tj_o_10.y;
            }
            float2 tj_p2_11 = make_float2(pj[5], pj[5]);
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 tj_o_11 = fma_f32x2_rn_noftz(tj_p2_11, cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_12])), make_float2(ho[8 + 2 * m_12], ho[8 + 2 * m_12 + 1]));
                ho[8 + 2 * m_12] = tj_o_11.x;
                ho[8 + 2 * m_12 + 1] = tj_o_11.y;
            }
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float2 hm_v_1 = make_float2(ho[8 + 2 * m_13], ho[8 + 2 * m_13 + 1]);
                float2 hm_s_1 = fma_f32x2_rn_noftz(hm_v_1, hm_v_1, make_float2(h_ss[2], h_ss[3]));
                h_ss[2] = hm_s_1.x;
                h_ss[3] = hm_s_1.y;
            }
            float hs_tot;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(hs_tot) : "f"(h_ss[0]), "f"(h_ss[1]));
            float _add_48;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_48) : "f"(h_ss[2]), "f"(h_ss[3]));
            float _add_47;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_47) : "f"(hs_tot), "f"(_add_48));
            hs_tot = _add_47;
            float rn_wsum = hs_tot;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                rn_wsum += __shfl_xor_sync(0xFFFFFFFF, rn_wsum, offset);
            int rn_base = nxs * 14;
            if (lane == 0) {
                ntab[rn_base + warp] = rn_wsum;
            }
            __syncthreads();
            alignas(8) float tr_w_1[14];
            #pragma unroll
            for (int wi_2 = 0; wi_2 < 14; wi_2++) {
                tr_w_1[wi_2] = ntab[rn_base + wi_2];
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
            float rn_tot = tr_w_1[0];
            nxs = 1 - nxs;
            float _fdiv_50 = __fdiv_rn(rn_tot, 7168.0f);
            float _sqrt_49;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_49) : "f"(_fdiv_50 + norm_eps));
            float rn_inv = __frcp_rn(_sqrt_49);
            if (warp == 0) {
                if (lane == 0) {
                    r_norm[(long long)t] = rn_inv;
                }
            }
            float2 rn_inv2 = make_float2(rn_inv, rn_inv);
            alignas(8) float ho_sl_0[8];
            #pragma unroll
            for (int i_5_1 = 0; i_5_1 < 8; i_5_1++) {
                ho_sl_0[i_5_1] = ho[i_5_1];
            }
            if (store_res != 0) {
                alignas(8) unsigned int ss_pk[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ho_sl_0[_lp*2 + 0], ho_sl_0[_lp*2+1 + 0]));
                    ss_pk[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(res_out + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_pk)[0];
            }
            alignas(8) float so_y[8];
            alignas(8) float nw_f[8];
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&nw_f[4 * half])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f[(4 * half) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f[(4 * half) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f[(4 * half) + 3]))
                    : "r"(my_nwm + (unsigned int)(7168 * half)));
            }
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 nw_f2 = make_float2(nw_f[2 * m_14], nw_f[2 * m_14 + 1]);
                float2 _f32x2_mul_a_51 = mul_f32x2_noftz(make_float2(ho_sl_0[2 * m_14], ho_sl_0[2 * m_14 + 1]), rn_inv2);
                float2 sc_f2;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_51), "l"(*(const unsigned long long*)&nw_f2));
                so_y[2 * m_14] = sc_f2.x;
                so_y[2 * m_14 + 1] = sc_f2.y;
            }
            alignas(8) unsigned int ss_pk_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(so_y[_lp*2 + 0], so_y[_lp*2+1 + 0]));
                ss_pk_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(out + ((long long)t * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_pk_1)[0];
            alignas(8) float ho_sl_1[8];
            #pragma unroll
            for (int i_6_1 = 0; i_6_1 < 8; i_6_1++) {
                ho_sl_1[i_6_1] = ho[8 + i_6_1];
            }
            if (store_res != 0) {
                alignas(8) unsigned int ss_pk_0[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ho_sl_1[_lp*2 + 0], ho_sl_1[_lp*2+1 + 0]));
                    ss_pk_0[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(res_out + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_pk_0)[0];
            }
            alignas(8) float so_y_0[8];
            alignas(8) float nw_f_0[8];
            #pragma unroll
            for (int half_4 = 0; half_4 < 2; half_4++) {
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[4 * half_4])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[(4 * half_4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[(4 * half_4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[(4 * half_4) + 3]))
                    : "r"(my_nwm + (unsigned int)(7168 * (2 + half_4))));
            }
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float2 nw_f2_1 = make_float2(nw_f_0[2 * m_15], nw_f_0[2 * m_15 + 1]);
                float2 _f32x2_mul_a_52 = mul_f32x2_noftz(make_float2(ho_sl_1[2 * m_15], ho_sl_1[2 * m_15 + 1]), rn_inv2);
                float2 sc_f2_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_52), "l"(*(const unsigned long long*)&nw_f2_1));
                so_y_0[2 * m_15] = sc_f2_1.x;
                so_y_0[2 * m_15 + 1] = sc_f2_1.y;
            }
            alignas(8) unsigned int ss_pk_1_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(so_y_0[_lp*2 + 0], so_y_0[_lp*2+1 + 0]));
                ss_pk_1_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(out + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_pk_1_1)[0];
        }
        asm volatile("cp.async.wait_group 0;");
    } else {
        #pragma unroll 1
        for (int t_1 = first; t_1 < T; t_1 += step) {
            asm volatile("cp.async.wait_group 1;");
            unsigned int cur_at_1 = stage_addr + (unsigned int)(st * 86016);
            int nxt_1 = t_1 + 2 * step;
            q[0] = 0.0f;
            if (0 < n) {
                alignas(8) float vv_5[4];
                #pragma unroll
                for (int i_7 = 0; i_7 < 4; i_7++) {
                    vv_5[i_7] = 0.0f;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * tid)));
                #pragma unroll
                for (int m_16 = 0; m_16 < 4; m_16++) {
                    float2 sl_v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_16]));
                    float2 sl_s_12 = fma_f32x2_rn_noftz(sl_v_12, sl_v_12, make_float2(vv_5[0], vv_5[1]));
                    vv_5[0] = sl_s_12.x;
                    vv_5[1] = sl_s_12.y;
                    float2 sl_d_12 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_16], wf[2 * m_16 + 1]), sl_v_12, make_float2(vv_5[2], vv_5[3]));
                    vv_5[2] = sl_d_12.x;
                    vv_5[3] = sl_d_12.y;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (448 + tid))));
                #pragma unroll
                for (int m_17 = 0; m_17 < 4; m_17++) {
                    float2 sl_v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_17]));
                    float2 sl_s_13 = fma_f32x2_rn_noftz(sl_v_13, sl_v_13, make_float2(vv_5[0], vv_5[1]));
                    vv_5[0] = sl_s_13.x;
                    vv_5[1] = sl_s_13.y;
                    float2 sl_d_13 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_17], wf[8 + 2 * m_17 + 1]), sl_v_13, make_float2(vv_5[2], vv_5[3]));
                    vv_5[2] = sl_d_13.x;
                    vv_5[3] = sl_d_13.y;
                }
                if (nxt_1 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * tid)), "l"(v0 + ((long long)nxt_1 * 7168ll + (long long)base)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (448 + tid))), "l"(v0 + ((long long)nxt_1 * 7168ll + (long long)(base + 3584))));
                }
                int pf_upper_5 = lane & 16;
                float _add_53;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_53) : "f"(vv_5[2]), "f"(vv_5[3]));
                float _add_54;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_54) : "f"(vv_5[0]), "f"(vv_5[1]));
                float pf_keep_5 = ((pf_upper_5 != 0) ? _add_53 : _add_54);
                float _add_55;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_55) : "f"(vv_5[0]), "f"(vv_5[1]));
                float _add_56;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_56) : "f"(vv_5[2]), "f"(vv_5[3]));
                float pf_send_5 = ((pf_upper_5 != 0) ? _add_55 : _add_56);
                float _shfl_xor_sync_57 = __shfl_xor_sync(0xFFFFFFFF, pf_send_5, 16);
                q[0] = pf_keep_5 + _shfl_xor_sync_57;
            }
            q[1] = 0.0f;
            if (1 < n) {
                alignas(8) float vv_6[4];
                #pragma unroll
                for (int i_8 = 0; i_8 < 4; i_8++) {
                    vv_6[i_8] = 0.0f;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[8])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (896 + tid))));
                #pragma unroll
                for (int m_18 = 0; m_18 < 4; m_18++) {
                    float2 sl_v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_18]));
                    float2 sl_s_14 = fma_f32x2_rn_noftz(sl_v_14, sl_v_14, make_float2(vv_6[0], vv_6[1]));
                    vv_6[0] = sl_s_14.x;
                    vv_6[1] = sl_s_14.y;
                    float2 sl_d_14 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_18], wf[2 * m_18 + 1]), sl_v_14, make_float2(vv_6[2], vv_6[3]));
                    vv_6[2] = sl_d_14.x;
                    vv_6[3] = sl_d_14.y;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[12])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (1344 + tid))));
                #pragma unroll
                for (int m_19 = 0; m_19 < 4; m_19++) {
                    float2 sl_v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_19]));
                    float2 sl_s_15 = fma_f32x2_rn_noftz(sl_v_15, sl_v_15, make_float2(vv_6[0], vv_6[1]));
                    vv_6[0] = sl_s_15.x;
                    vv_6[1] = sl_s_15.y;
                    float2 sl_d_15 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_19], wf[8 + 2 * m_19 + 1]), sl_v_15, make_float2(vv_6[2], vv_6[3]));
                    vv_6[2] = sl_d_15.x;
                    vv_6[3] = sl_d_15.y;
                }
                if (nxt_1 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (896 + tid))), "l"(v1 + ((long long)nxt_1 * 7168ll + (long long)base)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (1344 + tid))), "l"(v1 + ((long long)nxt_1 * 7168ll + (long long)(base + 3584))));
                }
                int pf_upper_6 = lane & 16;
                float _add_58;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_58) : "f"(vv_6[2]), "f"(vv_6[3]));
                float _add_59;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_59) : "f"(vv_6[0]), "f"(vv_6[1]));
                float pf_keep_6 = ((pf_upper_6 != 0) ? _add_58 : _add_59);
                float _add_60;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_60) : "f"(vv_6[0]), "f"(vv_6[1]));
                float _add_61;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_61) : "f"(vv_6[2]), "f"(vv_6[3]));
                float pf_send_6 = ((pf_upper_6 != 0) ? _add_60 : _add_61);
                float _shfl_xor_sync_62 = __shfl_xor_sync(0xFFFFFFFF, pf_send_6, 16);
                q[1] = pf_keep_6 + _shfl_xor_sync_62;
            }
            q[2] = 0.0f;
            if (2 < n) {
                alignas(8) float vv_7[4];
                #pragma unroll
                for (int i_9 = 0; i_9 < 4; i_9++) {
                    vv_7[i_9] = 0.0f;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[16])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (1792 + tid))));
                #pragma unroll
                for (int m_20 = 0; m_20 < 4; m_20++) {
                    float2 sl_v_16 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_20]));
                    float2 sl_s_16 = fma_f32x2_rn_noftz(sl_v_16, sl_v_16, make_float2(vv_7[0], vv_7[1]));
                    vv_7[0] = sl_s_16.x;
                    vv_7[1] = sl_s_16.y;
                    float2 sl_d_16 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_20], wf[2 * m_20 + 1]), sl_v_16, make_float2(vv_7[2], vv_7[3]));
                    vv_7[2] = sl_d_16.x;
                    vv_7[3] = sl_d_16.y;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[20])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (2240 + tid))));
                #pragma unroll
                for (int m_21 = 0; m_21 < 4; m_21++) {
                    float2 sl_v_17 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_21]));
                    float2 sl_s_17 = fma_f32x2_rn_noftz(sl_v_17, sl_v_17, make_float2(vv_7[0], vv_7[1]));
                    vv_7[0] = sl_s_17.x;
                    vv_7[1] = sl_s_17.y;
                    float2 sl_d_17 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_21], wf[8 + 2 * m_21 + 1]), sl_v_17, make_float2(vv_7[2], vv_7[3]));
                    vv_7[2] = sl_d_17.x;
                    vv_7[3] = sl_d_17.y;
                }
                if (nxt_1 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (1792 + tid))), "l"(v2 + ((long long)nxt_1 * 7168ll + (long long)base)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (2240 + tid))), "l"(v2 + ((long long)nxt_1 * 7168ll + (long long)(base + 3584))));
                }
                int pf_upper_7 = lane & 16;
                float _add_63;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_63) : "f"(vv_7[2]), "f"(vv_7[3]));
                float _add_64;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_64) : "f"(vv_7[0]), "f"(vv_7[1]));
                float pf_keep_7 = ((pf_upper_7 != 0) ? _add_63 : _add_64);
                float _add_65;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_65) : "f"(vv_7[0]), "f"(vv_7[1]));
                float _add_66;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_66) : "f"(vv_7[2]), "f"(vv_7[3]));
                float pf_send_7 = ((pf_upper_7 != 0) ? _add_65 : _add_66);
                float _shfl_xor_sync_67 = __shfl_xor_sync(0xFFFFFFFF, pf_send_7, 16);
                q[2] = pf_keep_7 + _shfl_xor_sync_67;
            }
            q[3] = 0.0f;
            if (3 < n) {
                alignas(8) float vv_8[4];
                #pragma unroll
                for (int i_10 = 0; i_10 < 4; i_10++) {
                    vv_8[i_10] = 0.0f;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[24])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (2688 + tid))));
                #pragma unroll
                for (int m_22 = 0; m_22 < 4; m_22++) {
                    float2 sl_v_18 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_22]));
                    float2 sl_s_18 = fma_f32x2_rn_noftz(sl_v_18, sl_v_18, make_float2(vv_8[0], vv_8[1]));
                    vv_8[0] = sl_s_18.x;
                    vv_8[1] = sl_s_18.y;
                    float2 sl_d_18 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_22], wf[2 * m_22 + 1]), sl_v_18, make_float2(vv_8[2], vv_8[3]));
                    vv_8[2] = sl_d_18.x;
                    vv_8[3] = sl_d_18.y;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[28])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (3136 + tid))));
                #pragma unroll
                for (int m_23 = 0; m_23 < 4; m_23++) {
                    float2 sl_v_19 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_23]));
                    float2 sl_s_19 = fma_f32x2_rn_noftz(sl_v_19, sl_v_19, make_float2(vv_8[0], vv_8[1]));
                    vv_8[0] = sl_s_19.x;
                    vv_8[1] = sl_s_19.y;
                    float2 sl_d_19 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_23], wf[8 + 2 * m_23 + 1]), sl_v_19, make_float2(vv_8[2], vv_8[3]));
                    vv_8[2] = sl_d_19.x;
                    vv_8[3] = sl_d_19.y;
                }
                if (nxt_1 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (2688 + tid))), "l"(v3 + ((long long)nxt_1 * 7168ll + (long long)base)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (3136 + tid))), "l"(v3 + ((long long)nxt_1 * 7168ll + (long long)(base + 3584))));
                }
                int pf_upper_8 = lane & 16;
                float _add_68;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_68) : "f"(vv_8[2]), "f"(vv_8[3]));
                float _add_69;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_69) : "f"(vv_8[0]), "f"(vv_8[1]));
                float pf_keep_8 = ((pf_upper_8 != 0) ? _add_68 : _add_69);
                float _add_70;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_70) : "f"(vv_8[0]), "f"(vv_8[1]));
                float _add_71;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_71) : "f"(vv_8[2]), "f"(vv_8[3]));
                float pf_send_8 = ((pf_upper_8 != 0) ? _add_70 : _add_71);
                float _shfl_xor_sync_72 = __shfl_xor_sync(0xFFFFFFFF, pf_send_8, 16);
                q[3] = pf_keep_8 + _shfl_xor_sync_72;
            }
            q[4] = 0.0f;
            if (4 < n) {
                alignas(8) float vv_9[4];
                #pragma unroll
                for (int i_11 = 0; i_11 < 4; i_11++) {
                    vv_9[i_11] = 0.0f;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[32])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (3584 + tid))));
                #pragma unroll
                for (int m_24 = 0; m_24 < 4; m_24++) {
                    float2 sl_v_20 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_24]));
                    float2 sl_s_20 = fma_f32x2_rn_noftz(sl_v_20, sl_v_20, make_float2(vv_9[0], vv_9[1]));
                    vv_9[0] = sl_s_20.x;
                    vv_9[1] = sl_s_20.y;
                    float2 sl_d_20 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_24], wf[2 * m_24 + 1]), sl_v_20, make_float2(vv_9[2], vv_9[3]));
                    vv_9[2] = sl_d_20.x;
                    vv_9[3] = sl_d_20.y;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[36])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (4032 + tid))));
                #pragma unroll
                for (int m_25 = 0; m_25 < 4; m_25++) {
                    float2 sl_v_21 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_25]));
                    float2 sl_s_21 = fma_f32x2_rn_noftz(sl_v_21, sl_v_21, make_float2(vv_9[0], vv_9[1]));
                    vv_9[0] = sl_s_21.x;
                    vv_9[1] = sl_s_21.y;
                    float2 sl_d_21 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_25], wf[8 + 2 * m_25 + 1]), sl_v_21, make_float2(vv_9[2], vv_9[3]));
                    vv_9[2] = sl_d_21.x;
                    vv_9[3] = sl_d_21.y;
                }
                if (nxt_1 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (3584 + tid))), "l"(v4 + ((long long)nxt_1 * 7168ll + (long long)base)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (4032 + tid))), "l"(v4 + ((long long)nxt_1 * 7168ll + (long long)(base + 3584))));
                }
                int pf_upper_9 = lane & 16;
                float _add_73;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_73) : "f"(vv_9[2]), "f"(vv_9[3]));
                float _add_74;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_74) : "f"(vv_9[0]), "f"(vv_9[1]));
                float pf_keep_9 = ((pf_upper_9 != 0) ? _add_73 : _add_74);
                float _add_75;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_75) : "f"(vv_9[0]), "f"(vv_9[1]));
                float _add_76;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_76) : "f"(vv_9[2]), "f"(vv_9[3]));
                float pf_send_9 = ((pf_upper_9 != 0) ? _add_75 : _add_76);
                float _shfl_xor_sync_77 = __shfl_xor_sync(0xFFFFFFFF, pf_send_9, 16);
                q[4] = pf_keep_9 + _shfl_xor_sync_77;
            }
            q[5] = 0.0f;
            if (5 < n) {
                alignas(8) float vv_10[4];
                #pragma unroll
                for (int i_12 = 0; i_12 < 4; i_12++) {
                    vv_10[i_12] = 0.0f;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[40])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (4480 + tid))));
                #pragma unroll
                for (int m_26 = 0; m_26 < 4; m_26++) {
                    float2 sl_v_22 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_26]));
                    float2 sl_s_22 = fma_f32x2_rn_noftz(sl_v_22, sl_v_22, make_float2(vv_10[0], vv_10[1]));
                    vv_10[0] = sl_s_22.x;
                    vv_10[1] = sl_s_22.y;
                    float2 sl_d_22 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_26], wf[2 * m_26 + 1]), sl_v_22, make_float2(vv_10[2], vv_10[3]));
                    vv_10[2] = sl_d_22.x;
                    vv_10[3] = sl_d_22.y;
                }
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw[44])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 3]))
                    : "r"(cur_at_1 + (unsigned int)(16 * (4928 + tid))));
                #pragma unroll
                for (int m_27 = 0; m_27 < 4; m_27++) {
                    float2 sl_v_23 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_27]));
                    float2 sl_s_23 = fma_f32x2_rn_noftz(sl_v_23, sl_v_23, make_float2(vv_10[0], vv_10[1]));
                    vv_10[0] = sl_s_23.x;
                    vv_10[1] = sl_s_23.y;
                    float2 sl_d_23 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_27], wf[8 + 2 * m_27 + 1]), sl_v_23, make_float2(vv_10[2], vv_10[3]));
                    vv_10[2] = sl_d_23.x;
                    vv_10[3] = sl_d_23.y;
                }
                if (nxt_1 < T) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (4480 + tid))), "l"(v5 + ((long long)nxt_1 * 7168ll + (long long)base)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(cur_at_1 + (unsigned int)(16 * (4928 + tid))), "l"(v5 + ((long long)nxt_1 * 7168ll + (long long)(base + 3584))));
                }
                int pf_upper_10 = lane & 16;
                float _add_78;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_78) : "f"(vv_10[2]), "f"(vv_10[3]));
                float _add_79;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_79) : "f"(vv_10[0]), "f"(vv_10[1]));
                float pf_keep_10 = ((pf_upper_10 != 0) ? _add_78 : _add_79);
                float _add_80;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_80) : "f"(vv_10[0]), "f"(vv_10[1]));
                float _add_81;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_81) : "f"(vv_10[2]), "f"(vv_10[3]));
                float pf_send_10 = ((pf_upper_10 != 0) ? _add_80 : _add_81);
                float _shfl_xor_sync_82 = __shfl_xor_sync(0xFFFFFFFF, pf_send_10, 16);
                q[5] = pf_keep_10 + _shfl_xor_sync_82;
            }
            asm volatile("cp.async.commit_group;");
            st = 1 - st;
            #pragma unroll
            for (int i_7_1 = 0; i_7_1 < 4; i_7_1++) {
                int ps_upper_3 = lane & 8;
                float ps_keep_3 = ((ps_upper_3 != 0) ? q[4 + i_7_1] : q[i_7_1]);
                float ps_send_3 = ((ps_upper_3 != 0) ? q[i_7_1] : q[4 + i_7_1]);
                float _shfl_xor_sync_83 = __shfl_xor_sync(0xFFFFFFFF, ps_send_3, 8);
                q[i_7_1] = ps_keep_3 + _shfl_xor_sync_83;
            }
            #pragma unroll
            for (int i_8_1 = 0; i_8_1 < 2; i_8_1++) {
                int ps_upper_4 = lane & 4;
                float ps_keep_4 = ((ps_upper_4 != 0) ? q[2 + i_8_1] : q[i_8_1]);
                float ps_send_4 = ((ps_upper_4 != 0) ? q[i_8_1] : q[2 + i_8_1]);
                float _shfl_xor_sync_84 = __shfl_xor_sync(0xFFFFFFFF, ps_send_4, 4);
                q[i_8_1] = ps_keep_4 + _shfl_xor_sync_84;
            }
            #pragma unroll
            for (int i_9_1 = 0; i_9_1 < 1; i_9_1++) {
                int ps_upper_5 = lane & 2;
                float ps_keep_5 = ((ps_upper_5 != 0) ? q[1 + i_9_1] : q[i_9_1]);
                float ps_send_5 = ((ps_upper_5 != 0) ? q[i_9_1] : q[1 + i_9_1]);
                float _shfl_xor_sync_85 = __shfl_xor_sync(0xFFFFFFFF, ps_send_5, 2);
                q[i_9_1] = ps_keep_5 + _shfl_xor_sync_85;
            }
            float ps_own_1 = q[0];
            float _shfl_xor_sync_86 = __shfl_xor_sync(0xFFFFFFFF, ps_own_1, 1);
            ps_own_1 = ps_own_1 + _shfl_xor_sync_86;
            float tx_word_1 = ps_own_1;
            int tx_row_1 = xs * 182;
            if ((lane & 1) == 0) {
                if ((lane >> 1 & 7) < 6) {
                    wtab[tx_row_1 + warp * 13 + (lane >> 4) * 6 + (lane >> 1 & 7)] = tx_word_1;
                }
            }
            __syncthreads();
            alignas(8) float tr_w_2[14];
            #pragma unroll
            for (int wi_3 = 0; wi_3 < 14; wi_3++) {
                tr_w_2[wi_3] = wtab[tx_row_1 + jl + wi_3 * 13];
            }
            tr_w_2[0] = tr_w_2[0] + tr_w_2[1];
            tr_w_2[2] = tr_w_2[2] + tr_w_2[3];
            tr_w_2[4] = tr_w_2[4] + tr_w_2[5];
            tr_w_2[6] = tr_w_2[6] + tr_w_2[7];
            tr_w_2[8] = tr_w_2[8] + tr_w_2[9];
            tr_w_2[10] = tr_w_2[10] + tr_w_2[11];
            tr_w_2[12] = tr_w_2[12] + tr_w_2[13];
            tr_w_2[0] = tr_w_2[0] + tr_w_2[2];
            tr_w_2[4] = tr_w_2[4] + tr_w_2[6];
            tr_w_2[8] = tr_w_2[8] + tr_w_2[10];
            tr_w_2[0] = tr_w_2[0] + tr_w_2[4];
            tr_w_2[8] = tr_w_2[8] + tr_w_2[12];
            tr_w_2[0] = tr_w_2[0] + tr_w_2[8];
            float tk_ss_1 = tr_w_2[0];
            alignas(8) float tr_w_2_1[14];
            #pragma unroll
            for (int wi_4 = 0; wi_4 < 14; wi_4++) {
                tr_w_2_1[wi_4] = wtab[tx_row_1 + 6 + jl + wi_4 * 13];
            }
            tr_w_2_1[0] = tr_w_2_1[0] + tr_w_2_1[1];
            tr_w_2_1[2] = tr_w_2_1[2] + tr_w_2_1[3];
            tr_w_2_1[4] = tr_w_2_1[4] + tr_w_2_1[5];
            tr_w_2_1[6] = tr_w_2_1[6] + tr_w_2_1[7];
            tr_w_2_1[8] = tr_w_2_1[8] + tr_w_2_1[9];
            tr_w_2_1[10] = tr_w_2_1[10] + tr_w_2_1[11];
            tr_w_2_1[12] = tr_w_2_1[12] + tr_w_2_1[13];
            tr_w_2_1[0] = tr_w_2_1[0] + tr_w_2_1[2];
            tr_w_2_1[4] = tr_w_2_1[4] + tr_w_2_1[6];
            tr_w_2_1[8] = tr_w_2_1[8] + tr_w_2_1[10];
            tr_w_2_1[0] = tr_w_2_1[0] + tr_w_2_1[4];
            tr_w_2_1[8] = tr_w_2_1[8] + tr_w_2_1[12];
            tr_w_2_1[0] = tr_w_2_1[0] + tr_w_2_1[8];
            float tk_d_1 = tr_w_2_1[0];
            xs = 1 - xs;
            float _fdiv_88 = __fdiv_rn(tk_ss_1, 7168.0f);
            float _sqrt_87;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_87) : "f"(_fdiv_88 + eps));
            float tk_r_1 = __frcp_rn(_sqrt_87);
            float tk_s_1 = tk_r_1 * tk_d_1;
            float tk_m_1 = ((act != 0) ? tk_s_1 : -1e+30f);
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                tk_m_1 = max_noftz(tk_m_1, __shfl_xor_sync(0xFFFFFFFF, tk_m_1, offset));
            float _exp_89 = __nv_expf(tk_s_1 - tk_m_1);
            float tk_e_1 = ((act != 0) ? _exp_89 : 0.0f);
            float tk_z_1 = tk_e_1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                tk_z_1 += __shfl_xor_sync(0xFFFFFFFF, tk_z_1, offset);
            float tk_p_1 = __fdiv_rn(tk_e_1, tk_z_1);
            if (warp == 0) {
                if (act != 0) {
                    long long tk_at_1 = (long long)t_1 * (long long)n + (long long)lane;
                    p[tk_at_1] = tk_p_1;
                    r[tk_at_1] = tk_r_1;
                    d[tk_at_1] = tk_d_1;
                }
            }
            pj[0] = 0.0f;
            if (0 < n) {
                float _shfl_sync_90 = __shfl_sync(0xFFFFFFFF, tk_p_1, 0);
                pj[0] = _shfl_sync_90;
            }
            pj[1] = 0.0f;
            if (1 < n) {
                float _shfl_sync_91 = __shfl_sync(0xFFFFFFFF, tk_p_1, 1);
                pj[1] = _shfl_sync_91;
            }
            pj[2] = 0.0f;
            if (2 < n) {
                float _shfl_sync_92 = __shfl_sync(0xFFFFFFFF, tk_p_1, 2);
                pj[2] = _shfl_sync_92;
            }
            pj[3] = 0.0f;
            if (3 < n) {
                float _shfl_sync_93 = __shfl_sync(0xFFFFFFFF, tk_p_1, 3);
                pj[3] = _shfl_sync_93;
            }
            pj[4] = 0.0f;
            if (4 < n) {
                float _shfl_sync_94 = __shfl_sync(0xFFFFFFFF, tk_p_1, 4);
                pj[4] = _shfl_sync_94;
            }
            pj[5] = 0.0f;
            if (5 < n) {
                float _shfl_sync_95 = __shfl_sync(0xFFFFFFFF, tk_p_1, 5);
                pj[5] = _shfl_sync_95;
            }
            float _tk_p_1 = tk_p_1;
            alignas(8) float ho_1[16];
            alignas(8) float h_ss_1[4];
            h_ss_1[0] = 0.0f;
            h_ss_1[1] = 0.0f;
            #pragma unroll
            for (int i_10_1 = 0; i_10_1 < 8; i_10_1++) {
                ho_1[i_10_1] = 0.0f;
            }
            if (0 < n) {
                float2 tj_p2_12 = make_float2(pj[0], pj[0]);
                #pragma unroll
                for (int m_14_1 = 0; m_14_1 < 4; m_14_1++) {
                    float2 tj_o_12 = fma_f32x2_rn_noftz(tj_p2_12, cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_14_1])), make_float2(ho_1[2 * m_14_1], ho_1[2 * m_14_1 + 1]));
                    ho_1[2 * m_14_1] = tj_o_12.x;
                    ho_1[2 * m_14_1 + 1] = tj_o_12.y;
                }
            }
            if (1 < n) {
                float2 tj_p2_13 = make_float2(pj[1], pj[1]);
                #pragma unroll
                for (int m_15_1 = 0; m_15_1 < 4; m_15_1++) {
                    float2 tj_o_13 = fma_f32x2_rn_noftz(tj_p2_13, cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_15_1])), make_float2(ho_1[2 * m_15_1], ho_1[2 * m_15_1 + 1]));
                    ho_1[2 * m_15_1] = tj_o_13.x;
                    ho_1[2 * m_15_1 + 1] = tj_o_13.y;
                }
            }
            if (2 < n) {
                float2 tj_p2_14 = make_float2(pj[2], pj[2]);
                #pragma unroll
                for (int m_16_1 = 0; m_16_1 < 4; m_16_1++) {
                    float2 tj_o_14 = fma_f32x2_rn_noftz(tj_p2_14, cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_16_1])), make_float2(ho_1[2 * m_16_1], ho_1[2 * m_16_1 + 1]));
                    ho_1[2 * m_16_1] = tj_o_14.x;
                    ho_1[2 * m_16_1 + 1] = tj_o_14.y;
                }
            }
            if (3 < n) {
                float2 tj_p2_15 = make_float2(pj[3], pj[3]);
                #pragma unroll
                for (int m_17_1 = 0; m_17_1 < 4; m_17_1++) {
                    float2 tj_o_15 = fma_f32x2_rn_noftz(tj_p2_15, cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_17_1])), make_float2(ho_1[2 * m_17_1], ho_1[2 * m_17_1 + 1]));
                    ho_1[2 * m_17_1] = tj_o_15.x;
                    ho_1[2 * m_17_1 + 1] = tj_o_15.y;
                }
            }
            if (4 < n) {
                float2 tj_p2_16 = make_float2(pj[4], pj[4]);
                #pragma unroll
                for (int m_18_1 = 0; m_18_1 < 4; m_18_1++) {
                    float2 tj_o_16 = fma_f32x2_rn_noftz(tj_p2_16, cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_18_1])), make_float2(ho_1[2 * m_18_1], ho_1[2 * m_18_1 + 1]));
                    ho_1[2 * m_18_1] = tj_o_16.x;
                    ho_1[2 * m_18_1 + 1] = tj_o_16.y;
                }
            }
            if (5 < n) {
                float2 tj_p2_17 = make_float2(pj[5], pj[5]);
                #pragma unroll
                for (int m_19_1 = 0; m_19_1 < 4; m_19_1++) {
                    float2 tj_o_17 = fma_f32x2_rn_noftz(tj_p2_17, cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_19_1])), make_float2(ho_1[2 * m_19_1], ho_1[2 * m_19_1 + 1]));
                    ho_1[2 * m_19_1] = tj_o_17.x;
                    ho_1[2 * m_19_1 + 1] = tj_o_17.y;
                }
            }
            #pragma unroll
            for (int m_20_1 = 0; m_20_1 < 4; m_20_1++) {
                float2 hm_v_2 = make_float2(ho_1[2 * m_20_1], ho_1[2 * m_20_1 + 1]);
                float2 hm_s_2 = fma_f32x2_rn_noftz(hm_v_2, hm_v_2, make_float2(h_ss_1[0], h_ss_1[1]));
                h_ss_1[0] = hm_s_2.x;
                h_ss_1[1] = hm_s_2.y;
            }
            h_ss_1[2] = 0.0f;
            h_ss_1[3] = 0.0f;
            #pragma unroll
            for (int i_11_1 = 0; i_11_1 < 8; i_11_1++) {
                ho_1[8 + i_11_1] = 0.0f;
            }
            if (0 < n) {
                float2 tj_p2_18 = make_float2(pj[0], pj[0]);
                #pragma unroll
                for (int m_21_1 = 0; m_21_1 < 4; m_21_1++) {
                    float2 tj_o_18 = fma_f32x2_rn_noftz(tj_p2_18, cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_21_1])), make_float2(ho_1[8 + 2 * m_21_1], ho_1[8 + 2 * m_21_1 + 1]));
                    ho_1[8 + 2 * m_21_1] = tj_o_18.x;
                    ho_1[8 + 2 * m_21_1 + 1] = tj_o_18.y;
                }
            }
            if (1 < n) {
                float2 tj_p2_19 = make_float2(pj[1], pj[1]);
                #pragma unroll
                for (int m_22_1 = 0; m_22_1 < 4; m_22_1++) {
                    float2 tj_o_19 = fma_f32x2_rn_noftz(tj_p2_19, cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_22_1])), make_float2(ho_1[8 + 2 * m_22_1], ho_1[8 + 2 * m_22_1 + 1]));
                    ho_1[8 + 2 * m_22_1] = tj_o_19.x;
                    ho_1[8 + 2 * m_22_1 + 1] = tj_o_19.y;
                }
            }
            if (2 < n) {
                float2 tj_p2_20 = make_float2(pj[2], pj[2]);
                #pragma unroll
                for (int m_23_1 = 0; m_23_1 < 4; m_23_1++) {
                    float2 tj_o_20 = fma_f32x2_rn_noftz(tj_p2_20, cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_23_1])), make_float2(ho_1[8 + 2 * m_23_1], ho_1[8 + 2 * m_23_1 + 1]));
                    ho_1[8 + 2 * m_23_1] = tj_o_20.x;
                    ho_1[8 + 2 * m_23_1 + 1] = tj_o_20.y;
                }
            }
            if (3 < n) {
                float2 tj_p2_21 = make_float2(pj[3], pj[3]);
                #pragma unroll
                for (int m_24_1 = 0; m_24_1 < 4; m_24_1++) {
                    float2 tj_o_21 = fma_f32x2_rn_noftz(tj_p2_21, cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_24_1])), make_float2(ho_1[8 + 2 * m_24_1], ho_1[8 + 2 * m_24_1 + 1]));
                    ho_1[8 + 2 * m_24_1] = tj_o_21.x;
                    ho_1[8 + 2 * m_24_1 + 1] = tj_o_21.y;
                }
            }
            if (4 < n) {
                float2 tj_p2_22 = make_float2(pj[4], pj[4]);
                #pragma unroll
                for (int m_25_1 = 0; m_25_1 < 4; m_25_1++) {
                    float2 tj_o_22 = fma_f32x2_rn_noftz(tj_p2_22, cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_25_1])), make_float2(ho_1[8 + 2 * m_25_1], ho_1[8 + 2 * m_25_1 + 1]));
                    ho_1[8 + 2 * m_25_1] = tj_o_22.x;
                    ho_1[8 + 2 * m_25_1 + 1] = tj_o_22.y;
                }
            }
            if (5 < n) {
                float2 tj_p2_23 = make_float2(pj[5], pj[5]);
                #pragma unroll
                for (int m_26_1 = 0; m_26_1 < 4; m_26_1++) {
                    float2 tj_o_23 = fma_f32x2_rn_noftz(tj_p2_23, cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_26_1])), make_float2(ho_1[8 + 2 * m_26_1], ho_1[8 + 2 * m_26_1 + 1]));
                    ho_1[8 + 2 * m_26_1] = tj_o_23.x;
                    ho_1[8 + 2 * m_26_1 + 1] = tj_o_23.y;
                }
            }
            #pragma unroll
            for (int m_27_1 = 0; m_27_1 < 4; m_27_1++) {
                float2 hm_v_3 = make_float2(ho_1[8 + 2 * m_27_1], ho_1[8 + 2 * m_27_1 + 1]);
                float2 hm_s_3 = fma_f32x2_rn_noftz(hm_v_3, hm_v_3, make_float2(h_ss_1[2], h_ss_1[3]));
                h_ss_1[2] = hm_s_3.x;
                h_ss_1[3] = hm_s_3.y;
            }
            float hs_tot_1;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(hs_tot_1) : "f"(h_ss_1[0]), "f"(h_ss_1[1]));
            float _add_97;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_97) : "f"(h_ss_1[2]), "f"(h_ss_1[3]));
            float _add_96;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_96) : "f"(hs_tot_1), "f"(_add_97));
            hs_tot_1 = _add_96;
            float rn_wsum_1 = hs_tot_1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                rn_wsum_1 += __shfl_xor_sync(0xFFFFFFFF, rn_wsum_1, offset);
            int rn_base_1 = nxs * 14;
            if (lane == 0) {
                ntab[rn_base_1 + warp] = rn_wsum_1;
            }
            __syncthreads();
            alignas(8) float tr_w_3[14];
            #pragma unroll
            for (int wi_5 = 0; wi_5 < 14; wi_5++) {
                tr_w_3[wi_5] = ntab[rn_base_1 + wi_5];
            }
            tr_w_3[0] = tr_w_3[0] + tr_w_3[1];
            tr_w_3[2] = tr_w_3[2] + tr_w_3[3];
            tr_w_3[4] = tr_w_3[4] + tr_w_3[5];
            tr_w_3[6] = tr_w_3[6] + tr_w_3[7];
            tr_w_3[8] = tr_w_3[8] + tr_w_3[9];
            tr_w_3[10] = tr_w_3[10] + tr_w_3[11];
            tr_w_3[12] = tr_w_3[12] + tr_w_3[13];
            tr_w_3[0] = tr_w_3[0] + tr_w_3[2];
            tr_w_3[4] = tr_w_3[4] + tr_w_3[6];
            tr_w_3[8] = tr_w_3[8] + tr_w_3[10];
            tr_w_3[0] = tr_w_3[0] + tr_w_3[4];
            tr_w_3[8] = tr_w_3[8] + tr_w_3[12];
            tr_w_3[0] = tr_w_3[0] + tr_w_3[8];
            float rn_tot_1 = tr_w_3[0];
            nxs = 1 - nxs;
            float _fdiv_99 = __fdiv_rn(rn_tot_1, 7168.0f);
            float _sqrt_98;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_98) : "f"(_fdiv_99 + norm_eps));
            float rn_inv_1 = __frcp_rn(_sqrt_98);
            if (warp == 0) {
                if (lane == 0) {
                    r_norm[(long long)t_1] = rn_inv_1;
                }
            }
            float2 rn_inv2_1 = make_float2(rn_inv_1, rn_inv_1);
            alignas(8) float ho_sl_2[8];
            #pragma unroll
            for (int i_12_1 = 0; i_12_1 < 8; i_12_1++) {
                ho_sl_2[i_12_1] = ho_1[i_12_1];
            }
            if (store_res != 0) {
                alignas(8) unsigned int ss_pk_2[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ho_sl_2[_lp*2 + 0], ho_sl_2[_lp*2+1 + 0]));
                    ss_pk_2[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(res_out + ((long long)t_1 * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_pk_2)[0];
            }
            alignas(8) float so_y_1[8];
            alignas(8) float nw_f_1[8];
            #pragma unroll
            for (int half_5 = 0; half_5 < 2; half_5++) {
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[4 * half_5])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[(4 * half_5) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[(4 * half_5) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[(4 * half_5) + 3]))
                    : "r"(my_nwm + (unsigned int)(7168 * half_5)));
            }
            #pragma unroll
            for (int m_28 = 0; m_28 < 4; m_28++) {
                float2 nw_f2_2 = make_float2(nw_f_1[2 * m_28], nw_f_1[2 * m_28 + 1]);
                float2 _f32x2_mul_a_100 = mul_f32x2_noftz(make_float2(ho_sl_2[2 * m_28], ho_sl_2[2 * m_28 + 1]), rn_inv2_1);
                float2 sc_f2_2;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_100), "l"(*(const unsigned long long*)&nw_f2_2));
                so_y_1[2 * m_28] = sc_f2_2.x;
                so_y_1[2 * m_28 + 1] = sc_f2_2.y;
            }
            alignas(8) unsigned int ss_pk_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(so_y_1[_lp*2 + 0], so_y_1[_lp*2+1 + 0]));
                ss_pk_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(out + ((long long)t_1 * 7168ll + (long long)base))[0] = reinterpret_cast<int4*>(ss_pk_3)[0];
            alignas(8) float ho_sl_3[8];
            #pragma unroll
            for (int i_13 = 0; i_13 < 8; i_13++) {
                ho_sl_3[i_13] = ho_1[8 + i_13];
            }
            if (store_res != 0) {
                alignas(8) unsigned int ss_pk_2_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ho_sl_3[_lp*2 + 0], ho_sl_3[_lp*2+1 + 0]));
                    ss_pk_2_1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(res_out + ((long long)t_1 * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_pk_2_1)[0];
            }
            alignas(8) float so_y_1_1[8];
            alignas(8) float nw_f_1_1[8];
            #pragma unroll
            for (int half_6 = 0; half_6 < 2; half_6++) {
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1_1[4 * half_6])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1_1[(4 * half_6) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1_1[(4 * half_6) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1_1[(4 * half_6) + 3]))
                    : "r"(my_nwm + (unsigned int)(7168 * (2 + half_6))));
            }
            #pragma unroll
            for (int m_29 = 0; m_29 < 4; m_29++) {
                float2 nw_f2_3 = make_float2(nw_f_1_1[2 * m_29], nw_f_1_1[2 * m_29 + 1]);
                float2 _f32x2_mul_a_101 = mul_f32x2_noftz(make_float2(ho_sl_3[2 * m_29], ho_sl_3[2 * m_29 + 1]), rn_inv2_1);
                float2 sc_f2_3;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_101), "l"(*(const unsigned long long*)&nw_f2_3));
                so_y_1_1[2 * m_29] = sc_f2_3.x;
                so_y_1_1[2 * m_29 + 1] = sc_f2_3.y;
            }
            alignas(8) unsigned int ss_pk_3_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(so_y_1_1[_lp*2 + 0], so_y_1_1[_lp*2+1 + 0]));
                ss_pk_3_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(out + ((long long)t_1 * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_pk_3_1)[0];
        }
        asm volatile("cp.async.wait_group 0;");
    }
}

} // extern "C"
