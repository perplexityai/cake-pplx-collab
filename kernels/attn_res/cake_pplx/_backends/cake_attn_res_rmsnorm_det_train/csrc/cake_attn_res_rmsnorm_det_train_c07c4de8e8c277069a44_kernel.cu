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
kernel_cake_attn_res_rmsnorm_det_train_c07c4de8e8c277069a44(__nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, __nv_bfloat16* __restrict__ res_out, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, float* __restrict__ r_norm, int T, int n, float eps, float norm_eps, int store_res)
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
    float* ntab = reinterpret_cast<float*>(smem_raw + 2128);
    const int _ntab_addr = smem + 2128;
    unsigned int* _nwm = reinterpret_cast<unsigned int*>(smem_raw + 2240);
    const int nwm_addr = smem + 2240;
    unsigned int* _stage = reinterpret_cast<unsigned int*>(smem_raw + 30912);
    const int stage_addr = smem + 30912;

    // === Task calls (declaration order) ===
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (8) ? (lane) : (8));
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
    alignas(8) unsigned int vw[72];
    alignas(8) float pj[9];
    alignas(8) float q[9];
    int xs = 0;
    int nxs = 0;
    if (first < T) {
        if (0 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * tid)), "l"(v0 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (448 + tid))), "l"(v0 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (first < T) {
        if (1 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (896 + tid))), "l"(v1 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (1344 + tid))), "l"(v1 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (first < T) {
        if (2 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (1792 + tid))), "l"(v2 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (2240 + tid))), "l"(v2 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (first < T) {
        if (3 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (2688 + tid))), "l"(v3 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (3136 + tid))), "l"(v3 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (first < T) {
        if (4 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (3584 + tid))), "l"(v4 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (4032 + tid))), "l"(v4 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (first < T) {
        if (5 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (4480 + tid))), "l"(v5 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (4928 + tid))), "l"(v5 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (first < T) {
        if (6 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (5376 + tid))), "l"(v6 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (5824 + tid))), "l"(v6 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (first < T) {
        if (7 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (6272 + tid))), "l"(v7 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (6720 + tid))), "l"(v7 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    if (first < T) {
        if (8 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (7168 + tid))), "l"(v8 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (7616 + tid))), "l"(v8 + ((long long)first * 7168ll + (long long)(base + 3584))));
        }
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll 1
    for (int t = first; t < T; t += step) {
        unsigned int cur_at = stage_addr;
        int nxt = t + step;
        q[0] = 0.0f;
        if (0 < n) {
            asm volatile("cp.async.wait_group 8;");
            alignas(8) float vv[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                vv[i] = 0.0f;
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
            asm volatile("cp.async.commit_group;");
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
        }
        if (0 >= n) {
            asm volatile("cp.async.wait_group 8;");
            asm volatile("cp.async.commit_group;");
        }
        q[1] = 0.0f;
        if (1 < n) {
            asm volatile("cp.async.wait_group 8;");
            alignas(8) float vv_1[4];
            #pragma unroll
            for (int i_1 = 0; i_1 < 4; i_1++) {
                vv_1[i_1] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[8])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (896 + tid))));
            #pragma unroll
            for (int m_2 = 0; m_2 < 4; m_2++) {
                float2 sl_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_2]));
                float2 sl_s_2 = fma_f32x2_rn_noftz(sl_v_2, sl_v_2, make_float2(vv_1[0], vv_1[1]));
                vv_1[0] = sl_s_2.x;
                vv_1[1] = sl_s_2.y;
                float2 sl_d_2 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_2], wf[2 * m_2 + 1]), sl_v_2, make_float2(vv_1[2], vv_1[3]));
                vv_1[2] = sl_d_2.x;
                vv_1[3] = sl_d_2.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[12])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (1344 + tid))));
            #pragma unroll
            for (int m_3 = 0; m_3 < 4; m_3++) {
                float2 sl_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_3]));
                float2 sl_s_3 = fma_f32x2_rn_noftz(sl_v_3, sl_v_3, make_float2(vv_1[0], vv_1[1]));
                vv_1[0] = sl_s_3.x;
                vv_1[1] = sl_s_3.y;
                float2 sl_d_3 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_3], wf[8 + 2 * m_3 + 1]), sl_v_3, make_float2(vv_1[2], vv_1[3]));
                vv_1[2] = sl_d_3.x;
                vv_1[3] = sl_d_3.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (896 + tid))), "l"(v1 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (1344 + tid))), "l"(v1 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            int pf_upper_1 = lane & 16;
            float _add_9;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_9) : "f"(vv_1[2]), "f"(vv_1[3]));
            float _add_10;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_10) : "f"(vv_1[0]), "f"(vv_1[1]));
            float pf_keep_1 = ((pf_upper_1 != 0) ? _add_9 : _add_10);
            float _add_11;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_11) : "f"(vv_1[0]), "f"(vv_1[1]));
            float _add_12;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_12) : "f"(vv_1[2]), "f"(vv_1[3]));
            float pf_send_1 = ((pf_upper_1 != 0) ? _add_11 : _add_12);
            float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, pf_send_1, 16);
            q[1] = pf_keep_1 + _shfl_xor_sync_13;
        }
        if (1 >= n) {
            asm volatile("cp.async.wait_group 8;");
            asm volatile("cp.async.commit_group;");
        }
        q[2] = 0.0f;
        if (2 < n) {
            asm volatile("cp.async.wait_group 8;");
            alignas(8) float vv_2[4];
            #pragma unroll
            for (int i_2 = 0; i_2 < 4; i_2++) {
                vv_2[i_2] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[16])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (1792 + tid))));
            #pragma unroll
            for (int m_4 = 0; m_4 < 4; m_4++) {
                float2 sl_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_4]));
                float2 sl_s_4 = fma_f32x2_rn_noftz(sl_v_4, sl_v_4, make_float2(vv_2[0], vv_2[1]));
                vv_2[0] = sl_s_4.x;
                vv_2[1] = sl_s_4.y;
                float2 sl_d_4 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_4], wf[2 * m_4 + 1]), sl_v_4, make_float2(vv_2[2], vv_2[3]));
                vv_2[2] = sl_d_4.x;
                vv_2[3] = sl_d_4.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[20])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (2240 + tid))));
            #pragma unroll
            for (int m_5 = 0; m_5 < 4; m_5++) {
                float2 sl_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_5]));
                float2 sl_s_5 = fma_f32x2_rn_noftz(sl_v_5, sl_v_5, make_float2(vv_2[0], vv_2[1]));
                vv_2[0] = sl_s_5.x;
                vv_2[1] = sl_s_5.y;
                float2 sl_d_5 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_5], wf[8 + 2 * m_5 + 1]), sl_v_5, make_float2(vv_2[2], vv_2[3]));
                vv_2[2] = sl_d_5.x;
                vv_2[3] = sl_d_5.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (1792 + tid))), "l"(v2 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (2240 + tid))), "l"(v2 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            int pf_upper_2 = lane & 16;
            float _add_14;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_14) : "f"(vv_2[2]), "f"(vv_2[3]));
            float _add_15;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_15) : "f"(vv_2[0]), "f"(vv_2[1]));
            float pf_keep_2 = ((pf_upper_2 != 0) ? _add_14 : _add_15);
            float _add_16;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_16) : "f"(vv_2[0]), "f"(vv_2[1]));
            float _add_17;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_17) : "f"(vv_2[2]), "f"(vv_2[3]));
            float pf_send_2 = ((pf_upper_2 != 0) ? _add_16 : _add_17);
            float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, pf_send_2, 16);
            q[2] = pf_keep_2 + _shfl_xor_sync_18;
        }
        if (2 >= n) {
            asm volatile("cp.async.wait_group 8;");
            asm volatile("cp.async.commit_group;");
        }
        q[3] = 0.0f;
        if (3 < n) {
            asm volatile("cp.async.wait_group 8;");
            alignas(8) float vv_3[4];
            #pragma unroll
            for (int i_3 = 0; i_3 < 4; i_3++) {
                vv_3[i_3] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[24])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (2688 + tid))));
            #pragma unroll
            for (int m_6 = 0; m_6 < 4; m_6++) {
                float2 sl_v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_6]));
                float2 sl_s_6 = fma_f32x2_rn_noftz(sl_v_6, sl_v_6, make_float2(vv_3[0], vv_3[1]));
                vv_3[0] = sl_s_6.x;
                vv_3[1] = sl_s_6.y;
                float2 sl_d_6 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_6], wf[2 * m_6 + 1]), sl_v_6, make_float2(vv_3[2], vv_3[3]));
                vv_3[2] = sl_d_6.x;
                vv_3[3] = sl_d_6.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[28])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (3136 + tid))));
            #pragma unroll
            for (int m_7 = 0; m_7 < 4; m_7++) {
                float2 sl_v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_7]));
                float2 sl_s_7 = fma_f32x2_rn_noftz(sl_v_7, sl_v_7, make_float2(vv_3[0], vv_3[1]));
                vv_3[0] = sl_s_7.x;
                vv_3[1] = sl_s_7.y;
                float2 sl_d_7 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_7], wf[8 + 2 * m_7 + 1]), sl_v_7, make_float2(vv_3[2], vv_3[3]));
                vv_3[2] = sl_d_7.x;
                vv_3[3] = sl_d_7.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (2688 + tid))), "l"(v3 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (3136 + tid))), "l"(v3 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            int pf_upper_3 = lane & 16;
            float _add_19;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_19) : "f"(vv_3[2]), "f"(vv_3[3]));
            float _add_20;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_20) : "f"(vv_3[0]), "f"(vv_3[1]));
            float pf_keep_3 = ((pf_upper_3 != 0) ? _add_19 : _add_20);
            float _add_21;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_21) : "f"(vv_3[0]), "f"(vv_3[1]));
            float _add_22;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_22) : "f"(vv_3[2]), "f"(vv_3[3]));
            float pf_send_3 = ((pf_upper_3 != 0) ? _add_21 : _add_22);
            float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, pf_send_3, 16);
            q[3] = pf_keep_3 + _shfl_xor_sync_23;
        }
        if (3 >= n) {
            asm volatile("cp.async.wait_group 8;");
            asm volatile("cp.async.commit_group;");
        }
        q[4] = 0.0f;
        if (4 < n) {
            asm volatile("cp.async.wait_group 8;");
            alignas(8) float vv_4[4];
            #pragma unroll
            for (int i_4 = 0; i_4 < 4; i_4++) {
                vv_4[i_4] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[32])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (3584 + tid))));
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float2 sl_v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_8]));
                float2 sl_s_8 = fma_f32x2_rn_noftz(sl_v_8, sl_v_8, make_float2(vv_4[0], vv_4[1]));
                vv_4[0] = sl_s_8.x;
                vv_4[1] = sl_s_8.y;
                float2 sl_d_8 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_8], wf[2 * m_8 + 1]), sl_v_8, make_float2(vv_4[2], vv_4[3]));
                vv_4[2] = sl_d_8.x;
                vv_4[3] = sl_d_8.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[36])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (4032 + tid))));
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float2 sl_v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_9]));
                float2 sl_s_9 = fma_f32x2_rn_noftz(sl_v_9, sl_v_9, make_float2(vv_4[0], vv_4[1]));
                vv_4[0] = sl_s_9.x;
                vv_4[1] = sl_s_9.y;
                float2 sl_d_9 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_9], wf[8 + 2 * m_9 + 1]), sl_v_9, make_float2(vv_4[2], vv_4[3]));
                vv_4[2] = sl_d_9.x;
                vv_4[3] = sl_d_9.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (3584 + tid))), "l"(v4 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (4032 + tid))), "l"(v4 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            int pf_upper_4 = lane & 16;
            float _add_24;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_24) : "f"(vv_4[2]), "f"(vv_4[3]));
            float _add_25;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_25) : "f"(vv_4[0]), "f"(vv_4[1]));
            float pf_keep_4 = ((pf_upper_4 != 0) ? _add_24 : _add_25);
            float _add_26;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_26) : "f"(vv_4[0]), "f"(vv_4[1]));
            float _add_27;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_27) : "f"(vv_4[2]), "f"(vv_4[3]));
            float pf_send_4 = ((pf_upper_4 != 0) ? _add_26 : _add_27);
            float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, pf_send_4, 16);
            q[4] = pf_keep_4 + _shfl_xor_sync_28;
        }
        if (4 >= n) {
            asm volatile("cp.async.wait_group 8;");
            asm volatile("cp.async.commit_group;");
        }
        q[5] = 0.0f;
        if (5 < n) {
            asm volatile("cp.async.wait_group 8;");
            alignas(8) float vv_5[4];
            #pragma unroll
            for (int i_5 = 0; i_5 < 4; i_5++) {
                vv_5[i_5] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[40])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (4480 + tid))));
            #pragma unroll
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float2 sl_v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_10]));
                float2 sl_s_10 = fma_f32x2_rn_noftz(sl_v_10, sl_v_10, make_float2(vv_5[0], vv_5[1]));
                vv_5[0] = sl_s_10.x;
                vv_5[1] = sl_s_10.y;
                float2 sl_d_10 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_10], wf[2 * m_10 + 1]), sl_v_10, make_float2(vv_5[2], vv_5[3]));
                vv_5[2] = sl_d_10.x;
                vv_5[3] = sl_d_10.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[44])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (4928 + tid))));
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float2 sl_v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_11]));
                float2 sl_s_11 = fma_f32x2_rn_noftz(sl_v_11, sl_v_11, make_float2(vv_5[0], vv_5[1]));
                vv_5[0] = sl_s_11.x;
                vv_5[1] = sl_s_11.y;
                float2 sl_d_11 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_11], wf[8 + 2 * m_11 + 1]), sl_v_11, make_float2(vv_5[2], vv_5[3]));
                vv_5[2] = sl_d_11.x;
                vv_5[3] = sl_d_11.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (4480 + tid))), "l"(v5 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (4928 + tid))), "l"(v5 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            int pf_upper_5 = lane & 16;
            float _add_29;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_29) : "f"(vv_5[2]), "f"(vv_5[3]));
            float _add_30;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_30) : "f"(vv_5[0]), "f"(vv_5[1]));
            float pf_keep_5 = ((pf_upper_5 != 0) ? _add_29 : _add_30);
            float _add_31;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_31) : "f"(vv_5[0]), "f"(vv_5[1]));
            float _add_32;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_32) : "f"(vv_5[2]), "f"(vv_5[3]));
            float pf_send_5 = ((pf_upper_5 != 0) ? _add_31 : _add_32);
            float _shfl_xor_sync_33 = __shfl_xor_sync(0xFFFFFFFF, pf_send_5, 16);
            q[5] = pf_keep_5 + _shfl_xor_sync_33;
        }
        if (5 >= n) {
            asm volatile("cp.async.wait_group 8;");
            asm volatile("cp.async.commit_group;");
        }
        q[6] = 0.0f;
        if (6 < n) {
            asm volatile("cp.async.wait_group 8;");
            alignas(8) float vv_6[4];
            #pragma unroll
            for (int i_6 = 0; i_6 < 4; i_6++) {
                vv_6[i_6] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[48])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(48) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(48) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(48) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (5376 + tid))));
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 sl_v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[48 + m_12]));
                float2 sl_s_12 = fma_f32x2_rn_noftz(sl_v_12, sl_v_12, make_float2(vv_6[0], vv_6[1]));
                vv_6[0] = sl_s_12.x;
                vv_6[1] = sl_s_12.y;
                float2 sl_d_12 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_12], wf[2 * m_12 + 1]), sl_v_12, make_float2(vv_6[2], vv_6[3]));
                vv_6[2] = sl_d_12.x;
                vv_6[3] = sl_d_12.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[52])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(52) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(52) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(52) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (5824 + tid))));
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float2 sl_v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[52 + m_13]));
                float2 sl_s_13 = fma_f32x2_rn_noftz(sl_v_13, sl_v_13, make_float2(vv_6[0], vv_6[1]));
                vv_6[0] = sl_s_13.x;
                vv_6[1] = sl_s_13.y;
                float2 sl_d_13 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_13], wf[8 + 2 * m_13 + 1]), sl_v_13, make_float2(vv_6[2], vv_6[3]));
                vv_6[2] = sl_d_13.x;
                vv_6[3] = sl_d_13.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (5376 + tid))), "l"(v6 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (5824 + tid))), "l"(v6 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            int pf_upper_6 = lane & 16;
            float _add_34;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_34) : "f"(vv_6[2]), "f"(vv_6[3]));
            float _add_35;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_35) : "f"(vv_6[0]), "f"(vv_6[1]));
            float pf_keep_6 = ((pf_upper_6 != 0) ? _add_34 : _add_35);
            float _add_36;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_36) : "f"(vv_6[0]), "f"(vv_6[1]));
            float _add_37;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_37) : "f"(vv_6[2]), "f"(vv_6[3]));
            float pf_send_6 = ((pf_upper_6 != 0) ? _add_36 : _add_37);
            float _shfl_xor_sync_38 = __shfl_xor_sync(0xFFFFFFFF, pf_send_6, 16);
            q[6] = pf_keep_6 + _shfl_xor_sync_38;
        }
        if (6 >= n) {
            asm volatile("cp.async.wait_group 8;");
            asm volatile("cp.async.commit_group;");
        }
        q[7] = 0.0f;
        if (7 < n) {
            asm volatile("cp.async.wait_group 8;");
            alignas(8) float vv_7[4];
            #pragma unroll
            for (int i_7 = 0; i_7 < 4; i_7++) {
                vv_7[i_7] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[56])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(56) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(56) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(56) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (6272 + tid))));
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 sl_v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[56 + m_14]));
                float2 sl_s_14 = fma_f32x2_rn_noftz(sl_v_14, sl_v_14, make_float2(vv_7[0], vv_7[1]));
                vv_7[0] = sl_s_14.x;
                vv_7[1] = sl_s_14.y;
                float2 sl_d_14 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_14], wf[2 * m_14 + 1]), sl_v_14, make_float2(vv_7[2], vv_7[3]));
                vv_7[2] = sl_d_14.x;
                vv_7[3] = sl_d_14.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[60])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(60) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(60) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(60) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (6720 + tid))));
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float2 sl_v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[60 + m_15]));
                float2 sl_s_15 = fma_f32x2_rn_noftz(sl_v_15, sl_v_15, make_float2(vv_7[0], vv_7[1]));
                vv_7[0] = sl_s_15.x;
                vv_7[1] = sl_s_15.y;
                float2 sl_d_15 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_15], wf[8 + 2 * m_15 + 1]), sl_v_15, make_float2(vv_7[2], vv_7[3]));
                vv_7[2] = sl_d_15.x;
                vv_7[3] = sl_d_15.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (6272 + tid))), "l"(v7 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (6720 + tid))), "l"(v7 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            int pf_upper_7 = lane & 16;
            float _add_39;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_39) : "f"(vv_7[2]), "f"(vv_7[3]));
            float _add_40;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_40) : "f"(vv_7[0]), "f"(vv_7[1]));
            float pf_keep_7 = ((pf_upper_7 != 0) ? _add_39 : _add_40);
            float _add_41;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_41) : "f"(vv_7[0]), "f"(vv_7[1]));
            float _add_42;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_42) : "f"(vv_7[2]), "f"(vv_7[3]));
            float pf_send_7 = ((pf_upper_7 != 0) ? _add_41 : _add_42);
            float _shfl_xor_sync_43 = __shfl_xor_sync(0xFFFFFFFF, pf_send_7, 16);
            q[7] = pf_keep_7 + _shfl_xor_sync_43;
        }
        if (7 >= n) {
            asm volatile("cp.async.wait_group 8;");
            asm volatile("cp.async.commit_group;");
        }
        q[8] = 0.0f;
        if (8 < n) {
            asm volatile("cp.async.wait_group 8;");
            alignas(8) float vv_8[4];
            #pragma unroll
            for (int i_8 = 0; i_8 < 4; i_8++) {
                vv_8[i_8] = 0.0f;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[64])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(64) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(64) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(64) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (7168 + tid))));
            #pragma unroll
            for (int m_16 = 0; m_16 < 4; m_16++) {
                float2 sl_v_16 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[64 + m_16]));
                float2 sl_s_16 = fma_f32x2_rn_noftz(sl_v_16, sl_v_16, make_float2(vv_8[0], vv_8[1]));
                vv_8[0] = sl_s_16.x;
                vv_8[1] = sl_s_16.y;
                float2 sl_d_16 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_16], wf[2 * m_16 + 1]), sl_v_16, make_float2(vv_8[2], vv_8[3]));
                vv_8[2] = sl_d_16.x;
                vv_8[3] = sl_d_16.y;
            }
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[68])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(68) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(68) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(68) + 3]))
                : "r"(cur_at + (unsigned int)(16 * (7616 + tid))));
            #pragma unroll
            for (int m_17 = 0; m_17 < 4; m_17++) {
                float2 sl_v_17 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[68 + m_17]));
                float2 sl_s_17 = fma_f32x2_rn_noftz(sl_v_17, sl_v_17, make_float2(vv_8[0], vv_8[1]));
                vv_8[0] = sl_s_17.x;
                vv_8[1] = sl_s_17.y;
                float2 sl_d_17 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_17], wf[8 + 2 * m_17 + 1]), sl_v_17, make_float2(vv_8[2], vv_8[3]));
                vv_8[2] = sl_d_17.x;
                vv_8[3] = sl_d_17.y;
            }
            if (nxt < T) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (7168 + tid))), "l"(v8 + ((long long)nxt * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(cur_at + (unsigned int)(16 * (7616 + tid))), "l"(v8 + ((long long)nxt * 7168ll + (long long)(base + 3584))));
            }
            asm volatile("cp.async.commit_group;");
            int pf_upper_8 = lane & 16;
            float _add_44;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_44) : "f"(vv_8[2]), "f"(vv_8[3]));
            float _add_45;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_45) : "f"(vv_8[0]), "f"(vv_8[1]));
            float pf_keep_8 = ((pf_upper_8 != 0) ? _add_44 : _add_45);
            float _add_46;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_46) : "f"(vv_8[0]), "f"(vv_8[1]));
            float _add_47;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_47) : "f"(vv_8[2]), "f"(vv_8[3]));
            float pf_send_8 = ((pf_upper_8 != 0) ? _add_46 : _add_47);
            float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, pf_send_8, 16);
            q[8] = pf_keep_8 + _shfl_xor_sync_48;
        }
        if (8 >= n) {
            asm volatile("cp.async.wait_group 8;");
            asm volatile("cp.async.commit_group;");
        }
        #pragma unroll
        for (int i_0 = 0; i_0 < 4; i_0++) {
            int ps_upper_0 = lane & 8;
            float ps_keep_0 = ((ps_upper_0 != 0) ? q[4 + i_0] : q[i_0]);
            float ps_send_0 = ((ps_upper_0 != 0) ? q[i_0] : q[4 + i_0]);
            float _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, ps_send_0, 8);
            q[i_0] = ps_keep_0 + _shfl_xor_sync_49;
        }
        #pragma unroll
        for (int i_1_1 = 0; i_1_1 < 2; i_1_1++) {
            int ps_upper_1 = lane & 4;
            float ps_keep_1 = ((ps_upper_1 != 0) ? q[2 + i_1_1] : q[i_1_1]);
            float ps_send_1 = ((ps_upper_1 != 0) ? q[i_1_1] : q[2 + i_1_1]);
            float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, ps_send_1, 4);
            q[i_1_1] = ps_keep_1 + _shfl_xor_sync_50;
        }
        #pragma unroll
        for (int i_2_1 = 0; i_2_1 < 1; i_2_1++) {
            int ps_upper_2 = lane & 2;
            float ps_keep_2 = ((ps_upper_2 != 0) ? q[1 + i_2_1] : q[i_2_1]);
            float ps_send_2 = ((ps_upper_2 != 0) ? q[i_2_1] : q[1 + i_2_1]);
            float _shfl_xor_sync_51 = __shfl_xor_sync(0xFFFFFFFF, ps_send_2, 2);
            q[i_2_1] = ps_keep_2 + _shfl_xor_sync_51;
        }
        float ps_own = q[0];
        float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, ps_own, 1);
        ps_own = ps_own + _shfl_xor_sync_52;
        float tx_word = ps_own;
        int tx_row = xs * 266;
        if ((lane & 1) == 0) {
            wtab[tx_row + warp * 19 + (lane >> 4) * 9 + (lane >> 1 & 7)] = tx_word;
        }
        float ps_own_0 = q[8];
        float _shfl_xor_sync_53 = __shfl_xor_sync(0xFFFFFFFF, ps_own_0, 8);
        ps_own_0 = ps_own_0 + _shfl_xor_sync_53;
        float _shfl_xor_sync_54 = __shfl_xor_sync(0xFFFFFFFF, ps_own_0, 4);
        ps_own_0 = ps_own_0 + _shfl_xor_sync_54;
        float _shfl_xor_sync_55 = __shfl_xor_sync(0xFFFFFFFF, ps_own_0, 2);
        ps_own_0 = ps_own_0 + _shfl_xor_sync_55;
        float _shfl_xor_sync_56 = __shfl_xor_sync(0xFFFFFFFF, ps_own_0, 1);
        ps_own_0 = ps_own_0 + _shfl_xor_sync_56;
        float tx_hi = ps_own_0;
        if ((lane & 15) == 0) {
            wtab[tx_row + warp * 19 + (lane >> 4) * 9 + 8] = tx_hi;
        }
        __syncthreads();
        alignas(8) float tr_w[14];
        #pragma unroll
        for (int wi = 0; wi < 14; wi++) {
            tr_w[wi] = wtab[tx_row + jl + wi * 19];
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
            tr_w_0[wi_1] = wtab[tx_row + 9 + jl + wi_1 * 19];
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
        float _fdiv_58 = __fdiv_rn(tk_ss, 7168.0f);
        float _sqrt_57;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_57) : "f"(_fdiv_58 + eps));
        float tk_r = __frcp_rn(_sqrt_57);
        float tk_s = tk_r * tk_d;
        float tk_m = ((act != 0) ? tk_s : -1e+30f);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            tk_m = max_noftz(tk_m, __shfl_xor_sync(0xFFFFFFFF, tk_m, offset));
        float _exp_59 = __nv_expf(tk_s - tk_m);
        float tk_e = ((act != 0) ? _exp_59 : 0.0f);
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
        pj[0] = 0.0f;
        if (0 < n) {
            float _shfl_sync_60 = __shfl_sync(0xFFFFFFFF, tk_p, 0);
            pj[0] = _shfl_sync_60;
        }
        pj[1] = 0.0f;
        if (1 < n) {
            float _shfl_sync_61 = __shfl_sync(0xFFFFFFFF, tk_p, 1);
            pj[1] = _shfl_sync_61;
        }
        pj[2] = 0.0f;
        if (2 < n) {
            float _shfl_sync_62 = __shfl_sync(0xFFFFFFFF, tk_p, 2);
            pj[2] = _shfl_sync_62;
        }
        pj[3] = 0.0f;
        if (3 < n) {
            float _shfl_sync_63 = __shfl_sync(0xFFFFFFFF, tk_p, 3);
            pj[3] = _shfl_sync_63;
        }
        pj[4] = 0.0f;
        if (4 < n) {
            float _shfl_sync_64 = __shfl_sync(0xFFFFFFFF, tk_p, 4);
            pj[4] = _shfl_sync_64;
        }
        pj[5] = 0.0f;
        if (5 < n) {
            float _shfl_sync_65 = __shfl_sync(0xFFFFFFFF, tk_p, 5);
            pj[5] = _shfl_sync_65;
        }
        pj[6] = 0.0f;
        if (6 < n) {
            float _shfl_sync_66 = __shfl_sync(0xFFFFFFFF, tk_p, 6);
            pj[6] = _shfl_sync_66;
        }
        pj[7] = 0.0f;
        if (7 < n) {
            float _shfl_sync_67 = __shfl_sync(0xFFFFFFFF, tk_p, 7);
            pj[7] = _shfl_sync_67;
        }
        pj[8] = 0.0f;
        if (8 < n) {
            float _shfl_sync_68 = __shfl_sync(0xFFFFFFFF, tk_p, 8);
            pj[8] = _shfl_sync_68;
        }
        float _tk_p = tk_p;
        alignas(8) float ho[16];
        alignas(8) float h_ss[4];
        h_ss[0] = 0.0f;
        h_ss[1] = 0.0f;
        #pragma unroll
        for (int i_3_1 = 0; i_3_1 < 8; i_3_1++) {
            ho[i_3_1] = 0.0f;
        }
        if (0 < n) {
            float2 tj_p2_0 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_0 = 0; m_0 < 4; m_0++) {
                float2 tj_o_0 = fma_f32x2_rn_noftz(tj_p2_0, cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_0])), make_float2(ho[2 * m_0], ho[2 * m_0 + 1]));
                ho[2 * m_0] = tj_o_0.x;
                ho[2 * m_0 + 1] = tj_o_0.y;
            }
        }
        if (1 < n) {
            float2 tj_p2_1 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_1_1 = 0; m_1_1 < 4; m_1_1++) {
                float2 tj_o_1 = fma_f32x2_rn_noftz(tj_p2_1, cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_1_1])), make_float2(ho[2 * m_1_1], ho[2 * m_1_1 + 1]));
                ho[2 * m_1_1] = tj_o_1.x;
                ho[2 * m_1_1 + 1] = tj_o_1.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_2 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_2_1 = 0; m_2_1 < 4; m_2_1++) {
                float2 tj_o_2 = fma_f32x2_rn_noftz(tj_p2_2, cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_2_1])), make_float2(ho[2 * m_2_1], ho[2 * m_2_1 + 1]));
                ho[2 * m_2_1] = tj_o_2.x;
                ho[2 * m_2_1 + 1] = tj_o_2.y;
            }
        }
        if (3 < n) {
            float2 tj_p2_3 = make_float2(pj[3], pj[3]);
            #pragma unroll
            for (int m_3_1 = 0; m_3_1 < 4; m_3_1++) {
                float2 tj_o_3 = fma_f32x2_rn_noftz(tj_p2_3, cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_3_1])), make_float2(ho[2 * m_3_1], ho[2 * m_3_1 + 1]));
                ho[2 * m_3_1] = tj_o_3.x;
                ho[2 * m_3_1 + 1] = tj_o_3.y;
            }
        }
        if (4 < n) {
            float2 tj_p2_4 = make_float2(pj[4], pj[4]);
            #pragma unroll
            for (int m_4_1 = 0; m_4_1 < 4; m_4_1++) {
                float2 tj_o_4 = fma_f32x2_rn_noftz(tj_p2_4, cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_4_1])), make_float2(ho[2 * m_4_1], ho[2 * m_4_1 + 1]));
                ho[2 * m_4_1] = tj_o_4.x;
                ho[2 * m_4_1 + 1] = tj_o_4.y;
            }
        }
        if (5 < n) {
            float2 tj_p2_5 = make_float2(pj[5], pj[5]);
            #pragma unroll
            for (int m_5_1 = 0; m_5_1 < 4; m_5_1++) {
                float2 tj_o_5 = fma_f32x2_rn_noftz(tj_p2_5, cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_5_1])), make_float2(ho[2 * m_5_1], ho[2 * m_5_1 + 1]));
                ho[2 * m_5_1] = tj_o_5.x;
                ho[2 * m_5_1 + 1] = tj_o_5.y;
            }
        }
        if (6 < n) {
            float2 tj_p2_6 = make_float2(pj[6], pj[6]);
            #pragma unroll
            for (int m_6_1 = 0; m_6_1 < 4; m_6_1++) {
                float2 tj_o_6 = fma_f32x2_rn_noftz(tj_p2_6, cake_bf16x2_to_f32x2(__as_bf16x2(vw[48 + m_6_1])), make_float2(ho[2 * m_6_1], ho[2 * m_6_1 + 1]));
                ho[2 * m_6_1] = tj_o_6.x;
                ho[2 * m_6_1 + 1] = tj_o_6.y;
            }
        }
        if (7 < n) {
            float2 tj_p2_7 = make_float2(pj[7], pj[7]);
            #pragma unroll
            for (int m_7_1 = 0; m_7_1 < 4; m_7_1++) {
                float2 tj_o_7 = fma_f32x2_rn_noftz(tj_p2_7, cake_bf16x2_to_f32x2(__as_bf16x2(vw[56 + m_7_1])), make_float2(ho[2 * m_7_1], ho[2 * m_7_1 + 1]));
                ho[2 * m_7_1] = tj_o_7.x;
                ho[2 * m_7_1 + 1] = tj_o_7.y;
            }
        }
        if (8 < n) {
            float2 tj_p2_8 = make_float2(pj[8], pj[8]);
            #pragma unroll
            for (int m_8_1 = 0; m_8_1 < 4; m_8_1++) {
                float2 tj_o_8 = fma_f32x2_rn_noftz(tj_p2_8, cake_bf16x2_to_f32x2(__as_bf16x2(vw[64 + m_8_1])), make_float2(ho[2 * m_8_1], ho[2 * m_8_1 + 1]));
                ho[2 * m_8_1] = tj_o_8.x;
                ho[2 * m_8_1 + 1] = tj_o_8.y;
            }
        }
        #pragma unroll
        for (int m_9_1 = 0; m_9_1 < 4; m_9_1++) {
            float2 hm_v_0 = make_float2(ho[2 * m_9_1], ho[2 * m_9_1 + 1]);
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
        if (0 < n) {
            float2 tj_p2_9 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_10_1 = 0; m_10_1 < 4; m_10_1++) {
                float2 tj_o_9 = fma_f32x2_rn_noftz(tj_p2_9, cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_10_1])), make_float2(ho[8 + 2 * m_10_1], ho[8 + 2 * m_10_1 + 1]));
                ho[8 + 2 * m_10_1] = tj_o_9.x;
                ho[8 + 2 * m_10_1 + 1] = tj_o_9.y;
            }
        }
        if (1 < n) {
            float2 tj_p2_10 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_11_1 = 0; m_11_1 < 4; m_11_1++) {
                float2 tj_o_10 = fma_f32x2_rn_noftz(tj_p2_10, cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_11_1])), make_float2(ho[8 + 2 * m_11_1], ho[8 + 2 * m_11_1 + 1]));
                ho[8 + 2 * m_11_1] = tj_o_10.x;
                ho[8 + 2 * m_11_1 + 1] = tj_o_10.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_11 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_12_1 = 0; m_12_1 < 4; m_12_1++) {
                float2 tj_o_11 = fma_f32x2_rn_noftz(tj_p2_11, cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_12_1])), make_float2(ho[8 + 2 * m_12_1], ho[8 + 2 * m_12_1 + 1]));
                ho[8 + 2 * m_12_1] = tj_o_11.x;
                ho[8 + 2 * m_12_1 + 1] = tj_o_11.y;
            }
        }
        if (3 < n) {
            float2 tj_p2_12 = make_float2(pj[3], pj[3]);
            #pragma unroll
            for (int m_13_1 = 0; m_13_1 < 4; m_13_1++) {
                float2 tj_o_12 = fma_f32x2_rn_noftz(tj_p2_12, cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_13_1])), make_float2(ho[8 + 2 * m_13_1], ho[8 + 2 * m_13_1 + 1]));
                ho[8 + 2 * m_13_1] = tj_o_12.x;
                ho[8 + 2 * m_13_1 + 1] = tj_o_12.y;
            }
        }
        if (4 < n) {
            float2 tj_p2_13 = make_float2(pj[4], pj[4]);
            #pragma unroll
            for (int m_14_1 = 0; m_14_1 < 4; m_14_1++) {
                float2 tj_o_13 = fma_f32x2_rn_noftz(tj_p2_13, cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_14_1])), make_float2(ho[8 + 2 * m_14_1], ho[8 + 2 * m_14_1 + 1]));
                ho[8 + 2 * m_14_1] = tj_o_13.x;
                ho[8 + 2 * m_14_1 + 1] = tj_o_13.y;
            }
        }
        if (5 < n) {
            float2 tj_p2_14 = make_float2(pj[5], pj[5]);
            #pragma unroll
            for (int m_15_1 = 0; m_15_1 < 4; m_15_1++) {
                float2 tj_o_14 = fma_f32x2_rn_noftz(tj_p2_14, cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_15_1])), make_float2(ho[8 + 2 * m_15_1], ho[8 + 2 * m_15_1 + 1]));
                ho[8 + 2 * m_15_1] = tj_o_14.x;
                ho[8 + 2 * m_15_1 + 1] = tj_o_14.y;
            }
        }
        if (6 < n) {
            float2 tj_p2_15 = make_float2(pj[6], pj[6]);
            #pragma unroll
            for (int m_16_1 = 0; m_16_1 < 4; m_16_1++) {
                float2 tj_o_15 = fma_f32x2_rn_noftz(tj_p2_15, cake_bf16x2_to_f32x2(__as_bf16x2(vw[52 + m_16_1])), make_float2(ho[8 + 2 * m_16_1], ho[8 + 2 * m_16_1 + 1]));
                ho[8 + 2 * m_16_1] = tj_o_15.x;
                ho[8 + 2 * m_16_1 + 1] = tj_o_15.y;
            }
        }
        if (7 < n) {
            float2 tj_p2_16 = make_float2(pj[7], pj[7]);
            #pragma unroll
            for (int m_17_1 = 0; m_17_1 < 4; m_17_1++) {
                float2 tj_o_16 = fma_f32x2_rn_noftz(tj_p2_16, cake_bf16x2_to_f32x2(__as_bf16x2(vw[60 + m_17_1])), make_float2(ho[8 + 2 * m_17_1], ho[8 + 2 * m_17_1 + 1]));
                ho[8 + 2 * m_17_1] = tj_o_16.x;
                ho[8 + 2 * m_17_1 + 1] = tj_o_16.y;
            }
        }
        if (8 < n) {
            float2 tj_p2_17 = make_float2(pj[8], pj[8]);
            #pragma unroll
            for (int m_18 = 0; m_18 < 4; m_18++) {
                float2 tj_o_17 = fma_f32x2_rn_noftz(tj_p2_17, cake_bf16x2_to_f32x2(__as_bf16x2(vw[68 + m_18])), make_float2(ho[8 + 2 * m_18], ho[8 + 2 * m_18 + 1]));
                ho[8 + 2 * m_18] = tj_o_17.x;
                ho[8 + 2 * m_18 + 1] = tj_o_17.y;
            }
        }
        #pragma unroll
        for (int m_19 = 0; m_19 < 4; m_19++) {
            float2 hm_v_1 = make_float2(ho[8 + 2 * m_19], ho[8 + 2 * m_19 + 1]);
            float2 hm_s_1 = fma_f32x2_rn_noftz(hm_v_1, hm_v_1, make_float2(h_ss[2], h_ss[3]));
            h_ss[2] = hm_s_1.x;
            h_ss[3] = hm_s_1.y;
        }
        float hs_tot;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(hs_tot) : "f"(h_ss[0]), "f"(h_ss[1]));
        float _add_70;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_70) : "f"(h_ss[2]), "f"(h_ss[3]));
        float _add_69;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_69) : "f"(hs_tot), "f"(_add_70));
        hs_tot = _add_69;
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
        float _fdiv_72 = __fdiv_rn(rn_tot, 7168.0f);
        float _sqrt_71;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_71) : "f"(_fdiv_72 + norm_eps));
        float rn_inv = __frcp_rn(_sqrt_71);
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
        for (int m_20 = 0; m_20 < 4; m_20++) {
            float2 nw_f2 = make_float2(nw_f[2 * m_20], nw_f[2 * m_20 + 1]);
            float2 _f32x2_mul_a_73 = mul_f32x2_noftz(make_float2(ho_sl_0[2 * m_20], ho_sl_0[2 * m_20 + 1]), rn_inv2);
            float2 sc_f2;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_73), "l"(*(const unsigned long long*)&nw_f2));
            so_y[2 * m_20] = sc_f2.x;
            so_y[2 * m_20 + 1] = sc_f2.y;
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
        for (int m_21 = 0; m_21 < 4; m_21++) {
            float2 nw_f2_1 = make_float2(nw_f_0[2 * m_21], nw_f_0[2 * m_21 + 1]);
            float2 _f32x2_mul_a_74 = mul_f32x2_noftz(make_float2(ho_sl_1[2 * m_21], ho_sl_1[2 * m_21 + 1]), rn_inv2);
            float2 sc_f2_1;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_74), "l"(*(const unsigned long long*)&nw_f2_1));
            so_y_0[2 * m_21] = sc_f2_1.x;
            so_y_0[2 * m_21 + 1] = sc_f2_1.y;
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
}

} // extern "C"
