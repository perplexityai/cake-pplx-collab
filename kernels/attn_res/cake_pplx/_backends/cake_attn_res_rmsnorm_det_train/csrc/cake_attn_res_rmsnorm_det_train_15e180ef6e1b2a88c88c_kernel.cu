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

__global__ __launch_bounds__(224, LAUNCH_MIN_BLOCKS) void
kernel_cake_attn_res_rmsnorm_det_train_15e180ef6e1b2a88c88c(__nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, __nv_bfloat16* __restrict__ res_out, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, float* __restrict__ r_norm, int T, int n, float eps, float norm_eps, int store_res)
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
    float* ntab = reinterpret_cast<float*>(smem_raw + 392);
    const int _ntab_addr = smem + 392;
    unsigned int* _nwm = reinterpret_cast<unsigned int*>(smem_raw + 448);
    const int nwm_addr = smem + 448;
    unsigned int* _stage = reinterpret_cast<unsigned int*>(smem_raw + 29120);
    const int stage_addr = smem + 29120;

    // === Task calls (declaration order) ===
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (2) ? (lane) : (2));
    int act = ((lane < n) ? 1 : 0);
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
    unsigned int my_nwm = nwm_addr + (unsigned int)(16 * tid);
    alignas(8) float nw_tmp_0[8];
    #pragma unroll
    for (int half_4 = 0; half_4 < 2; half_4++) {
        {
            unsigned _v4_4_0;
            unsigned _v4_4_1;
            unsigned _v4_4_2;
            unsigned _v4_4_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_4_0), "=r"(_v4_4_1), "=r"(_v4_4_2), "=r"(_v4_4_3) : "l"((const void*)(norm_w + (base + 4 * half_4) + (0))) : "memory");
            nw_tmp_0[4 * half_4 + 0] = __uint_as_float(_v4_4_0);
            nw_tmp_0[4 * half_4 + 1] = __uint_as_float(_v4_4_1);
            nw_tmp_0[4 * half_4 + 2] = __uint_as_float(_v4_4_2);
            nw_tmp_0[4 * half_4 + 3] = __uint_as_float(_v4_4_3);
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(my_nwm + (unsigned int)(3584 * half_4)), "f"(nw_tmp_0[4 * half_4]), "f"(nw_tmp_0[4 * half_4 + 1]), "f"(nw_tmp_0[4 * half_4 + 2]), "f"(nw_tmp_0[4 * half_4 + 3]) : "memory");
    }
    alignas(8) float nw_tmp_1[8];
    #pragma unroll
    for (int half_5 = 0; half_5 < 2; half_5++) {
        {
            unsigned _v4_5_0;
            unsigned _v4_5_1;
            unsigned _v4_5_2;
            unsigned _v4_5_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_5_0), "=r"(_v4_5_1), "=r"(_v4_5_2), "=r"(_v4_5_3) : "l"((const void*)(norm_w + (base + (1792 + 4 * half_5)) + (0))) : "memory");
            nw_tmp_1[4 * half_5 + 0] = __uint_as_float(_v4_5_0);
            nw_tmp_1[4 * half_5 + 1] = __uint_as_float(_v4_5_1);
            nw_tmp_1[4 * half_5 + 2] = __uint_as_float(_v4_5_2);
            nw_tmp_1[4 * half_5 + 3] = __uint_as_float(_v4_5_3);
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(my_nwm + (unsigned int)(3584 * (2 + half_5))), "f"(nw_tmp_1[4 * half_5]), "f"(nw_tmp_1[4 * half_5 + 1]), "f"(nw_tmp_1[4 * half_5 + 2]), "f"(nw_tmp_1[4 * half_5 + 3]) : "memory");
    }
    alignas(8) float nw_tmp_2[8];
    #pragma unroll
    for (int half_6 = 0; half_6 < 2; half_6++) {
        {
            unsigned _v4_6_0;
            unsigned _v4_6_1;
            unsigned _v4_6_2;
            unsigned _v4_6_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_6_0), "=r"(_v4_6_1), "=r"(_v4_6_2), "=r"(_v4_6_3) : "l"((const void*)(norm_w + (base + (3584 + 4 * half_6)) + (0))) : "memory");
            nw_tmp_2[4 * half_6 + 0] = __uint_as_float(_v4_6_0);
            nw_tmp_2[4 * half_6 + 1] = __uint_as_float(_v4_6_1);
            nw_tmp_2[4 * half_6 + 2] = __uint_as_float(_v4_6_2);
            nw_tmp_2[4 * half_6 + 3] = __uint_as_float(_v4_6_3);
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(my_nwm + (unsigned int)(3584 * (4 + half_6))), "f"(nw_tmp_2[4 * half_6]), "f"(nw_tmp_2[4 * half_6 + 1]), "f"(nw_tmp_2[4 * half_6 + 2]), "f"(nw_tmp_2[4 * half_6 + 3]) : "memory");
    }
    alignas(8) float nw_tmp_3[8];
    #pragma unroll
    for (int half_7 = 0; half_7 < 2; half_7++) {
        {
            unsigned _v4_7_0;
            unsigned _v4_7_1;
            unsigned _v4_7_2;
            unsigned _v4_7_3;
            asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(_v4_7_0), "=r"(_v4_7_1), "=r"(_v4_7_2), "=r"(_v4_7_3) : "l"((const void*)(norm_w + (base + (5376 + 4 * half_7)) + (0))) : "memory");
            nw_tmp_3[4 * half_7 + 0] = __uint_as_float(_v4_7_0);
            nw_tmp_3[4 * half_7 + 1] = __uint_as_float(_v4_7_1);
            nw_tmp_3[4 * half_7 + 2] = __uint_as_float(_v4_7_2);
            nw_tmp_3[4 * half_7 + 3] = __uint_as_float(_v4_7_3);
        }
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(my_nwm + (unsigned int)(3584 * (6 + half_7))), "f"(nw_tmp_3[4 * half_7]), "f"(nw_tmp_3[4 * half_7 + 1]), "f"(nw_tmp_3[4 * half_7 + 2]), "f"(nw_tmp_3[4 * half_7 + 3]) : "memory");
    }
    alignas(8) unsigned int vw[48];
    alignas(8) float pj[3];
    alignas(8) float part[8];
    int xs = 0;
    int nxs = 0;
    if (first < T) {
        if (0 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * tid)), "l"(v0 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (224 + tid))), "l"(v0 + ((long long)first * 7168ll + (long long)(base + 1792))));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (448 + tid))), "l"(v0 + ((long long)first * 7168ll + (long long)(base + 3584))));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (672 + tid))), "l"(v0 + ((long long)first * 7168ll + (long long)(base + 5376))));
        }
        if (1 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (896 + tid))), "l"(v1 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (1120 + tid))), "l"(v1 + ((long long)first * 7168ll + (long long)(base + 1792))));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (1344 + tid))), "l"(v1 + ((long long)first * 7168ll + (long long)(base + 3584))));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (1568 + tid))), "l"(v1 + ((long long)first * 7168ll + (long long)(base + 5376))));
        }
        if (2 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (1792 + tid))), "l"(v2 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (2016 + tid))), "l"(v2 + ((long long)first * 7168ll + (long long)(base + 1792))));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (2240 + tid))), "l"(v2 + ((long long)first * 7168ll + (long long)(base + 3584))));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (2464 + tid))), "l"(v2 + ((long long)first * 7168ll + (long long)(base + 5376))));
        }
        asm volatile("cp.async.commit_group;");
    }
    #pragma unroll 1
    for (int t = first; t < T; t += step) {
        asm volatile("cp.async.wait_group 0;");
        if (0 < n) {
            int ut_piece_0 = tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(0) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_0)));
            int ut_piece_1 = 224 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(4) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_1)));
            int ut_piece_2 = 448 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[8])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(8) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_2)));
            int ut_piece_3 = 672 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[12])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(12) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_3)));
        }
        if (1 < n) {
            int ut_piece_4 = 896 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[16])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(16) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_4)));
            int ut_piece_5 = 1120 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[20])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(20) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_5)));
            int ut_piece_6 = 1344 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[24])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(24) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_6)));
            int ut_piece_7 = 1568 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[28])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(28) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_7)));
        }
        if (2 < n) {
            int ut_piece_8 = 1792 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[32])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(32) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_8)));
            int ut_piece_9 = 2016 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[36])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(36) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_9)));
            int ut_piece_10 = 2240 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[40])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(40) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_10)));
            int ut_piece_11 = 2464 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[44])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(44) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_11)));
        }
        #pragma unroll
        for (int i = 6; i < 8; i++) {
            part[i] = 0.0f;
        }
        part[0] = 0.0f;
        part[3] = 0.0f;
        if (0 < n) {
            alignas(8) float vv_s_0[4];
            #pragma unroll
            for (int i_0 = 0; i_0 < 4; i_0++) {
                vv_s_0[i_0] = 0.0f;
            }
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                float2 sl_v = cake_bf16x2_to_f32x2(__as_bf16x2(vw[m]));
                float2 sl_s = fma_f32x2_rn_noftz(sl_v, sl_v, make_float2(vv_s_0[0], vv_s_0[1]));
                vv_s_0[0] = sl_s.x;
                vv_s_0[1] = sl_s.y;
                float2 sl_d = fma_f32x2_rn_noftz(make_float2(wf[2 * m], wf[2 * m + 1]), sl_v, make_float2(vv_s_0[2], vv_s_0[3]));
                vv_s_0[2] = sl_d.x;
                vv_s_0[3] = sl_d.y;
            }
            #pragma unroll
            for (int m_1 = 0; m_1 < 4; m_1++) {
                float2 sl_v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_1]));
                float2 sl_s_1 = fma_f32x2_rn_noftz(sl_v_1, sl_v_1, make_float2(vv_s_0[0], vv_s_0[1]));
                vv_s_0[0] = sl_s_1.x;
                vv_s_0[1] = sl_s_1.y;
                float2 sl_d_1 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_1], wf[8 + 2 * m_1 + 1]), sl_v_1, make_float2(vv_s_0[2], vv_s_0[3]));
                vv_s_0[2] = sl_d_1.x;
                vv_s_0[3] = sl_d_1.y;
            }
            #pragma unroll
            for (int m_2 = 0; m_2 < 4; m_2++) {
                float2 sl_v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_2]));
                float2 sl_s_2 = fma_f32x2_rn_noftz(sl_v_2, sl_v_2, make_float2(vv_s_0[0], vv_s_0[1]));
                vv_s_0[0] = sl_s_2.x;
                vv_s_0[1] = sl_s_2.y;
                float2 sl_d_2 = fma_f32x2_rn_noftz(make_float2(wf[16 + 2 * m_2], wf[16 + 2 * m_2 + 1]), sl_v_2, make_float2(vv_s_0[2], vv_s_0[3]));
                vv_s_0[2] = sl_d_2.x;
                vv_s_0[3] = sl_d_2.y;
            }
            #pragma unroll
            for (int m_3 = 0; m_3 < 4; m_3++) {
                float2 sl_v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_3]));
                float2 sl_s_3 = fma_f32x2_rn_noftz(sl_v_3, sl_v_3, make_float2(vv_s_0[0], vv_s_0[1]));
                vv_s_0[0] = sl_s_3.x;
                vv_s_0[1] = sl_s_3.y;
                float2 sl_d_3 = fma_f32x2_rn_noftz(make_float2(wf[24 + 2 * m_3], wf[24 + 2 * m_3 + 1]), sl_v_3, make_float2(vv_s_0[2], vv_s_0[3]));
                vv_s_0[2] = sl_d_3.x;
                vv_s_0[3] = sl_d_3.y;
            }
            float _add_8;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_8) : "f"(vv_s_0[0]), "f"(vv_s_0[1]));
            part[0] = _add_8;
            float _add_9;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_9) : "f"(vv_s_0[2]), "f"(vv_s_0[3]));
            part[3] = _add_9;
        }
        part[1] = 0.0f;
        part[4] = 0.0f;
        if (1 < n) {
            alignas(8) float vv_s_1[4];
            #pragma unroll
            for (int i_1 = 0; i_1 < 4; i_1++) {
                vv_s_1[i_1] = 0.0f;
            }
            #pragma unroll
            for (int m_4 = 0; m_4 < 4; m_4++) {
                float2 sl_v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_4]));
                float2 sl_s_4 = fma_f32x2_rn_noftz(sl_v_4, sl_v_4, make_float2(vv_s_1[0], vv_s_1[1]));
                vv_s_1[0] = sl_s_4.x;
                vv_s_1[1] = sl_s_4.y;
                float2 sl_d_4 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_4], wf[2 * m_4 + 1]), sl_v_4, make_float2(vv_s_1[2], vv_s_1[3]));
                vv_s_1[2] = sl_d_4.x;
                vv_s_1[3] = sl_d_4.y;
            }
            #pragma unroll
            for (int m_5 = 0; m_5 < 4; m_5++) {
                float2 sl_v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_5]));
                float2 sl_s_5 = fma_f32x2_rn_noftz(sl_v_5, sl_v_5, make_float2(vv_s_1[0], vv_s_1[1]));
                vv_s_1[0] = sl_s_5.x;
                vv_s_1[1] = sl_s_5.y;
                float2 sl_d_5 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_5], wf[8 + 2 * m_5 + 1]), sl_v_5, make_float2(vv_s_1[2], vv_s_1[3]));
                vv_s_1[2] = sl_d_5.x;
                vv_s_1[3] = sl_d_5.y;
            }
            #pragma unroll
            for (int m_6 = 0; m_6 < 4; m_6++) {
                float2 sl_v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_6]));
                float2 sl_s_6 = fma_f32x2_rn_noftz(sl_v_6, sl_v_6, make_float2(vv_s_1[0], vv_s_1[1]));
                vv_s_1[0] = sl_s_6.x;
                vv_s_1[1] = sl_s_6.y;
                float2 sl_d_6 = fma_f32x2_rn_noftz(make_float2(wf[16 + 2 * m_6], wf[16 + 2 * m_6 + 1]), sl_v_6, make_float2(vv_s_1[2], vv_s_1[3]));
                vv_s_1[2] = sl_d_6.x;
                vv_s_1[3] = sl_d_6.y;
            }
            #pragma unroll
            for (int m_7 = 0; m_7 < 4; m_7++) {
                float2 sl_v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_7]));
                float2 sl_s_7 = fma_f32x2_rn_noftz(sl_v_7, sl_v_7, make_float2(vv_s_1[0], vv_s_1[1]));
                vv_s_1[0] = sl_s_7.x;
                vv_s_1[1] = sl_s_7.y;
                float2 sl_d_7 = fma_f32x2_rn_noftz(make_float2(wf[24 + 2 * m_7], wf[24 + 2 * m_7 + 1]), sl_v_7, make_float2(vv_s_1[2], vv_s_1[3]));
                vv_s_1[2] = sl_d_7.x;
                vv_s_1[3] = sl_d_7.y;
            }
            float _add_10;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_10) : "f"(vv_s_1[0]), "f"(vv_s_1[1]));
            part[1] = _add_10;
            float _add_11;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_11) : "f"(vv_s_1[2]), "f"(vv_s_1[3]));
            part[4] = _add_11;
        }
        part[2] = 0.0f;
        part[5] = 0.0f;
        if (2 < n) {
            alignas(8) float vv_s_2[4];
            #pragma unroll
            for (int i_2 = 0; i_2 < 4; i_2++) {
                vv_s_2[i_2] = 0.0f;
            }
            #pragma unroll
            for (int m_8 = 0; m_8 < 4; m_8++) {
                float2 sl_v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_8]));
                float2 sl_s_8 = fma_f32x2_rn_noftz(sl_v_8, sl_v_8, make_float2(vv_s_2[0], vv_s_2[1]));
                vv_s_2[0] = sl_s_8.x;
                vv_s_2[1] = sl_s_8.y;
                float2 sl_d_8 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_8], wf[2 * m_8 + 1]), sl_v_8, make_float2(vv_s_2[2], vv_s_2[3]));
                vv_s_2[2] = sl_d_8.x;
                vv_s_2[3] = sl_d_8.y;
            }
            #pragma unroll
            for (int m_9 = 0; m_9 < 4; m_9++) {
                float2 sl_v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_9]));
                float2 sl_s_9 = fma_f32x2_rn_noftz(sl_v_9, sl_v_9, make_float2(vv_s_2[0], vv_s_2[1]));
                vv_s_2[0] = sl_s_9.x;
                vv_s_2[1] = sl_s_9.y;
                float2 sl_d_9 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_9], wf[8 + 2 * m_9 + 1]), sl_v_9, make_float2(vv_s_2[2], vv_s_2[3]));
                vv_s_2[2] = sl_d_9.x;
                vv_s_2[3] = sl_d_9.y;
            }
            #pragma unroll
            for (int m_10 = 0; m_10 < 4; m_10++) {
                float2 sl_v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_10]));
                float2 sl_s_10 = fma_f32x2_rn_noftz(sl_v_10, sl_v_10, make_float2(vv_s_2[0], vv_s_2[1]));
                vv_s_2[0] = sl_s_10.x;
                vv_s_2[1] = sl_s_10.y;
                float2 sl_d_10 = fma_f32x2_rn_noftz(make_float2(wf[16 + 2 * m_10], wf[16 + 2 * m_10 + 1]), sl_v_10, make_float2(vv_s_2[2], vv_s_2[3]));
                vv_s_2[2] = sl_d_10.x;
                vv_s_2[3] = sl_d_10.y;
            }
            #pragma unroll
            for (int m_11 = 0; m_11 < 4; m_11++) {
                float2 sl_v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_11]));
                float2 sl_s_11 = fma_f32x2_rn_noftz(sl_v_11, sl_v_11, make_float2(vv_s_2[0], vv_s_2[1]));
                vv_s_2[0] = sl_s_11.x;
                vv_s_2[1] = sl_s_11.y;
                float2 sl_d_11 = fma_f32x2_rn_noftz(make_float2(wf[24 + 2 * m_11], wf[24 + 2 * m_11 + 1]), sl_v_11, make_float2(vv_s_2[2], vv_s_2[3]));
                vv_s_2[2] = sl_d_11.x;
                vv_s_2[3] = sl_d_11.y;
            }
            float _add_12;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_12) : "f"(vv_s_2[0]), "f"(vv_s_2[1]));
            part[2] = _add_12;
            float _add_13;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_13) : "f"(vv_s_2[2]), "f"(vv_s_2[3]));
            part[5] = _add_13;
        }
        if (t + step < T) {
            if (0 < n) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * tid)), "l"(v0 + ((long long)(t + step) * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (224 + tid))), "l"(v0 + ((long long)(t + step) * 7168ll + (long long)(base + 1792))));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (448 + tid))), "l"(v0 + ((long long)(t + step) * 7168ll + (long long)(base + 3584))));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (672 + tid))), "l"(v0 + ((long long)(t + step) * 7168ll + (long long)(base + 5376))));
            }
            if (1 < n) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (896 + tid))), "l"(v1 + ((long long)(t + step) * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (1120 + tid))), "l"(v1 + ((long long)(t + step) * 7168ll + (long long)(base + 1792))));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (1344 + tid))), "l"(v1 + ((long long)(t + step) * 7168ll + (long long)(base + 3584))));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (1568 + tid))), "l"(v1 + ((long long)(t + step) * 7168ll + (long long)(base + 5376))));
            }
            if (2 < n) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (1792 + tid))), "l"(v2 + ((long long)(t + step) * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (2016 + tid))), "l"(v2 + ((long long)(t + step) * 7168ll + (long long)(base + 1792))));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (2240 + tid))), "l"(v2 + ((long long)(t + step) * 7168ll + (long long)(base + 3584))));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (2464 + tid))), "l"(v2 + ((long long)(t + step) * 7168ll + (long long)(base + 5376))));
            }
            asm volatile("cp.async.commit_group;");
        }
        #pragma unroll
        for (int i_3 = 0; i_3 < 4; i_3++) {
            int ws_upper_0 = lane & 16;
            float ws_keep_0 = ((ws_upper_0 != 0) ? part[4 + i_3] : part[i_3]);
            float ws_send_0 = ((ws_upper_0 != 0) ? part[i_3] : part[4 + i_3]);
            float _shfl_xor_sync_14 = __shfl_xor_sync(0xFFFFFFFF, ws_send_0, 16);
            part[i_3] = ws_keep_0 + _shfl_xor_sync_14;
        }
        #pragma unroll
        for (int i_4 = 0; i_4 < 2; i_4++) {
            int ws_upper_1 = lane & 8;
            float ws_keep_1 = ((ws_upper_1 != 0) ? part[2 + i_4] : part[i_4]);
            float ws_send_1 = ((ws_upper_1 != 0) ? part[i_4] : part[2 + i_4]);
            float _shfl_xor_sync_15 = __shfl_xor_sync(0xFFFFFFFF, ws_send_1, 8);
            part[i_4] = ws_keep_1 + _shfl_xor_sync_15;
        }
        #pragma unroll
        for (int i_5 = 0; i_5 < 1; i_5++) {
            int ws_upper_2 = lane & 4;
            float ws_keep_2 = ((ws_upper_2 != 0) ? part[1 + i_5] : part[i_5]);
            float ws_send_2 = ((ws_upper_2 != 0) ? part[i_5] : part[1 + i_5]);
            float _shfl_xor_sync_16 = __shfl_xor_sync(0xFFFFFFFF, ws_send_2, 4);
            part[i_5] = ws_keep_2 + _shfl_xor_sync_16;
        }
        float ws_own = part[0];
        float _shfl_xor_sync_17 = __shfl_xor_sync(0xFFFFFFFF, ws_own, 2);
        ws_own = ws_own + _shfl_xor_sync_17;
        float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, ws_own, 1);
        ws_own = ws_own + _shfl_xor_sync_18;
        float f_word = ws_own;
        int f_row = xs * 49;
        if ((lane & 3) == 0) {
            if (lane >> 2 < 6) {
                wtab[f_row + warp * 7 + (lane >> 2)] = f_word;
            }
        }
        __syncthreads();
        alignas(8) float tr_w[7];
        #pragma unroll
        for (int wi = 0; wi < 7; wi++) {
            tr_w[wi] = wtab[f_row + jl + wi * 7];
        }
        tr_w[0] = tr_w[0] + tr_w[1];
        tr_w[2] = tr_w[2] + tr_w[3];
        tr_w[4] = tr_w[4] + tr_w[5];
        tr_w[0] = tr_w[0] + tr_w[2];
        tr_w[4] = tr_w[4] + tr_w[6];
        tr_w[0] = tr_w[0] + tr_w[4];
        float f_ss = tr_w[0];
        alignas(8) float tr_w_0[7];
        #pragma unroll
        for (int wi_1 = 0; wi_1 < 7; wi_1++) {
            tr_w_0[wi_1] = wtab[f_row + 3 + jl + wi_1 * 7];
        }
        tr_w_0[0] = tr_w_0[0] + tr_w_0[1];
        tr_w_0[2] = tr_w_0[2] + tr_w_0[3];
        tr_w_0[4] = tr_w_0[4] + tr_w_0[5];
        tr_w_0[0] = tr_w_0[0] + tr_w_0[2];
        tr_w_0[4] = tr_w_0[4] + tr_w_0[6];
        tr_w_0[0] = tr_w_0[0] + tr_w_0[4];
        float f_d = tr_w_0[0];
        xs = 1 - xs;
        float _fdiv_20 = __fdiv_rn(f_ss, 7168.0f);
        float _sqrt_19;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_19) : "f"(_fdiv_20 + eps));
        float tk_r = __frcp_rn(_sqrt_19);
        float tk_s = tk_r * f_d;
        float tk_m = ((act != 0) ? tk_s : -1e+30f);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            tk_m = max_noftz(tk_m, __shfl_xor_sync(0xFFFFFFFF, tk_m, offset));
        float _exp_21 = __nv_expf(tk_s - tk_m);
        float tk_e = ((act != 0) ? _exp_21 : 0.0f);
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
                d[tk_at] = f_d;
            }
        }
        pj[0] = 0.0f;
        if (0 < n) {
            float _shfl_sync_22 = __shfl_sync(0xFFFFFFFF, tk_p, 0);
            pj[0] = _shfl_sync_22;
        }
        pj[1] = 0.0f;
        if (1 < n) {
            float _shfl_sync_23 = __shfl_sync(0xFFFFFFFF, tk_p, 1);
            pj[1] = _shfl_sync_23;
        }
        pj[2] = 0.0f;
        if (2 < n) {
            float _shfl_sync_24 = __shfl_sync(0xFFFFFFFF, tk_p, 2);
            pj[2] = _shfl_sync_24;
        }
        float _tk_p = tk_p;
        alignas(8) float ho[32];
        alignas(8) float h_ss[8];
        h_ss[0] = 0.0f;
        h_ss[1] = 0.0f;
        #pragma unroll
        for (int i_6 = 0; i_6 < 8; i_6++) {
            ho[i_6] = 0.0f;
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
                float2 tj_o_1 = fma_f32x2_rn_noftz(tj_p2_1, cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_1_1])), make_float2(ho[2 * m_1_1], ho[2 * m_1_1 + 1]));
                ho[2 * m_1_1] = tj_o_1.x;
                ho[2 * m_1_1 + 1] = tj_o_1.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_2 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_2_1 = 0; m_2_1 < 4; m_2_1++) {
                float2 tj_o_2 = fma_f32x2_rn_noftz(tj_p2_2, cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_2_1])), make_float2(ho[2 * m_2_1], ho[2 * m_2_1 + 1]));
                ho[2 * m_2_1] = tj_o_2.x;
                ho[2 * m_2_1 + 1] = tj_o_2.y;
            }
        }
        #pragma unroll
        for (int m_3_1 = 0; m_3_1 < 4; m_3_1++) {
            float2 hm_v_0 = make_float2(ho[2 * m_3_1], ho[2 * m_3_1 + 1]);
            float2 hm_s_0 = fma_f32x2_rn_noftz(hm_v_0, hm_v_0, make_float2(h_ss[0], h_ss[1]));
            h_ss[0] = hm_s_0.x;
            h_ss[1] = hm_s_0.y;
        }
        h_ss[2] = 0.0f;
        h_ss[3] = 0.0f;
        #pragma unroll
        for (int i_7 = 0; i_7 < 8; i_7++) {
            ho[8 + i_7] = 0.0f;
        }
        if (0 < n) {
            float2 tj_p2_3 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_4_1 = 0; m_4_1 < 4; m_4_1++) {
                float2 tj_o_3 = fma_f32x2_rn_noftz(tj_p2_3, cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_4_1])), make_float2(ho[8 + 2 * m_4_1], ho[8 + 2 * m_4_1 + 1]));
                ho[8 + 2 * m_4_1] = tj_o_3.x;
                ho[8 + 2 * m_4_1 + 1] = tj_o_3.y;
            }
        }
        if (1 < n) {
            float2 tj_p2_4 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_5_1 = 0; m_5_1 < 4; m_5_1++) {
                float2 tj_o_4 = fma_f32x2_rn_noftz(tj_p2_4, cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_5_1])), make_float2(ho[8 + 2 * m_5_1], ho[8 + 2 * m_5_1 + 1]));
                ho[8 + 2 * m_5_1] = tj_o_4.x;
                ho[8 + 2 * m_5_1 + 1] = tj_o_4.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_5 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_6_1 = 0; m_6_1 < 4; m_6_1++) {
                float2 tj_o_5 = fma_f32x2_rn_noftz(tj_p2_5, cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_6_1])), make_float2(ho[8 + 2 * m_6_1], ho[8 + 2 * m_6_1 + 1]));
                ho[8 + 2 * m_6_1] = tj_o_5.x;
                ho[8 + 2 * m_6_1 + 1] = tj_o_5.y;
            }
        }
        #pragma unroll
        for (int m_7_1 = 0; m_7_1 < 4; m_7_1++) {
            float2 hm_v_1 = make_float2(ho[8 + 2 * m_7_1], ho[8 + 2 * m_7_1 + 1]);
            float2 hm_s_1 = fma_f32x2_rn_noftz(hm_v_1, hm_v_1, make_float2(h_ss[2], h_ss[3]));
            h_ss[2] = hm_s_1.x;
            h_ss[3] = hm_s_1.y;
        }
        h_ss[4] = 0.0f;
        h_ss[5] = 0.0f;
        #pragma unroll
        for (int i_8 = 0; i_8 < 8; i_8++) {
            ho[16 + i_8] = 0.0f;
        }
        if (0 < n) {
            float2 tj_p2_6 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_8_1 = 0; m_8_1 < 4; m_8_1++) {
                float2 tj_o_6 = fma_f32x2_rn_noftz(tj_p2_6, cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_8_1])), make_float2(ho[16 + 2 * m_8_1], ho[16 + 2 * m_8_1 + 1]));
                ho[16 + 2 * m_8_1] = tj_o_6.x;
                ho[16 + 2 * m_8_1 + 1] = tj_o_6.y;
            }
        }
        if (1 < n) {
            float2 tj_p2_7 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_9_1 = 0; m_9_1 < 4; m_9_1++) {
                float2 tj_o_7 = fma_f32x2_rn_noftz(tj_p2_7, cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_9_1])), make_float2(ho[16 + 2 * m_9_1], ho[16 + 2 * m_9_1 + 1]));
                ho[16 + 2 * m_9_1] = tj_o_7.x;
                ho[16 + 2 * m_9_1 + 1] = tj_o_7.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_8 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_10_1 = 0; m_10_1 < 4; m_10_1++) {
                float2 tj_o_8 = fma_f32x2_rn_noftz(tj_p2_8, cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_10_1])), make_float2(ho[16 + 2 * m_10_1], ho[16 + 2 * m_10_1 + 1]));
                ho[16 + 2 * m_10_1] = tj_o_8.x;
                ho[16 + 2 * m_10_1 + 1] = tj_o_8.y;
            }
        }
        #pragma unroll
        for (int m_11_1 = 0; m_11_1 < 4; m_11_1++) {
            float2 hm_v_2 = make_float2(ho[16 + 2 * m_11_1], ho[16 + 2 * m_11_1 + 1]);
            float2 hm_s_2 = fma_f32x2_rn_noftz(hm_v_2, hm_v_2, make_float2(h_ss[4], h_ss[5]));
            h_ss[4] = hm_s_2.x;
            h_ss[5] = hm_s_2.y;
        }
        h_ss[6] = 0.0f;
        h_ss[7] = 0.0f;
        #pragma unroll
        for (int i_9 = 0; i_9 < 8; i_9++) {
            ho[24 + i_9] = 0.0f;
        }
        if (0 < n) {
            float2 tj_p2_9 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 tj_o_9 = fma_f32x2_rn_noftz(tj_p2_9, cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_12])), make_float2(ho[24 + 2 * m_12], ho[24 + 2 * m_12 + 1]));
                ho[24 + 2 * m_12] = tj_o_9.x;
                ho[24 + 2 * m_12 + 1] = tj_o_9.y;
            }
        }
        if (1 < n) {
            float2 tj_p2_10 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float2 tj_o_10 = fma_f32x2_rn_noftz(tj_p2_10, cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_13])), make_float2(ho[24 + 2 * m_13], ho[24 + 2 * m_13 + 1]));
                ho[24 + 2 * m_13] = tj_o_10.x;
                ho[24 + 2 * m_13 + 1] = tj_o_10.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_11 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 tj_o_11 = fma_f32x2_rn_noftz(tj_p2_11, cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_14])), make_float2(ho[24 + 2 * m_14], ho[24 + 2 * m_14 + 1]));
                ho[24 + 2 * m_14] = tj_o_11.x;
                ho[24 + 2 * m_14 + 1] = tj_o_11.y;
            }
        }
        #pragma unroll
        for (int m_15 = 0; m_15 < 4; m_15++) {
            float2 hm_v_3 = make_float2(ho[24 + 2 * m_15], ho[24 + 2 * m_15 + 1]);
            float2 hm_s_3 = fma_f32x2_rn_noftz(hm_v_3, hm_v_3, make_float2(h_ss[6], h_ss[7]));
            h_ss[6] = hm_s_3.x;
            h_ss[7] = hm_s_3.y;
        }
        float hs_tot;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(hs_tot) : "f"(h_ss[0]), "f"(h_ss[1]));
        float _add_26;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_26) : "f"(h_ss[2]), "f"(h_ss[3]));
        float _add_25;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_25) : "f"(hs_tot), "f"(_add_26));
        hs_tot = _add_25;
        float _add_28;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_28) : "f"(h_ss[4]), "f"(h_ss[5]));
        float _add_27;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_27) : "f"(hs_tot), "f"(_add_28));
        hs_tot = _add_27;
        float _add_30;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_30) : "f"(h_ss[6]), "f"(h_ss[7]));
        float _add_29;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_29) : "f"(hs_tot), "f"(_add_30));
        hs_tot = _add_29;
        float rn_wsum = hs_tot;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            rn_wsum += __shfl_xor_sync(0xFFFFFFFF, rn_wsum, offset);
        int rn_base = nxs * 7;
        if (lane == 0) {
            ntab[rn_base + warp] = rn_wsum;
        }
        __syncthreads();
        alignas(8) float tr_w_1[7];
        #pragma unroll
        for (int wi_2 = 0; wi_2 < 7; wi_2++) {
            tr_w_1[wi_2] = ntab[rn_base + wi_2];
        }
        tr_w_1[0] = tr_w_1[0] + tr_w_1[1];
        tr_w_1[2] = tr_w_1[2] + tr_w_1[3];
        tr_w_1[4] = tr_w_1[4] + tr_w_1[5];
        tr_w_1[0] = tr_w_1[0] + tr_w_1[2];
        tr_w_1[4] = tr_w_1[4] + tr_w_1[6];
        tr_w_1[0] = tr_w_1[0] + tr_w_1[4];
        float rn_tot = tr_w_1[0];
        nxs = 1 - nxs;
        float _fdiv_32 = __fdiv_rn(rn_tot, 7168.0f);
        float _sqrt_31;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_31) : "f"(_fdiv_32 + norm_eps));
        float rn_inv = __frcp_rn(_sqrt_31);
        if (warp == 0) {
            if (lane == 0) {
                r_norm[(long long)t] = rn_inv;
            }
        }
        float2 rn_inv2 = make_float2(rn_inv, rn_inv);
        alignas(8) float ho_sl_0[8];
        #pragma unroll
        for (int i_10 = 0; i_10 < 8; i_10++) {
            ho_sl_0[i_10] = ho[i_10];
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
                : "r"(my_nwm + (unsigned int)(3584 * half)));
        }
        #pragma unroll
        for (int m_16 = 0; m_16 < 4; m_16++) {
            float2 nw_f2 = make_float2(nw_f[2 * m_16], nw_f[2 * m_16 + 1]);
            float2 _f32x2_mul_a_33 = mul_f32x2_noftz(make_float2(ho_sl_0[2 * m_16], ho_sl_0[2 * m_16 + 1]), rn_inv2);
            float2 sc_f2;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_33), "l"(*(const unsigned long long*)&nw_f2));
            so_y[2 * m_16] = sc_f2.x;
            so_y[2 * m_16 + 1] = sc_f2.y;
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
        for (int i_11 = 0; i_11 < 8; i_11++) {
            ho_sl_1[i_11] = ho[8 + i_11];
        }
        if (store_res != 0) {
            alignas(8) unsigned int ss_pk_0[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ho_sl_1[_lp*2 + 0], ho_sl_1[_lp*2+1 + 0]));
                ss_pk_0[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(res_out + ((long long)t * 7168ll + (long long)(base + 1792)))[0] = reinterpret_cast<int4*>(ss_pk_0)[0];
        }
        alignas(8) float so_y_0[8];
        alignas(8) float nw_f_0[8];
        #pragma unroll
        for (int half_8 = 0; half_8 < 2; half_8++) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[4 * half_8])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[(4 * half_8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[(4 * half_8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_0[(4 * half_8) + 3]))
                : "r"(my_nwm + (unsigned int)(3584 * (2 + half_8))));
        }
        #pragma unroll
        for (int m_17 = 0; m_17 < 4; m_17++) {
            float2 nw_f2_1 = make_float2(nw_f_0[2 * m_17], nw_f_0[2 * m_17 + 1]);
            float2 _f32x2_mul_a_34 = mul_f32x2_noftz(make_float2(ho_sl_1[2 * m_17], ho_sl_1[2 * m_17 + 1]), rn_inv2);
            float2 sc_f2_1;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_34), "l"(*(const unsigned long long*)&nw_f2_1));
            so_y_0[2 * m_17] = sc_f2_1.x;
            so_y_0[2 * m_17 + 1] = sc_f2_1.y;
        }
        alignas(8) unsigned int ss_pk_1_1[4];
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(so_y_0[_lp*2 + 0], so_y_0[_lp*2+1 + 0]));
            ss_pk_1_1[_lp] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(out + ((long long)t * 7168ll + (long long)(base + 1792)))[0] = reinterpret_cast<int4*>(ss_pk_1_1)[0];
        alignas(8) float ho_sl_2[8];
        #pragma unroll
        for (int i_12 = 0; i_12 < 8; i_12++) {
            ho_sl_2[i_12] = ho[16 + i_12];
        }
        if (store_res != 0) {
            alignas(8) unsigned int ss_pk_2[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ho_sl_2[_lp*2 + 0], ho_sl_2[_lp*2+1 + 0]));
                ss_pk_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(res_out + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_pk_2)[0];
        }
        alignas(8) float so_y_1[8];
        alignas(8) float nw_f_1[8];
        #pragma unroll
        for (int half_9 = 0; half_9 < 2; half_9++) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[4 * half_9])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[(4 * half_9) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[(4 * half_9) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_1[(4 * half_9) + 3]))
                : "r"(my_nwm + (unsigned int)(3584 * (4 + half_9))));
        }
        #pragma unroll
        for (int m_18 = 0; m_18 < 4; m_18++) {
            float2 nw_f2_2 = make_float2(nw_f_1[2 * m_18], nw_f_1[2 * m_18 + 1]);
            float2 _f32x2_mul_a_35 = mul_f32x2_noftz(make_float2(ho_sl_2[2 * m_18], ho_sl_2[2 * m_18 + 1]), rn_inv2);
            float2 sc_f2_2;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_35), "l"(*(const unsigned long long*)&nw_f2_2));
            so_y_1[2 * m_18] = sc_f2_2.x;
            so_y_1[2 * m_18 + 1] = sc_f2_2.y;
        }
        alignas(8) unsigned int ss_pk_3[4];
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(so_y_1[_lp*2 + 0], so_y_1[_lp*2+1 + 0]));
            ss_pk_3[_lp] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(out + ((long long)t * 7168ll + (long long)(base + 3584)))[0] = reinterpret_cast<int4*>(ss_pk_3)[0];
        alignas(8) float ho_sl_3[8];
        #pragma unroll
        for (int i_13 = 0; i_13 < 8; i_13++) {
            ho_sl_3[i_13] = ho[24 + i_13];
        }
        if (store_res != 0) {
            alignas(8) unsigned int ss_pk_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ho_sl_3[_lp*2 + 0], ho_sl_3[_lp*2+1 + 0]));
                ss_pk_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(res_out + ((long long)t * 7168ll + (long long)(base + 5376)))[0] = reinterpret_cast<int4*>(ss_pk_4)[0];
        }
        alignas(8) float so_y_2[8];
        alignas(8) float nw_f_2[8];
        #pragma unroll
        for (int half_10 = 0; half_10 < 2; half_10++) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&nw_f_2[4 * half_10])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_2[(4 * half_10) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_2[(4 * half_10) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&nw_f_2[(4 * half_10) + 3]))
                : "r"(my_nwm + (unsigned int)(3584 * (6 + half_10))));
        }
        #pragma unroll
        for (int m_19 = 0; m_19 < 4; m_19++) {
            float2 nw_f2_3 = make_float2(nw_f_2[2 * m_19], nw_f_2[2 * m_19 + 1]);
            float2 _f32x2_mul_a_36 = mul_f32x2_noftz(make_float2(ho_sl_3[2 * m_19], ho_sl_3[2 * m_19 + 1]), rn_inv2);
            float2 sc_f2_3;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_36), "l"(*(const unsigned long long*)&nw_f2_3));
            so_y_2[2 * m_19] = sc_f2_3.x;
            so_y_2[2 * m_19 + 1] = sc_f2_3.y;
        }
        alignas(8) unsigned int ss_pk_5[4];
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(so_y_2[_lp*2 + 0], so_y_2[_lp*2+1 + 0]));
            ss_pk_5[_lp] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(out + ((long long)t * 7168ll + (long long)(base + 5376)))[0] = reinterpret_cast<int4*>(ss_pk_5)[0];
    }
}

} // extern "C"
