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
kernel_cake_attn_res_rmsnorm_det_train_ef356ebf5d4147faecae(__nv_bfloat16* __restrict__ v0, __nv_bfloat16* __restrict__ v1, __nv_bfloat16* __restrict__ v2, __nv_bfloat16* __restrict__ v3, __nv_bfloat16* __restrict__ v4, __nv_bfloat16* __restrict__ v5, __nv_bfloat16* __restrict__ v6, __nv_bfloat16* __restrict__ v7, __nv_bfloat16* __restrict__ v8, float* __restrict__ w, float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, __nv_bfloat16* __restrict__ res_out, float* __restrict__ p, float* __restrict__ r, float* __restrict__ d, float* __restrict__ r_norm, int T, int n, float eps, float norm_eps, int store_res)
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
    float* ntab = reinterpret_cast<float*>(smem_raw + 840);
    const int _ntab_addr = smem + 840;
    unsigned int* _nwm = reinterpret_cast<unsigned int*>(smem_raw + 896);
    const int nwm_addr = smem + 896;
    unsigned int* _stage = reinterpret_cast<unsigned int*>(smem_raw + 29568);
    const int stage_addr = smem + 29568;

    // === Task calls (declaration order) ===
    int first = bid;
    int step = num_bids;
    int base = tid * 8;
    int jl = ((lane) < (3) ? (lane) : (3));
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
    alignas(8) unsigned int vw[64];
    alignas(8) float pj[4];
    alignas(8) float part[16];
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
        if (3 < n) {
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (2688 + tid))), "l"(v3 + ((long long)first * 7168ll + (long long)base)));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (2912 + tid))), "l"(v3 + ((long long)first * 7168ll + (long long)(base + 1792))));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (3136 + tid))), "l"(v3 + ((long long)first * 7168ll + (long long)(base + 3584))));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(stage_addr + (unsigned int)(16 * (3360 + tid))), "l"(v3 + ((long long)first * 7168ll + (long long)(base + 5376))));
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
        if (3 < n) {
            int ut_piece_12 = 2688 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[48])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(48) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(48) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(48) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_12)));
            int ut_piece_13 = 2912 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[52])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(52) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(52) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(52) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_13)));
            int ut_piece_14 = 3136 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[56])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(56) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(56) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(56) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_14)));
            int ut_piece_15 = 3360 + tid;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vw[60])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(60) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(60) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vw[(60) + 3]))
                : "r"(stage_addr + (unsigned int)(16 * ut_piece_15)));
        }
        #pragma unroll
        for (int i = 14; i < 16; i++) {
            part[i] = 0.0f;
        }
        part[0] = 0.0f;
        part[4] = 0.0f;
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
            part[4] = _add_9;
        }
        part[1] = 0.0f;
        part[5] = 0.0f;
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
            part[5] = _add_11;
        }
        part[2] = 0.0f;
        part[6] = 0.0f;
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
            part[6] = _add_13;
        }
        part[3] = 0.0f;
        part[7] = 0.0f;
        if (3 < n) {
            alignas(8) float vv_s_3[4];
            #pragma unroll
            for (int i_3 = 0; i_3 < 4; i_3++) {
                vv_s_3[i_3] = 0.0f;
            }
            #pragma unroll
            for (int m_12 = 0; m_12 < 4; m_12++) {
                float2 sl_v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[48 + m_12]));
                float2 sl_s_12 = fma_f32x2_rn_noftz(sl_v_12, sl_v_12, make_float2(vv_s_3[0], vv_s_3[1]));
                vv_s_3[0] = sl_s_12.x;
                vv_s_3[1] = sl_s_12.y;
                float2 sl_d_12 = fma_f32x2_rn_noftz(make_float2(wf[2 * m_12], wf[2 * m_12 + 1]), sl_v_12, make_float2(vv_s_3[2], vv_s_3[3]));
                vv_s_3[2] = sl_d_12.x;
                vv_s_3[3] = sl_d_12.y;
            }
            #pragma unroll
            for (int m_13 = 0; m_13 < 4; m_13++) {
                float2 sl_v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[52 + m_13]));
                float2 sl_s_13 = fma_f32x2_rn_noftz(sl_v_13, sl_v_13, make_float2(vv_s_3[0], vv_s_3[1]));
                vv_s_3[0] = sl_s_13.x;
                vv_s_3[1] = sl_s_13.y;
                float2 sl_d_13 = fma_f32x2_rn_noftz(make_float2(wf[8 + 2 * m_13], wf[8 + 2 * m_13 + 1]), sl_v_13, make_float2(vv_s_3[2], vv_s_3[3]));
                vv_s_3[2] = sl_d_13.x;
                vv_s_3[3] = sl_d_13.y;
            }
            #pragma unroll
            for (int m_14 = 0; m_14 < 4; m_14++) {
                float2 sl_v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[56 + m_14]));
                float2 sl_s_14 = fma_f32x2_rn_noftz(sl_v_14, sl_v_14, make_float2(vv_s_3[0], vv_s_3[1]));
                vv_s_3[0] = sl_s_14.x;
                vv_s_3[1] = sl_s_14.y;
                float2 sl_d_14 = fma_f32x2_rn_noftz(make_float2(wf[16 + 2 * m_14], wf[16 + 2 * m_14 + 1]), sl_v_14, make_float2(vv_s_3[2], vv_s_3[3]));
                vv_s_3[2] = sl_d_14.x;
                vv_s_3[3] = sl_d_14.y;
            }
            #pragma unroll
            for (int m_15 = 0; m_15 < 4; m_15++) {
                float2 sl_v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(vw[60 + m_15]));
                float2 sl_s_15 = fma_f32x2_rn_noftz(sl_v_15, sl_v_15, make_float2(vv_s_3[0], vv_s_3[1]));
                vv_s_3[0] = sl_s_15.x;
                vv_s_3[1] = sl_s_15.y;
                float2 sl_d_15 = fma_f32x2_rn_noftz(make_float2(wf[24 + 2 * m_15], wf[24 + 2 * m_15 + 1]), sl_v_15, make_float2(vv_s_3[2], vv_s_3[3]));
                vv_s_3[2] = sl_d_15.x;
                vv_s_3[3] = sl_d_15.y;
            }
            float _add_14;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_14) : "f"(vv_s_3[0]), "f"(vv_s_3[1]));
            part[3] = _add_14;
            float _add_15;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_15) : "f"(vv_s_3[2]), "f"(vv_s_3[3]));
            part[7] = _add_15;
        }
        part[8] = 0.0f;
        if (1 < n) {
            float g_acc_0 = 0.0f;
            #pragma unroll
            for (int m_0 = 0; m_0 < 4; m_0++) {
                float _dot_16;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_16) : "r"(vw[m_0]), "r"(vw[16 + m_0]), "f"(g_acc_0));
                g_acc_0 = _dot_16;
            }
            #pragma unroll
            for (int m_1_1 = 0; m_1_1 < 4; m_1_1++) {
                float _dot_17;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_17) : "r"(vw[4 + m_1_1]), "r"(vw[20 + m_1_1]), "f"(g_acc_0));
                g_acc_0 = _dot_17;
            }
            #pragma unroll
            for (int m_2_1 = 0; m_2_1 < 4; m_2_1++) {
                float _dot_18;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_18) : "r"(vw[8 + m_2_1]), "r"(vw[24 + m_2_1]), "f"(g_acc_0));
                g_acc_0 = _dot_18;
            }
            #pragma unroll
            for (int m_3_1 = 0; m_3_1 < 4; m_3_1++) {
                float _dot_19;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_19) : "r"(vw[12 + m_3_1]), "r"(vw[28 + m_3_1]), "f"(g_acc_0));
                g_acc_0 = _dot_19;
            }
            part[8] = g_acc_0;
        }
        part[9] = 0.0f;
        if (2 < n) {
            float g_acc_1 = 0.0f;
            #pragma unroll
            for (int m_4_1 = 0; m_4_1 < 4; m_4_1++) {
                float _dot_20;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_20) : "r"(vw[m_4_1]), "r"(vw[32 + m_4_1]), "f"(g_acc_1));
                g_acc_1 = _dot_20;
            }
            #pragma unroll
            for (int m_5_1 = 0; m_5_1 < 4; m_5_1++) {
                float _dot_21;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_21) : "r"(vw[4 + m_5_1]), "r"(vw[36 + m_5_1]), "f"(g_acc_1));
                g_acc_1 = _dot_21;
            }
            #pragma unroll
            for (int m_6_1 = 0; m_6_1 < 4; m_6_1++) {
                float _dot_22;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_22) : "r"(vw[8 + m_6_1]), "r"(vw[40 + m_6_1]), "f"(g_acc_1));
                g_acc_1 = _dot_22;
            }
            #pragma unroll
            for (int m_7_1 = 0; m_7_1 < 4; m_7_1++) {
                float _dot_23;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_23) : "r"(vw[12 + m_7_1]), "r"(vw[44 + m_7_1]), "f"(g_acc_1));
                g_acc_1 = _dot_23;
            }
            part[9] = g_acc_1;
        }
        part[10] = 0.0f;
        if (3 < n) {
            float g_acc_2 = 0.0f;
            #pragma unroll
            for (int m_8_1 = 0; m_8_1 < 4; m_8_1++) {
                float _dot_24;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_24) : "r"(vw[m_8_1]), "r"(vw[48 + m_8_1]), "f"(g_acc_2));
                g_acc_2 = _dot_24;
            }
            #pragma unroll
            for (int m_9_1 = 0; m_9_1 < 4; m_9_1++) {
                float _dot_25;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_25) : "r"(vw[4 + m_9_1]), "r"(vw[52 + m_9_1]), "f"(g_acc_2));
                g_acc_2 = _dot_25;
            }
            #pragma unroll
            for (int m_10_1 = 0; m_10_1 < 4; m_10_1++) {
                float _dot_26;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_26) : "r"(vw[8 + m_10_1]), "r"(vw[56 + m_10_1]), "f"(g_acc_2));
                g_acc_2 = _dot_26;
            }
            #pragma unroll
            for (int m_11_1 = 0; m_11_1 < 4; m_11_1++) {
                float _dot_27;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_27) : "r"(vw[12 + m_11_1]), "r"(vw[60 + m_11_1]), "f"(g_acc_2));
                g_acc_2 = _dot_27;
            }
            part[10] = g_acc_2;
        }
        part[11] = 0.0f;
        if (2 < n) {
            float g_acc_3 = 0.0f;
            #pragma unroll
            for (int m_12_1 = 0; m_12_1 < 4; m_12_1++) {
                float _dot_28;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_28) : "r"(vw[16 + m_12_1]), "r"(vw[32 + m_12_1]), "f"(g_acc_3));
                g_acc_3 = _dot_28;
            }
            #pragma unroll
            for (int m_13_1 = 0; m_13_1 < 4; m_13_1++) {
                float _dot_29;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_29) : "r"(vw[20 + m_13_1]), "r"(vw[36 + m_13_1]), "f"(g_acc_3));
                g_acc_3 = _dot_29;
            }
            #pragma unroll
            for (int m_14_1 = 0; m_14_1 < 4; m_14_1++) {
                float _dot_30;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_30) : "r"(vw[24 + m_14_1]), "r"(vw[40 + m_14_1]), "f"(g_acc_3));
                g_acc_3 = _dot_30;
            }
            #pragma unroll
            for (int m_15_1 = 0; m_15_1 < 4; m_15_1++) {
                float _dot_31;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_31) : "r"(vw[28 + m_15_1]), "r"(vw[44 + m_15_1]), "f"(g_acc_3));
                g_acc_3 = _dot_31;
            }
            part[11] = g_acc_3;
        }
        part[12] = 0.0f;
        if (3 < n) {
            float g_acc_4 = 0.0f;
            #pragma unroll
            for (int m_16 = 0; m_16 < 4; m_16++) {
                float _dot_32;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_32) : "r"(vw[16 + m_16]), "r"(vw[48 + m_16]), "f"(g_acc_4));
                g_acc_4 = _dot_32;
            }
            #pragma unroll
            for (int m_17 = 0; m_17 < 4; m_17++) {
                float _dot_33;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_33) : "r"(vw[20 + m_17]), "r"(vw[52 + m_17]), "f"(g_acc_4));
                g_acc_4 = _dot_33;
            }
            #pragma unroll
            for (int m_18 = 0; m_18 < 4; m_18++) {
                float _dot_34;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_34) : "r"(vw[24 + m_18]), "r"(vw[56 + m_18]), "f"(g_acc_4));
                g_acc_4 = _dot_34;
            }
            #pragma unroll
            for (int m_19 = 0; m_19 < 4; m_19++) {
                float _dot_35;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_35) : "r"(vw[28 + m_19]), "r"(vw[60 + m_19]), "f"(g_acc_4));
                g_acc_4 = _dot_35;
            }
            part[12] = g_acc_4;
        }
        part[13] = 0.0f;
        if (3 < n) {
            float g_acc_5 = 0.0f;
            #pragma unroll
            for (int m_20 = 0; m_20 < 4; m_20++) {
                float _dot_36;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_36) : "r"(vw[32 + m_20]), "r"(vw[48 + m_20]), "f"(g_acc_5));
                g_acc_5 = _dot_36;
            }
            #pragma unroll
            for (int m_21 = 0; m_21 < 4; m_21++) {
                float _dot_37;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_37) : "r"(vw[36 + m_21]), "r"(vw[52 + m_21]), "f"(g_acc_5));
                g_acc_5 = _dot_37;
            }
            #pragma unroll
            for (int m_22 = 0; m_22 < 4; m_22++) {
                float _dot_38;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_38) : "r"(vw[40 + m_22]), "r"(vw[56 + m_22]), "f"(g_acc_5));
                g_acc_5 = _dot_38;
            }
            #pragma unroll
            for (int m_23 = 0; m_23 < 4; m_23++) {
                float _dot_39;
                asm(
                    "{\n\t"
                    ".reg .b16 a_lo, a_hi, b_lo, b_hi;\n\t"
                    "mov.b32 {a_lo, a_hi}, %1;\n\t"
                    "mov.b32 {b_lo, b_hi}, %2;\n\t"
                    "fma.rn.f32.bf16 %0, a_lo, b_lo, %3;\n\t"
                    "fma.rn.f32.bf16 %0, a_hi, b_hi, %0;\n\t"
                    "}\n"
                    : "=f"(_dot_39) : "r"(vw[44 + m_23]), "r"(vw[60 + m_23]), "f"(g_acc_5));
                g_acc_5 = _dot_39;
            }
            part[13] = g_acc_5;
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
            if (3 < n) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (2688 + tid))), "l"(v3 + ((long long)(t + step) * 7168ll + (long long)base)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (2912 + tid))), "l"(v3 + ((long long)(t + step) * 7168ll + (long long)(base + 1792))));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (3136 + tid))), "l"(v3 + ((long long)(t + step) * 7168ll + (long long)(base + 3584))));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(16 * (3360 + tid))), "l"(v3 + ((long long)(t + step) * 7168ll + (long long)(base + 5376))));
            }
            asm volatile("cp.async.commit_group;");
        }
        #pragma unroll
        for (int i_4 = 0; i_4 < 8; i_4++) {
            int ws_upper_0 = lane & 16;
            float ws_keep_0 = ((ws_upper_0 != 0) ? part[8 + i_4] : part[i_4]);
            float ws_send_0 = ((ws_upper_0 != 0) ? part[i_4] : part[8 + i_4]);
            float _shfl_xor_sync_40 = __shfl_xor_sync(0xFFFFFFFF, ws_send_0, 16);
            part[i_4] = ws_keep_0 + _shfl_xor_sync_40;
        }
        #pragma unroll
        for (int i_5 = 0; i_5 < 4; i_5++) {
            int ws_upper_1 = lane & 8;
            float ws_keep_1 = ((ws_upper_1 != 0) ? part[4 + i_5] : part[i_5]);
            float ws_send_1 = ((ws_upper_1 != 0) ? part[i_5] : part[4 + i_5]);
            float _shfl_xor_sync_41 = __shfl_xor_sync(0xFFFFFFFF, ws_send_1, 8);
            part[i_5] = ws_keep_1 + _shfl_xor_sync_41;
        }
        #pragma unroll
        for (int i_6 = 0; i_6 < 2; i_6++) {
            int ws_upper_2 = lane & 4;
            float ws_keep_2 = ((ws_upper_2 != 0) ? part[2 + i_6] : part[i_6]);
            float ws_send_2 = ((ws_upper_2 != 0) ? part[i_6] : part[2 + i_6]);
            float _shfl_xor_sync_42 = __shfl_xor_sync(0xFFFFFFFF, ws_send_2, 4);
            part[i_6] = ws_keep_2 + _shfl_xor_sync_42;
        }
        #pragma unroll
        for (int i_7 = 0; i_7 < 1; i_7++) {
            int ws_upper_3 = lane & 2;
            float ws_keep_3 = ((ws_upper_3 != 0) ? part[1 + i_7] : part[i_7]);
            float ws_send_3 = ((ws_upper_3 != 0) ? part[i_7] : part[1 + i_7]);
            float _shfl_xor_sync_43 = __shfl_xor_sync(0xFFFFFFFF, ws_send_3, 2);
            part[i_7] = ws_keep_3 + _shfl_xor_sync_43;
        }
        float ws_own = part[0];
        float _shfl_xor_sync_44 = __shfl_xor_sync(0xFFFFFFFF, ws_own, 1);
        ws_own = ws_own + _shfl_xor_sync_44;
        float f_word = ws_own;
        int f_row = xs * 105;
        if ((lane & 1) == 0) {
            if (lane >> 1 < 14) {
                wtab[f_row + warp * 15 + (lane >> 1)] = f_word;
            }
        }
        __syncthreads();
        alignas(8) float tr_w[7];
        #pragma unroll
        for (int wi = 0; wi < 7; wi++) {
            tr_w[wi] = wtab[f_row + jl + wi * 15];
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
            tr_w_0[wi_1] = wtab[f_row + 4 + jl + wi_1 * 15];
        }
        tr_w_0[0] = tr_w_0[0] + tr_w_0[1];
        tr_w_0[2] = tr_w_0[2] + tr_w_0[3];
        tr_w_0[4] = tr_w_0[4] + tr_w_0[5];
        tr_w_0[0] = tr_w_0[0] + tr_w_0[2];
        tr_w_0[4] = tr_w_0[4] + tr_w_0[6];
        tr_w_0[0] = tr_w_0[0] + tr_w_0[4];
        float f_d = tr_w_0[0];
        float _fdiv_46 = __fdiv_rn(f_ss, 7168.0f);
        float _sqrt_45;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_45) : "f"(_fdiv_46 + eps));
        float tk_r = __frcp_rn(_sqrt_45);
        float tk_s = tk_r * f_d;
        float tk_m = ((act != 0) ? tk_s : -1e+30f);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            tk_m = max_noftz(tk_m, __shfl_xor_sync(0xFFFFFFFF, tk_m, offset));
        float _exp_47 = __nv_expf(tk_s - tk_m);
        float tk_e = ((act != 0) ? _exp_47 : 0.0f);
        float tk_z = tk_e;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            tk_z += __shfl_xor_sync(0xFFFFFFFF, tk_z, offset);
        float tk_p_0 = __fdiv_rn(tk_e, tk_z);
        if (warp == 0) {
            if (act != 0) {
                long long tk_at = (long long)t * (long long)n + (long long)lane;
                p[tk_at] = tk_p_0;
                r[tk_at] = tk_r;
                d[tk_at] = f_d;
            }
        }
        pj[0] = 0.0f;
        if (0 < n) {
            float _shfl_sync_48 = __shfl_sync(0xFFFFFFFF, tk_p_0, 0);
            pj[0] = _shfl_sync_48;
        }
        pj[1] = 0.0f;
        if (1 < n) {
            float _shfl_sync_49 = __shfl_sync(0xFFFFFFFF, tk_p_0, 1);
            pj[1] = _shfl_sync_49;
        }
        pj[2] = 0.0f;
        if (2 < n) {
            float _shfl_sync_50 = __shfl_sync(0xFFFFFFFF, tk_p_0, 2);
            pj[2] = _shfl_sync_50;
        }
        pj[3] = 0.0f;
        if (3 < n) {
            float _shfl_sync_51 = __shfl_sync(0xFFFFFFFF, tk_p_0, 3);
            pj[3] = _shfl_sync_51;
        }
        float tk_p = tk_p_0;
        float ss_diag = ((act != 0) ? tk_p * tk_p * f_ss : 0.0f);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            ss_diag += __shfl_xor_sync(0xFFFFFFFF, ss_diag, offset);
        float ss_cross = 0.0f;
        alignas(8) float tr_w_1[7];
        #pragma unroll
        for (int wi_2 = 0; wi_2 < 7; wi_2++) {
            tr_w_1[wi_2] = wtab[f_row + 8 + wi_2 * 15];
        }
        tr_w_1[0] = tr_w_1[0] + tr_w_1[1];
        tr_w_1[2] = tr_w_1[2] + tr_w_1[3];
        tr_w_1[4] = tr_w_1[4] + tr_w_1[5];
        tr_w_1[0] = tr_w_1[0] + tr_w_1[2];
        tr_w_1[4] = tr_w_1[4] + tr_w_1[6];
        tr_w_1[0] = tr_w_1[0] + tr_w_1[4];
        float g_tot_0 = tr_w_1[0];
        float _fma_52;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_52) : "f"(pj[0] * pj[1]), "f"(g_tot_0), "f"(ss_cross));
        ss_cross = _fma_52;
        alignas(8) float tr_w_2[7];
        #pragma unroll
        for (int wi_3 = 0; wi_3 < 7; wi_3++) {
            tr_w_2[wi_3] = wtab[f_row + 8 + 1 + wi_3 * 15];
        }
        tr_w_2[0] = tr_w_2[0] + tr_w_2[1];
        tr_w_2[2] = tr_w_2[2] + tr_w_2[3];
        tr_w_2[4] = tr_w_2[4] + tr_w_2[5];
        tr_w_2[0] = tr_w_2[0] + tr_w_2[2];
        tr_w_2[4] = tr_w_2[4] + tr_w_2[6];
        tr_w_2[0] = tr_w_2[0] + tr_w_2[4];
        float g_tot_1 = tr_w_2[0];
        float _fma_53;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_53) : "f"(pj[0] * pj[2]), "f"(g_tot_1), "f"(ss_cross));
        ss_cross = _fma_53;
        alignas(8) float tr_w_3[7];
        #pragma unroll
        for (int wi_4 = 0; wi_4 < 7; wi_4++) {
            tr_w_3[wi_4] = wtab[f_row + 8 + 2 + wi_4 * 15];
        }
        tr_w_3[0] = tr_w_3[0] + tr_w_3[1];
        tr_w_3[2] = tr_w_3[2] + tr_w_3[3];
        tr_w_3[4] = tr_w_3[4] + tr_w_3[5];
        tr_w_3[0] = tr_w_3[0] + tr_w_3[2];
        tr_w_3[4] = tr_w_3[4] + tr_w_3[6];
        tr_w_3[0] = tr_w_3[0] + tr_w_3[4];
        float g_tot_2 = tr_w_3[0];
        float _fma_54;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_54) : "f"(pj[0] * pj[3]), "f"(g_tot_2), "f"(ss_cross));
        ss_cross = _fma_54;
        alignas(8) float tr_w_4[7];
        #pragma unroll
        for (int wi_5 = 0; wi_5 < 7; wi_5++) {
            tr_w_4[wi_5] = wtab[f_row + 8 + 3 + wi_5 * 15];
        }
        tr_w_4[0] = tr_w_4[0] + tr_w_4[1];
        tr_w_4[2] = tr_w_4[2] + tr_w_4[3];
        tr_w_4[4] = tr_w_4[4] + tr_w_4[5];
        tr_w_4[0] = tr_w_4[0] + tr_w_4[2];
        tr_w_4[4] = tr_w_4[4] + tr_w_4[6];
        tr_w_4[0] = tr_w_4[0] + tr_w_4[4];
        float g_tot_3 = tr_w_4[0];
        float _fma_55;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_55) : "f"(pj[1] * pj[2]), "f"(g_tot_3), "f"(ss_cross));
        ss_cross = _fma_55;
        alignas(8) float tr_w_5[7];
        #pragma unroll
        for (int wi_6 = 0; wi_6 < 7; wi_6++) {
            tr_w_5[wi_6] = wtab[f_row + 8 + 4 + wi_6 * 15];
        }
        tr_w_5[0] = tr_w_5[0] + tr_w_5[1];
        tr_w_5[2] = tr_w_5[2] + tr_w_5[3];
        tr_w_5[4] = tr_w_5[4] + tr_w_5[5];
        tr_w_5[0] = tr_w_5[0] + tr_w_5[2];
        tr_w_5[4] = tr_w_5[4] + tr_w_5[6];
        tr_w_5[0] = tr_w_5[0] + tr_w_5[4];
        float g_tot_4 = tr_w_5[0];
        float _fma_56;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_56) : "f"(pj[1] * pj[3]), "f"(g_tot_4), "f"(ss_cross));
        ss_cross = _fma_56;
        alignas(8) float tr_w_6[7];
        #pragma unroll
        for (int wi_7 = 0; wi_7 < 7; wi_7++) {
            tr_w_6[wi_7] = wtab[f_row + 8 + 5 + wi_7 * 15];
        }
        tr_w_6[0] = tr_w_6[0] + tr_w_6[1];
        tr_w_6[2] = tr_w_6[2] + tr_w_6[3];
        tr_w_6[4] = tr_w_6[4] + tr_w_6[5];
        tr_w_6[0] = tr_w_6[0] + tr_w_6[2];
        tr_w_6[4] = tr_w_6[4] + tr_w_6[6];
        tr_w_6[0] = tr_w_6[0] + tr_w_6[4];
        float g_tot_5 = tr_w_6[0];
        float _fma_57;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_57) : "f"(pj[2] * pj[3]), "f"(g_tot_5), "f"(ss_cross));
        ss_cross = _fma_57;
        xs = 1 - xs;
        float ss_gram;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(ss_gram) : "f"(2.0f), "f"(ss_cross), "f"(ss_diag));
        float _fdiv_59 = __fdiv_rn(ss_gram, 7168.0f);
        float _sqrt_58;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_58) : "f"(_fdiv_59 + norm_eps));
        float rn_inv = __frcp_rn(_sqrt_58);
        if (ss_gram < 0.01f * ss_diag) {
            alignas(8) float fb_ss[2];
            fb_ss[0] = 0.0f;
            fb_ss[1] = 0.0f;
            alignas(8) float fb_h_0[8];
            #pragma unroll
            for (int i_8 = 0; i_8 < 8; i_8++) {
                fb_h_0[i_8] = 0.0f;
            }
            if (0 < n) {
                float2 tj_p2_0 = make_float2(pj[0], pj[0]);
                #pragma unroll
                for (int m_24 = 0; m_24 < 4; m_24++) {
                    float2 tj_o_0 = fma_f32x2_rn_noftz(tj_p2_0, cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_24])), make_float2(fb_h_0[2 * m_24], fb_h_0[2 * m_24 + 1]));
                    fb_h_0[2 * m_24] = tj_o_0.x;
                    fb_h_0[2 * m_24 + 1] = tj_o_0.y;
                }
            }
            if (1 < n) {
                float2 tj_p2_1 = make_float2(pj[1], pj[1]);
                #pragma unroll
                for (int m_25 = 0; m_25 < 4; m_25++) {
                    float2 tj_o_1 = fma_f32x2_rn_noftz(tj_p2_1, cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_25])), make_float2(fb_h_0[2 * m_25], fb_h_0[2 * m_25 + 1]));
                    fb_h_0[2 * m_25] = tj_o_1.x;
                    fb_h_0[2 * m_25 + 1] = tj_o_1.y;
                }
            }
            if (2 < n) {
                float2 tj_p2_2 = make_float2(pj[2], pj[2]);
                #pragma unroll
                for (int m_26 = 0; m_26 < 4; m_26++) {
                    float2 tj_o_2 = fma_f32x2_rn_noftz(tj_p2_2, cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_26])), make_float2(fb_h_0[2 * m_26], fb_h_0[2 * m_26 + 1]));
                    fb_h_0[2 * m_26] = tj_o_2.x;
                    fb_h_0[2 * m_26 + 1] = tj_o_2.y;
                }
            }
            if (3 < n) {
                float2 tj_p2_3 = make_float2(pj[3], pj[3]);
                #pragma unroll
                for (int m_27 = 0; m_27 < 4; m_27++) {
                    float2 tj_o_3 = fma_f32x2_rn_noftz(tj_p2_3, cake_bf16x2_to_f32x2(__as_bf16x2(vw[48 + m_27])), make_float2(fb_h_0[2 * m_27], fb_h_0[2 * m_27 + 1]));
                    fb_h_0[2 * m_27] = tj_o_3.x;
                    fb_h_0[2 * m_27 + 1] = tj_o_3.y;
                }
            }
            #pragma unroll
            for (int m_28 = 0; m_28 < 4; m_28++) {
                float2 hm_v_0 = make_float2(fb_h_0[2 * m_28], fb_h_0[2 * m_28 + 1]);
                float2 hm_s_0 = fma_f32x2_rn_noftz(hm_v_0, hm_v_0, make_float2(fb_ss[0], fb_ss[1]));
                fb_ss[0] = hm_s_0.x;
                fb_ss[1] = hm_s_0.y;
            }
            alignas(8) float fb_h_1[8];
            #pragma unroll
            for (int i_9 = 0; i_9 < 8; i_9++) {
                fb_h_1[i_9] = 0.0f;
            }
            if (0 < n) {
                float2 tj_p2_4 = make_float2(pj[0], pj[0]);
                #pragma unroll
                for (int m_29 = 0; m_29 < 4; m_29++) {
                    float2 tj_o_4 = fma_f32x2_rn_noftz(tj_p2_4, cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_29])), make_float2(fb_h_1[2 * m_29], fb_h_1[2 * m_29 + 1]));
                    fb_h_1[2 * m_29] = tj_o_4.x;
                    fb_h_1[2 * m_29 + 1] = tj_o_4.y;
                }
            }
            if (1 < n) {
                float2 tj_p2_5 = make_float2(pj[1], pj[1]);
                #pragma unroll
                for (int m_30 = 0; m_30 < 4; m_30++) {
                    float2 tj_o_5 = fma_f32x2_rn_noftz(tj_p2_5, cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_30])), make_float2(fb_h_1[2 * m_30], fb_h_1[2 * m_30 + 1]));
                    fb_h_1[2 * m_30] = tj_o_5.x;
                    fb_h_1[2 * m_30 + 1] = tj_o_5.y;
                }
            }
            if (2 < n) {
                float2 tj_p2_6 = make_float2(pj[2], pj[2]);
                #pragma unroll
                for (int m_31 = 0; m_31 < 4; m_31++) {
                    float2 tj_o_6 = fma_f32x2_rn_noftz(tj_p2_6, cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_31])), make_float2(fb_h_1[2 * m_31], fb_h_1[2 * m_31 + 1]));
                    fb_h_1[2 * m_31] = tj_o_6.x;
                    fb_h_1[2 * m_31 + 1] = tj_o_6.y;
                }
            }
            if (3 < n) {
                float2 tj_p2_7 = make_float2(pj[3], pj[3]);
                #pragma unroll
                for (int m_32 = 0; m_32 < 4; m_32++) {
                    float2 tj_o_7 = fma_f32x2_rn_noftz(tj_p2_7, cake_bf16x2_to_f32x2(__as_bf16x2(vw[52 + m_32])), make_float2(fb_h_1[2 * m_32], fb_h_1[2 * m_32 + 1]));
                    fb_h_1[2 * m_32] = tj_o_7.x;
                    fb_h_1[2 * m_32 + 1] = tj_o_7.y;
                }
            }
            #pragma unroll
            for (int m_33 = 0; m_33 < 4; m_33++) {
                float2 hm_v_1 = make_float2(fb_h_1[2 * m_33], fb_h_1[2 * m_33 + 1]);
                float2 hm_s_1 = fma_f32x2_rn_noftz(hm_v_1, hm_v_1, make_float2(fb_ss[0], fb_ss[1]));
                fb_ss[0] = hm_s_1.x;
                fb_ss[1] = hm_s_1.y;
            }
            alignas(8) float fb_h_2[8];
            #pragma unroll
            for (int i_10 = 0; i_10 < 8; i_10++) {
                fb_h_2[i_10] = 0.0f;
            }
            if (0 < n) {
                float2 tj_p2_8 = make_float2(pj[0], pj[0]);
                #pragma unroll
                for (int m_34 = 0; m_34 < 4; m_34++) {
                    float2 tj_o_8 = fma_f32x2_rn_noftz(tj_p2_8, cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_34])), make_float2(fb_h_2[2 * m_34], fb_h_2[2 * m_34 + 1]));
                    fb_h_2[2 * m_34] = tj_o_8.x;
                    fb_h_2[2 * m_34 + 1] = tj_o_8.y;
                }
            }
            if (1 < n) {
                float2 tj_p2_9 = make_float2(pj[1], pj[1]);
                #pragma unroll
                for (int m_35 = 0; m_35 < 4; m_35++) {
                    float2 tj_o_9 = fma_f32x2_rn_noftz(tj_p2_9, cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_35])), make_float2(fb_h_2[2 * m_35], fb_h_2[2 * m_35 + 1]));
                    fb_h_2[2 * m_35] = tj_o_9.x;
                    fb_h_2[2 * m_35 + 1] = tj_o_9.y;
                }
            }
            if (2 < n) {
                float2 tj_p2_10 = make_float2(pj[2], pj[2]);
                #pragma unroll
                for (int m_36 = 0; m_36 < 4; m_36++) {
                    float2 tj_o_10 = fma_f32x2_rn_noftz(tj_p2_10, cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_36])), make_float2(fb_h_2[2 * m_36], fb_h_2[2 * m_36 + 1]));
                    fb_h_2[2 * m_36] = tj_o_10.x;
                    fb_h_2[2 * m_36 + 1] = tj_o_10.y;
                }
            }
            if (3 < n) {
                float2 tj_p2_11 = make_float2(pj[3], pj[3]);
                #pragma unroll
                for (int m_37 = 0; m_37 < 4; m_37++) {
                    float2 tj_o_11 = fma_f32x2_rn_noftz(tj_p2_11, cake_bf16x2_to_f32x2(__as_bf16x2(vw[56 + m_37])), make_float2(fb_h_2[2 * m_37], fb_h_2[2 * m_37 + 1]));
                    fb_h_2[2 * m_37] = tj_o_11.x;
                    fb_h_2[2 * m_37 + 1] = tj_o_11.y;
                }
            }
            #pragma unroll
            for (int m_38 = 0; m_38 < 4; m_38++) {
                float2 hm_v_2 = make_float2(fb_h_2[2 * m_38], fb_h_2[2 * m_38 + 1]);
                float2 hm_s_2 = fma_f32x2_rn_noftz(hm_v_2, hm_v_2, make_float2(fb_ss[0], fb_ss[1]));
                fb_ss[0] = hm_s_2.x;
                fb_ss[1] = hm_s_2.y;
            }
            alignas(8) float fb_h_3[8];
            #pragma unroll
            for (int i_11 = 0; i_11 < 8; i_11++) {
                fb_h_3[i_11] = 0.0f;
            }
            if (0 < n) {
                float2 tj_p2_12 = make_float2(pj[0], pj[0]);
                #pragma unroll
                for (int m_39 = 0; m_39 < 4; m_39++) {
                    float2 tj_o_12 = fma_f32x2_rn_noftz(tj_p2_12, cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_39])), make_float2(fb_h_3[2 * m_39], fb_h_3[2 * m_39 + 1]));
                    fb_h_3[2 * m_39] = tj_o_12.x;
                    fb_h_3[2 * m_39 + 1] = tj_o_12.y;
                }
            }
            if (1 < n) {
                float2 tj_p2_13 = make_float2(pj[1], pj[1]);
                #pragma unroll
                for (int m_40 = 0; m_40 < 4; m_40++) {
                    float2 tj_o_13 = fma_f32x2_rn_noftz(tj_p2_13, cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_40])), make_float2(fb_h_3[2 * m_40], fb_h_3[2 * m_40 + 1]));
                    fb_h_3[2 * m_40] = tj_o_13.x;
                    fb_h_3[2 * m_40 + 1] = tj_o_13.y;
                }
            }
            if (2 < n) {
                float2 tj_p2_14 = make_float2(pj[2], pj[2]);
                #pragma unroll
                for (int m_41 = 0; m_41 < 4; m_41++) {
                    float2 tj_o_14 = fma_f32x2_rn_noftz(tj_p2_14, cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_41])), make_float2(fb_h_3[2 * m_41], fb_h_3[2 * m_41 + 1]));
                    fb_h_3[2 * m_41] = tj_o_14.x;
                    fb_h_3[2 * m_41 + 1] = tj_o_14.y;
                }
            }
            if (3 < n) {
                float2 tj_p2_15 = make_float2(pj[3], pj[3]);
                #pragma unroll
                for (int m_42 = 0; m_42 < 4; m_42++) {
                    float2 tj_o_15 = fma_f32x2_rn_noftz(tj_p2_15, cake_bf16x2_to_f32x2(__as_bf16x2(vw[60 + m_42])), make_float2(fb_h_3[2 * m_42], fb_h_3[2 * m_42 + 1]));
                    fb_h_3[2 * m_42] = tj_o_15.x;
                    fb_h_3[2 * m_42 + 1] = tj_o_15.y;
                }
            }
            #pragma unroll
            for (int m_43 = 0; m_43 < 4; m_43++) {
                float2 hm_v_3 = make_float2(fb_h_3[2 * m_43], fb_h_3[2 * m_43 + 1]);
                float2 hm_s_3 = fma_f32x2_rn_noftz(hm_v_3, hm_v_3, make_float2(fb_ss[0], fb_ss[1]));
                fb_ss[0] = hm_s_3.x;
                fb_ss[1] = hm_s_3.y;
            }
            float _add_60;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_60) : "f"(fb_ss[0]), "f"(fb_ss[1]));
            float fb_wsum = _add_60;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                fb_wsum += __shfl_xor_sync(0xFFFFFFFF, fb_wsum, offset);
            int fb_base = nxs * 7;
            if (lane == 0) {
                ntab[fb_base + warp] = fb_wsum;
            }
            __syncthreads();
            alignas(8) float tr_w_7[7];
            #pragma unroll
            for (int wi_8 = 0; wi_8 < 7; wi_8++) {
                tr_w_7[wi_8] = ntab[fb_base + wi_8];
            }
            tr_w_7[0] = tr_w_7[0] + tr_w_7[1];
            tr_w_7[2] = tr_w_7[2] + tr_w_7[3];
            tr_w_7[4] = tr_w_7[4] + tr_w_7[5];
            tr_w_7[0] = tr_w_7[0] + tr_w_7[2];
            tr_w_7[4] = tr_w_7[4] + tr_w_7[6];
            tr_w_7[0] = tr_w_7[0] + tr_w_7[4];
            float fb_tot = tr_w_7[0];
            nxs = 1 - nxs;
            float _fdiv_63 = __fdiv_rn(fb_tot, 7168.0f);
            float _sqrt_62;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_62) : "f"(_fdiv_63 + norm_eps));
            float _rcp_61 = __frcp_rn(_sqrt_62);
            rn_inv = _rcp_61;
        }
        if (warp == 0) {
            if (lane == 0) {
                r_norm[(long long)t] = rn_inv;
            }
        }
        float2 rn_inv2 = make_float2(rn_inv, rn_inv);
        alignas(8) float ho_sl_0[8];
        #pragma unroll
        for (int i_12 = 0; i_12 < 8; i_12++) {
            ho_sl_0[i_12] = 0.0f;
        }
        if (0 < n) {
            float2 tj_p2_16 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_44 = 0; m_44 < 4; m_44++) {
                float2 tj_o_16 = fma_f32x2_rn_noftz(tj_p2_16, cake_bf16x2_to_f32x2(__as_bf16x2(vw[m_44])), make_float2(ho_sl_0[2 * m_44], ho_sl_0[2 * m_44 + 1]));
                ho_sl_0[2 * m_44] = tj_o_16.x;
                ho_sl_0[2 * m_44 + 1] = tj_o_16.y;
            }
        }
        if (1 < n) {
            float2 tj_p2_17 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_45 = 0; m_45 < 4; m_45++) {
                float2 tj_o_17 = fma_f32x2_rn_noftz(tj_p2_17, cake_bf16x2_to_f32x2(__as_bf16x2(vw[16 + m_45])), make_float2(ho_sl_0[2 * m_45], ho_sl_0[2 * m_45 + 1]));
                ho_sl_0[2 * m_45] = tj_o_17.x;
                ho_sl_0[2 * m_45 + 1] = tj_o_17.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_18 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_46 = 0; m_46 < 4; m_46++) {
                float2 tj_o_18 = fma_f32x2_rn_noftz(tj_p2_18, cake_bf16x2_to_f32x2(__as_bf16x2(vw[32 + m_46])), make_float2(ho_sl_0[2 * m_46], ho_sl_0[2 * m_46 + 1]));
                ho_sl_0[2 * m_46] = tj_o_18.x;
                ho_sl_0[2 * m_46 + 1] = tj_o_18.y;
            }
        }
        if (3 < n) {
            float2 tj_p2_19 = make_float2(pj[3], pj[3]);
            #pragma unroll
            for (int m_47 = 0; m_47 < 4; m_47++) {
                float2 tj_o_19 = fma_f32x2_rn_noftz(tj_p2_19, cake_bf16x2_to_f32x2(__as_bf16x2(vw[48 + m_47])), make_float2(ho_sl_0[2 * m_47], ho_sl_0[2 * m_47 + 1]));
                ho_sl_0[2 * m_47] = tj_o_19.x;
                ho_sl_0[2 * m_47 + 1] = tj_o_19.y;
            }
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
        for (int m_48 = 0; m_48 < 4; m_48++) {
            float2 nw_f2 = make_float2(nw_f[2 * m_48], nw_f[2 * m_48 + 1]);
            float2 _f32x2_mul_a_64 = mul_f32x2_noftz(make_float2(ho_sl_0[2 * m_48], ho_sl_0[2 * m_48 + 1]), rn_inv2);
            float2 sc_f2;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_64), "l"(*(const unsigned long long*)&nw_f2));
            so_y[2 * m_48] = sc_f2.x;
            so_y[2 * m_48 + 1] = sc_f2.y;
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
        for (int i_13 = 0; i_13 < 8; i_13++) {
            ho_sl_1[i_13] = 0.0f;
        }
        if (0 < n) {
            float2 tj_p2_20 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_48_1 = 0; m_48_1 < 4; m_48_1++) {
                float2 tj_o_20 = fma_f32x2_rn_noftz(tj_p2_20, cake_bf16x2_to_f32x2(__as_bf16x2(vw[4 + m_48_1])), make_float2(ho_sl_1[2 * m_48_1], ho_sl_1[2 * m_48_1 + 1]));
                ho_sl_1[2 * m_48_1] = tj_o_20.x;
                ho_sl_1[2 * m_48_1 + 1] = tj_o_20.y;
            }
        }
        if (1 < n) {
            float2 tj_p2_21 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_49 = 0; m_49 < 4; m_49++) {
                float2 tj_o_21 = fma_f32x2_rn_noftz(tj_p2_21, cake_bf16x2_to_f32x2(__as_bf16x2(vw[20 + m_49])), make_float2(ho_sl_1[2 * m_49], ho_sl_1[2 * m_49 + 1]));
                ho_sl_1[2 * m_49] = tj_o_21.x;
                ho_sl_1[2 * m_49 + 1] = tj_o_21.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_22 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_50 = 0; m_50 < 4; m_50++) {
                float2 tj_o_22 = fma_f32x2_rn_noftz(tj_p2_22, cake_bf16x2_to_f32x2(__as_bf16x2(vw[36 + m_50])), make_float2(ho_sl_1[2 * m_50], ho_sl_1[2 * m_50 + 1]));
                ho_sl_1[2 * m_50] = tj_o_22.x;
                ho_sl_1[2 * m_50 + 1] = tj_o_22.y;
            }
        }
        if (3 < n) {
            float2 tj_p2_23 = make_float2(pj[3], pj[3]);
            #pragma unroll
            for (int m_51 = 0; m_51 < 4; m_51++) {
                float2 tj_o_23 = fma_f32x2_rn_noftz(tj_p2_23, cake_bf16x2_to_f32x2(__as_bf16x2(vw[52 + m_51])), make_float2(ho_sl_1[2 * m_51], ho_sl_1[2 * m_51 + 1]));
                ho_sl_1[2 * m_51] = tj_o_23.x;
                ho_sl_1[2 * m_51 + 1] = tj_o_23.y;
            }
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
        for (int m_52 = 0; m_52 < 4; m_52++) {
            float2 nw_f2_1 = make_float2(nw_f_0[2 * m_52], nw_f_0[2 * m_52 + 1]);
            float2 _f32x2_mul_a_65 = mul_f32x2_noftz(make_float2(ho_sl_1[2 * m_52], ho_sl_1[2 * m_52 + 1]), rn_inv2);
            float2 sc_f2_1;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_65), "l"(*(const unsigned long long*)&nw_f2_1));
            so_y_0[2 * m_52] = sc_f2_1.x;
            so_y_0[2 * m_52 + 1] = sc_f2_1.y;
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
        for (int i_14 = 0; i_14 < 8; i_14++) {
            ho_sl_2[i_14] = 0.0f;
        }
        if (0 < n) {
            float2 tj_p2_24 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_52_1 = 0; m_52_1 < 4; m_52_1++) {
                float2 tj_o_24 = fma_f32x2_rn_noftz(tj_p2_24, cake_bf16x2_to_f32x2(__as_bf16x2(vw[8 + m_52_1])), make_float2(ho_sl_2[2 * m_52_1], ho_sl_2[2 * m_52_1 + 1]));
                ho_sl_2[2 * m_52_1] = tj_o_24.x;
                ho_sl_2[2 * m_52_1 + 1] = tj_o_24.y;
            }
        }
        if (1 < n) {
            float2 tj_p2_25 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_53 = 0; m_53 < 4; m_53++) {
                float2 tj_o_25 = fma_f32x2_rn_noftz(tj_p2_25, cake_bf16x2_to_f32x2(__as_bf16x2(vw[24 + m_53])), make_float2(ho_sl_2[2 * m_53], ho_sl_2[2 * m_53 + 1]));
                ho_sl_2[2 * m_53] = tj_o_25.x;
                ho_sl_2[2 * m_53 + 1] = tj_o_25.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_26 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_54 = 0; m_54 < 4; m_54++) {
                float2 tj_o_26 = fma_f32x2_rn_noftz(tj_p2_26, cake_bf16x2_to_f32x2(__as_bf16x2(vw[40 + m_54])), make_float2(ho_sl_2[2 * m_54], ho_sl_2[2 * m_54 + 1]));
                ho_sl_2[2 * m_54] = tj_o_26.x;
                ho_sl_2[2 * m_54 + 1] = tj_o_26.y;
            }
        }
        if (3 < n) {
            float2 tj_p2_27 = make_float2(pj[3], pj[3]);
            #pragma unroll
            for (int m_55 = 0; m_55 < 4; m_55++) {
                float2 tj_o_27 = fma_f32x2_rn_noftz(tj_p2_27, cake_bf16x2_to_f32x2(__as_bf16x2(vw[56 + m_55])), make_float2(ho_sl_2[2 * m_55], ho_sl_2[2 * m_55 + 1]));
                ho_sl_2[2 * m_55] = tj_o_27.x;
                ho_sl_2[2 * m_55 + 1] = tj_o_27.y;
            }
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
        for (int m_56 = 0; m_56 < 4; m_56++) {
            float2 nw_f2_2 = make_float2(nw_f_1[2 * m_56], nw_f_1[2 * m_56 + 1]);
            float2 _f32x2_mul_a_66 = mul_f32x2_noftz(make_float2(ho_sl_2[2 * m_56], ho_sl_2[2 * m_56 + 1]), rn_inv2);
            float2 sc_f2_2;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_66), "l"(*(const unsigned long long*)&nw_f2_2));
            so_y_1[2 * m_56] = sc_f2_2.x;
            so_y_1[2 * m_56 + 1] = sc_f2_2.y;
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
        for (int i_15 = 0; i_15 < 8; i_15++) {
            ho_sl_3[i_15] = 0.0f;
        }
        if (0 < n) {
            float2 tj_p2_28 = make_float2(pj[0], pj[0]);
            #pragma unroll
            for (int m_56_1 = 0; m_56_1 < 4; m_56_1++) {
                float2 tj_o_28 = fma_f32x2_rn_noftz(tj_p2_28, cake_bf16x2_to_f32x2(__as_bf16x2(vw[12 + m_56_1])), make_float2(ho_sl_3[2 * m_56_1], ho_sl_3[2 * m_56_1 + 1]));
                ho_sl_3[2 * m_56_1] = tj_o_28.x;
                ho_sl_3[2 * m_56_1 + 1] = tj_o_28.y;
            }
        }
        if (1 < n) {
            float2 tj_p2_29 = make_float2(pj[1], pj[1]);
            #pragma unroll
            for (int m_57 = 0; m_57 < 4; m_57++) {
                float2 tj_o_29 = fma_f32x2_rn_noftz(tj_p2_29, cake_bf16x2_to_f32x2(__as_bf16x2(vw[28 + m_57])), make_float2(ho_sl_3[2 * m_57], ho_sl_3[2 * m_57 + 1]));
                ho_sl_3[2 * m_57] = tj_o_29.x;
                ho_sl_3[2 * m_57 + 1] = tj_o_29.y;
            }
        }
        if (2 < n) {
            float2 tj_p2_30 = make_float2(pj[2], pj[2]);
            #pragma unroll
            for (int m_58 = 0; m_58 < 4; m_58++) {
                float2 tj_o_30 = fma_f32x2_rn_noftz(tj_p2_30, cake_bf16x2_to_f32x2(__as_bf16x2(vw[44 + m_58])), make_float2(ho_sl_3[2 * m_58], ho_sl_3[2 * m_58 + 1]));
                ho_sl_3[2 * m_58] = tj_o_30.x;
                ho_sl_3[2 * m_58 + 1] = tj_o_30.y;
            }
        }
        if (3 < n) {
            float2 tj_p2_31 = make_float2(pj[3], pj[3]);
            #pragma unroll
            for (int m_59 = 0; m_59 < 4; m_59++) {
                float2 tj_o_31 = fma_f32x2_rn_noftz(tj_p2_31, cake_bf16x2_to_f32x2(__as_bf16x2(vw[60 + m_59])), make_float2(ho_sl_3[2 * m_59], ho_sl_3[2 * m_59 + 1]));
                ho_sl_3[2 * m_59] = tj_o_31.x;
                ho_sl_3[2 * m_59 + 1] = tj_o_31.y;
            }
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
        for (int m_60 = 0; m_60 < 4; m_60++) {
            float2 nw_f2_3 = make_float2(nw_f_2[2 * m_60], nw_f_2[2 * m_60 + 1]);
            float2 _f32x2_mul_a_67 = mul_f32x2_noftz(make_float2(ho_sl_3[2 * m_60], ho_sl_3[2 * m_60 + 1]), rn_inv2);
            float2 sc_f2_3;
            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sc_f2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_67), "l"(*(const unsigned long long*)&nw_f2_3));
            so_y_2[2 * m_60] = sc_f2_3.x;
            so_y_2[2 * m_60 + 1] = sc_f2_3.y;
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
