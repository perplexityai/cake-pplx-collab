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

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(128) void
kernel_cake_attn_res_rmsnorm_det_train_05302d876415be1eb273(float* __restrict__ dw_rows, float* __restrict__ dnorm_w_rows, float* __restrict__ dw, float* __restrict__ dnorm_w, int G)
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
    float* sums = reinterpret_cast<float*>(smem_raw + 0);
    const int _ = smem + 0;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int is_norm = ((bid >= 112) ? 1 : 0);
    int blk = ((is_norm != 0) ? bid - 112 : bid);
    int slice_ = tid >> 4;
    int quad = tid & 15;
    int column = blk * 64 + quad * 4;
    alignas(8) float acc[4];
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        acc[c] = -0.0f;
    }
    #pragma unroll 1
    for (int g = slice_; g < G; g += 256) {
        alignas(8) float rows[128];
        #pragma unroll
        for (int c_0 = 0; c_0 < 4; c_0++) {
            rows[c_0] = -0.0f;
        }
        if (g < G) {
            long long off_0 = (long long)g * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_0 + 0);
                    rows[0 + 0] = _v4.x;
                    rows[0 + 1] = _v4.y;
                    rows[0 + 2] = _v4.z;
                    rows[0 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_0 + 0);
                    rows[0 + 0] = _v4.x;
                    rows[0 + 1] = _v4.y;
                    rows[0 + 2] = _v4.z;
                    rows[0 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_1 = 0; c_1 < 4; c_1++) {
            rows[4 + c_1] = -0.0f;
        }
        if (g + 8 < G) {
            long long off_1 = (long long)(g + 8) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_1 + 0);
                    rows[4 + 0] = _v4.x;
                    rows[4 + 1] = _v4.y;
                    rows[4 + 2] = _v4.z;
                    rows[4 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_1 + 0);
                    rows[4 + 0] = _v4.x;
                    rows[4 + 1] = _v4.y;
                    rows[4 + 2] = _v4.z;
                    rows[4 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_2 = 0; c_2 < 4; c_2++) {
            rows[8 + c_2] = -0.0f;
        }
        if (g + 16 < G) {
            long long off_2 = (long long)(g + 16) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_2 + 0);
                    rows[8 + 0] = _v4.x;
                    rows[8 + 1] = _v4.y;
                    rows[8 + 2] = _v4.z;
                    rows[8 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_2 + 0);
                    rows[8 + 0] = _v4.x;
                    rows[8 + 1] = _v4.y;
                    rows[8 + 2] = _v4.z;
                    rows[8 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_3 = 0; c_3 < 4; c_3++) {
            rows[12 + c_3] = -0.0f;
        }
        if (g + 24 < G) {
            long long off_3 = (long long)(g + 24) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_3 + 0);
                    rows[12 + 0] = _v4.x;
                    rows[12 + 1] = _v4.y;
                    rows[12 + 2] = _v4.z;
                    rows[12 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_3 + 0);
                    rows[12 + 0] = _v4.x;
                    rows[12 + 1] = _v4.y;
                    rows[12 + 2] = _v4.z;
                    rows[12 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_4 = 0; c_4 < 4; c_4++) {
            rows[16 + c_4] = -0.0f;
        }
        if (g + 32 < G) {
            long long off_4 = (long long)(g + 32) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_4 + 0);
                    rows[16 + 0] = _v4.x;
                    rows[16 + 1] = _v4.y;
                    rows[16 + 2] = _v4.z;
                    rows[16 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_4 + 0);
                    rows[16 + 0] = _v4.x;
                    rows[16 + 1] = _v4.y;
                    rows[16 + 2] = _v4.z;
                    rows[16 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_5 = 0; c_5 < 4; c_5++) {
            rows[20 + c_5] = -0.0f;
        }
        if (g + 40 < G) {
            long long off_5 = (long long)(g + 40) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_5 + 0);
                    rows[20 + 0] = _v4.x;
                    rows[20 + 1] = _v4.y;
                    rows[20 + 2] = _v4.z;
                    rows[20 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_5 + 0);
                    rows[20 + 0] = _v4.x;
                    rows[20 + 1] = _v4.y;
                    rows[20 + 2] = _v4.z;
                    rows[20 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_6 = 0; c_6 < 4; c_6++) {
            rows[24 + c_6] = -0.0f;
        }
        if (g + 48 < G) {
            long long off_6 = (long long)(g + 48) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_6 + 0);
                    rows[24 + 0] = _v4.x;
                    rows[24 + 1] = _v4.y;
                    rows[24 + 2] = _v4.z;
                    rows[24 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_6 + 0);
                    rows[24 + 0] = _v4.x;
                    rows[24 + 1] = _v4.y;
                    rows[24 + 2] = _v4.z;
                    rows[24 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_7 = 0; c_7 < 4; c_7++) {
            rows[28 + c_7] = -0.0f;
        }
        if (g + 56 < G) {
            long long off_7 = (long long)(g + 56) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_7 + 0);
                    rows[28 + 0] = _v4.x;
                    rows[28 + 1] = _v4.y;
                    rows[28 + 2] = _v4.z;
                    rows[28 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_7 + 0);
                    rows[28 + 0] = _v4.x;
                    rows[28 + 1] = _v4.y;
                    rows[28 + 2] = _v4.z;
                    rows[28 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_8 = 0; c_8 < 4; c_8++) {
            rows[32 + c_8] = -0.0f;
        }
        if (g + 64 < G) {
            long long off_8 = (long long)(g + 64) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_8 + 0);
                    rows[32 + 0] = _v4.x;
                    rows[32 + 1] = _v4.y;
                    rows[32 + 2] = _v4.z;
                    rows[32 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_8 + 0);
                    rows[32 + 0] = _v4.x;
                    rows[32 + 1] = _v4.y;
                    rows[32 + 2] = _v4.z;
                    rows[32 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_9 = 0; c_9 < 4; c_9++) {
            rows[36 + c_9] = -0.0f;
        }
        if (g + 72 < G) {
            long long off_9 = (long long)(g + 72) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_9 + 0);
                    rows[36 + 0] = _v4.x;
                    rows[36 + 1] = _v4.y;
                    rows[36 + 2] = _v4.z;
                    rows[36 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_9 + 0);
                    rows[36 + 0] = _v4.x;
                    rows[36 + 1] = _v4.y;
                    rows[36 + 2] = _v4.z;
                    rows[36 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_10 = 0; c_10 < 4; c_10++) {
            rows[40 + c_10] = -0.0f;
        }
        if (g + 80 < G) {
            long long off_10 = (long long)(g + 80) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_10 + 0);
                    rows[40 + 0] = _v4.x;
                    rows[40 + 1] = _v4.y;
                    rows[40 + 2] = _v4.z;
                    rows[40 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_10 + 0);
                    rows[40 + 0] = _v4.x;
                    rows[40 + 1] = _v4.y;
                    rows[40 + 2] = _v4.z;
                    rows[40 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_11 = 0; c_11 < 4; c_11++) {
            rows[44 + c_11] = -0.0f;
        }
        if (g + 88 < G) {
            long long off_11 = (long long)(g + 88) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_11 + 0);
                    rows[44 + 0] = _v4.x;
                    rows[44 + 1] = _v4.y;
                    rows[44 + 2] = _v4.z;
                    rows[44 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_11 + 0);
                    rows[44 + 0] = _v4.x;
                    rows[44 + 1] = _v4.y;
                    rows[44 + 2] = _v4.z;
                    rows[44 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_12 = 0; c_12 < 4; c_12++) {
            rows[48 + c_12] = -0.0f;
        }
        if (g + 96 < G) {
            long long off_12 = (long long)(g + 96) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_12 + 0);
                    rows[48 + 0] = _v4.x;
                    rows[48 + 1] = _v4.y;
                    rows[48 + 2] = _v4.z;
                    rows[48 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_12 + 0);
                    rows[48 + 0] = _v4.x;
                    rows[48 + 1] = _v4.y;
                    rows[48 + 2] = _v4.z;
                    rows[48 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_13 = 0; c_13 < 4; c_13++) {
            rows[52 + c_13] = -0.0f;
        }
        if (g + 104 < G) {
            long long off_13 = (long long)(g + 104) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_13 + 0);
                    rows[52 + 0] = _v4.x;
                    rows[52 + 1] = _v4.y;
                    rows[52 + 2] = _v4.z;
                    rows[52 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_13 + 0);
                    rows[52 + 0] = _v4.x;
                    rows[52 + 1] = _v4.y;
                    rows[52 + 2] = _v4.z;
                    rows[52 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_14 = 0; c_14 < 4; c_14++) {
            rows[56 + c_14] = -0.0f;
        }
        if (g + 112 < G) {
            long long off_14 = (long long)(g + 112) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_14 + 0);
                    rows[56 + 0] = _v4.x;
                    rows[56 + 1] = _v4.y;
                    rows[56 + 2] = _v4.z;
                    rows[56 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_14 + 0);
                    rows[56 + 0] = _v4.x;
                    rows[56 + 1] = _v4.y;
                    rows[56 + 2] = _v4.z;
                    rows[56 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_15 = 0; c_15 < 4; c_15++) {
            rows[60 + c_15] = -0.0f;
        }
        if (g + 120 < G) {
            long long off_15 = (long long)(g + 120) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_15 + 0);
                    rows[60 + 0] = _v4.x;
                    rows[60 + 1] = _v4.y;
                    rows[60 + 2] = _v4.z;
                    rows[60 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_15 + 0);
                    rows[60 + 0] = _v4.x;
                    rows[60 + 1] = _v4.y;
                    rows[60 + 2] = _v4.z;
                    rows[60 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_16 = 0; c_16 < 4; c_16++) {
            rows[64 + c_16] = -0.0f;
        }
        if (g + 128 < G) {
            long long off_16 = (long long)(g + 128) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_16 + 0);
                    rows[64 + 0] = _v4.x;
                    rows[64 + 1] = _v4.y;
                    rows[64 + 2] = _v4.z;
                    rows[64 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_16 + 0);
                    rows[64 + 0] = _v4.x;
                    rows[64 + 1] = _v4.y;
                    rows[64 + 2] = _v4.z;
                    rows[64 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_17 = 0; c_17 < 4; c_17++) {
            rows[68 + c_17] = -0.0f;
        }
        if (g + 136 < G) {
            long long off_17 = (long long)(g + 136) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_17 + 0);
                    rows[68 + 0] = _v4.x;
                    rows[68 + 1] = _v4.y;
                    rows[68 + 2] = _v4.z;
                    rows[68 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_17 + 0);
                    rows[68 + 0] = _v4.x;
                    rows[68 + 1] = _v4.y;
                    rows[68 + 2] = _v4.z;
                    rows[68 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_18 = 0; c_18 < 4; c_18++) {
            rows[72 + c_18] = -0.0f;
        }
        if (g + 144 < G) {
            long long off_18 = (long long)(g + 144) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_18 + 0);
                    rows[72 + 0] = _v4.x;
                    rows[72 + 1] = _v4.y;
                    rows[72 + 2] = _v4.z;
                    rows[72 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_18 + 0);
                    rows[72 + 0] = _v4.x;
                    rows[72 + 1] = _v4.y;
                    rows[72 + 2] = _v4.z;
                    rows[72 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_19 = 0; c_19 < 4; c_19++) {
            rows[76 + c_19] = -0.0f;
        }
        if (g + 152 < G) {
            long long off_19 = (long long)(g + 152) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_19 + 0);
                    rows[76 + 0] = _v4.x;
                    rows[76 + 1] = _v4.y;
                    rows[76 + 2] = _v4.z;
                    rows[76 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_19 + 0);
                    rows[76 + 0] = _v4.x;
                    rows[76 + 1] = _v4.y;
                    rows[76 + 2] = _v4.z;
                    rows[76 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_20 = 0; c_20 < 4; c_20++) {
            rows[80 + c_20] = -0.0f;
        }
        if (g + 160 < G) {
            long long off_20 = (long long)(g + 160) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_20 + 0);
                    rows[80 + 0] = _v4.x;
                    rows[80 + 1] = _v4.y;
                    rows[80 + 2] = _v4.z;
                    rows[80 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_20 + 0);
                    rows[80 + 0] = _v4.x;
                    rows[80 + 1] = _v4.y;
                    rows[80 + 2] = _v4.z;
                    rows[80 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_21 = 0; c_21 < 4; c_21++) {
            rows[84 + c_21] = -0.0f;
        }
        if (g + 168 < G) {
            long long off_21 = (long long)(g + 168) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_21 + 0);
                    rows[84 + 0] = _v4.x;
                    rows[84 + 1] = _v4.y;
                    rows[84 + 2] = _v4.z;
                    rows[84 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_21 + 0);
                    rows[84 + 0] = _v4.x;
                    rows[84 + 1] = _v4.y;
                    rows[84 + 2] = _v4.z;
                    rows[84 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_22 = 0; c_22 < 4; c_22++) {
            rows[88 + c_22] = -0.0f;
        }
        if (g + 176 < G) {
            long long off_22 = (long long)(g + 176) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_22 + 0);
                    rows[88 + 0] = _v4.x;
                    rows[88 + 1] = _v4.y;
                    rows[88 + 2] = _v4.z;
                    rows[88 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_22 + 0);
                    rows[88 + 0] = _v4.x;
                    rows[88 + 1] = _v4.y;
                    rows[88 + 2] = _v4.z;
                    rows[88 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_23 = 0; c_23 < 4; c_23++) {
            rows[92 + c_23] = -0.0f;
        }
        if (g + 184 < G) {
            long long off_23 = (long long)(g + 184) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_23 + 0);
                    rows[92 + 0] = _v4.x;
                    rows[92 + 1] = _v4.y;
                    rows[92 + 2] = _v4.z;
                    rows[92 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_23 + 0);
                    rows[92 + 0] = _v4.x;
                    rows[92 + 1] = _v4.y;
                    rows[92 + 2] = _v4.z;
                    rows[92 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_24 = 0; c_24 < 4; c_24++) {
            rows[96 + c_24] = -0.0f;
        }
        if (g + 192 < G) {
            long long off_24 = (long long)(g + 192) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_24 + 0);
                    rows[96 + 0] = _v4.x;
                    rows[96 + 1] = _v4.y;
                    rows[96 + 2] = _v4.z;
                    rows[96 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_24 + 0);
                    rows[96 + 0] = _v4.x;
                    rows[96 + 1] = _v4.y;
                    rows[96 + 2] = _v4.z;
                    rows[96 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_25 = 0; c_25 < 4; c_25++) {
            rows[100 + c_25] = -0.0f;
        }
        if (g + 200 < G) {
            long long off_25 = (long long)(g + 200) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_25 + 0);
                    rows[100 + 0] = _v4.x;
                    rows[100 + 1] = _v4.y;
                    rows[100 + 2] = _v4.z;
                    rows[100 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_25 + 0);
                    rows[100 + 0] = _v4.x;
                    rows[100 + 1] = _v4.y;
                    rows[100 + 2] = _v4.z;
                    rows[100 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_26 = 0; c_26 < 4; c_26++) {
            rows[104 + c_26] = -0.0f;
        }
        if (g + 208 < G) {
            long long off_26 = (long long)(g + 208) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_26 + 0);
                    rows[104 + 0] = _v4.x;
                    rows[104 + 1] = _v4.y;
                    rows[104 + 2] = _v4.z;
                    rows[104 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_26 + 0);
                    rows[104 + 0] = _v4.x;
                    rows[104 + 1] = _v4.y;
                    rows[104 + 2] = _v4.z;
                    rows[104 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_27 = 0; c_27 < 4; c_27++) {
            rows[108 + c_27] = -0.0f;
        }
        if (g + 216 < G) {
            long long off_27 = (long long)(g + 216) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_27 + 0);
                    rows[108 + 0] = _v4.x;
                    rows[108 + 1] = _v4.y;
                    rows[108 + 2] = _v4.z;
                    rows[108 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_27 + 0);
                    rows[108 + 0] = _v4.x;
                    rows[108 + 1] = _v4.y;
                    rows[108 + 2] = _v4.z;
                    rows[108 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_28 = 0; c_28 < 4; c_28++) {
            rows[112 + c_28] = -0.0f;
        }
        if (g + 224 < G) {
            long long off_28 = (long long)(g + 224) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_28 + 0);
                    rows[112 + 0] = _v4.x;
                    rows[112 + 1] = _v4.y;
                    rows[112 + 2] = _v4.z;
                    rows[112 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_28 + 0);
                    rows[112 + 0] = _v4.x;
                    rows[112 + 1] = _v4.y;
                    rows[112 + 2] = _v4.z;
                    rows[112 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_29 = 0; c_29 < 4; c_29++) {
            rows[116 + c_29] = -0.0f;
        }
        if (g + 232 < G) {
            long long off_29 = (long long)(g + 232) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_29 + 0);
                    rows[116 + 0] = _v4.x;
                    rows[116 + 1] = _v4.y;
                    rows[116 + 2] = _v4.z;
                    rows[116 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_29 + 0);
                    rows[116 + 0] = _v4.x;
                    rows[116 + 1] = _v4.y;
                    rows[116 + 2] = _v4.z;
                    rows[116 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_30 = 0; c_30 < 4; c_30++) {
            rows[120 + c_30] = -0.0f;
        }
        if (g + 240 < G) {
            long long off_30 = (long long)(g + 240) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_30 + 0);
                    rows[120 + 0] = _v4.x;
                    rows[120 + 1] = _v4.y;
                    rows[120 + 2] = _v4.z;
                    rows[120 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_30 + 0);
                    rows[120 + 0] = _v4.x;
                    rows[120 + 1] = _v4.y;
                    rows[120 + 2] = _v4.z;
                    rows[120 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_31 = 0; c_31 < 4; c_31++) {
            rows[124 + c_31] = -0.0f;
        }
        if (g + 248 < G) {
            long long off_31 = (long long)(g + 248) * 7168ll + (long long)column;
            if (is_norm == 0) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dw_rows + off_31 + 0);
                    rows[124 + 0] = _v4.x;
                    rows[124 + 1] = _v4.y;
                    rows[124 + 2] = _v4.z;
                    rows[124 + 3] = _v4.w;
                }
            } else {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(dnorm_w_rows + off_31 + 0);
                    rows[124 + 0] = _v4.x;
                    rows[124 + 1] = _v4.y;
                    rows[124 + 2] = _v4.z;
                    rows[124 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int c_32 = 0; c_32 < 4; c_32++) {
            float _add_64;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_64) : "f"(acc[c_32]), "f"(rows[c_32]));
            acc[c_32] = _add_64;
        }
        #pragma unroll
        for (int c_33 = 0; c_33 < 4; c_33++) {
            float _add_65;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_65) : "f"(acc[c_33]), "f"(rows[4 + c_33]));
            acc[c_33] = _add_65;
        }
        #pragma unroll
        for (int c_34 = 0; c_34 < 4; c_34++) {
            float _add_66;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_66) : "f"(acc[c_34]), "f"(rows[8 + c_34]));
            acc[c_34] = _add_66;
        }
        #pragma unroll
        for (int c_35 = 0; c_35 < 4; c_35++) {
            float _add_67;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_67) : "f"(acc[c_35]), "f"(rows[12 + c_35]));
            acc[c_35] = _add_67;
        }
        #pragma unroll
        for (int c_36 = 0; c_36 < 4; c_36++) {
            float _add_68;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_68) : "f"(acc[c_36]), "f"(rows[16 + c_36]));
            acc[c_36] = _add_68;
        }
        #pragma unroll
        for (int c_37 = 0; c_37 < 4; c_37++) {
            float _add_69;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_69) : "f"(acc[c_37]), "f"(rows[20 + c_37]));
            acc[c_37] = _add_69;
        }
        #pragma unroll
        for (int c_38 = 0; c_38 < 4; c_38++) {
            float _add_70;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_70) : "f"(acc[c_38]), "f"(rows[24 + c_38]));
            acc[c_38] = _add_70;
        }
        #pragma unroll
        for (int c_39 = 0; c_39 < 4; c_39++) {
            float _add_71;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_71) : "f"(acc[c_39]), "f"(rows[28 + c_39]));
            acc[c_39] = _add_71;
        }
        #pragma unroll
        for (int c_40 = 0; c_40 < 4; c_40++) {
            float _add_72;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_72) : "f"(acc[c_40]), "f"(rows[32 + c_40]));
            acc[c_40] = _add_72;
        }
        #pragma unroll
        for (int c_41 = 0; c_41 < 4; c_41++) {
            float _add_73;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_73) : "f"(acc[c_41]), "f"(rows[36 + c_41]));
            acc[c_41] = _add_73;
        }
        #pragma unroll
        for (int c_42 = 0; c_42 < 4; c_42++) {
            float _add_74;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_74) : "f"(acc[c_42]), "f"(rows[40 + c_42]));
            acc[c_42] = _add_74;
        }
        #pragma unroll
        for (int c_43 = 0; c_43 < 4; c_43++) {
            float _add_75;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_75) : "f"(acc[c_43]), "f"(rows[44 + c_43]));
            acc[c_43] = _add_75;
        }
        #pragma unroll
        for (int c_44 = 0; c_44 < 4; c_44++) {
            float _add_76;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_76) : "f"(acc[c_44]), "f"(rows[48 + c_44]));
            acc[c_44] = _add_76;
        }
        #pragma unroll
        for (int c_45 = 0; c_45 < 4; c_45++) {
            float _add_77;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_77) : "f"(acc[c_45]), "f"(rows[52 + c_45]));
            acc[c_45] = _add_77;
        }
        #pragma unroll
        for (int c_46 = 0; c_46 < 4; c_46++) {
            float _add_78;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_78) : "f"(acc[c_46]), "f"(rows[56 + c_46]));
            acc[c_46] = _add_78;
        }
        #pragma unroll
        for (int c_47 = 0; c_47 < 4; c_47++) {
            float _add_79;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_79) : "f"(acc[c_47]), "f"(rows[60 + c_47]));
            acc[c_47] = _add_79;
        }
        #pragma unroll
        for (int c_48 = 0; c_48 < 4; c_48++) {
            float _add_80;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_80) : "f"(acc[c_48]), "f"(rows[64 + c_48]));
            acc[c_48] = _add_80;
        }
        #pragma unroll
        for (int c_49 = 0; c_49 < 4; c_49++) {
            float _add_81;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_81) : "f"(acc[c_49]), "f"(rows[68 + c_49]));
            acc[c_49] = _add_81;
        }
        #pragma unroll
        for (int c_50 = 0; c_50 < 4; c_50++) {
            float _add_82;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_82) : "f"(acc[c_50]), "f"(rows[72 + c_50]));
            acc[c_50] = _add_82;
        }
        #pragma unroll
        for (int c_51 = 0; c_51 < 4; c_51++) {
            float _add_83;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_83) : "f"(acc[c_51]), "f"(rows[76 + c_51]));
            acc[c_51] = _add_83;
        }
        #pragma unroll
        for (int c_52 = 0; c_52 < 4; c_52++) {
            float _add_84;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_84) : "f"(acc[c_52]), "f"(rows[80 + c_52]));
            acc[c_52] = _add_84;
        }
        #pragma unroll
        for (int c_53 = 0; c_53 < 4; c_53++) {
            float _add_85;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_85) : "f"(acc[c_53]), "f"(rows[84 + c_53]));
            acc[c_53] = _add_85;
        }
        #pragma unroll
        for (int c_54 = 0; c_54 < 4; c_54++) {
            float _add_86;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_86) : "f"(acc[c_54]), "f"(rows[88 + c_54]));
            acc[c_54] = _add_86;
        }
        #pragma unroll
        for (int c_55 = 0; c_55 < 4; c_55++) {
            float _add_87;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_87) : "f"(acc[c_55]), "f"(rows[92 + c_55]));
            acc[c_55] = _add_87;
        }
        #pragma unroll
        for (int c_56 = 0; c_56 < 4; c_56++) {
            float _add_88;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_88) : "f"(acc[c_56]), "f"(rows[96 + c_56]));
            acc[c_56] = _add_88;
        }
        #pragma unroll
        for (int c_57 = 0; c_57 < 4; c_57++) {
            float _add_89;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_89) : "f"(acc[c_57]), "f"(rows[100 + c_57]));
            acc[c_57] = _add_89;
        }
        #pragma unroll
        for (int c_58 = 0; c_58 < 4; c_58++) {
            float _add_90;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_90) : "f"(acc[c_58]), "f"(rows[104 + c_58]));
            acc[c_58] = _add_90;
        }
        #pragma unroll
        for (int c_59 = 0; c_59 < 4; c_59++) {
            float _add_91;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_91) : "f"(acc[c_59]), "f"(rows[108 + c_59]));
            acc[c_59] = _add_91;
        }
        #pragma unroll
        for (int c_60 = 0; c_60 < 4; c_60++) {
            float _add_92;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_92) : "f"(acc[c_60]), "f"(rows[112 + c_60]));
            acc[c_60] = _add_92;
        }
        #pragma unroll
        for (int c_61 = 0; c_61 < 4; c_61++) {
            float _add_93;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_93) : "f"(acc[c_61]), "f"(rows[116 + c_61]));
            acc[c_61] = _add_93;
        }
        #pragma unroll
        for (int c_62 = 0; c_62 < 4; c_62++) {
            float _add_94;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_94) : "f"(acc[c_62]), "f"(rows[120 + c_62]));
            acc[c_62] = _add_94;
        }
        #pragma unroll
        for (int c_63 = 0; c_63 < 4; c_63++) {
            float _add_95;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_95) : "f"(acc[c_63]), "f"(rows[124 + c_63]));
            acc[c_63] = _add_95;
        }
    }
    #pragma unroll
    for (int c_64 = 0; c_64 < 4; c_64++) {
        sums[slice_ * 64 + quad * 4 + c_64] = acc[c_64];
    }
    __syncthreads();
    if (slice_ == 0) {
        alignas(8) float out[4];
        #pragma unroll
        for (int c_65 = 0; c_65 < 4; c_65++) {
            float s01;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(s01) : "f"(sums[quad * 4 + c_65]), "f"(sums[64 + quad * 4 + c_65]));
            float s23;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(s23) : "f"(sums[128 + quad * 4 + c_65]), "f"(sums[192 + quad * 4 + c_65]));
            float s45;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(s45) : "f"(sums[256 + quad * 4 + c_65]), "f"(sums[320 + quad * 4 + c_65]));
            float s67;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(s67) : "f"(sums[384 + quad * 4 + c_65]), "f"(sums[448 + quad * 4 + c_65]));
            float _add_97;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_97) : "f"(s01), "f"(s23));
            float _add_98;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_98) : "f"(s45), "f"(s67));
            float _add_96;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_96) : "f"(_add_97), "f"(_add_98));
            out[c_65] = _add_96;
        }
        if (is_norm == 0) {
            {
                float4 _v4 = make_float4(out[0 + 0], out[0 + 1], out[0 + 2], out[0 + 3]);
                *reinterpret_cast<float4*>((dw + (long long)column) + 0) = _v4;
            }
        } else {
            {
                float4 _v4 = make_float4(out[0 + 0], out[0 + 1], out[0 + 2], out[0 + 3]);
                *reinterpret_cast<float4*>((dnorm_w + (long long)column) + 0) = _v4;
            }
        }
    }
}

} // extern "C"
