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


__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256) void
kernel_cake_lm_head_loss_16ad7c2d5bbc9f682ad7(__nv_bfloat16* __restrict__ Z, float* __restrict__ ROWS, long long* __restrict__ LAB, __nv_bfloat16* __restrict__ X, float* __restrict__ DXA, float* __restrict__ grad, __nv_bfloat16* __restrict__ DW, __nv_bfloat16* __restrict__ DX, int V, int T, int ldx, int dw_blocks)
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
    float* dzs = reinterpret_cast<float*>(smem_raw + 0);
    const int dzs_addr = smem + 0;
    float* rls = reinterpret_cast<float*>(smem_raw + 512);
    const int rls_addr = smem + 512;

    // === Task calls (declaration order) ===
    float g = grad[0];
    if (bid < dw_blocks) {
        int v0 = bid * 32;
        if (tid < 128) {
            int r = tid / 4;
            int t = tid % 4;
            float dz = 0.0f;
            float rl = 0.0f;
            if (t < T) {
                if (v0 + r < V) {
                    long long y = LAB[t];
                    if (y >= 0ll) {
                        float lse = ROWS[2 * t];
                        float dt = ROWS[2 * t + 1];
                        float zf = (float)Z[(unsigned long long)t * (unsigned long long)V + (unsigned long long)(v0 + r)];
                        float p = expf(zf - lse);
                        float hot = 0.0f;
                        if ((long long)(v0 + r) == y) {
                            hot = 1.0f;
                        }
                        float s = dt * (hot - p);
                        if (hot != 0.0f) {
                            float _sub_0;
                            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_0) : "f"(1.0f), "f"(p));
                            s = mul_f32_rn_noftz(dt, _sub_0);
                            float lr_hi = (float)(__nv_bfloat16)s;
                            float _abs_1;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_1) : "f"(lr_hi));
                            float _sub_2;
                            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_2) : "f"(s), "f"(lr_hi));
                            float lr_r = ((_abs_1 <= 3.4028235e+38f) ? _sub_2 : 0.0f);
                            rl = lr_r;
                        }
                        dz = (float)(__nv_bfloat16)s;
                    }
                }
            }
            dzs[tid] = dz;
            rls[tid] = rl;
        }
        __syncthreads();
        int live[4];
        float xf[96];
        #pragma unroll
        for (int t_1 = 0; t_1 < 4; t_1++) {
            live[t_1] = 0;
            if (t_1 < T) {
                if (LAB[t_1] >= 0ll) {
                    live[t_1] = 1;
                }
            }
            if (live[t_1] != 0) {
                #pragma unroll
                for (int j = 0; j < 3; j++) {
                    unsigned int xw[4];
                    {
                        uint4 _uv4_3 = *reinterpret_cast<const uint4*>(X + ((unsigned long long)t_1 * (unsigned long long)ldx + (unsigned long long)(tid + 256 * j) * 8ull) + 0);
                        xw[0 + 0] = _uv4_3.x;
                        xw[0 + 1] = _uv4_3.y;
                        xw[0 + 2] = _uv4_3.z;
                        xw[0 + 3] = _uv4_3.w;
                    }
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        xf[(t_1 * 3 + j) * 8 + 2 * e] = __uint_as_float(xw[e] << 16);
                        xf[(t_1 * 3 + j) * 8 + 2 * e + 1] = __uint_as_float(xw[e] & 4294901760u);
                    }
                }
            }
        }
        #pragma unroll 4
        for (int r_1 = 0; r_1 < 32; r_1++) {
            if (v0 + r_1 < V) {
                #pragma unroll
                for (int j_1 = 0; j_1 < 3; j_1++) {
                    float o[8];
                    #pragma unroll
                    for (int e_1 = 0; e_1 < 8; e_1++) {
                        o[e_1] = 0.0f;
                    }
                    #pragma unroll
                    for (int t_2 = 0; t_2 < 4; t_2++) {
                        if (live[t_2] != 0) {
                            float dzt = dzs[r_1 * 4 + t_2];
                            float2 dz2 = make_float2(dzt, dzt);
                            #pragma unroll
                            for (int e_2 = 0; e_2 < 4; e_2++) {
                                float2 x2 = make_float2(xf[(t_2 * 3 + j_1) * 8 + 2 * e_2], xf[(t_2 * 3 + j_1) * 8 + 2 * e_2 + 1]);
                                if (t_2 == 0) {
                                    float2 o2;
                                    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&o2) : "l"(*(const unsigned long long*)&dz2), "l"(*(const unsigned long long*)&x2));
                                    o[2 * e_2] = o2.x;
                                    o[2 * e_2 + 1] = o2.y;
                                } else {
                                    float2 f2 = fma_f32x2_rn_noftz(dz2, x2, make_float2(o[2 * e_2], o[2 * e_2 + 1]));
                                    o[2 * e_2] = f2.x;
                                    o[2 * e_2 + 1] = f2.y;
                                }
                            }
                        }
                    }
                    float2 g2 = make_float2(g, g);
                    #pragma unroll
                    for (int e_3 = 0; e_3 < 4; e_3++) {
                        float2 _f32x2_mul_a_4 = make_float2(o[2 * e_3], o[2 * e_3 + 1]);
                        float2 og;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&og) : "l"(*(const unsigned long long*)&_f32x2_mul_a_4), "l"(*(const unsigned long long*)&g2));
                        o[2 * e_3] = og.x;
                        o[2 * e_3 + 1] = og.y;
                    }
                    unsigned int packed[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o[_lp*2 + 0], o[_lp*2+1 + 0]));
                        packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o[_lp*2 + 2], o[_lp*2+1 + 2]));
                        packed[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o[_lp*2 + 4], o[_lp*2+1 + 4]));
                        packed[_lp + 2] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o[_lp*2 + 6], o[_lp*2+1 + 6]));
                        packed[_lp + 3] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(DW + ((unsigned long long)(v0 + r_1) * 6144ull + (unsigned long long)(tid + 256 * j_1) * 8ull))[0] = reinterpret_cast<int4*>(packed)[0];
                }
            }
        }
        int lrow[4];
        int fold_rows = 0;
        #pragma unroll
        for (int t_3 = 0; t_3 < 4; t_3++) {
            lrow[t_3] = -1;
            if (live[t_3] != 0) {
                long long yt = LAB[t_3];
                if (yt >= (long long)v0) {
                    if (yt < (long long)(v0 + 32)) {
                        if (yt < (long long)V) {
                            lrow[t_3] = (int)(yt - (long long)v0);
                            fold_rows = fold_rows | 1 << lrow[t_3];
                        }
                    }
                }
            }
        }
        if (fold_rows != 0) {
            #pragma unroll 1
            for (int r_2 = 0; r_2 < 32; r_2++) {
                if ((fold_rows >> r_2 & 1) != 0) {
                    #pragma unroll 1
                    for (int j_2 = 0; j_2 < 3; j_2++) {
                        float lv_x[32];
                        #pragma unroll
                        for (int t_4 = 0; t_4 < 4; t_4++) {
                            if (live[t_4] != 0) {
                                unsigned int lv_w[4];
                                {
                                    uint4 _uv4_5 = *reinterpret_cast<const uint4*>(X + ((unsigned long long)t_4 * (unsigned long long)ldx + (unsigned long long)(tid + 256 * j_2) * 8ull) + 0);
                                    lv_w[0 + 0] = _uv4_5.x;
                                    lv_w[0 + 1] = _uv4_5.y;
                                    lv_w[0 + 2] = _uv4_5.z;
                                    lv_w[0 + 3] = _uv4_5.w;
                                }
                                #pragma unroll
                                for (int e_4 = 0; e_4 < 4; e_4++) {
                                    lv_x[t_4 * 8 + 2 * e_4] = __uint_as_float(lv_w[e_4] << 16);
                                    lv_x[t_4 * 8 + 2 * e_4 + 1] = __uint_as_float(lv_w[e_4] & 4294901760u);
                                }
                            }
                        }
                        float lv_o[8];
                        #pragma unroll
                        for (int e_5 = 0; e_5 < 8; e_5++) {
                            lv_o[e_5] = 0.0f;
                        }
                        #pragma unroll
                        for (int t_5 = 0; t_5 < 4; t_5++) {
                            if (live[t_5] != 0) {
                                float lv_dzt = dzs[r_2 * 4 + t_5];
                                float2 lv_dz2 = make_float2(lv_dzt, lv_dzt);
                                #pragma unroll
                                for (int e_6 = 0; e_6 < 4; e_6++) {
                                    float2 lv_x2 = make_float2(lv_x[t_5 * 8 + 2 * e_6], lv_x[t_5 * 8 + 2 * e_6 + 1]);
                                    if (t_5 == 0) {
                                        float2 lv_o2;
                                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&lv_o2) : "l"(*(const unsigned long long*)&lv_dz2), "l"(*(const unsigned long long*)&lv_x2));
                                        lv_o[2 * e_6] = lv_o2.x;
                                        lv_o[2 * e_6 + 1] = lv_o2.y;
                                    } else {
                                        float2 lv_f2 = fma_f32x2_rn_noftz(lv_dz2, lv_x2, make_float2(lv_o[2 * e_6], lv_o[2 * e_6 + 1]));
                                        lv_o[2 * e_6] = lv_f2.x;
                                        lv_o[2 * e_6 + 1] = lv_f2.y;
                                    }
                                }
                            }
                        }
                        int lf_fin[8];
                        float _abs_6;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_6) : "f"(lv_o[0]));
                        lf_fin[0] = ((_abs_6 <= 3.4028235e+38f) ? 1 : 0);
                        float _abs_7;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_7) : "f"(lv_o[1]));
                        lf_fin[1] = ((_abs_7 <= 3.4028235e+38f) ? 1 : 0);
                        float _abs_8;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_8) : "f"(lv_o[2]));
                        lf_fin[2] = ((_abs_8 <= 3.4028235e+38f) ? 1 : 0);
                        float _abs_9;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_9) : "f"(lv_o[3]));
                        lf_fin[3] = ((_abs_9 <= 3.4028235e+38f) ? 1 : 0);
                        float _abs_10;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_10) : "f"(lv_o[4]));
                        lf_fin[4] = ((_abs_10 <= 3.4028235e+38f) ? 1 : 0);
                        float _abs_11;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_11) : "f"(lv_o[5]));
                        lf_fin[5] = ((_abs_11 <= 3.4028235e+38f) ? 1 : 0);
                        float _abs_12;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_12) : "f"(lv_o[6]));
                        lf_fin[6] = ((_abs_12 <= 3.4028235e+38f) ? 1 : 0);
                        float _abs_13;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_13) : "f"(lv_o[7]));
                        lf_fin[7] = ((_abs_13 <= 3.4028235e+38f) ? 1 : 0);
                        if (lrow[0] == r_2) {
                            float lf_r_0 = rls[r_2 * 4];
                            if (lf_r_0 != 0.0f) {
                                float lf_x_0 = lv_x[0];
                                if (lf_fin[0] != 0) {
                                    if (lf_x_0 != 0.0f) {
                                        float _fma_14;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_14) : "f"(lf_r_0), "f"(lf_x_0), "f"(lv_o[0]));
                                        lv_o[0] = _fma_14;
                                    }
                                }
                                float lf_x_1 = lv_x[1];
                                if (lf_fin[1] != 0) {
                                    if (lf_x_1 != 0.0f) {
                                        float _fma_15;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_15) : "f"(lf_r_0), "f"(lf_x_1), "f"(lv_o[1]));
                                        lv_o[1] = _fma_15;
                                    }
                                }
                                float lf_x_2 = lv_x[2];
                                if (lf_fin[2] != 0) {
                                    if (lf_x_2 != 0.0f) {
                                        float _fma_16;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_16) : "f"(lf_r_0), "f"(lf_x_2), "f"(lv_o[2]));
                                        lv_o[2] = _fma_16;
                                    }
                                }
                                float lf_x_3 = lv_x[3];
                                if (lf_fin[3] != 0) {
                                    if (lf_x_3 != 0.0f) {
                                        float _fma_17;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_17) : "f"(lf_r_0), "f"(lf_x_3), "f"(lv_o[3]));
                                        lv_o[3] = _fma_17;
                                    }
                                }
                                float lf_x_4 = lv_x[4];
                                if (lf_fin[4] != 0) {
                                    if (lf_x_4 != 0.0f) {
                                        float _fma_18;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_18) : "f"(lf_r_0), "f"(lf_x_4), "f"(lv_o[4]));
                                        lv_o[4] = _fma_18;
                                    }
                                }
                                float lf_x_5 = lv_x[5];
                                if (lf_fin[5] != 0) {
                                    if (lf_x_5 != 0.0f) {
                                        float _fma_19;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_19) : "f"(lf_r_0), "f"(lf_x_5), "f"(lv_o[5]));
                                        lv_o[5] = _fma_19;
                                    }
                                }
                                float lf_x_6 = lv_x[6];
                                if (lf_fin[6] != 0) {
                                    if (lf_x_6 != 0.0f) {
                                        float _fma_20;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_20) : "f"(lf_r_0), "f"(lf_x_6), "f"(lv_o[6]));
                                        lv_o[6] = _fma_20;
                                    }
                                }
                                float lf_x_7 = lv_x[7];
                                if (lf_fin[7] != 0) {
                                    if (lf_x_7 != 0.0f) {
                                        float _fma_21;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_21) : "f"(lf_r_0), "f"(lf_x_7), "f"(lv_o[7]));
                                        lv_o[7] = _fma_21;
                                    }
                                }
                            }
                        }
                        if (lrow[1] == r_2) {
                            float lf_r_1 = rls[r_2 * 4 + 1];
                            if (lf_r_1 != 0.0f) {
                                float lf_x_8 = lv_x[8];
                                if (lf_fin[0] != 0) {
                                    if (lf_x_8 != 0.0f) {
                                        float _fma_22;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_22) : "f"(lf_r_1), "f"(lf_x_8), "f"(lv_o[0]));
                                        lv_o[0] = _fma_22;
                                    }
                                }
                                float lf_x_9 = lv_x[9];
                                if (lf_fin[1] != 0) {
                                    if (lf_x_9 != 0.0f) {
                                        float _fma_23;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_23) : "f"(lf_r_1), "f"(lf_x_9), "f"(lv_o[1]));
                                        lv_o[1] = _fma_23;
                                    }
                                }
                                float lf_x_10 = lv_x[10];
                                if (lf_fin[2] != 0) {
                                    if (lf_x_10 != 0.0f) {
                                        float _fma_24;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_24) : "f"(lf_r_1), "f"(lf_x_10), "f"(lv_o[2]));
                                        lv_o[2] = _fma_24;
                                    }
                                }
                                float lf_x_11 = lv_x[11];
                                if (lf_fin[3] != 0) {
                                    if (lf_x_11 != 0.0f) {
                                        float _fma_25;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_25) : "f"(lf_r_1), "f"(lf_x_11), "f"(lv_o[3]));
                                        lv_o[3] = _fma_25;
                                    }
                                }
                                float lf_x_12 = lv_x[12];
                                if (lf_fin[4] != 0) {
                                    if (lf_x_12 != 0.0f) {
                                        float _fma_26;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_26) : "f"(lf_r_1), "f"(lf_x_12), "f"(lv_o[4]));
                                        lv_o[4] = _fma_26;
                                    }
                                }
                                float lf_x_13 = lv_x[13];
                                if (lf_fin[5] != 0) {
                                    if (lf_x_13 != 0.0f) {
                                        float _fma_27;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_27) : "f"(lf_r_1), "f"(lf_x_13), "f"(lv_o[5]));
                                        lv_o[5] = _fma_27;
                                    }
                                }
                                float lf_x_14 = lv_x[14];
                                if (lf_fin[6] != 0) {
                                    if (lf_x_14 != 0.0f) {
                                        float _fma_28;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_28) : "f"(lf_r_1), "f"(lf_x_14), "f"(lv_o[6]));
                                        lv_o[6] = _fma_28;
                                    }
                                }
                                float lf_x_15 = lv_x[15];
                                if (lf_fin[7] != 0) {
                                    if (lf_x_15 != 0.0f) {
                                        float _fma_29;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_29) : "f"(lf_r_1), "f"(lf_x_15), "f"(lv_o[7]));
                                        lv_o[7] = _fma_29;
                                    }
                                }
                            }
                        }
                        if (lrow[2] == r_2) {
                            float lf_r_2 = rls[r_2 * 4 + 2];
                            if (lf_r_2 != 0.0f) {
                                float lf_x_16 = lv_x[16];
                                if (lf_fin[0] != 0) {
                                    if (lf_x_16 != 0.0f) {
                                        float _fma_30;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_30) : "f"(lf_r_2), "f"(lf_x_16), "f"(lv_o[0]));
                                        lv_o[0] = _fma_30;
                                    }
                                }
                                float lf_x_17 = lv_x[17];
                                if (lf_fin[1] != 0) {
                                    if (lf_x_17 != 0.0f) {
                                        float _fma_31;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_31) : "f"(lf_r_2), "f"(lf_x_17), "f"(lv_o[1]));
                                        lv_o[1] = _fma_31;
                                    }
                                }
                                float lf_x_18 = lv_x[18];
                                if (lf_fin[2] != 0) {
                                    if (lf_x_18 != 0.0f) {
                                        float _fma_32;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_32) : "f"(lf_r_2), "f"(lf_x_18), "f"(lv_o[2]));
                                        lv_o[2] = _fma_32;
                                    }
                                }
                                float lf_x_19 = lv_x[19];
                                if (lf_fin[3] != 0) {
                                    if (lf_x_19 != 0.0f) {
                                        float _fma_33;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_33) : "f"(lf_r_2), "f"(lf_x_19), "f"(lv_o[3]));
                                        lv_o[3] = _fma_33;
                                    }
                                }
                                float lf_x_20 = lv_x[20];
                                if (lf_fin[4] != 0) {
                                    if (lf_x_20 != 0.0f) {
                                        float _fma_34;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_34) : "f"(lf_r_2), "f"(lf_x_20), "f"(lv_o[4]));
                                        lv_o[4] = _fma_34;
                                    }
                                }
                                float lf_x_21 = lv_x[21];
                                if (lf_fin[5] != 0) {
                                    if (lf_x_21 != 0.0f) {
                                        float _fma_35;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_35) : "f"(lf_r_2), "f"(lf_x_21), "f"(lv_o[5]));
                                        lv_o[5] = _fma_35;
                                    }
                                }
                                float lf_x_22 = lv_x[22];
                                if (lf_fin[6] != 0) {
                                    if (lf_x_22 != 0.0f) {
                                        float _fma_36;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_36) : "f"(lf_r_2), "f"(lf_x_22), "f"(lv_o[6]));
                                        lv_o[6] = _fma_36;
                                    }
                                }
                                float lf_x_23 = lv_x[23];
                                if (lf_fin[7] != 0) {
                                    if (lf_x_23 != 0.0f) {
                                        float _fma_37;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_37) : "f"(lf_r_2), "f"(lf_x_23), "f"(lv_o[7]));
                                        lv_o[7] = _fma_37;
                                    }
                                }
                            }
                        }
                        if (lrow[3] == r_2) {
                            float lf_r_3 = rls[r_2 * 4 + 3];
                            if (lf_r_3 != 0.0f) {
                                float lf_x_24 = lv_x[24];
                                if (lf_fin[0] != 0) {
                                    if (lf_x_24 != 0.0f) {
                                        float _fma_38;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_38) : "f"(lf_r_3), "f"(lf_x_24), "f"(lv_o[0]));
                                        lv_o[0] = _fma_38;
                                    }
                                }
                                float lf_x_25 = lv_x[25];
                                if (lf_fin[1] != 0) {
                                    if (lf_x_25 != 0.0f) {
                                        float _fma_39;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_39) : "f"(lf_r_3), "f"(lf_x_25), "f"(lv_o[1]));
                                        lv_o[1] = _fma_39;
                                    }
                                }
                                float lf_x_26 = lv_x[26];
                                if (lf_fin[2] != 0) {
                                    if (lf_x_26 != 0.0f) {
                                        float _fma_40;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_40) : "f"(lf_r_3), "f"(lf_x_26), "f"(lv_o[2]));
                                        lv_o[2] = _fma_40;
                                    }
                                }
                                float lf_x_27 = lv_x[27];
                                if (lf_fin[3] != 0) {
                                    if (lf_x_27 != 0.0f) {
                                        float _fma_41;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_41) : "f"(lf_r_3), "f"(lf_x_27), "f"(lv_o[3]));
                                        lv_o[3] = _fma_41;
                                    }
                                }
                                float lf_x_28 = lv_x[28];
                                if (lf_fin[4] != 0) {
                                    if (lf_x_28 != 0.0f) {
                                        float _fma_42;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_42) : "f"(lf_r_3), "f"(lf_x_28), "f"(lv_o[4]));
                                        lv_o[4] = _fma_42;
                                    }
                                }
                                float lf_x_29 = lv_x[29];
                                if (lf_fin[5] != 0) {
                                    if (lf_x_29 != 0.0f) {
                                        float _fma_43;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_43) : "f"(lf_r_3), "f"(lf_x_29), "f"(lv_o[5]));
                                        lv_o[5] = _fma_43;
                                    }
                                }
                                float lf_x_30 = lv_x[30];
                                if (lf_fin[6] != 0) {
                                    if (lf_x_30 != 0.0f) {
                                        float _fma_44;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_44) : "f"(lf_r_3), "f"(lf_x_30), "f"(lv_o[6]));
                                        lv_o[6] = _fma_44;
                                    }
                                }
                                float lf_x_31 = lv_x[31];
                                if (lf_fin[7] != 0) {
                                    if (lf_x_31 != 0.0f) {
                                        float _fma_45;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_45) : "f"(lf_r_3), "f"(lf_x_31), "f"(lv_o[7]));
                                        lv_o[7] = _fma_45;
                                    }
                                }
                            }
                        }
                        float2 lv_g2 = make_float2(g, g);
                        #pragma unroll
                        for (int e_7 = 0; e_7 < 4; e_7++) {
                            float2 _f32x2_mul_a_46 = make_float2(lv_o[2 * e_7], lv_o[2 * e_7 + 1]);
                            float2 lv_og;
                            asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&lv_og) : "l"(*(const unsigned long long*)&_f32x2_mul_a_46), "l"(*(const unsigned long long*)&lv_g2));
                            lv_o[2 * e_7] = lv_og.x;
                            lv_o[2 * e_7 + 1] = lv_og.y;
                        }
                        unsigned int lv_packed[4];
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(lv_o[_lp*2 + 0], lv_o[_lp*2+1 + 0]));
                            lv_packed[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(lv_o[_lp*2 + 2], lv_o[_lp*2+1 + 2]));
                            lv_packed[_lp + 1] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(lv_o[_lp*2 + 4], lv_o[_lp*2+1 + 4]));
                            lv_packed[_lp + 2] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(lv_o[_lp*2 + 6], lv_o[_lp*2+1 + 6]));
                            lv_packed[_lp + 3] = *(uint32_t*)&_bf2;
                        }
                        reinterpret_cast<int4*>(DW + ((unsigned long long)(v0 + r_2) * 6144ull + (unsigned long long)(tid + 256 * j_2) * 8ull))[0] = reinterpret_cast<int4*>(lv_packed)[0];
                    }
                }
            }
        }
    } else {
        int i = (bid - dw_blocks) * 256 + tid;
        if (i < T * 768) {
            float a0[4];
            float a1[4];
            {
                float4 _v4 = *reinterpret_cast<const float4*>(DXA + (unsigned long long)i * 8ull + 0);
                a0[0 + 0] = _v4.x;
                a0[0 + 1] = _v4.y;
                a0[0 + 2] = _v4.z;
                a0[0 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(DXA + ((unsigned long long)i * 8ull + 4ull) + 0);
                a1[0 + 0] = _v4.x;
                a1[0 + 1] = _v4.y;
                a1[0 + 2] = _v4.z;
                a1[0 + 3] = _v4.w;
            }
            float o_1[8];
            #pragma unroll
            for (int e_8 = 0; e_8 < 4; e_8++) {
                o_1[e_8] = a0[e_8] * g;
                o_1[e_8 + 4] = a1[e_8] * g;
            }
            unsigned int packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_1[_lp*2 + 0], o_1[_lp*2+1 + 0]));
                packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_1[_lp*2 + 2], o_1[_lp*2+1 + 2]));
                packed_1[_lp + 1] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_1[_lp*2 + 4], o_1[_lp*2+1 + 4]));
                packed_1[_lp + 2] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_1[_lp*2 + 6], o_1[_lp*2+1 + 6]));
                packed_1[_lp + 3] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(DX + (unsigned long long)i * 8ull)[0] = reinterpret_cast<int4*>(packed_1)[0];
        }
    }
}

} // extern "C"
