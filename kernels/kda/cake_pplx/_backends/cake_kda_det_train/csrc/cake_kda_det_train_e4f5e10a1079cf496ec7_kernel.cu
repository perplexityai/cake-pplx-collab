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

#define LAUNCH_MIN_BLOCKS 3

#include <math_constants.h>

__device__ __forceinline__ uint32_t elect_sync() {
    uint32_t pred = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred %%px;\n\t"
        "elect.sync _|%%px, %1;\n\t"
        "@%%px mov.s32 %0, 1;\n\t"
        "}\n"
        : "+r"(pred)
        : "r"(0xFFFFFFFF));
    return pred;
}


__device__ __forceinline__ void mbarrier_init(int mbar_addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
        :: "r"(mbar_addr), "r"(count) : "memory");
}



// CTA-local pipelines have short, resident producer/consumer edges.  Omitting
// suspendTimeHint keeps a miss on the lightweight TRYWAIT retry path; the
// explicit loop still makes this helper blocking until acquire succeeds.
__device__ __forceinline__ void mbarrier_wait(int mbar_addr, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%0], %1;\n\t"
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        ".reg .u32 WAIT_ADDR;\n\t"
        "mov.u32 WAIT_ADDR, %0;\n\t"
        "LAB_WAIT_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [WAIT_ADDR], %1, %2;\n\t"
        "@P1 bra.uni DONE_HINT;\n\t"
        "bra.uni LAB_WAIT_HINT;\n\t"
        "DONE_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}






__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mbar_addr, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(mbar_addr), "r"(bytes) : "memory");
}


__device__ __forceinline__ void tmem_st_x16_f32(int tmem_addr, const float* src) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32"
        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8,"
        "  %9, %10, %11, %12, %13, %14, %15, %16};"
        :: "r"(tmem_addr),
           "f"(src[0]),  "f"(src[1]),  "f"(src[2]),  "f"(src[3]),
           "f"(src[4]),  "f"(src[5]),  "f"(src[6]),  "f"(src[7]),
           "f"(src[8]),  "f"(src[9]),  "f"(src[10]), "f"(src[11]),
           "f"(src[12]), "f"(src[13]), "f"(src[14]), "f"(src[15]));
}



__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
    float2 r;
    asm("add.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 add_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 sub_f32x2(float2 a, float2 b) {
    float2 r;
    asm("sub.rn.ftz.f32x2 %0, %1, %2;"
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

__device__ __forceinline__ float2 fma_f32x2_rn_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}




__device__ __forceinline__ void tma_3d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tcgen05_commit(int mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
}



extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_kda_det_train_e4f5e10a1079cf496ec7(const __grid_constant__ CUtensorMap qn_tma, const __grid_constant__ CUtensorMap kn_tma, const __grid_constant__ CUtensorMap g, __nv_bfloat16* __restrict__ beta, int* __restrict__ chunk_bos, int* __restrict__ chunk_len, __nv_bfloat16* __restrict__ aqk_ext, __nv_bfloat16* __restrict__ akk_ext, __nv_bfloat16* __restrict__ aqk_int, __nv_bfloat16* __restrict__ akk_int, int num_heads, int num_qk_heads, int group, int write_ext, int write_int, float scale, float* __restrict__ gk_out, __nv_bfloat16* __restrict__ kb_out, __nv_bfloat16* __restrict__ kg_out, __nv_bfloat16* __restrict__ qg_out, __nv_bfloat16* __restrict__ v_new, int write_prep, __nv_bfloat16* __restrict__ q_raw, __nv_bfloat16* __restrict__ k_raw, __nv_bfloat16* __restrict__ qn_int, __nv_bfloat16* __restrict__ kn_int, __nv_bfloat16* __restrict__ qn, __nv_bfloat16* __restrict__ kn, float* __restrict__ qk_rstd, int num_tokens, int q_raw_row_stride, int q_raw_head_stride, int k_raw_row_stride, int k_raw_head_stride, int read_rstd, int write_rstd, int write_qkn, const __grid_constant__ CUtensorMap q_raw_tma, const __grid_constant__ CUtensorMap q_tile_tma, const __grid_constant__ CUtensorMap k_tile_tma)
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

    const int mbar_base = smem + 76288;
    #define ops_full_addr (mbar_base + 0)
    #define q_full_addr (mbar_base + 32)
    #define ring_empty_addr (mbar_base + 56)
    #define acc_done_addr (mbar_base + 72)
    #define hop_addr (mbar_base + 80)
    #define lvl1_done_addr (mbar_base + 88)
    #define lvl2_done_addr (mbar_base + 96)
    #define chain_done_addr (mbar_base + 104)
    #define raw_full_addr (mbar_base + 112)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    float* gk_p = reinterpret_cast<float*>(smem_raw + 0);
    const int gk_p_addr = smem + 0;
    __nv_bfloat16* k_p = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
    const int k_p_addr = smem + 32768;
    __nv_bfloat16* q_p = reinterpret_cast<__nv_bfloat16*>(smem_raw + 68608);
    const int q_p_addr = smem + 68608;
    float* b_ring = reinterpret_cast<float*>(smem_raw + 49152);
    const int b_ring_addr = smem + 49152;
    __nv_bfloat16* qr_p = reinterpret_cast<__nv_bfloat16*>(smem_raw + 49152);
    const int qr_p_addr = smem + 49152;
    float* l1_s = reinterpret_cast<float*>(smem_raw + 65536);
    const int l1_s_addr = smem + 65536;
    float* l2_s = reinterpret_cast<float*>(smem_raw + 66560);
    const int l2_s_addr = smem + 66560;
    float* l3_s = reinterpret_cast<float*>(smem_raw + 68608);
    const int l3_s_addr = smem + 68608;
    float* aii_s = reinterpret_cast<float*>(smem_raw + 71680);
    const int aii_s_addr = smem + 71680;
    float* xch_s = reinterpret_cast<float*>(smem_raw + 71680);
    const int xch_s_addr = smem + 71680;
    float* tot_s = reinterpret_cast<float*>(smem_raw + 75264);
    const int tot_s_addr = smem + 75264;
    float* beta_s = reinterpret_cast<float*>(smem_raw + 75776);
    const int beta_s_addr = smem + 75776;
    float* rq_s = reinterpret_cast<float*>(smem_raw + 76032);
    const int rq_s_addr = smem + 76032;

    // Kernel setup ops
    int chunk_s = blockIdx.x;
    int clen_s = chunk_len[chunk_s];
    int ext0_s = chunk_bos[chunk_s];
    if (clen_s == 0) {
        if (write_int != 0) {
            int tid_s = tid;
            alignas(8) float zero8[8];
            zero8[0] = 0.0f;
            zero8[1] = 0.0f;
            zero8[2] = 0.0f;
            zero8[3] = 0.0f;
            zero8[4] = 0.0f;
            zero8[5] = 0.0f;
            zero8[6] = 0.0f;
            zero8[7] = 0.0f;
            int head_s = blockIdx.y;
            long long pbase = ((long long)chunk_s * 64ll * (long long)num_heads + (long long)head_s) * 64ll;
            int prs = num_heads * 64;
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                int gi = r * 256 + tid_s;
                int prow = gi / 8;
                int pcol = (gi - prow * 8) * 8;
                long long pidx = pbase + (long long)(prow * prs) + (long long)pcol;
                alignas(8) unsigned int _packed_0[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8[_lp*2 + 0], zero8[_lp*2+1 + 0]));
                    _packed_0[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8[_lp*2 + 2], zero8[_lp*2+1 + 2]));
                    _packed_0[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8[_lp*2 + 4], zero8[_lp*2+1 + 4]));
                    _packed_0[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8[_lp*2 + 6], zero8[_lp*2+1 + 6]));
                    _packed_0[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(aqk_int + pidx)[0] = reinterpret_cast<int4*>(_packed_0)[0];
                alignas(8) unsigned int _packed_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8[_lp*2 + 0], zero8[_lp*2+1 + 0]));
                    _packed_1[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8[_lp*2 + 2], zero8[_lp*2+1 + 2]));
                    _packed_1[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8[_lp*2 + 4], zero8[_lp*2+1 + 4]));
                    _packed_1[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8[_lp*2 + 6], zero8[_lp*2+1 + 6]));
                    _packed_1[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(akk_int + pidx)[0] = reinterpret_cast<int4*>(_packed_1)[0];
            }
        }
        if (write_prep != 0) {
            int tid_p = tid;
            alignas(8) float pz8[8];
            pz8[0] = 0.0f;
            pz8[1] = 0.0f;
            pz8[2] = 0.0f;
            pz8[3] = 0.0f;
            pz8[4] = 0.0f;
            pz8[5] = 0.0f;
            pz8[6] = 0.0f;
            pz8[7] = 0.0f;
            int head_p = blockIdx.y;
            long long pbase_p = ((long long)chunk_s * 64ll * (long long)num_heads + (long long)head_p) * 128ll;
            int prs_p = num_heads * 128;
            #pragma unroll
            for (int r_1 = 0; r_1 < 4; r_1++) {
                int gi_p = r_1 * 256 + tid_p;
                int prow_p = gi_p / 16;
                int pcol_p = (gi_p - prow_p * 16) * 8;
                long long pidx_p = pbase_p + (long long)(prow_p * prs_p) + (long long)pcol_p;
                alignas(8) unsigned int _packed_2[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 0], pz8[_lp*2+1 + 0]));
                    _packed_2[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 2], pz8[_lp*2+1 + 2]));
                    _packed_2[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 4], pz8[_lp*2+1 + 4]));
                    _packed_2[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 6], pz8[_lp*2+1 + 6]));
                    _packed_2[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(kb_out + pidx_p)[0] = reinterpret_cast<int4*>(_packed_2)[0];
                alignas(8) unsigned int _packed_3[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 0], pz8[_lp*2+1 + 0]));
                    _packed_3[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 2], pz8[_lp*2+1 + 2]));
                    _packed_3[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 4], pz8[_lp*2+1 + 4]));
                    _packed_3[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 6], pz8[_lp*2+1 + 6]));
                    _packed_3[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(kg_out + pidx_p)[0] = reinterpret_cast<int4*>(_packed_3)[0];
                alignas(8) unsigned int _packed_4[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 0], pz8[_lp*2+1 + 0]));
                    _packed_4[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 2], pz8[_lp*2+1 + 2]));
                    _packed_4[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 4], pz8[_lp*2+1 + 4]));
                    _packed_4[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 6], pz8[_lp*2+1 + 6]));
                    _packed_4[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(qg_out + pidx_p)[0] = reinterpret_cast<int4*>(_packed_4)[0];
                alignas(8) unsigned int _packed_5[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 0], pz8[_lp*2+1 + 0]));
                    _packed_5[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 2], pz8[_lp*2+1 + 2]));
                    _packed_5[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 4], pz8[_lp*2+1 + 4]));
                    _packed_5[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pz8[_lp*2 + 6], pz8[_lp*2+1 + 6]));
                    _packed_5[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(v_new + pidx_p)[0] = reinterpret_cast<int4*>(_packed_5)[0];
            }
            if (tid_p < 32) {
                alignas(8) float pz4[4];
                pz4[0] = 0.0f;
                pz4[1] = 0.0f;
                pz4[2] = 0.0f;
                pz4[3] = 0.0f;
                long long gidx_p = pbase_p + (long long)(prs_p * 63) + (long long)(tid_p * 4);
                {
                    float4 _v4 = make_float4(pz4[0 + 0], pz4[0 + 1], pz4[0 + 2], pz4[0 + 3]);
                    *reinterpret_cast<float4*>((gk_out + gidx_p) + 0) = _v4;
                }
            }
        }
    }
    if (__syncthreads_and(clen_s == 0)) return;

    // Mbarrier init (15 barriers at smem_raw[76288..76408))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ops_pipe' ---
            // ops_full: 4 barriers, init_count=1
            mbarrier_init(smem + 76288, 1);
            mbarrier_init(smem + 76296, 1);
            mbarrier_init(smem + 76304, 1);
            mbarrier_init(smem + 76312, 1);
            // --- pipeline 'q_pipe' ---
            // q_full: 3 barriers, init_count=1
            mbarrier_init(smem + 76320, 1);
            mbarrier_init(smem + 76328, 1);
            mbarrier_init(smem + 76336, 1);
            // --- pipeline 'two' ---
            // ring_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 76344, 1);
            mbarrier_init(smem + 76352, 1);
            // --- pipeline 'one' ---
            // acc_done: 1 barriers, init_count=1
            mbarrier_init(smem + 76360, 1);
            // hop: 1 barriers, init_count=1
            mbarrier_init(smem + 76368, 1);
            // lvl1_done: 1 barriers, init_count=1
            mbarrier_init(smem + 76376, 1);
            // lvl2_done: 1 barriers, init_count=1
            mbarrier_init(smem + 76384, 1);
            // chain_done: 1 barriers, init_count=1
            mbarrier_init(smem + 76392, 1);
            // raw_full: 1 barriers, init_count=1
            mbarrier_init(smem + 76400, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (128 columns, 128 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 76408);
    if (warp == 0) {
        int _tmem_hold = smem + 76408;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(128) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_acc = taddr;

    // === Task calls (declaration order) ===
    int chunk = blockIdx.x;
    int head = blockIdx.y;
    int qk_head = head / group;
    int row0 = chunk * 64;
    int tid_0 = tid;
    int w = warp;
    int lane_1 = lane;
    int q4 = w % 4;
    int h4 = w / 4;
    int row_base = q4 * 32 << 16;
    int ext0_i = ext0_s;
    long long ext0 = (long long)ext0_i;
    int clen = clen_s;
    long long abase = (ext0 * (long long)num_heads + (long long)head) * 64ll;
    long long ibase = ((long long)row0 * (long long)num_heads + (long long)head) * 64ll;
    int ars = num_heads * 64;
    int l2n_lead = 0;
    if (head == qk_head * group) {
        l2n_lead = 1;
    }
    if (warp == 3) {
        if (elect_sync()) {
            mbarrier_arrive_expect_tx(raw_full_addr, 32768);
            tma_3d_gmem2smem(qr_p_addr, (&q_tile_tma), 0, qk_head, ext0_i, raw_full_addr);
            tma_3d_gmem2smem(k_p_addr, (&k_tile_tma), 0, qk_head, ext0_i, raw_full_addr);
            tma_3d_gmem2smem(qr_p_addr + 8192, (&q_tile_tma), 64, qk_head, ext0_i, raw_full_addr);
            tma_3d_gmem2smem(k_p_addr + 8192, (&k_tile_tma), 64, qk_head, ext0_i, raw_full_addr);
            mbarrier_arrive_expect_tx(ops_full_addr, 8192);
            tma_3d_gmem2smem(gk_p_addr, (&g), 0, head, ext0_i, ops_full_addr);
            mbarrier_arrive_expect_tx(ops_full_addr + 8, 8192);
            tma_3d_gmem2smem(gk_p_addr + 8192, (&g), 32, head, ext0_i, ops_full_addr + 8);
            mbarrier_arrive_expect_tx(ops_full_addr + 16, 8192);
            tma_3d_gmem2smem(gk_p_addr + 16384, (&g), 64, head, ext0_i, ops_full_addr + 16);
            mbarrier_arrive_expect_tx(ops_full_addr + 24, 8192);
            tma_3d_gmem2smem(gk_p_addr + 24576, (&g), 96, head, ext0_i, ops_full_addr + 24);
            mbarrier_arrive_expect_tx(q_full_addr, 1024);
            tma_3d_gmem2smem(q_p_addr, (&q_raw_tma), 0, qk_head, ext0_i, q_full_addr);
            mbarrier_arrive_expect_tx(q_full_addr + 8, 1024);
            tma_3d_gmem2smem(q_p_addr + 1024, (&q_raw_tma), 32, qk_head, ext0_i, q_full_addr + 8);
            mbarrier_arrive_expect_tx(q_full_addr + 16, 1024);
            tma_3d_gmem2smem(q_p_addr + 2048, (&q_raw_tma), 64, qk_head, ext0_i, q_full_addr + 16);
        }
    }
    alignas(8) float l2n_rin[8];
    if (read_rstd != 0) {
        int _min_0 = ((tid_0 >> 4) < (clen - 1) ? (tid_0 >> 4) : (clen - 1));
        l2n_rin[0] = qk_rstd[(0ll * (long long)num_tokens + (long long)(ext0_i + _min_0)) * (long long)num_qk_heads + (long long)qk_head];
        int _min_1 = ((tid_0 >> 4) < (clen - 1) ? (tid_0 >> 4) : (clen - 1));
        l2n_rin[4] = qk_rstd[(1ll * (long long)num_tokens + (long long)(ext0_i + _min_1)) * (long long)num_qk_heads + (long long)qk_head];
        int _min_2 = (((tid_0 >> 4) + 16) < (clen - 1) ? ((tid_0 >> 4) + 16) : (clen - 1));
        l2n_rin[1] = qk_rstd[(0ll * (long long)num_tokens + (long long)(ext0_i + _min_2)) * (long long)num_qk_heads + (long long)qk_head];
        int _min_3 = (((tid_0 >> 4) + 16) < (clen - 1) ? ((tid_0 >> 4) + 16) : (clen - 1));
        l2n_rin[5] = qk_rstd[(1ll * (long long)num_tokens + (long long)(ext0_i + _min_3)) * (long long)num_qk_heads + (long long)qk_head];
        int _min_4 = (((tid_0 >> 4) + 32) < (clen - 1) ? ((tid_0 >> 4) + 32) : (clen - 1));
        l2n_rin[2] = qk_rstd[(0ll * (long long)num_tokens + (long long)(ext0_i + _min_4)) * (long long)num_qk_heads + (long long)qk_head];
        int _min_5 = (((tid_0 >> 4) + 32) < (clen - 1) ? ((tid_0 >> 4) + 32) : (clen - 1));
        l2n_rin[6] = qk_rstd[(1ll * (long long)num_tokens + (long long)(ext0_i + _min_5)) * (long long)num_qk_heads + (long long)qk_head];
        int _min_6 = (((tid_0 >> 4) + 48) < (clen - 1) ? ((tid_0 >> 4) + 48) : (clen - 1));
        l2n_rin[3] = qk_rstd[(0ll * (long long)num_tokens + (long long)(ext0_i + _min_6)) * (long long)num_qk_heads + (long long)qk_head];
        int _min_7 = (((tid_0 >> 4) + 48) < (clen - 1) ? ((tid_0 >> 4) + 48) : (clen - 1));
        l2n_rin[7] = qk_rstd[(1ll * (long long)num_tokens + (long long)(ext0_i + _min_7)) * (long long)num_qk_heads + (long long)qk_head];
    }
    mbarrier_wait(raw_full_addr, 0);
    alignas(8) float l2n_x4[32];
    alignas(8) unsigned int l2n_w_0[4];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_0[(0) + 3]))
        : "r"((int)qr_p_addr + ((tid_0 & 15) >> 3) * 8192 + (tid_0 >> 4) * 128 + ((tid_0 & 15 & 7 ^ tid_0 >> 4 & 7) << 4)));
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        (&l2n_x4[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(l2n_w_0[_pair]) << 16);
        (&l2n_x4[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(l2n_w_0[_pair]) & 0xffff0000u);
    }
    alignas(8) unsigned int l2n_w_1[4];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_1[(0) + 3]))
        : "r"((int)qr_p_addr + ((tid_0 & 15) >> 3) * 8192 + ((tid_0 >> 4) + 16) * 128 + ((tid_0 & 15 & 7 ^ (tid_0 >> 4) + 16 & 7) << 4)));
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        (&l2n_x4[8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(l2n_w_1[_pair]) << 16);
        (&l2n_x4[8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(l2n_w_1[_pair]) & 0xffff0000u);
    }
    alignas(8) unsigned int l2n_w_2[4];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_2[(0) + 3]))
        : "r"((int)qr_p_addr + ((tid_0 & 15) >> 3) * 8192 + ((tid_0 >> 4) + 32) * 128 + ((tid_0 & 15 & 7 ^ (tid_0 >> 4) + 32 & 7) << 4)));
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        (&l2n_x4[16 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(l2n_w_2[_pair]) << 16);
        (&l2n_x4[16 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(l2n_w_2[_pair]) & 0xffff0000u);
    }
    alignas(8) unsigned int l2n_w_3[4];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_3[(0) + 3]))
        : "r"((int)qr_p_addr + ((tid_0 & 15) >> 3) * 8192 + ((tid_0 >> 4) + 48) * 128 + ((tid_0 & 15 & 7 ^ (tid_0 >> 4) + 48 & 7) << 4)));
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        (&l2n_x4[24 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(l2n_w_3[_pair]) << 16);
        (&l2n_x4[24 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(l2n_w_3[_pair]) & 0xffff0000u);
    }
    alignas(8) float l2n_r[4];
    if (read_rstd != 0) {
        l2n_r[0] = l2n_rin[0];
        l2n_r[1] = l2n_rin[1];
        l2n_r[2] = l2n_rin[2];
        l2n_r[3] = l2n_rin[3];
    } else {
        float2 _f32x2_mul_a_8 = make_float2(l2n_x4[0], l2n_x4[8]);
        float2 _f32x2_mul_b_9 = make_float2(l2n_x4[0], l2n_x4[8]);
        float2 l2n_s01;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_s01) : "l"(*(const unsigned long long*)&_f32x2_mul_a_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_9));
        float2 _f32x2_mul_a_10 = make_float2(l2n_x4[16], l2n_x4[24]);
        float2 _f32x2_mul_b_11 = make_float2(l2n_x4[16], l2n_x4[24]);
        float2 l2n_s23;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_s23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_11));
        l2n_s01 = fma_f32x2_rn_noftz(make_float2(l2n_x4[1], l2n_x4[9]), make_float2(l2n_x4[1], l2n_x4[9]), l2n_s01);
        l2n_s23 = fma_f32x2_rn_noftz(make_float2(l2n_x4[17], l2n_x4[25]), make_float2(l2n_x4[17], l2n_x4[25]), l2n_s23);
        l2n_s01 = fma_f32x2_rn_noftz(make_float2(l2n_x4[2], l2n_x4[10]), make_float2(l2n_x4[2], l2n_x4[10]), l2n_s01);
        l2n_s23 = fma_f32x2_rn_noftz(make_float2(l2n_x4[18], l2n_x4[26]), make_float2(l2n_x4[18], l2n_x4[26]), l2n_s23);
        l2n_s01 = fma_f32x2_rn_noftz(make_float2(l2n_x4[3], l2n_x4[11]), make_float2(l2n_x4[3], l2n_x4[11]), l2n_s01);
        l2n_s23 = fma_f32x2_rn_noftz(make_float2(l2n_x4[19], l2n_x4[27]), make_float2(l2n_x4[19], l2n_x4[27]), l2n_s23);
        l2n_s01 = fma_f32x2_rn_noftz(make_float2(l2n_x4[4], l2n_x4[12]), make_float2(l2n_x4[4], l2n_x4[12]), l2n_s01);
        l2n_s23 = fma_f32x2_rn_noftz(make_float2(l2n_x4[20], l2n_x4[28]), make_float2(l2n_x4[20], l2n_x4[28]), l2n_s23);
        l2n_s01 = fma_f32x2_rn_noftz(make_float2(l2n_x4[5], l2n_x4[13]), make_float2(l2n_x4[5], l2n_x4[13]), l2n_s01);
        l2n_s23 = fma_f32x2_rn_noftz(make_float2(l2n_x4[21], l2n_x4[29]), make_float2(l2n_x4[21], l2n_x4[29]), l2n_s23);
        l2n_s01 = fma_f32x2_rn_noftz(make_float2(l2n_x4[6], l2n_x4[14]), make_float2(l2n_x4[6], l2n_x4[14]), l2n_s01);
        l2n_s23 = fma_f32x2_rn_noftz(make_float2(l2n_x4[22], l2n_x4[30]), make_float2(l2n_x4[22], l2n_x4[30]), l2n_s23);
        l2n_s01 = fma_f32x2_rn_noftz(make_float2(l2n_x4[7], l2n_x4[15]), make_float2(l2n_x4[7], l2n_x4[15]), l2n_s01);
        l2n_s23 = fma_f32x2_rn_noftz(make_float2(l2n_x4[23], l2n_x4[31]), make_float2(l2n_x4[23], l2n_x4[31]), l2n_s23);
        float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01.x, 8);
        float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01.y, 8);
        l2n_s01 = add_f32x2_noftz(l2n_s01, make_float2(_shfl_xor_sync_12, _shfl_xor_sync_13));
        float _shfl_xor_sync_14 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23.x, 8);
        float _shfl_xor_sync_15 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23.y, 8);
        l2n_s23 = add_f32x2_noftz(l2n_s23, make_float2(_shfl_xor_sync_14, _shfl_xor_sync_15));
        float _shfl_xor_sync_16 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01.x, 4);
        float _shfl_xor_sync_17 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01.y, 4);
        l2n_s01 = add_f32x2_noftz(l2n_s01, make_float2(_shfl_xor_sync_16, _shfl_xor_sync_17));
        float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23.x, 4);
        float _shfl_xor_sync_19 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23.y, 4);
        l2n_s23 = add_f32x2_noftz(l2n_s23, make_float2(_shfl_xor_sync_18, _shfl_xor_sync_19));
        float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01.x, 2);
        float _shfl_xor_sync_21 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01.y, 2);
        l2n_s01 = add_f32x2_noftz(l2n_s01, make_float2(_shfl_xor_sync_20, _shfl_xor_sync_21));
        float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23.x, 2);
        float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23.y, 2);
        l2n_s23 = add_f32x2_noftz(l2n_s23, make_float2(_shfl_xor_sync_22, _shfl_xor_sync_23));
        float _shfl_xor_sync_24 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01.x, 1);
        float _shfl_xor_sync_25 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01.y, 1);
        l2n_s01 = add_f32x2_noftz(l2n_s01, make_float2(_shfl_xor_sync_24, _shfl_xor_sync_25));
        float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23.x, 1);
        float _shfl_xor_sync_27 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23.y, 1);
        l2n_s23 = add_f32x2_noftz(l2n_s23, make_float2(_shfl_xor_sync_26, _shfl_xor_sync_27));
        float l2n_sel = l2n_s01.x;
        if ((tid_0 & 15 & 3) == 1) {
            l2n_sel = l2n_s01.y;
        }
        if ((tid_0 & 15 & 3) == 2) {
            l2n_sel = l2n_s23.x;
        }
        if ((tid_0 & 15 & 3) == 3) {
            l2n_sel = l2n_s23.y;
        }
        float _add_29;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_29) : "f"(l2n_sel), "f"(1e-06f));
        float _sqrt_28;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_28) : "f"(_add_29));
        float l2n_rc = __fdiv_rn(1.0f, _sqrt_28);
        float _shfl_sync_30 = __shfl_sync(0xFFFFFFFF, l2n_rc, (tid_0 >> 4 & 1) * 16);
        l2n_r[0] = _shfl_sync_30;
        float _shfl_sync_31 = __shfl_sync(0xFFFFFFFF, l2n_rc, (tid_0 >> 4 & 1) * 16 + 1);
        l2n_r[1] = _shfl_sync_31;
        float _shfl_sync_32 = __shfl_sync(0xFFFFFFFF, l2n_rc, (tid_0 >> 4 & 1) * 16 + 2);
        l2n_r[2] = _shfl_sync_32;
        float _shfl_sync_33 = __shfl_sync(0xFFFFFFFF, l2n_rc, (tid_0 >> 4 & 1) * 16 + 3);
        l2n_r[3] = _shfl_sync_33;
    }
    int l2n_t_0 = tid_0 >> 4;
    alignas(8) unsigned int l2n_yb_0[4];
    int l2n_need_0 = 0;
    if (l2n_t_0 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                l2n_need_0 = 1;
            }
        }
    }
    if (l2n_need_0 != 0) {
        alignas(8) float l2n_y_0[8];
        float2 _f32x2_mul_a_34 = make_float2(l2n_x4[0], l2n_x4[1]);
        float2 _f32x2_mul_b_35 = make_float2(l2n_r[0], l2n_r[0]);
        float2 l2n_y2_0;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_34), "l"(*(const unsigned long long*)&_f32x2_mul_b_35));
        l2n_y_0[0] = l2n_y2_0.x;
        l2n_y_0[1] = l2n_y2_0.y;
        float2 _f32x2_mul_a_36 = make_float2(l2n_x4[2], l2n_x4[3]);
        float2 _f32x2_mul_b_37 = make_float2(l2n_r[0], l2n_r[0]);
        float2 l2n_y2_1;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_36), "l"(*(const unsigned long long*)&_f32x2_mul_b_37));
        l2n_y_0[2] = l2n_y2_1.x;
        l2n_y_0[3] = l2n_y2_1.y;
        float2 _f32x2_mul_a_38 = make_float2(l2n_x4[4], l2n_x4[5]);
        float2 _f32x2_mul_b_39 = make_float2(l2n_r[0], l2n_r[0]);
        float2 l2n_y2_2;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_38), "l"(*(const unsigned long long*)&_f32x2_mul_b_39));
        l2n_y_0[4] = l2n_y2_2.x;
        l2n_y_0[5] = l2n_y2_2.y;
        float2 _f32x2_mul_a_40 = make_float2(l2n_x4[6], l2n_x4[7]);
        float2 _f32x2_mul_b_41 = make_float2(l2n_r[0], l2n_r[0]);
        float2 l2n_y2_3;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_40), "l"(*(const unsigned long long*)&_f32x2_mul_b_41));
        l2n_y_0[6] = l2n_y2_3.x;
        l2n_y_0[7] = l2n_y2_3.y;
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2n_y_0[_lp*2 + 0], l2n_y_0[_lp*2+1 + 0]));
            l2n_yb_0[_lp] = *(uint32_t*)&_bf2;
        }
    }
    if ((tid_0 & 15) == 0) {
        float l2n_rs_0 = 0.0f;
        if (l2n_t_0 < clen) {
            l2n_rs_0 = l2n_r[0];
        }
        {
            uint32_t _addr_42 = static_cast<uint32_t>((int)rq_s_addr + l2n_t_0 * 4);
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_42), "f"(l2n_rs_0) : "memory");
        }
    }
    if (l2n_t_0 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                reinterpret_cast<int4*>(qn + (((long long)(ext0_i + l2n_t_0) * (long long)num_qk_heads + (long long)qk_head) * 128ll + (long long)((tid_0 & 15) * 8)))[0] = reinterpret_cast<int4*>(l2n_yb_0)[0];
            }
            if (read_rstd == 0) {
                if (write_rstd != 0) {
                    if ((tid_0 & 15) == 0) {
                        *(reinterpret_cast<float*>(qk_rstd + ((0ll * (long long)num_tokens + (long long)(ext0_i + l2n_t_0)) * (long long)num_qk_heads + (long long)qk_head)) + (0)) = l2n_r[0];
                    }
                }
            }
        }
    }
    int l2n_t_1 = (tid_0 >> 4) + 16;
    alignas(8) unsigned int l2n_yb_1[4];
    int l2n_need_1 = 0;
    if (l2n_t_1 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                l2n_need_1 = 1;
            }
        }
    }
    if (l2n_need_1 != 0) {
        alignas(8) float l2n_y_1[8];
        float2 _f32x2_mul_a_43 = make_float2(l2n_x4[8], l2n_x4[9]);
        float2 _f32x2_mul_b_44 = make_float2(l2n_r[1], l2n_r[1]);
        float2 l2n_y2_4;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_43), "l"(*(const unsigned long long*)&_f32x2_mul_b_44));
        l2n_y_1[0] = l2n_y2_4.x;
        l2n_y_1[1] = l2n_y2_4.y;
        float2 _f32x2_mul_a_45 = make_float2(l2n_x4[10], l2n_x4[11]);
        float2 _f32x2_mul_b_46 = make_float2(l2n_r[1], l2n_r[1]);
        float2 l2n_y2_5;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_45), "l"(*(const unsigned long long*)&_f32x2_mul_b_46));
        l2n_y_1[2] = l2n_y2_5.x;
        l2n_y_1[3] = l2n_y2_5.y;
        float2 _f32x2_mul_a_47 = make_float2(l2n_x4[12], l2n_x4[13]);
        float2 _f32x2_mul_b_48 = make_float2(l2n_r[1], l2n_r[1]);
        float2 l2n_y2_6;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_47), "l"(*(const unsigned long long*)&_f32x2_mul_b_48));
        l2n_y_1[4] = l2n_y2_6.x;
        l2n_y_1[5] = l2n_y2_6.y;
        float2 _f32x2_mul_a_49 = make_float2(l2n_x4[14], l2n_x4[15]);
        float2 _f32x2_mul_b_50 = make_float2(l2n_r[1], l2n_r[1]);
        float2 l2n_y2_7;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_49), "l"(*(const unsigned long long*)&_f32x2_mul_b_50));
        l2n_y_1[6] = l2n_y2_7.x;
        l2n_y_1[7] = l2n_y2_7.y;
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2n_y_1[_lp*2 + 0], l2n_y_1[_lp*2+1 + 0]));
            l2n_yb_1[_lp] = *(uint32_t*)&_bf2;
        }
    }
    if ((tid_0 & 15) == 0) {
        float l2n_rs_1 = 0.0f;
        if (l2n_t_1 < clen) {
            l2n_rs_1 = l2n_r[1];
        }
        {
            uint32_t _addr_51 = static_cast<uint32_t>((int)rq_s_addr + l2n_t_1 * 4);
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_51), "f"(l2n_rs_1) : "memory");
        }
    }
    if (l2n_t_1 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                reinterpret_cast<int4*>(qn + (((long long)(ext0_i + l2n_t_1) * (long long)num_qk_heads + (long long)qk_head) * 128ll + (long long)((tid_0 & 15) * 8)))[0] = reinterpret_cast<int4*>(l2n_yb_1)[0];
            }
            if (read_rstd == 0) {
                if (write_rstd != 0) {
                    if ((tid_0 & 15) == 0) {
                        *(reinterpret_cast<float*>(qk_rstd + ((0ll * (long long)num_tokens + (long long)(ext0_i + l2n_t_1)) * (long long)num_qk_heads + (long long)qk_head)) + (0)) = l2n_r[1];
                    }
                }
            }
        }
    }
    int l2n_t_2 = (tid_0 >> 4) + 32;
    alignas(8) unsigned int l2n_yb_2[4];
    int l2n_need_2 = 0;
    if (l2n_t_2 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                l2n_need_2 = 1;
            }
        }
    }
    if (l2n_need_2 != 0) {
        alignas(8) float l2n_y_2[8];
        float2 _f32x2_mul_a_52 = make_float2(l2n_x4[16], l2n_x4[17]);
        float2 _f32x2_mul_b_53 = make_float2(l2n_r[2], l2n_r[2]);
        float2 l2n_y2_8;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_52), "l"(*(const unsigned long long*)&_f32x2_mul_b_53));
        l2n_y_2[0] = l2n_y2_8.x;
        l2n_y_2[1] = l2n_y2_8.y;
        float2 _f32x2_mul_a_54 = make_float2(l2n_x4[18], l2n_x4[19]);
        float2 _f32x2_mul_b_55 = make_float2(l2n_r[2], l2n_r[2]);
        float2 l2n_y2_9;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_54), "l"(*(const unsigned long long*)&_f32x2_mul_b_55));
        l2n_y_2[2] = l2n_y2_9.x;
        l2n_y_2[3] = l2n_y2_9.y;
        float2 _f32x2_mul_a_56 = make_float2(l2n_x4[20], l2n_x4[21]);
        float2 _f32x2_mul_b_57 = make_float2(l2n_r[2], l2n_r[2]);
        float2 l2n_y2_10;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_56), "l"(*(const unsigned long long*)&_f32x2_mul_b_57));
        l2n_y_2[4] = l2n_y2_10.x;
        l2n_y_2[5] = l2n_y2_10.y;
        float2 _f32x2_mul_a_58 = make_float2(l2n_x4[22], l2n_x4[23]);
        float2 _f32x2_mul_b_59 = make_float2(l2n_r[2], l2n_r[2]);
        float2 l2n_y2_11;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_58), "l"(*(const unsigned long long*)&_f32x2_mul_b_59));
        l2n_y_2[6] = l2n_y2_11.x;
        l2n_y_2[7] = l2n_y2_11.y;
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2n_y_2[_lp*2 + 0], l2n_y_2[_lp*2+1 + 0]));
            l2n_yb_2[_lp] = *(uint32_t*)&_bf2;
        }
    }
    if ((tid_0 & 15) == 0) {
        float l2n_rs_2 = 0.0f;
        if (l2n_t_2 < clen) {
            l2n_rs_2 = l2n_r[2];
        }
        {
            uint32_t _addr_60 = static_cast<uint32_t>((int)rq_s_addr + l2n_t_2 * 4);
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_60), "f"(l2n_rs_2) : "memory");
        }
    }
    if (l2n_t_2 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                reinterpret_cast<int4*>(qn + (((long long)(ext0_i + l2n_t_2) * (long long)num_qk_heads + (long long)qk_head) * 128ll + (long long)((tid_0 & 15) * 8)))[0] = reinterpret_cast<int4*>(l2n_yb_2)[0];
            }
            if (read_rstd == 0) {
                if (write_rstd != 0) {
                    if ((tid_0 & 15) == 0) {
                        *(reinterpret_cast<float*>(qk_rstd + ((0ll * (long long)num_tokens + (long long)(ext0_i + l2n_t_2)) * (long long)num_qk_heads + (long long)qk_head)) + (0)) = l2n_r[2];
                    }
                }
            }
        }
    }
    int l2n_t_3 = (tid_0 >> 4) + 48;
    alignas(8) unsigned int l2n_yb_3[4];
    int l2n_need_3 = 0;
    if (l2n_t_3 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                l2n_need_3 = 1;
            }
        }
    }
    if (l2n_need_3 != 0) {
        alignas(8) float l2n_y_3[8];
        float2 _f32x2_mul_a_61 = make_float2(l2n_x4[24], l2n_x4[25]);
        float2 _f32x2_mul_b_62 = make_float2(l2n_r[3], l2n_r[3]);
        float2 l2n_y2_12;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_61), "l"(*(const unsigned long long*)&_f32x2_mul_b_62));
        l2n_y_3[0] = l2n_y2_12.x;
        l2n_y_3[1] = l2n_y2_12.y;
        float2 _f32x2_mul_a_63 = make_float2(l2n_x4[26], l2n_x4[27]);
        float2 _f32x2_mul_b_64 = make_float2(l2n_r[3], l2n_r[3]);
        float2 l2n_y2_13;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_63), "l"(*(const unsigned long long*)&_f32x2_mul_b_64));
        l2n_y_3[2] = l2n_y2_13.x;
        l2n_y_3[3] = l2n_y2_13.y;
        float2 _f32x2_mul_a_65 = make_float2(l2n_x4[28], l2n_x4[29]);
        float2 _f32x2_mul_b_66 = make_float2(l2n_r[3], l2n_r[3]);
        float2 l2n_y2_14;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_65), "l"(*(const unsigned long long*)&_f32x2_mul_b_66));
        l2n_y_3[4] = l2n_y2_14.x;
        l2n_y_3[5] = l2n_y2_14.y;
        float2 _f32x2_mul_a_67 = make_float2(l2n_x4[30], l2n_x4[31]);
        float2 _f32x2_mul_b_68 = make_float2(l2n_r[3], l2n_r[3]);
        float2 l2n_y2_15;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_67), "l"(*(const unsigned long long*)&_f32x2_mul_b_68));
        l2n_y_3[6] = l2n_y2_15.x;
        l2n_y_3[7] = l2n_y2_15.y;
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2n_y_3[_lp*2 + 0], l2n_y_3[_lp*2+1 + 0]));
            l2n_yb_3[_lp] = *(uint32_t*)&_bf2;
        }
    }
    if ((tid_0 & 15) == 0) {
        float l2n_rs_3 = 0.0f;
        if (l2n_t_3 < clen) {
            l2n_rs_3 = l2n_r[3];
        }
        {
            uint32_t _addr_69 = static_cast<uint32_t>((int)rq_s_addr + l2n_t_3 * 4);
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_69), "f"(l2n_rs_3) : "memory");
        }
    }
    if (l2n_t_3 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                reinterpret_cast<int4*>(qn + (((long long)(ext0_i + l2n_t_3) * (long long)num_qk_heads + (long long)qk_head) * 128ll + (long long)((tid_0 & 15) * 8)))[0] = reinterpret_cast<int4*>(l2n_yb_3)[0];
            }
            if (read_rstd == 0) {
                if (write_rstd != 0) {
                    if ((tid_0 & 15) == 0) {
                        *(reinterpret_cast<float*>(qk_rstd + ((0ll * (long long)num_tokens + (long long)(ext0_i + l2n_t_3)) * (long long)num_qk_heads + (long long)qk_head)) + (0)) = l2n_r[3];
                    }
                }
            }
        }
    }
    alignas(8) float l2n_x4_0[32];
    alignas(8) unsigned int l2n_w_4[4];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_4[(0) + 3]))
        : "r"((int)k_p_addr + ((tid_0 & 15) >> 3) * 8192 + (tid_0 >> 4) * 128 + ((tid_0 & 15 & 7 ^ tid_0 >> 4 & 7) << 4)));
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        (&l2n_x4_0[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(l2n_w_4[_pair]) << 16);
        (&l2n_x4_0[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(l2n_w_4[_pair]) & 0xffff0000u);
    }
    alignas(8) unsigned int l2n_w_5[4];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_5[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_5[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_5[(0) + 3]))
        : "r"((int)k_p_addr + ((tid_0 & 15) >> 3) * 8192 + ((tid_0 >> 4) + 16) * 128 + ((tid_0 & 15 & 7 ^ (tid_0 >> 4) + 16 & 7) << 4)));
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        (&l2n_x4_0[8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(l2n_w_5[_pair]) << 16);
        (&l2n_x4_0[8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(l2n_w_5[_pair]) & 0xffff0000u);
    }
    alignas(8) unsigned int l2n_w_6[4];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_6[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_6[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_6[(0) + 3]))
        : "r"((int)k_p_addr + ((tid_0 & 15) >> 3) * 8192 + ((tid_0 >> 4) + 32) * 128 + ((tid_0 & 15 & 7 ^ (tid_0 >> 4) + 32 & 7) << 4)));
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        (&l2n_x4_0[16 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(l2n_w_6[_pair]) << 16);
        (&l2n_x4_0[16 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(l2n_w_6[_pair]) & 0xffff0000u);
    }
    alignas(8) unsigned int l2n_w_7[4];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_7[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_7[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&l2n_w_7[(0) + 3]))
        : "r"((int)k_p_addr + ((tid_0 & 15) >> 3) * 8192 + ((tid_0 >> 4) + 48) * 128 + ((tid_0 & 15 & 7 ^ (tid_0 >> 4) + 48 & 7) << 4)));
    #pragma unroll
    for (int _pair = 0; _pair < 4; _pair++) {
        (&l2n_x4_0[24 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(l2n_w_7[_pair]) << 16);
        (&l2n_x4_0[24 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(l2n_w_7[_pair]) & 0xffff0000u);
    }
    alignas(8) float l2n_r_0[4];
    if (read_rstd != 0) {
        l2n_r_0[0] = l2n_rin[4];
        l2n_r_0[1] = l2n_rin[5];
        l2n_r_0[2] = l2n_rin[6];
        l2n_r_0[3] = l2n_rin[7];
    } else {
        float2 _f32x2_mul_a_70 = make_float2(l2n_x4_0[0], l2n_x4_0[8]);
        float2 _f32x2_mul_b_71 = make_float2(l2n_x4_0[0], l2n_x4_0[8]);
        float2 l2n_s01_1;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_s01_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_70), "l"(*(const unsigned long long*)&_f32x2_mul_b_71));
        float2 _f32x2_mul_a_72 = make_float2(l2n_x4_0[16], l2n_x4_0[24]);
        float2 _f32x2_mul_b_73 = make_float2(l2n_x4_0[16], l2n_x4_0[24]);
        float2 l2n_s23_1;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_s23_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_72), "l"(*(const unsigned long long*)&_f32x2_mul_b_73));
        l2n_s01_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[1], l2n_x4_0[9]), make_float2(l2n_x4_0[1], l2n_x4_0[9]), l2n_s01_1);
        l2n_s23_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[17], l2n_x4_0[25]), make_float2(l2n_x4_0[17], l2n_x4_0[25]), l2n_s23_1);
        l2n_s01_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[2], l2n_x4_0[10]), make_float2(l2n_x4_0[2], l2n_x4_0[10]), l2n_s01_1);
        l2n_s23_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[18], l2n_x4_0[26]), make_float2(l2n_x4_0[18], l2n_x4_0[26]), l2n_s23_1);
        l2n_s01_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[3], l2n_x4_0[11]), make_float2(l2n_x4_0[3], l2n_x4_0[11]), l2n_s01_1);
        l2n_s23_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[19], l2n_x4_0[27]), make_float2(l2n_x4_0[19], l2n_x4_0[27]), l2n_s23_1);
        l2n_s01_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[4], l2n_x4_0[12]), make_float2(l2n_x4_0[4], l2n_x4_0[12]), l2n_s01_1);
        l2n_s23_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[20], l2n_x4_0[28]), make_float2(l2n_x4_0[20], l2n_x4_0[28]), l2n_s23_1);
        l2n_s01_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[5], l2n_x4_0[13]), make_float2(l2n_x4_0[5], l2n_x4_0[13]), l2n_s01_1);
        l2n_s23_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[21], l2n_x4_0[29]), make_float2(l2n_x4_0[21], l2n_x4_0[29]), l2n_s23_1);
        l2n_s01_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[6], l2n_x4_0[14]), make_float2(l2n_x4_0[6], l2n_x4_0[14]), l2n_s01_1);
        l2n_s23_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[22], l2n_x4_0[30]), make_float2(l2n_x4_0[22], l2n_x4_0[30]), l2n_s23_1);
        l2n_s01_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[7], l2n_x4_0[15]), make_float2(l2n_x4_0[7], l2n_x4_0[15]), l2n_s01_1);
        l2n_s23_1 = fma_f32x2_rn_noftz(make_float2(l2n_x4_0[23], l2n_x4_0[31]), make_float2(l2n_x4_0[23], l2n_x4_0[31]), l2n_s23_1);
        float _shfl_xor_sync_74 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01_1.x, 8);
        float _shfl_xor_sync_75 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01_1.y, 8);
        l2n_s01_1 = add_f32x2_noftz(l2n_s01_1, make_float2(_shfl_xor_sync_74, _shfl_xor_sync_75));
        float _shfl_xor_sync_76 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23_1.x, 8);
        float _shfl_xor_sync_77 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23_1.y, 8);
        l2n_s23_1 = add_f32x2_noftz(l2n_s23_1, make_float2(_shfl_xor_sync_76, _shfl_xor_sync_77));
        float _shfl_xor_sync_78 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01_1.x, 4);
        float _shfl_xor_sync_79 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01_1.y, 4);
        l2n_s01_1 = add_f32x2_noftz(l2n_s01_1, make_float2(_shfl_xor_sync_78, _shfl_xor_sync_79));
        float _shfl_xor_sync_80 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23_1.x, 4);
        float _shfl_xor_sync_81 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23_1.y, 4);
        l2n_s23_1 = add_f32x2_noftz(l2n_s23_1, make_float2(_shfl_xor_sync_80, _shfl_xor_sync_81));
        float _shfl_xor_sync_82 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01_1.x, 2);
        float _shfl_xor_sync_83 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01_1.y, 2);
        l2n_s01_1 = add_f32x2_noftz(l2n_s01_1, make_float2(_shfl_xor_sync_82, _shfl_xor_sync_83));
        float _shfl_xor_sync_84 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23_1.x, 2);
        float _shfl_xor_sync_85 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23_1.y, 2);
        l2n_s23_1 = add_f32x2_noftz(l2n_s23_1, make_float2(_shfl_xor_sync_84, _shfl_xor_sync_85));
        float _shfl_xor_sync_86 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01_1.x, 1);
        float _shfl_xor_sync_87 = __shfl_xor_sync(0xFFFFFFFF, l2n_s01_1.y, 1);
        l2n_s01_1 = add_f32x2_noftz(l2n_s01_1, make_float2(_shfl_xor_sync_86, _shfl_xor_sync_87));
        float _shfl_xor_sync_88 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23_1.x, 1);
        float _shfl_xor_sync_89 = __shfl_xor_sync(0xFFFFFFFF, l2n_s23_1.y, 1);
        l2n_s23_1 = add_f32x2_noftz(l2n_s23_1, make_float2(_shfl_xor_sync_88, _shfl_xor_sync_89));
        float l2n_sel_1 = l2n_s01_1.x;
        if ((tid_0 & 15 & 3) == 1) {
            l2n_sel_1 = l2n_s01_1.y;
        }
        if ((tid_0 & 15 & 3) == 2) {
            l2n_sel_1 = l2n_s23_1.x;
        }
        if ((tid_0 & 15 & 3) == 3) {
            l2n_sel_1 = l2n_s23_1.y;
        }
        float _add_91;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_91) : "f"(l2n_sel_1), "f"(1e-06f));
        float _sqrt_90;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_90) : "f"(_add_91));
        float l2n_rc_1 = __fdiv_rn(1.0f, _sqrt_90);
        float _shfl_sync_92 = __shfl_sync(0xFFFFFFFF, l2n_rc_1, (tid_0 >> 4 & 1) * 16);
        l2n_r_0[0] = _shfl_sync_92;
        float _shfl_sync_93 = __shfl_sync(0xFFFFFFFF, l2n_rc_1, (tid_0 >> 4 & 1) * 16 + 1);
        l2n_r_0[1] = _shfl_sync_93;
        float _shfl_sync_94 = __shfl_sync(0xFFFFFFFF, l2n_rc_1, (tid_0 >> 4 & 1) * 16 + 2);
        l2n_r_0[2] = _shfl_sync_94;
        float _shfl_sync_95 = __shfl_sync(0xFFFFFFFF, l2n_rc_1, (tid_0 >> 4 & 1) * 16 + 3);
        l2n_r_0[3] = _shfl_sync_95;
    }
    int l2n_t_4 = tid_0 >> 4;
    alignas(8) unsigned int l2n_yb_4[4];
    int l2n_need_4 = 1;
    if (l2n_t_4 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                l2n_need_4 = 1;
            }
        }
    }
    if (l2n_need_4 != 0) {
        alignas(8) float l2n_y_4[8];
        float2 _f32x2_mul_a_96 = make_float2(l2n_x4_0[0], l2n_x4_0[1]);
        float2 _f32x2_mul_b_97 = make_float2(l2n_r_0[0], l2n_r_0[0]);
        float2 l2n_y2_16;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_16) : "l"(*(const unsigned long long*)&_f32x2_mul_a_96), "l"(*(const unsigned long long*)&_f32x2_mul_b_97));
        l2n_y_4[0] = l2n_y2_16.x;
        l2n_y_4[1] = l2n_y2_16.y;
        float2 _f32x2_mul_a_98 = make_float2(l2n_x4_0[2], l2n_x4_0[3]);
        float2 _f32x2_mul_b_99 = make_float2(l2n_r_0[0], l2n_r_0[0]);
        float2 l2n_y2_17;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_98), "l"(*(const unsigned long long*)&_f32x2_mul_b_99));
        l2n_y_4[2] = l2n_y2_17.x;
        l2n_y_4[3] = l2n_y2_17.y;
        float2 _f32x2_mul_a_100 = make_float2(l2n_x4_0[4], l2n_x4_0[5]);
        float2 _f32x2_mul_b_101 = make_float2(l2n_r_0[0], l2n_r_0[0]);
        float2 l2n_y2_18;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_100), "l"(*(const unsigned long long*)&_f32x2_mul_b_101));
        l2n_y_4[4] = l2n_y2_18.x;
        l2n_y_4[5] = l2n_y2_18.y;
        float2 _f32x2_mul_a_102 = make_float2(l2n_x4_0[6], l2n_x4_0[7]);
        float2 _f32x2_mul_b_103 = make_float2(l2n_r_0[0], l2n_r_0[0]);
        float2 l2n_y2_19;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_102), "l"(*(const unsigned long long*)&_f32x2_mul_b_103));
        l2n_y_4[6] = l2n_y2_19.x;
        l2n_y_4[7] = l2n_y2_19.y;
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2n_y_4[_lp*2 + 0], l2n_y_4[_lp*2+1 + 0]));
            l2n_yb_4[_lp] = *(uint32_t*)&_bf2;
        }
    }
    int l2n_v_t_0 = 0;
    if (l2n_t_4 < clen) {
        l2n_v_t_0 = 1;
    }
    unsigned int l2n_m_t_0 = (unsigned int)(-l2n_v_t_0);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((int)k_p_addr + ((tid_0 & 15) >> 3) * 8192 + l2n_t_4 * 128 + ((tid_0 & 15 & 7 ^ l2n_t_4 & 7) << 4)), "r"(l2n_yb_4[0] & l2n_m_t_0), "r"(l2n_yb_4[1] & l2n_m_t_0), "r"(l2n_yb_4[2] & l2n_m_t_0), "r"(l2n_yb_4[3] & l2n_m_t_0) : "memory");
    if (l2n_t_4 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                reinterpret_cast<int4*>(kn + (((long long)(ext0_i + l2n_t_4) * (long long)num_qk_heads + (long long)qk_head) * 128ll + (long long)((tid_0 & 15) * 8)))[0] = reinterpret_cast<int4*>(l2n_yb_4)[0];
            }
            if (read_rstd == 0) {
                if (write_rstd != 0) {
                    if ((tid_0 & 15) == 0) {
                        *(reinterpret_cast<float*>(qk_rstd + ((1ll * (long long)num_tokens + (long long)(ext0_i + l2n_t_4)) * (long long)num_qk_heads + (long long)qk_head)) + (0)) = l2n_r_0[0];
                    }
                }
            }
        }
    }
    int l2n_t_5 = (tid_0 >> 4) + 16;
    alignas(8) unsigned int l2n_yb_5[4];
    int l2n_need_5 = 1;
    if (l2n_t_5 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                l2n_need_5 = 1;
            }
        }
    }
    if (l2n_need_5 != 0) {
        alignas(8) float l2n_y_5[8];
        float2 _f32x2_mul_a_104 = make_float2(l2n_x4_0[8], l2n_x4_0[9]);
        float2 _f32x2_mul_b_105 = make_float2(l2n_r_0[1], l2n_r_0[1]);
        float2 l2n_y2_20;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_20) : "l"(*(const unsigned long long*)&_f32x2_mul_a_104), "l"(*(const unsigned long long*)&_f32x2_mul_b_105));
        l2n_y_5[0] = l2n_y2_20.x;
        l2n_y_5[1] = l2n_y2_20.y;
        float2 _f32x2_mul_a_106 = make_float2(l2n_x4_0[10], l2n_x4_0[11]);
        float2 _f32x2_mul_b_107 = make_float2(l2n_r_0[1], l2n_r_0[1]);
        float2 l2n_y2_21;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_106), "l"(*(const unsigned long long*)&_f32x2_mul_b_107));
        l2n_y_5[2] = l2n_y2_21.x;
        l2n_y_5[3] = l2n_y2_21.y;
        float2 _f32x2_mul_a_108 = make_float2(l2n_x4_0[12], l2n_x4_0[13]);
        float2 _f32x2_mul_b_109 = make_float2(l2n_r_0[1], l2n_r_0[1]);
        float2 l2n_y2_22;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_22) : "l"(*(const unsigned long long*)&_f32x2_mul_a_108), "l"(*(const unsigned long long*)&_f32x2_mul_b_109));
        l2n_y_5[4] = l2n_y2_22.x;
        l2n_y_5[5] = l2n_y2_22.y;
        float2 _f32x2_mul_a_110 = make_float2(l2n_x4_0[14], l2n_x4_0[15]);
        float2 _f32x2_mul_b_111 = make_float2(l2n_r_0[1], l2n_r_0[1]);
        float2 l2n_y2_23;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_110), "l"(*(const unsigned long long*)&_f32x2_mul_b_111));
        l2n_y_5[6] = l2n_y2_23.x;
        l2n_y_5[7] = l2n_y2_23.y;
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2n_y_5[_lp*2 + 0], l2n_y_5[_lp*2+1 + 0]));
            l2n_yb_5[_lp] = *(uint32_t*)&_bf2;
        }
    }
    int l2n_v_t_1 = 0;
    if (l2n_t_5 < clen) {
        l2n_v_t_1 = 1;
    }
    unsigned int l2n_m_t_1 = (unsigned int)(-l2n_v_t_1);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((int)k_p_addr + ((tid_0 & 15) >> 3) * 8192 + l2n_t_5 * 128 + ((tid_0 & 15 & 7 ^ l2n_t_5 & 7) << 4)), "r"(l2n_yb_5[0] & l2n_m_t_1), "r"(l2n_yb_5[1] & l2n_m_t_1), "r"(l2n_yb_5[2] & l2n_m_t_1), "r"(l2n_yb_5[3] & l2n_m_t_1) : "memory");
    if (l2n_t_5 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                reinterpret_cast<int4*>(kn + (((long long)(ext0_i + l2n_t_5) * (long long)num_qk_heads + (long long)qk_head) * 128ll + (long long)((tid_0 & 15) * 8)))[0] = reinterpret_cast<int4*>(l2n_yb_5)[0];
            }
            if (read_rstd == 0) {
                if (write_rstd != 0) {
                    if ((tid_0 & 15) == 0) {
                        *(reinterpret_cast<float*>(qk_rstd + ((1ll * (long long)num_tokens + (long long)(ext0_i + l2n_t_5)) * (long long)num_qk_heads + (long long)qk_head)) + (0)) = l2n_r_0[1];
                    }
                }
            }
        }
    }
    int l2n_t_6 = (tid_0 >> 4) + 32;
    alignas(8) unsigned int l2n_yb_6[4];
    int l2n_need_6 = 1;
    if (l2n_t_6 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                l2n_need_6 = 1;
            }
        }
    }
    if (l2n_need_6 != 0) {
        alignas(8) float l2n_y_6[8];
        float2 _f32x2_mul_a_112 = make_float2(l2n_x4_0[16], l2n_x4_0[17]);
        float2 _f32x2_mul_b_113 = make_float2(l2n_r_0[2], l2n_r_0[2]);
        float2 l2n_y2_24;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_24) : "l"(*(const unsigned long long*)&_f32x2_mul_a_112), "l"(*(const unsigned long long*)&_f32x2_mul_b_113));
        l2n_y_6[0] = l2n_y2_24.x;
        l2n_y_6[1] = l2n_y2_24.y;
        float2 _f32x2_mul_a_114 = make_float2(l2n_x4_0[18], l2n_x4_0[19]);
        float2 _f32x2_mul_b_115 = make_float2(l2n_r_0[2], l2n_r_0[2]);
        float2 l2n_y2_25;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_25) : "l"(*(const unsigned long long*)&_f32x2_mul_a_114), "l"(*(const unsigned long long*)&_f32x2_mul_b_115));
        l2n_y_6[2] = l2n_y2_25.x;
        l2n_y_6[3] = l2n_y2_25.y;
        float2 _f32x2_mul_a_116 = make_float2(l2n_x4_0[20], l2n_x4_0[21]);
        float2 _f32x2_mul_b_117 = make_float2(l2n_r_0[2], l2n_r_0[2]);
        float2 l2n_y2_26;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_26) : "l"(*(const unsigned long long*)&_f32x2_mul_a_116), "l"(*(const unsigned long long*)&_f32x2_mul_b_117));
        l2n_y_6[4] = l2n_y2_26.x;
        l2n_y_6[5] = l2n_y2_26.y;
        float2 _f32x2_mul_a_118 = make_float2(l2n_x4_0[22], l2n_x4_0[23]);
        float2 _f32x2_mul_b_119 = make_float2(l2n_r_0[2], l2n_r_0[2]);
        float2 l2n_y2_27;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_27) : "l"(*(const unsigned long long*)&_f32x2_mul_a_118), "l"(*(const unsigned long long*)&_f32x2_mul_b_119));
        l2n_y_6[6] = l2n_y2_27.x;
        l2n_y_6[7] = l2n_y2_27.y;
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2n_y_6[_lp*2 + 0], l2n_y_6[_lp*2+1 + 0]));
            l2n_yb_6[_lp] = *(uint32_t*)&_bf2;
        }
    }
    int l2n_v_t_2 = 0;
    if (l2n_t_6 < clen) {
        l2n_v_t_2 = 1;
    }
    unsigned int l2n_m_t_2 = (unsigned int)(-l2n_v_t_2);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((int)k_p_addr + ((tid_0 & 15) >> 3) * 8192 + l2n_t_6 * 128 + ((tid_0 & 15 & 7 ^ l2n_t_6 & 7) << 4)), "r"(l2n_yb_6[0] & l2n_m_t_2), "r"(l2n_yb_6[1] & l2n_m_t_2), "r"(l2n_yb_6[2] & l2n_m_t_2), "r"(l2n_yb_6[3] & l2n_m_t_2) : "memory");
    if (l2n_t_6 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                reinterpret_cast<int4*>(kn + (((long long)(ext0_i + l2n_t_6) * (long long)num_qk_heads + (long long)qk_head) * 128ll + (long long)((tid_0 & 15) * 8)))[0] = reinterpret_cast<int4*>(l2n_yb_6)[0];
            }
            if (read_rstd == 0) {
                if (write_rstd != 0) {
                    if ((tid_0 & 15) == 0) {
                        *(reinterpret_cast<float*>(qk_rstd + ((1ll * (long long)num_tokens + (long long)(ext0_i + l2n_t_6)) * (long long)num_qk_heads + (long long)qk_head)) + (0)) = l2n_r_0[2];
                    }
                }
            }
        }
    }
    int l2n_t_7 = (tid_0 >> 4) + 48;
    alignas(8) unsigned int l2n_yb_7[4];
    int l2n_need_7 = 1;
    if (l2n_t_7 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                l2n_need_7 = 1;
            }
        }
    }
    if (l2n_need_7 != 0) {
        alignas(8) float l2n_y_7[8];
        float2 _f32x2_mul_a_120 = make_float2(l2n_x4_0[24], l2n_x4_0[25]);
        float2 _f32x2_mul_b_121 = make_float2(l2n_r_0[3], l2n_r_0[3]);
        float2 l2n_y2_28;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_28) : "l"(*(const unsigned long long*)&_f32x2_mul_a_120), "l"(*(const unsigned long long*)&_f32x2_mul_b_121));
        l2n_y_7[0] = l2n_y2_28.x;
        l2n_y_7[1] = l2n_y2_28.y;
        float2 _f32x2_mul_a_122 = make_float2(l2n_x4_0[26], l2n_x4_0[27]);
        float2 _f32x2_mul_b_123 = make_float2(l2n_r_0[3], l2n_r_0[3]);
        float2 l2n_y2_29;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_29) : "l"(*(const unsigned long long*)&_f32x2_mul_a_122), "l"(*(const unsigned long long*)&_f32x2_mul_b_123));
        l2n_y_7[2] = l2n_y2_29.x;
        l2n_y_7[3] = l2n_y2_29.y;
        float2 _f32x2_mul_a_124 = make_float2(l2n_x4_0[28], l2n_x4_0[29]);
        float2 _f32x2_mul_b_125 = make_float2(l2n_r_0[3], l2n_r_0[3]);
        float2 l2n_y2_30;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_30) : "l"(*(const unsigned long long*)&_f32x2_mul_a_124), "l"(*(const unsigned long long*)&_f32x2_mul_b_125));
        l2n_y_7[4] = l2n_y2_30.x;
        l2n_y_7[5] = l2n_y2_30.y;
        float2 _f32x2_mul_a_126 = make_float2(l2n_x4_0[30], l2n_x4_0[31]);
        float2 _f32x2_mul_b_127 = make_float2(l2n_r_0[3], l2n_r_0[3]);
        float2 l2n_y2_31;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&l2n_y2_31) : "l"(*(const unsigned long long*)&_f32x2_mul_a_126), "l"(*(const unsigned long long*)&_f32x2_mul_b_127));
        l2n_y_7[6] = l2n_y2_31.x;
        l2n_y_7[7] = l2n_y2_31.y;
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2n_y_7[_lp*2 + 0], l2n_y_7[_lp*2+1 + 0]));
            l2n_yb_7[_lp] = *(uint32_t*)&_bf2;
        }
    }
    int l2n_v_t_3 = 0;
    if (l2n_t_7 < clen) {
        l2n_v_t_3 = 1;
    }
    unsigned int l2n_m_t_3 = (unsigned int)(-l2n_v_t_3);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((int)k_p_addr + ((tid_0 & 15) >> 3) * 8192 + l2n_t_7 * 128 + ((tid_0 & 15 & 7 ^ l2n_t_7 & 7) << 4)), "r"(l2n_yb_7[0] & l2n_m_t_3), "r"(l2n_yb_7[1] & l2n_m_t_3), "r"(l2n_yb_7[2] & l2n_m_t_3), "r"(l2n_yb_7[3] & l2n_m_t_3) : "memory");
    if (l2n_t_7 < clen) {
        if (l2n_lead != 0) {
            if (write_qkn != 0) {
                reinterpret_cast<int4*>(kn + (((long long)(ext0_i + l2n_t_7) * (long long)num_qk_heads + (long long)qk_head) * 128ll + (long long)((tid_0 & 15) * 8)))[0] = reinterpret_cast<int4*>(l2n_yb_7)[0];
            }
            if (read_rstd == 0) {
                if (write_rstd != 0) {
                    if ((tid_0 & 15) == 0) {
                        *(reinterpret_cast<float*>(qk_rstd + ((1ll * (long long)num_tokens + (long long)(ext0_i + l2n_t_7)) * (long long)num_qk_heads + (long long)qk_head)) + (0)) = l2n_r_0[3];
                    }
                }
            }
        }
    }
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    if (tid_0 < 64) {
        float b_v = 0.0f;
        if (tid_0 < clen) {
            __nv_bfloat16 b_raw = beta[(ext0 + (long long)tid_0) * (long long)num_heads + (long long)head];
            b_v = (float)b_raw;
        }
        beta_s[tid_0] = b_v;
    }
#if __CUDA_ARCH__ == 1070
#else
    int sl = lane_1 % 16;
    int hh = lane_1 / 16;
    int p8 = sl & 7;
    int atom = (sl >> 3) * 1024 + p8 * 128;
    int cpair = 4 * h4 + 2 * hh;
    int g_lane = atom + ((cpair ^ p8) << 4);
    int kl0 = atom + ((2 * h4 + hh ^ p8) << 4);
    int kl1 = atom + ((4 + 2 * h4 + hh ^ p8) << 4);
    int an_lane = cpair << 4;
    int th = hh * 8;
    int scol = q4 * 16;
    int s_row = scol + sl;
#endif
    int gk0 = (int)gk_p_addr;
#if __CUDA_ARCH__ == 1070
#else
    int k_addr = (int)k_p_addr;
    unsigned int a_taddr = taddr + (unsigned int)row_base + (unsigned int)(64 + 16 * h4);
    int r_p = q4 + h4 * 8 ^ (lane_1 >> 4) * 5;
    int c_p = lane_1 & 15;
    int row_p = r_p * 128 + ((c_p >> 1 ^ r_p & 7) << 4) + (c_p & 1) * 8;
    int k_lane_p = k_addr + r_p * 128 + ((c_p >> 2 ^ r_p & 7) << 4) + (c_p & 3) * 4;
    int q_lane_p = (int)q_p_addr + r_p * 64 + ((c_p >> 2 ^ r_p >> 1 & 3) << 4) + (c_p & 3) * 4;
    int b_lane_p = (int)b_ring_addr + row_p;
    int t_lane_p = (int)tot_s_addr + c_p * 8;
    float rcp_f = 1.442695f;
#endif
    unsigned int qs = 0;
    unsigned int _phase_ops_full_0 = 0;
    mbarrier_wait(ops_full_addr, _phase_ops_full_0);
    _phase_ops_full_0 ^= 1;
    asm volatile("tcgen05.fence::after_thread_sync;");
    unsigned int _phase_ops_full_1 = 0;
    mbarrier_wait(ops_full_addr + 8, _phase_ops_full_1);
    _phase_ops_full_1 ^= 1;
    asm volatile("tcgen05.fence::after_thread_sync;");
    unsigned int _phase_ops_full_2 = 0;
    mbarrier_wait(ops_full_addr + 16, _phase_ops_full_2);
    _phase_ops_full_2 ^= 1;
    asm volatile("tcgen05.fence::after_thread_sync;");
    unsigned int _phase_ops_full_3 = 0;
    mbarrier_wait(ops_full_addr + 24, _phase_ops_full_3);
    _phase_ops_full_3 ^= 1;
    asm volatile("tcgen05.fence::after_thread_sync;");
    int rb = gk0 + (lane_1 >> 3) * 8192 + w * 1024;
    int c8v = lane_1 & 7;
    int gwv = w;
    int xc = (int)xch_s_addr + lane_1 * 16;
    int t_0 = gwv * 8;
    alignas(8) float gq[32];
    #pragma unroll
    for (int p = 0; p < 8; p++) {
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gq[p * 4])), "=r"(*reinterpret_cast<uint32_t*>(&gq[(p * 4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gq[(p * 4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gq[(p * 4) + 3]))
            : "r"(rb + p * 128 + ((c8v ^ p) << 4)));
    }
    if (clen < t_0 + 8) {
        #pragma unroll
        for (int p_1 = 0; p_1 < 8; p_1++) {
            int t_p = t_0 + p_1;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                float g_e = 0.0f;
                if (t_p < clen) {
                    g_e = gq[p_1 * 4 + e];
                }
                gq[p_1 * 4 + e] = g_e;
            }
        }
    }
    #pragma unroll
    for (int e_1 = 0; e_1 < 4; e_1 += 2) {
        float2 acc2 = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int p_2 = 0; p_2 < 8; p_2++) {
            acc2 = add_f32x2(acc2, make_float2(gq[p_2 * 4 + e_1], gq[p_2 * 4 + e_1 + 1]));
            gq[p_2 * 4 + e_1] = acc2.x;
            gq[p_2 * 4 + e_1 + 1] = acc2.y;
        }
    }
    asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(xc + gwv * 512), "f"(gq[28]), "f"(gq[29]), "f"(gq[30]), "f"(gq[31]) : "memory");
    asm volatile("tcgen05.fence::before_thread_sync;");
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;");
    float2 off0 = make_float2(0.0f, 0.0f);
    float2 off1 = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int gi_1 = 0; gi_1 < 7; gi_1++) {
        alignas(8) float tg[4];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&tg[0])), "=r"(*reinterpret_cast<uint32_t*>(&tg[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&tg[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&tg[(0) + 3]))
            : "r"(xc + gi_1 * 512));
        if (gwv > gi_1) {
            off0 = add_f32x2(off0, make_float2(tg[0], tg[1]));
            off1 = add_f32x2(off1, make_float2(tg[2], tg[3]));
        }
    }
    float2 _f2_0 = make_float2(1.442695f, 1.442695f);
    #pragma unroll
    for (int p_3 = 0; p_3 < 8; p_3++) {
        alignas(8) float gkr[4];
        float2 _f2_1 = make_float2(gq[p_3 * 4], gq[p_3 * 4 + 1]);
        float2 _f2_2 = make_float2(gq[p_3 * 4 + 2], gq[p_3 * 4 + 3]);
        float2 _f32x2_mul_a_128 = add_f32x2(off0, _f2_1);
        float2 r0;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_128), "l"(*(const unsigned long long*)&_f2_0));
        float2 _f32x2_mul_a_129 = add_f32x2(off1, _f2_2);
        float2 r1;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_129), "l"(*(const unsigned long long*)&_f2_0));
        gkr[0] = r0.x;
        gkr[1] = r0.y;
        gkr[2] = r1.x;
        gkr[3] = r1.y;
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rb + p_3 * 128 + ((c8v ^ p_3) << 4)), "f"(gkr[0]), "f"(gkr[1]), "f"(gkr[2]), "f"(gkr[3]) : "memory");
    }
    if (gwv == 7) {
        float2 _f2_3 = make_float2(gq[28], gq[29]);
        float2 _f2_4 = make_float2(gq[30], gq[31]);
        float2 tl2 = add_f32x2(off0, _f2_3);
        float2 th2 = add_f32x2(off1, _f2_4);
        alignas(8) float tot4[4];
        tot4[0] = tl2.x;
        tot4[1] = tl2.y;
        tot4[2] = th2.x;
        tot4[3] = th2.y;
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(xc + 3584), "f"(tot4[0]), "f"(tot4[1]), "f"(tot4[2]), "f"(tot4[3]) : "memory");
    }
    asm volatile("tcgen05.fence::before_thread_sync;");
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;");
    if (write_prep != 0) {
        if (tid_0 < 32) {
            alignas(8) float g63[4];
            int g63_c = (tid_0 & 7 ^ 7) * 16;
            int g63_a = gk0 + (tid_0 >> 3) * 8192 + 8064 + g63_c;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&g63[0])), "=r"(*reinterpret_cast<uint32_t*>(&g63[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g63[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g63[(0) + 3]))
                : "r"(g63_a));
            long long g63_o = ibase * 2ll + (long long)(ars * 2 * 63 + tid_0 * 4);
            {
                float4 _v4 = make_float4(g63[0 + 0], g63[0 + 1], g63[0 + 2], g63[0 + 3]);
                *reinterpret_cast<float4*>((gk_out + g63_o) + 0) = _v4;
            }
        }
    }
#if __CUDA_ARCH__ == 1070
    int sl = lane_1 % 16;
    int hh = lane_1 / 16;
    int p8 = sl & 7;
    int atom = (sl >> 3) * 1024 + p8 * 128;
    int cpair = 4 * h4 + 2 * hh;
    int g_lane = atom + ((cpair ^ p8) << 4);
    int kl0 = atom + ((2 * h4 + hh ^ p8) << 4);
    int kl1 = atom + ((4 + 2 * h4 + hh ^ p8) << 4);
    int an_lane = cpair << 4;
    int th = hh * 8;
    int scol = q4 * 16;
    int s_row = scol + sl;
    int k_addr = (int)k_p_addr;
    unsigned int a_taddr = taddr + (unsigned int)row_base + (unsigned int)(64 + 16 * h4);
    int r_p = q4 + h4 * 8 ^ (lane_1 >> 4) * 5;
    int c_p = lane_1 & 15;
    int row_p = r_p * 128 + ((c_p >> 1 ^ r_p & 7) << 4) + (c_p & 1) * 8;
    int k_lane_p = k_addr + r_p * 128 + ((c_p >> 2 ^ r_p & 7) << 4) + (c_p & 3) * 4;
    int q_lane_p = (int)q_p_addr + r_p * 64 + ((c_p >> 2 ^ r_p >> 1 & 3) << 4) + (c_p & 3) * 4;
    int b_lane_p = (int)b_ring_addr + row_p;
    int t_lane_p = (int)tot_s_addr + c_p * 8;
    float rcp_f = 1.442695f;
#else
#endif
    unsigned int _phase_q_full = 0;
    unsigned int _phase_ring_empty_0 = 1;
    unsigned int _phase_acc_done_0 = 0;
    unsigned int _phase_ring_empty_1 = 1;
    #pragma unroll 1
    for (int i = 0; i < 4; i++) {
        int t_p_1 = i * 16 + r_p;
        alignas(8) float bt_r[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&bt_r[0])) : "r"((int)beta_s_addr + t_p_1 * 4));
        float bt_f = bt_r[0];
        int v_f = 0;
        if (t_p_1 < clen) {
            v_f = 1;
        }
        unsigned int m_f = (unsigned int)(-v_f);
        int g_t = gk0 + i * 2048 + row_p;
        int an_t = gk0 + i * 2048 + c_p * 8;
        int k_t = k_lane_p + i * 2048;
        long long o_t = ibase * 2ll + (long long)(t_p_1 * (ars * 2) + c_p * 2);
        __nv_bfloat16* kb_t = kb_out + o_t;
        __nv_bfloat16* kg_t = kg_out + o_t;
        __nv_bfloat16* qg_t = qg_out + o_t;
        alignas(8) float bv[8];
        mbarrier_wait(q_full_addr + (qs) * 8, _phase_q_full);
        alignas(8) float gp[2];
        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gp[0])), "=r"(*reinterpret_cast<uint32_t*>(&gp[(0) + 1]))
            : "r"(g_t));
        alignas(8) float anp[2];
        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&anp[0])), "=r"(*reinterpret_cast<uint32_t*>(&anp[(0) + 1]))
            : "r"(an_t));
        alignas(8) unsigned int qw[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qw[0])) : "r"(q_lane_p + (int)qs * 1024));
        alignas(8) unsigned int kw[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&kw[0])) : "r"(k_t));
        alignas(8) float rq_r[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&rq_r[0])) : "r"((int)rq_s_addr + t_p_1 * 4));
        float rq = rq_r[0];
        alignas(8) float qu[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&qu[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qw[_pair]) << 16);
            (&qu[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qw[_pair]) & 0xffff0000u);
        }
        float2 _f32x2_mul_a_130 = make_float2(qu[0], qu[1]);
        float2 _f32x2_mul_b_131 = make_float2(rq, rq);
        float2 qn2;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&qn2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_130), "l"(*(const unsigned long long*)&_f32x2_mul_b_131));
        alignas(8) float qn_0[2];
        qn_0[0] = qn2.x;
        qn_0[1] = qn2.y;
        #pragma unroll
        for (int _lp = 0; _lp < 1; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(qn_0[_lp*2 + 0], qn_0[_lp*2+1 + 0]));
            qw[_lp] = *(uint32_t*)&_bf2;
        }
        qw[0] = qw[0] & m_f;
        alignas(8) float qf[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&qf[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qw[_pair]) << 16);
            (&qf[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qw[_pair]) & 0xffff0000u);
        }
        alignas(8) float kf[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&kf[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(kw[_pair]) << 16);
            (&kf[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(kw[_pair]) & 0xffff0000u);
        }
        alignas(8) float ex[2];
        float shift_0 = 0.0f;
        float2 d2_0 = sub_f32x2(make_float2(gp[0], gp[1]), sub_f32x2(make_float2(anp[0], anp[1]), make_float2(shift_0, shift_0)));
        float _exp2_132 = approx_exp2(d2_0.x);
        ex[0] = _exp2_132;
        float _exp2_133 = approx_exp2(d2_0.y);
        ex[1] = _exp2_133;
        if (clen <= t_p_1) {
            ex[0] = 0.0f;
            ex[1] = 0.0f;
        }
        float2 _f32x2_mul_a_134 = make_float2(qf[0], qf[1]);
        float2 _f32x2_mul_b_135 = make_float2(ex[0], ex[1]);
        float2 q2_0;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q2_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_134), "l"(*(const unsigned long long*)&_f32x2_mul_b_135));
        bv[0] = q2_0.x;
        bv[1] = q2_0.y;
        float2 _f32x2_mul_a_136 = make_float2(kf[0], kf[1]);
        float2 _f32x2_mul_b_137 = make_float2(ex[0], ex[1]);
        float2 k2_0;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&k2_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_136), "l"(*(const unsigned long long*)&_f32x2_mul_b_137));
        bv[4] = k2_0.x;
        bv[5] = k2_0.y;
        float shift_1 = 0.0f;
        shift_1 = 21.640425f;
        float2 d2_1 = sub_f32x2(make_float2(gp[0], gp[1]), sub_f32x2(make_float2(anp[0], anp[1]), make_float2(shift_1, shift_1)));
        float _exp2_138 = approx_exp2(d2_1.x);
        ex[0] = _exp2_138;
        float _exp2_139 = approx_exp2(d2_1.y);
        ex[1] = _exp2_139;
        if (clen <= t_p_1) {
            ex[0] = 0.0f;
            ex[1] = 0.0f;
        }
        float2 _f32x2_mul_a_140 = make_float2(qf[0], qf[1]);
        float2 _f32x2_mul_b_141 = make_float2(ex[0], ex[1]);
        float2 q2_1;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_140), "l"(*(const unsigned long long*)&_f32x2_mul_b_141));
        bv[2] = q2_1.x;
        bv[3] = q2_1.y;
        float2 _f32x2_mul_a_142 = make_float2(kf[0], kf[1]);
        float2 _f32x2_mul_b_143 = make_float2(ex[0], ex[1]);
        float2 k2_1;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&k2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_142), "l"(*(const unsigned long long*)&_f32x2_mul_b_143));
        bv[6] = k2_1.x;
        bv[7] = k2_1.y;
        if (write_prep != 0) {
            alignas(8) float tp[2];
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&tp[0])), "=r"(*reinterpret_cast<uint32_t*>(&tp[(0) + 1]))
                : "r"(t_lane_p));
            alignas(8) unsigned int ks[1];
            ks[0] = kw[0] & m_f;
            alignas(8) float km[2];
            #pragma unroll
            for (int _pair = 0; _pair < 1; _pair++) {
                (&km[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(ks[_pair]) << 16);
                (&km[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(ks[_pair]) & 0xffff0000u);
            }
            alignas(8) unsigned int qsel[1];
            qsel[0] = qw[0] & m_f;
            alignas(8) float qm[2];
            #pragma unroll
            for (int _pair = 0; _pair < 1; _pair++) {
                (&qm[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qsel[_pair]) << 16);
                (&qm[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qsel[_pair]) & 0xffff0000u);
            }
            float e0 = approx_exp2(gp[0]);
            float e1 = approx_exp2(gp[1]);
            float2 _f2 = make_float2(e0, e1);
            float2 _f32x2_mul_a_144 = make_float2(km[0], km[1]);
            float2 _f32x2_mul_b_145 = make_float2(bt_f, bt_f);
            float2 kbt;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kbt) : "l"(*(const unsigned long long*)&_f32x2_mul_a_144), "l"(*(const unsigned long long*)&_f32x2_mul_b_145));
            float kb0 = (float)(__nv_bfloat16)kbt.x;
            float kb1 = (float)(__nv_bfloat16)kbt.y;
            float2 _f32x2_mul_a_146 = make_float2(kb0, kb1);
            float2 kb2;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kb2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_146), "l"(*(const unsigned long long*)&_f2));
            float _fma0;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma0) : "f"(tp[0]), "f"(rcp_f), "f"(-gp[0]));
            float _fma1;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma1) : "f"(tp[1]), "f"(rcp_f), "f"(-gp[1]));
            float x0 = approx_exp2(_fma0);
            float x1 = approx_exp2(_fma1);
            float2 _f32x2_mul_a_147 = make_float2(km[0], km[1]);
            float2 _f32x2_mul_b_148 = make_float2(x0, x1);
            float2 kg2;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kg2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_147), "l"(*(const unsigned long long*)&_f32x2_mul_b_148));
            float2 _f32x2_mul_a_149 = make_float2(qm[0], qm[1]);
            float2 qg2;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&qg2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_149), "l"(*(const unsigned long long*)&_f2));
            alignas(8) float pw[6];
            pw[0] = kb2.x;
            pw[1] = kb2.y;
            pw[2] = kg2.x;
            pw[3] = kg2.y;
            pw[4] = qg2.x;
            pw[5] = qg2.y;
            alignas(8) unsigned int pk[3];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw[_lp*2 + 0], pw[_lp*2+1 + 0]));
                pk[_lp] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_150 = kb_t + 0;
                __builtin_assume(__isGlobal(_gst_150));
                reinterpret_cast<unsigned*>(_gst_150)[0] = reinterpret_cast<unsigned*>(pk)[0];
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw[_lp*2 + 2], pw[_lp*2+1 + 2]));
                pk[_lp + 1] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_151 = kg_t + 0;
                __builtin_assume(__isGlobal(_gst_151));
                reinterpret_cast<unsigned*>(_gst_151)[0] = reinterpret_cast<unsigned*>(pk + (1))[0];
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw[_lp*2 + 4], pw[_lp*2+1 + 4]));
                pk[_lp + 2] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_152 = qg_t + 0;
                __builtin_assume(__isGlobal(_gst_152));
                reinterpret_cast<unsigned*>(_gst_152)[0] = reinterpret_cast<unsigned*>(pk + (2))[0];
            }
        }
        mbarrier_wait(ring_empty_addr, _phase_ring_empty_0);
        _phase_ring_empty_0 ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p), "f"(bv[0]), "f"(bv[1]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 2048), "f"(bv[2]), "f"(bv[3]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 4096), "f"(bv[4]), "f"(bv[5]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 6144), "f"(bv[6]), "f"(bv[7]) : "memory");
        if (q4 <= i) {
            alignas(8) float an[8];
            int aa = gk0 + i * 2048 + an_lane;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&an[0])), "=r"(*reinterpret_cast<uint32_t*>(&an[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&an[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&an[(0) + 3]))
                : "r"(aa));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&an[4])), "=r"(*reinterpret_cast<uint32_t*>(&an[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&an[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&an[(4) + 3]))
                : "r"(aa + 16));
            int use_gc = 0;
            if (q4 == i) {
                use_gc = 1;
            }
            int s_off = q4 * 2048;
            int ga = gk0 + g_lane + s_off;
            int ka = k_addr + kl0 + s_off;
            alignas(8) float g_0[8];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&g_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&g_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g_0[(0) + 3]))
                : "r"(ga));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&g_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&g_0[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g_0[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g_0[(4) + 3]))
                : "r"(ga ^ 16));
            alignas(8) unsigned int kw_0[4];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&kw_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&kw_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kw_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kw_0[(0) + 3]))
                : "r"(ka));
            alignas(8) float unpack_bf16[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                (&unpack_bf16[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(kw_0[_pair]) << 16);
                (&unpack_bf16[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(kw_0[_pair]) & 0xffff0000u);
            }
            float shift = 0.0f;
            if (use_gc != 0) {
                shift = 21.640425f;
            }
            float2 f2 = make_float2(shift, shift);
            alignas(8) float v[8];
            #pragma unroll
            for (int e_2 = 0; e_2 < 8; e_2 += 2) {
                float2 d2 = sub_f32x2(sub_f32x2(make_float2(an[e_2], an[e_2 + 1]), f2), make_float2(g_0[e_2], g_0[e_2 + 1]));
                float x0_1 = approx_exp2(d2.x);
                float x1_1 = approx_exp2(d2.y);
                float2 _f32x2_mul_a_153 = make_float2(x0_1, x1_1);
                float2 _f32x2_mul_b_154 = make_float2(unpack_bf16[e_2], unpack_bf16[e_2 + 1]);
                float2 v2;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&v2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_153), "l"(*(const unsigned long long*)&_f32x2_mul_b_154));
                v[e_2] = v2.x;
                v[e_2 + 1] = v2.y;
            }
            if (s_row >= clen) {
                #pragma unroll
                for (int e_3 = 0; e_3 < 8; e_3++) {
                    v[e_3] = 0.0f;
                }
            }
            asm volatile(
                "tcgen05.st.sync.aligned.16x32bx2.x8.b32"
                " [%0], 8, {%1, %2, %3, %4, %5, %6, %7, %8};"
                :: "r"(a_taddr), "r"(*reinterpret_cast<const uint32_t*>(&v[0])), "r"(*reinterpret_cast<const uint32_t*>(&v[1])), "r"(*reinterpret_cast<const uint32_t*>(&v[2])), "r"(*reinterpret_cast<const uint32_t*>(&v[3])), "r"(*reinterpret_cast<const uint32_t*>(&v[4])), "r"(*reinterpret_cast<const uint32_t*>(&v[5])), "r"(*reinterpret_cast<const uint32_t*>(&v[6])), "r"(*reinterpret_cast<const uint32_t*>(&v[7])));
        }
        if (i >= 1) {
            mbarrier_wait_hint(acc_done_addr, _phase_acc_done_0, 1000000);
            _phase_acc_done_0 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;");
            int tbase = (i - 1) * 16;
            if (q4 <= i - 1) {
                int col = h4 * 32;
                if (q4 == i - 1) {
                    col = col + 16;
                }
                alignas(8) float _tmem_load_0[8];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x32bx2.x8.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], 8;"
                    : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[7]))
                    : "r"(taddr + (unsigned int)row_base + (unsigned int)col));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                if (h4 == 0) {
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        _tmem_load_0[j] = _tmem_load_0[j] * scale;
                    }
                    if (q4 == i - 1) {
                        #pragma unroll
                        for (int j_1 = 0; j_1 < 8; j_1++) {
                            if (sl > th + j_1) {
                                _tmem_load_0[j_1] = 0.0f;
                            }
                        }
                    }
                    int sl_0 = lane_1 % 16;
                    int th_1 = lane_1 / 16 * 8;
                    #pragma unroll
                    for (int j_0 = 0; j_0 < 8; j_0++) {
                        {
                            uint32_t _addr_155 = static_cast<uint32_t>((int)(b_ring_addr + 8192) + w * 1152 + ((th_1 + j_0) * 18 + sl_0) * 4);
                            asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_155), "f"(_tmem_load_0[j_0]) : "memory");
                        }
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int tl = lane_1 / 2;
                    int hh_2 = lane_1 % 2 * 8;
                    int raddr = (int)(b_ring_addr + 8192) + w * 1152 + (tl * 18 + hh_2) * 4;
                    alignas(8) float vals[8];
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&vals[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals[(0) + 1]))
                        : "r"(raddr));
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&vals[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals[(2) + 1]))
                        : "r"(raddr + 8));
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&vals[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals[(4) + 1]))
                        : "r"(raddr + 16));
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&vals[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals[(6) + 1]))
                        : "r"(raddr + 24));
                    int t_d = tbase + tl;
                    int col_0 = scol + hh_2;
                    if (write_ext != 0) {
                        if (t_d < clen) {
                            alignas(8) unsigned int packed[4];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals[_lp*2 + 0], vals[_lp*2+1 + 0]));
                                packed[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals[_lp*2 + 2], vals[_lp*2+1 + 2]));
                                packed[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals[_lp*2 + 4], vals[_lp*2+1 + 4]));
                                packed[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals[_lp*2 + 6], vals[_lp*2+1 + 6]));
                                packed[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            reinterpret_cast<int4*>(aqk_ext + (abase + (long long)(t_d * ars) + (long long)col_0))[0] = reinterpret_cast<int4*>(packed)[0];
                        }
                    }
                    if (write_int != 0) {
                        if (t_d >= clen) {
                            #pragma unroll
                            for (int e_4 = 0; e_4 < 8; e_4++) {
                                vals[e_4] = 0.0f;
                            }
                        }
                        alignas(8) unsigned int packed_1[4];
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals[_lp*2 + 0], vals[_lp*2+1 + 0]));
                            packed_1[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals[_lp*2 + 2], vals[_lp*2+1 + 2]));
                            packed_1[_lp + 1] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals[_lp*2 + 4], vals[_lp*2+1 + 4]));
                            packed_1[_lp + 2] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals[_lp*2 + 6], vals[_lp*2+1 + 6]));
                            packed_1[_lp + 3] = *(uint32_t*)&_bf2;
                        }
                        reinterpret_cast<int4*>(aqk_int + (ibase + (long long)(t_d * ars) + (long long)col_0))[0] = reinterpret_cast<int4*>(packed_1)[0];
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    asm volatile("tcgen05.fence::after_thread_sync;");
                } else {
                    alignas(8) float bt[8];
                    int baddr = (int)beta_s_addr + (tbase + th) * 4;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&bt[0])), "=r"(*reinterpret_cast<uint32_t*>(&bt[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bt[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bt[(0) + 3]))
                        : "r"(baddr));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&bt[4])), "=r"(*reinterpret_cast<uint32_t*>(&bt[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bt[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bt[(4) + 3]))
                        : "r"(baddr + 16));
                    #pragma unroll
                    for (int j_2 = 0; j_2 < 8; j_2++) {
                        _tmem_load_0[j_2] = _tmem_load_0[j_2] * bt[j_2];
                    }
                    int c4_0 = sl >> 2;
                    int low = (sl & 3) * 4;
                    if (q4 == i - 1) {
                        #pragma unroll
                        for (int j_3 = 0; j_3 < 8; j_3++) {
                            if (sl >= th + j_3) {
                                _tmem_load_0[j_3] = 0.0f;
                            }
                        }
                        #pragma unroll
                        for (int j_4 = 0; j_4 < 8; j_4++) {
                            _tmem_load_0[j_4] = -_tmem_load_0[j_4];
                        }
                        int base_t = (int)(aii_s_addr + (unsigned int)(q4 * 1024)) + th * 64 + low;
                        #pragma unroll
                        for (int j_1_1 = 0; j_1_1 < 8; j_1_1++) {
                            {
                                uint32_t _addr_156 = static_cast<uint32_t>(base_t + j_1_1 * 64 + ((c4_0 ^ j_1_1 >> 1) << 4));
                                asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_156), "f"(_tmem_load_0[j_1_1]) : "memory");
                            }
                        }
                    } else if (i - 1 == 2) {
                        int base_t_1 = (int)l2_s_addr + th * 128 + low;
                        int c8 = q4 * 4 + c4_0;
                        #pragma unroll
                        for (int j_5 = 0; j_5 < 8; j_5++) {
                            {
                                uint32_t _addr_157 = static_cast<uint32_t>(base_t_1 + j_5 * 128 + ((c8 ^ j_5) << 4));
                                asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_157), "f"(_tmem_load_0[j_5]) : "memory");
                            }
                        }
                    } else {
                        int lb = (int)l1_s_addr;
                        if (i - 1 == 3) {
                            lb = (int)l3_s_addr + q4 * 1024;
                        }
                        int base_t_2 = lb + th * 64 + low;
                        #pragma unroll
                        for (int j_6 = 0; j_6 < 8; j_6++) {
                            {
                                uint32_t _addr_158 = static_cast<uint32_t>(base_t_2 + j_6 * 64 + ((c4_0 ^ j_6 >> 1) << 4));
                                asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_158), "f"(_tmem_load_0[j_6]) : "memory");
                            }
                        }
                    }
                }
            } else if (h4 == 0) {
                alignas(8) float zero8_1[8];
                zero8_1[0] = 0.0f;
                zero8_1[1] = 0.0f;
                zero8_1[2] = 0.0f;
                zero8_1[3] = 0.0f;
                zero8_1[4] = 0.0f;
                zero8_1[5] = 0.0f;
                zero8_1[6] = 0.0f;
                zero8_1[7] = 0.0f;
                int t_d_1 = tbase + lane_1 / 2;
                int col_1 = scol + lane_1 % 2 * 8;
                if (write_ext != 0) {
                    if (t_d_1 < clen) {
                        alignas(8) unsigned int packed_2[4];
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_1[_lp*2 + 0], zero8_1[_lp*2+1 + 0]));
                            packed_2[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_1[_lp*2 + 2], zero8_1[_lp*2+1 + 2]));
                            packed_2[_lp + 1] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_1[_lp*2 + 4], zero8_1[_lp*2+1 + 4]));
                            packed_2[_lp + 2] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_1[_lp*2 + 6], zero8_1[_lp*2+1 + 6]));
                            packed_2[_lp + 3] = *(uint32_t*)&_bf2;
                        }
                        reinterpret_cast<int4*>(aqk_ext + (abase + (long long)(t_d_1 * ars) + (long long)col_1))[0] = reinterpret_cast<int4*>(packed_2)[0];
                    }
                }
                if (write_int != 0) {
                    alignas(8) unsigned int packed_1_1[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_1[_lp*2 + 0], zero8_1[_lp*2+1 + 0]));
                        packed_1_1[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_1[_lp*2 + 2], zero8_1[_lp*2+1 + 2]));
                        packed_1_1[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_1[_lp*2 + 4], zero8_1[_lp*2+1 + 4]));
                        packed_1_1[_lp + 2] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_1[_lp*2 + 6], zero8_1[_lp*2+1 + 6]));
                        packed_1_1[_lp + 3] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(aqk_int + (ibase + (long long)(t_d_1 * ars) + (long long)col_1))[0] = reinterpret_cast<int4*>(packed_1_1)[0];
                }
            } else {
                alignas(8) float zero8_2[8];
                zero8_2[0] = 0.0f;
                zero8_2[1] = 0.0f;
                zero8_2[2] = 0.0f;
                zero8_2[3] = 0.0f;
                zero8_2[4] = 0.0f;
                zero8_2[5] = 0.0f;
                zero8_2[6] = 0.0f;
                zero8_2[7] = 0.0f;
                int t_d_2 = tbase + lane_1 / 2;
                int col_2 = scol + lane_1 % 2 * 8;
                if (write_ext != 0) {
                    if (t_d_2 < clen) {
                        alignas(8) unsigned int packed_3[4];
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_2[_lp*2 + 0], zero8_2[_lp*2+1 + 0]));
                            packed_3[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_2[_lp*2 + 2], zero8_2[_lp*2+1 + 2]));
                            packed_3[_lp + 1] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_2[_lp*2 + 4], zero8_2[_lp*2+1 + 4]));
                            packed_3[_lp + 2] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 1; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_2[_lp*2 + 6], zero8_2[_lp*2+1 + 6]));
                            packed_3[_lp + 3] = *(uint32_t*)&_bf2;
                        }
                        reinterpret_cast<int4*>(akk_ext + (abase + (long long)(t_d_2 * ars) + (long long)col_2))[0] = reinterpret_cast<int4*>(packed_3)[0];
                    }
                }
                if (write_int != 0) {
                    alignas(8) unsigned int packed_1_2[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_2[_lp*2 + 0], zero8_2[_lp*2+1 + 0]));
                        packed_1_2[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_2[_lp*2 + 2], zero8_2[_lp*2+1 + 2]));
                        packed_1_2[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_2[_lp*2 + 4], zero8_2[_lp*2+1 + 4]));
                        packed_1_2[_lp + 2] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_2[_lp*2 + 6], zero8_2[_lp*2+1 + 6]));
                        packed_1_2[_lp + 3] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(akk_int + (ibase + (long long)(t_d_2 * ars) + (long long)col_2))[0] = reinterpret_cast<int4*>(packed_1_2)[0];
                }
            }
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;");
        asm volatile("barrier.sync 1, 256;" ::: "memory");
        if (warp == 3) {
            if (elect_sync()) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
                int _smem_desc_lo_159 = (((b_ring_addr) >> 4) & 0x7FFF) + (0) * 512;
#else
                int _smem_desc_lo_159 = (((b_ring_addr) >> 4) & 0x3FFF) + (0) * 512;
#endif
                asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x40004040;\n\t"
            "mov.b32 id, 68159760;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"(tmem_acc), "r"(_smem_desc_lo_159), "r"(tmem_acc + 64), "r"(0) : "memory");
                tcgen05_commit(ring_empty_addr);
                asm volatile("tcgen05.fence::before_thread_sync;");
                int i_n = i;
                if (i_n < 4) {
                    mbarrier_arrive_expect_tx(q_full_addr + (qs) * 8, 1024);
                    tma_3d_gmem2smem(q_p_addr + qs * 1024, (&q_raw_tma), 96, qk_head, ext0_i + i_n * 16, q_full_addr + (qs) * 8);
                }
            }
        }
        qs += 1;
        if (qs == 3) { qs = 0; _phase_q_full ^= 1; }
        mbarrier_wait(q_full_addr + (qs) * 8, _phase_q_full);
        alignas(8) float gp_0[2];
        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gp_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&gp_0[(0) + 1]))
            : "r"(g_t + 8192));
        alignas(8) float anp_0[2];
        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&anp_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&anp_0[(0) + 1]))
            : "r"(an_t + 8192));
        alignas(8) unsigned int qw_0[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qw_0[0])) : "r"(q_lane_p + (int)qs * 1024));
        alignas(8) unsigned int kw_1[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&kw_1[0])) : "r"(k_t ^ 64));
        alignas(8) float rq_r_0[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&rq_r_0[0])) : "r"((int)rq_s_addr + t_p_1 * 4));
        float rq_0 = rq_r_0[0];
        alignas(8) float qu_0[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&qu_0[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qw_0[_pair]) << 16);
            (&qu_0[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qw_0[_pair]) & 0xffff0000u);
        }
        float2 _f32x2_mul_a_160 = make_float2(qu_0[0], qu_0[1]);
        float2 _f32x2_mul_b_161 = make_float2(rq_0, rq_0);
        float2 qn2_0;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&qn2_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_160), "l"(*(const unsigned long long*)&_f32x2_mul_b_161));
        alignas(8) float qn_1[2];
        qn_1[0] = qn2_0.x;
        qn_1[1] = qn2_0.y;
        #pragma unroll
        for (int _lp = 0; _lp < 1; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(qn_1[_lp*2 + 0], qn_1[_lp*2+1 + 0]));
            qw_0[_lp] = *(uint32_t*)&_bf2;
        }
        qw_0[0] = qw_0[0] & m_f;
        alignas(8) float qf_0[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&qf_0[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qw_0[_pair]) << 16);
            (&qf_0[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qw_0[_pair]) & 0xffff0000u);
        }
        alignas(8) float kf_0[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&kf_0[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(kw_1[_pair]) << 16);
            (&kf_0[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(kw_1[_pair]) & 0xffff0000u);
        }
        alignas(8) float ex_0[2];
        float shift_2 = 0.0f;
        float2 d2_2 = sub_f32x2(make_float2(gp_0[0], gp_0[1]), sub_f32x2(make_float2(anp_0[0], anp_0[1]), make_float2(shift_2, shift_2)));
        float _exp2_162 = approx_exp2(d2_2.x);
        ex_0[0] = _exp2_162;
        float _exp2_163 = approx_exp2(d2_2.y);
        ex_0[1] = _exp2_163;
        if (clen <= t_p_1) {
            ex_0[0] = 0.0f;
            ex_0[1] = 0.0f;
        }
        float2 _f32x2_mul_a_164 = make_float2(qf_0[0], qf_0[1]);
        float2 _f32x2_mul_b_165 = make_float2(ex_0[0], ex_0[1]);
        float2 q2_2;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_164), "l"(*(const unsigned long long*)&_f32x2_mul_b_165));
        bv[0] = q2_2.x;
        bv[1] = q2_2.y;
        float2 _f32x2_mul_a_166 = make_float2(kf_0[0], kf_0[1]);
        float2 _f32x2_mul_b_167 = make_float2(ex_0[0], ex_0[1]);
        float2 k2_2;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&k2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_166), "l"(*(const unsigned long long*)&_f32x2_mul_b_167));
        bv[4] = k2_2.x;
        bv[5] = k2_2.y;
        float shift_3 = 0.0f;
        shift_3 = 21.640425f;
        float2 d2_3 = sub_f32x2(make_float2(gp_0[0], gp_0[1]), sub_f32x2(make_float2(anp_0[0], anp_0[1]), make_float2(shift_3, shift_3)));
        float _exp2_168 = approx_exp2(d2_3.x);
        ex_0[0] = _exp2_168;
        float _exp2_169 = approx_exp2(d2_3.y);
        ex_0[1] = _exp2_169;
        if (clen <= t_p_1) {
            ex_0[0] = 0.0f;
            ex_0[1] = 0.0f;
        }
        float2 _f32x2_mul_a_170 = make_float2(qf_0[0], qf_0[1]);
        float2 _f32x2_mul_b_171 = make_float2(ex_0[0], ex_0[1]);
        float2 q2_3;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_170), "l"(*(const unsigned long long*)&_f32x2_mul_b_171));
        bv[2] = q2_3.x;
        bv[3] = q2_3.y;
        float2 _f32x2_mul_a_172 = make_float2(kf_0[0], kf_0[1]);
        float2 _f32x2_mul_b_173 = make_float2(ex_0[0], ex_0[1]);
        float2 k2_3;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&k2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_172), "l"(*(const unsigned long long*)&_f32x2_mul_b_173));
        bv[6] = k2_3.x;
        bv[7] = k2_3.y;
        if (write_prep != 0) {
            alignas(8) float tp_1[2];
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&tp_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tp_1[(0) + 1]))
                : "r"(t_lane_p + 128));
            alignas(8) unsigned int ks_1[1];
            ks_1[0] = kw_1[0] & m_f;
            alignas(8) float km_1[2];
            #pragma unroll
            for (int _pair = 0; _pair < 1; _pair++) {
                (&km_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(ks_1[_pair]) << 16);
                (&km_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(ks_1[_pair]) & 0xffff0000u);
            }
            alignas(8) unsigned int qsel_1[1];
            qsel_1[0] = qw_0[0] & m_f;
            alignas(8) float qm_1[2];
            #pragma unroll
            for (int _pair = 0; _pair < 1; _pair++) {
                (&qm_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qsel_1[_pair]) << 16);
                (&qm_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qsel_1[_pair]) & 0xffff0000u);
            }
            float e0_1 = approx_exp2(gp_0[0]);
            float e1_1 = approx_exp2(gp_0[1]);
            float2 _f2_5 = make_float2(e0_1, e1_1);
            float2 _f32x2_mul_a_174 = make_float2(km_1[0], km_1[1]);
            float2 _f32x2_mul_b_175 = make_float2(bt_f, bt_f);
            float2 kbt_1;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kbt_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_174), "l"(*(const unsigned long long*)&_f32x2_mul_b_175));
            float kb0_1 = (float)(__nv_bfloat16)kbt_1.x;
            float kb1_1 = (float)(__nv_bfloat16)kbt_1.y;
            float2 _f32x2_mul_a_176 = make_float2(kb0_1, kb1_1);
            float2 kb2_1;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kb2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_176), "l"(*(const unsigned long long*)&_f2_5));
            float _fma0_1;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma0_1) : "f"(tp_1[0]), "f"(rcp_f), "f"(-gp_0[0]));
            float _fma1_1;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma1_1) : "f"(tp_1[1]), "f"(rcp_f), "f"(-gp_0[1]));
            float x0_2 = approx_exp2(_fma0_1);
            float x1_2 = approx_exp2(_fma1_1);
            float2 _f32x2_mul_a_177 = make_float2(km_1[0], km_1[1]);
            float2 _f32x2_mul_b_178 = make_float2(x0_2, x1_2);
            float2 kg2_1;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kg2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_177), "l"(*(const unsigned long long*)&_f32x2_mul_b_178));
            float2 _f32x2_mul_a_179 = make_float2(qm_1[0], qm_1[1]);
            float2 qg2_1;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&qg2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_179), "l"(*(const unsigned long long*)&_f2_5));
            alignas(8) float pw_1[6];
            pw_1[0] = kb2_1.x;
            pw_1[1] = kb2_1.y;
            pw_1[2] = kg2_1.x;
            pw_1[3] = kg2_1.y;
            pw_1[4] = qg2_1.x;
            pw_1[5] = qg2_1.y;
            alignas(8) unsigned int pk_1[3];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw_1[_lp*2 + 0], pw_1[_lp*2+1 + 0]));
                pk_1[_lp] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_180 = kb_t + 32;
                __builtin_assume(__isGlobal(_gst_180));
                reinterpret_cast<unsigned*>(_gst_180)[0] = reinterpret_cast<unsigned*>(pk_1)[0];
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw_1[_lp*2 + 2], pw_1[_lp*2+1 + 2]));
                pk_1[_lp + 1] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_181 = kg_t + 32;
                __builtin_assume(__isGlobal(_gst_181));
                reinterpret_cast<unsigned*>(_gst_181)[0] = reinterpret_cast<unsigned*>(pk_1 + (1))[0];
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw_1[_lp*2 + 4], pw_1[_lp*2+1 + 4]));
                pk_1[_lp + 2] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_182 = qg_t + 32;
                __builtin_assume(__isGlobal(_gst_182));
                reinterpret_cast<unsigned*>(_gst_182)[0] = reinterpret_cast<unsigned*>(pk_1 + (2))[0];
            }
        }
        mbarrier_wait(ring_empty_addr + 8, _phase_ring_empty_1);
        _phase_ring_empty_1 ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 8192), "f"(bv[0]), "f"(bv[1]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 8192 + 2048), "f"(bv[2]), "f"(bv[3]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 8192 + 4096), "f"(bv[4]), "f"(bv[5]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 8192 + 6144), "f"(bv[6]), "f"(bv[7]) : "memory");
        if (q4 <= i) {
            alignas(8) float an_1[8];
            int aa_1 = gk0 + 8192 + i * 2048 + an_lane;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&an_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&an_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&an_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&an_1[(0) + 3]))
                : "r"(aa_1));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&an_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&an_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&an_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&an_1[(4) + 3]))
                : "r"(aa_1 + 16));
            int use_gc_1 = 0;
            if (q4 == i) {
                use_gc_1 = 1;
            }
            int s_off_1 = q4 * 2048;
            int ga_1 = gk0 + 8192 + g_lane + s_off_1;
            int ka_1 = k_addr + kl1 + s_off_1;
            alignas(8) float g_0_1[8];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&g_0_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_1[(0) + 3]))
                : "r"(ga_1));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&g_0_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_1[(4) + 3]))
                : "r"(ga_1 ^ 16));
            alignas(8) unsigned int kw_2[4];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&kw_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&kw_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kw_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kw_2[(0) + 3]))
                : "r"(ka_1));
            alignas(8) float unpack_bf16_1[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                (&unpack_bf16_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(kw_2[_pair]) << 16);
                (&unpack_bf16_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(kw_2[_pair]) & 0xffff0000u);
            }
            float shift_4 = 0.0f;
            if (use_gc_1 != 0) {
                shift_4 = 21.640425f;
            }
            float2 f2_1 = make_float2(shift_4, shift_4);
            alignas(8) float v_1[8];
            #pragma unroll
            for (int e_5 = 0; e_5 < 8; e_5 += 2) {
                float2 d2_4 = sub_f32x2(sub_f32x2(make_float2(an_1[e_5], an_1[e_5 + 1]), f2_1), make_float2(g_0_1[e_5], g_0_1[e_5 + 1]));
                float x0_3 = approx_exp2(d2_4.x);
                float x1_3 = approx_exp2(d2_4.y);
                float2 _f32x2_mul_a_183 = make_float2(x0_3, x1_3);
                float2 _f32x2_mul_b_184 = make_float2(unpack_bf16_1[e_5], unpack_bf16_1[e_5 + 1]);
                float2 v2_1;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&v2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_183), "l"(*(const unsigned long long*)&_f32x2_mul_b_184));
                v_1[e_5] = v2_1.x;
                v_1[e_5 + 1] = v2_1.y;
            }
            if (s_row >= clen) {
                #pragma unroll
                for (int e_6 = 0; e_6 < 8; e_6++) {
                    v_1[e_6] = 0.0f;
                }
            }
            asm volatile(
                "tcgen05.st.sync.aligned.16x32bx2.x8.b32"
                " [%0], 8, {%1, %2, %3, %4, %5, %6, %7, %8};"
                :: "r"(a_taddr + 32), "r"(*reinterpret_cast<const uint32_t*>(&v_1[0])), "r"(*reinterpret_cast<const uint32_t*>(&v_1[1])), "r"(*reinterpret_cast<const uint32_t*>(&v_1[2])), "r"(*reinterpret_cast<const uint32_t*>(&v_1[3])), "r"(*reinterpret_cast<const uint32_t*>(&v_1[4])), "r"(*reinterpret_cast<const uint32_t*>(&v_1[5])), "r"(*reinterpret_cast<const uint32_t*>(&v_1[6])), "r"(*reinterpret_cast<const uint32_t*>(&v_1[7])));
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;");
        asm volatile("barrier.sync 1, 256;" ::: "memory");
        if (warp == 3) {
            if (elect_sync()) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
                int _smem_desc_lo_185 = (((b_ring_addr) >> 4) & 0x7FFF) + (1) * 512;
#else
                int _smem_desc_lo_185 = (((b_ring_addr) >> 4) & 0x3FFF) + (1) * 512;
#endif
                asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x40004040;\n\t"
            "mov.b32 id, 68159760;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"(tmem_acc), "r"(_smem_desc_lo_185), "r"(tmem_acc + 96), "r"(1) : "memory");
                tcgen05_commit(ring_empty_addr + 8);
                asm volatile("tcgen05.fence::before_thread_sync;");
                int i_n_1 = i + 1;
                if (i_n_1 < 4) {
                    mbarrier_arrive_expect_tx(q_full_addr + (qs) * 8, 1024);
                    tma_3d_gmem2smem(q_p_addr + qs * 1024, (&q_raw_tma), 0, qk_head, ext0_i + i_n_1 * 16, q_full_addr + (qs) * 8);
                }
            }
        }
        qs += 1;
        if (qs == 3) { qs = 0; _phase_q_full ^= 1; }
        mbarrier_wait(q_full_addr + (qs) * 8, _phase_q_full);
        alignas(8) float gp_1[2];
        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gp_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&gp_1[(0) + 1]))
            : "r"(g_t + 16384));
        alignas(8) float anp_1[2];
        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&anp_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&anp_1[(0) + 1]))
            : "r"(an_t + 16384));
        alignas(8) unsigned int qw_1[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qw_1[0])) : "r"(q_lane_p + (int)qs * 1024));
        alignas(8) unsigned int kw_3[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&kw_3[0])) : "r"(k_t + 8192));
        alignas(8) float rq_r_1[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&rq_r_1[0])) : "r"((int)rq_s_addr + t_p_1 * 4));
        float rq_1 = rq_r_1[0];
        alignas(8) float qu_1[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&qu_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qw_1[_pair]) << 16);
            (&qu_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qw_1[_pair]) & 0xffff0000u);
        }
        float2 _f32x2_mul_a_186 = make_float2(qu_1[0], qu_1[1]);
        float2 _f32x2_mul_b_187 = make_float2(rq_1, rq_1);
        float2 qn2_1;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&qn2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_186), "l"(*(const unsigned long long*)&_f32x2_mul_b_187));
        alignas(8) float qn_2[2];
        qn_2[0] = qn2_1.x;
        qn_2[1] = qn2_1.y;
        #pragma unroll
        for (int _lp = 0; _lp < 1; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(qn_2[_lp*2 + 0], qn_2[_lp*2+1 + 0]));
            qw_1[_lp] = *(uint32_t*)&_bf2;
        }
        qw_1[0] = qw_1[0] & m_f;
        alignas(8) float qf_1[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&qf_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qw_1[_pair]) << 16);
            (&qf_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qw_1[_pair]) & 0xffff0000u);
        }
        alignas(8) float kf_1[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&kf_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(kw_3[_pair]) << 16);
            (&kf_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(kw_3[_pair]) & 0xffff0000u);
        }
        alignas(8) float ex_1[2];
        float shift_4_1 = 0.0f;
        float2 d2_4_1 = sub_f32x2(make_float2(gp_1[0], gp_1[1]), sub_f32x2(make_float2(anp_1[0], anp_1[1]), make_float2(shift_4_1, shift_4_1)));
        float _exp2_188 = approx_exp2(d2_4_1.x);
        ex_1[0] = _exp2_188;
        float _exp2_189 = approx_exp2(d2_4_1.y);
        ex_1[1] = _exp2_189;
        if (clen <= t_p_1) {
            ex_1[0] = 0.0f;
            ex_1[1] = 0.0f;
        }
        float2 _f32x2_mul_a_190 = make_float2(qf_1[0], qf_1[1]);
        float2 _f32x2_mul_b_191 = make_float2(ex_1[0], ex_1[1]);
        float2 q2_4;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q2_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_190), "l"(*(const unsigned long long*)&_f32x2_mul_b_191));
        bv[0] = q2_4.x;
        bv[1] = q2_4.y;
        float2 _f32x2_mul_a_192 = make_float2(kf_1[0], kf_1[1]);
        float2 _f32x2_mul_b_193 = make_float2(ex_1[0], ex_1[1]);
        float2 k2_4;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&k2_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_192), "l"(*(const unsigned long long*)&_f32x2_mul_b_193));
        bv[4] = k2_4.x;
        bv[5] = k2_4.y;
        float shift_5 = 0.0f;
        shift_5 = 21.640425f;
        float2 d2_5 = sub_f32x2(make_float2(gp_1[0], gp_1[1]), sub_f32x2(make_float2(anp_1[0], anp_1[1]), make_float2(shift_5, shift_5)));
        float _exp2_194 = approx_exp2(d2_5.x);
        ex_1[0] = _exp2_194;
        float _exp2_195 = approx_exp2(d2_5.y);
        ex_1[1] = _exp2_195;
        if (clen <= t_p_1) {
            ex_1[0] = 0.0f;
            ex_1[1] = 0.0f;
        }
        float2 _f32x2_mul_a_196 = make_float2(qf_1[0], qf_1[1]);
        float2 _f32x2_mul_b_197 = make_float2(ex_1[0], ex_1[1]);
        float2 q2_5;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q2_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_196), "l"(*(const unsigned long long*)&_f32x2_mul_b_197));
        bv[2] = q2_5.x;
        bv[3] = q2_5.y;
        float2 _f32x2_mul_a_198 = make_float2(kf_1[0], kf_1[1]);
        float2 _f32x2_mul_b_199 = make_float2(ex_1[0], ex_1[1]);
        float2 k2_5;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&k2_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_198), "l"(*(const unsigned long long*)&_f32x2_mul_b_199));
        bv[6] = k2_5.x;
        bv[7] = k2_5.y;
        if (write_prep != 0) {
            alignas(8) float tp_2[2];
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&tp_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&tp_2[(0) + 1]))
                : "r"(t_lane_p + 256));
            alignas(8) unsigned int ks_2[1];
            ks_2[0] = kw_3[0] & m_f;
            alignas(8) float km_2[2];
            #pragma unroll
            for (int _pair = 0; _pair < 1; _pair++) {
                (&km_2[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(ks_2[_pair]) << 16);
                (&km_2[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(ks_2[_pair]) & 0xffff0000u);
            }
            alignas(8) unsigned int qsel_2[1];
            qsel_2[0] = qw_1[0] & m_f;
            alignas(8) float qm_2[2];
            #pragma unroll
            for (int _pair = 0; _pair < 1; _pair++) {
                (&qm_2[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qsel_2[_pair]) << 16);
                (&qm_2[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qsel_2[_pair]) & 0xffff0000u);
            }
            float e0_2 = approx_exp2(gp_1[0]);
            float e1_2 = approx_exp2(gp_1[1]);
            float2 _f2_6 = make_float2(e0_2, e1_2);
            float2 _f32x2_mul_a_200 = make_float2(km_2[0], km_2[1]);
            float2 _f32x2_mul_b_201 = make_float2(bt_f, bt_f);
            float2 kbt_2;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kbt_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_200), "l"(*(const unsigned long long*)&_f32x2_mul_b_201));
            float kb0_2 = (float)(__nv_bfloat16)kbt_2.x;
            float kb1_2 = (float)(__nv_bfloat16)kbt_2.y;
            float2 _f32x2_mul_a_202 = make_float2(kb0_2, kb1_2);
            float2 kb2_2;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kb2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_202), "l"(*(const unsigned long long*)&_f2_6));
            float _fma0_2;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma0_2) : "f"(tp_2[0]), "f"(rcp_f), "f"(-gp_1[0]));
            float _fma1_2;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma1_2) : "f"(tp_2[1]), "f"(rcp_f), "f"(-gp_1[1]));
            float x0_4 = approx_exp2(_fma0_2);
            float x1_4 = approx_exp2(_fma1_2);
            float2 _f32x2_mul_a_203 = make_float2(km_2[0], km_2[1]);
            float2 _f32x2_mul_b_204 = make_float2(x0_4, x1_4);
            float2 kg2_2;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kg2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_203), "l"(*(const unsigned long long*)&_f32x2_mul_b_204));
            float2 _f32x2_mul_a_205 = make_float2(qm_2[0], qm_2[1]);
            float2 qg2_2;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&qg2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_205), "l"(*(const unsigned long long*)&_f2_6));
            alignas(8) float pw_2[6];
            pw_2[0] = kb2_2.x;
            pw_2[1] = kb2_2.y;
            pw_2[2] = kg2_2.x;
            pw_2[3] = kg2_2.y;
            pw_2[4] = qg2_2.x;
            pw_2[5] = qg2_2.y;
            alignas(8) unsigned int pk_2[3];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw_2[_lp*2 + 0], pw_2[_lp*2+1 + 0]));
                pk_2[_lp] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_206 = kb_t + 64;
                __builtin_assume(__isGlobal(_gst_206));
                reinterpret_cast<unsigned*>(_gst_206)[0] = reinterpret_cast<unsigned*>(pk_2)[0];
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw_2[_lp*2 + 2], pw_2[_lp*2+1 + 2]));
                pk_2[_lp + 1] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_207 = kg_t + 64;
                __builtin_assume(__isGlobal(_gst_207));
                reinterpret_cast<unsigned*>(_gst_207)[0] = reinterpret_cast<unsigned*>(pk_2 + (1))[0];
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw_2[_lp*2 + 4], pw_2[_lp*2+1 + 4]));
                pk_2[_lp + 2] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_208 = qg_t + 64;
                __builtin_assume(__isGlobal(_gst_208));
                reinterpret_cast<unsigned*>(_gst_208)[0] = reinterpret_cast<unsigned*>(pk_2 + (2))[0];
            }
        }
        mbarrier_wait(ring_empty_addr, _phase_ring_empty_0);
        _phase_ring_empty_0 ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p), "f"(bv[0]), "f"(bv[1]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 2048), "f"(bv[2]), "f"(bv[3]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 4096), "f"(bv[4]), "f"(bv[5]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 6144), "f"(bv[6]), "f"(bv[7]) : "memory");
        if (q4 <= i) {
            alignas(8) float an_2[8];
            int aa_2 = gk0 + 16384 + i * 2048 + an_lane;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&an_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&an_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&an_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&an_2[(0) + 3]))
                : "r"(aa_2));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&an_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&an_2[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&an_2[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&an_2[(4) + 3]))
                : "r"(aa_2 + 16));
            int use_gc_2 = 0;
            if (q4 == i) {
                use_gc_2 = 1;
            }
            int s_off_2 = q4 * 2048;
            int ga_2 = gk0 + 16384 + g_lane + s_off_2;
            int ka_2 = k_addr + 8192 + kl0 + s_off_2;
            alignas(8) float g_0_2[8];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&g_0_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_2[(0) + 3]))
                : "r"(ga_2));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&g_0_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_2[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_2[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_2[(4) + 3]))
                : "r"(ga_2 ^ 16));
            alignas(8) unsigned int kw_4[4];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&kw_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&kw_4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kw_4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kw_4[(0) + 3]))
                : "r"(ka_2));
            alignas(8) float unpack_bf16_2[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                (&unpack_bf16_2[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(kw_4[_pair]) << 16);
                (&unpack_bf16_2[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(kw_4[_pair]) & 0xffff0000u);
            }
            float shift_6 = 0.0f;
            if (use_gc_2 != 0) {
                shift_6 = 21.640425f;
            }
            float2 f2_2 = make_float2(shift_6, shift_6);
            alignas(8) float v_2[8];
            #pragma unroll
            for (int e_7 = 0; e_7 < 8; e_7 += 2) {
                float2 d2_6 = sub_f32x2(sub_f32x2(make_float2(an_2[e_7], an_2[e_7 + 1]), f2_2), make_float2(g_0_2[e_7], g_0_2[e_7 + 1]));
                float x0_5 = approx_exp2(d2_6.x);
                float x1_5 = approx_exp2(d2_6.y);
                float2 _f32x2_mul_a_209 = make_float2(x0_5, x1_5);
                float2 _f32x2_mul_b_210 = make_float2(unpack_bf16_2[e_7], unpack_bf16_2[e_7 + 1]);
                float2 v2_2;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&v2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_209), "l"(*(const unsigned long long*)&_f32x2_mul_b_210));
                v_2[e_7] = v2_2.x;
                v_2[e_7 + 1] = v2_2.y;
            }
            if (s_row >= clen) {
                #pragma unroll
                for (int e_8 = 0; e_8 < 8; e_8++) {
                    v_2[e_8] = 0.0f;
                }
            }
            asm volatile(
                "tcgen05.st.sync.aligned.16x32bx2.x8.b32"
                " [%0], 8, {%1, %2, %3, %4, %5, %6, %7, %8};"
                :: "r"(a_taddr), "r"(*reinterpret_cast<const uint32_t*>(&v_2[0])), "r"(*reinterpret_cast<const uint32_t*>(&v_2[1])), "r"(*reinterpret_cast<const uint32_t*>(&v_2[2])), "r"(*reinterpret_cast<const uint32_t*>(&v_2[3])), "r"(*reinterpret_cast<const uint32_t*>(&v_2[4])), "r"(*reinterpret_cast<const uint32_t*>(&v_2[5])), "r"(*reinterpret_cast<const uint32_t*>(&v_2[6])), "r"(*reinterpret_cast<const uint32_t*>(&v_2[7])));
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;");
        asm volatile("barrier.sync 1, 256;" ::: "memory");
        if (warp == 3) {
            if (elect_sync()) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
                int _smem_desc_lo_211 = (((b_ring_addr) >> 4) & 0x7FFF) + (0) * 512;
#else
                int _smem_desc_lo_211 = (((b_ring_addr) >> 4) & 0x3FFF) + (0) * 512;
#endif
                asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x40004040;\n\t"
            "mov.b32 id, 68159760;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"(tmem_acc), "r"(_smem_desc_lo_211), "r"(tmem_acc + 64), "r"(1) : "memory");
                tcgen05_commit(ring_empty_addr);
                asm volatile("tcgen05.fence::before_thread_sync;");
                int i_n_2 = i + 1;
                if (i_n_2 < 4) {
                    mbarrier_arrive_expect_tx(q_full_addr + (qs) * 8, 1024);
                    tma_3d_gmem2smem(q_p_addr + qs * 1024, (&q_raw_tma), 32, qk_head, ext0_i + i_n_2 * 16, q_full_addr + (qs) * 8);
                }
            }
        }
        qs += 1;
        if (qs == 3) { qs = 0; _phase_q_full ^= 1; }
        mbarrier_wait(q_full_addr + (qs) * 8, _phase_q_full);
        alignas(8) float gp_2[2];
        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&gp_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&gp_2[(0) + 1]))
            : "r"(g_t + 24576));
        alignas(8) float anp_2[2];
        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&anp_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&anp_2[(0) + 1]))
            : "r"(an_t + 24576));
        alignas(8) unsigned int qw_2[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qw_2[0])) : "r"(q_lane_p + (int)qs * 1024));
        alignas(8) unsigned int kw_5[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&kw_5[0])) : "r"((k_t ^ 64) + 8192));
        alignas(8) float rq_r_2[1];
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&rq_r_2[0])) : "r"((int)rq_s_addr + t_p_1 * 4));
        float rq_2 = rq_r_2[0];
        alignas(8) float qu_2[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&qu_2[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qw_2[_pair]) << 16);
            (&qu_2[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qw_2[_pair]) & 0xffff0000u);
        }
        float2 _f32x2_mul_a_212 = make_float2(qu_2[0], qu_2[1]);
        float2 _f32x2_mul_b_213 = make_float2(rq_2, rq_2);
        float2 qn2_2;
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&qn2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_212), "l"(*(const unsigned long long*)&_f32x2_mul_b_213));
        alignas(8) float qn_3[2];
        qn_3[0] = qn2_2.x;
        qn_3[1] = qn2_2.y;
        #pragma unroll
        for (int _lp = 0; _lp < 1; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(qn_3[_lp*2 + 0], qn_3[_lp*2+1 + 0]));
            qw_2[_lp] = *(uint32_t*)&_bf2;
        }
        qw_2[0] = qw_2[0] & m_f;
        alignas(8) float qf_2[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&qf_2[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qw_2[_pair]) << 16);
            (&qf_2[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qw_2[_pair]) & 0xffff0000u);
        }
        alignas(8) float kf_2[2];
        #pragma unroll
        for (int _pair = 0; _pair < 1; _pair++) {
            (&kf_2[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(kw_5[_pair]) << 16);
            (&kf_2[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(kw_5[_pair]) & 0xffff0000u);
        }
        alignas(8) float ex_2[2];
        float shift_6_1 = 0.0f;
        float2 d2_6_1 = sub_f32x2(make_float2(gp_2[0], gp_2[1]), sub_f32x2(make_float2(anp_2[0], anp_2[1]), make_float2(shift_6_1, shift_6_1)));
        float _exp2_214 = approx_exp2(d2_6_1.x);
        ex_2[0] = _exp2_214;
        float _exp2_215 = approx_exp2(d2_6_1.y);
        ex_2[1] = _exp2_215;
        if (clen <= t_p_1) {
            ex_2[0] = 0.0f;
            ex_2[1] = 0.0f;
        }
        float2 _f32x2_mul_a_216 = make_float2(qf_2[0], qf_2[1]);
        float2 _f32x2_mul_b_217 = make_float2(ex_2[0], ex_2[1]);
        float2 q2_6;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q2_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_216), "l"(*(const unsigned long long*)&_f32x2_mul_b_217));
        bv[0] = q2_6.x;
        bv[1] = q2_6.y;
        float2 _f32x2_mul_a_218 = make_float2(kf_2[0], kf_2[1]);
        float2 _f32x2_mul_b_219 = make_float2(ex_2[0], ex_2[1]);
        float2 k2_6;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&k2_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_218), "l"(*(const unsigned long long*)&_f32x2_mul_b_219));
        bv[4] = k2_6.x;
        bv[5] = k2_6.y;
        float shift_7 = 0.0f;
        shift_7 = 21.640425f;
        float2 d2_7 = sub_f32x2(make_float2(gp_2[0], gp_2[1]), sub_f32x2(make_float2(anp_2[0], anp_2[1]), make_float2(shift_7, shift_7)));
        float _exp2_220 = approx_exp2(d2_7.x);
        ex_2[0] = _exp2_220;
        float _exp2_221 = approx_exp2(d2_7.y);
        ex_2[1] = _exp2_221;
        if (clen <= t_p_1) {
            ex_2[0] = 0.0f;
            ex_2[1] = 0.0f;
        }
        float2 _f32x2_mul_a_222 = make_float2(qf_2[0], qf_2[1]);
        float2 _f32x2_mul_b_223 = make_float2(ex_2[0], ex_2[1]);
        float2 q2_7;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q2_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_222), "l"(*(const unsigned long long*)&_f32x2_mul_b_223));
        bv[2] = q2_7.x;
        bv[3] = q2_7.y;
        float2 _f32x2_mul_a_224 = make_float2(kf_2[0], kf_2[1]);
        float2 _f32x2_mul_b_225 = make_float2(ex_2[0], ex_2[1]);
        float2 k2_7;
        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&k2_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_224), "l"(*(const unsigned long long*)&_f32x2_mul_b_225));
        bv[6] = k2_7.x;
        bv[7] = k2_7.y;
        if (write_prep != 0) {
            alignas(8) float tp_3[2];
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&tp_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&tp_3[(0) + 1]))
                : "r"(t_lane_p + 384));
            alignas(8) unsigned int ks_3[1];
            ks_3[0] = kw_5[0] & m_f;
            alignas(8) float km_3[2];
            #pragma unroll
            for (int _pair = 0; _pair < 1; _pair++) {
                (&km_3[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(ks_3[_pair]) << 16);
                (&km_3[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(ks_3[_pair]) & 0xffff0000u);
            }
            alignas(8) unsigned int qsel_3[1];
            qsel_3[0] = qw_2[0] & m_f;
            alignas(8) float qm_3[2];
            #pragma unroll
            for (int _pair = 0; _pair < 1; _pair++) {
                (&qm_3[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(qsel_3[_pair]) << 16);
                (&qm_3[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(qsel_3[_pair]) & 0xffff0000u);
            }
            float e0_3 = approx_exp2(gp_2[0]);
            float e1_3 = approx_exp2(gp_2[1]);
            float2 _f2_7 = make_float2(e0_3, e1_3);
            float2 _f32x2_mul_a_226 = make_float2(km_3[0], km_3[1]);
            float2 _f32x2_mul_b_227 = make_float2(bt_f, bt_f);
            float2 kbt_3;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kbt_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_226), "l"(*(const unsigned long long*)&_f32x2_mul_b_227));
            float kb0_3 = (float)(__nv_bfloat16)kbt_3.x;
            float kb1_3 = (float)(__nv_bfloat16)kbt_3.y;
            float2 _f32x2_mul_a_228 = make_float2(kb0_3, kb1_3);
            float2 kb2_3;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kb2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_228), "l"(*(const unsigned long long*)&_f2_7));
            float _fma0_3;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma0_3) : "f"(tp_3[0]), "f"(rcp_f), "f"(-gp_2[0]));
            float _fma1_3;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma1_3) : "f"(tp_3[1]), "f"(rcp_f), "f"(-gp_2[1]));
            float x0_6 = approx_exp2(_fma0_3);
            float x1_6 = approx_exp2(_fma1_3);
            float2 _f32x2_mul_a_229 = make_float2(km_3[0], km_3[1]);
            float2 _f32x2_mul_b_230 = make_float2(x0_6, x1_6);
            float2 kg2_3;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kg2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_229), "l"(*(const unsigned long long*)&_f32x2_mul_b_230));
            float2 _f32x2_mul_a_231 = make_float2(qm_3[0], qm_3[1]);
            float2 qg2_3;
            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&qg2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_231), "l"(*(const unsigned long long*)&_f2_7));
            alignas(8) float pw_3[6];
            pw_3[0] = kb2_3.x;
            pw_3[1] = kb2_3.y;
            pw_3[2] = kg2_3.x;
            pw_3[3] = kg2_3.y;
            pw_3[4] = qg2_3.x;
            pw_3[5] = qg2_3.y;
            alignas(8) unsigned int pk_3[3];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw_3[_lp*2 + 0], pw_3[_lp*2+1 + 0]));
                pk_3[_lp] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_232 = kb_t + 96;
                __builtin_assume(__isGlobal(_gst_232));
                reinterpret_cast<unsigned*>(_gst_232)[0] = reinterpret_cast<unsigned*>(pk_3)[0];
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw_3[_lp*2 + 2], pw_3[_lp*2+1 + 2]));
                pk_3[_lp + 1] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_233 = kg_t + 96;
                __builtin_assume(__isGlobal(_gst_233));
                reinterpret_cast<unsigned*>(_gst_233)[0] = reinterpret_cast<unsigned*>(pk_3 + (1))[0];
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(pw_3[_lp*2 + 4], pw_3[_lp*2+1 + 4]));
                pk_3[_lp + 2] = *(uint32_t*)&_bf2;
            }
            {
                auto _gst_234 = qg_t + 96;
                __builtin_assume(__isGlobal(_gst_234));
                reinterpret_cast<unsigned*>(_gst_234)[0] = reinterpret_cast<unsigned*>(pk_3 + (2))[0];
            }
        }
        mbarrier_wait(ring_empty_addr + 8, _phase_ring_empty_1);
        _phase_ring_empty_1 ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 8192), "f"(bv[0]), "f"(bv[1]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 8192 + 2048), "f"(bv[2]), "f"(bv[3]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 8192 + 4096), "f"(bv[4]), "f"(bv[5]) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(b_lane_p + 8192 + 6144), "f"(bv[6]), "f"(bv[7]) : "memory");
        if (q4 <= i) {
            alignas(8) float an_3[8];
            int aa_3 = gk0 + 24576 + i * 2048 + an_lane;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&an_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&an_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&an_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&an_3[(0) + 3]))
                : "r"(aa_3));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&an_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&an_3[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&an_3[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&an_3[(4) + 3]))
                : "r"(aa_3 + 16));
            int use_gc_3 = 0;
            if (q4 == i) {
                use_gc_3 = 1;
            }
            int s_off_3 = q4 * 2048;
            int ga_3 = gk0 + 24576 + g_lane + s_off_3;
            int ka_3 = k_addr + 8192 + kl1 + s_off_3;
            alignas(8) float g_0_3[8];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&g_0_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_3[(0) + 3]))
                : "r"(ga_3));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&g_0_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_3[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_3[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g_0_3[(4) + 3]))
                : "r"(ga_3 ^ 16));
            alignas(8) unsigned int kw_6[4];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&kw_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&kw_6[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kw_6[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kw_6[(0) + 3]))
                : "r"(ka_3));
            alignas(8) float unpack_bf16_3[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                (&unpack_bf16_3[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(kw_6[_pair]) << 16);
                (&unpack_bf16_3[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(kw_6[_pair]) & 0xffff0000u);
            }
            float shift_8 = 0.0f;
            if (use_gc_3 != 0) {
                shift_8 = 21.640425f;
            }
            float2 f2_3 = make_float2(shift_8, shift_8);
            alignas(8) float v_3[8];
            #pragma unroll
            for (int e_9 = 0; e_9 < 8; e_9 += 2) {
                float2 d2_8 = sub_f32x2(sub_f32x2(make_float2(an_3[e_9], an_3[e_9 + 1]), f2_3), make_float2(g_0_3[e_9], g_0_3[e_9 + 1]));
                float x0_7 = approx_exp2(d2_8.x);
                float x1_7 = approx_exp2(d2_8.y);
                float2 _f32x2_mul_a_235 = make_float2(x0_7, x1_7);
                float2 _f32x2_mul_b_236 = make_float2(unpack_bf16_3[e_9], unpack_bf16_3[e_9 + 1]);
                float2 v2_3;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&v2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_235), "l"(*(const unsigned long long*)&_f32x2_mul_b_236));
                v_3[e_9] = v2_3.x;
                v_3[e_9 + 1] = v2_3.y;
            }
            if (s_row >= clen) {
                #pragma unroll
                for (int e_10 = 0; e_10 < 8; e_10++) {
                    v_3[e_10] = 0.0f;
                }
            }
            asm volatile(
                "tcgen05.st.sync.aligned.16x32bx2.x8.b32"
                " [%0], 8, {%1, %2, %3, %4, %5, %6, %7, %8};"
                :: "r"(a_taddr + 32), "r"(*reinterpret_cast<const uint32_t*>(&v_3[0])), "r"(*reinterpret_cast<const uint32_t*>(&v_3[1])), "r"(*reinterpret_cast<const uint32_t*>(&v_3[2])), "r"(*reinterpret_cast<const uint32_t*>(&v_3[3])), "r"(*reinterpret_cast<const uint32_t*>(&v_3[4])), "r"(*reinterpret_cast<const uint32_t*>(&v_3[5])), "r"(*reinterpret_cast<const uint32_t*>(&v_3[6])), "r"(*reinterpret_cast<const uint32_t*>(&v_3[7])));
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;");
        asm volatile("barrier.sync 1, 256;" ::: "memory");
        if (warp == 3) {
            if (elect_sync()) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
                int _smem_desc_lo_237 = (((b_ring_addr) >> 4) & 0x7FFF) + (1) * 512;
#else
                int _smem_desc_lo_237 = (((b_ring_addr) >> 4) & 0x3FFF) + (1) * 512;
#endif
                asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x40004040;\n\t"
            "mov.b32 id, 68159760;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"(tmem_acc), "r"(_smem_desc_lo_237), "r"(tmem_acc + 96), "r"(1) : "memory");
                tcgen05_commit(ring_empty_addr + 8);
                tcgen05_commit(acc_done_addr);
                asm volatile("tcgen05.fence::before_thread_sync;");
                int i_n_3 = i + 1;
                if (i_n_3 < 4) {
                    mbarrier_arrive_expect_tx(q_full_addr + (qs) * 8, 1024);
                    tma_3d_gmem2smem(q_p_addr + qs * 1024, (&q_raw_tma), 64, qk_head, ext0_i + i_n_3 * 16, q_full_addr + (qs) * 8);
                }
            }
        }
        qs += 1;
        if (qs == 3) { qs = 0; _phase_q_full ^= 1; }
    }
    mbarrier_wait_hint(acc_done_addr, _phase_acc_done_0, 1000000);
    _phase_acc_done_0 ^= 1;
    asm volatile("tcgen05.fence::after_thread_sync;");
    int tbase_1 = 48;
    if (q4 <= 3) {
        int col_3 = h4 * 32;
        if (q4 == 3) {
            col_3 = col_3 + 16;
        }
        alignas(8) float _tmem_load_1[8];
        asm volatile(
            "tcgen05.ld.sync.aligned.16x32bx2.x8.b32"
            " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], 8;"
            : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[7]))
            : "r"(taddr + (unsigned int)row_base + (unsigned int)col_3));
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        if (h4 == 0) {
            #pragma unroll
            for (int j_7 = 0; j_7 < 8; j_7++) {
                _tmem_load_1[j_7] = _tmem_load_1[j_7] * scale;
            }
            if (q4 == 3) {
                #pragma unroll
                for (int j_8 = 0; j_8 < 8; j_8++) {
                    if (sl > th + j_8) {
                        _tmem_load_1[j_8] = 0.0f;
                    }
                }
            }
            int sl_0_1 = lane_1 % 16;
            int th_1_1 = lane_1 / 16 * 8;
            #pragma unroll
            for (int j_2_1 = 0; j_2_1 < 8; j_2_1++) {
                {
                    uint32_t _addr_238 = static_cast<uint32_t>(gk0 + w * 1152 + ((th_1_1 + j_2_1) * 18 + sl_0_1) * 4);
                    asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_238), "f"(_tmem_load_1[j_2_1]) : "memory");
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
            int tl_1 = lane_1 / 2;
            int hh_2_1 = lane_1 % 2 * 8;
            int raddr_1 = gk0 + w * 1152 + (tl_1 * 18 + hh_2_1) * 4;
            alignas(8) float vals_1[8];
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[(0) + 1]))
                : "r"(raddr_1));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[(2) + 1]))
                : "r"(raddr_1 + 8));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[(4) + 1]))
                : "r"(raddr_1 + 16));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[(6) + 1]))
                : "r"(raddr_1 + 24));
            int t_d_3 = tbase_1 + tl_1;
            int col_1_1 = scol + hh_2_1;
            if (write_ext != 0) {
                if (t_d_3 < clen) {
                    alignas(8) unsigned int packed_4[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 0], vals_1[_lp*2+1 + 0]));
                        packed_4[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 2], vals_1[_lp*2+1 + 2]));
                        packed_4[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 4], vals_1[_lp*2+1 + 4]));
                        packed_4[_lp + 2] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 6], vals_1[_lp*2+1 + 6]));
                        packed_4[_lp + 3] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(aqk_ext + (abase + (long long)(t_d_3 * ars) + (long long)col_1_1))[0] = reinterpret_cast<int4*>(packed_4)[0];
                }
            }
            if (write_int != 0) {
                if (t_d_3 >= clen) {
                    #pragma unroll
                    for (int e_11 = 0; e_11 < 8; e_11++) {
                        vals_1[e_11] = 0.0f;
                    }
                }
                alignas(8) unsigned int packed_1_3[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 0], vals_1[_lp*2+1 + 0]));
                    packed_1_3[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 2], vals_1[_lp*2+1 + 2]));
                    packed_1_3[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 4], vals_1[_lp*2+1 + 4]));
                    packed_1_3[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 6], vals_1[_lp*2+1 + 6]));
                    packed_1_3[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(aqk_int + (ibase + (long long)(t_d_3 * ars) + (long long)col_1_1))[0] = reinterpret_cast<int4*>(packed_1_3)[0];
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
        } else {
            alignas(8) float bt_1[8];
            int baddr_1 = (int)beta_s_addr + (tbase_1 + th) * 4;
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&bt_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&bt_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bt_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bt_1[(0) + 3]))
                : "r"(baddr_1));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&bt_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&bt_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bt_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bt_1[(4) + 3]))
                : "r"(baddr_1 + 16));
            #pragma unroll
            for (int j_9 = 0; j_9 < 8; j_9++) {
                _tmem_load_1[j_9] = _tmem_load_1[j_9] * bt_1[j_9];
            }
            int c4 = sl >> 2;
            int low_1 = (sl & 3) * 4;
            if (q4 == 3) {
                #pragma unroll
                for (int j_10 = 0; j_10 < 8; j_10++) {
                    if (sl >= th + j_10) {
                        _tmem_load_1[j_10] = 0.0f;
                    }
                }
                #pragma unroll
                for (int j_11 = 0; j_11 < 8; j_11++) {
                    _tmem_load_1[j_11] = -_tmem_load_1[j_11];
                }
                int base_t_3 = (int)(aii_s_addr + (unsigned int)(q4 * 1024)) + th * 64 + low_1;
                #pragma unroll
                for (int j_3_1 = 0; j_3_1 < 8; j_3_1++) {
                    {
                        uint32_t _addr_239 = static_cast<uint32_t>(base_t_3 + j_3_1 * 64 + ((c4 ^ j_3_1 >> 1) << 4));
                        asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_239), "f"(_tmem_load_1[j_3_1]) : "memory");
                    }
                }
            } else {
                int lb_1 = (int)l1_s_addr;
                lb_1 = (int)l3_s_addr + q4 * 1024;
                int base_t_4 = lb_1 + th * 64 + low_1;
                #pragma unroll
                for (int j_12 = 0; j_12 < 8; j_12++) {
                    {
                        uint32_t _addr_240 = static_cast<uint32_t>(base_t_4 + j_12 * 64 + ((c4 ^ j_12 >> 1) << 4));
                        asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_240), "f"(_tmem_load_1[j_12]) : "memory");
                    }
                }
            }
        }
    } else if (h4 == 0) {
        alignas(8) float zero8_3[8];
        zero8_3[0] = 0.0f;
        zero8_3[1] = 0.0f;
        zero8_3[2] = 0.0f;
        zero8_3[3] = 0.0f;
        zero8_3[4] = 0.0f;
        zero8_3[5] = 0.0f;
        zero8_3[6] = 0.0f;
        zero8_3[7] = 0.0f;
        int t_d_4 = tbase_1 + lane_1 / 2;
        int col_4 = scol + lane_1 % 2 * 8;
        if (write_ext != 0) {
            if (t_d_4 < clen) {
                alignas(8) unsigned int packed_5[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_3[_lp*2 + 0], zero8_3[_lp*2+1 + 0]));
                    packed_5[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_3[_lp*2 + 2], zero8_3[_lp*2+1 + 2]));
                    packed_5[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_3[_lp*2 + 4], zero8_3[_lp*2+1 + 4]));
                    packed_5[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_3[_lp*2 + 6], zero8_3[_lp*2+1 + 6]));
                    packed_5[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(aqk_ext + (abase + (long long)(t_d_4 * ars) + (long long)col_4))[0] = reinterpret_cast<int4*>(packed_5)[0];
            }
        }
        if (write_int != 0) {
            alignas(8) unsigned int packed_1_4[4];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_3[_lp*2 + 0], zero8_3[_lp*2+1 + 0]));
                packed_1_4[_lp] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_3[_lp*2 + 2], zero8_3[_lp*2+1 + 2]));
                packed_1_4[_lp + 1] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_3[_lp*2 + 4], zero8_3[_lp*2+1 + 4]));
                packed_1_4[_lp + 2] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_3[_lp*2 + 6], zero8_3[_lp*2+1 + 6]));
                packed_1_4[_lp + 3] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(aqk_int + (ibase + (long long)(t_d_4 * ars) + (long long)col_4))[0] = reinterpret_cast<int4*>(packed_1_4)[0];
        }
    } else {
        alignas(8) float zero8_4[8];
        zero8_4[0] = 0.0f;
        zero8_4[1] = 0.0f;
        zero8_4[2] = 0.0f;
        zero8_4[3] = 0.0f;
        zero8_4[4] = 0.0f;
        zero8_4[5] = 0.0f;
        zero8_4[6] = 0.0f;
        zero8_4[7] = 0.0f;
        int t_d_5 = tbase_1 + lane_1 / 2;
        int col_5 = scol + lane_1 % 2 * 8;
        if (write_ext != 0) {
            if (t_d_5 < clen) {
                alignas(8) unsigned int packed_6[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_4[_lp*2 + 0], zero8_4[_lp*2+1 + 0]));
                    packed_6[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_4[_lp*2 + 2], zero8_4[_lp*2+1 + 2]));
                    packed_6[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_4[_lp*2 + 4], zero8_4[_lp*2+1 + 4]));
                    packed_6[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_4[_lp*2 + 6], zero8_4[_lp*2+1 + 6]));
                    packed_6[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(akk_ext + (abase + (long long)(t_d_5 * ars) + (long long)col_5))[0] = reinterpret_cast<int4*>(packed_6)[0];
            }
        }
        if (write_int != 0) {
            alignas(8) unsigned int packed_1_5[4];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_4[_lp*2 + 0], zero8_4[_lp*2+1 + 0]));
                packed_1_5[_lp] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_4[_lp*2 + 2], zero8_4[_lp*2+1 + 2]));
                packed_1_5[_lp + 1] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_4[_lp*2 + 4], zero8_4[_lp*2+1 + 4]));
                packed_1_5[_lp + 2] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero8_4[_lp*2 + 6], zero8_4[_lp*2+1 + 6]));
                packed_1_5[_lp + 3] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(akk_int + (ibase + (long long)(t_d_5 * ars) + (long long)col_5))[0] = reinterpret_cast<int4*>(packed_1_5)[0];
        }
    }
    if (h4 == 0) {
        asm volatile("tcgen05.fence::before_thread_sync;");
        asm volatile("barrier.arrive 3, 256;" ::: "memory");
        alignas(8) float zero16[16];
        zero16[0] = 0.0f;
        zero16[1] = 0.0f;
        zero16[2] = 0.0f;
        zero16[3] = 0.0f;
        zero16[4] = 0.0f;
        zero16[5] = 0.0f;
        zero16[6] = 0.0f;
        zero16[7] = 0.0f;
        zero16[8] = 0.0f;
        zero16[9] = 0.0f;
        zero16[10] = 0.0f;
        zero16[11] = 0.0f;
        zero16[12] = 0.0f;
        zero16[13] = 0.0f;
        zero16[14] = 0.0f;
        zero16[15] = 0.0f;
        if (q4 != 0) {
            tmem_st_x16_f32(taddr + (unsigned int)row_base, zero16);
        }
        if (q4 != 1) {
            tmem_st_x16_f32(taddr + (unsigned int)row_base + 16, zero16);
        }
        if (q4 == 3) {
            tmem_st_x16_f32(taddr + (unsigned int)row_base + 32, zero16);
        }
        if (q4 != 3) {
            tmem_st_x16_f32(taddr + (unsigned int)row_base + 48, zero16);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    alignas(8) float Ai[16];
    if (h4 != 0) {
        asm volatile("tcgen05.fence::before_thread_sync;");
        asm volatile("barrier.sync 2, 128;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;");
        alignas(8) float lcol[16];
        int c4_1 = (lane_1 & 15) >> 2;
        int tile_q = (int)(aii_s_addr + (unsigned int)(q4 * 1024));
        int cbase = tile_q + (lane_1 & 3) * 4;
        #pragma unroll
        for (int r_2 = 0; r_2 < 16; r_2++) {
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&lcol[r_2])) : "r"(cbase + r_2 * 64 + ((c4_1 ^ r_2 >> 1 & 3) << 4)));
        }
        #pragma unroll
        for (int r_0 = 0; r_0 < 16; r_0++) {
            float a_r = 0.0f;
            if (lane_1 < 16) {
                a_r = lcol[r_0];
            }
            Ai[r_0] = a_r;
        }
        alignas(8) float ra[4];
        alignas(8) float rb_0[4];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra[0])), "=r"(*reinterpret_cast<uint32_t*>(&ra[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra[(0) + 3]))
            : "r"(tile_q + 144));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&rb_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_0[(0) + 3]))
            : "r"(tile_q + 208));
        float a_c = Ai[2];
        float b_c = Ai[3];
        float2 tot2 = make_float2(a_c, b_c);
        #pragma unroll
        for (int jj = 0; jj < 2; jj++) {
            float a_j = ra[jj];
            float b_j = rb_0[jj];
            tot2 = fma_f32x2_rn_ftz(make_float2(a_j, b_j), make_float2(Ai[jj], Ai[jj]), tot2);
        }
        Ai[2] = tot2.x;
        float b_i = rb_0[2];
        float tot_b = tot2.y;
        tot_b = __fmaf_rn(b_i, Ai[2], tot_b);
        Ai[3] = tot_b;
        alignas(8) float ra_1[4];
        alignas(8) float rb_2[8];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&ra_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_1[(0) + 3]))
            : "r"(tile_q + 288));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&rb_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_2[(0) + 3]))
            : "r"(tile_q + 352));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&rb_2[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_2[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_2[(4) + 3]))
            : "r"(tile_q + 368));
        float a_c_3 = Ai[4];
        float b_c_4 = Ai[5];
        float2 tot2_5 = make_float2(a_c_3, b_c_4);
        #pragma unroll
        for (int jj_1 = 0; jj_1 < 4; jj_1++) {
            float a_j_1 = ra_1[jj_1];
            float b_j_1 = rb_2[jj_1];
            tot2_5 = fma_f32x2_rn_ftz(make_float2(a_j_1, b_j_1), make_float2(Ai[jj_1], Ai[jj_1]), tot2_5);
        }
        Ai[4] = tot2_5.x;
        float b_i_6 = rb_2[4];
        float tot_b_7 = tot2_5.y;
        tot_b_7 = __fmaf_rn(b_i_6, Ai[4], tot_b_7);
        Ai[5] = tot_b_7;
        alignas(8) float ra_8[8];
        alignas(8) float rb_9[8];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_8[0])), "=r"(*reinterpret_cast<uint32_t*>(&ra_8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_8[(0) + 3]))
            : "r"(tile_q + 432));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_8[4])), "=r"(*reinterpret_cast<uint32_t*>(&ra_8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_8[(4) + 3]))
            : "r"(tile_q + 416));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_9[0])), "=r"(*reinterpret_cast<uint32_t*>(&rb_9[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_9[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_9[(0) + 3]))
            : "r"(tile_q + 496));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_9[4])), "=r"(*reinterpret_cast<uint32_t*>(&rb_9[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_9[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_9[(4) + 3]))
            : "r"(tile_q + 480));
        float a_c_10 = Ai[6];
        float b_c_11 = Ai[7];
        float2 tot2_12 = make_float2(a_c_10, b_c_11);
        #pragma unroll
        for (int jj_2 = 0; jj_2 < 6; jj_2++) {
            float a_j_2 = ra_8[jj_2];
            float b_j_2 = rb_9[jj_2];
            tot2_12 = fma_f32x2_rn_ftz(make_float2(a_j_2, b_j_2), make_float2(Ai[jj_2], Ai[jj_2]), tot2_12);
        }
        Ai[6] = tot2_12.x;
        float b_i_13 = rb_9[6];
        float tot_b_14 = tot2_12.y;
        tot_b_14 = __fmaf_rn(b_i_13, Ai[6], tot_b_14);
        Ai[7] = tot_b_14;
        alignas(8) float ra_15[8];
        alignas(8) float rb_16[12];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_15[0])), "=r"(*reinterpret_cast<uint32_t*>(&ra_15[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_15[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_15[(0) + 3]))
            : "r"(tile_q + 512));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_15[4])), "=r"(*reinterpret_cast<uint32_t*>(&ra_15[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_15[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_15[(4) + 3]))
            : "r"(tile_q + 528));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_16[0])), "=r"(*reinterpret_cast<uint32_t*>(&rb_16[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_16[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_16[(0) + 3]))
            : "r"(tile_q + 576));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_16[4])), "=r"(*reinterpret_cast<uint32_t*>(&rb_16[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_16[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_16[(4) + 3]))
            : "r"(tile_q + 592));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_16[8])), "=r"(*reinterpret_cast<uint32_t*>(&rb_16[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_16[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_16[(8) + 3]))
            : "r"(tile_q + 608));
        float a_c_17 = Ai[8];
        float b_c_18 = Ai[9];
        float2 tot2_19 = make_float2(a_c_17, b_c_18);
        #pragma unroll
        for (int jj_3 = 0; jj_3 < 8; jj_3++) {
            float a_j_3 = ra_15[jj_3];
            float b_j_3 = rb_16[jj_3];
            tot2_19 = fma_f32x2_rn_ftz(make_float2(a_j_3, b_j_3), make_float2(Ai[jj_3], Ai[jj_3]), tot2_19);
        }
        Ai[8] = tot2_19.x;
        float b_i_20 = rb_16[8];
        float tot_b_21 = tot2_19.y;
        tot_b_21 = __fmaf_rn(b_i_20, Ai[8], tot_b_21);
        Ai[9] = tot_b_21;
        alignas(8) float ra_22[12];
        alignas(8) float rb_23[12];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_22[0])), "=r"(*reinterpret_cast<uint32_t*>(&ra_22[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_22[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_22[(0) + 3]))
            : "r"(tile_q + 656));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_22[4])), "=r"(*reinterpret_cast<uint32_t*>(&ra_22[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_22[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_22[(4) + 3]))
            : "r"(tile_q + 640));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_22[8])), "=r"(*reinterpret_cast<uint32_t*>(&ra_22[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_22[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_22[(8) + 3]))
            : "r"(tile_q + 688));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_23[0])), "=r"(*reinterpret_cast<uint32_t*>(&rb_23[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_23[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_23[(0) + 3]))
            : "r"(tile_q + 720));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_23[4])), "=r"(*reinterpret_cast<uint32_t*>(&rb_23[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_23[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_23[(4) + 3]))
            : "r"(tile_q + 704));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_23[8])), "=r"(*reinterpret_cast<uint32_t*>(&rb_23[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_23[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_23[(8) + 3]))
            : "r"(tile_q + 752));
        float a_c_24 = Ai[10];
        float b_c_25 = Ai[11];
        float2 tot2_26 = make_float2(a_c_24, b_c_25);
        #pragma unroll
        for (int jj_4 = 0; jj_4 < 10; jj_4++) {
            float a_j_4 = ra_22[jj_4];
            float b_j_4 = rb_23[jj_4];
            tot2_26 = fma_f32x2_rn_ftz(make_float2(a_j_4, b_j_4), make_float2(Ai[jj_4], Ai[jj_4]), tot2_26);
        }
        Ai[10] = tot2_26.x;
        float b_i_27 = rb_23[10];
        float tot_b_28 = tot2_26.y;
        tot_b_28 = __fmaf_rn(b_i_27, Ai[10], tot_b_28);
        Ai[11] = tot_b_28;
        alignas(8) float ra_29[12];
        alignas(8) float rb_30[16];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_29[0])), "=r"(*reinterpret_cast<uint32_t*>(&ra_29[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_29[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_29[(0) + 3]))
            : "r"(tile_q + 800));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_29[4])), "=r"(*reinterpret_cast<uint32_t*>(&ra_29[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_29[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_29[(4) + 3]))
            : "r"(tile_q + 816));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_29[8])), "=r"(*reinterpret_cast<uint32_t*>(&ra_29[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_29[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_29[(8) + 3]))
            : "r"(tile_q + 768));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_30[0])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(0) + 3]))
            : "r"(tile_q + 864));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_30[4])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(4) + 3]))
            : "r"(tile_q + 880));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_30[8])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(8) + 3]))
            : "r"(tile_q + 832));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_30[12])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_30[(12) + 3]))
            : "r"(tile_q + 848));
        float a_c_31 = Ai[12];
        float b_c_32 = Ai[13];
        float2 tot2_33 = make_float2(a_c_31, b_c_32);
        #pragma unroll
        for (int jj_5 = 0; jj_5 < 12; jj_5++) {
            float a_j_5 = ra_29[jj_5];
            float b_j_5 = rb_30[jj_5];
            tot2_33 = fma_f32x2_rn_ftz(make_float2(a_j_5, b_j_5), make_float2(Ai[jj_5], Ai[jj_5]), tot2_33);
        }
        Ai[12] = tot2_33.x;
        float b_i_34 = rb_30[12];
        float tot_b_35 = tot2_33.y;
        tot_b_35 = __fmaf_rn(b_i_34, Ai[12], tot_b_35);
        Ai[13] = tot_b_35;
        alignas(8) float ra_36[16];
        alignas(8) float rb_37[16];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_36[0])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(0) + 3]))
            : "r"(tile_q + 944));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_36[4])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(4) + 3]))
            : "r"(tile_q + 928));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_36[8])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(8) + 3]))
            : "r"(tile_q + 912));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&ra_36[12])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ra_36[(12) + 3]))
            : "r"(tile_q + 896));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_37[0])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(0) + 3]))
            : "r"(tile_q + 1008));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_37[4])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(4) + 3]))
            : "r"(tile_q + 992));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_37[8])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(8) + 3]))
            : "r"(tile_q + 976));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rb_37[12])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rb_37[(12) + 3]))
            : "r"(tile_q + 960));
        float a_c_38 = Ai[14];
        float b_c_39 = Ai[15];
        float2 tot2_40 = make_float2(a_c_38, b_c_39);
        #pragma unroll
        for (int jj_6 = 0; jj_6 < 14; jj_6++) {
            float a_j_6 = ra_36[jj_6];
            float b_j_6 = rb_37[jj_6];
            tot2_40 = fma_f32x2_rn_ftz(make_float2(a_j_6, b_j_6), make_float2(Ai[jj_6], Ai[jj_6]), tot2_40);
        }
        Ai[14] = tot2_40.x;
        float b_i_41 = rb_37[14];
        float tot_b_42 = tot2_40.y;
        tot_b_42 = __fmaf_rn(b_i_41, Ai[14], tot_b_42);
        Ai[15] = tot_b_42;
        #pragma unroll
        for (int r_1_1 = 0; r_1_1 < 16; r_1_1++) {
            float v_r = Ai[r_1_1];
            if (lane_1 == r_1_1) {
                v_r = v_r + 1.0f;
            }
            if (lane_1 >= 16) {
                v_r = 0.0f;
            }
            Ai[r_1_1] = v_r;
        }
        asm volatile("tcgen05.fence::before_thread_sync;");
        asm volatile("barrier.sync 2, 128;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (lane_1 < 16) {
            #pragma unroll
            for (int r_3 = 0; r_3 < 16; r_3++) {
                {
                    uint32_t _addr_241 = static_cast<uint32_t>(cbase + r_3 * 64 + ((c4_1 ^ r_3 >> 1 & 3) << 4));
                    asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_241), "f"(Ai[r_3]) : "memory");
                }
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;");
        asm volatile("barrier.sync 3, 256;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;");
        tmem_st_x16_f32(taddr + (unsigned int)row_base + (unsigned int)(q4 * 16), Ai);
        if (q4 < 2) {
            alignas(8) float zero16_1[16];
            zero16_1[0] = 0.0f;
            zero16_1[1] = 0.0f;
            zero16_1[2] = 0.0f;
            zero16_1[3] = 0.0f;
            zero16_1[4] = 0.0f;
            zero16_1[5] = 0.0f;
            zero16_1[6] = 0.0f;
            zero16_1[7] = 0.0f;
            zero16_1[8] = 0.0f;
            zero16_1[9] = 0.0f;
            zero16_1[10] = 0.0f;
            zero16_1[11] = 0.0f;
            zero16_1[12] = 0.0f;
            zero16_1[13] = 0.0f;
            zero16_1[14] = 0.0f;
            zero16_1[15] = 0.0f;
            tmem_st_x16_f32(taddr + (unsigned int)row_base + 32, zero16_1);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    asm volatile("tcgen05.fence::before_thread_sync;");
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    unsigned int _phase_hop_0 = 0;
    if (warp == 3) {
        if (elect_sync()) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
            int _smem_desc_lo_242 = (((l1_s_addr) >> 4) & 0x7FFF) + (0) * 64;
#else
            int _smem_desc_lo_242 = (((l1_s_addr) >> 4) & 0x3FFF) + (0) * 64;
#endif
            asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x80004020;\n\t"
            "mov.b32 id, 67373328;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"((tmem_acc + (64))), "r"(_smem_desc_lo_242), "r"(tmem_acc + 0), "r"(0) : "memory");
            tcgen05_commit(hop_addr);
            mbarrier_wait(hop_addr, _phase_hop_0);
            _phase_hop_0 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
            int _smem_desc_lo_243 = (((aii_s_addr) >> 4) & 0x7FFF) + (1) * 64;
#else
            int _smem_desc_lo_243 = (((aii_s_addr) >> 4) & 0x3FFF) + (1) * 64;
#endif
            asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x80004020;\n\t"
            "mov.b32 id, %4;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"((tmem_acc + (16))), "r"(_smem_desc_lo_243), "r"(tmem_acc + 64), "r"(1), "r"((((uint32_t)(67373328)) | ((uint32_t)(1) << 13) | ((uint32_t)(0) << 14))) : "memory");
            tcgen05_commit(hop_addr);
            tcgen05_commit(lvl1_done_addr);
            mbarrier_wait(hop_addr, _phase_hop_0);
            _phase_hop_0 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
            int _smem_desc_lo_244 = (((l2_s_addr) >> 4) & 0x7FFF) + (0) * 128;
#else
            int _smem_desc_lo_244 = (((l2_s_addr) >> 4) & 0x3FFF) + (0) * 128;
#endif
            asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x40004040;\n\t"
            "mov.b32 id, 67373328;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"((tmem_acc + (80))), "r"(_smem_desc_lo_244), "r"(tmem_acc + 0), "r"(0) : "memory");
            tcgen05_commit(hop_addr);
            mbarrier_wait(hop_addr, _phase_hop_0);
            _phase_hop_0 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
            int _smem_desc_lo_245 = (((aii_s_addr) >> 4) & 0x7FFF) + (2) * 64;
#else
            int _smem_desc_lo_245 = (((aii_s_addr) >> 4) & 0x3FFF) + (2) * 64;
#endif
            asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x80004020;\n\t"
            "mov.b32 id, %4;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"((tmem_acc + (32))), "r"(_smem_desc_lo_245), "r"(tmem_acc + 80), "r"(1), "r"((((uint32_t)(67373328)) | ((uint32_t)(1) << 13) | ((uint32_t)(0) << 14))) : "memory");
            tcgen05_commit(hop_addr);
            tcgen05_commit(lvl2_done_addr);
            mbarrier_wait(hop_addr, _phase_hop_0);
            _phase_hop_0 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
            int _smem_desc_lo_246 = (((l3_s_addr) >> 4) & 0x7FFF) + (0) * 192;
#else
            int _smem_desc_lo_246 = (((l3_s_addr) >> 4) & 0x3FFF) + (0) * 192;
#endif
            asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x80004020;\n\t"
            "mov.b32 id, 67373328;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 62;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 62;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"((tmem_acc + (96))), "r"(_smem_desc_lo_246), "r"(tmem_acc + 0), "r"(0) : "memory");
            tcgen05_commit(hop_addr);
            mbarrier_wait(hop_addr, _phase_hop_0);
            _phase_hop_0 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1070
            int _smem_desc_lo_247 = (((aii_s_addr) >> 4) & 0x7FFF) + (3) * 64;
#else
            int _smem_desc_lo_247 = (((aii_s_addr) >> 4) & 0x3FFF) + (3) * 64;
#endif
            asm volatile(
            "{\n\t"
            ".reg .pred p0, p1;\n\t"
            ".reg .b32 dhi, blo, ta, id;\n\t"
            ".reg .b64 db;\n\t"
            ""
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 dhi, 0x80004020;\n\t"
            "mov.b32 id, %4;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "tcgen05.mma.cta_group::1.kind::tf32 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"((tmem_acc + (48))), "r"(_smem_desc_lo_247), "r"(tmem_acc + 96), "r"(1), "r"((((uint32_t)(67373328)) | ((uint32_t)(1) << 13) | ((uint32_t)(0) << 14))) : "memory");
            tcgen05_commit(chain_done_addr);
        }
    }
    int tr_base = gk0 + w * 1152;
    unsigned int _phase_lvl1_done_0 = 0;
    if (h4 == 0) {
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (q4 <= 0) {
            alignas(8) float _tmem_load_2[8];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x32bx2.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], 8;"
                : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[3])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[5])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[6])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[7]))
                : "r"(taddr + (unsigned int)row_base));
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            int sl_0_2 = lane_1 % 16;
            int th_1_2 = lane_1 / 16 * 8;
            #pragma unroll
            for (int j_13 = 0; j_13 < 8; j_13++) {
                {
                    uint32_t _addr_248 = static_cast<uint32_t>(tr_base + ((th_1_2 + j_13) * 18 + sl_0_2) * 4);
                    asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_248), "f"(_tmem_load_2[j_13]) : "memory");
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
            int tl_2 = lane_1 / 2;
            int hh_2_2 = lane_1 % 2 * 8;
            int raddr_2 = tr_base + (tl_2 * 18 + hh_2_2) * 4;
            alignas(8) float vals_2[8];
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[(0) + 1]))
                : "r"(raddr_2));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[(2) + 1]))
                : "r"(raddr_2 + 8));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[(4) + 1]))
                : "r"(raddr_2 + 16));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_2[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[(6) + 1]))
                : "r"(raddr_2 + 24));
            int t_d_6 = tl_2;
            int col_6 = scol + hh_2_2;
            if (write_ext != 0) {
                if (t_d_6 < clen) {
                    alignas(8) unsigned int _packed_30[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 0], vals_2[_lp*2+1 + 0]));
                        _packed_30[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 2], vals_2[_lp*2+1 + 2]));
                        _packed_30[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 4], vals_2[_lp*2+1 + 4]));
                        _packed_30[_lp + 2] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 6], vals_2[_lp*2+1 + 6]));
                        _packed_30[_lp + 3] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(akk_ext + (abase + (long long)(t_d_6 * ars) + (long long)col_6))[0] = reinterpret_cast<int4*>(_packed_30)[0];
                }
            }
            if (write_int != 0) {
                if (t_d_6 >= clen) {
                    #pragma unroll
                    for (int e_12 = 0; e_12 < 8; e_12++) {
                        vals_2[e_12] = 0.0f;
                    }
                }
                alignas(8) unsigned int _packed_31[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 0], vals_2[_lp*2+1 + 0]));
                    _packed_31[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 2], vals_2[_lp*2+1 + 2]));
                    _packed_31[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 4], vals_2[_lp*2+1 + 4]));
                    _packed_31[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 6], vals_2[_lp*2+1 + 6]));
                    _packed_31[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(akk_int + (ibase + (long long)(t_d_6 * ars) + (long long)col_6))[0] = reinterpret_cast<int4*>(_packed_31)[0];
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
        }
        mbarrier_wait_hint(lvl1_done_addr, _phase_lvl1_done_0, 1000000);
        _phase_lvl1_done_0 ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (q4 <= 1) {
            alignas(8) float tmem_load[8];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x32bx2.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], 8;"
                : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load[7]))
                : "r"(taddr + (unsigned int)row_base + 16));
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            int sl_0_3 = lane_1 % 16;
            int th_1_3 = lane_1 / 16 * 8;
            #pragma unroll
            for (int j_14 = 0; j_14 < 8; j_14++) {
                {
                    uint32_t _addr_249 = static_cast<uint32_t>(tr_base + ((th_1_3 + j_14) * 18 + sl_0_3) * 4);
                    asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_249), "f"(tmem_load[j_14]) : "memory");
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
            int tl_3 = lane_1 / 2;
            int hh_2_3 = lane_1 % 2 * 8;
            int raddr_3 = tr_base + (tl_3 * 18 + hh_2_3) * 4;
            alignas(8) float vals_3[8];
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[(0) + 1]))
                : "r"(raddr_3));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_3[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[(2) + 1]))
                : "r"(raddr_3 + 8));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[(4) + 1]))
                : "r"(raddr_3 + 16));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_3[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[(6) + 1]))
                : "r"(raddr_3 + 24));
            int t_d_7 = 16 + tl_3;
            int col_7 = scol + hh_2_3;
            if (write_ext != 0) {
                if (t_d_7 < clen) {
                    alignas(8) unsigned int packed_7[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 0], vals_3[_lp*2+1 + 0]));
                        packed_7[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 2], vals_3[_lp*2+1 + 2]));
                        packed_7[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 4], vals_3[_lp*2+1 + 4]));
                        packed_7[_lp + 2] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 6], vals_3[_lp*2+1 + 6]));
                        packed_7[_lp + 3] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(akk_ext + (abase + (long long)(t_d_7 * ars) + (long long)col_7))[0] = reinterpret_cast<int4*>(packed_7)[0];
                }
            }
            if (write_int != 0) {
                if (t_d_7 >= clen) {
                    #pragma unroll
                    for (int e_13 = 0; e_13 < 8; e_13++) {
                        vals_3[e_13] = 0.0f;
                    }
                }
                alignas(8) unsigned int packed_1_6[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 0], vals_3[_lp*2+1 + 0]));
                    packed_1_6[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 2], vals_3[_lp*2+1 + 2]));
                    packed_1_6[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 4], vals_3[_lp*2+1 + 4]));
                    packed_1_6[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 6], vals_3[_lp*2+1 + 6]));
                    packed_1_6[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(akk_int + (ibase + (long long)(t_d_7 * ars) + (long long)col_7))[0] = reinterpret_cast<int4*>(packed_1_6)[0];
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
        }
    }
    unsigned int _phase_lvl2_done_0 = 0;
    unsigned int _phase_chain_done_0 = 0;
    if (h4 != 0) {
        mbarrier_wait_hint(lvl2_done_addr, _phase_lvl2_done_0, 1000000);
        _phase_lvl2_done_0 ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (q4 <= 2) {
            alignas(8) float tmem_load_1[8];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x32bx2.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], 8;"
                : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[7]))
                : "r"(taddr + (unsigned int)row_base + 32));
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            int sl_0_4 = lane_1 % 16;
            int th_1_4 = lane_1 / 16 * 8;
            #pragma unroll
            for (int j_15 = 0; j_15 < 8; j_15++) {
                {
                    uint32_t _addr_250 = static_cast<uint32_t>(tr_base + ((th_1_4 + j_15) * 18 + sl_0_4) * 4);
                    asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_250), "f"(tmem_load_1[j_15]) : "memory");
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
            int tl_4 = lane_1 / 2;
            int hh_2_4 = lane_1 % 2 * 8;
            int raddr_4 = tr_base + (tl_4 * 18 + hh_2_4) * 4;
            alignas(8) float vals_4[8];
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[(0) + 1]))
                : "r"(raddr_4));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_4[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[(2) + 1]))
                : "r"(raddr_4 + 8));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_4[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[(4) + 1]))
                : "r"(raddr_4 + 16));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_4[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[(6) + 1]))
                : "r"(raddr_4 + 24));
            int t_d_8 = 32 + tl_4;
            int col_8 = scol + hh_2_4;
            if (write_ext != 0) {
                if (t_d_8 < clen) {
                    alignas(8) unsigned int packed_8[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 0], vals_4[_lp*2+1 + 0]));
                        packed_8[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 2], vals_4[_lp*2+1 + 2]));
                        packed_8[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 4], vals_4[_lp*2+1 + 4]));
                        packed_8[_lp + 2] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 6], vals_4[_lp*2+1 + 6]));
                        packed_8[_lp + 3] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(akk_ext + (abase + (long long)(t_d_8 * ars) + (long long)col_8))[0] = reinterpret_cast<int4*>(packed_8)[0];
                }
            }
            if (write_int != 0) {
                if (t_d_8 >= clen) {
                    #pragma unroll
                    for (int e_14 = 0; e_14 < 8; e_14++) {
                        vals_4[e_14] = 0.0f;
                    }
                }
                alignas(8) unsigned int packed_1_7[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 0], vals_4[_lp*2+1 + 0]));
                    packed_1_7[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 2], vals_4[_lp*2+1 + 2]));
                    packed_1_7[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 4], vals_4[_lp*2+1 + 4]));
                    packed_1_7[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 6], vals_4[_lp*2+1 + 6]));
                    packed_1_7[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(akk_int + (ibase + (long long)(t_d_8 * ars) + (long long)col_8))[0] = reinterpret_cast<int4*>(packed_1_7)[0];
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
        }
        mbarrier_wait_hint(chain_done_addr, _phase_chain_done_0, 1000000);
        _phase_chain_done_0 ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (q4 <= 3) {
            alignas(8) float tmem_load_2[8];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x32bx2.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], 8;"
                : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[7]))
                : "r"(taddr + (unsigned int)row_base + 48));
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            int sl_0_5 = lane_1 % 16;
            int th_1_5 = lane_1 / 16 * 8;
            #pragma unroll
            for (int j_16 = 0; j_16 < 8; j_16++) {
                {
                    uint32_t _addr_251 = static_cast<uint32_t>(tr_base + ((th_1_5 + j_16) * 18 + sl_0_5) * 4);
                    asm volatile("st.shared.f32 [%0], %1;" :: "r"(_addr_251), "f"(tmem_load_2[j_16]) : "memory");
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
            int tl_5 = lane_1 / 2;
            int hh_2_5 = lane_1 % 2 * 8;
            int raddr_5 = tr_base + (tl_5 * 18 + hh_2_5) * 4;
            alignas(8) float vals_5[8];
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_5[(0) + 1]))
                : "r"(raddr_5));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_5[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_5[(2) + 1]))
                : "r"(raddr_5 + 8));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_5[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_5[(4) + 1]))
                : "r"(raddr_5 + 16));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&vals_5[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_5[(6) + 1]))
                : "r"(raddr_5 + 24));
            int t_d_9 = 48 + tl_5;
            int col_9 = scol + hh_2_5;
            if (write_ext != 0) {
                if (t_d_9 < clen) {
                    alignas(8) unsigned int packed_9[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_5[_lp*2 + 0], vals_5[_lp*2+1 + 0]));
                        packed_9[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_5[_lp*2 + 2], vals_5[_lp*2+1 + 2]));
                        packed_9[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_5[_lp*2 + 4], vals_5[_lp*2+1 + 4]));
                        packed_9[_lp + 2] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_5[_lp*2 + 6], vals_5[_lp*2+1 + 6]));
                        packed_9[_lp + 3] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(akk_ext + (abase + (long long)(t_d_9 * ars) + (long long)col_9))[0] = reinterpret_cast<int4*>(packed_9)[0];
                }
            }
            if (write_int != 0) {
                if (t_d_9 >= clen) {
                    #pragma unroll
                    for (int e_15 = 0; e_15 < 8; e_15++) {
                        vals_5[e_15] = 0.0f;
                    }
                }
                alignas(8) unsigned int packed_1_8[4];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_5[_lp*2 + 0], vals_5[_lp*2+1 + 0]));
                    packed_1_8[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_5[_lp*2 + 2], vals_5[_lp*2+1 + 2]));
                    packed_1_8[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_5[_lp*2 + 4], vals_5[_lp*2+1 + 4]));
                    packed_1_8[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_5[_lp*2 + 6], vals_5[_lp*2+1 + 6]));
                    packed_1_8[_lp + 3] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<int4*>(akk_int + (ibase + (long long)(t_d_9 * ars) + (long long)col_9))[0] = reinterpret_cast<int4*>(packed_1_8)[0];
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;");
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;");
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;");
    if (w == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(128));
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
}

} // extern "C"
