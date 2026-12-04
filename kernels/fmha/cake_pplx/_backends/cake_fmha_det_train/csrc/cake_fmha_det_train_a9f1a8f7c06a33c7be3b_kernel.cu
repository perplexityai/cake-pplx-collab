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

#define BLOCK_M 128
#define HEAD_DIM 128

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


__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mbar_addr, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(mbar_addr), "r"(bytes) : "memory");
}


__device__ __forceinline__ void mul_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("mul.rn.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)

__device__ __forceinline__ float2 add_f32x2_rn_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}



__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
}

extern "C" {

__global__ __launch_bounds__(160) void
kernel_cake_fmha_det_train_a9f1a8f7c06a33c7be3b(float* __restrict__ dQ_part, int* __restrict__ dQ_arrive, __nv_bfloat16* __restrict__ dQ, float* __restrict__ dK_part, float* __restrict__ dV_part, __nv_bfloat16* __restrict__ dK, __nv_bfloat16* __restrict__ dV, int seqlen_q, int seqlen_kv, float softmax_scale, int num_heads, int num_m_blocks, int num_bh, int num_pairs)
{
    // Grid-dependency payloads: written while the kernel runs, read with coherent loads only.
    asm volatile("" : "+l"(dQ_part));
    __builtin_assume(__isGlobal(dQ_part));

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

    const int mbar_base = smem;
    #define plane_full_addr (mbar_base + 0)
    #define plane_empty_addr (mbar_base + 64)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    float* dq_accum_stage = reinterpret_cast<float*>(smem_raw + 1024);
    const int dq_accum_stage_addr = smem + 1024;
    float* plane_ring = reinterpret_cast<float*>(smem_raw + 1024);
    const int plane_ring_addr = smem + 1024;

    // Mbarrier init (16 barriers at smem_raw[0..128))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'plane_pipe' ---
            // plane_full: 8 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // plane_empty: 8 barriers, init_count=128
            mbarrier_init(smem + 64, 128);
            mbarrier_init(smem + 72, 128);
            mbarrier_init(smem + 80, 128);
            mbarrier_init(smem + 88, 128);
            mbarrier_init(smem + 96, 128);
            mbarrier_init(smem + 104, 128);
            mbarrier_init(smem + 112, 128);
            mbarrier_init(smem + 120, 128);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // ---- Role: work ----
    if (warp <= 3) {
        { // work_main
            unsigned int _phase_plane_full = 0;
            if (blockIdx.x < 8 * num_bh * num_m_blocks) {
                int dq_k = blockIdx.x % 4;
                int dq_r = blockIdx.x / 4 % 2;
                int dq_bh = blockIdx.x / 8 % num_bh;
                int dq_m = blockIdx.x / 8 / num_bh;
                long long slice0 = (long long)((dq_bh * num_m_blocks + dq_m) * 16384 + dq_r * 8192 + dq_k * 2048);
                long long plane_floats = (long long)(num_bh * num_m_blocks) * 16384ll;
                int row64 = tid % 64;
                unsigned int piece = (unsigned int)((tid / 64 * 1024 + row64 * 4) * 4);
                alignas(8) float acc[16] = {-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0};
                alignas(8) float plane[16];
                unsigned int stage = 0;
                #pragma unroll 1
                for (int x = 0; x < num_pairs; x++) {
                    mbarrier_wait(plane_full_addr + (stage) * 8, _phase_plane_full);
                    unsigned int stage_addr = plane_ring_addr + stage * 8192 + piece;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(0) + 3]))
                        : "r"(stage_addr));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane[4])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(4) + 3]))
                        : "r"(stage_addr + 1024));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane[8])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(8) + 3]))
                        : "r"(stage_addr + 2048));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane[12])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane[(12) + 3]))
                        : "r"(stage_addr + 3072));
                    #pragma unroll
                    for (int _la = 0; _la < 8; _la++) {
                        reinterpret_cast<float2*>(acc)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc)[_la], reinterpret_cast<const float2*>(plane)[_la]);
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(plane_empty_addr + (stage) * 8);
                    stage += 1;
                    if (stage == 8) { stage = 0; _phase_plane_full ^= 1; }
                }
                const float2 _scale2_0 = {softmax_scale, softmax_scale};
                #pragma unroll
                for (int _ls = 0; _ls < 8; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(acc)[_ls], _scale2_0);
                alignas(8) unsigned int acc_bf16[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
                    acc_bf16[_lp] = *(uint32_t*)&_bf2;
                }
                int dq_row = (dq_bh / num_heads * seqlen_q + dq_m * BLOCK_M + dq_r * 64 + row64) * num_heads;
                reinterpret_cast<int4*>(dQ + ((dq_row + dq_bh % num_heads) * HEAD_DIM + dq_k * 32 + tid / 64 * 16))[0] = reinterpret_cast<int4*>(acc_bf16)[0];
                reinterpret_cast<int4*>(dQ + ((dq_row + dq_bh % num_heads) * HEAD_DIM + dq_k * 32 + tid / 64 * 16 + 8))[0] = reinterpret_cast<int4*>(acc_bf16 + 4)[0];
            }
            int fold_lin = blockIdx.x - 8 * num_bh * num_m_blocks;
            int fold_head = fold_lin / (16 * (seqlen_kv / BLOCK_M));
            int head_idx = fold_head % num_heads;
            int batch_idx = fold_head / num_heads;
            int bh = batch_idx * num_heads + head_idx;
            if (blockIdx.x >= 8 * num_bh * num_m_blocks) {
                asm volatile("griddepcontrol.wait;" ::: "memory");
                int fold_idx = fold_lin % (16 * (seqlen_kv / BLOCK_M));
                int fold_row0 = fold_idx / 16 * 128 + fold_idx % 16 * 8;
                int warp_row = tid / 32;
                int col = tid % 32 * 4;
                int part_row0 = batch_idx * 8 * seqlen_kv + fold_row0;
                int out_row0 = batch_idx * seqlen_kv + fold_row0;
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    int stage_row = warp_row + k * 4;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)((stage_row * 128 + col) * 4)), "l"(dV_part + (((part_row0 + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((8 + stage_row) * 128 + col) * 4)), "l"(dV_part + (((part_row0 + seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((16 + stage_row) * 128 + col) * 4)), "l"(dV_part + (((part_row0 + 2 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((24 + stage_row) * 128 + col) * 4)), "l"(dV_part + (((part_row0 + 3 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((32 + stage_row) * 128 + col) * 4)), "l"(dV_part + (((part_row0 + 4 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((40 + stage_row) * 128 + col) * 4)), "l"(dV_part + (((part_row0 + 5 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((48 + stage_row) * 128 + col) * 4)), "l"(dV_part + (((part_row0 + 6 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((56 + stage_row) * 128 + col) * 4)), "l"(dV_part + (((part_row0 + 7 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((64 + stage_row) * 128 + col) * 4)), "l"(dK_part + (((part_row0 + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((72 + stage_row) * 128 + col) * 4)), "l"(dK_part + (((part_row0 + seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((80 + stage_row) * 128 + col) * 4)), "l"(dK_part + (((part_row0 + 2 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((88 + stage_row) * 128 + col) * 4)), "l"(dK_part + (((part_row0 + 3 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((96 + stage_row) * 128 + col) * 4)), "l"(dK_part + (((part_row0 + 4 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((104 + stage_row) * 128 + col) * 4)), "l"(dK_part + (((part_row0 + 5 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((112 + stage_row) * 128 + col) * 4)), "l"(dK_part + (((part_row0 + 6 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dq_accum_stage_addr + (unsigned int)(((120 + stage_row) * 128 + col) * 4)), "l"(dK_part + (((part_row0 + 7 * seqlen_kv + stage_row) * num_heads + head_idx) * 128 + col)));
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;");
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                alignas(8) float acc_1[4];
                alignas(8) float plane_1[4];
                alignas(8) unsigned int out_bf16[2];
                #pragma unroll
                for (int k_1 = 0; k_1 < 2; k_1++) {
                    int fold_row = warp_row + k_1 * 4;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&acc_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&acc_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&acc_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&acc_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)((fold_row * 128 + col) * 4)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((8 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((16 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((24 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((32 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((40 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((48 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((56 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_1[_lp*2 + 0], acc_1[_lp*2+1 + 0]));
                        out_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int2*>(dV + (((out_row0 + fold_row) * num_heads + head_idx) * 128 + col))[0] = reinterpret_cast<int2*>(out_bf16)[0];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&acc_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&acc_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&acc_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&acc_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((64 + fold_row) * 128 + col) * 4)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((72 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((80 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((88 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((96 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((104 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((112 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&plane_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&plane_1[(0) + 3]))
                        : "r"(dq_accum_stage_addr + (unsigned int)(((120 + fold_row) * 128 + col) * 4)));
                    #pragma unroll
                    for (int _la = 0; _la < 2; _la++) {
                        reinterpret_cast<float2*>(acc_1)[_la] = add_f32x2_rn_noftz(reinterpret_cast<float2*>(acc_1)[_la], reinterpret_cast<const float2*>(plane_1)[_la]);
                    }
                    const float2 _scale2_1 = {softmax_scale, softmax_scale};
                    #pragma unroll
                    for (int _ls = 0; _ls < 2; _ls++)
                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(acc_1)[_ls], _scale2_1);
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_1[_lp*2 + 0], acc_1[_lp*2+1 + 0]));
                        out_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int2*>(dK + (((out_row0 + fold_row) * num_heads + head_idx) * 128 + col))[0] = reinterpret_cast<int2*>(out_bf16)[0];
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp == 4) {
        { // load_main
            unsigned int _phase_plane_empty = 1;
            if (blockIdx.x < 8 * num_bh * num_m_blocks) {
                int dq_k_1 = blockIdx.x % 4;
                int dq_r_1 = blockIdx.x / 4 % 2;
                int dq_bh_1 = blockIdx.x / 8 % num_bh;
                int dq_m_1 = blockIdx.x / 8 / num_bh;
                int arrive_word = 16 * (dq_bh_1 * num_m_blocks + dq_m_1) + 8 * dq_r_1 + 2 * dq_k_1;
                long long slice0_1 = (long long)((dq_bh_1 * num_m_blocks + dq_m_1) * 16384 + dq_r_1 * 8192 + dq_k_1 * 2048);
                long long plane_floats_1 = (long long)(num_bh * num_m_blocks) * 16384ll;
                unsigned int fill = 0;
                if (elect_sync()) {
                    {
                        unsigned int _poll_v_0;
                        unsigned long long _poll_t0_0;
                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_poll_t0_0) :: "memory");
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_0) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(dQ_arrive)) + (arrive_word))) : "memory");
                        while (_poll_v_0 != static_cast<unsigned int>((unsigned int)num_pairs)) {
                            unsigned long long _poll_now_0;
                            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_poll_now_0) :: "memory");
                            if (_poll_now_0 - _poll_t0_0 > 20000000000ull) {
                                asm volatile("trap;" ::: "memory");
                            }
                            asm volatile("nanosleep.u32 %0;" :: "r"(64));
                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_0) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(dQ_arrive)) + (arrive_word))) : "memory");
                        }
                    }
                    {
                        unsigned int _poll_v_1;
                        unsigned long long _poll_t0_1;
                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_poll_t0_1) :: "memory");
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_1) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(dQ_arrive)) + (arrive_word + 1))) : "memory");
                        while (_poll_v_1 != static_cast<unsigned int>((unsigned int)num_pairs)) {
                            unsigned long long _poll_now_1;
                            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_poll_now_1) :: "memory");
                            if (_poll_now_1 - _poll_t0_1 > 20000000000ull) {
                                asm volatile("trap;" ::: "memory");
                            }
                            asm volatile("nanosleep.u32 %0;" :: "r"(64));
                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_1) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(dQ_arrive)) + (arrive_word + 1))) : "memory");
                        }
                    }
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    #pragma unroll 1
                    for (int x_1 = 0; x_1 < num_pairs; x_1++) {
                        mbarrier_wait(plane_empty_addr + (fill) * 8, _phase_plane_empty);
                        mbarrier_arrive_expect_tx(plane_full_addr + (fill) * 8, 8192);
                        cp_async_bulk_gmem2smem(plane_ring_addr + fill * 8192, dQ_part + ((long long)x_1 * plane_floats_1 + slice0_1), 8192, plane_full_addr + (fill) * 8);
                        fill += 1;
                        if (fill == 8) { fill = 0; _phase_plane_empty ^= 1; }
                    }
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"
