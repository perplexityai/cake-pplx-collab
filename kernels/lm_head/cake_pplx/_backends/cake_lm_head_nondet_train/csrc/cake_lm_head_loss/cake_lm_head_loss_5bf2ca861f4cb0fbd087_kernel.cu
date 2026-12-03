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
#if defined(__CUDACC_VER_MAJOR__) && (__CUDA_ARCH__ == 1000) && ((__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ == 9) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ == 0))
#define CAKE_ARRIVE_FIRST 1
#else
#define CAKE_ARRIVE_FIRST 0
#endif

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




union MmaSmemDesc {
    uint64_t u64;
    uint32_t u32[2];
};


__device__ __forceinline__ void elect_commit_cg2_multicast(int mbar_addr, uint16_t cta_mask) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "@leader tcgen05.commit.cta_group::2.mbarrier::arrive::one"
        ".shared::cluster.multicast::cluster.b64 [%0], %1;\n\t"
        "}\n"
        :: "r"(mbar_addr), "h"(cta_mask) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}





__device__ __forceinline__ void tma_3d_gmem2smem_cta2(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tcgen05_commit_cg2_multicast(int mbar_addr, uint16_t cta_mask) {
    asm volatile(
        "{\n\t"
        ".reg .b16 lo, hi;\n\t"
        "mov.b32 {lo, hi}, %1;\n\t"
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one"
        ".shared::cluster.multicast::cluster.b64 [%0], lo;\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"((uint32_t)cta_mask) : "memory");
}


__device__ __forceinline__ void tmem_ld_x16(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7,"
        "  %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
        : "=f"(dst[0]),  "=f"(dst[1]),  "=f"(dst[2]),  "=f"(dst[3]),
          "=f"(dst[4]),  "=f"(dst[5]),  "=f"(dst[6]),  "=f"(dst[7]),
          "=f"(dst[8]),  "=f"(dst[9]),  "=f"(dst[10]), "=f"(dst[11]),
          "=f"(dst[12]), "=f"(dst[13]), "=f"(dst[14]), "=f"(dst[15])
        : "r"(tmem_addr));
}


extern "C" {

__global__ __launch_bounds__(224, LAUNCH_MIN_BLOCKS) void
kernel_cake_lm_head_loss_5bf2ca861f4cb0fbd087(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, __nv_bfloat16* __restrict__ C, float* __restrict__ STATS_OUT, int M, int m_tiles, int k_iters, int first_chunk, float* __restrict__ WS, int ldc, int group_m, int group_n, int* __restrict__ CNT, int* __restrict__ CNT_NEXT, long long* __restrict__ FL_LAB, long long* __restrict__ FL_XMAP, int* __restrict__ FL_OFF, int* __restrict__ FL_ENT, float* __restrict__ FL_R, __nv_bfloat16* __restrict__ FL_X, int fl_ldx, int fl_n, int fl_V, int fl_v0, int fl_mode, int fl_xmap, int fl_xvec, int fl_hot)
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

    const int mbar_base = smem;
    #define tma_full_addr (mbar_base + 0)
    #define mma_done_addr (mbar_base + 48)
    #define mainloop_done_addr (mbar_base + 96)
    #define epilogue_done_addr (mbar_base + 112)
    #define clc_full_addr (mbar_base + 128)
    #define clc_empty_addr (mbar_base + 144)
    #define thr_full_addr (mbar_base + 160)
    #define thr_empty_addr (mbar_base + 176)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));
    unsigned int cluster_size;
    asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(cluster_size));

    // Prologue
    __nv_bfloat16* smem_v1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_v1_addr = smem + 1024;
    __nv_bfloat16* smem_v1_0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 17408);
    const int smem_v1_addr_0 = smem + 17408;
    float* smem_epi = reinterpret_cast<float*>(smem_raw + 197632);
    const int smem_epi_addr = smem + 197632;
    unsigned int* clc_resp = reinterpret_cast<unsigned int*>(smem_raw + 230400);
    const int clc_resp_addr = smem + 230400;

    // Mbarrier init (24 barriers at smem_raw[0..192))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'tma_pipe' ---
            // tma_full: 6 barriers, init_count=2
            mbarrier_init(smem + 0, 2);
            mbarrier_init(smem + 8, 2);
            mbarrier_init(smem + 16, 2);
            mbarrier_init(smem + 24, 2);
            mbarrier_init(smem + 32, 2);
            mbarrier_init(smem + 40, 2);
            // mma_done: 6 barriers, init_count=2
            mbarrier_init(smem + 48, 2);
            mbarrier_init(smem + 56, 2);
            mbarrier_init(smem + 64, 2);
            mbarrier_init(smem + 72, 2);
            mbarrier_init(smem + 80, 2);
            mbarrier_init(smem + 88, 2);
            // --- pipeline 'mainloop_pipe' ---
            // mainloop_done: 2 barriers, init_count=1
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            // epilogue_done: 2 barriers, init_count=8
            mbarrier_init(smem + 112, 8);
            mbarrier_init(smem + 120, 8);
            // --- pipeline 'clc_pipe' ---
            // clc_full: 2 barriers, init_count=1
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            // clc_empty: 2 barriers, init_count=800
            mbarrier_init(smem + 144, 800);
            mbarrier_init(smem + 152, 800);
            // --- pipeline 'thr_pipe' ---
            // thr_full: 2 barriers, init_count=32
            mbarrier_init(smem + 160, 32);
            mbarrier_init(smem + 168, 32);
            // thr_empty: 2 barriers, init_count=32
            mbarrier_init(smem + 176, 32);
            mbarrier_init(smem + 184, 32);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 192);
    if (warp == 0) {
        int _tmem_hold = smem + 192;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_accum = taddr;

    // ---- Role: load ----
    if (warp == 0) {
        { // load_main
            unsigned int load_stage = 0;
            int ld_pair_id = cta_rank >> 1;
            int ld_pairs = (int)cluster_size >> 1;
            unsigned int ld_rank_u = cta_rank;
            int dk_rows = CNT[0];
            int dk_ceil = (dk_rows + 63) / 64;
            int dk_cap = ((dk_ceil < k_iters) ? dk_ceil : k_iters);
            int dk = ((dk_cap > first_chunk) ? dk_cap : first_chunk);
            int ld_steps_dw = dk;
            unsigned int ld_cluster_id = bid / 4;
            unsigned int load_clc_stage = 0;
            unsigned int load_thr_stage = 0;
            unsigned int ld_tile = bid;
            unsigned int _phase_thr_empty = 1;
            unsigned int _phase_mma_done = 1;
            unsigned int _phase_clc_full = 0;
            #pragma unroll 1
            for (unsigned int _lp = 0; _lp < m_tiles / 2 * (ldc / 256 / 2); _lp++) {
                if (cta_rank == 0) {
                    mbarrier_wait(thr_empty_addr + (load_thr_stage) * 8, _phase_thr_empty);
                    mbarrier_arrive(thr_full_addr + (load_thr_stage) * 8);
                    load_thr_stage += 1;
                    if (load_thr_stage == 2) { load_thr_stage = 0; _phase_thr_empty ^= 1; }
                }
                if (elect_sync()) {
                    int ld_item_t = ld_tile >> 2;
                    int ld_col_t = (ld_tile & 3) >> 1;
                    int ld_pair_bid = ld_item_t * 2 + (cta_rank & 1);
                    int block_tiles = m_tiles * group_n;
                    int block_items = group_m * group_n;
                    int nb = ld_pair_bid / block_tiles;
                    int local_b = ld_pair_bid % block_tiles;
                    int group = local_b / block_items;
                    int first_m = group * group_m;
                    int remaining = m_tiles - first_m;
                    int group_size = ((remaining >= group_m) ? group_m : remaining);
                    int local = local_b % block_items;
                    int bid_m = first_m + local % group_size;
                    int bid_n = nb * group_n + local / group_size;
                    int ld_off_m = bid_m * 128;
                    int ld_off_n = (bid_n * 2 + ld_col_t) * 256 + (cta_rank & 1) * 128;
                    int ld_steps = ld_steps_dw;
                    #pragma unroll 1
                    for (int ld_k = 0; ld_k < ld_steps; ld_k++) {
                        mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
#if CAKE_ARRIVE_FIRST
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(32768)) : "memory");
#endif
                        int ld_k0 = ld_k * 64;
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(smem_v1_addr + load_stage * 32768 + (unsigned int)(ld_pair_id * 8192)), "l"((&A)), "r"(ld_off_m + ld_pair_id * 64), "r"(ld_k0), "r"(0),
                               "r"(((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF)), "h"((uint16_t)((21845 & (1 << (int)cluster_size) - 1) << (cta_rank & 1))) : "memory");
                        if (ld_pairs == 1) {
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(smem_v1_addr + load_stage * 32768 + 8192), "l"((&A)), "r"(ld_off_m + 64), "r"(ld_k0), "r"(0),
                                   "r"(((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF)), "h"((uint16_t)((21845 & (1 << (int)cluster_size) - 1) << (cta_rank & 1))) : "memory");
                        }
                        tma_3d_gmem2smem_cta2(smem_v1_addr_0 + load_stage * 32768, (&B), ld_off_n, ld_k0, 0, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        tma_3d_gmem2smem_cta2(smem_v1_addr_0 + load_stage * 32768 + 8192, (&B), ld_off_n + 64, ld_k0, 0, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
#if CAKE_ARRIVE_FIRST
#else
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(32768)) : "memory");
#endif
                        load_stage += 1;
                        if (load_stage == 6) { load_stage = 0; _phase_mma_done ^= 1; }
                    }
                }
                mbarrier_wait(clc_full_addr + (load_clc_stage) * 8, _phase_clc_full);
                uint32_t valid = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %0, 1, 0, p1;\n\t"
                    "}\n"
                    : "=r"(valid)
                    : "r"(clc_resp_addr + load_clc_stage * 16 + 0 * 16)
                    : "memory");
                uint32_t ctaid = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(ctaid)
                    : "r"(clc_resp_addr + load_clc_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                    "}"
                    :: "r"(clc_empty_addr + (load_clc_stage) * 8), "r"(0), "r"((uint32_t)((((int)cluster_size < 4) ? 2 : 1))) : "memory");
                load_clc_stage += 1;
                if (load_clc_stage == 2) { load_clc_stage = 0; _phase_clc_full ^= 1; }
                if (valid == 0) {
                    break;
                }
                ld_tile = ctaid + ld_rank_u;
            }
            if (elect_sync()) {
                #pragma unroll 1
                for (int _ = 0; _ < 6; _++) {
                    mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
                    load_stage += 1;
                    if (load_stage == 6) { load_stage = 0; _phase_mma_done ^= 1; }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            unsigned int mma_tma_stage = 0;
            unsigned int mma_epi_stage = 0;
            unsigned int mma_cluster_id = bid / 4;
            unsigned int mm_rank_u = cta_rank;
            int dk_rows_1 = CNT[0];
            int dk_ceil_1 = (dk_rows_1 + 63) / 64;
            int dk_cap_1 = ((dk_ceil_1 < k_iters) ? dk_ceil_1 : k_iters);
            int dk_1 = ((dk_cap_1 > first_chunk) ? dk_cap_1 : first_chunk);
            int mm_steps_dw = dk_1;
            unsigned int mma_clc_stage = 0;
            unsigned int mm_tile = bid;
            unsigned int _phase_epilogue_done = 1;
            unsigned int _phase_tma_full = 0;
            unsigned int _phase_clc_full_1 = 0;
            #pragma unroll 1
            for (unsigned int _mp = 0; _mp < m_tiles / 2 * (ldc / 256 / 2); _mp++) {
                if ((cta_rank & 1) == 0) {
                    mbarrier_wait(epilogue_done_addr + (mma_epi_stage) * 8, _phase_epilogue_done);
                    #pragma unroll 1
                    for (int mm_k = 0; mm_k < mm_steps_dw; mm_k++) {
                        mbarrier_wait(tma_full_addr + (mma_tma_stage) * 8, _phase_tma_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int init_flag = ((mm_k == 0) ? 1 : 0);
#if __CUDA_ARCH__ == 1070
                        int _mma_a_lo_0 = ((((smem_v1_addr) >> 4) & 0x7FFF) | 0x2000000) + (mma_tma_stage) * 2048;
                        int _mma_b_lo_0 = ((((smem_v1_addr_0) >> 4) & 0x7FFF) | 0x2000000) + (mma_tma_stage) * 2048;
#else
                        int _mma_a_lo_0 = ((((smem_v1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 2048;
                        int _mma_b_lo_0 = ((((smem_v1_addr_0) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 2048;
#endif
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 272729232;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_0), "r"(_mma_b_lo_0), "r"((tmem_accum + (mma_epi_stage * 256))), "r"(((init_flag) ? 0 : 1)) : "memory");
                        if (elect_sync()) {
                            tcgen05_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)((1 << (int)cluster_size) - 1));
                            if ((int)cluster_size < 4) {
                                tcgen05_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                            }
                        }
                        mma_tma_stage += 1;
                        if (mma_tma_stage == 6) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                    }
                    elect_commit_cg2_multicast(mainloop_done_addr + (mma_epi_stage) * 8, (uint16_t)(3 << (cta_rank >> 1 << 1)));
                    mma_epi_stage += 1;
                    if (mma_epi_stage == 2) { mma_epi_stage = 0; _phase_epilogue_done ^= 1; }
                }
                mbarrier_wait(clc_full_addr + (mma_clc_stage) * 8, _phase_clc_full_1);
                uint32_t _clc_valid_2 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %0, 1, 0, p1;\n\t"
                    "}\n"
                    : "=r"(_clc_valid_2)
                    : "r"(clc_resp_addr + mma_clc_stage * 16 + 0 * 16)
                    : "memory");
                uint32_t _clc_ctaid_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(_clc_ctaid_1)
                    : "r"(clc_resp_addr + mma_clc_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                    "}"
                    :: "r"(clc_empty_addr + (mma_clc_stage) * 8), "r"(0), "r"((uint32_t)((((int)cluster_size < 4) ? 2 : 1))) : "memory");
                mma_clc_stage += 1;
                if (mma_clc_stage == 2) { mma_clc_stage = 0; _phase_clc_full_1 ^= 1; }
                if (_clc_valid_2 == 0) {
                    break;
                }
                mm_tile = _clc_ctaid_1 + mm_rank_u;
            }
        }
    }
    // ---- Role: epilogue ----
    if (warp >= 2 && warp <= 5) {
        { // epilogue_main
            unsigned int epi_stage = 0;
            const int epi_warp = warp % 4;
            const int local_row = epi_warp * 32 + lane;
            int fl_labs[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                fl_labs[k] = -1;
            }
            if (fl_mode == 1) {
                #pragma unroll
                for (int k_1 = 0; k_1 < 8; k_1++) {
                    if (lane + 32 * k_1 < fl_n) {
                        long long fs_lab = FL_LAB[lane + 32 * k_1];
                        if ((unsigned long long)fs_lab - (unsigned long long)fl_v0 < (unsigned long long)M) {
                            fl_labs[k_1] = (int)fs_lab;
                        }
                    }
                }
            }
            float dw_g = STATS_OUT[0];
            unsigned int ep_cluster_id = bid / 4;
            unsigned int ep_rank_u = cta_rank;
            int dk_rows_2 = CNT[0];
            int dk_ceil_2 = (dk_rows_2 + 63) / 64;
            int dk_cap_2 = ((dk_ceil_2 < k_iters) ? dk_ceil_2 : k_iters);
            int dk_2 = ((dk_cap_2 > first_chunk) ? dk_cap_2 : first_chunk);
            int ep_steps_dw = dk_2;
            int lc_next = CNT_NEXT[0];
            int lc_cast = ((lc_next == 0) ? 1 : 0);
            int lc_old = ((lc_cast != 0) ? ((first_chunk == 0) ? 1 : 0) : 0);
            unsigned int epi_clc_stage = 0;
            unsigned int ep_tile = bid;
            unsigned int _phase_clc_full_2 = 0;
            unsigned int _phase_mainloop_done = 0;
            #pragma unroll 1
            for (unsigned int _ep = 0; _ep < m_tiles / 2 * (ldc / 256 / 2); _ep++) {
                mbarrier_wait(clc_full_addr + (epi_clc_stage) * 8, _phase_clc_full_2);
                uint32_t valid_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %0, 1, 0, p1;\n\t"
                    "}\n"
                    : "=r"(valid_1)
                    : "r"(clc_resp_addr + epi_clc_stage * 16 + 0 * 16)
                    : "memory");
                uint32_t ctaid_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(ctaid_1)
                    : "r"(clc_resp_addr + epi_clc_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                    "}"
                    :: "r"(clc_empty_addr + (epi_clc_stage) * 8), "r"(0), "r"((uint32_t)((((int)cluster_size < 4) ? 2 : 1))) : "memory");
                epi_clc_stage += 1;
                if (epi_clc_stage == 2) { epi_clc_stage = 0; _phase_clc_full_2 ^= 1; }
                int ep_item_t = ep_tile >> 2;
                int ep_col_t = (ep_tile & 3) >> 1;
                int block_tiles_1 = m_tiles * group_n;
                int block_items_1 = group_m * group_n;
                int nb_1 = (ep_item_t * 2 + (cta_rank & 1)) / block_tiles_1;
                int local_b_1 = (ep_item_t * 2 + (cta_rank & 1)) % block_tiles_1;
                int group_1 = local_b_1 / block_items_1;
                int first_m_1 = group_1 * group_m;
                int remaining_1 = m_tiles - first_m_1;
                int group_size_1 = ((remaining_1 >= group_m) ? group_m : remaining_1);
                int local_1 = local_b_1 % block_items_1;
                int bid_m_1 = first_m_1 + local_1 % group_size_1;
                int bid_n_1 = nb_1 * group_n + local_1 / group_size_1;
                int ep_off_n = (bid_n_1 * 2 + ep_col_t) * 256;
                int global_row = bid_m_1 * 128 + local_row;
                unsigned long long row_out = (unsigned long long)global_row * (unsigned long long)ldc + (unsigned long long)ep_off_n;
                int lane_addr = taddr + (unsigned int)(epi_warp * 32 << 16) + epi_stage * 256;
                int fp_o0 = 0;
                int fp_nv = 0;
                int fp_hit = 0;
                if (fl_mode == 1) {
                    int fp_base = fl_v0 + global_row - lane;
                    #pragma unroll
                    for (int k_2 = 0; k_2 < 8; k_2++) {
                        if ((unsigned int)(fl_labs[k_2] - fp_base) < 32) {
                            fp_hit = 1;
                        }
                    }
                }
                if (fl_mode == 2) {
                    if (global_row < M) {
                        fp_o0 = FL_OFF[fl_v0 + global_row];
                        fp_nv = FL_OFF[fl_v0 + global_row + 1] - fp_o0;
                    }
                }
                mbarrier_wait(mainloop_done_addr + (epi_stage) * 8, _phase_mainloop_done);
                asm volatile("tcgen05.fence::after_thread_sync;");
                int do_store = first_chunk;
                unsigned int epi_store_stage = 0;
                int ep_row0f = bid_m_1 * 128;
                if (lc_cast != 0) {
                    if (ep_steps_dw != 0) {
                        int fa_h = fp_hit;
                        if (fp_nv > 0) {
                            fa_h = 1;
                        }
                        unsigned int fa_m = __ballot_sync(0xFFFFFFFF, fa_h != 0);
                        unsigned int ft_any = fa_m;
                        if (ft_any == 0) {
                            #pragma unroll 1
                            for (int cgrp = 0; cgrp < 4; cgrp++) {
                                int cgcol = cgrp * 64;
                                float cold[64];
                                if (global_row < M) {
                                    if (lc_old != 0) {
                                        #pragma unroll
                                        for (int cq = 0; cq < 8; cq++) {
                                            {
                                                unsigned _ldv8_0_0;
                                                unsigned _ldv8_0_1;
                                                unsigned _ldv8_0_2;
                                                unsigned _ldv8_0_3;
                                                unsigned _ldv8_0_4;
                                                unsigned _ldv8_0_5;
                                                unsigned _ldv8_0_6;
                                                unsigned _ldv8_0_7;
                                                asm volatile(
                                                    "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                                                    : "=r"(_ldv8_0_0), "=r"(_ldv8_0_1), "=r"(_ldv8_0_2), "=r"(_ldv8_0_3), "=r"(_ldv8_0_4), "=r"(_ldv8_0_5), "=r"(_ldv8_0_6), "=r"(_ldv8_0_7) : "l"((const void*)(WS + (row_out + (unsigned long long)(cgcol + cq * 8)) + (0))) : "memory");
                                                cold[cq * 8 + 0] = __uint_as_float(_ldv8_0_0);
                                                cold[cq * 8 + 1] = __uint_as_float(_ldv8_0_1);
                                                cold[cq * 8 + 2] = __uint_as_float(_ldv8_0_2);
                                                cold[cq * 8 + 3] = __uint_as_float(_ldv8_0_3);
                                                cold[cq * 8 + 4] = __uint_as_float(_ldv8_0_4);
                                                cold[cq * 8 + 5] = __uint_as_float(_ldv8_0_5);
                                                cold[cq * 8 + 6] = __uint_as_float(_ldv8_0_6);
                                                cold[cq * 8 + 7] = __uint_as_float(_ldv8_0_7);
                                            }
                                        }
                                    }
                                }
                                #pragma unroll
                                for (int cf = 0; cf < 4; cf++) {
                                    int cfcol = cgcol + cf * 16;
                                    float _tmem_load_0[16];
                                    tmem_ld_x16(&_tmem_load_0[0], lane_addr + cfcol);
                                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                                    float cvals[16];
                                    #pragma unroll
                                    for (int cj = 0; cj < 16; cj++) {
                                        cvals[cj] = _tmem_load_0[cj];
                                    }
                                    if (global_row < M) {
                                        if (lc_old != 0) {
                                            #pragma unroll
                                            for (int cj_1 = 0; cj_1 < 16; cj_1++) {
                                                float _add_1;
                                                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_1) : "f"(cold[cf * 16 + cj_1]), "f"(cvals[cj_1]));
                                                cvals[cj_1] = _add_1;
                                            }
                                        }
                                        #pragma unroll
                                        for (int cj_2 = 0; cj_2 < 16; cj_2++) {
                                            cvals[cj_2] = dw_g * cvals[cj_2];
                                        }
                                        unsigned int _packed_0[8];
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals[_lp*2 + 0], cvals[_lp*2+1 + 0]));
                                            _packed_0[_lp] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals[_lp*2 + 2], cvals[_lp*2+1 + 2]));
                                            _packed_0[_lp + 1] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals[_lp*2 + 4], cvals[_lp*2+1 + 4]));
                                            _packed_0[_lp + 2] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals[_lp*2 + 6], cvals[_lp*2+1 + 6]));
                                            _packed_0[_lp + 3] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals[_lp*2 + 8], cvals[_lp*2+1 + 8]));
                                            _packed_0[_lp + 4] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals[_lp*2 + 10], cvals[_lp*2+1 + 10]));
                                            _packed_0[_lp + 5] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals[_lp*2 + 12], cvals[_lp*2+1 + 12]));
                                            _packed_0[_lp + 6] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals[_lp*2 + 14], cvals[_lp*2+1 + 14]));
                                            _packed_0[_lp + 7] = *(uint32_t*)&_bf2;
                                        }
                                        {
                                            const unsigned* _raw_stv8_2 = reinterpret_cast<const unsigned*>(_packed_0);
                                            asm volatile(
                                                "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                                :: "l"((void*)(C + (row_out + (unsigned long long)cfcol))), "r"(_raw_stv8_2[0]), "r"(_raw_stv8_2[1]), "r"(_raw_stv8_2[2]), "r"(_raw_stv8_2[3]), "r"(_raw_stv8_2[4]), "r"(_raw_stv8_2[5]), "r"(_raw_stv8_2[6]), "r"(_raw_stv8_2[7]) : "memory");
                                        }
                                    }
                                }
                            }
                        } else {
                            unsigned int ft_own[8];
                            int ft_nv = fp_nv;
                            if (fl_mode == 1) {
                                int fo_base = fl_v0 + global_row - lane;
                                int fo_nv = 0;
                                #pragma unroll
                                for (int k_3 = 0; k_3 < 8; k_3++) {
                                    ft_own[k_3] = 0;
                                    unsigned int fo_hit = __ballot_sync(0xFFFFFFFF, (unsigned int)(fl_labs[k_3] - fo_base) < 32);
                                    int fo_cnt = (int)(unsigned int)__popc(fo_hit);
                                    #pragma unroll 1
                                    for (int _h = 0; _h < fo_cnt; _h++) {
                                        int _find_first_set_3 = __ffs(fo_hit);
                                        int fo_l = _find_first_set_3 - 1;
                                        fo_hit = fo_hit & fo_hit - 1;
                                        int _shfl_sync_4 = __shfl_sync(0xFFFFFFFF, fl_labs[k_3], fo_l);
                                        if (_shfl_sync_4 - fo_base == lane) {
                                            ft_own[k_3] = ft_own[k_3] | 1 << (unsigned int)fo_l;
                                        }
                                    }
                                    fo_nv = fo_nv + (int)(unsigned int)__popc(ft_own[k_3]);
                                }
                                ft_nv = fo_nv;
                            }
                            unsigned int ft_hm = __ballot_sync(0xFFFFFFFF, ft_nv > fl_hot);
                            int ft_lnv = ((ft_nv > fl_hot) ? 0 : ft_nv);
                            int f1_j = 0;
                            int f1_x = 0;
                            float f1_r = 0.0f;
                            if (ft_lnv > 0) {
                                if (fl_mode == 2) {
                                    f1_j = FL_ENT[2 * fp_o0];
                                    f1_x = FL_ENT[2 * fp_o0 + 1];
                                } else {
                                    int fn_j = 256;
                                    #pragma unroll
                                    for (int k_4 = 0; k_4 < 8; k_4++) {
                                        int fn_s = -(32 * k_4);
                                        unsigned int fn_m = ft_own[k_4];
                                        if (fn_s >= 32) {
                                            fn_m = 0;
                                        } else if (fn_s > 0) {
                                            fn_m = fn_m >> (unsigned int)fn_s << (unsigned int)fn_s;
                                        }
                                        if (fn_j == 256) {
                                            if (fn_m != 0) {
                                                int _find_first_set_5 = __ffs(fn_m);
                                                fn_j = 32 * k_4 + _find_first_set_5 - 1;
                                            }
                                        }
                                    }
                                    f1_j = fn_j;
                                    int fx_row = f1_j;
                                    if (fl_xmap != 0) {
                                        fx_row = (int)FL_XMAP[f1_j];
                                    }
                                    f1_x = fx_row;
                                }
                                f1_r = FL_R[f1_j];
                            }
                            if (ft_hm != 0) {
                                #pragma unroll 1
                                for (int ft_hl = 0; ft_hl < 32; ft_hl++) {
                                    if ((ft_hm >> (unsigned int)ft_hl & 1) != 0) {
                                        float fh_v[8];
                                        #pragma unroll 1
                                        for (int q = 0; q < 16; q++) {
                                            float ht_t[16];
                                            tmem_ld_x16(&ht_t[0], lane_addr + q * 16);
                                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                                            #pragma unroll
                                            for (int i = 0; i < 16; i++) {
                                                float ht_s = __shfl_sync(0xFFFFFFFF, ht_t[i], ft_hl);
                                                if (lane == 2 * q + i / 8) {
                                                    fh_v[i % 8] = ht_s;
                                                }
                                            }
                                        }
                                        unsigned long long fh_out = (unsigned long long)(global_row - lane + ft_hl) * (unsigned long long)ldc + (unsigned long long)(ep_off_n + 8 * lane);
                                        float fh_o[8];
                                        if (lc_old != 0) {
                                            {
                                                unsigned _ldv8_6_0;
                                                unsigned _ldv8_6_1;
                                                unsigned _ldv8_6_2;
                                                unsigned _ldv8_6_3;
                                                unsigned _ldv8_6_4;
                                                unsigned _ldv8_6_5;
                                                unsigned _ldv8_6_6;
                                                unsigned _ldv8_6_7;
                                                asm volatile(
                                                    "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                                                    : "=r"(_ldv8_6_0), "=r"(_ldv8_6_1), "=r"(_ldv8_6_2), "=r"(_ldv8_6_3), "=r"(_ldv8_6_4), "=r"(_ldv8_6_5), "=r"(_ldv8_6_6), "=r"(_ldv8_6_7) : "l"((const void*)(WS + fh_out + (0))) : "memory");
                                                fh_o[0 + 0] = __uint_as_float(_ldv8_6_0);
                                                fh_o[0 + 1] = __uint_as_float(_ldv8_6_1);
                                                fh_o[0 + 2] = __uint_as_float(_ldv8_6_2);
                                                fh_o[0 + 3] = __uint_as_float(_ldv8_6_3);
                                                fh_o[0 + 4] = __uint_as_float(_ldv8_6_4);
                                                fh_o[0 + 5] = __uint_as_float(_ldv8_6_5);
                                                fh_o[0 + 6] = __uint_as_float(_ldv8_6_6);
                                                fh_o[0 + 7] = __uint_as_float(_ldv8_6_7);
                                            }
                                        }
                                        #pragma unroll
                                        for (int i_1 = 0; i_1 < 8; i_1++) {
                                            float fv_v = fh_v[i_1];
                                            if (lc_old != 0) {
                                                float _add_7;
                                                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_7) : "f"(fh_o[i_1]), "f"(fh_v[i_1]));
                                                fv_v = _add_7;
                                            }
                                            fh_v[i_1] = fv_v;
                                        }
                                        unsigned int hr_act[1];
                                        #pragma unroll
                                        for (int i_2 = 0; i_2 < 1; i_2++) {
                                            hr_act[i_2] = 0;
                                        }
                                        #pragma unroll
                                        for (int c = 0; c < 8; c++) {
                                            float _abs_8;
                                            asm("abs.f32 %0, %1;" : "=f"(_abs_8) : "f"(fh_v[c]));
                                            if (_abs_8 <= 3.4028235e+38f) {
                                                hr_act[c / 32] = hr_act[c / 32] | 1 << (unsigned int)(c % 32);
                                            }
                                        }
                                        if (fl_mode == 2) {
                                            int fc_o0 = __shfl_sync(0xFFFFFFFF, fp_o0, ft_hl);
                                            int _shfl_sync_9 = __shfl_sync(0xFFFFFFFF, ft_nv, ft_hl);
                                            int fc_end = fc_o0 + _shfl_sync_9;
                                            int fc_e = fc_o0 + lane;
                                            int fc_bx = 0;
                                            float fc_br = 0.0f;
                                            if (fc_e < fc_end) {
                                                int fc_bj = FL_ENT[2 * fc_e];
                                                fc_bx = FL_ENT[2 * fc_e + 1];
                                                fc_br = FL_R[fc_bj];
                                            }
                                            #pragma unroll 1
                                            for (int _b = 0; _b < (fc_end - fc_o0 + 31) / 32; _b++) {
                                                unsigned int fc_m = __ballot_sync(0xFFFFFFFF, fc_e < fc_end);
                                                int fc_cx = fc_bx;
                                                float fc_cr = fc_br;
                                                fc_e = fc_e + 32;
                                                if (fc_e < fc_end) {
                                                    int fc_nj = FL_ENT[2 * fc_e];
                                                    fc_bx = FL_ENT[2 * fc_e + 1];
                                                    fc_br = FL_R[fc_nj];
                                                }
                                                unsigned int fb_m = fc_m;
                                                int fb_ng = ((int)(unsigned int)__popc(fc_m) + 4 - 1) / 4;
                                                #pragma unroll 1
                                                for (int _g = 0; _g < fb_ng; _g++) {
                                                    unsigned int fb_w[16];
                                                    float fb_r[4];
                                                    #pragma unroll
                                                    for (int p = 0; p < 4; p++) {
                                                        int _find_first_set_10 = __ffs(fb_m);
                                                        int fb_k = _find_first_set_10 - 1;
                                                        fb_m = fb_m & fb_m - 1;
                                                        int fb_src = ((fb_k >= 0) ? fb_k : 0);
                                                        int fb_xr = __shfl_sync(0xFFFFFFFF, fc_cx, fb_src);
                                                        float fb_rv = __shfl_sync(0xFFFFFFFF, fc_cr, fb_src);
                                                        fb_r[p] = ((fb_k >= 0) ? fb_rv : 0.0f);
                                                        if (fb_r[p] != 0.0f) {
                                                            unsigned long long fl_off = (unsigned long long)fb_xr * (unsigned long long)fl_ldx + (unsigned long long)(ep_off_n + 8 * lane);
                                                            if (fl_xvec != 0) {
                                                                #pragma unroll
                                                                for (int q_1 = 0; q_1 < 1; q_1++) {
                                                                    {
                                                                        uint4 _uv4_11 = *reinterpret_cast<const uint4*>(FL_X + (fl_off + (unsigned long long)(q_1 * 8)) + 0);
                                                                        fb_w[p * 4 + q_1 * 4 + 0] = _uv4_11.x;
                                                                        fb_w[p * 4 + q_1 * 4 + 1] = _uv4_11.y;
                                                                        fb_w[p * 4 + q_1 * 4 + 2] = _uv4_11.z;
                                                                        fb_w[p * 4 + q_1 * 4 + 3] = _uv4_11.w;
                                                                    }
                                                                }
                                                            } else {
                                                                #pragma unroll
                                                                for (int c2 = 0; c2 < 4; c2++) {
                                                                    fb_w[p * 4 + c2] = (unsigned int)reinterpret_cast<uint16_t*>(FL_X)[fl_off + (unsigned long long)(2 * c2)] | (unsigned int)reinterpret_cast<uint16_t*>(FL_X)[fl_off + (unsigned long long)(2 * c2 + 1)] << 16;
                                                                }
                                                            }
                                                        }
                                                    }
                                                    #pragma unroll
                                                    for (int p_1 = 0; p_1 < 4; p_1++) {
                                                        if (fb_r[p_1] != 0.0f) {
                                                            #pragma unroll
                                                            for (int c_1 = 0; c_1 < 8; c_1++) {
                                                                float fw_x = ((c_1 % 2 == 0) ? __uint_as_float(fb_w[p_1 * 4 + c_1 / 2] << 16) : __uint_as_float(fb_w[p_1 * 4 + c_1 / 2] & 4294901760u));
                                                                if ((hr_act[c_1 / 32] >> (unsigned int)(c_1 % 32) & 1) != 0) {
                                                                    if (fw_x != 0.0f) {
                                                                        float _fma_12;
                                                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_12) : "f"(fb_r[p_1]), "f"(fw_x), "f"(fh_v[c_1]));
                                                                        fh_v[c_1] = _fma_12;
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if (fl_mode == 1) {
                                            #pragma unroll 1
                                            for (int k_5 = 0; k_5 < 8; k_5++) {
                                                unsigned int fwd_w = ft_own[0];
                                                #pragma unroll
                                                for (int i_3 = 1; i_3 < 8; i_3++) {
                                                    if (k_5 == i_3) {
                                                        fwd_w = ft_own[i_3];
                                                    }
                                                }
                                                unsigned int fc_sm = __shfl_sync(0xFFFFFFFF, fwd_w, ft_hl);
                                                int fc_sx = 0;
                                                float fc_sr = 0.0f;
                                                if ((fc_sm >> (unsigned int)lane & 1) != 0) {
                                                    int fx_row_1 = 32 * k_5 + lane;
                                                    if (fl_xmap != 0) {
                                                        fx_row_1 = (int)FL_XMAP[32 * k_5 + lane];
                                                    }
                                                    fc_sx = fx_row_1;
                                                    fc_sr = FL_R[32 * k_5 + lane];
                                                }
                                                unsigned int fb_m_1 = fc_sm;
                                                int fb_ng_1 = ((int)(unsigned int)__popc(fc_sm) + 4 - 1) / 4;
                                                #pragma unroll 1
                                                for (int _g_1 = 0; _g_1 < fb_ng_1; _g_1++) {
                                                    unsigned int fb_w_1[16];
                                                    float fb_r_1[4];
                                                    #pragma unroll
                                                    for (int p_2 = 0; p_2 < 4; p_2++) {
                                                        int _find_first_set_13 = __ffs(fb_m_1);
                                                        int fb_k_1 = _find_first_set_13 - 1;
                                                        fb_m_1 = fb_m_1 & fb_m_1 - 1;
                                                        int fb_src_1 = ((fb_k_1 >= 0) ? fb_k_1 : 0);
                                                        int fb_xr_1 = __shfl_sync(0xFFFFFFFF, fc_sx, fb_src_1);
                                                        float fb_rv_1 = __shfl_sync(0xFFFFFFFF, fc_sr, fb_src_1);
                                                        fb_r_1[p_2] = ((fb_k_1 >= 0) ? fb_rv_1 : 0.0f);
                                                        if (fb_r_1[p_2] != 0.0f) {
                                                            unsigned long long fl_off_1 = (unsigned long long)fb_xr_1 * (unsigned long long)fl_ldx + (unsigned long long)(ep_off_n + 8 * lane);
                                                            if (fl_xvec != 0) {
                                                                #pragma unroll
                                                                for (int q_2 = 0; q_2 < 1; q_2++) {
                                                                    {
                                                                        uint4 _uv4_14 = *reinterpret_cast<const uint4*>(FL_X + (fl_off_1 + (unsigned long long)(q_2 * 8)) + 0);
                                                                        fb_w_1[p_2 * 4 + q_2 * 4 + 0] = _uv4_14.x;
                                                                        fb_w_1[p_2 * 4 + q_2 * 4 + 1] = _uv4_14.y;
                                                                        fb_w_1[p_2 * 4 + q_2 * 4 + 2] = _uv4_14.z;
                                                                        fb_w_1[p_2 * 4 + q_2 * 4 + 3] = _uv4_14.w;
                                                                    }
                                                                }
                                                            } else {
                                                                #pragma unroll
                                                                for (int c2_1 = 0; c2_1 < 4; c2_1++) {
                                                                    fb_w_1[p_2 * 4 + c2_1] = (unsigned int)reinterpret_cast<uint16_t*>(FL_X)[fl_off_1 + (unsigned long long)(2 * c2_1)] | (unsigned int)reinterpret_cast<uint16_t*>(FL_X)[fl_off_1 + (unsigned long long)(2 * c2_1 + 1)] << 16;
                                                                }
                                                            }
                                                        }
                                                    }
                                                    #pragma unroll
                                                    for (int p_3 = 0; p_3 < 4; p_3++) {
                                                        if (fb_r_1[p_3] != 0.0f) {
                                                            #pragma unroll
                                                            for (int c_2 = 0; c_2 < 8; c_2++) {
                                                                float fw_x_1 = ((c_2 % 2 == 0) ? __uint_as_float(fb_w_1[p_3 * 4 + c_2 / 2] << 16) : __uint_as_float(fb_w_1[p_3 * 4 + c_2 / 2] & 4294901760u));
                                                                if ((hr_act[c_2 / 32] >> (unsigned int)(c_2 % 32) & 1) != 0) {
                                                                    if (fw_x_1 != 0.0f) {
                                                                        float _fma_15;
                                                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_15) : "f"(fb_r_1[p_3]), "f"(fw_x_1), "f"(fh_v[c_2]));
                                                                        fh_v[c_2] = _fma_15;
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        float fh_c[8];
                                        #pragma unroll
                                        for (int i_4 = 0; i_4 < 8; i_4++) {
                                            fh_c[i_4] = dw_g * fh_v[i_4];
                                        }
                                        unsigned int fh_p[4];
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(fh_c[_lp*2 + 0], fh_c[_lp*2+1 + 0]));
                                            fh_p[_lp] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(fh_c[_lp*2 + 2], fh_c[_lp*2+1 + 2]));
                                            fh_p[_lp + 1] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(fh_c[_lp*2 + 4], fh_c[_lp*2+1 + 4]));
                                            fh_p[_lp + 2] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(fh_c[_lp*2 + 6], fh_c[_lp*2+1 + 6]));
                                            fh_p[_lp + 3] = *(uint32_t*)&_bf2;
                                        }
                                        reinterpret_cast<int4*>(C + fh_out)[0] = reinterpret_cast<int4*>(fh_p)[0];
                                    }
                                }
                            }
                            int ft_st = 0;
                            if (global_row < M) {
                                ft_st = ((ft_nv <= fl_hot) ? 1 : 0);
                            }
                            #pragma unroll 1
                            for (int cgrp_1 = 0; cgrp_1 < 8; cgrp_1++) {
                                int cgcol_1 = cgrp_1 * 32;
                                float cold_1[32];
                                if (ft_st != 0) {
                                    if (lc_old != 0) {
                                        #pragma unroll
                                        for (int cq_1 = 0; cq_1 < 4; cq_1++) {
                                            {
                                                unsigned _ldv8_16_0;
                                                unsigned _ldv8_16_1;
                                                unsigned _ldv8_16_2;
                                                unsigned _ldv8_16_3;
                                                unsigned _ldv8_16_4;
                                                unsigned _ldv8_16_5;
                                                unsigned _ldv8_16_6;
                                                unsigned _ldv8_16_7;
                                                asm volatile(
                                                    "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                                                    : "=r"(_ldv8_16_0), "=r"(_ldv8_16_1), "=r"(_ldv8_16_2), "=r"(_ldv8_16_3), "=r"(_ldv8_16_4), "=r"(_ldv8_16_5), "=r"(_ldv8_16_6), "=r"(_ldv8_16_7) : "l"((const void*)(WS + (row_out + (unsigned long long)(cgcol_1 + cq_1 * 8)) + (0))) : "memory");
                                                cold_1[cq_1 * 8 + 0] = __uint_as_float(_ldv8_16_0);
                                                cold_1[cq_1 * 8 + 1] = __uint_as_float(_ldv8_16_1);
                                                cold_1[cq_1 * 8 + 2] = __uint_as_float(_ldv8_16_2);
                                                cold_1[cq_1 * 8 + 3] = __uint_as_float(_ldv8_16_3);
                                                cold_1[cq_1 * 8 + 4] = __uint_as_float(_ldv8_16_4);
                                                cold_1[cq_1 * 8 + 5] = __uint_as_float(_ldv8_16_5);
                                                cold_1[cq_1 * 8 + 6] = __uint_as_float(_ldv8_16_6);
                                                cold_1[cq_1 * 8 + 7] = __uint_as_float(_ldv8_16_7);
                                            }
                                        }
                                    }
                                }
                                unsigned int ft_w[16];
                                if (f1_r != 0.0f) {
                                    unsigned long long fl_off_2 = (unsigned long long)f1_x * (unsigned long long)fl_ldx + (unsigned long long)(ep_off_n + cgcol_1);
                                    if (fl_xvec != 0) {
                                        #pragma unroll
                                        for (int q_3 = 0; q_3 < 4; q_3++) {
                                            {
                                                uint4 _uv4_17 = *reinterpret_cast<const uint4*>(FL_X + (fl_off_2 + (unsigned long long)(q_3 * 8)) + 0);
                                                ft_w[q_3 * 4 + 0] = _uv4_17.x;
                                                ft_w[q_3 * 4 + 1] = _uv4_17.y;
                                                ft_w[q_3 * 4 + 2] = _uv4_17.z;
                                                ft_w[q_3 * 4 + 3] = _uv4_17.w;
                                            }
                                        }
                                    } else {
                                        #pragma unroll
                                        for (int c2_2 = 0; c2_2 < 16; c2_2++) {
                                            ft_w[c2_2] = (unsigned int)reinterpret_cast<uint16_t*>(FL_X)[fl_off_2 + (unsigned long long)(2 * c2_2)] | (unsigned int)reinterpret_cast<uint16_t*>(FL_X)[fl_off_2 + (unsigned long long)(2 * c2_2 + 1)] << 16;
                                        }
                                    }
                                }
                                #pragma unroll
                                for (int cf_1 = 0; cf_1 < 2; cf_1++) {
                                    float _tmem_load_0_1[16];
                                    tmem_ld_x16(&_tmem_load_0_1[0], lane_addr + (cgcol_1 + cf_1 * 16));
                                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                                    #pragma unroll
                                    for (int cj_3 = 0; cj_3 < 16; cj_3++) {
                                        float fv_v_1 = _tmem_load_0_1[cj_3];
                                        if (lc_old != 0) {
                                            float _add_18;
                                            asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_18) : "f"(cold_1[cf_1 * 16 + cj_3]), "f"(_tmem_load_0_1[cj_3]));
                                            fv_v_1 = _add_18;
                                        }
                                        cold_1[cf_1 * 16 + cj_3] = fv_v_1;
                                    }
                                }
                                if (ft_lnv > 0) {
                                    unsigned int ft_act[1];
                                    #pragma unroll
                                    for (int i_5 = 0; i_5 < 1; i_5++) {
                                        ft_act[i_5] = 0;
                                    }
                                    #pragma unroll
                                    for (int c_3 = 0; c_3 < 32; c_3++) {
                                        float _abs_19;
                                        asm("abs.f32 %0, %1;" : "=f"(_abs_19) : "f"(cold_1[c_3]));
                                        if (_abs_19 <= 3.4028235e+38f) {
                                            ft_act[c_3 / 32] = ft_act[c_3 / 32] | 1 << (unsigned int)(c_3 % 32);
                                        }
                                    }
                                    if (f1_r != 0.0f) {
                                        #pragma unroll
                                        for (int c_4 = 0; c_4 < 32; c_4++) {
                                            float fw_x_2 = ((c_4 % 2 == 0) ? __uint_as_float(ft_w[c_4 / 2] << 16) : __uint_as_float(ft_w[c_4 / 2] & 4294901760u));
                                            if ((ft_act[c_4 / 32] >> (unsigned int)(c_4 % 32) & 1) != 0) {
                                                if (fw_x_2 != 0.0f) {
                                                    float _fma_20;
                                                    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_20) : "f"(f1_r), "f"(fw_x_2), "f"(cold_1[c_4]));
                                                    cold_1[c_4] = _fma_20;
                                                }
                                            }
                                        }
                                    }
                                    int fg_j = f1_j;
                                    #pragma unroll 1
                                    for (int e = 1; e < ft_lnv; e++) {
                                        int fg_ej = 0;
                                        int fg_ex = 0;
                                        if (fl_mode == 2) {
                                            fg_ej = FL_ENT[2 * (fp_o0 + e)];
                                            fg_ex = FL_ENT[2 * (fp_o0 + e) + 1];
                                        } else {
                                            int fn_j_1 = 256;
                                            #pragma unroll
                                            for (int k_6 = 0; k_6 < 8; k_6++) {
                                                int fn_s_1 = fg_j + 1 - 32 * k_6;
                                                unsigned int fn_m_1 = ft_own[k_6];
                                                if (fn_s_1 >= 32) {
                                                    fn_m_1 = 0;
                                                } else if (fn_s_1 > 0) {
                                                    fn_m_1 = fn_m_1 >> (unsigned int)fn_s_1 << (unsigned int)fn_s_1;
                                                }
                                                if (fn_j_1 == 256) {
                                                    if (fn_m_1 != 0) {
                                                        int _find_first_set_21 = __ffs(fn_m_1);
                                                        fn_j_1 = 32 * k_6 + _find_first_set_21 - 1;
                                                    }
                                                }
                                            }
                                            fg_ej = fn_j_1;
                                            int fx_row_2 = fg_ej;
                                            if (fl_xmap != 0) {
                                                fx_row_2 = (int)FL_XMAP[fg_ej];
                                            }
                                            fg_ex = fx_row_2;
                                        }
                                        fg_j = fg_ej;
                                        float fe_r = FL_R[fg_ej];
                                        if (fe_r != 0.0f) {
                                            unsigned int fe_w[16];
                                            unsigned long long fl_off_3 = (unsigned long long)fg_ex * (unsigned long long)fl_ldx + (unsigned long long)(ep_off_n + cgcol_1);
                                            if (fl_xvec != 0) {
                                                #pragma unroll
                                                for (int q_4 = 0; q_4 < 4; q_4++) {
                                                    {
                                                        uint4 _uv4_22 = *reinterpret_cast<const uint4*>(FL_X + (fl_off_3 + (unsigned long long)(q_4 * 8)) + 0);
                                                        fe_w[q_4 * 4 + 0] = _uv4_22.x;
                                                        fe_w[q_4 * 4 + 1] = _uv4_22.y;
                                                        fe_w[q_4 * 4 + 2] = _uv4_22.z;
                                                        fe_w[q_4 * 4 + 3] = _uv4_22.w;
                                                    }
                                                }
                                            } else {
                                                #pragma unroll
                                                for (int c2_3 = 0; c2_3 < 16; c2_3++) {
                                                    fe_w[c2_3] = (unsigned int)reinterpret_cast<uint16_t*>(FL_X)[fl_off_3 + (unsigned long long)(2 * c2_3)] | (unsigned int)reinterpret_cast<uint16_t*>(FL_X)[fl_off_3 + (unsigned long long)(2 * c2_3 + 1)] << 16;
                                                }
                                            }
                                            #pragma unroll
                                            for (int c_5 = 0; c_5 < 32; c_5++) {
                                                float fw_x_3 = ((c_5 % 2 == 0) ? __uint_as_float(fe_w[c_5 / 2] << 16) : __uint_as_float(fe_w[c_5 / 2] & 4294901760u));
                                                if ((ft_act[c_5 / 32] >> (unsigned int)(c_5 % 32) & 1) != 0) {
                                                    if (fw_x_3 != 0.0f) {
                                                        float _fma_23;
                                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_23) : "f"(fe_r), "f"(fw_x_3), "f"(cold_1[c_5]));
                                                        cold_1[c_5] = _fma_23;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if (ft_st != 0) {
                                    #pragma unroll
                                    for (int cf_2 = 0; cf_2 < 2; cf_2++) {
                                        float cvals_1[16];
                                        #pragma unroll
                                        for (int cj_4 = 0; cj_4 < 16; cj_4++) {
                                            cvals_1[cj_4] = dw_g * cold_1[cf_2 * 16 + cj_4];
                                        }
                                        unsigned int _packed_0_1[8];
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals_1[_lp*2 + 0], cvals_1[_lp*2+1 + 0]));
                                            _packed_0_1[_lp] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals_1[_lp*2 + 2], cvals_1[_lp*2+1 + 2]));
                                            _packed_0_1[_lp + 1] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals_1[_lp*2 + 4], cvals_1[_lp*2+1 + 4]));
                                            _packed_0_1[_lp + 2] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals_1[_lp*2 + 6], cvals_1[_lp*2+1 + 6]));
                                            _packed_0_1[_lp + 3] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals_1[_lp*2 + 8], cvals_1[_lp*2+1 + 8]));
                                            _packed_0_1[_lp + 4] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals_1[_lp*2 + 10], cvals_1[_lp*2+1 + 10]));
                                            _packed_0_1[_lp + 5] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals_1[_lp*2 + 12], cvals_1[_lp*2+1 + 12]));
                                            _packed_0_1[_lp + 6] = *(uint32_t*)&_bf2;
                                        }
                                        #pragma unroll
                                        for (int _lp = 0; _lp < 1; _lp++) {
                                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(cvals_1[_lp*2 + 14], cvals_1[_lp*2+1 + 14]));
                                            _packed_0_1[_lp + 7] = *(uint32_t*)&_bf2;
                                        }
                                        {
                                            const unsigned* _raw_stv8_24 = reinterpret_cast<const unsigned*>(_packed_0_1);
                                            asm volatile(
                                                "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                                :: "l"((void*)(C + (row_out + (unsigned long long)(cgcol_1 + cf_2 * 16)))), "r"(_raw_stv8_24[0]), "r"(_raw_stv8_24[1]), "r"(_raw_stv8_24[2]), "r"(_raw_stv8_24[3]), "r"(_raw_stv8_24[4]), "r"(_raw_stv8_24[5]), "r"(_raw_stv8_24[6]), "r"(_raw_stv8_24[7]) : "memory");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (lc_cast == 0) {
                    #pragma unroll 1
                    for (int box = 0; box < ((ep_steps_dw != 0) ? 8 : 0); box++) {
                        int stage_row_f = epi_store_stage * 128 + (unsigned int)local_row;
                        asm volatile("barrier.sync 8, 128;" ::: "memory");
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        unsigned int s_abs = smem_epi_addr + (unsigned int)(stage_row_f * 128);
                        unsigned int s_swz = s_abs / 8 & 112;
                        #pragma unroll
                        for (int f = 0; f < 2; f++) {
                            int fcolw = box * 32 + f * 16;
                            float _tmem_load_0_2[16];
                            tmem_ld_x16(&_tmem_load_0_2[0], lane_addr + fcolw);
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"((smem_epi_addr + ((unsigned int)(stage_row_f * 128) + ((unsigned int)(f * 64) ^ s_swz)))), "f"(_tmem_load_0_2[0]), "f"(_tmem_load_0_2[1]), "f"(_tmem_load_0_2[2]), "f"(_tmem_load_0_2[3]) : "memory");
                            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"((smem_epi_addr + ((unsigned int)(stage_row_f * 128) + ((unsigned int)(f * 64 + 16) ^ s_swz)))), "f"(_tmem_load_0_2[4]), "f"(_tmem_load_0_2[5]), "f"(_tmem_load_0_2[6]), "f"(_tmem_load_0_2[7]) : "memory");
                            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"((smem_epi_addr + ((unsigned int)(stage_row_f * 128) + ((unsigned int)(f * 64 + 32) ^ s_swz)))), "f"(_tmem_load_0_2[8]), "f"(_tmem_load_0_2[9]), "f"(_tmem_load_0_2[10]), "f"(_tmem_load_0_2[11]) : "memory");
                            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"((smem_epi_addr + ((unsigned int)(stage_row_f * 128) + ((unsigned int)(f * 64 + 48) ^ s_swz)))), "f"(_tmem_load_0_2[12]), "f"(_tmem_load_0_2[13]), "f"(_tmem_load_0_2[14]), "f"(_tmem_load_0_2[15]) : "memory");
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile("barrier.sync 8, 128;" ::: "memory");
                        #pragma unroll
                        for (int rp = 0; rp < 8; rp++) {
                            int rr = rp * 16 + local_row / 8;
                            int rc = local_row % 8;
                            unsigned int r_abs = smem_epi_addr + (epi_store_stage * 128 + (unsigned int)rr) * 128;
                            unsigned int r_swz = r_abs / 8 & 112;
                            unsigned int rw[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&rw[0])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 3]))
                                : "r"(r_abs + ((unsigned int)(rc * 16) ^ r_swz)));
                            float rf[4];
                            #pragma unroll
                            for (int j4 = 0; j4 < 4; j4++) {
                                rf[j4] = __uint_as_float(rw[j4]);
                            }
                            int g_row = ep_row0f + rr;
                            if (g_row < M) {
                                unsigned long long g_idx = (unsigned long long)g_row * (unsigned long long)ldc + (unsigned long long)(ep_off_n + box * 32 + rc * 4);
                                if (do_store == 1) {
                                    {
                                        float4 _v4 = make_float4(rf[0 + 0], rf[0 + 1], rf[0 + 2], rf[0 + 3]);
                                        *reinterpret_cast<float4*>((WS + g_idx) + 0) = _v4;
                                    }
                                } else {
                                    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<uint64_t>(&WS[g_idx])), "f"(rf[0]), "f"(rf[1]), "f"(rf[2]), "f"(rf[3]) : "memory");
                                }
                            }
                        }
                        epi_store_stage += 1;
                        if (epi_store_stage == 2) { epi_store_stage = 0; }
                    }
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                if (elect_sync()) {
                    asm volatile(
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                        :: "r"((epilogue_done_addr + (epi_stage) * 8) & 0xFEFFFFFF) : "memory");
                }
                epi_stage += 1;
                if (epi_stage == 2) { epi_stage = 0; _phase_mainloop_done ^= 1; }
                if (valid_1 == 0) {
                    break;
                }
                ep_tile = ctaid_1 + ep_rank_u;
            }
        }
    }
    // ---- Role: sched ----
    if (warp == 6) {
        { // sched_main
            unsigned int _phase_thr_full = 0;
            unsigned int _phase_clc_empty = 1;
            unsigned int _phase_clc_full_3 = 0;
            if (cta_rank == 0) {
                unsigned int sched_clc_stage = 0;
                unsigned int sched_thr_stage = 0;
                int sched_pairs = (int)cluster_size >> 1;
                int sched_ctas = sched_pairs * 2;
                #pragma unroll 1
                for (unsigned int _sp = 0; _sp < m_tiles / 2 * (ldc / 256 / 2); _sp++) {
                    mbarrier_wait(thr_full_addr + (sched_thr_stage) * 8, _phase_thr_full);
                    mbarrier_arrive(thr_empty_addr + (sched_thr_stage) * 8);
                    sched_thr_stage += 1;
                    if (sched_thr_stage == 2) { sched_thr_stage = 0; _phase_thr_full ^= 1; }
                    mbarrier_wait(clc_empty_addr + (sched_clc_stage) * 8, _phase_clc_empty);
                    if (sched_ctas > lane) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                            "}"
                            :: "r"(clc_full_addr + (sched_clc_stage) * 8), "r"(lane), "r"((uint32_t)(16)) : "memory");
                    }
                    if (elect_sync()) {
                        asm volatile(
                            "fence.proxy.async.shared::cta;\n\t"
                            "clusterlaunchcontrol.try_cancel.async.shared::cta"
                                ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                                " [%0], [%1];"
                            :: "r"(clc_resp_addr + sched_clc_stage * 16 + 0 * 16), "r"(clc_full_addr + sched_clc_stage * 8)
                            : "memory");
                    }
                    mbarrier_wait(clc_full_addr + (sched_clc_stage) * 8, _phase_clc_full_3);
                    uint32_t _clc_valid_0 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %0, 1, 0, p1;\n\t"
                        "}\n"
                        : "=r"(_clc_valid_0)
                        : "r"(clc_resp_addr + sched_clc_stage * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(clc_empty_addr + (sched_clc_stage) * 8), "r"(0) : "memory");
                    sched_clc_stage += 1;
                    if (sched_clc_stage == 2) { sched_clc_stage = 0; _phase_clc_empty ^= 1; _phase_clc_full_3 ^= 1; }
                    if (_clc_valid_0 == 0) {
                        break;
                    }
                }
                #pragma unroll
                for (int _st = 0; _st < 2; _st++) {
                    mbarrier_wait(clc_empty_addr + (sched_clc_stage) * 8, _phase_clc_empty);
                    sched_clc_stage += 1;
                    if (sched_clc_stage == 2) { sched_clc_stage = 0; _phase_clc_empty ^= 1; _phase_clc_full_3 ^= 1; }
                }
            }
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("barrier.cluster.arrive.release.aligned;");
    asm volatile("barrier.cluster.wait.acquire.aligned;");

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"
