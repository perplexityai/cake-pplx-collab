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
#define BLOCK_N 256
#define BLOCK_K 64
#define MMA_K 16
#define CTA_GROUP 2
#define NUM_STAGES 4
#define TILE_K 512
#define TMEM_NCOLS 512
#define NUM_EPILOGUE_WARPS 8
#define CLUSTER_M 256
#define EPI_CHUNK 16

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







__device__ __forceinline__ void tma_3d_gmem2smem_cta2(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_store_3d(
    const void *tmap, int x, int y, int z, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3}], [%4];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_addr) : "memory");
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

__global__ __launch_bounds__(320) __cluster_dims__(2,1,1) void
kernel_cake_moe_grouped_gemm_9f489f95d8e138f00f9f_lead_wgrad_out32(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, float* __restrict__ C, int* __restrict__ offs, int* __restrict__ m_begin, uint8_t* __restrict__ tensormap_workspace, float* __restrict__ partials, int tail_splits, int raster_rows, int num_groups, int sum_m, int N, int K, int ldc, int stride_e, unsigned int* __restrict__ wave_sync, int wave_mode, const __grid_constant__ CUtensorMap cmap)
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
    #define mma_done_addr (mbar_base + 32)
    #define mainloop_done_addr (mbar_base + 64)
    #define epilogue_done_addr (mbar_base + 72)
    #define epi_free0_addr (mbar_base + 80)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    __nv_bfloat16* smem_a = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_a_addr = smem + 1024;
    __nv_bfloat16* smem_b0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 17408);
    const int smem_b0_addr = smem + 17408;
    __nv_bfloat16* smem_b1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 33792);
    const int smem_b1_addr = smem + 33792;
    float* _er_stage = reinterpret_cast<float*>(smem_raw + 198656);
    const int er_stage_addr = smem + 198656;

    // Mbarrier init (11 barriers at smem_raw[0..88))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'tma_pipe' ---
            // tma_full: 4 barriers, init_count=2
            mbarrier_init(smem + 0, 2);
            mbarrier_init(smem + 8, 2);
            mbarrier_init(smem + 16, 2);
            mbarrier_init(smem + 24, 2);
            // mma_done: 4 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // --- pipeline 'mainloop_pipe' ---
            // mainloop_done: 1 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            // epilogue_done: 1 barriers, init_count=16
            mbarrier_init(smem + 72, 16);
            // epi_free0: 1 barriers, init_count=16
            mbarrier_init(smem + 80, 16);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 88);
    if (warp == 0) {
        int _tmem_hold = smem + 88;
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
            unsigned int grid_n_u = (unsigned int)(N / BLOCK_N);
            unsigned int grid_k_u = (unsigned int)(K / TILE_K);
            unsigned int tiles_per_group = grid_n_u * grid_k_u;
            unsigned int total_tiles = (unsigned int)num_groups * tiles_per_group;
            unsigned int num_clusters_u = (unsigned int)num_clusters;
            unsigned int cluster_u = (unsigned int)cluster_id;
            int cta_linear = (int)cluster_u * CTA_GROUP + cta_rank;
            unsigned int cta_base = (unsigned int)cta_linear * 2304;
            unsigned int map_slot = 0;
            int slot_group = -1;
            unsigned int _phase_mma_done = 1;
            if (elect_sync()) {
                #pragma unroll
                for (int pair = 0; pair < 9; pair++) {
                    {
                const uint64_t* __tm_src = reinterpret_cast<const uint64_t*>((&A));
                uint64_t* __tm_dst = reinterpret_cast<uint64_t*>((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(pair * 256))));
                #pragma unroll
                for (int __tm_i = 0; __tm_i < 16; ++__tm_i) {
                    __tm_dst[__tm_i] = __tm_src[__tm_i];
                }
            }
                    {
                const uint64_t* __tm_src = reinterpret_cast<const uint64_t*>((&B));
                uint64_t* __tm_dst = reinterpret_cast<uint64_t*>((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(pair * 256) + 128)));
                #pragma unroll
                for (int __tm_i = 0; __tm_i < 16; ++__tm_i) {
                    __tm_dst[__tm_i] = __tm_src[__tm_i];
                }
            }
                }
                asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
                #pragma unroll
                for (int pair_1 = 0; pair_1 < 9; pair_1++) {
                    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(pair_1 * 256)))) : "memory");
                    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(pair_1 * 256) + 128))) : "memory");
                }
                int m_begin_r = m_begin[0];
                int m_begin_l = m_begin_r;
                unsigned int reg_end = total_tiles;
                unsigned int tail_base = total_tiles / num_clusters_u * num_clusters_u;
                unsigned int full_waves = tail_base / num_clusters_u;
                if (tail_splits > 1) {
                    reg_end = tail_base;
                }
                #pragma unroll 1
                for (unsigned int t = cluster_u; t < reg_end; t += num_clusters_u) {
                    unsigned int w = t / num_clusters_u;
                    unsigned int p = t - w * num_clusters_u;
                    if (w % 2 == 1) {
                        if (w < full_waves) {
                            p = num_clusters_u - 1 - p;
                        }
                    }
                    unsigned int ts = w * num_clusters_u + p;
                    if (wave_mode > 0) {
                        if (w > 0) {
                            if (w <= full_waves) {
                                unsigned int ws_target = w * num_clusters_u * (unsigned int)CTA_GROUP;
                                int ws_go = 1;
                                if (wave_mode == 2) {
                                    unsigned int ws_u_hi = (w + 1) * num_clusters_u - 1;
                                    if (ws_u_hi >= total_tiles) {
                                        ws_u_hi = total_tiles - 1;
                                    }
                                    int ws_e_lo = (int)((w - 1) * num_clusters_u / tiles_per_group);
                                    int ws_e_hi = (int)(ws_u_hi / tiles_per_group);
                                    int ws_end = offs[ws_e_lo];
                                    int ws_beg = m_begin_l;
                                    if (ws_e_lo > 0) {
                                        ws_beg = offs[ws_e_lo - 1];
                                    }
                                    int ws_mn = (ws_end - ws_beg + (BLOCK_K - 1)) / BLOCK_K;
                                    int ws_mx = ws_mn;
                                    #pragma unroll 1
                                    for (int ws_e = ws_e_lo + 1; ws_e < ws_e_hi + 1; ws_e++) {
                                        int ws_len = (offs[ws_e] - offs[ws_e - 1] + (BLOCK_K - 1)) / BLOCK_K;
                                        if (ws_len < ws_mn) {
                                            ws_mn = ws_len;
                                        }
                                        if (ws_len > ws_mx) {
                                            ws_mx = ws_len;
                                        }
                                    }
                                    if (ws_mx < (ws_mx - ws_mn) * 32) {
                                        ws_go = 0;
                                    }
                                }
                                if ((w - 1) % 8 != 0) {
                                    ws_go = 0;
                                }
                                #pragma unroll 1
                                for (int _ws_i = 0; _ws_i < 4096; _ws_i++) {
                                    if (ws_go == 0) {
                                        break;
                                    }
                                    uint32_t _relaxed_ld_0;
                                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_0) : "l"(wave_sync) : "memory");
                                    unsigned int ws_seen = _relaxed_ld_0;
                                    if (ws_seen >= ws_target) {
                                        break;
                                    }
                                    asm volatile("nanosleep.u32 %0;" :: "r"(128));
                                }
                            }
                        }
                    }
                    unsigned int e_u = ts / tiles_per_group;
                    unsigned int rem = ts - e_u * tiles_per_group;
                    unsigned int n_block = 0;
                    unsigned int k_block = 0;
                    unsigned int rr_n_block = (unsigned int)raster_rows;
                    unsigned int nc_n_block = rem / grid_k_u;
                    unsigned int kr_n_block = rem / grid_n_u;
                    n_block = nc_n_block * (1 - rr_n_block) + (rem - kr_n_block * grid_n_u) * rr_n_block;
                    k_block = (rem - nc_n_block * grid_k_u) * (1 - rr_n_block) + kr_n_block * rr_n_block;
                    int e_i = (int)e_u;
                    int end_e = offs[e_i];
                    int prev_i = e_i - 1;
                    if (prev_i < 0) {
                        prev_i = 0;
                    }
                    int start_e = offs[prev_i];
                    if (e_i == 0) {
                        start_e = m_begin_l;
                    }
                    int k_iters = (end_e - start_e + (BLOCK_K - 1)) / BLOCK_K;
                    int k_iters_eff = k_iters;
                    int m_base = start_e;
                    if (k_iters == 0) {
                        k_iters_eff = 1;
                        m_base = sum_m;
                    }
                    if (k_iters > 0) {
                        if (e_i != slot_group) {
                            map_slot += 1;
                            if (map_slot == 9) { map_slot = 0; }
                            asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(((map_slot + 1 < 9) ? map_slot + 1 : (unsigned int)0) * 256)))));
                            asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(((map_slot + 1 < 9) ? map_slot + 1 : (unsigned int)0) * 256) + 128))));
                            asm volatile("tensormap.replace.tile.global_dim.global.b1024.b32 [%0], 1, %1;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)))), "r"((uint32_t)(end_e)) : "memory");
                            asm volatile("tensormap.replace.tile.global_dim.global.b1024.b32 [%0], 1, %1;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128))), "r"((uint32_t)(end_e)) : "memory");
                            asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
                            asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)))) : "memory");
                            asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128))) : "memory");
                            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)))) : "memory");
                            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128))) : "memory");
                            slot_group = e_i;
                        }
                    }
                    int n_chunk0 = (int)n_block * (BLOCK_N / 64) + cta_rank * 2;
                    int k_chunk0 = (int)k_block * (TILE_K / 64) + cta_rank * 2;
                    #pragma unroll 1
                    for (int iter_m = 0; iter_m < k_iters_eff; iter_m++) {
                        int m_coord = m_base + iter_m * BLOCK_K;
                        mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
                        tma_3d_gmem2smem_cta2(smem_a_addr + load_stage * 49152, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)), 0, m_coord, n_chunk0, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        tma_3d_gmem2smem_cta2(smem_a_addr + load_stage * 49152 + 8192, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)), 0, m_coord, n_chunk0 + 1, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        tma_3d_gmem2smem_cta2(smem_b0_addr + load_stage * 49152, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coord, k_chunk0, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        tma_3d_gmem2smem_cta2(smem_b0_addr + load_stage * 49152 + 8192, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coord, k_chunk0 + 1, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        tma_3d_gmem2smem_cta2(smem_b1_addr + load_stage * 49152, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coord, k_chunk0 + 4, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        tma_3d_gmem2smem_cta2(smem_b1_addr + load_stage * 49152 + 8192, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coord, k_chunk0 + 5, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(49152)) : "memory");
                        load_stage += 1;
                        if (load_stage == 4) { load_stage = 0; _phase_mma_done ^= 1; }
                    }
                    if (wave_mode > 0) {
                        unsigned int _ws_old = atomicAdd(&wave_sync[0], 1);
                    }
                }
                if (tail_splits > 1) {
                    unsigned int num_tail_tl = total_tiles - tail_base;
                    unsigned int units_tl = num_tail_tl * (unsigned int)tail_splits;
                    #pragma unroll 1
                    for (unsigned int u_tl = cluster_u; u_tl < units_tl; u_tl += num_clusters_u) {
                        unsigned int s_u_tl = u_tl / num_tail_tl;
                        unsigned int j_u_tl = u_tl - s_u_tl * num_tail_tl;
                        unsigned int tt = tail_base + j_u_tl;
                        unsigned int e_ut = tt / tiles_per_group;
                        unsigned int remt = tt - e_ut * tiles_per_group;
                        unsigned int n_blockt = 0;
                        unsigned int k_blockt = 0;
                        unsigned int rr_n_blockt = (unsigned int)raster_rows;
                        unsigned int nc_n_blockt = remt / grid_k_u;
                        unsigned int kr_n_blockt = remt / grid_n_u;
                        n_blockt = nc_n_blockt * (1 - rr_n_blockt) + (remt - kr_n_blockt * grid_n_u) * rr_n_blockt;
                        k_blockt = (remt - nc_n_blockt * grid_k_u) * (1 - rr_n_blockt) + kr_n_blockt * rr_n_blockt;
                        int e_it = (int)e_ut;
                        int end_et = offs[e_it];
                        int prev_it = e_it - 1;
                        if (prev_it < 0) {
                            prev_it = 0;
                        }
                        int start_et = offs[prev_it];
                        if (e_it == 0) {
                            start_et = m_begin_l;
                        }
                        int k_iterst = (end_et - start_et + (BLOCK_K - 1)) / BLOCK_K;
                        int k_iters_efft = k_iterst;
                        int m_baset = start_et;
                        if (k_iterst == 0) {
                            k_iters_efft = 1;
                            m_baset = sum_m;
                        }
                        int s_i_tl = (int)s_u_tl;
                        int lo_tl = s_i_tl * k_iters_efft / tail_splits;
                        int hi_tl = (s_i_tl + 1) * k_iters_efft / tail_splits;
                        int n_steps_tl = hi_tl - lo_tl;
                        if (n_steps_tl > 0) {
                            if (k_iterst > 0) {
                                if (e_it != slot_group) {
                                    map_slot += 1;
                                    if (map_slot == 9) { map_slot = 0; }
                                    asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(((map_slot + 1 < 9) ? map_slot + 1 : (unsigned int)0) * 256)))));
                                    asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(((map_slot + 1 < 9) ? map_slot + 1 : (unsigned int)0) * 256) + 128))));
                                    asm volatile("tensormap.replace.tile.global_dim.global.b1024.b32 [%0], 1, %1;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)))), "r"((uint32_t)(end_et)) : "memory");
                                    asm volatile("tensormap.replace.tile.global_dim.global.b1024.b32 [%0], 1, %1;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128))), "r"((uint32_t)(end_et)) : "memory");
                                    asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
                                    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)))) : "memory");
                                    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128))) : "memory");
                                    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)))) : "memory");
                                    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128))) : "memory");
                                    slot_group = e_it;
                                }
                            }
                            int n_chunk0t = (int)n_blockt * (BLOCK_N / 64) + cta_rank * 2;
                            int k_chunk0t = (int)k_blockt * (TILE_K / 64) + cta_rank * 2;
                            #pragma unroll 1
                            for (int iter_mt = 0; iter_mt < n_steps_tl; iter_mt++) {
                                int m_coordt = m_baset + (lo_tl + iter_mt) * BLOCK_K;
                                mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
                                tma_3d_gmem2smem_cta2(smem_a_addr + load_stage * 49152, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)), 0, m_coordt, n_chunk0t, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_a_addr + load_stage * 49152 + 8192, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)), 0, m_coordt, n_chunk0t + 1, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_b0_addr + load_stage * 49152, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coordt, k_chunk0t, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_b0_addr + load_stage * 49152 + 8192, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coordt, k_chunk0t + 1, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_b1_addr + load_stage * 49152, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coordt, k_chunk0t + 4, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_b1_addr + load_stage * 49152 + 8192, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coordt, k_chunk0t + 5, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                asm volatile(
                                    "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                    :: "r"((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(49152)) : "memory");
                                load_stage += 1;
                                if (load_stage == 4) { load_stage = 0; _phase_mma_done ^= 1; }
                            }
                        }
                    }
                }
                #pragma unroll
                for (int _ = 0; _ < 4; _++) {
                    mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
                    load_stage += 1;
                    if (load_stage == 4) { load_stage = 0; _phase_mma_done ^= 1; }
                }
                if (wave_mode > 0) {
                    __threadfence();
                    unsigned int ws_retired = atomicAdd(&wave_sync[1], 1);
                    if (ws_retired == (unsigned int)num_bids - 1) {
                        __threadfence();
                        wave_sync[0] = 0;
                        wave_sync[1] = 0;
                    }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            unsigned int mma_tma_stage = 0;
            unsigned int grid_n_m = (unsigned int)(N / BLOCK_N);
            unsigned int grid_k_m = (unsigned int)(K / TILE_K);
            unsigned int tiles_per_group_m = grid_n_m * grid_k_m;
            unsigned int total_tiles_m = (unsigned int)num_groups * tiles_per_group_m;
            unsigned int num_clusters_m = (unsigned int)num_clusters;
            unsigned int cluster_m = (unsigned int)cluster_id;
            unsigned int _phase_epi_free0 = 1;
            unsigned int _phase_tma_full = 0;
            if (cta_rank == 0) {
                int m_begin_r_1 = m_begin[0];
                int m_begin_m = m_begin_r_1;
                unsigned int reg_end_m = total_tiles_m;
                unsigned int tail_base_m = total_tiles_m / num_clusters_m * num_clusters_m;
                unsigned int full_waves_m = tail_base_m / num_clusters_m;
                if (tail_splits > 1) {
                    reg_end_m = tail_base_m;
                }
                #pragma unroll 1
                for (unsigned int t_m = cluster_m; t_m < reg_end_m; t_m += num_clusters_m) {
                    unsigned int w_m = t_m / num_clusters_m;
                    unsigned int p_m = t_m - w_m * num_clusters_m;
                    if (w_m % 2 == 1) {
                        if (w_m < full_waves_m) {
                            p_m = num_clusters_m - 1 - p_m;
                        }
                    }
                    unsigned int ts_m = w_m * num_clusters_m + p_m;
                    unsigned int e_um = ts_m / tiles_per_group_m;
                    int e_im = (int)e_um;
                    int end_m = offs[e_im];
                    int prev_m = e_im - 1;
                    if (prev_m < 0) {
                        prev_m = 0;
                    }
                    int start_m = offs[prev_m];
                    if (e_im == 0) {
                        start_m = m_begin_m;
                    }
                    int k_iters_m = (end_m - start_m + (BLOCK_K - 1)) / BLOCK_K;
                    if (k_iters_m == 0) {
                        k_iters_m = 1;
                    }
                    mbarrier_wait(epi_free0_addr, _phase_epi_free0);
                    if (0 < k_iters_m) {
                        mbarrier_wait(tma_full_addr + (mma_tma_stage) * 8, _phase_tma_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_0 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_1 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_0), "r"(_smem_desc_lo_1), "r"(tmem_accum), "r"(0) : "memory");
                    }
                    if (1 < k_iters_m) {
                        mbarrier_wait(tma_full_addr + (((mma_tma_stage + 1 < 4) ? mma_tma_stage + 1 : (unsigned int)0)) * 8, ((mma_tma_stage + 1 < 4) ? _phase_tma_full : _phase_tma_full ^ 1));
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_2 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 1 < 4) ? mma_tma_stage + 1 : (unsigned int)0)) * 3072;
                        int _smem_desc_lo_3 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 1 < 4) ? mma_tma_stage + 1 : (unsigned int)0)) * 3072;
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
                    :: "r"(_smem_desc_lo_2), "r"(_smem_desc_lo_3), "r"(tmem_accum), "r"(1) : "memory");
                    }
                    if (2 < k_iters_m) {
                        mbarrier_wait(tma_full_addr + (((mma_tma_stage + 2 >= 4) ? mma_tma_stage + 2 - 4 : mma_tma_stage + 2)) * 8, _phase_tma_full ^ (unsigned int)(mma_tma_stage + 2 >= 4));
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_4 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 2 >= 4) ? mma_tma_stage + 2 - 4 : mma_tma_stage + 2)) * 3072;
                        int _smem_desc_lo_5 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 2 >= 4) ? mma_tma_stage + 2 - 4 : mma_tma_stage + 2)) * 3072;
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
                    :: "r"(_smem_desc_lo_4), "r"(_smem_desc_lo_5), "r"(tmem_accum), "r"(1) : "memory");
                    }
                    if (3 < k_iters_m) {
                        mbarrier_wait(tma_full_addr + (((mma_tma_stage + 3 >= 4) ? mma_tma_stage + 3 - 4 : mma_tma_stage + 3)) * 8, _phase_tma_full ^ (unsigned int)(mma_tma_stage + 3 >= 4));
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_6 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 3 >= 4) ? mma_tma_stage + 3 - 4 : mma_tma_stage + 3)) * 3072;
                        int _smem_desc_lo_7 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 3 >= 4) ? mma_tma_stage + 3 - 4 : mma_tma_stage + 3)) * 3072;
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
                    :: "r"(_smem_desc_lo_6), "r"(_smem_desc_lo_7), "r"(tmem_accum), "r"(1) : "memory");
                    }
                    mbarrier_wait(epilogue_done_addr, _phase_epi_free0);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    if (0 < k_iters_m) {
                        int _smem_desc_lo_8 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_9 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_8), "r"(_smem_desc_lo_9), "r"((tmem_accum + (256))), "r"(0) : "memory");
                        elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                        mma_tma_stage += 1;
                        if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                    }
                    if (1 < k_iters_m) {
                        int _smem_desc_lo_10 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_11 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_10), "r"(_smem_desc_lo_11), "r"((tmem_accum + (256))), "r"(1) : "memory");
                        elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                        mma_tma_stage += 1;
                        if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                    }
                    if (2 < k_iters_m) {
                        int _smem_desc_lo_12 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_13 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_12), "r"(_smem_desc_lo_13), "r"((tmem_accum + (256))), "r"(1) : "memory");
                        elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                        mma_tma_stage += 1;
                        if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                    }
                    if (3 < k_iters_m) {
                        int _smem_desc_lo_14 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_15 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_14), "r"(_smem_desc_lo_15), "r"((tmem_accum + (256))), "r"(1) : "memory");
                        elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                        mma_tma_stage += 1;
                        if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                    }
                    #pragma unroll 1
                    for (int iter_k_m = 4; iter_k_m < k_iters_m; iter_k_m++) {
                        mbarrier_wait(tma_full_addr + (mma_tma_stage) * 8, _phase_tma_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_16 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_17 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    "@leader tcgen05.mma.cta_group::2.kind::f16.collector::a::fill [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_16), "r"(_smem_desc_lo_17), "r"(tmem_accum), "r"(1) : "memory");
                        int _smem_desc_lo_18 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_19 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    "@leader tcgen05.mma.cta_group::2.kind::f16.collector::a::lastuse [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_18), "r"(_smem_desc_lo_19), "r"((tmem_accum + (256))), "r"(1) : "memory");
                        int _smem_desc_lo_20 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_21 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    "add.u32 alo, %0, 128;\n\t"
                    "add.u32 blo, %1, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16.collector::a::fill [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_20), "r"(_smem_desc_lo_21), "r"(tmem_accum), "r"(1) : "memory");
                        int _smem_desc_lo_22 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_23 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    "add.u32 alo, %0, 128;\n\t"
                    "add.u32 blo, %1, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16.collector::a::lastuse [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_22), "r"(_smem_desc_lo_23), "r"((tmem_accum + (256))), "r"(1) : "memory");
                        int _smem_desc_lo_24 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_25 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    "add.u32 alo, %0, 256;\n\t"
                    "add.u32 blo, %1, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16.collector::a::fill [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_24), "r"(_smem_desc_lo_25), "r"(tmem_accum), "r"(1) : "memory");
                        int _smem_desc_lo_26 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_27 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    "add.u32 alo, %0, 256;\n\t"
                    "add.u32 blo, %1, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16.collector::a::lastuse [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_26), "r"(_smem_desc_lo_27), "r"((tmem_accum + (256))), "r"(1) : "memory");
                        int _smem_desc_lo_28 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_29 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    "add.u32 alo, %0, 384;\n\t"
                    "add.u32 blo, %1, 384;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16.collector::a::fill [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_28), "r"(_smem_desc_lo_29), "r"(tmem_accum), "r"(1) : "memory");
                        int _smem_desc_lo_30 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                        int _smem_desc_lo_31 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    "add.u32 alo, %0, 384;\n\t"
                    "add.u32 blo, %1, 384;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16.collector::a::lastuse [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_30), "r"(_smem_desc_lo_31), "r"((tmem_accum + (256))), "r"(1) : "memory");
                        elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                        mma_tma_stage += 1;
                        if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                    }
                    elect_commit_cg2_multicast(mainloop_done_addr, (uint16_t)(3));
                    _phase_epi_free0 ^= 1;
                }
                if (tail_splits > 1) {
                    unsigned int num_tail_tm = total_tiles_m - tail_base_m;
                    unsigned int units_tm = num_tail_tm * (unsigned int)tail_splits;
                    #pragma unroll 1
                    for (unsigned int u_tm = cluster_m; u_tm < units_tm; u_tm += num_clusters_m) {
                        unsigned int s_u_tm = u_tm / num_tail_tm;
                        unsigned int j_u_tm = u_tm - s_u_tm * num_tail_tm;
                        unsigned int tt_m = tail_base_m + j_u_tm;
                        unsigned int e_umt = tt_m / tiles_per_group_m;
                        int e_imt = (int)e_umt;
                        int end_mt = offs[e_imt];
                        int prev_mt = e_imt - 1;
                        if (prev_mt < 0) {
                            prev_mt = 0;
                        }
                        int start_mt = offs[prev_mt];
                        if (e_imt == 0) {
                            start_mt = m_begin_m;
                        }
                        int k_iters_mt = (end_mt - start_mt + (BLOCK_K - 1)) / BLOCK_K;
                        if (k_iters_mt == 0) {
                            k_iters_mt = 1;
                        }
                        int s_i_tm = (int)s_u_tm;
                        int lo_tm = s_i_tm * k_iters_mt / tail_splits;
                        int hi_tm = (s_i_tm + 1) * k_iters_mt / tail_splits;
                        int n_steps_tm = hi_tm - lo_tm;
                        if (n_steps_tm > 0) {
                            mbarrier_wait(epi_free0_addr, _phase_epi_free0);
                            if (0 < n_steps_tm) {
                                mbarrier_wait(tma_full_addr + (mma_tma_stage) * 8, _phase_tma_full);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int _smem_desc_lo_32 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                int _smem_desc_lo_33 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_32), "r"(_smem_desc_lo_33), "r"(tmem_accum), "r"(0) : "memory");
                            }
                            if (1 < n_steps_tm) {
                                mbarrier_wait(tma_full_addr + (((mma_tma_stage + 1 < 4) ? mma_tma_stage + 1 : (unsigned int)0)) * 8, ((mma_tma_stage + 1 < 4) ? _phase_tma_full : _phase_tma_full ^ 1));
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int _smem_desc_lo_34 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 1 < 4) ? mma_tma_stage + 1 : (unsigned int)0)) * 3072;
                                int _smem_desc_lo_35 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 1 < 4) ? mma_tma_stage + 1 : (unsigned int)0)) * 3072;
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
                    :: "r"(_smem_desc_lo_34), "r"(_smem_desc_lo_35), "r"(tmem_accum), "r"(1) : "memory");
                            }
                            if (2 < n_steps_tm) {
                                mbarrier_wait(tma_full_addr + (((mma_tma_stage + 2 >= 4) ? mma_tma_stage + 2 - 4 : mma_tma_stage + 2)) * 8, _phase_tma_full ^ (unsigned int)(mma_tma_stage + 2 >= 4));
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int _smem_desc_lo_36 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 2 >= 4) ? mma_tma_stage + 2 - 4 : mma_tma_stage + 2)) * 3072;
                                int _smem_desc_lo_37 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 2 >= 4) ? mma_tma_stage + 2 - 4 : mma_tma_stage + 2)) * 3072;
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
                    :: "r"(_smem_desc_lo_36), "r"(_smem_desc_lo_37), "r"(tmem_accum), "r"(1) : "memory");
                            }
                            if (3 < n_steps_tm) {
                                mbarrier_wait(tma_full_addr + (((mma_tma_stage + 3 >= 4) ? mma_tma_stage + 3 - 4 : mma_tma_stage + 3)) * 8, _phase_tma_full ^ (unsigned int)(mma_tma_stage + 3 >= 4));
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int _smem_desc_lo_38 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 3 >= 4) ? mma_tma_stage + 3 - 4 : mma_tma_stage + 3)) * 3072;
                                int _smem_desc_lo_39 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 3 >= 4) ? mma_tma_stage + 3 - 4 : mma_tma_stage + 3)) * 3072;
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
                    :: "r"(_smem_desc_lo_38), "r"(_smem_desc_lo_39), "r"(tmem_accum), "r"(1) : "memory");
                            }
                            mbarrier_wait(epilogue_done_addr, _phase_epi_free0);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            if (0 < n_steps_tm) {
                                int _smem_desc_lo_40 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                int _smem_desc_lo_41 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_40), "r"(_smem_desc_lo_41), "r"((tmem_accum + (256))), "r"(0) : "memory");
                                elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                                mma_tma_stage += 1;
                                if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                            }
                            if (1 < n_steps_tm) {
                                int _smem_desc_lo_42 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                int _smem_desc_lo_43 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_42), "r"(_smem_desc_lo_43), "r"((tmem_accum + (256))), "r"(1) : "memory");
                                elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                                mma_tma_stage += 1;
                                if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                            }
                            if (2 < n_steps_tm) {
                                int _smem_desc_lo_44 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                int _smem_desc_lo_45 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_44), "r"(_smem_desc_lo_45), "r"((tmem_accum + (256))), "r"(1) : "memory");
                                elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                                mma_tma_stage += 1;
                                if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                            }
                            if (3 < n_steps_tm) {
                                int _smem_desc_lo_46 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                int _smem_desc_lo_47 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_46), "r"(_smem_desc_lo_47), "r"((tmem_accum + (256))), "r"(1) : "memory");
                                elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                                mma_tma_stage += 1;
                                if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                            }
                            #pragma unroll 1
                            for (int iter_k_mt = 4; iter_k_mt < n_steps_tm; iter_k_mt++) {
                                mbarrier_wait(tma_full_addr + (mma_tma_stage) * 8, _phase_tma_full);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int _mma_a_lo_0 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                int _mma_b_lo_0 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_mma_a_lo_0), "r"(_mma_b_lo_0), "r"(tmem_accum), "r"(1) : "memory");
                                int _mma_a_lo_1 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                int _mma_b_lo_1 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_mma_a_lo_1), "r"(_mma_b_lo_1), "r"((tmem_accum + (256))), "r"(1) : "memory");
                                elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                                mma_tma_stage += 1;
                                if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                            }
                            elect_commit_cg2_multicast(mainloop_done_addr, (uint16_t)(3));
                            _phase_epi_free0 ^= 1;
                        }
                    }
                }
            }
        }
    }
    // ---- Role: epilogue ----
    if (warp >= 2 && warp <= 9) {
        { // epilogue_main
            const int epi_warp = warp % 4;
            const int epi_tid = epi_warp * 32 + lane;
            const int epi_half = (warp - 2) / 4;
            unsigned int grid_n_e = (unsigned int)(N / BLOCK_N);
            unsigned int grid_k_e = (unsigned int)(K / TILE_K);
            unsigned int tiles_per_group_e = grid_n_e * grid_k_e;
            unsigned int total_tiles_e = (unsigned int)num_groups * tiles_per_group_e;
            unsigned int num_clusters_e = (unsigned int)num_clusters;
            unsigned int cluster_e = (unsigned int)cluster_id;
            unsigned int reg_end_e = total_tiles_e;
            unsigned int tail_base_e = total_tiles_e / num_clusters_e * num_clusters_e;
            unsigned int full_waves_e = tail_base_e / num_clusters_e;
            if (tail_splits > 1) {
                reg_end_e = tail_base_e;
            }
            int m_begin_r_2 = m_begin[0];
            int m_begin_e = m_begin_r_2;
            unsigned int _phase_mainloop_done = 0;
            #pragma unroll 1
            for (unsigned int t_e = cluster_e; t_e < reg_end_e; t_e += num_clusters_e) {
                unsigned int w_e = t_e / num_clusters_e;
                unsigned int p_e = t_e - w_e * num_clusters_e;
                if (w_e % 2 == 1) {
                    if (w_e < full_waves_e) {
                        p_e = num_clusters_e - 1 - p_e;
                    }
                }
                unsigned int ts_e = w_e * num_clusters_e + p_e;
                unsigned int e_ue = ts_e / tiles_per_group_e;
                unsigned int rem_e = ts_e - e_ue * tiles_per_group_e;
                unsigned int n_block_e = 0;
                unsigned int k_block_e = 0;
                unsigned int rr_n_block_e = (unsigned int)raster_rows;
                unsigned int nc_n_block_e = rem_e / grid_k_e;
                unsigned int kr_n_block_e = rem_e / grid_n_e;
                n_block_e = nc_n_block_e * (1 - rr_n_block_e) + (rem_e - kr_n_block_e * grid_n_e) * rr_n_block_e;
                k_block_e = (rem_e - nc_n_block_e * grid_k_e) * (1 - rr_n_block_e) + kr_n_block_e * rr_n_block_e;
                int row_n = (int)n_block_e * BLOCK_N + cta_rank * BLOCK_M + epi_tid;
                int col0 = (int)k_block_e * TILE_K;
                mbarrier_wait(mainloop_done_addr, _phase_mainloop_done);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) float _er_f[128];
                int er_rowf = taddr + (unsigned int)(cta_rank * 128 + epi_warp * 32 << 16) + (unsigned int)(epi_half * 128);
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_f[0]), "=f"(_er_f[1]), "=f"(_er_f[2]), "=f"(_er_f[3]), "=f"(_er_f[4]), "=f"(_er_f[5]), "=f"(_er_f[6]), "=f"(_er_f[7]), "=f"(_er_f[8]), "=f"(_er_f[9]), "=f"(_er_f[10]), "=f"(_er_f[11]), "=f"(_er_f[12]), "=f"(_er_f[13]), "=f"(_er_f[14]), "=f"(_er_f[15]), "=f"(_er_f[16]), "=f"(_er_f[17]), "=f"(_er_f[18]), "=f"(_er_f[19]), "=f"(_er_f[20]), "=f"(_er_f[21]), "=f"(_er_f[22]), "=f"(_er_f[23]), "=f"(_er_f[24]), "=f"(_er_f[25]), "=f"(_er_f[26]), "=f"(_er_f[27]), "=f"(_er_f[28]), "=f"(_er_f[29]), "=f"(_er_f[30]), "=f"(_er_f[31])
                    : "r"(er_rowf));
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_f[32]), "=f"(_er_f[33]), "=f"(_er_f[34]), "=f"(_er_f[35]), "=f"(_er_f[36]), "=f"(_er_f[37]), "=f"(_er_f[38]), "=f"(_er_f[39]), "=f"(_er_f[40]), "=f"(_er_f[41]), "=f"(_er_f[42]), "=f"(_er_f[43]), "=f"(_er_f[44]), "=f"(_er_f[45]), "=f"(_er_f[46]), "=f"(_er_f[47]), "=f"(_er_f[48]), "=f"(_er_f[49]), "=f"(_er_f[50]), "=f"(_er_f[51]), "=f"(_er_f[52]), "=f"(_er_f[53]), "=f"(_er_f[54]), "=f"(_er_f[55]), "=f"(_er_f[56]), "=f"(_er_f[57]), "=f"(_er_f[58]), "=f"(_er_f[59]), "=f"(_er_f[60]), "=f"(_er_f[61]), "=f"(_er_f[62]), "=f"(_er_f[63])
                    : "r"(er_rowf + 32));
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_f[64]), "=f"(_er_f[65]), "=f"(_er_f[66]), "=f"(_er_f[67]), "=f"(_er_f[68]), "=f"(_er_f[69]), "=f"(_er_f[70]), "=f"(_er_f[71]), "=f"(_er_f[72]), "=f"(_er_f[73]), "=f"(_er_f[74]), "=f"(_er_f[75]), "=f"(_er_f[76]), "=f"(_er_f[77]), "=f"(_er_f[78]), "=f"(_er_f[79]), "=f"(_er_f[80]), "=f"(_er_f[81]), "=f"(_er_f[82]), "=f"(_er_f[83]), "=f"(_er_f[84]), "=f"(_er_f[85]), "=f"(_er_f[86]), "=f"(_er_f[87]), "=f"(_er_f[88]), "=f"(_er_f[89]), "=f"(_er_f[90]), "=f"(_er_f[91]), "=f"(_er_f[92]), "=f"(_er_f[93]), "=f"(_er_f[94]), "=f"(_er_f[95])
                    : "r"(er_rowf + 64));
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_f[96]), "=f"(_er_f[97]), "=f"(_er_f[98]), "=f"(_er_f[99]), "=f"(_er_f[100]), "=f"(_er_f[101]), "=f"(_er_f[102]), "=f"(_er_f[103]), "=f"(_er_f[104]), "=f"(_er_f[105]), "=f"(_er_f[106]), "=f"(_er_f[107]), "=f"(_er_f[108]), "=f"(_er_f[109]), "=f"(_er_f[110]), "=f"(_er_f[111]), "=f"(_er_f[112]), "=f"(_er_f[113]), "=f"(_er_f[114]), "=f"(_er_f[115]), "=f"(_er_f[116]), "=f"(_er_f[117]), "=f"(_er_f[118]), "=f"(_er_f[119]), "=f"(_er_f[120]), "=f"(_er_f[121]), "=f"(_er_f[122]), "=f"(_er_f[123]), "=f"(_er_f[124]), "=f"(_er_f[125]), "=f"(_er_f[126]), "=f"(_er_f[127])
                    : "r"(er_rowf + 96));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                if (elect_sync()) {
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                        :: "r"((epi_free0_addr) & 0xFEFFFFFF) : "memory");
                }
                int et_row = row_n - lane;
                int et_col = col0 + epi_half * 128;
                int et_e = (int)e_ue;
                unsigned int et_slot = er_stage_addr + (unsigned int)((warp - 2) * 4096);
                if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
                __syncwarp();
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(0 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[0])), "r"(__float_as_uint(_er_f[1])), "r"(__float_as_uint(_er_f[2])), "r"(__float_as_uint(_er_f[3])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(1 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[4])), "r"(__float_as_uint(_er_f[5])), "r"(__float_as_uint(_er_f[6])), "r"(__float_as_uint(_er_f[7])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(2 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[8])), "r"(__float_as_uint(_er_f[9])), "r"(__float_as_uint(_er_f[10])), "r"(__float_as_uint(_er_f[11])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(3 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[12])), "r"(__float_as_uint(_er_f[13])), "r"(__float_as_uint(_er_f[14])), "r"(__float_as_uint(_er_f[15])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(4 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[16])), "r"(__float_as_uint(_er_f[17])), "r"(__float_as_uint(_er_f[18])), "r"(__float_as_uint(_er_f[19])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(5 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[20])), "r"(__float_as_uint(_er_f[21])), "r"(__float_as_uint(_er_f[22])), "r"(__float_as_uint(_er_f[23])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(6 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[24])), "r"(__float_as_uint(_er_f[25])), "r"(__float_as_uint(_er_f[26])), "r"(__float_as_uint(_er_f[27])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(7 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[28])), "r"(__float_as_uint(_er_f[29])), "r"(__float_as_uint(_er_f[30])), "r"(__float_as_uint(_er_f[31])) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    tma_store_3d((&cmap), et_col, et_row, et_e, et_slot);
                    asm volatile("cp.async.bulk.commit_group;");
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_f[0]), "=f"(_er_f[1]), "=f"(_er_f[2]), "=f"(_er_f[3]), "=f"(_er_f[4]), "=f"(_er_f[5]), "=f"(_er_f[6]), "=f"(_er_f[7]), "=f"(_er_f[8]), "=f"(_er_f[9]), "=f"(_er_f[10]), "=f"(_er_f[11]), "=f"(_er_f[12]), "=f"(_er_f[13]), "=f"(_er_f[14]), "=f"(_er_f[15]), "=f"(_er_f[16]), "=f"(_er_f[17]), "=f"(_er_f[18]), "=f"(_er_f[19]), "=f"(_er_f[20]), "=f"(_er_f[21]), "=f"(_er_f[22]), "=f"(_er_f[23]), "=f"(_er_f[24]), "=f"(_er_f[25]), "=f"(_er_f[26]), "=f"(_er_f[27]), "=f"(_er_f[28]), "=f"(_er_f[29]), "=f"(_er_f[30]), "=f"(_er_f[31])
                    : "r"(er_rowf + 256));
                if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
                __syncwarp();
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(0 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[32])), "r"(__float_as_uint(_er_f[33])), "r"(__float_as_uint(_er_f[34])), "r"(__float_as_uint(_er_f[35])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(1 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[36])), "r"(__float_as_uint(_er_f[37])), "r"(__float_as_uint(_er_f[38])), "r"(__float_as_uint(_er_f[39])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(2 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[40])), "r"(__float_as_uint(_er_f[41])), "r"(__float_as_uint(_er_f[42])), "r"(__float_as_uint(_er_f[43])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(3 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[44])), "r"(__float_as_uint(_er_f[45])), "r"(__float_as_uint(_er_f[46])), "r"(__float_as_uint(_er_f[47])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(4 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[48])), "r"(__float_as_uint(_er_f[49])), "r"(__float_as_uint(_er_f[50])), "r"(__float_as_uint(_er_f[51])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(5 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[52])), "r"(__float_as_uint(_er_f[53])), "r"(__float_as_uint(_er_f[54])), "r"(__float_as_uint(_er_f[55])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(6 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[56])), "r"(__float_as_uint(_er_f[57])), "r"(__float_as_uint(_er_f[58])), "r"(__float_as_uint(_er_f[59])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(7 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[60])), "r"(__float_as_uint(_er_f[61])), "r"(__float_as_uint(_er_f[62])), "r"(__float_as_uint(_er_f[63])) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    tma_store_3d((&cmap), et_col + 32, et_row, et_e, et_slot);
                    asm volatile("cp.async.bulk.commit_group;");
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_f[32]), "=f"(_er_f[33]), "=f"(_er_f[34]), "=f"(_er_f[35]), "=f"(_er_f[36]), "=f"(_er_f[37]), "=f"(_er_f[38]), "=f"(_er_f[39]), "=f"(_er_f[40]), "=f"(_er_f[41]), "=f"(_er_f[42]), "=f"(_er_f[43]), "=f"(_er_f[44]), "=f"(_er_f[45]), "=f"(_er_f[46]), "=f"(_er_f[47]), "=f"(_er_f[48]), "=f"(_er_f[49]), "=f"(_er_f[50]), "=f"(_er_f[51]), "=f"(_er_f[52]), "=f"(_er_f[53]), "=f"(_er_f[54]), "=f"(_er_f[55]), "=f"(_er_f[56]), "=f"(_er_f[57]), "=f"(_er_f[58]), "=f"(_er_f[59]), "=f"(_er_f[60]), "=f"(_er_f[61]), "=f"(_er_f[62]), "=f"(_er_f[63])
                    : "r"(er_rowf + 288));
                if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
                __syncwarp();
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(0 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[64])), "r"(__float_as_uint(_er_f[65])), "r"(__float_as_uint(_er_f[66])), "r"(__float_as_uint(_er_f[67])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(1 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[68])), "r"(__float_as_uint(_er_f[69])), "r"(__float_as_uint(_er_f[70])), "r"(__float_as_uint(_er_f[71])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(2 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[72])), "r"(__float_as_uint(_er_f[73])), "r"(__float_as_uint(_er_f[74])), "r"(__float_as_uint(_er_f[75])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(3 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[76])), "r"(__float_as_uint(_er_f[77])), "r"(__float_as_uint(_er_f[78])), "r"(__float_as_uint(_er_f[79])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(4 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[80])), "r"(__float_as_uint(_er_f[81])), "r"(__float_as_uint(_er_f[82])), "r"(__float_as_uint(_er_f[83])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(5 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[84])), "r"(__float_as_uint(_er_f[85])), "r"(__float_as_uint(_er_f[86])), "r"(__float_as_uint(_er_f[87])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(6 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[88])), "r"(__float_as_uint(_er_f[89])), "r"(__float_as_uint(_er_f[90])), "r"(__float_as_uint(_er_f[91])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(7 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[92])), "r"(__float_as_uint(_er_f[93])), "r"(__float_as_uint(_er_f[94])), "r"(__float_as_uint(_er_f[95])) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    tma_store_3d((&cmap), et_col + 64, et_row, et_e, et_slot);
                    asm volatile("cp.async.bulk.commit_group;");
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_f[64]), "=f"(_er_f[65]), "=f"(_er_f[66]), "=f"(_er_f[67]), "=f"(_er_f[68]), "=f"(_er_f[69]), "=f"(_er_f[70]), "=f"(_er_f[71]), "=f"(_er_f[72]), "=f"(_er_f[73]), "=f"(_er_f[74]), "=f"(_er_f[75]), "=f"(_er_f[76]), "=f"(_er_f[77]), "=f"(_er_f[78]), "=f"(_er_f[79]), "=f"(_er_f[80]), "=f"(_er_f[81]), "=f"(_er_f[82]), "=f"(_er_f[83]), "=f"(_er_f[84]), "=f"(_er_f[85]), "=f"(_er_f[86]), "=f"(_er_f[87]), "=f"(_er_f[88]), "=f"(_er_f[89]), "=f"(_er_f[90]), "=f"(_er_f[91]), "=f"(_er_f[92]), "=f"(_er_f[93]), "=f"(_er_f[94]), "=f"(_er_f[95])
                    : "r"(er_rowf + 320));
                if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
                __syncwarp();
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(0 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[96])), "r"(__float_as_uint(_er_f[97])), "r"(__float_as_uint(_er_f[98])), "r"(__float_as_uint(_er_f[99])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(1 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[100])), "r"(__float_as_uint(_er_f[101])), "r"(__float_as_uint(_er_f[102])), "r"(__float_as_uint(_er_f[103])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(2 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[104])), "r"(__float_as_uint(_er_f[105])), "r"(__float_as_uint(_er_f[106])), "r"(__float_as_uint(_er_f[107])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(3 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[108])), "r"(__float_as_uint(_er_f[109])), "r"(__float_as_uint(_er_f[110])), "r"(__float_as_uint(_er_f[111])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(4 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[112])), "r"(__float_as_uint(_er_f[113])), "r"(__float_as_uint(_er_f[114])), "r"(__float_as_uint(_er_f[115])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(5 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[116])), "r"(__float_as_uint(_er_f[117])), "r"(__float_as_uint(_er_f[118])), "r"(__float_as_uint(_er_f[119])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(6 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[120])), "r"(__float_as_uint(_er_f[121])), "r"(__float_as_uint(_er_f[122])), "r"(__float_as_uint(_er_f[123])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(7 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[124])), "r"(__float_as_uint(_er_f[125])), "r"(__float_as_uint(_er_f[126])), "r"(__float_as_uint(_er_f[127])) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    tma_store_3d((&cmap), et_col + 96, et_row, et_e, et_slot);
                    asm volatile("cp.async.bulk.commit_group;");
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_f[96]), "=f"(_er_f[97]), "=f"(_er_f[98]), "=f"(_er_f[99]), "=f"(_er_f[100]), "=f"(_er_f[101]), "=f"(_er_f[102]), "=f"(_er_f[103]), "=f"(_er_f[104]), "=f"(_er_f[105]), "=f"(_er_f[106]), "=f"(_er_f[107]), "=f"(_er_f[108]), "=f"(_er_f[109]), "=f"(_er_f[110]), "=f"(_er_f[111]), "=f"(_er_f[112]), "=f"(_er_f[113]), "=f"(_er_f[114]), "=f"(_er_f[115]), "=f"(_er_f[116]), "=f"(_er_f[117]), "=f"(_er_f[118]), "=f"(_er_f[119]), "=f"(_er_f[120]), "=f"(_er_f[121]), "=f"(_er_f[122]), "=f"(_er_f[123]), "=f"(_er_f[124]), "=f"(_er_f[125]), "=f"(_er_f[126]), "=f"(_er_f[127])
                    : "r"(er_rowf + 352));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                if (elect_sync()) {
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                        :: "r"((epilogue_done_addr) & 0xFEFFFFFF) : "memory");
                }
                _phase_mainloop_done ^= 1;
                if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
                __syncwarp();
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(0 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[0])), "r"(__float_as_uint(_er_f[1])), "r"(__float_as_uint(_er_f[2])), "r"(__float_as_uint(_er_f[3])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(1 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[4])), "r"(__float_as_uint(_er_f[5])), "r"(__float_as_uint(_er_f[6])), "r"(__float_as_uint(_er_f[7])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(2 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[8])), "r"(__float_as_uint(_er_f[9])), "r"(__float_as_uint(_er_f[10])), "r"(__float_as_uint(_er_f[11])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(3 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[12])), "r"(__float_as_uint(_er_f[13])), "r"(__float_as_uint(_er_f[14])), "r"(__float_as_uint(_er_f[15])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(4 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[16])), "r"(__float_as_uint(_er_f[17])), "r"(__float_as_uint(_er_f[18])), "r"(__float_as_uint(_er_f[19])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(5 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[20])), "r"(__float_as_uint(_er_f[21])), "r"(__float_as_uint(_er_f[22])), "r"(__float_as_uint(_er_f[23])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(6 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[24])), "r"(__float_as_uint(_er_f[25])), "r"(__float_as_uint(_er_f[26])), "r"(__float_as_uint(_er_f[27])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(7 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[28])), "r"(__float_as_uint(_er_f[29])), "r"(__float_as_uint(_er_f[30])), "r"(__float_as_uint(_er_f[31])) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    tma_store_3d((&cmap), et_col + 256, et_row, et_e, et_slot);
                    asm volatile("cp.async.bulk.commit_group;");
                }
                if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
                __syncwarp();
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(0 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[32])), "r"(__float_as_uint(_er_f[33])), "r"(__float_as_uint(_er_f[34])), "r"(__float_as_uint(_er_f[35])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(1 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[36])), "r"(__float_as_uint(_er_f[37])), "r"(__float_as_uint(_er_f[38])), "r"(__float_as_uint(_er_f[39])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(2 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[40])), "r"(__float_as_uint(_er_f[41])), "r"(__float_as_uint(_er_f[42])), "r"(__float_as_uint(_er_f[43])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(3 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[44])), "r"(__float_as_uint(_er_f[45])), "r"(__float_as_uint(_er_f[46])), "r"(__float_as_uint(_er_f[47])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(4 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[48])), "r"(__float_as_uint(_er_f[49])), "r"(__float_as_uint(_er_f[50])), "r"(__float_as_uint(_er_f[51])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(5 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[52])), "r"(__float_as_uint(_er_f[53])), "r"(__float_as_uint(_er_f[54])), "r"(__float_as_uint(_er_f[55])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(6 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[56])), "r"(__float_as_uint(_er_f[57])), "r"(__float_as_uint(_er_f[58])), "r"(__float_as_uint(_er_f[59])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(7 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[60])), "r"(__float_as_uint(_er_f[61])), "r"(__float_as_uint(_er_f[62])), "r"(__float_as_uint(_er_f[63])) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    tma_store_3d((&cmap), et_col + 288, et_row, et_e, et_slot);
                    asm volatile("cp.async.bulk.commit_group;");
                }
                if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
                __syncwarp();
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(0 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[64])), "r"(__float_as_uint(_er_f[65])), "r"(__float_as_uint(_er_f[66])), "r"(__float_as_uint(_er_f[67])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(1 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[68])), "r"(__float_as_uint(_er_f[69])), "r"(__float_as_uint(_er_f[70])), "r"(__float_as_uint(_er_f[71])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(2 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[72])), "r"(__float_as_uint(_er_f[73])), "r"(__float_as_uint(_er_f[74])), "r"(__float_as_uint(_er_f[75])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(3 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[76])), "r"(__float_as_uint(_er_f[77])), "r"(__float_as_uint(_er_f[78])), "r"(__float_as_uint(_er_f[79])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(4 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[80])), "r"(__float_as_uint(_er_f[81])), "r"(__float_as_uint(_er_f[82])), "r"(__float_as_uint(_er_f[83])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(5 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[84])), "r"(__float_as_uint(_er_f[85])), "r"(__float_as_uint(_er_f[86])), "r"(__float_as_uint(_er_f[87])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(6 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[88])), "r"(__float_as_uint(_er_f[89])), "r"(__float_as_uint(_er_f[90])), "r"(__float_as_uint(_er_f[91])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(7 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[92])), "r"(__float_as_uint(_er_f[93])), "r"(__float_as_uint(_er_f[94])), "r"(__float_as_uint(_er_f[95])) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    tma_store_3d((&cmap), et_col + 320, et_row, et_e, et_slot);
                    asm volatile("cp.async.bulk.commit_group;");
                }
                if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
                __syncwarp();
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(0 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[96])), "r"(__float_as_uint(_er_f[97])), "r"(__float_as_uint(_er_f[98])), "r"(__float_as_uint(_er_f[99])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(1 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[100])), "r"(__float_as_uint(_er_f[101])), "r"(__float_as_uint(_er_f[102])), "r"(__float_as_uint(_er_f[103])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(2 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[104])), "r"(__float_as_uint(_er_f[105])), "r"(__float_as_uint(_er_f[106])), "r"(__float_as_uint(_er_f[107])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(3 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[108])), "r"(__float_as_uint(_er_f[109])), "r"(__float_as_uint(_er_f[110])), "r"(__float_as_uint(_er_f[111])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(4 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[112])), "r"(__float_as_uint(_er_f[113])), "r"(__float_as_uint(_er_f[114])), "r"(__float_as_uint(_er_f[115])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(5 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[116])), "r"(__float_as_uint(_er_f[117])), "r"(__float_as_uint(_er_f[118])), "r"(__float_as_uint(_er_f[119])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(6 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[120])), "r"(__float_as_uint(_er_f[121])), "r"(__float_as_uint(_er_f[122])), "r"(__float_as_uint(_er_f[123])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(et_slot + (unsigned int)(lane * 128) + ((unsigned int)(7 ^ lane & 7) << 4)), "r"(__float_as_uint(_er_f[124])), "r"(__float_as_uint(_er_f[125])), "r"(__float_as_uint(_er_f[126])), "r"(__float_as_uint(_er_f[127])) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    tma_store_3d((&cmap), et_col + 352, et_row, et_e, et_slot);
                    asm volatile("cp.async.bulk.commit_group;");
                }
            }
            if (tail_splits > 1) {
                unsigned int num_tail_te = total_tiles_e - tail_base_e;
                unsigned int units_te = num_tail_te * (unsigned int)tail_splits;
                #pragma unroll 1
                for (unsigned int u_te = cluster_e; u_te < units_te; u_te += num_clusters_e) {
                    unsigned int s_u_te = u_te / num_tail_te;
                    unsigned int j_u_te = u_te - s_u_te * num_tail_te;
                    unsigned int tt_e = tail_base_e + j_u_te;
                    unsigned int e_uet = tt_e / tiles_per_group_e;
                    unsigned int rem_et = tt_e - e_uet * tiles_per_group_e;
                    unsigned int n_block_et = 0;
                    unsigned int k_block_et = 0;
                    unsigned int rr_n_block_et = (unsigned int)raster_rows;
                    unsigned int nc_n_block_et = rem_et / grid_k_e;
                    unsigned int kr_n_block_et = rem_et / grid_n_e;
                    n_block_et = nc_n_block_et * (1 - rr_n_block_et) + (rem_et - kr_n_block_et * grid_n_e) * rr_n_block_et;
                    k_block_et = (rem_et - nc_n_block_et * grid_k_e) * (1 - rr_n_block_et) + kr_n_block_et * rr_n_block_et;
                    int row_nt = (int)n_block_et * BLOCK_N + cta_rank * BLOCK_M + epi_tid;
                    int col0t = (int)k_block_et * TILE_K;
                    int e_kb_te = (int)e_uet;
                    int end_te = offs[e_kb_te];
                    int prev_te = e_kb_te - 1;
                    if (prev_te < 0) {
                        prev_te = 0;
                    }
                    int start_te = offs[prev_te];
                    if (e_kb_te == 0) {
                        start_te = m_begin_e;
                    }
                    int kb_te = (end_te - start_te + (BLOCK_K - 1)) / BLOCK_K;
                    if (kb_te == 0) {
                        kb_te = 1;
                    }
                    int s_i_te = (int)s_u_te;
                    int lo_te = s_i_te * kb_te / tail_splits;
                    int hi_te = (s_i_te + 1) * kb_te / tail_splits;
                    int n_steps_te = hi_te - lo_te;
                    int whole_te = 0;
                    if (lo_te == 0) {
                        if (hi_te == kb_te) {
                            whole_te = 1;
                        }
                    }
                    int slot_te = (int)j_u_te * tail_splits + s_i_te;
                    if (n_steps_te > 0) {
                        mbarrier_wait(mainloop_done_addr, _phase_mainloop_done);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float _er_tload[16];
                        alignas(8) unsigned int _er_tpack[8];
                        int er_rowt = taddr + (unsigned int)(cta_rank * 128 + epi_warp * 32 << 16);
                        int er_out_t = (int)e_uet * stride_e + row_nt * ldc + col0t;
                        int er_part_t = slot_te * (CLUSTER_M * TILE_K) + (cta_rank * BLOCK_M + epi_tid) * TILE_K;
                        int er_col_a = epi_half * 128;
                        int er_col_b = epi_half * 128 + 256;
                        tmem_ld_x16(&_er_tload[0], er_rowt + er_col_a);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd = lane & 1;
                            float ar_lo_0 = _er_tload[0];
                            float ar_hi_0 = _er_tload[4];
                            float ar_send_0 = ((ar_odd == 0) ? ar_hi_0 : ar_lo_0);
                            float ar_got_0 = __shfl_xor_sync(0xFFFFFFFF, ar_send_0, 1);
                            _er_tload[0] = ((ar_odd == 0) ? ar_lo_0 : ar_got_0);
                            _er_tload[4] = ((ar_odd == 0) ? ar_got_0 : ar_hi_0);
                            float ar_lo_1 = _er_tload[1];
                            float ar_hi_1 = _er_tload[5];
                            float ar_send_1 = ((ar_odd == 0) ? ar_hi_1 : ar_lo_1);
                            float ar_got_1 = __shfl_xor_sync(0xFFFFFFFF, ar_send_1, 1);
                            _er_tload[1] = ((ar_odd == 0) ? ar_lo_1 : ar_got_1);
                            _er_tload[5] = ((ar_odd == 0) ? ar_got_1 : ar_hi_1);
                            float ar_lo_2 = _er_tload[2];
                            float ar_hi_2 = _er_tload[6];
                            float ar_send_2 = ((ar_odd == 0) ? ar_hi_2 : ar_lo_2);
                            float ar_got_2 = __shfl_xor_sync(0xFFFFFFFF, ar_send_2, 1);
                            _er_tload[2] = ((ar_odd == 0) ? ar_lo_2 : ar_got_2);
                            _er_tload[6] = ((ar_odd == 0) ? ar_got_2 : ar_hi_2);
                            float ar_lo_3 = _er_tload[3];
                            float ar_hi_3 = _er_tload[7];
                            float ar_send_3 = ((ar_odd == 0) ? ar_hi_3 : ar_lo_3);
                            float ar_got_3 = __shfl_xor_sync(0xFFFFFFFF, ar_send_3, 1);
                            _er_tload[3] = ((ar_odd == 0) ? ar_lo_3 : ar_got_3);
                            _er_tload[7] = ((ar_odd == 0) ? ar_got_3 : ar_hi_3);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + er_col_a) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + er_col_a + ldc) = _v4;
                            }
                            float ar_lo_4 = _er_tload[8];
                            float ar_hi_4 = _er_tload[12];
                            float ar_send_4 = ((ar_odd == 0) ? ar_hi_4 : ar_lo_4);
                            float ar_got_4 = __shfl_xor_sync(0xFFFFFFFF, ar_send_4, 1);
                            _er_tload[8] = ((ar_odd == 0) ? ar_lo_4 : ar_got_4);
                            _er_tload[12] = ((ar_odd == 0) ? ar_got_4 : ar_hi_4);
                            float ar_lo_5 = _er_tload[9];
                            float ar_hi_5 = _er_tload[13];
                            float ar_send_5 = ((ar_odd == 0) ? ar_hi_5 : ar_lo_5);
                            float ar_got_5 = __shfl_xor_sync(0xFFFFFFFF, ar_send_5, 1);
                            _er_tload[9] = ((ar_odd == 0) ? ar_lo_5 : ar_got_5);
                            _er_tload[13] = ((ar_odd == 0) ? ar_got_5 : ar_hi_5);
                            float ar_lo_6 = _er_tload[10];
                            float ar_hi_6 = _er_tload[14];
                            float ar_send_6 = ((ar_odd == 0) ? ar_hi_6 : ar_lo_6);
                            float ar_got_6 = __shfl_xor_sync(0xFFFFFFFF, ar_send_6, 1);
                            _er_tload[10] = ((ar_odd == 0) ? ar_lo_6 : ar_got_6);
                            _er_tload[14] = ((ar_odd == 0) ? ar_got_6 : ar_hi_6);
                            float ar_lo_7 = _er_tload[11];
                            float ar_hi_7 = _er_tload[15];
                            float ar_send_7 = ((ar_odd == 0) ? ar_hi_7 : ar_lo_7);
                            float ar_got_7 = __shfl_xor_sync(0xFFFFFFFF, ar_send_7, 1);
                            _er_tload[11] = ((ar_odd == 0) ? ar_lo_7 : ar_got_7);
                            _er_tload[15] = ((ar_odd == 0) ? ar_got_7 : ar_hi_7);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + er_col_a + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + er_col_a + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + er_col_a)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + er_col_a + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + er_col_a + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + er_col_a + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_a + 16));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_1 = lane & 1;
                            float ar_lo_8 = _er_tload[0];
                            float ar_hi_8 = _er_tload[4];
                            float ar_send_8 = ((ar_odd_1 == 0) ? ar_hi_8 : ar_lo_8);
                            float ar_got_8 = __shfl_xor_sync(0xFFFFFFFF, ar_send_8, 1);
                            _er_tload[0] = ((ar_odd_1 == 0) ? ar_lo_8 : ar_got_8);
                            _er_tload[4] = ((ar_odd_1 == 0) ? ar_got_8 : ar_hi_8);
                            float ar_lo_9 = _er_tload[1];
                            float ar_hi_9 = _er_tload[5];
                            float ar_send_9 = ((ar_odd_1 == 0) ? ar_hi_9 : ar_lo_9);
                            float ar_got_9 = __shfl_xor_sync(0xFFFFFFFF, ar_send_9, 1);
                            _er_tload[1] = ((ar_odd_1 == 0) ? ar_lo_9 : ar_got_9);
                            _er_tload[5] = ((ar_odd_1 == 0) ? ar_got_9 : ar_hi_9);
                            float ar_lo_10 = _er_tload[2];
                            float ar_hi_10 = _er_tload[6];
                            float ar_send_10 = ((ar_odd_1 == 0) ? ar_hi_10 : ar_lo_10);
                            float ar_got_10 = __shfl_xor_sync(0xFFFFFFFF, ar_send_10, 1);
                            _er_tload[2] = ((ar_odd_1 == 0) ? ar_lo_10 : ar_got_10);
                            _er_tload[6] = ((ar_odd_1 == 0) ? ar_got_10 : ar_hi_10);
                            float ar_lo_11 = _er_tload[3];
                            float ar_hi_11 = _er_tload[7];
                            float ar_send_11 = ((ar_odd_1 == 0) ? ar_hi_11 : ar_lo_11);
                            float ar_got_11 = __shfl_xor_sync(0xFFFFFFFF, ar_send_11, 1);
                            _er_tload[3] = ((ar_odd_1 == 0) ? ar_lo_11 : ar_got_11);
                            _er_tload[7] = ((ar_odd_1 == 0) ? ar_got_11 : ar_hi_11);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 16)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 16) + ldc) = _v4;
                            }
                            float ar_lo_12 = _er_tload[8];
                            float ar_hi_12 = _er_tload[12];
                            float ar_send_12 = ((ar_odd_1 == 0) ? ar_hi_12 : ar_lo_12);
                            float ar_got_12 = __shfl_xor_sync(0xFFFFFFFF, ar_send_12, 1);
                            _er_tload[8] = ((ar_odd_1 == 0) ? ar_lo_12 : ar_got_12);
                            _er_tload[12] = ((ar_odd_1 == 0) ? ar_got_12 : ar_hi_12);
                            float ar_lo_13 = _er_tload[9];
                            float ar_hi_13 = _er_tload[13];
                            float ar_send_13 = ((ar_odd_1 == 0) ? ar_hi_13 : ar_lo_13);
                            float ar_got_13 = __shfl_xor_sync(0xFFFFFFFF, ar_send_13, 1);
                            _er_tload[9] = ((ar_odd_1 == 0) ? ar_lo_13 : ar_got_13);
                            _er_tload[13] = ((ar_odd_1 == 0) ? ar_got_13 : ar_hi_13);
                            float ar_lo_14 = _er_tload[10];
                            float ar_hi_14 = _er_tload[14];
                            float ar_send_14 = ((ar_odd_1 == 0) ? ar_hi_14 : ar_lo_14);
                            float ar_got_14 = __shfl_xor_sync(0xFFFFFFFF, ar_send_14, 1);
                            _er_tload[10] = ((ar_odd_1 == 0) ? ar_lo_14 : ar_got_14);
                            _er_tload[14] = ((ar_odd_1 == 0) ? ar_got_14 : ar_hi_14);
                            float ar_lo_15 = _er_tload[11];
                            float ar_hi_15 = _er_tload[15];
                            float ar_send_15 = ((ar_odd_1 == 0) ? ar_hi_15 : ar_lo_15);
                            float ar_got_15 = __shfl_xor_sync(0xFFFFFFFF, ar_send_15, 1);
                            _er_tload[11] = ((ar_odd_1 == 0) ? ar_lo_15 : ar_got_15);
                            _er_tload[15] = ((ar_odd_1 == 0) ? ar_got_15 : ar_hi_15);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 16) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 16) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 16))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 16) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 16) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 16) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_a + 32));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_2 = lane & 1;
                            float ar_lo_16 = _er_tload[0];
                            float ar_hi_16 = _er_tload[4];
                            float ar_send_16 = ((ar_odd_2 == 0) ? ar_hi_16 : ar_lo_16);
                            float ar_got_16 = __shfl_xor_sync(0xFFFFFFFF, ar_send_16, 1);
                            _er_tload[0] = ((ar_odd_2 == 0) ? ar_lo_16 : ar_got_16);
                            _er_tload[4] = ((ar_odd_2 == 0) ? ar_got_16 : ar_hi_16);
                            float ar_lo_17 = _er_tload[1];
                            float ar_hi_17 = _er_tload[5];
                            float ar_send_17 = ((ar_odd_2 == 0) ? ar_hi_17 : ar_lo_17);
                            float ar_got_17 = __shfl_xor_sync(0xFFFFFFFF, ar_send_17, 1);
                            _er_tload[1] = ((ar_odd_2 == 0) ? ar_lo_17 : ar_got_17);
                            _er_tload[5] = ((ar_odd_2 == 0) ? ar_got_17 : ar_hi_17);
                            float ar_lo_18 = _er_tload[2];
                            float ar_hi_18 = _er_tload[6];
                            float ar_send_18 = ((ar_odd_2 == 0) ? ar_hi_18 : ar_lo_18);
                            float ar_got_18 = __shfl_xor_sync(0xFFFFFFFF, ar_send_18, 1);
                            _er_tload[2] = ((ar_odd_2 == 0) ? ar_lo_18 : ar_got_18);
                            _er_tload[6] = ((ar_odd_2 == 0) ? ar_got_18 : ar_hi_18);
                            float ar_lo_19 = _er_tload[3];
                            float ar_hi_19 = _er_tload[7];
                            float ar_send_19 = ((ar_odd_2 == 0) ? ar_hi_19 : ar_lo_19);
                            float ar_got_19 = __shfl_xor_sync(0xFFFFFFFF, ar_send_19, 1);
                            _er_tload[3] = ((ar_odd_2 == 0) ? ar_lo_19 : ar_got_19);
                            _er_tload[7] = ((ar_odd_2 == 0) ? ar_got_19 : ar_hi_19);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 32)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 32) + ldc) = _v4;
                            }
                            float ar_lo_20 = _er_tload[8];
                            float ar_hi_20 = _er_tload[12];
                            float ar_send_20 = ((ar_odd_2 == 0) ? ar_hi_20 : ar_lo_20);
                            float ar_got_20 = __shfl_xor_sync(0xFFFFFFFF, ar_send_20, 1);
                            _er_tload[8] = ((ar_odd_2 == 0) ? ar_lo_20 : ar_got_20);
                            _er_tload[12] = ((ar_odd_2 == 0) ? ar_got_20 : ar_hi_20);
                            float ar_lo_21 = _er_tload[9];
                            float ar_hi_21 = _er_tload[13];
                            float ar_send_21 = ((ar_odd_2 == 0) ? ar_hi_21 : ar_lo_21);
                            float ar_got_21 = __shfl_xor_sync(0xFFFFFFFF, ar_send_21, 1);
                            _er_tload[9] = ((ar_odd_2 == 0) ? ar_lo_21 : ar_got_21);
                            _er_tload[13] = ((ar_odd_2 == 0) ? ar_got_21 : ar_hi_21);
                            float ar_lo_22 = _er_tload[10];
                            float ar_hi_22 = _er_tload[14];
                            float ar_send_22 = ((ar_odd_2 == 0) ? ar_hi_22 : ar_lo_22);
                            float ar_got_22 = __shfl_xor_sync(0xFFFFFFFF, ar_send_22, 1);
                            _er_tload[10] = ((ar_odd_2 == 0) ? ar_lo_22 : ar_got_22);
                            _er_tload[14] = ((ar_odd_2 == 0) ? ar_got_22 : ar_hi_22);
                            float ar_lo_23 = _er_tload[11];
                            float ar_hi_23 = _er_tload[15];
                            float ar_send_23 = ((ar_odd_2 == 0) ? ar_hi_23 : ar_lo_23);
                            float ar_got_23 = __shfl_xor_sync(0xFFFFFFFF, ar_send_23, 1);
                            _er_tload[11] = ((ar_odd_2 == 0) ? ar_lo_23 : ar_got_23);
                            _er_tload[15] = ((ar_odd_2 == 0) ? ar_got_23 : ar_hi_23);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 32) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 32) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 32))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 32) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 32) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 32) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_a + 48));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_3 = lane & 1;
                            float ar_lo_24 = _er_tload[0];
                            float ar_hi_24 = _er_tload[4];
                            float ar_send_24 = ((ar_odd_3 == 0) ? ar_hi_24 : ar_lo_24);
                            float ar_got_24 = __shfl_xor_sync(0xFFFFFFFF, ar_send_24, 1);
                            _er_tload[0] = ((ar_odd_3 == 0) ? ar_lo_24 : ar_got_24);
                            _er_tload[4] = ((ar_odd_3 == 0) ? ar_got_24 : ar_hi_24);
                            float ar_lo_25 = _er_tload[1];
                            float ar_hi_25 = _er_tload[5];
                            float ar_send_25 = ((ar_odd_3 == 0) ? ar_hi_25 : ar_lo_25);
                            float ar_got_25 = __shfl_xor_sync(0xFFFFFFFF, ar_send_25, 1);
                            _er_tload[1] = ((ar_odd_3 == 0) ? ar_lo_25 : ar_got_25);
                            _er_tload[5] = ((ar_odd_3 == 0) ? ar_got_25 : ar_hi_25);
                            float ar_lo_26 = _er_tload[2];
                            float ar_hi_26 = _er_tload[6];
                            float ar_send_26 = ((ar_odd_3 == 0) ? ar_hi_26 : ar_lo_26);
                            float ar_got_26 = __shfl_xor_sync(0xFFFFFFFF, ar_send_26, 1);
                            _er_tload[2] = ((ar_odd_3 == 0) ? ar_lo_26 : ar_got_26);
                            _er_tload[6] = ((ar_odd_3 == 0) ? ar_got_26 : ar_hi_26);
                            float ar_lo_27 = _er_tload[3];
                            float ar_hi_27 = _er_tload[7];
                            float ar_send_27 = ((ar_odd_3 == 0) ? ar_hi_27 : ar_lo_27);
                            float ar_got_27 = __shfl_xor_sync(0xFFFFFFFF, ar_send_27, 1);
                            _er_tload[3] = ((ar_odd_3 == 0) ? ar_lo_27 : ar_got_27);
                            _er_tload[7] = ((ar_odd_3 == 0) ? ar_got_27 : ar_hi_27);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 48)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 48) + ldc) = _v4;
                            }
                            float ar_lo_28 = _er_tload[8];
                            float ar_hi_28 = _er_tload[12];
                            float ar_send_28 = ((ar_odd_3 == 0) ? ar_hi_28 : ar_lo_28);
                            float ar_got_28 = __shfl_xor_sync(0xFFFFFFFF, ar_send_28, 1);
                            _er_tload[8] = ((ar_odd_3 == 0) ? ar_lo_28 : ar_got_28);
                            _er_tload[12] = ((ar_odd_3 == 0) ? ar_got_28 : ar_hi_28);
                            float ar_lo_29 = _er_tload[9];
                            float ar_hi_29 = _er_tload[13];
                            float ar_send_29 = ((ar_odd_3 == 0) ? ar_hi_29 : ar_lo_29);
                            float ar_got_29 = __shfl_xor_sync(0xFFFFFFFF, ar_send_29, 1);
                            _er_tload[9] = ((ar_odd_3 == 0) ? ar_lo_29 : ar_got_29);
                            _er_tload[13] = ((ar_odd_3 == 0) ? ar_got_29 : ar_hi_29);
                            float ar_lo_30 = _er_tload[10];
                            float ar_hi_30 = _er_tload[14];
                            float ar_send_30 = ((ar_odd_3 == 0) ? ar_hi_30 : ar_lo_30);
                            float ar_got_30 = __shfl_xor_sync(0xFFFFFFFF, ar_send_30, 1);
                            _er_tload[10] = ((ar_odd_3 == 0) ? ar_lo_30 : ar_got_30);
                            _er_tload[14] = ((ar_odd_3 == 0) ? ar_got_30 : ar_hi_30);
                            float ar_lo_31 = _er_tload[11];
                            float ar_hi_31 = _er_tload[15];
                            float ar_send_31 = ((ar_odd_3 == 0) ? ar_hi_31 : ar_lo_31);
                            float ar_got_31 = __shfl_xor_sync(0xFFFFFFFF, ar_send_31, 1);
                            _er_tload[11] = ((ar_odd_3 == 0) ? ar_lo_31 : ar_got_31);
                            _er_tload[15] = ((ar_odd_3 == 0) ? ar_got_31 : ar_hi_31);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 48) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 48) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 48))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 48) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 48) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 48) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_a + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_4 = lane & 1;
                            float ar_lo_32 = _er_tload[0];
                            float ar_hi_32 = _er_tload[4];
                            float ar_send_32 = ((ar_odd_4 == 0) ? ar_hi_32 : ar_lo_32);
                            float ar_got_32 = __shfl_xor_sync(0xFFFFFFFF, ar_send_32, 1);
                            _er_tload[0] = ((ar_odd_4 == 0) ? ar_lo_32 : ar_got_32);
                            _er_tload[4] = ((ar_odd_4 == 0) ? ar_got_32 : ar_hi_32);
                            float ar_lo_33 = _er_tload[1];
                            float ar_hi_33 = _er_tload[5];
                            float ar_send_33 = ((ar_odd_4 == 0) ? ar_hi_33 : ar_lo_33);
                            float ar_got_33 = __shfl_xor_sync(0xFFFFFFFF, ar_send_33, 1);
                            _er_tload[1] = ((ar_odd_4 == 0) ? ar_lo_33 : ar_got_33);
                            _er_tload[5] = ((ar_odd_4 == 0) ? ar_got_33 : ar_hi_33);
                            float ar_lo_34 = _er_tload[2];
                            float ar_hi_34 = _er_tload[6];
                            float ar_send_34 = ((ar_odd_4 == 0) ? ar_hi_34 : ar_lo_34);
                            float ar_got_34 = __shfl_xor_sync(0xFFFFFFFF, ar_send_34, 1);
                            _er_tload[2] = ((ar_odd_4 == 0) ? ar_lo_34 : ar_got_34);
                            _er_tload[6] = ((ar_odd_4 == 0) ? ar_got_34 : ar_hi_34);
                            float ar_lo_35 = _er_tload[3];
                            float ar_hi_35 = _er_tload[7];
                            float ar_send_35 = ((ar_odd_4 == 0) ? ar_hi_35 : ar_lo_35);
                            float ar_got_35 = __shfl_xor_sync(0xFFFFFFFF, ar_send_35, 1);
                            _er_tload[3] = ((ar_odd_4 == 0) ? ar_lo_35 : ar_got_35);
                            _er_tload[7] = ((ar_odd_4 == 0) ? ar_got_35 : ar_hi_35);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 64)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 64) + ldc) = _v4;
                            }
                            float ar_lo_36 = _er_tload[8];
                            float ar_hi_36 = _er_tload[12];
                            float ar_send_36 = ((ar_odd_4 == 0) ? ar_hi_36 : ar_lo_36);
                            float ar_got_36 = __shfl_xor_sync(0xFFFFFFFF, ar_send_36, 1);
                            _er_tload[8] = ((ar_odd_4 == 0) ? ar_lo_36 : ar_got_36);
                            _er_tload[12] = ((ar_odd_4 == 0) ? ar_got_36 : ar_hi_36);
                            float ar_lo_37 = _er_tload[9];
                            float ar_hi_37 = _er_tload[13];
                            float ar_send_37 = ((ar_odd_4 == 0) ? ar_hi_37 : ar_lo_37);
                            float ar_got_37 = __shfl_xor_sync(0xFFFFFFFF, ar_send_37, 1);
                            _er_tload[9] = ((ar_odd_4 == 0) ? ar_lo_37 : ar_got_37);
                            _er_tload[13] = ((ar_odd_4 == 0) ? ar_got_37 : ar_hi_37);
                            float ar_lo_38 = _er_tload[10];
                            float ar_hi_38 = _er_tload[14];
                            float ar_send_38 = ((ar_odd_4 == 0) ? ar_hi_38 : ar_lo_38);
                            float ar_got_38 = __shfl_xor_sync(0xFFFFFFFF, ar_send_38, 1);
                            _er_tload[10] = ((ar_odd_4 == 0) ? ar_lo_38 : ar_got_38);
                            _er_tload[14] = ((ar_odd_4 == 0) ? ar_got_38 : ar_hi_38);
                            float ar_lo_39 = _er_tload[11];
                            float ar_hi_39 = _er_tload[15];
                            float ar_send_39 = ((ar_odd_4 == 0) ? ar_hi_39 : ar_lo_39);
                            float ar_got_39 = __shfl_xor_sync(0xFFFFFFFF, ar_send_39, 1);
                            _er_tload[11] = ((ar_odd_4 == 0) ? ar_lo_39 : ar_got_39);
                            _er_tload[15] = ((ar_odd_4 == 0) ? ar_got_39 : ar_hi_39);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 64) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 64) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 64))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 64) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 64) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 64) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_a + 80));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_5 = lane & 1;
                            float ar_lo_40 = _er_tload[0];
                            float ar_hi_40 = _er_tload[4];
                            float ar_send_40 = ((ar_odd_5 == 0) ? ar_hi_40 : ar_lo_40);
                            float ar_got_40 = __shfl_xor_sync(0xFFFFFFFF, ar_send_40, 1);
                            _er_tload[0] = ((ar_odd_5 == 0) ? ar_lo_40 : ar_got_40);
                            _er_tload[4] = ((ar_odd_5 == 0) ? ar_got_40 : ar_hi_40);
                            float ar_lo_41 = _er_tload[1];
                            float ar_hi_41 = _er_tload[5];
                            float ar_send_41 = ((ar_odd_5 == 0) ? ar_hi_41 : ar_lo_41);
                            float ar_got_41 = __shfl_xor_sync(0xFFFFFFFF, ar_send_41, 1);
                            _er_tload[1] = ((ar_odd_5 == 0) ? ar_lo_41 : ar_got_41);
                            _er_tload[5] = ((ar_odd_5 == 0) ? ar_got_41 : ar_hi_41);
                            float ar_lo_42 = _er_tload[2];
                            float ar_hi_42 = _er_tload[6];
                            float ar_send_42 = ((ar_odd_5 == 0) ? ar_hi_42 : ar_lo_42);
                            float ar_got_42 = __shfl_xor_sync(0xFFFFFFFF, ar_send_42, 1);
                            _er_tload[2] = ((ar_odd_5 == 0) ? ar_lo_42 : ar_got_42);
                            _er_tload[6] = ((ar_odd_5 == 0) ? ar_got_42 : ar_hi_42);
                            float ar_lo_43 = _er_tload[3];
                            float ar_hi_43 = _er_tload[7];
                            float ar_send_43 = ((ar_odd_5 == 0) ? ar_hi_43 : ar_lo_43);
                            float ar_got_43 = __shfl_xor_sync(0xFFFFFFFF, ar_send_43, 1);
                            _er_tload[3] = ((ar_odd_5 == 0) ? ar_lo_43 : ar_got_43);
                            _er_tload[7] = ((ar_odd_5 == 0) ? ar_got_43 : ar_hi_43);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 80)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 80) + ldc) = _v4;
                            }
                            float ar_lo_44 = _er_tload[8];
                            float ar_hi_44 = _er_tload[12];
                            float ar_send_44 = ((ar_odd_5 == 0) ? ar_hi_44 : ar_lo_44);
                            float ar_got_44 = __shfl_xor_sync(0xFFFFFFFF, ar_send_44, 1);
                            _er_tload[8] = ((ar_odd_5 == 0) ? ar_lo_44 : ar_got_44);
                            _er_tload[12] = ((ar_odd_5 == 0) ? ar_got_44 : ar_hi_44);
                            float ar_lo_45 = _er_tload[9];
                            float ar_hi_45 = _er_tload[13];
                            float ar_send_45 = ((ar_odd_5 == 0) ? ar_hi_45 : ar_lo_45);
                            float ar_got_45 = __shfl_xor_sync(0xFFFFFFFF, ar_send_45, 1);
                            _er_tload[9] = ((ar_odd_5 == 0) ? ar_lo_45 : ar_got_45);
                            _er_tload[13] = ((ar_odd_5 == 0) ? ar_got_45 : ar_hi_45);
                            float ar_lo_46 = _er_tload[10];
                            float ar_hi_46 = _er_tload[14];
                            float ar_send_46 = ((ar_odd_5 == 0) ? ar_hi_46 : ar_lo_46);
                            float ar_got_46 = __shfl_xor_sync(0xFFFFFFFF, ar_send_46, 1);
                            _er_tload[10] = ((ar_odd_5 == 0) ? ar_lo_46 : ar_got_46);
                            _er_tload[14] = ((ar_odd_5 == 0) ? ar_got_46 : ar_hi_46);
                            float ar_lo_47 = _er_tload[11];
                            float ar_hi_47 = _er_tload[15];
                            float ar_send_47 = ((ar_odd_5 == 0) ? ar_hi_47 : ar_lo_47);
                            float ar_got_47 = __shfl_xor_sync(0xFFFFFFFF, ar_send_47, 1);
                            _er_tload[11] = ((ar_odd_5 == 0) ? ar_lo_47 : ar_got_47);
                            _er_tload[15] = ((ar_odd_5 == 0) ? ar_got_47 : ar_hi_47);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 80) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 80) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 80))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 80) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 80) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 80) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_a + 96));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_6 = lane & 1;
                            float ar_lo_48 = _er_tload[0];
                            float ar_hi_48 = _er_tload[4];
                            float ar_send_48 = ((ar_odd_6 == 0) ? ar_hi_48 : ar_lo_48);
                            float ar_got_48 = __shfl_xor_sync(0xFFFFFFFF, ar_send_48, 1);
                            _er_tload[0] = ((ar_odd_6 == 0) ? ar_lo_48 : ar_got_48);
                            _er_tload[4] = ((ar_odd_6 == 0) ? ar_got_48 : ar_hi_48);
                            float ar_lo_49 = _er_tload[1];
                            float ar_hi_49 = _er_tload[5];
                            float ar_send_49 = ((ar_odd_6 == 0) ? ar_hi_49 : ar_lo_49);
                            float ar_got_49 = __shfl_xor_sync(0xFFFFFFFF, ar_send_49, 1);
                            _er_tload[1] = ((ar_odd_6 == 0) ? ar_lo_49 : ar_got_49);
                            _er_tload[5] = ((ar_odd_6 == 0) ? ar_got_49 : ar_hi_49);
                            float ar_lo_50 = _er_tload[2];
                            float ar_hi_50 = _er_tload[6];
                            float ar_send_50 = ((ar_odd_6 == 0) ? ar_hi_50 : ar_lo_50);
                            float ar_got_50 = __shfl_xor_sync(0xFFFFFFFF, ar_send_50, 1);
                            _er_tload[2] = ((ar_odd_6 == 0) ? ar_lo_50 : ar_got_50);
                            _er_tload[6] = ((ar_odd_6 == 0) ? ar_got_50 : ar_hi_50);
                            float ar_lo_51 = _er_tload[3];
                            float ar_hi_51 = _er_tload[7];
                            float ar_send_51 = ((ar_odd_6 == 0) ? ar_hi_51 : ar_lo_51);
                            float ar_got_51 = __shfl_xor_sync(0xFFFFFFFF, ar_send_51, 1);
                            _er_tload[3] = ((ar_odd_6 == 0) ? ar_lo_51 : ar_got_51);
                            _er_tload[7] = ((ar_odd_6 == 0) ? ar_got_51 : ar_hi_51);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 96)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 96) + ldc) = _v4;
                            }
                            float ar_lo_52 = _er_tload[8];
                            float ar_hi_52 = _er_tload[12];
                            float ar_send_52 = ((ar_odd_6 == 0) ? ar_hi_52 : ar_lo_52);
                            float ar_got_52 = __shfl_xor_sync(0xFFFFFFFF, ar_send_52, 1);
                            _er_tload[8] = ((ar_odd_6 == 0) ? ar_lo_52 : ar_got_52);
                            _er_tload[12] = ((ar_odd_6 == 0) ? ar_got_52 : ar_hi_52);
                            float ar_lo_53 = _er_tload[9];
                            float ar_hi_53 = _er_tload[13];
                            float ar_send_53 = ((ar_odd_6 == 0) ? ar_hi_53 : ar_lo_53);
                            float ar_got_53 = __shfl_xor_sync(0xFFFFFFFF, ar_send_53, 1);
                            _er_tload[9] = ((ar_odd_6 == 0) ? ar_lo_53 : ar_got_53);
                            _er_tload[13] = ((ar_odd_6 == 0) ? ar_got_53 : ar_hi_53);
                            float ar_lo_54 = _er_tload[10];
                            float ar_hi_54 = _er_tload[14];
                            float ar_send_54 = ((ar_odd_6 == 0) ? ar_hi_54 : ar_lo_54);
                            float ar_got_54 = __shfl_xor_sync(0xFFFFFFFF, ar_send_54, 1);
                            _er_tload[10] = ((ar_odd_6 == 0) ? ar_lo_54 : ar_got_54);
                            _er_tload[14] = ((ar_odd_6 == 0) ? ar_got_54 : ar_hi_54);
                            float ar_lo_55 = _er_tload[11];
                            float ar_hi_55 = _er_tload[15];
                            float ar_send_55 = ((ar_odd_6 == 0) ? ar_hi_55 : ar_lo_55);
                            float ar_got_55 = __shfl_xor_sync(0xFFFFFFFF, ar_send_55, 1);
                            _er_tload[11] = ((ar_odd_6 == 0) ? ar_lo_55 : ar_got_55);
                            _er_tload[15] = ((ar_odd_6 == 0) ? ar_got_55 : ar_hi_55);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 96) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 96) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 96))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 96) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 96) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 96) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_a + 112));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_7 = lane & 1;
                            float ar_lo_56 = _er_tload[0];
                            float ar_hi_56 = _er_tload[4];
                            float ar_send_56 = ((ar_odd_7 == 0) ? ar_hi_56 : ar_lo_56);
                            float ar_got_56 = __shfl_xor_sync(0xFFFFFFFF, ar_send_56, 1);
                            _er_tload[0] = ((ar_odd_7 == 0) ? ar_lo_56 : ar_got_56);
                            _er_tload[4] = ((ar_odd_7 == 0) ? ar_got_56 : ar_hi_56);
                            float ar_lo_57 = _er_tload[1];
                            float ar_hi_57 = _er_tload[5];
                            float ar_send_57 = ((ar_odd_7 == 0) ? ar_hi_57 : ar_lo_57);
                            float ar_got_57 = __shfl_xor_sync(0xFFFFFFFF, ar_send_57, 1);
                            _er_tload[1] = ((ar_odd_7 == 0) ? ar_lo_57 : ar_got_57);
                            _er_tload[5] = ((ar_odd_7 == 0) ? ar_got_57 : ar_hi_57);
                            float ar_lo_58 = _er_tload[2];
                            float ar_hi_58 = _er_tload[6];
                            float ar_send_58 = ((ar_odd_7 == 0) ? ar_hi_58 : ar_lo_58);
                            float ar_got_58 = __shfl_xor_sync(0xFFFFFFFF, ar_send_58, 1);
                            _er_tload[2] = ((ar_odd_7 == 0) ? ar_lo_58 : ar_got_58);
                            _er_tload[6] = ((ar_odd_7 == 0) ? ar_got_58 : ar_hi_58);
                            float ar_lo_59 = _er_tload[3];
                            float ar_hi_59 = _er_tload[7];
                            float ar_send_59 = ((ar_odd_7 == 0) ? ar_hi_59 : ar_lo_59);
                            float ar_got_59 = __shfl_xor_sync(0xFFFFFFFF, ar_send_59, 1);
                            _er_tload[3] = ((ar_odd_7 == 0) ? ar_lo_59 : ar_got_59);
                            _er_tload[7] = ((ar_odd_7 == 0) ? ar_got_59 : ar_hi_59);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 112)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 112) + ldc) = _v4;
                            }
                            float ar_lo_60 = _er_tload[8];
                            float ar_hi_60 = _er_tload[12];
                            float ar_send_60 = ((ar_odd_7 == 0) ? ar_hi_60 : ar_lo_60);
                            float ar_got_60 = __shfl_xor_sync(0xFFFFFFFF, ar_send_60, 1);
                            _er_tload[8] = ((ar_odd_7 == 0) ? ar_lo_60 : ar_got_60);
                            _er_tload[12] = ((ar_odd_7 == 0) ? ar_got_60 : ar_hi_60);
                            float ar_lo_61 = _er_tload[9];
                            float ar_hi_61 = _er_tload[13];
                            float ar_send_61 = ((ar_odd_7 == 0) ? ar_hi_61 : ar_lo_61);
                            float ar_got_61 = __shfl_xor_sync(0xFFFFFFFF, ar_send_61, 1);
                            _er_tload[9] = ((ar_odd_7 == 0) ? ar_lo_61 : ar_got_61);
                            _er_tload[13] = ((ar_odd_7 == 0) ? ar_got_61 : ar_hi_61);
                            float ar_lo_62 = _er_tload[10];
                            float ar_hi_62 = _er_tload[14];
                            float ar_send_62 = ((ar_odd_7 == 0) ? ar_hi_62 : ar_lo_62);
                            float ar_got_62 = __shfl_xor_sync(0xFFFFFFFF, ar_send_62, 1);
                            _er_tload[10] = ((ar_odd_7 == 0) ? ar_lo_62 : ar_got_62);
                            _er_tload[14] = ((ar_odd_7 == 0) ? ar_got_62 : ar_hi_62);
                            float ar_lo_63 = _er_tload[11];
                            float ar_hi_63 = _er_tload[15];
                            float ar_send_63 = ((ar_odd_7 == 0) ? ar_hi_63 : ar_lo_63);
                            float ar_got_63 = __shfl_xor_sync(0xFFFFFFFF, ar_send_63, 1);
                            _er_tload[11] = ((ar_odd_7 == 0) ? ar_lo_63 : ar_got_63);
                            _er_tload[15] = ((ar_odd_7 == 0) ? ar_got_63 : ar_hi_63);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 112) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_a + 112) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 112))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 112) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 112) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_a + 112) + 12)) + 0) = _v4;
                            }
                        }
                        if (elect_sync()) {
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile(
                                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                :: "r"((epi_free0_addr) & 0xFEFFFFFF) : "memory");
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + er_col_b);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_8 = lane & 1;
                            float ar_lo_64 = _er_tload[0];
                            float ar_hi_64 = _er_tload[4];
                            float ar_send_64 = ((ar_odd_8 == 0) ? ar_hi_64 : ar_lo_64);
                            float ar_got_64 = __shfl_xor_sync(0xFFFFFFFF, ar_send_64, 1);
                            _er_tload[0] = ((ar_odd_8 == 0) ? ar_lo_64 : ar_got_64);
                            _er_tload[4] = ((ar_odd_8 == 0) ? ar_got_64 : ar_hi_64);
                            float ar_lo_65 = _er_tload[1];
                            float ar_hi_65 = _er_tload[5];
                            float ar_send_65 = ((ar_odd_8 == 0) ? ar_hi_65 : ar_lo_65);
                            float ar_got_65 = __shfl_xor_sync(0xFFFFFFFF, ar_send_65, 1);
                            _er_tload[1] = ((ar_odd_8 == 0) ? ar_lo_65 : ar_got_65);
                            _er_tload[5] = ((ar_odd_8 == 0) ? ar_got_65 : ar_hi_65);
                            float ar_lo_66 = _er_tload[2];
                            float ar_hi_66 = _er_tload[6];
                            float ar_send_66 = ((ar_odd_8 == 0) ? ar_hi_66 : ar_lo_66);
                            float ar_got_66 = __shfl_xor_sync(0xFFFFFFFF, ar_send_66, 1);
                            _er_tload[2] = ((ar_odd_8 == 0) ? ar_lo_66 : ar_got_66);
                            _er_tload[6] = ((ar_odd_8 == 0) ? ar_got_66 : ar_hi_66);
                            float ar_lo_67 = _er_tload[3];
                            float ar_hi_67 = _er_tload[7];
                            float ar_send_67 = ((ar_odd_8 == 0) ? ar_hi_67 : ar_lo_67);
                            float ar_got_67 = __shfl_xor_sync(0xFFFFFFFF, ar_send_67, 1);
                            _er_tload[3] = ((ar_odd_8 == 0) ? ar_lo_67 : ar_got_67);
                            _er_tload[7] = ((ar_odd_8 == 0) ? ar_got_67 : ar_hi_67);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + er_col_b) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + er_col_b + ldc) = _v4;
                            }
                            float ar_lo_68 = _er_tload[8];
                            float ar_hi_68 = _er_tload[12];
                            float ar_send_68 = ((ar_odd_8 == 0) ? ar_hi_68 : ar_lo_68);
                            float ar_got_68 = __shfl_xor_sync(0xFFFFFFFF, ar_send_68, 1);
                            _er_tload[8] = ((ar_odd_8 == 0) ? ar_lo_68 : ar_got_68);
                            _er_tload[12] = ((ar_odd_8 == 0) ? ar_got_68 : ar_hi_68);
                            float ar_lo_69 = _er_tload[9];
                            float ar_hi_69 = _er_tload[13];
                            float ar_send_69 = ((ar_odd_8 == 0) ? ar_hi_69 : ar_lo_69);
                            float ar_got_69 = __shfl_xor_sync(0xFFFFFFFF, ar_send_69, 1);
                            _er_tload[9] = ((ar_odd_8 == 0) ? ar_lo_69 : ar_got_69);
                            _er_tload[13] = ((ar_odd_8 == 0) ? ar_got_69 : ar_hi_69);
                            float ar_lo_70 = _er_tload[10];
                            float ar_hi_70 = _er_tload[14];
                            float ar_send_70 = ((ar_odd_8 == 0) ? ar_hi_70 : ar_lo_70);
                            float ar_got_70 = __shfl_xor_sync(0xFFFFFFFF, ar_send_70, 1);
                            _er_tload[10] = ((ar_odd_8 == 0) ? ar_lo_70 : ar_got_70);
                            _er_tload[14] = ((ar_odd_8 == 0) ? ar_got_70 : ar_hi_70);
                            float ar_lo_71 = _er_tload[11];
                            float ar_hi_71 = _er_tload[15];
                            float ar_send_71 = ((ar_odd_8 == 0) ? ar_hi_71 : ar_lo_71);
                            float ar_got_71 = __shfl_xor_sync(0xFFFFFFFF, ar_send_71, 1);
                            _er_tload[11] = ((ar_odd_8 == 0) ? ar_lo_71 : ar_got_71);
                            _er_tload[15] = ((ar_odd_8 == 0) ? ar_got_71 : ar_hi_71);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + er_col_b + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + er_col_b + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + er_col_b)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + er_col_b + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + er_col_b + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + er_col_b + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_b + 16));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_9 = lane & 1;
                            float ar_lo_72 = _er_tload[0];
                            float ar_hi_72 = _er_tload[4];
                            float ar_send_72 = ((ar_odd_9 == 0) ? ar_hi_72 : ar_lo_72);
                            float ar_got_72 = __shfl_xor_sync(0xFFFFFFFF, ar_send_72, 1);
                            _er_tload[0] = ((ar_odd_9 == 0) ? ar_lo_72 : ar_got_72);
                            _er_tload[4] = ((ar_odd_9 == 0) ? ar_got_72 : ar_hi_72);
                            float ar_lo_73 = _er_tload[1];
                            float ar_hi_73 = _er_tload[5];
                            float ar_send_73 = ((ar_odd_9 == 0) ? ar_hi_73 : ar_lo_73);
                            float ar_got_73 = __shfl_xor_sync(0xFFFFFFFF, ar_send_73, 1);
                            _er_tload[1] = ((ar_odd_9 == 0) ? ar_lo_73 : ar_got_73);
                            _er_tload[5] = ((ar_odd_9 == 0) ? ar_got_73 : ar_hi_73);
                            float ar_lo_74 = _er_tload[2];
                            float ar_hi_74 = _er_tload[6];
                            float ar_send_74 = ((ar_odd_9 == 0) ? ar_hi_74 : ar_lo_74);
                            float ar_got_74 = __shfl_xor_sync(0xFFFFFFFF, ar_send_74, 1);
                            _er_tload[2] = ((ar_odd_9 == 0) ? ar_lo_74 : ar_got_74);
                            _er_tload[6] = ((ar_odd_9 == 0) ? ar_got_74 : ar_hi_74);
                            float ar_lo_75 = _er_tload[3];
                            float ar_hi_75 = _er_tload[7];
                            float ar_send_75 = ((ar_odd_9 == 0) ? ar_hi_75 : ar_lo_75);
                            float ar_got_75 = __shfl_xor_sync(0xFFFFFFFF, ar_send_75, 1);
                            _er_tload[3] = ((ar_odd_9 == 0) ? ar_lo_75 : ar_got_75);
                            _er_tload[7] = ((ar_odd_9 == 0) ? ar_got_75 : ar_hi_75);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 16)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 16) + ldc) = _v4;
                            }
                            float ar_lo_76 = _er_tload[8];
                            float ar_hi_76 = _er_tload[12];
                            float ar_send_76 = ((ar_odd_9 == 0) ? ar_hi_76 : ar_lo_76);
                            float ar_got_76 = __shfl_xor_sync(0xFFFFFFFF, ar_send_76, 1);
                            _er_tload[8] = ((ar_odd_9 == 0) ? ar_lo_76 : ar_got_76);
                            _er_tload[12] = ((ar_odd_9 == 0) ? ar_got_76 : ar_hi_76);
                            float ar_lo_77 = _er_tload[9];
                            float ar_hi_77 = _er_tload[13];
                            float ar_send_77 = ((ar_odd_9 == 0) ? ar_hi_77 : ar_lo_77);
                            float ar_got_77 = __shfl_xor_sync(0xFFFFFFFF, ar_send_77, 1);
                            _er_tload[9] = ((ar_odd_9 == 0) ? ar_lo_77 : ar_got_77);
                            _er_tload[13] = ((ar_odd_9 == 0) ? ar_got_77 : ar_hi_77);
                            float ar_lo_78 = _er_tload[10];
                            float ar_hi_78 = _er_tload[14];
                            float ar_send_78 = ((ar_odd_9 == 0) ? ar_hi_78 : ar_lo_78);
                            float ar_got_78 = __shfl_xor_sync(0xFFFFFFFF, ar_send_78, 1);
                            _er_tload[10] = ((ar_odd_9 == 0) ? ar_lo_78 : ar_got_78);
                            _er_tload[14] = ((ar_odd_9 == 0) ? ar_got_78 : ar_hi_78);
                            float ar_lo_79 = _er_tload[11];
                            float ar_hi_79 = _er_tload[15];
                            float ar_send_79 = ((ar_odd_9 == 0) ? ar_hi_79 : ar_lo_79);
                            float ar_got_79 = __shfl_xor_sync(0xFFFFFFFF, ar_send_79, 1);
                            _er_tload[11] = ((ar_odd_9 == 0) ? ar_lo_79 : ar_got_79);
                            _er_tload[15] = ((ar_odd_9 == 0) ? ar_got_79 : ar_hi_79);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 16) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 16) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 16))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 16) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 16) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 16) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_b + 32));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_10 = lane & 1;
                            float ar_lo_80 = _er_tload[0];
                            float ar_hi_80 = _er_tload[4];
                            float ar_send_80 = ((ar_odd_10 == 0) ? ar_hi_80 : ar_lo_80);
                            float ar_got_80 = __shfl_xor_sync(0xFFFFFFFF, ar_send_80, 1);
                            _er_tload[0] = ((ar_odd_10 == 0) ? ar_lo_80 : ar_got_80);
                            _er_tload[4] = ((ar_odd_10 == 0) ? ar_got_80 : ar_hi_80);
                            float ar_lo_81 = _er_tload[1];
                            float ar_hi_81 = _er_tload[5];
                            float ar_send_81 = ((ar_odd_10 == 0) ? ar_hi_81 : ar_lo_81);
                            float ar_got_81 = __shfl_xor_sync(0xFFFFFFFF, ar_send_81, 1);
                            _er_tload[1] = ((ar_odd_10 == 0) ? ar_lo_81 : ar_got_81);
                            _er_tload[5] = ((ar_odd_10 == 0) ? ar_got_81 : ar_hi_81);
                            float ar_lo_82 = _er_tload[2];
                            float ar_hi_82 = _er_tload[6];
                            float ar_send_82 = ((ar_odd_10 == 0) ? ar_hi_82 : ar_lo_82);
                            float ar_got_82 = __shfl_xor_sync(0xFFFFFFFF, ar_send_82, 1);
                            _er_tload[2] = ((ar_odd_10 == 0) ? ar_lo_82 : ar_got_82);
                            _er_tload[6] = ((ar_odd_10 == 0) ? ar_got_82 : ar_hi_82);
                            float ar_lo_83 = _er_tload[3];
                            float ar_hi_83 = _er_tload[7];
                            float ar_send_83 = ((ar_odd_10 == 0) ? ar_hi_83 : ar_lo_83);
                            float ar_got_83 = __shfl_xor_sync(0xFFFFFFFF, ar_send_83, 1);
                            _er_tload[3] = ((ar_odd_10 == 0) ? ar_lo_83 : ar_got_83);
                            _er_tload[7] = ((ar_odd_10 == 0) ? ar_got_83 : ar_hi_83);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 32)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 32) + ldc) = _v4;
                            }
                            float ar_lo_84 = _er_tload[8];
                            float ar_hi_84 = _er_tload[12];
                            float ar_send_84 = ((ar_odd_10 == 0) ? ar_hi_84 : ar_lo_84);
                            float ar_got_84 = __shfl_xor_sync(0xFFFFFFFF, ar_send_84, 1);
                            _er_tload[8] = ((ar_odd_10 == 0) ? ar_lo_84 : ar_got_84);
                            _er_tload[12] = ((ar_odd_10 == 0) ? ar_got_84 : ar_hi_84);
                            float ar_lo_85 = _er_tload[9];
                            float ar_hi_85 = _er_tload[13];
                            float ar_send_85 = ((ar_odd_10 == 0) ? ar_hi_85 : ar_lo_85);
                            float ar_got_85 = __shfl_xor_sync(0xFFFFFFFF, ar_send_85, 1);
                            _er_tload[9] = ((ar_odd_10 == 0) ? ar_lo_85 : ar_got_85);
                            _er_tload[13] = ((ar_odd_10 == 0) ? ar_got_85 : ar_hi_85);
                            float ar_lo_86 = _er_tload[10];
                            float ar_hi_86 = _er_tload[14];
                            float ar_send_86 = ((ar_odd_10 == 0) ? ar_hi_86 : ar_lo_86);
                            float ar_got_86 = __shfl_xor_sync(0xFFFFFFFF, ar_send_86, 1);
                            _er_tload[10] = ((ar_odd_10 == 0) ? ar_lo_86 : ar_got_86);
                            _er_tload[14] = ((ar_odd_10 == 0) ? ar_got_86 : ar_hi_86);
                            float ar_lo_87 = _er_tload[11];
                            float ar_hi_87 = _er_tload[15];
                            float ar_send_87 = ((ar_odd_10 == 0) ? ar_hi_87 : ar_lo_87);
                            float ar_got_87 = __shfl_xor_sync(0xFFFFFFFF, ar_send_87, 1);
                            _er_tload[11] = ((ar_odd_10 == 0) ? ar_lo_87 : ar_got_87);
                            _er_tload[15] = ((ar_odd_10 == 0) ? ar_got_87 : ar_hi_87);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 32) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 32) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 32))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 32) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 32) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 32) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_b + 48));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_11 = lane & 1;
                            float ar_lo_88 = _er_tload[0];
                            float ar_hi_88 = _er_tload[4];
                            float ar_send_88 = ((ar_odd_11 == 0) ? ar_hi_88 : ar_lo_88);
                            float ar_got_88 = __shfl_xor_sync(0xFFFFFFFF, ar_send_88, 1);
                            _er_tload[0] = ((ar_odd_11 == 0) ? ar_lo_88 : ar_got_88);
                            _er_tload[4] = ((ar_odd_11 == 0) ? ar_got_88 : ar_hi_88);
                            float ar_lo_89 = _er_tload[1];
                            float ar_hi_89 = _er_tload[5];
                            float ar_send_89 = ((ar_odd_11 == 0) ? ar_hi_89 : ar_lo_89);
                            float ar_got_89 = __shfl_xor_sync(0xFFFFFFFF, ar_send_89, 1);
                            _er_tload[1] = ((ar_odd_11 == 0) ? ar_lo_89 : ar_got_89);
                            _er_tload[5] = ((ar_odd_11 == 0) ? ar_got_89 : ar_hi_89);
                            float ar_lo_90 = _er_tload[2];
                            float ar_hi_90 = _er_tload[6];
                            float ar_send_90 = ((ar_odd_11 == 0) ? ar_hi_90 : ar_lo_90);
                            float ar_got_90 = __shfl_xor_sync(0xFFFFFFFF, ar_send_90, 1);
                            _er_tload[2] = ((ar_odd_11 == 0) ? ar_lo_90 : ar_got_90);
                            _er_tload[6] = ((ar_odd_11 == 0) ? ar_got_90 : ar_hi_90);
                            float ar_lo_91 = _er_tload[3];
                            float ar_hi_91 = _er_tload[7];
                            float ar_send_91 = ((ar_odd_11 == 0) ? ar_hi_91 : ar_lo_91);
                            float ar_got_91 = __shfl_xor_sync(0xFFFFFFFF, ar_send_91, 1);
                            _er_tload[3] = ((ar_odd_11 == 0) ? ar_lo_91 : ar_got_91);
                            _er_tload[7] = ((ar_odd_11 == 0) ? ar_got_91 : ar_hi_91);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 48)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 48) + ldc) = _v4;
                            }
                            float ar_lo_92 = _er_tload[8];
                            float ar_hi_92 = _er_tload[12];
                            float ar_send_92 = ((ar_odd_11 == 0) ? ar_hi_92 : ar_lo_92);
                            float ar_got_92 = __shfl_xor_sync(0xFFFFFFFF, ar_send_92, 1);
                            _er_tload[8] = ((ar_odd_11 == 0) ? ar_lo_92 : ar_got_92);
                            _er_tload[12] = ((ar_odd_11 == 0) ? ar_got_92 : ar_hi_92);
                            float ar_lo_93 = _er_tload[9];
                            float ar_hi_93 = _er_tload[13];
                            float ar_send_93 = ((ar_odd_11 == 0) ? ar_hi_93 : ar_lo_93);
                            float ar_got_93 = __shfl_xor_sync(0xFFFFFFFF, ar_send_93, 1);
                            _er_tload[9] = ((ar_odd_11 == 0) ? ar_lo_93 : ar_got_93);
                            _er_tload[13] = ((ar_odd_11 == 0) ? ar_got_93 : ar_hi_93);
                            float ar_lo_94 = _er_tload[10];
                            float ar_hi_94 = _er_tload[14];
                            float ar_send_94 = ((ar_odd_11 == 0) ? ar_hi_94 : ar_lo_94);
                            float ar_got_94 = __shfl_xor_sync(0xFFFFFFFF, ar_send_94, 1);
                            _er_tload[10] = ((ar_odd_11 == 0) ? ar_lo_94 : ar_got_94);
                            _er_tload[14] = ((ar_odd_11 == 0) ? ar_got_94 : ar_hi_94);
                            float ar_lo_95 = _er_tload[11];
                            float ar_hi_95 = _er_tload[15];
                            float ar_send_95 = ((ar_odd_11 == 0) ? ar_hi_95 : ar_lo_95);
                            float ar_got_95 = __shfl_xor_sync(0xFFFFFFFF, ar_send_95, 1);
                            _er_tload[11] = ((ar_odd_11 == 0) ? ar_lo_95 : ar_got_95);
                            _er_tload[15] = ((ar_odd_11 == 0) ? ar_got_95 : ar_hi_95);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 48) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 48) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 48))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 48) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 48) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 48) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_b + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_12 = lane & 1;
                            float ar_lo_96 = _er_tload[0];
                            float ar_hi_96 = _er_tload[4];
                            float ar_send_96 = ((ar_odd_12 == 0) ? ar_hi_96 : ar_lo_96);
                            float ar_got_96 = __shfl_xor_sync(0xFFFFFFFF, ar_send_96, 1);
                            _er_tload[0] = ((ar_odd_12 == 0) ? ar_lo_96 : ar_got_96);
                            _er_tload[4] = ((ar_odd_12 == 0) ? ar_got_96 : ar_hi_96);
                            float ar_lo_97 = _er_tload[1];
                            float ar_hi_97 = _er_tload[5];
                            float ar_send_97 = ((ar_odd_12 == 0) ? ar_hi_97 : ar_lo_97);
                            float ar_got_97 = __shfl_xor_sync(0xFFFFFFFF, ar_send_97, 1);
                            _er_tload[1] = ((ar_odd_12 == 0) ? ar_lo_97 : ar_got_97);
                            _er_tload[5] = ((ar_odd_12 == 0) ? ar_got_97 : ar_hi_97);
                            float ar_lo_98 = _er_tload[2];
                            float ar_hi_98 = _er_tload[6];
                            float ar_send_98 = ((ar_odd_12 == 0) ? ar_hi_98 : ar_lo_98);
                            float ar_got_98 = __shfl_xor_sync(0xFFFFFFFF, ar_send_98, 1);
                            _er_tload[2] = ((ar_odd_12 == 0) ? ar_lo_98 : ar_got_98);
                            _er_tload[6] = ((ar_odd_12 == 0) ? ar_got_98 : ar_hi_98);
                            float ar_lo_99 = _er_tload[3];
                            float ar_hi_99 = _er_tload[7];
                            float ar_send_99 = ((ar_odd_12 == 0) ? ar_hi_99 : ar_lo_99);
                            float ar_got_99 = __shfl_xor_sync(0xFFFFFFFF, ar_send_99, 1);
                            _er_tload[3] = ((ar_odd_12 == 0) ? ar_lo_99 : ar_got_99);
                            _er_tload[7] = ((ar_odd_12 == 0) ? ar_got_99 : ar_hi_99);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 64)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 64) + ldc) = _v4;
                            }
                            float ar_lo_100 = _er_tload[8];
                            float ar_hi_100 = _er_tload[12];
                            float ar_send_100 = ((ar_odd_12 == 0) ? ar_hi_100 : ar_lo_100);
                            float ar_got_100 = __shfl_xor_sync(0xFFFFFFFF, ar_send_100, 1);
                            _er_tload[8] = ((ar_odd_12 == 0) ? ar_lo_100 : ar_got_100);
                            _er_tload[12] = ((ar_odd_12 == 0) ? ar_got_100 : ar_hi_100);
                            float ar_lo_101 = _er_tload[9];
                            float ar_hi_101 = _er_tload[13];
                            float ar_send_101 = ((ar_odd_12 == 0) ? ar_hi_101 : ar_lo_101);
                            float ar_got_101 = __shfl_xor_sync(0xFFFFFFFF, ar_send_101, 1);
                            _er_tload[9] = ((ar_odd_12 == 0) ? ar_lo_101 : ar_got_101);
                            _er_tload[13] = ((ar_odd_12 == 0) ? ar_got_101 : ar_hi_101);
                            float ar_lo_102 = _er_tload[10];
                            float ar_hi_102 = _er_tload[14];
                            float ar_send_102 = ((ar_odd_12 == 0) ? ar_hi_102 : ar_lo_102);
                            float ar_got_102 = __shfl_xor_sync(0xFFFFFFFF, ar_send_102, 1);
                            _er_tload[10] = ((ar_odd_12 == 0) ? ar_lo_102 : ar_got_102);
                            _er_tload[14] = ((ar_odd_12 == 0) ? ar_got_102 : ar_hi_102);
                            float ar_lo_103 = _er_tload[11];
                            float ar_hi_103 = _er_tload[15];
                            float ar_send_103 = ((ar_odd_12 == 0) ? ar_hi_103 : ar_lo_103);
                            float ar_got_103 = __shfl_xor_sync(0xFFFFFFFF, ar_send_103, 1);
                            _er_tload[11] = ((ar_odd_12 == 0) ? ar_lo_103 : ar_got_103);
                            _er_tload[15] = ((ar_odd_12 == 0) ? ar_got_103 : ar_hi_103);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 64) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 64) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 64))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 64) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 64) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 64) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_b + 80));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_13 = lane & 1;
                            float ar_lo_104 = _er_tload[0];
                            float ar_hi_104 = _er_tload[4];
                            float ar_send_104 = ((ar_odd_13 == 0) ? ar_hi_104 : ar_lo_104);
                            float ar_got_104 = __shfl_xor_sync(0xFFFFFFFF, ar_send_104, 1);
                            _er_tload[0] = ((ar_odd_13 == 0) ? ar_lo_104 : ar_got_104);
                            _er_tload[4] = ((ar_odd_13 == 0) ? ar_got_104 : ar_hi_104);
                            float ar_lo_105 = _er_tload[1];
                            float ar_hi_105 = _er_tload[5];
                            float ar_send_105 = ((ar_odd_13 == 0) ? ar_hi_105 : ar_lo_105);
                            float ar_got_105 = __shfl_xor_sync(0xFFFFFFFF, ar_send_105, 1);
                            _er_tload[1] = ((ar_odd_13 == 0) ? ar_lo_105 : ar_got_105);
                            _er_tload[5] = ((ar_odd_13 == 0) ? ar_got_105 : ar_hi_105);
                            float ar_lo_106 = _er_tload[2];
                            float ar_hi_106 = _er_tload[6];
                            float ar_send_106 = ((ar_odd_13 == 0) ? ar_hi_106 : ar_lo_106);
                            float ar_got_106 = __shfl_xor_sync(0xFFFFFFFF, ar_send_106, 1);
                            _er_tload[2] = ((ar_odd_13 == 0) ? ar_lo_106 : ar_got_106);
                            _er_tload[6] = ((ar_odd_13 == 0) ? ar_got_106 : ar_hi_106);
                            float ar_lo_107 = _er_tload[3];
                            float ar_hi_107 = _er_tload[7];
                            float ar_send_107 = ((ar_odd_13 == 0) ? ar_hi_107 : ar_lo_107);
                            float ar_got_107 = __shfl_xor_sync(0xFFFFFFFF, ar_send_107, 1);
                            _er_tload[3] = ((ar_odd_13 == 0) ? ar_lo_107 : ar_got_107);
                            _er_tload[7] = ((ar_odd_13 == 0) ? ar_got_107 : ar_hi_107);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 80)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 80) + ldc) = _v4;
                            }
                            float ar_lo_108 = _er_tload[8];
                            float ar_hi_108 = _er_tload[12];
                            float ar_send_108 = ((ar_odd_13 == 0) ? ar_hi_108 : ar_lo_108);
                            float ar_got_108 = __shfl_xor_sync(0xFFFFFFFF, ar_send_108, 1);
                            _er_tload[8] = ((ar_odd_13 == 0) ? ar_lo_108 : ar_got_108);
                            _er_tload[12] = ((ar_odd_13 == 0) ? ar_got_108 : ar_hi_108);
                            float ar_lo_109 = _er_tload[9];
                            float ar_hi_109 = _er_tload[13];
                            float ar_send_109 = ((ar_odd_13 == 0) ? ar_hi_109 : ar_lo_109);
                            float ar_got_109 = __shfl_xor_sync(0xFFFFFFFF, ar_send_109, 1);
                            _er_tload[9] = ((ar_odd_13 == 0) ? ar_lo_109 : ar_got_109);
                            _er_tload[13] = ((ar_odd_13 == 0) ? ar_got_109 : ar_hi_109);
                            float ar_lo_110 = _er_tload[10];
                            float ar_hi_110 = _er_tload[14];
                            float ar_send_110 = ((ar_odd_13 == 0) ? ar_hi_110 : ar_lo_110);
                            float ar_got_110 = __shfl_xor_sync(0xFFFFFFFF, ar_send_110, 1);
                            _er_tload[10] = ((ar_odd_13 == 0) ? ar_lo_110 : ar_got_110);
                            _er_tload[14] = ((ar_odd_13 == 0) ? ar_got_110 : ar_hi_110);
                            float ar_lo_111 = _er_tload[11];
                            float ar_hi_111 = _er_tload[15];
                            float ar_send_111 = ((ar_odd_13 == 0) ? ar_hi_111 : ar_lo_111);
                            float ar_got_111 = __shfl_xor_sync(0xFFFFFFFF, ar_send_111, 1);
                            _er_tload[11] = ((ar_odd_13 == 0) ? ar_lo_111 : ar_got_111);
                            _er_tload[15] = ((ar_odd_13 == 0) ? ar_got_111 : ar_hi_111);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 80) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 80) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 80))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 80) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 80) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 80) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_b + 96));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_14 = lane & 1;
                            float ar_lo_112 = _er_tload[0];
                            float ar_hi_112 = _er_tload[4];
                            float ar_send_112 = ((ar_odd_14 == 0) ? ar_hi_112 : ar_lo_112);
                            float ar_got_112 = __shfl_xor_sync(0xFFFFFFFF, ar_send_112, 1);
                            _er_tload[0] = ((ar_odd_14 == 0) ? ar_lo_112 : ar_got_112);
                            _er_tload[4] = ((ar_odd_14 == 0) ? ar_got_112 : ar_hi_112);
                            float ar_lo_113 = _er_tload[1];
                            float ar_hi_113 = _er_tload[5];
                            float ar_send_113 = ((ar_odd_14 == 0) ? ar_hi_113 : ar_lo_113);
                            float ar_got_113 = __shfl_xor_sync(0xFFFFFFFF, ar_send_113, 1);
                            _er_tload[1] = ((ar_odd_14 == 0) ? ar_lo_113 : ar_got_113);
                            _er_tload[5] = ((ar_odd_14 == 0) ? ar_got_113 : ar_hi_113);
                            float ar_lo_114 = _er_tload[2];
                            float ar_hi_114 = _er_tload[6];
                            float ar_send_114 = ((ar_odd_14 == 0) ? ar_hi_114 : ar_lo_114);
                            float ar_got_114 = __shfl_xor_sync(0xFFFFFFFF, ar_send_114, 1);
                            _er_tload[2] = ((ar_odd_14 == 0) ? ar_lo_114 : ar_got_114);
                            _er_tload[6] = ((ar_odd_14 == 0) ? ar_got_114 : ar_hi_114);
                            float ar_lo_115 = _er_tload[3];
                            float ar_hi_115 = _er_tload[7];
                            float ar_send_115 = ((ar_odd_14 == 0) ? ar_hi_115 : ar_lo_115);
                            float ar_got_115 = __shfl_xor_sync(0xFFFFFFFF, ar_send_115, 1);
                            _er_tload[3] = ((ar_odd_14 == 0) ? ar_lo_115 : ar_got_115);
                            _er_tload[7] = ((ar_odd_14 == 0) ? ar_got_115 : ar_hi_115);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 96)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 96) + ldc) = _v4;
                            }
                            float ar_lo_116 = _er_tload[8];
                            float ar_hi_116 = _er_tload[12];
                            float ar_send_116 = ((ar_odd_14 == 0) ? ar_hi_116 : ar_lo_116);
                            float ar_got_116 = __shfl_xor_sync(0xFFFFFFFF, ar_send_116, 1);
                            _er_tload[8] = ((ar_odd_14 == 0) ? ar_lo_116 : ar_got_116);
                            _er_tload[12] = ((ar_odd_14 == 0) ? ar_got_116 : ar_hi_116);
                            float ar_lo_117 = _er_tload[9];
                            float ar_hi_117 = _er_tload[13];
                            float ar_send_117 = ((ar_odd_14 == 0) ? ar_hi_117 : ar_lo_117);
                            float ar_got_117 = __shfl_xor_sync(0xFFFFFFFF, ar_send_117, 1);
                            _er_tload[9] = ((ar_odd_14 == 0) ? ar_lo_117 : ar_got_117);
                            _er_tload[13] = ((ar_odd_14 == 0) ? ar_got_117 : ar_hi_117);
                            float ar_lo_118 = _er_tload[10];
                            float ar_hi_118 = _er_tload[14];
                            float ar_send_118 = ((ar_odd_14 == 0) ? ar_hi_118 : ar_lo_118);
                            float ar_got_118 = __shfl_xor_sync(0xFFFFFFFF, ar_send_118, 1);
                            _er_tload[10] = ((ar_odd_14 == 0) ? ar_lo_118 : ar_got_118);
                            _er_tload[14] = ((ar_odd_14 == 0) ? ar_got_118 : ar_hi_118);
                            float ar_lo_119 = _er_tload[11];
                            float ar_hi_119 = _er_tload[15];
                            float ar_send_119 = ((ar_odd_14 == 0) ? ar_hi_119 : ar_lo_119);
                            float ar_got_119 = __shfl_xor_sync(0xFFFFFFFF, ar_send_119, 1);
                            _er_tload[11] = ((ar_odd_14 == 0) ? ar_lo_119 : ar_got_119);
                            _er_tload[15] = ((ar_odd_14 == 0) ? ar_got_119 : ar_hi_119);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 96) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 96) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 96))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 96) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 96) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 96) + 12)) + 0) = _v4;
                            }
                        }
                        tmem_ld_x16(&_er_tload[0], er_rowt + (er_col_b + 112));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            int ar_odd_15 = lane & 1;
                            float ar_lo_120 = _er_tload[0];
                            float ar_hi_120 = _er_tload[4];
                            float ar_send_120 = ((ar_odd_15 == 0) ? ar_hi_120 : ar_lo_120);
                            float ar_got_120 = __shfl_xor_sync(0xFFFFFFFF, ar_send_120, 1);
                            _er_tload[0] = ((ar_odd_15 == 0) ? ar_lo_120 : ar_got_120);
                            _er_tload[4] = ((ar_odd_15 == 0) ? ar_got_120 : ar_hi_120);
                            float ar_lo_121 = _er_tload[1];
                            float ar_hi_121 = _er_tload[5];
                            float ar_send_121 = ((ar_odd_15 == 0) ? ar_hi_121 : ar_lo_121);
                            float ar_got_121 = __shfl_xor_sync(0xFFFFFFFF, ar_send_121, 1);
                            _er_tload[1] = ((ar_odd_15 == 0) ? ar_lo_121 : ar_got_121);
                            _er_tload[5] = ((ar_odd_15 == 0) ? ar_got_121 : ar_hi_121);
                            float ar_lo_122 = _er_tload[2];
                            float ar_hi_122 = _er_tload[6];
                            float ar_send_122 = ((ar_odd_15 == 0) ? ar_hi_122 : ar_lo_122);
                            float ar_got_122 = __shfl_xor_sync(0xFFFFFFFF, ar_send_122, 1);
                            _er_tload[2] = ((ar_odd_15 == 0) ? ar_lo_122 : ar_got_122);
                            _er_tload[6] = ((ar_odd_15 == 0) ? ar_got_122 : ar_hi_122);
                            float ar_lo_123 = _er_tload[3];
                            float ar_hi_123 = _er_tload[7];
                            float ar_send_123 = ((ar_odd_15 == 0) ? ar_hi_123 : ar_lo_123);
                            float ar_got_123 = __shfl_xor_sync(0xFFFFFFFF, ar_send_123, 1);
                            _er_tload[3] = ((ar_odd_15 == 0) ? ar_lo_123 : ar_got_123);
                            _er_tload[7] = ((ar_odd_15 == 0) ? ar_got_123 : ar_hi_123);
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 112)) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 112) + ldc) = _v4;
                            }
                            float ar_lo_124 = _er_tload[8];
                            float ar_hi_124 = _er_tload[12];
                            float ar_send_124 = ((ar_odd_15 == 0) ? ar_hi_124 : ar_lo_124);
                            float ar_got_124 = __shfl_xor_sync(0xFFFFFFFF, ar_send_124, 1);
                            _er_tload[8] = ((ar_odd_15 == 0) ? ar_lo_124 : ar_got_124);
                            _er_tload[12] = ((ar_odd_15 == 0) ? ar_got_124 : ar_hi_124);
                            float ar_lo_125 = _er_tload[9];
                            float ar_hi_125 = _er_tload[13];
                            float ar_send_125 = ((ar_odd_15 == 0) ? ar_hi_125 : ar_lo_125);
                            float ar_got_125 = __shfl_xor_sync(0xFFFFFFFF, ar_send_125, 1);
                            _er_tload[9] = ((ar_odd_15 == 0) ? ar_lo_125 : ar_got_125);
                            _er_tload[13] = ((ar_odd_15 == 0) ? ar_got_125 : ar_hi_125);
                            float ar_lo_126 = _er_tload[10];
                            float ar_hi_126 = _er_tload[14];
                            float ar_send_126 = ((ar_odd_15 == 0) ? ar_hi_126 : ar_lo_126);
                            float ar_got_126 = __shfl_xor_sync(0xFFFFFFFF, ar_send_126, 1);
                            _er_tload[10] = ((ar_odd_15 == 0) ? ar_lo_126 : ar_got_126);
                            _er_tload[14] = ((ar_odd_15 == 0) ? ar_got_126 : ar_hi_126);
                            float ar_lo_127 = _er_tload[11];
                            float ar_hi_127 = _er_tload[15];
                            float ar_send_127 = ((ar_odd_15 == 0) ? ar_hi_127 : ar_lo_127);
                            float ar_got_127 = __shfl_xor_sync(0xFFFFFFFF, ar_send_127, 1);
                            _er_tload[11] = ((ar_odd_15 == 0) ? ar_lo_127 : ar_got_127);
                            _er_tload[15] = ((ar_odd_15 == 0) ? ar_got_127 : ar_hi_127);
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 112) + 8) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>(C + er_out_t + (lane & 1) * (4 - ldc) + (er_col_b + 112) + (8 + ldc)) = _v4;
                            }
                        }
                        if (whole_te == 0) {
                            {
                                float4 _v4 = make_float4(_er_tload[0 + 0], _er_tload[0 + 1], _er_tload[0 + 2], _er_tload[0 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 112))) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[4 + 0], _er_tload[4 + 1], _er_tload[4 + 2], _er_tload[4 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 112) + 4)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[8 + 0], _er_tload[8 + 1], _er_tload[8 + 2], _er_tload[8 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 112) + 8)) + 0) = _v4;
                            }
                            {
                                float4 _v4 = make_float4(_er_tload[12 + 0], _er_tload[12 + 1], _er_tload[12 + 2], _er_tload[12 + 3]);
                                *reinterpret_cast<float4*>((partials + (er_part_t + (er_col_b + 112) + 12)) + 0) = _v4;
                            }
                        }
                        if (elect_sync()) {
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile(
                                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                :: "r"((epilogue_done_addr) & 0xFEFFFFFF) : "memory");
                        }
                        _phase_mainloop_done ^= 1;
                    }
                }
            }
            if (lane == 0) {
                asm volatile("cp.async.bulk.wait_group.read 0;");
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
