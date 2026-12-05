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
kernel_cake_moe_grouped_gemm_b0fc259b54d6672efb91_lead_wgrad_out32(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, float* __restrict__ C, int* __restrict__ offs, int* __restrict__ m_begin, uint8_t* __restrict__ tensormap_workspace, float* __restrict__ partials, int tail_splits, int raster_rows, int num_groups, int sum_m, int N, int K, int ldc, int stride_e, const __grid_constant__ CUtensorMap cmap)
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
    #define plan_ready_addr (mbar_base + 88)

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
    int* plan_s = reinterpret_cast<int*>(smem_raw + 197632);
    const int plan_s_addr = smem + 197632;
    float* _er_stage = reinterpret_cast<float*>(smem_raw + 198656);
    const int er_stage_addr = smem + 198656;

    // Mbarrier init (12 barriers at smem_raw[0..96))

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
            // plan_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 88, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 96);
    if (warp == 0) {
        int _tmem_hold = smem + 96;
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
                    if (w >= 1) {
                        mbarrier_wait(plan_ready_addr, 0);
                        if (plan_s[0] == 1) {
                            int pa_stop = plan_s[1];
                            if ((int)w >= pa_stop) {
                                int pa_whole = -1;
                                if ((int)w == pa_stop) {
                                    pa_whole = plan_s[2];
                                }
                                if (pa_whole < 0) {
                                    break;
                                }
                                ts = (unsigned int)pa_whole;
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
                mbarrier_wait(plan_ready_addr, 0);
                int ph_mode = plan_s[0];
                int ph_t = plan_s[3];
                int ph_h = plan_s[4];
                if (tail_splits > 1) {
                    int nb_tlh = 0;
                    if (ph_mode == 1) {
                        if (ph_t >= 0) {
                            nb_tlh = 1;
                        }
                    }
                    #pragma unroll 1
                    for (int u_tlh = 0; u_tlh < nb_tlh; u_tlh++) {
                        int hh_tl = ph_h;
                        unsigned int tt_1 = (unsigned int)ph_t;
                        unsigned int e_ut_1 = tt_1 / tiles_per_group;
                        unsigned int remt_1 = tt_1 - e_ut_1 * tiles_per_group;
                        unsigned int n_blockt_1 = 0;
                        unsigned int k_blockt_1 = 0;
                        unsigned int rr_n_blockt_1 = (unsigned int)raster_rows;
                        unsigned int nc_n_blockt_1 = remt_1 / grid_k_u;
                        unsigned int kr_n_blockt_1 = remt_1 / grid_n_u;
                        n_blockt_1 = nc_n_blockt_1 * (1 - rr_n_blockt_1) + (remt_1 - kr_n_blockt_1 * grid_n_u) * rr_n_blockt_1;
                        k_blockt_1 = (remt_1 - nc_n_blockt_1 * grid_k_u) * (1 - rr_n_blockt_1) + kr_n_blockt_1 * rr_n_blockt_1;
                        int e_it_1 = (int)e_ut_1;
                        int end_et_1 = offs[e_it_1];
                        int prev_it_1 = e_it_1 - 1;
                        if (prev_it_1 < 0) {
                            prev_it_1 = 0;
                        }
                        int start_et_1 = offs[prev_it_1];
                        if (e_it_1 == 0) {
                            start_et_1 = m_begin_l;
                        }
                        int k_iterst_1 = (end_et_1 - start_et_1 + (BLOCK_K - 1)) / BLOCK_K;
                        int k_iters_efft_1 = k_iterst_1;
                        int m_baset_1 = start_et_1;
                        if (k_iterst_1 == 0) {
                            k_iters_efft_1 = 1;
                            m_baset_1 = sum_m;
                        }
                        int lo_tl_1 = 0;
                        int n_steps_tl_1 = k_iters_efft_1;
                        if (n_steps_tl_1 > 0) {
                            if (k_iterst_1 > 0) {
                                if (e_it_1 != slot_group) {
                                    map_slot += 1;
                                    if (map_slot == 9) { map_slot = 0; }
                                    asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(((map_slot + 1 < 9) ? map_slot + 1 : (unsigned int)0) * 256)))));
                                    asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(((map_slot + 1 < 9) ? map_slot + 1 : (unsigned int)0) * 256) + 128))));
                                    asm volatile("tensormap.replace.tile.global_dim.global.b1024.b32 [%0], 1, %1;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)))), "r"((uint32_t)(end_et_1)) : "memory");
                                    asm volatile("tensormap.replace.tile.global_dim.global.b1024.b32 [%0], 1, %1;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128))), "r"((uint32_t)(end_et_1)) : "memory");
                                    asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
                                    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)))) : "memory");
                                    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128))) : "memory");
                                    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)))) : "memory");
                                    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128))) : "memory");
                                    slot_group = e_it_1;
                                }
                            }
                            int n_chunk0t_1 = (int)n_blockt_1 * (BLOCK_N / 64) + cta_rank * 2;
                            int k_chunk0t_1 = (int)k_blockt_1 * (TILE_K / 64) + cta_rank * 2;
                            #pragma unroll 1
                            for (int iter_mt_1 = 0; iter_mt_1 < n_steps_tl_1; iter_mt_1++) {
                                int m_coordt_1 = m_baset_1 + (lo_tl_1 + iter_mt_1) * BLOCK_K;
                                mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
                                tma_3d_gmem2smem_cta2(smem_a_addr + load_stage * 49152, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)), 0, m_coordt_1, n_chunk0t_1, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_a_addr + load_stage * 49152 + 8192, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256)), 0, m_coordt_1, n_chunk0t_1 + 1, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                if (hh_tl == 0) {
                                    tma_3d_gmem2smem_cta2(smem_b0_addr + load_stage * 49152, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coordt_1, k_chunk0t_1, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                    tma_3d_gmem2smem_cta2(smem_b0_addr + load_stage * 49152 + 8192, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coordt_1, k_chunk0t_1 + 1, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                }
                                if (hh_tl == 1) {
                                    tma_3d_gmem2smem_cta2(smem_b1_addr + load_stage * 49152, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coordt_1, k_chunk0t_1 + 4, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                    tma_3d_gmem2smem_cta2(smem_b1_addr + load_stage * 49152 + 8192, tensormap_workspace + (cta_base + (unsigned int)(map_slot * 256) + 128), 0, m_coordt_1, k_chunk0t_1 + 5, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                }
                                asm volatile(
                                    "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                    :: "r"((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(32768)) : "memory");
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
                    if (w_m >= 1) {
                        mbarrier_wait(plan_ready_addr, 0);
                        if (plan_s[0] == 1) {
                            int pm_stop = plan_s[1];
                            if ((int)w_m >= pm_stop) {
                                int pm_whole = -1;
                                if ((int)w_m == pm_stop) {
                                    pm_whole = plan_s[2];
                                }
                                if (pm_whole < 0) {
                                    break;
                                }
                                ts_m = (unsigned int)pm_whole;
                            }
                        }
                    }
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
                mbarrier_wait(plan_ready_addr, 0);
                int phm_mode = plan_s[0];
                int phm_t = plan_s[3];
                int phm_h = plan_s[4];
                if (tail_splits > 1) {
                    int nb_tmh = 0;
                    if (phm_mode == 1) {
                        if (phm_t >= 0) {
                            nb_tmh = 1;
                        }
                    }
                    #pragma unroll 1
                    for (int u_tmh = 0; u_tmh < nb_tmh; u_tmh++) {
                        int hh_tm = phm_h;
                        unsigned int tt_m_1 = (unsigned int)phm_t;
                        unsigned int e_umt_1 = tt_m_1 / tiles_per_group_m;
                        int e_imt_1 = (int)e_umt_1;
                        int end_mt_1 = offs[e_imt_1];
                        int prev_mt_1 = e_imt_1 - 1;
                        if (prev_mt_1 < 0) {
                            prev_mt_1 = 0;
                        }
                        int start_mt_1 = offs[prev_mt_1];
                        if (e_imt_1 == 0) {
                            start_mt_1 = m_begin_m;
                        }
                        int k_iters_mt_1 = (end_mt_1 - start_mt_1 + (BLOCK_K - 1)) / BLOCK_K;
                        if (k_iters_mt_1 == 0) {
                            k_iters_mt_1 = 1;
                        }
                        int n_steps_tm_1 = k_iters_mt_1;
                        if (n_steps_tm_1 > 0) {
                            mbarrier_wait(epi_free0_addr, _phase_epi_free0);
                            if (0 < n_steps_tm_1) {
                                mbarrier_wait(tma_full_addr + (mma_tma_stage) * 8, _phase_tma_full);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                if (hh_tm == 0) {
                                    int _smem_desc_lo_48 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                    int _smem_desc_lo_49 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_48), "r"(_smem_desc_lo_49), "r"(tmem_accum), "r"(0) : "memory");
                                }
                            }
                            if (1 < n_steps_tm_1) {
                                mbarrier_wait(tma_full_addr + (((mma_tma_stage + 1 < 4) ? mma_tma_stage + 1 : (unsigned int)0)) * 8, ((mma_tma_stage + 1 < 4) ? _phase_tma_full : _phase_tma_full ^ 1));
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                if (hh_tm == 0) {
                                    int _smem_desc_lo_50 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 1 < 4) ? mma_tma_stage + 1 : (unsigned int)0)) * 3072;
                                    int _smem_desc_lo_51 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 1 < 4) ? mma_tma_stage + 1 : (unsigned int)0)) * 3072;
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
                    :: "r"(_smem_desc_lo_50), "r"(_smem_desc_lo_51), "r"(tmem_accum), "r"(1) : "memory");
                                }
                            }
                            if (2 < n_steps_tm_1) {
                                mbarrier_wait(tma_full_addr + (((mma_tma_stage + 2 >= 4) ? mma_tma_stage + 2 - 4 : mma_tma_stage + 2)) * 8, _phase_tma_full ^ (unsigned int)(mma_tma_stage + 2 >= 4));
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                if (hh_tm == 0) {
                                    int _smem_desc_lo_52 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 2 >= 4) ? mma_tma_stage + 2 - 4 : mma_tma_stage + 2)) * 3072;
                                    int _smem_desc_lo_53 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 2 >= 4) ? mma_tma_stage + 2 - 4 : mma_tma_stage + 2)) * 3072;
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
                    :: "r"(_smem_desc_lo_52), "r"(_smem_desc_lo_53), "r"(tmem_accum), "r"(1) : "memory");
                                }
                            }
                            if (3 < n_steps_tm_1) {
                                mbarrier_wait(tma_full_addr + (((mma_tma_stage + 3 >= 4) ? mma_tma_stage + 3 - 4 : mma_tma_stage + 3)) * 8, _phase_tma_full ^ (unsigned int)(mma_tma_stage + 3 >= 4));
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                if (hh_tm == 0) {
                                    int _smem_desc_lo_54 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 3 >= 4) ? mma_tma_stage + 3 - 4 : mma_tma_stage + 3)) * 3072;
                                    int _smem_desc_lo_55 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (((mma_tma_stage + 3 >= 4) ? mma_tma_stage + 3 - 4 : mma_tma_stage + 3)) * 3072;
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
                    :: "r"(_smem_desc_lo_54), "r"(_smem_desc_lo_55), "r"(tmem_accum), "r"(1) : "memory");
                                }
                            }
                            mbarrier_wait(epilogue_done_addr, _phase_epi_free0);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            if (0 < n_steps_tm_1) {
                                if (hh_tm == 1) {
                                    int _smem_desc_lo_56 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                    int _smem_desc_lo_57 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_56), "r"(_smem_desc_lo_57), "r"((tmem_accum + (256))), "r"(0) : "memory");
                                }
                                elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                                mma_tma_stage += 1;
                                if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                            }
                            if (1 < n_steps_tm_1) {
                                if (hh_tm == 1) {
                                    int _smem_desc_lo_58 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                    int _smem_desc_lo_59 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_58), "r"(_smem_desc_lo_59), "r"((tmem_accum + (256))), "r"(1) : "memory");
                                }
                                elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                                mma_tma_stage += 1;
                                if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                            }
                            if (2 < n_steps_tm_1) {
                                if (hh_tm == 1) {
                                    int _smem_desc_lo_60 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                    int _smem_desc_lo_61 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_60), "r"(_smem_desc_lo_61), "r"((tmem_accum + (256))), "r"(1) : "memory");
                                }
                                elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                                mma_tma_stage += 1;
                                if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                            }
                            if (3 < n_steps_tm_1) {
                                if (hh_tm == 1) {
                                    int _smem_desc_lo_62 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                    int _smem_desc_lo_63 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_62), "r"(_smem_desc_lo_63), "r"((tmem_accum + (256))), "r"(1) : "memory");
                                }
                                elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                                mma_tma_stage += 1;
                                if (mma_tma_stage == 4) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                            }
                            #pragma unroll 1
                            for (int iter_k_mt_1 = 4; iter_k_mt_1 < n_steps_tm_1; iter_k_mt_1++) {
                                mbarrier_wait(tma_full_addr + (mma_tma_stage) * 8, _phase_tma_full);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                if (hh_tm == 0) {
                                    int _smem_desc_lo_64 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                    int _smem_desc_lo_65 = ((((smem_b0_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_64), "r"(_smem_desc_lo_65), "r"(tmem_accum), "r"(1) : "memory");
                                }
                                if (hh_tm == 1) {
                                    int _smem_desc_lo_66 = ((((smem_a_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
                                    int _smem_desc_lo_67 = ((((smem_b1_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 3072;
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
                    :: "r"(_smem_desc_lo_66), "r"(_smem_desc_lo_67), "r"((tmem_accum + (256))), "r"(1) : "memory");
                                }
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
            int pz_mode = 0;
            int pz_ne = 0;
            if (warp == 2) {
                unsigned int pl_c_n = num_clusters_e;
                unsigned int pl_last = 0;
                #pragma unroll 1
                for (int pl_e = lane; pl_e < num_groups; pl_e += 32) {
                    int pl_e1 = offs[pl_e];
                    int pl_e0 = m_begin_e;
                    if (pl_e > 0) {
                        pl_e0 = offs[pl_e - 1];
                    }
                    if (pl_e1 > pl_e0) {
                        pl_last = (unsigned int)(pl_e + 1);
                    }
                }
                unsigned int _warp_redux_0;
                asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_0) : "r"(pl_last));
                unsigned int pl_ne = _warp_redux_0 * tiles_per_group_e;
                unsigned int pl_f = pl_ne / pl_c_n;
                unsigned int pl_r = pl_ne - pl_f * pl_c_n;
                int pl_ok = 0;
                if (tail_splits > 1) {
                    if (pl_ne <= tail_base_e) {
                        if (pl_f >= 1) {
                            if (pl_c_n <= 128) {
                                pl_ok = 1;
                            }
                        }
                    }
                }
                int pl_whole = -1;
                int pl_ht = -1;
                int pl_hh = 0;
                if (pl_ok == 1) {
                    alignas(8) unsigned int pl_ld[4];
                    alignas(8) unsigned int pl_r1[4];
                    unsigned int pl_mx = 0;
                    #pragma unroll
                    for (int pk = 0; pk < 4; pk++) {
                        pl_ld[pk] = 0;
                        pl_r1[pk] = 0;
                        unsigned int pl_c = (unsigned int)(lane + 32 * pk);
                        if (pl_c < pl_c_n) {
                            #pragma unroll 1
                            for (unsigned int pl_w = 0; pl_w < pl_f; pl_w++) {
                                unsigned int pl_p = pl_c;
                                if (pl_w % 2 == 1) {
                                    pl_p = pl_c_n - 1 - pl_c;
                                }
                                unsigned int pl_g = (pl_w * pl_c_n + pl_p) / tiles_per_group_e;
                                int pl_g1 = offs[(int)pl_g];
                                int pl_g0 = m_begin_e;
                                if (pl_g > 0) {
                                    pl_g0 = offs[(int)pl_g - 1];
                                }
                                int pl_kb = (pl_g1 - pl_g0 + (BLOCK_K - 1)) / BLOCK_K;
                                if (pl_kb < 1) {
                                    pl_kb = 1;
                                }
                                pl_ld[pk] = pl_ld[pk] + (unsigned int)pl_kb;
                            }
                            if (pl_ld[pk] > pl_mx) {
                                pl_mx = pl_ld[pk];
                            }
                        }
                    }
                    unsigned int pl_m0;
                    asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(pl_m0) : "r"(pl_mx));
                    unsigned int pl_nlt = 0;
                    #pragma unroll
                    for (int pk2 = 0; pk2 < 4; pk2++) {
                        if ((unsigned int)(lane + 32 * pk2) < pl_c_n) {
                            if (pl_ld[pk2] < pl_m0) {
                                pl_nlt = pl_nlt + 1;
                            }
                        }
                    }
                    unsigned int pl_nlt_w;
                    asm volatile("redux.sync.add.u32 %0, %1, 0xFFFFFFFF;" : "=r"(pl_nlt_w) : "r"(pl_nlt));
                    unsigned int pl_nover = 0;
                    if (pl_r > pl_nlt_w) {
                        pl_nover = pl_r - pl_nlt_w;
                    }
                    if (pl_nover > pl_c_n / 2) {
                        pl_nover = pl_c_n / 2;
                    }
                    unsigned int pl_nwhole = pl_r - pl_nover;
                    #pragma unroll 1
                    for (int pl_src = 0; pl_src < 32; pl_src++) {
                        #pragma unroll
                        for (int pk3 = 0; pk3 < 4; pk3++) {
                            unsigned int pl_v = __shfl_sync(0xFFFFFFFF, pl_ld[pk3], pl_src);
                            unsigned int pl_cv = (unsigned int)(pl_src + 32 * pk3);
                            if (pl_cv < pl_c_n) {
                                #pragma unroll
                                for (int pk4 = 0; pk4 < 4; pk4++) {
                                    if (pl_v < pl_ld[pk4]) {
                                        pl_r1[pk4] = pl_r1[pk4] + 1;
                                    }
                                    if (pl_v == pl_ld[pk4]) {
                                        if (pl_cv < (unsigned int)(lane + 32 * pk4)) {
                                            pl_r1[pk4] = pl_r1[pk4] + 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    unsigned int pl_cl = cluster_e;
                    unsigned int pl_own_ld = 0;
                    unsigned int pl_own_r1 = 0;
                    #pragma unroll
                    for (int pk5 = 0; pk5 < 4; pk5++) {
                        if (pl_r1[pk5] < pl_nwhole) {
                            unsigned int pl_t2 = pl_f * pl_c_n + pl_r1[pk5];
                            unsigned int pl_g2 = pl_t2 / tiles_per_group_e;
                            int pl_h1 = offs[(int)pl_g2];
                            int pl_h0 = m_begin_e;
                            if (pl_g2 > 0) {
                                pl_h0 = offs[(int)pl_g2 - 1];
                            }
                            int pl_kb2 = (pl_h1 - pl_h0 + (BLOCK_K - 1)) / BLOCK_K;
                            if (pl_kb2 < 1) {
                                pl_kb2 = 1;
                            }
                            pl_ld[pk5] = pl_ld[pk5] + (unsigned int)pl_kb2;
                        }
                        unsigned int pl_sa = __shfl_sync(0xFFFFFFFF, pl_ld[pk5], (int)(pl_cl % 32));
                        unsigned int pl_sb = __shfl_sync(0xFFFFFFFF, pl_r1[pk5], (int)(pl_cl % 32));
                        if (pl_cl / 32 == (unsigned int)pk5) {
                            pl_own_ld = pl_sa;
                            pl_own_r1 = pl_sb;
                        }
                    }
                    unsigned int pl_r2 = 0;
                    #pragma unroll
                    for (int pk6 = 0; pk6 < 4; pk6++) {
                        unsigned int pl_cn = (unsigned int)(lane + 32 * pk6);
                        if (pl_cn < pl_c_n) {
                            if (pl_ld[pk6] < pl_own_ld) {
                                pl_r2 = pl_r2 + 1;
                            }
                            if (pl_ld[pk6] == pl_own_ld) {
                                if (pl_cn < pl_cl) {
                                    pl_r2 = pl_r2 + 1;
                                }
                            }
                        }
                    }
                    unsigned int pl_r2w;
                    asm volatile("redux.sync.add.u32 %0, %1, 0xFFFFFFFF;" : "=r"(pl_r2w) : "r"(pl_r2));
                    if (pl_own_r1 < pl_nwhole) {
                        pl_whole = (int)(pl_f * pl_c_n + pl_own_r1);
                    }
                    if (pl_r2w < 2 * pl_nover) {
                        pl_ht = (int)(pl_f * pl_c_n + pl_nwhole + pl_r2w / 2);
                        pl_hh = (int)(pl_r2w % 2);
                    }
                }
                if (elect_sync()) {
                    plan_s[0] = pl_ok;
                    plan_s[1] = (int)pl_f;
                    plan_s[2] = pl_whole;
                    plan_s[3] = pl_ht;
                    plan_s[4] = pl_hh;
                    plan_s[5] = (int)pl_ne;
                    mbarrier_arrive(plan_ready_addr);
                }
            }
            mbarrier_wait(plan_ready_addr, 0);
            pz_mode = plan_s[0];
            pz_ne = plan_s[5];
            if (pz_mode == 1) {
                alignas(8) float _er_zero[8];
                #pragma unroll
                for (int zi = 0; zi < 8; zi++) {
                    _er_zero[zi] = 0.0f;
                }
                #pragma unroll 1
                for (unsigned int z_t = (unsigned int)pz_ne + cluster_e; z_t < tail_base_e; z_t += num_clusters_e) {
                    unsigned int e_uz = z_t / tiles_per_group_e;
                    unsigned int rem_z = z_t - e_uz * tiles_per_group_e;
                    unsigned int n_block_z = 0;
                    unsigned int k_block_z = 0;
                    unsigned int rr_n_block_z = (unsigned int)raster_rows;
                    unsigned int nc_n_block_z = rem_z / grid_k_e;
                    unsigned int kr_n_block_z = rem_z / grid_n_e;
                    n_block_z = nc_n_block_z * (1 - rr_n_block_z) + (rem_z - kr_n_block_z * grid_n_e) * rr_n_block_z;
                    k_block_z = (rem_z - nc_n_block_z * grid_k_e) * (1 - rr_n_block_z) + kr_n_block_z * rr_n_block_z;
                    int row_nz = (int)n_block_z * BLOCK_N + cta_rank * BLOCK_M + epi_tid;
                    int out_z = (int)e_uz * stride_e + row_nz * ldc + (int)k_block_z * TILE_K + epi_half * 128;
                    {
                        unsigned _stv8_1_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_1_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_1_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_1_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_1_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_1_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_1_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_1_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + out_z + (0))), "r"(_stv8_1_0), "r"(_stv8_1_1), "r"(_stv8_1_2), "r"(_stv8_1_3), "r"(_stv8_1_4), "r"(_stv8_1_5), "r"(_stv8_1_6), "r"(_stv8_1_7) : "memory");
                    }
                    {
                        unsigned _stv8_2_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_2_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_2_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_2_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_2_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_2_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_2_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_2_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 256) + (0))), "r"(_stv8_2_0), "r"(_stv8_2_1), "r"(_stv8_2_2), "r"(_stv8_2_3), "r"(_stv8_2_4), "r"(_stv8_2_5), "r"(_stv8_2_6), "r"(_stv8_2_7) : "memory");
                    }
                    {
                        unsigned _stv8_3_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_3_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_3_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_3_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_3_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_3_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_3_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_3_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 8) + (0))), "r"(_stv8_3_0), "r"(_stv8_3_1), "r"(_stv8_3_2), "r"(_stv8_3_3), "r"(_stv8_3_4), "r"(_stv8_3_5), "r"(_stv8_3_6), "r"(_stv8_3_7) : "memory");
                    }
                    {
                        unsigned _stv8_4_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_4_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_4_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_4_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_4_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_4_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_4_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_4_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 264) + (0))), "r"(_stv8_4_0), "r"(_stv8_4_1), "r"(_stv8_4_2), "r"(_stv8_4_3), "r"(_stv8_4_4), "r"(_stv8_4_5), "r"(_stv8_4_6), "r"(_stv8_4_7) : "memory");
                    }
                    {
                        unsigned _stv8_5_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_5_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_5_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_5_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_5_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_5_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_5_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_5_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 16) + (0))), "r"(_stv8_5_0), "r"(_stv8_5_1), "r"(_stv8_5_2), "r"(_stv8_5_3), "r"(_stv8_5_4), "r"(_stv8_5_5), "r"(_stv8_5_6), "r"(_stv8_5_7) : "memory");
                    }
                    {
                        unsigned _stv8_6_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_6_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_6_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_6_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_6_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_6_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_6_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_6_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 272) + (0))), "r"(_stv8_6_0), "r"(_stv8_6_1), "r"(_stv8_6_2), "r"(_stv8_6_3), "r"(_stv8_6_4), "r"(_stv8_6_5), "r"(_stv8_6_6), "r"(_stv8_6_7) : "memory");
                    }
                    {
                        unsigned _stv8_7_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_7_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_7_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_7_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_7_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_7_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_7_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_7_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 24) + (0))), "r"(_stv8_7_0), "r"(_stv8_7_1), "r"(_stv8_7_2), "r"(_stv8_7_3), "r"(_stv8_7_4), "r"(_stv8_7_5), "r"(_stv8_7_6), "r"(_stv8_7_7) : "memory");
                    }
                    {
                        unsigned _stv8_8_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_8_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_8_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_8_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_8_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_8_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_8_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_8_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 280) + (0))), "r"(_stv8_8_0), "r"(_stv8_8_1), "r"(_stv8_8_2), "r"(_stv8_8_3), "r"(_stv8_8_4), "r"(_stv8_8_5), "r"(_stv8_8_6), "r"(_stv8_8_7) : "memory");
                    }
                    {
                        unsigned _stv8_9_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_9_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_9_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_9_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_9_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_9_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_9_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_9_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 32) + (0))), "r"(_stv8_9_0), "r"(_stv8_9_1), "r"(_stv8_9_2), "r"(_stv8_9_3), "r"(_stv8_9_4), "r"(_stv8_9_5), "r"(_stv8_9_6), "r"(_stv8_9_7) : "memory");
                    }
                    {
                        unsigned _stv8_10_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_10_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_10_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_10_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_10_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_10_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_10_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_10_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 288) + (0))), "r"(_stv8_10_0), "r"(_stv8_10_1), "r"(_stv8_10_2), "r"(_stv8_10_3), "r"(_stv8_10_4), "r"(_stv8_10_5), "r"(_stv8_10_6), "r"(_stv8_10_7) : "memory");
                    }
                    {
                        unsigned _stv8_11_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_11_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_11_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_11_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_11_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_11_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_11_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_11_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 40) + (0))), "r"(_stv8_11_0), "r"(_stv8_11_1), "r"(_stv8_11_2), "r"(_stv8_11_3), "r"(_stv8_11_4), "r"(_stv8_11_5), "r"(_stv8_11_6), "r"(_stv8_11_7) : "memory");
                    }
                    {
                        unsigned _stv8_12_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_12_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_12_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_12_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_12_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_12_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_12_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_12_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 296) + (0))), "r"(_stv8_12_0), "r"(_stv8_12_1), "r"(_stv8_12_2), "r"(_stv8_12_3), "r"(_stv8_12_4), "r"(_stv8_12_5), "r"(_stv8_12_6), "r"(_stv8_12_7) : "memory");
                    }
                    {
                        unsigned _stv8_13_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_13_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_13_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_13_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_13_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_13_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_13_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_13_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 48) + (0))), "r"(_stv8_13_0), "r"(_stv8_13_1), "r"(_stv8_13_2), "r"(_stv8_13_3), "r"(_stv8_13_4), "r"(_stv8_13_5), "r"(_stv8_13_6), "r"(_stv8_13_7) : "memory");
                    }
                    {
                        unsigned _stv8_14_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_14_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_14_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_14_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_14_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_14_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_14_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_14_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 304) + (0))), "r"(_stv8_14_0), "r"(_stv8_14_1), "r"(_stv8_14_2), "r"(_stv8_14_3), "r"(_stv8_14_4), "r"(_stv8_14_5), "r"(_stv8_14_6), "r"(_stv8_14_7) : "memory");
                    }
                    {
                        unsigned _stv8_15_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_15_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_15_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_15_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_15_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_15_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_15_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_15_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 56) + (0))), "r"(_stv8_15_0), "r"(_stv8_15_1), "r"(_stv8_15_2), "r"(_stv8_15_3), "r"(_stv8_15_4), "r"(_stv8_15_5), "r"(_stv8_15_6), "r"(_stv8_15_7) : "memory");
                    }
                    {
                        unsigned _stv8_16_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_16_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_16_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_16_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_16_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_16_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_16_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_16_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 312) + (0))), "r"(_stv8_16_0), "r"(_stv8_16_1), "r"(_stv8_16_2), "r"(_stv8_16_3), "r"(_stv8_16_4), "r"(_stv8_16_5), "r"(_stv8_16_6), "r"(_stv8_16_7) : "memory");
                    }
                    {
                        unsigned _stv8_17_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_17_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_17_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_17_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_17_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_17_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_17_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_17_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 64) + (0))), "r"(_stv8_17_0), "r"(_stv8_17_1), "r"(_stv8_17_2), "r"(_stv8_17_3), "r"(_stv8_17_4), "r"(_stv8_17_5), "r"(_stv8_17_6), "r"(_stv8_17_7) : "memory");
                    }
                    {
                        unsigned _stv8_18_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_18_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_18_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_18_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_18_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_18_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_18_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_18_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 320) + (0))), "r"(_stv8_18_0), "r"(_stv8_18_1), "r"(_stv8_18_2), "r"(_stv8_18_3), "r"(_stv8_18_4), "r"(_stv8_18_5), "r"(_stv8_18_6), "r"(_stv8_18_7) : "memory");
                    }
                    {
                        unsigned _stv8_19_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_19_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_19_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_19_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_19_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_19_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_19_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_19_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 72) + (0))), "r"(_stv8_19_0), "r"(_stv8_19_1), "r"(_stv8_19_2), "r"(_stv8_19_3), "r"(_stv8_19_4), "r"(_stv8_19_5), "r"(_stv8_19_6), "r"(_stv8_19_7) : "memory");
                    }
                    {
                        unsigned _stv8_20_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_20_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_20_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_20_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_20_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_20_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_20_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_20_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 328) + (0))), "r"(_stv8_20_0), "r"(_stv8_20_1), "r"(_stv8_20_2), "r"(_stv8_20_3), "r"(_stv8_20_4), "r"(_stv8_20_5), "r"(_stv8_20_6), "r"(_stv8_20_7) : "memory");
                    }
                    {
                        unsigned _stv8_21_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_21_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_21_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_21_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_21_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_21_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_21_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_21_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 80) + (0))), "r"(_stv8_21_0), "r"(_stv8_21_1), "r"(_stv8_21_2), "r"(_stv8_21_3), "r"(_stv8_21_4), "r"(_stv8_21_5), "r"(_stv8_21_6), "r"(_stv8_21_7) : "memory");
                    }
                    {
                        unsigned _stv8_22_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_22_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_22_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_22_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_22_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_22_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_22_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_22_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 336) + (0))), "r"(_stv8_22_0), "r"(_stv8_22_1), "r"(_stv8_22_2), "r"(_stv8_22_3), "r"(_stv8_22_4), "r"(_stv8_22_5), "r"(_stv8_22_6), "r"(_stv8_22_7) : "memory");
                    }
                    {
                        unsigned _stv8_23_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_23_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_23_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_23_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_23_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_23_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_23_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_23_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 88) + (0))), "r"(_stv8_23_0), "r"(_stv8_23_1), "r"(_stv8_23_2), "r"(_stv8_23_3), "r"(_stv8_23_4), "r"(_stv8_23_5), "r"(_stv8_23_6), "r"(_stv8_23_7) : "memory");
                    }
                    {
                        unsigned _stv8_24_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_24_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_24_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_24_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_24_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_24_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_24_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_24_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 344) + (0))), "r"(_stv8_24_0), "r"(_stv8_24_1), "r"(_stv8_24_2), "r"(_stv8_24_3), "r"(_stv8_24_4), "r"(_stv8_24_5), "r"(_stv8_24_6), "r"(_stv8_24_7) : "memory");
                    }
                    {
                        unsigned _stv8_25_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_25_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_25_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_25_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_25_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_25_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_25_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_25_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 96) + (0))), "r"(_stv8_25_0), "r"(_stv8_25_1), "r"(_stv8_25_2), "r"(_stv8_25_3), "r"(_stv8_25_4), "r"(_stv8_25_5), "r"(_stv8_25_6), "r"(_stv8_25_7) : "memory");
                    }
                    {
                        unsigned _stv8_26_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_26_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_26_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_26_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_26_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_26_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_26_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_26_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 352) + (0))), "r"(_stv8_26_0), "r"(_stv8_26_1), "r"(_stv8_26_2), "r"(_stv8_26_3), "r"(_stv8_26_4), "r"(_stv8_26_5), "r"(_stv8_26_6), "r"(_stv8_26_7) : "memory");
                    }
                    {
                        unsigned _stv8_27_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_27_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_27_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_27_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_27_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_27_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_27_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_27_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 104) + (0))), "r"(_stv8_27_0), "r"(_stv8_27_1), "r"(_stv8_27_2), "r"(_stv8_27_3), "r"(_stv8_27_4), "r"(_stv8_27_5), "r"(_stv8_27_6), "r"(_stv8_27_7) : "memory");
                    }
                    {
                        unsigned _stv8_28_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_28_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_28_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_28_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_28_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_28_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_28_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_28_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 360) + (0))), "r"(_stv8_28_0), "r"(_stv8_28_1), "r"(_stv8_28_2), "r"(_stv8_28_3), "r"(_stv8_28_4), "r"(_stv8_28_5), "r"(_stv8_28_6), "r"(_stv8_28_7) : "memory");
                    }
                    {
                        unsigned _stv8_29_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_29_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_29_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_29_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_29_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_29_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_29_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_29_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 112) + (0))), "r"(_stv8_29_0), "r"(_stv8_29_1), "r"(_stv8_29_2), "r"(_stv8_29_3), "r"(_stv8_29_4), "r"(_stv8_29_5), "r"(_stv8_29_6), "r"(_stv8_29_7) : "memory");
                    }
                    {
                        unsigned _stv8_30_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_30_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_30_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_30_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_30_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_30_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_30_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_30_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 368) + (0))), "r"(_stv8_30_0), "r"(_stv8_30_1), "r"(_stv8_30_2), "r"(_stv8_30_3), "r"(_stv8_30_4), "r"(_stv8_30_5), "r"(_stv8_30_6), "r"(_stv8_30_7) : "memory");
                    }
                    {
                        unsigned _stv8_31_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_31_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_31_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_31_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_31_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_31_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_31_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_31_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 120) + (0))), "r"(_stv8_31_0), "r"(_stv8_31_1), "r"(_stv8_31_2), "r"(_stv8_31_3), "r"(_stv8_31_4), "r"(_stv8_31_5), "r"(_stv8_31_6), "r"(_stv8_31_7) : "memory");
                    }
                    {
                        unsigned _stv8_32_0 = __float_as_uint(_er_zero[0 + 0]);
                        unsigned _stv8_32_1 = __float_as_uint(_er_zero[0 + 1]);
                        unsigned _stv8_32_2 = __float_as_uint(_er_zero[0 + 2]);
                        unsigned _stv8_32_3 = __float_as_uint(_er_zero[0 + 3]);
                        unsigned _stv8_32_4 = __float_as_uint(_er_zero[0 + 4]);
                        unsigned _stv8_32_5 = __float_as_uint(_er_zero[0 + 5]);
                        unsigned _stv8_32_6 = __float_as_uint(_er_zero[0 + 6]);
                        unsigned _stv8_32_7 = __float_as_uint(_er_zero[0 + 7]);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (out_z + 376) + (0))), "r"(_stv8_32_0), "r"(_stv8_32_1), "r"(_stv8_32_2), "r"(_stv8_32_3), "r"(_stv8_32_4), "r"(_stv8_32_5), "r"(_stv8_32_6), "r"(_stv8_32_7) : "memory");
                    }
                }
            }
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
                if (plan_s[0] == 1) {
                    int pz_stop = plan_s[1];
                    if ((int)w_e >= pz_stop) {
                        int pz_whole = -1;
                        if ((int)w_e == pz_stop) {
                            pz_whole = plan_s[2];
                        }
                        if (pz_whole < 0) {
                            break;
                        }
                        ts_e = (unsigned int)pz_whole;
                    }
                }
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
            int phe_t = plan_s[3];
            int phe_h = plan_s[4];
            if (tail_splits > 1) {
                int nb_teh = 0;
                if (plan_s[0] == 1) {
                    if (phe_t >= 0) {
                        nb_teh = 1;
                    }
                }
                #pragma unroll 1
                for (int u_teh = 0; u_teh < nb_teh; u_teh++) {
                    int hh_te = phe_h;
                    unsigned int tt_e_1 = (unsigned int)phe_t;
                    unsigned int e_uet_1 = tt_e_1 / tiles_per_group_e;
                    unsigned int rem_et_1 = tt_e_1 - e_uet_1 * tiles_per_group_e;
                    unsigned int n_block_et_1 = 0;
                    unsigned int k_block_et_1 = 0;
                    unsigned int rr_n_block_et_1 = (unsigned int)raster_rows;
                    unsigned int nc_n_block_et_1 = rem_et_1 / grid_k_e;
                    unsigned int kr_n_block_et_1 = rem_et_1 / grid_n_e;
                    n_block_et_1 = nc_n_block_et_1 * (1 - rr_n_block_et_1) + (rem_et_1 - kr_n_block_et_1 * grid_n_e) * rr_n_block_et_1;
                    k_block_et_1 = (rem_et_1 - nc_n_block_et_1 * grid_k_e) * (1 - rr_n_block_et_1) + kr_n_block_et_1 * rr_n_block_et_1;
                    int row_nt_1 = (int)n_block_et_1 * BLOCK_N + cta_rank * BLOCK_M + epi_tid;
                    int col0t_1 = (int)k_block_et_1 * TILE_K;
                    int e_kb_te_1 = (int)e_uet_1;
                    int end_te_1 = offs[e_kb_te_1];
                    int prev_te_1 = e_kb_te_1 - 1;
                    if (prev_te_1 < 0) {
                        prev_te_1 = 0;
                    }
                    int start_te_1 = offs[prev_te_1];
                    if (e_kb_te_1 == 0) {
                        start_te_1 = m_begin_e;
                    }
                    int kb_te_1 = (end_te_1 - start_te_1 + (BLOCK_K - 1)) / BLOCK_K;
                    if (kb_te_1 == 0) {
                        kb_te_1 = 1;
                    }
                    int whole_te_1 = 1;
                    if (kb_te_1 > 0) {
                        mbarrier_wait(mainloop_done_addr, _phase_mainloop_done);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float _er_tload_1[16];
                        alignas(8) unsigned int _er_tpack_1[8];
                        int er_rowt_1 = taddr + (unsigned int)(cta_rank * 128 + epi_warp * 32 << 16);
                        int er_out_t_1 = (int)e_uet_1 * stride_e + row_nt_1 * ldc + col0t_1;
                        int er_part_t_1 = 0;
                        int er_col_a_1 = epi_half * 128;
                        int er_col_b_1 = epi_half * 128 + 256;
                        if (hh_te == 0) {
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + er_col_a_1);
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_16 = lane & 1;
                                float ar_lo_128 = _er_tload_1[0];
                                float ar_hi_128 = _er_tload_1[4];
                                float ar_send_128 = ((ar_odd_16 == 0) ? ar_hi_128 : ar_lo_128);
                                float ar_got_128 = __shfl_xor_sync(0xFFFFFFFF, ar_send_128, 1);
                                _er_tload_1[0] = ((ar_odd_16 == 0) ? ar_lo_128 : ar_got_128);
                                _er_tload_1[4] = ((ar_odd_16 == 0) ? ar_got_128 : ar_hi_128);
                                float ar_lo_129 = _er_tload_1[1];
                                float ar_hi_129 = _er_tload_1[5];
                                float ar_send_129 = ((ar_odd_16 == 0) ? ar_hi_129 : ar_lo_129);
                                float ar_got_129 = __shfl_xor_sync(0xFFFFFFFF, ar_send_129, 1);
                                _er_tload_1[1] = ((ar_odd_16 == 0) ? ar_lo_129 : ar_got_129);
                                _er_tload_1[5] = ((ar_odd_16 == 0) ? ar_got_129 : ar_hi_129);
                                float ar_lo_130 = _er_tload_1[2];
                                float ar_hi_130 = _er_tload_1[6];
                                float ar_send_130 = ((ar_odd_16 == 0) ? ar_hi_130 : ar_lo_130);
                                float ar_got_130 = __shfl_xor_sync(0xFFFFFFFF, ar_send_130, 1);
                                _er_tload_1[2] = ((ar_odd_16 == 0) ? ar_lo_130 : ar_got_130);
                                _er_tload_1[6] = ((ar_odd_16 == 0) ? ar_got_130 : ar_hi_130);
                                float ar_lo_131 = _er_tload_1[3];
                                float ar_hi_131 = _er_tload_1[7];
                                float ar_send_131 = ((ar_odd_16 == 0) ? ar_hi_131 : ar_lo_131);
                                float ar_got_131 = __shfl_xor_sync(0xFFFFFFFF, ar_send_131, 1);
                                _er_tload_1[3] = ((ar_odd_16 == 0) ? ar_lo_131 : ar_got_131);
                                _er_tload_1[7] = ((ar_odd_16 == 0) ? ar_got_131 : ar_hi_131);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + er_col_a_1) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + er_col_a_1 + ldc) = _v4;
                                }
                                float ar_lo_132 = _er_tload_1[8];
                                float ar_hi_132 = _er_tload_1[12];
                                float ar_send_132 = ((ar_odd_16 == 0) ? ar_hi_132 : ar_lo_132);
                                float ar_got_132 = __shfl_xor_sync(0xFFFFFFFF, ar_send_132, 1);
                                _er_tload_1[8] = ((ar_odd_16 == 0) ? ar_lo_132 : ar_got_132);
                                _er_tload_1[12] = ((ar_odd_16 == 0) ? ar_got_132 : ar_hi_132);
                                float ar_lo_133 = _er_tload_1[9];
                                float ar_hi_133 = _er_tload_1[13];
                                float ar_send_133 = ((ar_odd_16 == 0) ? ar_hi_133 : ar_lo_133);
                                float ar_got_133 = __shfl_xor_sync(0xFFFFFFFF, ar_send_133, 1);
                                _er_tload_1[9] = ((ar_odd_16 == 0) ? ar_lo_133 : ar_got_133);
                                _er_tload_1[13] = ((ar_odd_16 == 0) ? ar_got_133 : ar_hi_133);
                                float ar_lo_134 = _er_tload_1[10];
                                float ar_hi_134 = _er_tload_1[14];
                                float ar_send_134 = ((ar_odd_16 == 0) ? ar_hi_134 : ar_lo_134);
                                float ar_got_134 = __shfl_xor_sync(0xFFFFFFFF, ar_send_134, 1);
                                _er_tload_1[10] = ((ar_odd_16 == 0) ? ar_lo_134 : ar_got_134);
                                _er_tload_1[14] = ((ar_odd_16 == 0) ? ar_got_134 : ar_hi_134);
                                float ar_lo_135 = _er_tload_1[11];
                                float ar_hi_135 = _er_tload_1[15];
                                float ar_send_135 = ((ar_odd_16 == 0) ? ar_hi_135 : ar_lo_135);
                                float ar_got_135 = __shfl_xor_sync(0xFFFFFFFF, ar_send_135, 1);
                                _er_tload_1[11] = ((ar_odd_16 == 0) ? ar_lo_135 : ar_got_135);
                                _er_tload_1[15] = ((ar_odd_16 == 0) ? ar_got_135 : ar_hi_135);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + er_col_a_1 + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + er_col_a_1 + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + er_col_a_1)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + er_col_a_1 + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + er_col_a_1 + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + er_col_a_1 + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_a_1 + 16));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_17 = lane & 1;
                                float ar_lo_136 = _er_tload_1[0];
                                float ar_hi_136 = _er_tload_1[4];
                                float ar_send_136 = ((ar_odd_17 == 0) ? ar_hi_136 : ar_lo_136);
                                float ar_got_136 = __shfl_xor_sync(0xFFFFFFFF, ar_send_136, 1);
                                _er_tload_1[0] = ((ar_odd_17 == 0) ? ar_lo_136 : ar_got_136);
                                _er_tload_1[4] = ((ar_odd_17 == 0) ? ar_got_136 : ar_hi_136);
                                float ar_lo_137 = _er_tload_1[1];
                                float ar_hi_137 = _er_tload_1[5];
                                float ar_send_137 = ((ar_odd_17 == 0) ? ar_hi_137 : ar_lo_137);
                                float ar_got_137 = __shfl_xor_sync(0xFFFFFFFF, ar_send_137, 1);
                                _er_tload_1[1] = ((ar_odd_17 == 0) ? ar_lo_137 : ar_got_137);
                                _er_tload_1[5] = ((ar_odd_17 == 0) ? ar_got_137 : ar_hi_137);
                                float ar_lo_138 = _er_tload_1[2];
                                float ar_hi_138 = _er_tload_1[6];
                                float ar_send_138 = ((ar_odd_17 == 0) ? ar_hi_138 : ar_lo_138);
                                float ar_got_138 = __shfl_xor_sync(0xFFFFFFFF, ar_send_138, 1);
                                _er_tload_1[2] = ((ar_odd_17 == 0) ? ar_lo_138 : ar_got_138);
                                _er_tload_1[6] = ((ar_odd_17 == 0) ? ar_got_138 : ar_hi_138);
                                float ar_lo_139 = _er_tload_1[3];
                                float ar_hi_139 = _er_tload_1[7];
                                float ar_send_139 = ((ar_odd_17 == 0) ? ar_hi_139 : ar_lo_139);
                                float ar_got_139 = __shfl_xor_sync(0xFFFFFFFF, ar_send_139, 1);
                                _er_tload_1[3] = ((ar_odd_17 == 0) ? ar_lo_139 : ar_got_139);
                                _er_tload_1[7] = ((ar_odd_17 == 0) ? ar_got_139 : ar_hi_139);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 16)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 16) + ldc) = _v4;
                                }
                                float ar_lo_140 = _er_tload_1[8];
                                float ar_hi_140 = _er_tload_1[12];
                                float ar_send_140 = ((ar_odd_17 == 0) ? ar_hi_140 : ar_lo_140);
                                float ar_got_140 = __shfl_xor_sync(0xFFFFFFFF, ar_send_140, 1);
                                _er_tload_1[8] = ((ar_odd_17 == 0) ? ar_lo_140 : ar_got_140);
                                _er_tload_1[12] = ((ar_odd_17 == 0) ? ar_got_140 : ar_hi_140);
                                float ar_lo_141 = _er_tload_1[9];
                                float ar_hi_141 = _er_tload_1[13];
                                float ar_send_141 = ((ar_odd_17 == 0) ? ar_hi_141 : ar_lo_141);
                                float ar_got_141 = __shfl_xor_sync(0xFFFFFFFF, ar_send_141, 1);
                                _er_tload_1[9] = ((ar_odd_17 == 0) ? ar_lo_141 : ar_got_141);
                                _er_tload_1[13] = ((ar_odd_17 == 0) ? ar_got_141 : ar_hi_141);
                                float ar_lo_142 = _er_tload_1[10];
                                float ar_hi_142 = _er_tload_1[14];
                                float ar_send_142 = ((ar_odd_17 == 0) ? ar_hi_142 : ar_lo_142);
                                float ar_got_142 = __shfl_xor_sync(0xFFFFFFFF, ar_send_142, 1);
                                _er_tload_1[10] = ((ar_odd_17 == 0) ? ar_lo_142 : ar_got_142);
                                _er_tload_1[14] = ((ar_odd_17 == 0) ? ar_got_142 : ar_hi_142);
                                float ar_lo_143 = _er_tload_1[11];
                                float ar_hi_143 = _er_tload_1[15];
                                float ar_send_143 = ((ar_odd_17 == 0) ? ar_hi_143 : ar_lo_143);
                                float ar_got_143 = __shfl_xor_sync(0xFFFFFFFF, ar_send_143, 1);
                                _er_tload_1[11] = ((ar_odd_17 == 0) ? ar_lo_143 : ar_got_143);
                                _er_tload_1[15] = ((ar_odd_17 == 0) ? ar_got_143 : ar_hi_143);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 16) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 16) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 16))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 16) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 16) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 16) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_a_1 + 32));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_18 = lane & 1;
                                float ar_lo_144 = _er_tload_1[0];
                                float ar_hi_144 = _er_tload_1[4];
                                float ar_send_144 = ((ar_odd_18 == 0) ? ar_hi_144 : ar_lo_144);
                                float ar_got_144 = __shfl_xor_sync(0xFFFFFFFF, ar_send_144, 1);
                                _er_tload_1[0] = ((ar_odd_18 == 0) ? ar_lo_144 : ar_got_144);
                                _er_tload_1[4] = ((ar_odd_18 == 0) ? ar_got_144 : ar_hi_144);
                                float ar_lo_145 = _er_tload_1[1];
                                float ar_hi_145 = _er_tload_1[5];
                                float ar_send_145 = ((ar_odd_18 == 0) ? ar_hi_145 : ar_lo_145);
                                float ar_got_145 = __shfl_xor_sync(0xFFFFFFFF, ar_send_145, 1);
                                _er_tload_1[1] = ((ar_odd_18 == 0) ? ar_lo_145 : ar_got_145);
                                _er_tload_1[5] = ((ar_odd_18 == 0) ? ar_got_145 : ar_hi_145);
                                float ar_lo_146 = _er_tload_1[2];
                                float ar_hi_146 = _er_tload_1[6];
                                float ar_send_146 = ((ar_odd_18 == 0) ? ar_hi_146 : ar_lo_146);
                                float ar_got_146 = __shfl_xor_sync(0xFFFFFFFF, ar_send_146, 1);
                                _er_tload_1[2] = ((ar_odd_18 == 0) ? ar_lo_146 : ar_got_146);
                                _er_tload_1[6] = ((ar_odd_18 == 0) ? ar_got_146 : ar_hi_146);
                                float ar_lo_147 = _er_tload_1[3];
                                float ar_hi_147 = _er_tload_1[7];
                                float ar_send_147 = ((ar_odd_18 == 0) ? ar_hi_147 : ar_lo_147);
                                float ar_got_147 = __shfl_xor_sync(0xFFFFFFFF, ar_send_147, 1);
                                _er_tload_1[3] = ((ar_odd_18 == 0) ? ar_lo_147 : ar_got_147);
                                _er_tload_1[7] = ((ar_odd_18 == 0) ? ar_got_147 : ar_hi_147);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 32)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 32) + ldc) = _v4;
                                }
                                float ar_lo_148 = _er_tload_1[8];
                                float ar_hi_148 = _er_tload_1[12];
                                float ar_send_148 = ((ar_odd_18 == 0) ? ar_hi_148 : ar_lo_148);
                                float ar_got_148 = __shfl_xor_sync(0xFFFFFFFF, ar_send_148, 1);
                                _er_tload_1[8] = ((ar_odd_18 == 0) ? ar_lo_148 : ar_got_148);
                                _er_tload_1[12] = ((ar_odd_18 == 0) ? ar_got_148 : ar_hi_148);
                                float ar_lo_149 = _er_tload_1[9];
                                float ar_hi_149 = _er_tload_1[13];
                                float ar_send_149 = ((ar_odd_18 == 0) ? ar_hi_149 : ar_lo_149);
                                float ar_got_149 = __shfl_xor_sync(0xFFFFFFFF, ar_send_149, 1);
                                _er_tload_1[9] = ((ar_odd_18 == 0) ? ar_lo_149 : ar_got_149);
                                _er_tload_1[13] = ((ar_odd_18 == 0) ? ar_got_149 : ar_hi_149);
                                float ar_lo_150 = _er_tload_1[10];
                                float ar_hi_150 = _er_tload_1[14];
                                float ar_send_150 = ((ar_odd_18 == 0) ? ar_hi_150 : ar_lo_150);
                                float ar_got_150 = __shfl_xor_sync(0xFFFFFFFF, ar_send_150, 1);
                                _er_tload_1[10] = ((ar_odd_18 == 0) ? ar_lo_150 : ar_got_150);
                                _er_tload_1[14] = ((ar_odd_18 == 0) ? ar_got_150 : ar_hi_150);
                                float ar_lo_151 = _er_tload_1[11];
                                float ar_hi_151 = _er_tload_1[15];
                                float ar_send_151 = ((ar_odd_18 == 0) ? ar_hi_151 : ar_lo_151);
                                float ar_got_151 = __shfl_xor_sync(0xFFFFFFFF, ar_send_151, 1);
                                _er_tload_1[11] = ((ar_odd_18 == 0) ? ar_lo_151 : ar_got_151);
                                _er_tload_1[15] = ((ar_odd_18 == 0) ? ar_got_151 : ar_hi_151);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 32) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 32) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 32))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 32) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 32) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 32) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_a_1 + 48));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_19 = lane & 1;
                                float ar_lo_152 = _er_tload_1[0];
                                float ar_hi_152 = _er_tload_1[4];
                                float ar_send_152 = ((ar_odd_19 == 0) ? ar_hi_152 : ar_lo_152);
                                float ar_got_152 = __shfl_xor_sync(0xFFFFFFFF, ar_send_152, 1);
                                _er_tload_1[0] = ((ar_odd_19 == 0) ? ar_lo_152 : ar_got_152);
                                _er_tload_1[4] = ((ar_odd_19 == 0) ? ar_got_152 : ar_hi_152);
                                float ar_lo_153 = _er_tload_1[1];
                                float ar_hi_153 = _er_tload_1[5];
                                float ar_send_153 = ((ar_odd_19 == 0) ? ar_hi_153 : ar_lo_153);
                                float ar_got_153 = __shfl_xor_sync(0xFFFFFFFF, ar_send_153, 1);
                                _er_tload_1[1] = ((ar_odd_19 == 0) ? ar_lo_153 : ar_got_153);
                                _er_tload_1[5] = ((ar_odd_19 == 0) ? ar_got_153 : ar_hi_153);
                                float ar_lo_154 = _er_tload_1[2];
                                float ar_hi_154 = _er_tload_1[6];
                                float ar_send_154 = ((ar_odd_19 == 0) ? ar_hi_154 : ar_lo_154);
                                float ar_got_154 = __shfl_xor_sync(0xFFFFFFFF, ar_send_154, 1);
                                _er_tload_1[2] = ((ar_odd_19 == 0) ? ar_lo_154 : ar_got_154);
                                _er_tload_1[6] = ((ar_odd_19 == 0) ? ar_got_154 : ar_hi_154);
                                float ar_lo_155 = _er_tload_1[3];
                                float ar_hi_155 = _er_tload_1[7];
                                float ar_send_155 = ((ar_odd_19 == 0) ? ar_hi_155 : ar_lo_155);
                                float ar_got_155 = __shfl_xor_sync(0xFFFFFFFF, ar_send_155, 1);
                                _er_tload_1[3] = ((ar_odd_19 == 0) ? ar_lo_155 : ar_got_155);
                                _er_tload_1[7] = ((ar_odd_19 == 0) ? ar_got_155 : ar_hi_155);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 48)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 48) + ldc) = _v4;
                                }
                                float ar_lo_156 = _er_tload_1[8];
                                float ar_hi_156 = _er_tload_1[12];
                                float ar_send_156 = ((ar_odd_19 == 0) ? ar_hi_156 : ar_lo_156);
                                float ar_got_156 = __shfl_xor_sync(0xFFFFFFFF, ar_send_156, 1);
                                _er_tload_1[8] = ((ar_odd_19 == 0) ? ar_lo_156 : ar_got_156);
                                _er_tload_1[12] = ((ar_odd_19 == 0) ? ar_got_156 : ar_hi_156);
                                float ar_lo_157 = _er_tload_1[9];
                                float ar_hi_157 = _er_tload_1[13];
                                float ar_send_157 = ((ar_odd_19 == 0) ? ar_hi_157 : ar_lo_157);
                                float ar_got_157 = __shfl_xor_sync(0xFFFFFFFF, ar_send_157, 1);
                                _er_tload_1[9] = ((ar_odd_19 == 0) ? ar_lo_157 : ar_got_157);
                                _er_tload_1[13] = ((ar_odd_19 == 0) ? ar_got_157 : ar_hi_157);
                                float ar_lo_158 = _er_tload_1[10];
                                float ar_hi_158 = _er_tload_1[14];
                                float ar_send_158 = ((ar_odd_19 == 0) ? ar_hi_158 : ar_lo_158);
                                float ar_got_158 = __shfl_xor_sync(0xFFFFFFFF, ar_send_158, 1);
                                _er_tload_1[10] = ((ar_odd_19 == 0) ? ar_lo_158 : ar_got_158);
                                _er_tload_1[14] = ((ar_odd_19 == 0) ? ar_got_158 : ar_hi_158);
                                float ar_lo_159 = _er_tload_1[11];
                                float ar_hi_159 = _er_tload_1[15];
                                float ar_send_159 = ((ar_odd_19 == 0) ? ar_hi_159 : ar_lo_159);
                                float ar_got_159 = __shfl_xor_sync(0xFFFFFFFF, ar_send_159, 1);
                                _er_tload_1[11] = ((ar_odd_19 == 0) ? ar_lo_159 : ar_got_159);
                                _er_tload_1[15] = ((ar_odd_19 == 0) ? ar_got_159 : ar_hi_159);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 48) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 48) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 48))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 48) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 48) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 48) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_a_1 + 64));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_20 = lane & 1;
                                float ar_lo_160 = _er_tload_1[0];
                                float ar_hi_160 = _er_tload_1[4];
                                float ar_send_160 = ((ar_odd_20 == 0) ? ar_hi_160 : ar_lo_160);
                                float ar_got_160 = __shfl_xor_sync(0xFFFFFFFF, ar_send_160, 1);
                                _er_tload_1[0] = ((ar_odd_20 == 0) ? ar_lo_160 : ar_got_160);
                                _er_tload_1[4] = ((ar_odd_20 == 0) ? ar_got_160 : ar_hi_160);
                                float ar_lo_161 = _er_tload_1[1];
                                float ar_hi_161 = _er_tload_1[5];
                                float ar_send_161 = ((ar_odd_20 == 0) ? ar_hi_161 : ar_lo_161);
                                float ar_got_161 = __shfl_xor_sync(0xFFFFFFFF, ar_send_161, 1);
                                _er_tload_1[1] = ((ar_odd_20 == 0) ? ar_lo_161 : ar_got_161);
                                _er_tload_1[5] = ((ar_odd_20 == 0) ? ar_got_161 : ar_hi_161);
                                float ar_lo_162 = _er_tload_1[2];
                                float ar_hi_162 = _er_tload_1[6];
                                float ar_send_162 = ((ar_odd_20 == 0) ? ar_hi_162 : ar_lo_162);
                                float ar_got_162 = __shfl_xor_sync(0xFFFFFFFF, ar_send_162, 1);
                                _er_tload_1[2] = ((ar_odd_20 == 0) ? ar_lo_162 : ar_got_162);
                                _er_tload_1[6] = ((ar_odd_20 == 0) ? ar_got_162 : ar_hi_162);
                                float ar_lo_163 = _er_tload_1[3];
                                float ar_hi_163 = _er_tload_1[7];
                                float ar_send_163 = ((ar_odd_20 == 0) ? ar_hi_163 : ar_lo_163);
                                float ar_got_163 = __shfl_xor_sync(0xFFFFFFFF, ar_send_163, 1);
                                _er_tload_1[3] = ((ar_odd_20 == 0) ? ar_lo_163 : ar_got_163);
                                _er_tload_1[7] = ((ar_odd_20 == 0) ? ar_got_163 : ar_hi_163);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 64)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 64) + ldc) = _v4;
                                }
                                float ar_lo_164 = _er_tload_1[8];
                                float ar_hi_164 = _er_tload_1[12];
                                float ar_send_164 = ((ar_odd_20 == 0) ? ar_hi_164 : ar_lo_164);
                                float ar_got_164 = __shfl_xor_sync(0xFFFFFFFF, ar_send_164, 1);
                                _er_tload_1[8] = ((ar_odd_20 == 0) ? ar_lo_164 : ar_got_164);
                                _er_tload_1[12] = ((ar_odd_20 == 0) ? ar_got_164 : ar_hi_164);
                                float ar_lo_165 = _er_tload_1[9];
                                float ar_hi_165 = _er_tload_1[13];
                                float ar_send_165 = ((ar_odd_20 == 0) ? ar_hi_165 : ar_lo_165);
                                float ar_got_165 = __shfl_xor_sync(0xFFFFFFFF, ar_send_165, 1);
                                _er_tload_1[9] = ((ar_odd_20 == 0) ? ar_lo_165 : ar_got_165);
                                _er_tload_1[13] = ((ar_odd_20 == 0) ? ar_got_165 : ar_hi_165);
                                float ar_lo_166 = _er_tload_1[10];
                                float ar_hi_166 = _er_tload_1[14];
                                float ar_send_166 = ((ar_odd_20 == 0) ? ar_hi_166 : ar_lo_166);
                                float ar_got_166 = __shfl_xor_sync(0xFFFFFFFF, ar_send_166, 1);
                                _er_tload_1[10] = ((ar_odd_20 == 0) ? ar_lo_166 : ar_got_166);
                                _er_tload_1[14] = ((ar_odd_20 == 0) ? ar_got_166 : ar_hi_166);
                                float ar_lo_167 = _er_tload_1[11];
                                float ar_hi_167 = _er_tload_1[15];
                                float ar_send_167 = ((ar_odd_20 == 0) ? ar_hi_167 : ar_lo_167);
                                float ar_got_167 = __shfl_xor_sync(0xFFFFFFFF, ar_send_167, 1);
                                _er_tload_1[11] = ((ar_odd_20 == 0) ? ar_lo_167 : ar_got_167);
                                _er_tload_1[15] = ((ar_odd_20 == 0) ? ar_got_167 : ar_hi_167);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 64) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 64) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 64))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 64) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 64) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 64) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_a_1 + 80));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_21 = lane & 1;
                                float ar_lo_168 = _er_tload_1[0];
                                float ar_hi_168 = _er_tload_1[4];
                                float ar_send_168 = ((ar_odd_21 == 0) ? ar_hi_168 : ar_lo_168);
                                float ar_got_168 = __shfl_xor_sync(0xFFFFFFFF, ar_send_168, 1);
                                _er_tload_1[0] = ((ar_odd_21 == 0) ? ar_lo_168 : ar_got_168);
                                _er_tload_1[4] = ((ar_odd_21 == 0) ? ar_got_168 : ar_hi_168);
                                float ar_lo_169 = _er_tload_1[1];
                                float ar_hi_169 = _er_tload_1[5];
                                float ar_send_169 = ((ar_odd_21 == 0) ? ar_hi_169 : ar_lo_169);
                                float ar_got_169 = __shfl_xor_sync(0xFFFFFFFF, ar_send_169, 1);
                                _er_tload_1[1] = ((ar_odd_21 == 0) ? ar_lo_169 : ar_got_169);
                                _er_tload_1[5] = ((ar_odd_21 == 0) ? ar_got_169 : ar_hi_169);
                                float ar_lo_170 = _er_tload_1[2];
                                float ar_hi_170 = _er_tload_1[6];
                                float ar_send_170 = ((ar_odd_21 == 0) ? ar_hi_170 : ar_lo_170);
                                float ar_got_170 = __shfl_xor_sync(0xFFFFFFFF, ar_send_170, 1);
                                _er_tload_1[2] = ((ar_odd_21 == 0) ? ar_lo_170 : ar_got_170);
                                _er_tload_1[6] = ((ar_odd_21 == 0) ? ar_got_170 : ar_hi_170);
                                float ar_lo_171 = _er_tload_1[3];
                                float ar_hi_171 = _er_tload_1[7];
                                float ar_send_171 = ((ar_odd_21 == 0) ? ar_hi_171 : ar_lo_171);
                                float ar_got_171 = __shfl_xor_sync(0xFFFFFFFF, ar_send_171, 1);
                                _er_tload_1[3] = ((ar_odd_21 == 0) ? ar_lo_171 : ar_got_171);
                                _er_tload_1[7] = ((ar_odd_21 == 0) ? ar_got_171 : ar_hi_171);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 80)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 80) + ldc) = _v4;
                                }
                                float ar_lo_172 = _er_tload_1[8];
                                float ar_hi_172 = _er_tload_1[12];
                                float ar_send_172 = ((ar_odd_21 == 0) ? ar_hi_172 : ar_lo_172);
                                float ar_got_172 = __shfl_xor_sync(0xFFFFFFFF, ar_send_172, 1);
                                _er_tload_1[8] = ((ar_odd_21 == 0) ? ar_lo_172 : ar_got_172);
                                _er_tload_1[12] = ((ar_odd_21 == 0) ? ar_got_172 : ar_hi_172);
                                float ar_lo_173 = _er_tload_1[9];
                                float ar_hi_173 = _er_tload_1[13];
                                float ar_send_173 = ((ar_odd_21 == 0) ? ar_hi_173 : ar_lo_173);
                                float ar_got_173 = __shfl_xor_sync(0xFFFFFFFF, ar_send_173, 1);
                                _er_tload_1[9] = ((ar_odd_21 == 0) ? ar_lo_173 : ar_got_173);
                                _er_tload_1[13] = ((ar_odd_21 == 0) ? ar_got_173 : ar_hi_173);
                                float ar_lo_174 = _er_tload_1[10];
                                float ar_hi_174 = _er_tload_1[14];
                                float ar_send_174 = ((ar_odd_21 == 0) ? ar_hi_174 : ar_lo_174);
                                float ar_got_174 = __shfl_xor_sync(0xFFFFFFFF, ar_send_174, 1);
                                _er_tload_1[10] = ((ar_odd_21 == 0) ? ar_lo_174 : ar_got_174);
                                _er_tload_1[14] = ((ar_odd_21 == 0) ? ar_got_174 : ar_hi_174);
                                float ar_lo_175 = _er_tload_1[11];
                                float ar_hi_175 = _er_tload_1[15];
                                float ar_send_175 = ((ar_odd_21 == 0) ? ar_hi_175 : ar_lo_175);
                                float ar_got_175 = __shfl_xor_sync(0xFFFFFFFF, ar_send_175, 1);
                                _er_tload_1[11] = ((ar_odd_21 == 0) ? ar_lo_175 : ar_got_175);
                                _er_tload_1[15] = ((ar_odd_21 == 0) ? ar_got_175 : ar_hi_175);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 80) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 80) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 80))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 80) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 80) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 80) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_a_1 + 96));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_22 = lane & 1;
                                float ar_lo_176 = _er_tload_1[0];
                                float ar_hi_176 = _er_tload_1[4];
                                float ar_send_176 = ((ar_odd_22 == 0) ? ar_hi_176 : ar_lo_176);
                                float ar_got_176 = __shfl_xor_sync(0xFFFFFFFF, ar_send_176, 1);
                                _er_tload_1[0] = ((ar_odd_22 == 0) ? ar_lo_176 : ar_got_176);
                                _er_tload_1[4] = ((ar_odd_22 == 0) ? ar_got_176 : ar_hi_176);
                                float ar_lo_177 = _er_tload_1[1];
                                float ar_hi_177 = _er_tload_1[5];
                                float ar_send_177 = ((ar_odd_22 == 0) ? ar_hi_177 : ar_lo_177);
                                float ar_got_177 = __shfl_xor_sync(0xFFFFFFFF, ar_send_177, 1);
                                _er_tload_1[1] = ((ar_odd_22 == 0) ? ar_lo_177 : ar_got_177);
                                _er_tload_1[5] = ((ar_odd_22 == 0) ? ar_got_177 : ar_hi_177);
                                float ar_lo_178 = _er_tload_1[2];
                                float ar_hi_178 = _er_tload_1[6];
                                float ar_send_178 = ((ar_odd_22 == 0) ? ar_hi_178 : ar_lo_178);
                                float ar_got_178 = __shfl_xor_sync(0xFFFFFFFF, ar_send_178, 1);
                                _er_tload_1[2] = ((ar_odd_22 == 0) ? ar_lo_178 : ar_got_178);
                                _er_tload_1[6] = ((ar_odd_22 == 0) ? ar_got_178 : ar_hi_178);
                                float ar_lo_179 = _er_tload_1[3];
                                float ar_hi_179 = _er_tload_1[7];
                                float ar_send_179 = ((ar_odd_22 == 0) ? ar_hi_179 : ar_lo_179);
                                float ar_got_179 = __shfl_xor_sync(0xFFFFFFFF, ar_send_179, 1);
                                _er_tload_1[3] = ((ar_odd_22 == 0) ? ar_lo_179 : ar_got_179);
                                _er_tload_1[7] = ((ar_odd_22 == 0) ? ar_got_179 : ar_hi_179);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 96)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 96) + ldc) = _v4;
                                }
                                float ar_lo_180 = _er_tload_1[8];
                                float ar_hi_180 = _er_tload_1[12];
                                float ar_send_180 = ((ar_odd_22 == 0) ? ar_hi_180 : ar_lo_180);
                                float ar_got_180 = __shfl_xor_sync(0xFFFFFFFF, ar_send_180, 1);
                                _er_tload_1[8] = ((ar_odd_22 == 0) ? ar_lo_180 : ar_got_180);
                                _er_tload_1[12] = ((ar_odd_22 == 0) ? ar_got_180 : ar_hi_180);
                                float ar_lo_181 = _er_tload_1[9];
                                float ar_hi_181 = _er_tload_1[13];
                                float ar_send_181 = ((ar_odd_22 == 0) ? ar_hi_181 : ar_lo_181);
                                float ar_got_181 = __shfl_xor_sync(0xFFFFFFFF, ar_send_181, 1);
                                _er_tload_1[9] = ((ar_odd_22 == 0) ? ar_lo_181 : ar_got_181);
                                _er_tload_1[13] = ((ar_odd_22 == 0) ? ar_got_181 : ar_hi_181);
                                float ar_lo_182 = _er_tload_1[10];
                                float ar_hi_182 = _er_tload_1[14];
                                float ar_send_182 = ((ar_odd_22 == 0) ? ar_hi_182 : ar_lo_182);
                                float ar_got_182 = __shfl_xor_sync(0xFFFFFFFF, ar_send_182, 1);
                                _er_tload_1[10] = ((ar_odd_22 == 0) ? ar_lo_182 : ar_got_182);
                                _er_tload_1[14] = ((ar_odd_22 == 0) ? ar_got_182 : ar_hi_182);
                                float ar_lo_183 = _er_tload_1[11];
                                float ar_hi_183 = _er_tload_1[15];
                                float ar_send_183 = ((ar_odd_22 == 0) ? ar_hi_183 : ar_lo_183);
                                float ar_got_183 = __shfl_xor_sync(0xFFFFFFFF, ar_send_183, 1);
                                _er_tload_1[11] = ((ar_odd_22 == 0) ? ar_lo_183 : ar_got_183);
                                _er_tload_1[15] = ((ar_odd_22 == 0) ? ar_got_183 : ar_hi_183);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 96) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 96) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 96))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 96) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 96) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 96) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_a_1 + 112));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_23 = lane & 1;
                                float ar_lo_184 = _er_tload_1[0];
                                float ar_hi_184 = _er_tload_1[4];
                                float ar_send_184 = ((ar_odd_23 == 0) ? ar_hi_184 : ar_lo_184);
                                float ar_got_184 = __shfl_xor_sync(0xFFFFFFFF, ar_send_184, 1);
                                _er_tload_1[0] = ((ar_odd_23 == 0) ? ar_lo_184 : ar_got_184);
                                _er_tload_1[4] = ((ar_odd_23 == 0) ? ar_got_184 : ar_hi_184);
                                float ar_lo_185 = _er_tload_1[1];
                                float ar_hi_185 = _er_tload_1[5];
                                float ar_send_185 = ((ar_odd_23 == 0) ? ar_hi_185 : ar_lo_185);
                                float ar_got_185 = __shfl_xor_sync(0xFFFFFFFF, ar_send_185, 1);
                                _er_tload_1[1] = ((ar_odd_23 == 0) ? ar_lo_185 : ar_got_185);
                                _er_tload_1[5] = ((ar_odd_23 == 0) ? ar_got_185 : ar_hi_185);
                                float ar_lo_186 = _er_tload_1[2];
                                float ar_hi_186 = _er_tload_1[6];
                                float ar_send_186 = ((ar_odd_23 == 0) ? ar_hi_186 : ar_lo_186);
                                float ar_got_186 = __shfl_xor_sync(0xFFFFFFFF, ar_send_186, 1);
                                _er_tload_1[2] = ((ar_odd_23 == 0) ? ar_lo_186 : ar_got_186);
                                _er_tload_1[6] = ((ar_odd_23 == 0) ? ar_got_186 : ar_hi_186);
                                float ar_lo_187 = _er_tload_1[3];
                                float ar_hi_187 = _er_tload_1[7];
                                float ar_send_187 = ((ar_odd_23 == 0) ? ar_hi_187 : ar_lo_187);
                                float ar_got_187 = __shfl_xor_sync(0xFFFFFFFF, ar_send_187, 1);
                                _er_tload_1[3] = ((ar_odd_23 == 0) ? ar_lo_187 : ar_got_187);
                                _er_tload_1[7] = ((ar_odd_23 == 0) ? ar_got_187 : ar_hi_187);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 112)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 112) + ldc) = _v4;
                                }
                                float ar_lo_188 = _er_tload_1[8];
                                float ar_hi_188 = _er_tload_1[12];
                                float ar_send_188 = ((ar_odd_23 == 0) ? ar_hi_188 : ar_lo_188);
                                float ar_got_188 = __shfl_xor_sync(0xFFFFFFFF, ar_send_188, 1);
                                _er_tload_1[8] = ((ar_odd_23 == 0) ? ar_lo_188 : ar_got_188);
                                _er_tload_1[12] = ((ar_odd_23 == 0) ? ar_got_188 : ar_hi_188);
                                float ar_lo_189 = _er_tload_1[9];
                                float ar_hi_189 = _er_tload_1[13];
                                float ar_send_189 = ((ar_odd_23 == 0) ? ar_hi_189 : ar_lo_189);
                                float ar_got_189 = __shfl_xor_sync(0xFFFFFFFF, ar_send_189, 1);
                                _er_tload_1[9] = ((ar_odd_23 == 0) ? ar_lo_189 : ar_got_189);
                                _er_tload_1[13] = ((ar_odd_23 == 0) ? ar_got_189 : ar_hi_189);
                                float ar_lo_190 = _er_tload_1[10];
                                float ar_hi_190 = _er_tload_1[14];
                                float ar_send_190 = ((ar_odd_23 == 0) ? ar_hi_190 : ar_lo_190);
                                float ar_got_190 = __shfl_xor_sync(0xFFFFFFFF, ar_send_190, 1);
                                _er_tload_1[10] = ((ar_odd_23 == 0) ? ar_lo_190 : ar_got_190);
                                _er_tload_1[14] = ((ar_odd_23 == 0) ? ar_got_190 : ar_hi_190);
                                float ar_lo_191 = _er_tload_1[11];
                                float ar_hi_191 = _er_tload_1[15];
                                float ar_send_191 = ((ar_odd_23 == 0) ? ar_hi_191 : ar_lo_191);
                                float ar_got_191 = __shfl_xor_sync(0xFFFFFFFF, ar_send_191, 1);
                                _er_tload_1[11] = ((ar_odd_23 == 0) ? ar_lo_191 : ar_got_191);
                                _er_tload_1[15] = ((ar_odd_23 == 0) ? ar_got_191 : ar_hi_191);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 112) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_a_1 + 112) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 112))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 112) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 112) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_a_1 + 112) + 12)) + 0) = _v4;
                                }
                            }
                        }
                        if (elect_sync()) {
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile(
                                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                :: "r"((epi_free0_addr) & 0xFEFFFFFF) : "memory");
                        }
                        if (hh_te == 1) {
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + er_col_b_1);
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_24 = lane & 1;
                                float ar_lo_192 = _er_tload_1[0];
                                float ar_hi_192 = _er_tload_1[4];
                                float ar_send_192 = ((ar_odd_24 == 0) ? ar_hi_192 : ar_lo_192);
                                float ar_got_192 = __shfl_xor_sync(0xFFFFFFFF, ar_send_192, 1);
                                _er_tload_1[0] = ((ar_odd_24 == 0) ? ar_lo_192 : ar_got_192);
                                _er_tload_1[4] = ((ar_odd_24 == 0) ? ar_got_192 : ar_hi_192);
                                float ar_lo_193 = _er_tload_1[1];
                                float ar_hi_193 = _er_tload_1[5];
                                float ar_send_193 = ((ar_odd_24 == 0) ? ar_hi_193 : ar_lo_193);
                                float ar_got_193 = __shfl_xor_sync(0xFFFFFFFF, ar_send_193, 1);
                                _er_tload_1[1] = ((ar_odd_24 == 0) ? ar_lo_193 : ar_got_193);
                                _er_tload_1[5] = ((ar_odd_24 == 0) ? ar_got_193 : ar_hi_193);
                                float ar_lo_194 = _er_tload_1[2];
                                float ar_hi_194 = _er_tload_1[6];
                                float ar_send_194 = ((ar_odd_24 == 0) ? ar_hi_194 : ar_lo_194);
                                float ar_got_194 = __shfl_xor_sync(0xFFFFFFFF, ar_send_194, 1);
                                _er_tload_1[2] = ((ar_odd_24 == 0) ? ar_lo_194 : ar_got_194);
                                _er_tload_1[6] = ((ar_odd_24 == 0) ? ar_got_194 : ar_hi_194);
                                float ar_lo_195 = _er_tload_1[3];
                                float ar_hi_195 = _er_tload_1[7];
                                float ar_send_195 = ((ar_odd_24 == 0) ? ar_hi_195 : ar_lo_195);
                                float ar_got_195 = __shfl_xor_sync(0xFFFFFFFF, ar_send_195, 1);
                                _er_tload_1[3] = ((ar_odd_24 == 0) ? ar_lo_195 : ar_got_195);
                                _er_tload_1[7] = ((ar_odd_24 == 0) ? ar_got_195 : ar_hi_195);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + er_col_b_1) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + er_col_b_1 + ldc) = _v4;
                                }
                                float ar_lo_196 = _er_tload_1[8];
                                float ar_hi_196 = _er_tload_1[12];
                                float ar_send_196 = ((ar_odd_24 == 0) ? ar_hi_196 : ar_lo_196);
                                float ar_got_196 = __shfl_xor_sync(0xFFFFFFFF, ar_send_196, 1);
                                _er_tload_1[8] = ((ar_odd_24 == 0) ? ar_lo_196 : ar_got_196);
                                _er_tload_1[12] = ((ar_odd_24 == 0) ? ar_got_196 : ar_hi_196);
                                float ar_lo_197 = _er_tload_1[9];
                                float ar_hi_197 = _er_tload_1[13];
                                float ar_send_197 = ((ar_odd_24 == 0) ? ar_hi_197 : ar_lo_197);
                                float ar_got_197 = __shfl_xor_sync(0xFFFFFFFF, ar_send_197, 1);
                                _er_tload_1[9] = ((ar_odd_24 == 0) ? ar_lo_197 : ar_got_197);
                                _er_tload_1[13] = ((ar_odd_24 == 0) ? ar_got_197 : ar_hi_197);
                                float ar_lo_198 = _er_tload_1[10];
                                float ar_hi_198 = _er_tload_1[14];
                                float ar_send_198 = ((ar_odd_24 == 0) ? ar_hi_198 : ar_lo_198);
                                float ar_got_198 = __shfl_xor_sync(0xFFFFFFFF, ar_send_198, 1);
                                _er_tload_1[10] = ((ar_odd_24 == 0) ? ar_lo_198 : ar_got_198);
                                _er_tload_1[14] = ((ar_odd_24 == 0) ? ar_got_198 : ar_hi_198);
                                float ar_lo_199 = _er_tload_1[11];
                                float ar_hi_199 = _er_tload_1[15];
                                float ar_send_199 = ((ar_odd_24 == 0) ? ar_hi_199 : ar_lo_199);
                                float ar_got_199 = __shfl_xor_sync(0xFFFFFFFF, ar_send_199, 1);
                                _er_tload_1[11] = ((ar_odd_24 == 0) ? ar_lo_199 : ar_got_199);
                                _er_tload_1[15] = ((ar_odd_24 == 0) ? ar_got_199 : ar_hi_199);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + er_col_b_1 + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + er_col_b_1 + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + er_col_b_1)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + er_col_b_1 + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + er_col_b_1 + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + er_col_b_1 + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_b_1 + 16));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_25 = lane & 1;
                                float ar_lo_200 = _er_tload_1[0];
                                float ar_hi_200 = _er_tload_1[4];
                                float ar_send_200 = ((ar_odd_25 == 0) ? ar_hi_200 : ar_lo_200);
                                float ar_got_200 = __shfl_xor_sync(0xFFFFFFFF, ar_send_200, 1);
                                _er_tload_1[0] = ((ar_odd_25 == 0) ? ar_lo_200 : ar_got_200);
                                _er_tload_1[4] = ((ar_odd_25 == 0) ? ar_got_200 : ar_hi_200);
                                float ar_lo_201 = _er_tload_1[1];
                                float ar_hi_201 = _er_tload_1[5];
                                float ar_send_201 = ((ar_odd_25 == 0) ? ar_hi_201 : ar_lo_201);
                                float ar_got_201 = __shfl_xor_sync(0xFFFFFFFF, ar_send_201, 1);
                                _er_tload_1[1] = ((ar_odd_25 == 0) ? ar_lo_201 : ar_got_201);
                                _er_tload_1[5] = ((ar_odd_25 == 0) ? ar_got_201 : ar_hi_201);
                                float ar_lo_202 = _er_tload_1[2];
                                float ar_hi_202 = _er_tload_1[6];
                                float ar_send_202 = ((ar_odd_25 == 0) ? ar_hi_202 : ar_lo_202);
                                float ar_got_202 = __shfl_xor_sync(0xFFFFFFFF, ar_send_202, 1);
                                _er_tload_1[2] = ((ar_odd_25 == 0) ? ar_lo_202 : ar_got_202);
                                _er_tload_1[6] = ((ar_odd_25 == 0) ? ar_got_202 : ar_hi_202);
                                float ar_lo_203 = _er_tload_1[3];
                                float ar_hi_203 = _er_tload_1[7];
                                float ar_send_203 = ((ar_odd_25 == 0) ? ar_hi_203 : ar_lo_203);
                                float ar_got_203 = __shfl_xor_sync(0xFFFFFFFF, ar_send_203, 1);
                                _er_tload_1[3] = ((ar_odd_25 == 0) ? ar_lo_203 : ar_got_203);
                                _er_tload_1[7] = ((ar_odd_25 == 0) ? ar_got_203 : ar_hi_203);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 16)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 16) + ldc) = _v4;
                                }
                                float ar_lo_204 = _er_tload_1[8];
                                float ar_hi_204 = _er_tload_1[12];
                                float ar_send_204 = ((ar_odd_25 == 0) ? ar_hi_204 : ar_lo_204);
                                float ar_got_204 = __shfl_xor_sync(0xFFFFFFFF, ar_send_204, 1);
                                _er_tload_1[8] = ((ar_odd_25 == 0) ? ar_lo_204 : ar_got_204);
                                _er_tload_1[12] = ((ar_odd_25 == 0) ? ar_got_204 : ar_hi_204);
                                float ar_lo_205 = _er_tload_1[9];
                                float ar_hi_205 = _er_tload_1[13];
                                float ar_send_205 = ((ar_odd_25 == 0) ? ar_hi_205 : ar_lo_205);
                                float ar_got_205 = __shfl_xor_sync(0xFFFFFFFF, ar_send_205, 1);
                                _er_tload_1[9] = ((ar_odd_25 == 0) ? ar_lo_205 : ar_got_205);
                                _er_tload_1[13] = ((ar_odd_25 == 0) ? ar_got_205 : ar_hi_205);
                                float ar_lo_206 = _er_tload_1[10];
                                float ar_hi_206 = _er_tload_1[14];
                                float ar_send_206 = ((ar_odd_25 == 0) ? ar_hi_206 : ar_lo_206);
                                float ar_got_206 = __shfl_xor_sync(0xFFFFFFFF, ar_send_206, 1);
                                _er_tload_1[10] = ((ar_odd_25 == 0) ? ar_lo_206 : ar_got_206);
                                _er_tload_1[14] = ((ar_odd_25 == 0) ? ar_got_206 : ar_hi_206);
                                float ar_lo_207 = _er_tload_1[11];
                                float ar_hi_207 = _er_tload_1[15];
                                float ar_send_207 = ((ar_odd_25 == 0) ? ar_hi_207 : ar_lo_207);
                                float ar_got_207 = __shfl_xor_sync(0xFFFFFFFF, ar_send_207, 1);
                                _er_tload_1[11] = ((ar_odd_25 == 0) ? ar_lo_207 : ar_got_207);
                                _er_tload_1[15] = ((ar_odd_25 == 0) ? ar_got_207 : ar_hi_207);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 16) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 16) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 16))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 16) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 16) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 16) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_b_1 + 32));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_26 = lane & 1;
                                float ar_lo_208 = _er_tload_1[0];
                                float ar_hi_208 = _er_tload_1[4];
                                float ar_send_208 = ((ar_odd_26 == 0) ? ar_hi_208 : ar_lo_208);
                                float ar_got_208 = __shfl_xor_sync(0xFFFFFFFF, ar_send_208, 1);
                                _er_tload_1[0] = ((ar_odd_26 == 0) ? ar_lo_208 : ar_got_208);
                                _er_tload_1[4] = ((ar_odd_26 == 0) ? ar_got_208 : ar_hi_208);
                                float ar_lo_209 = _er_tload_1[1];
                                float ar_hi_209 = _er_tload_1[5];
                                float ar_send_209 = ((ar_odd_26 == 0) ? ar_hi_209 : ar_lo_209);
                                float ar_got_209 = __shfl_xor_sync(0xFFFFFFFF, ar_send_209, 1);
                                _er_tload_1[1] = ((ar_odd_26 == 0) ? ar_lo_209 : ar_got_209);
                                _er_tload_1[5] = ((ar_odd_26 == 0) ? ar_got_209 : ar_hi_209);
                                float ar_lo_210 = _er_tload_1[2];
                                float ar_hi_210 = _er_tload_1[6];
                                float ar_send_210 = ((ar_odd_26 == 0) ? ar_hi_210 : ar_lo_210);
                                float ar_got_210 = __shfl_xor_sync(0xFFFFFFFF, ar_send_210, 1);
                                _er_tload_1[2] = ((ar_odd_26 == 0) ? ar_lo_210 : ar_got_210);
                                _er_tload_1[6] = ((ar_odd_26 == 0) ? ar_got_210 : ar_hi_210);
                                float ar_lo_211 = _er_tload_1[3];
                                float ar_hi_211 = _er_tload_1[7];
                                float ar_send_211 = ((ar_odd_26 == 0) ? ar_hi_211 : ar_lo_211);
                                float ar_got_211 = __shfl_xor_sync(0xFFFFFFFF, ar_send_211, 1);
                                _er_tload_1[3] = ((ar_odd_26 == 0) ? ar_lo_211 : ar_got_211);
                                _er_tload_1[7] = ((ar_odd_26 == 0) ? ar_got_211 : ar_hi_211);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 32)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 32) + ldc) = _v4;
                                }
                                float ar_lo_212 = _er_tload_1[8];
                                float ar_hi_212 = _er_tload_1[12];
                                float ar_send_212 = ((ar_odd_26 == 0) ? ar_hi_212 : ar_lo_212);
                                float ar_got_212 = __shfl_xor_sync(0xFFFFFFFF, ar_send_212, 1);
                                _er_tload_1[8] = ((ar_odd_26 == 0) ? ar_lo_212 : ar_got_212);
                                _er_tload_1[12] = ((ar_odd_26 == 0) ? ar_got_212 : ar_hi_212);
                                float ar_lo_213 = _er_tload_1[9];
                                float ar_hi_213 = _er_tload_1[13];
                                float ar_send_213 = ((ar_odd_26 == 0) ? ar_hi_213 : ar_lo_213);
                                float ar_got_213 = __shfl_xor_sync(0xFFFFFFFF, ar_send_213, 1);
                                _er_tload_1[9] = ((ar_odd_26 == 0) ? ar_lo_213 : ar_got_213);
                                _er_tload_1[13] = ((ar_odd_26 == 0) ? ar_got_213 : ar_hi_213);
                                float ar_lo_214 = _er_tload_1[10];
                                float ar_hi_214 = _er_tload_1[14];
                                float ar_send_214 = ((ar_odd_26 == 0) ? ar_hi_214 : ar_lo_214);
                                float ar_got_214 = __shfl_xor_sync(0xFFFFFFFF, ar_send_214, 1);
                                _er_tload_1[10] = ((ar_odd_26 == 0) ? ar_lo_214 : ar_got_214);
                                _er_tload_1[14] = ((ar_odd_26 == 0) ? ar_got_214 : ar_hi_214);
                                float ar_lo_215 = _er_tload_1[11];
                                float ar_hi_215 = _er_tload_1[15];
                                float ar_send_215 = ((ar_odd_26 == 0) ? ar_hi_215 : ar_lo_215);
                                float ar_got_215 = __shfl_xor_sync(0xFFFFFFFF, ar_send_215, 1);
                                _er_tload_1[11] = ((ar_odd_26 == 0) ? ar_lo_215 : ar_got_215);
                                _er_tload_1[15] = ((ar_odd_26 == 0) ? ar_got_215 : ar_hi_215);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 32) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 32) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 32))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 32) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 32) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 32) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_b_1 + 48));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_27 = lane & 1;
                                float ar_lo_216 = _er_tload_1[0];
                                float ar_hi_216 = _er_tload_1[4];
                                float ar_send_216 = ((ar_odd_27 == 0) ? ar_hi_216 : ar_lo_216);
                                float ar_got_216 = __shfl_xor_sync(0xFFFFFFFF, ar_send_216, 1);
                                _er_tload_1[0] = ((ar_odd_27 == 0) ? ar_lo_216 : ar_got_216);
                                _er_tload_1[4] = ((ar_odd_27 == 0) ? ar_got_216 : ar_hi_216);
                                float ar_lo_217 = _er_tload_1[1];
                                float ar_hi_217 = _er_tload_1[5];
                                float ar_send_217 = ((ar_odd_27 == 0) ? ar_hi_217 : ar_lo_217);
                                float ar_got_217 = __shfl_xor_sync(0xFFFFFFFF, ar_send_217, 1);
                                _er_tload_1[1] = ((ar_odd_27 == 0) ? ar_lo_217 : ar_got_217);
                                _er_tload_1[5] = ((ar_odd_27 == 0) ? ar_got_217 : ar_hi_217);
                                float ar_lo_218 = _er_tload_1[2];
                                float ar_hi_218 = _er_tload_1[6];
                                float ar_send_218 = ((ar_odd_27 == 0) ? ar_hi_218 : ar_lo_218);
                                float ar_got_218 = __shfl_xor_sync(0xFFFFFFFF, ar_send_218, 1);
                                _er_tload_1[2] = ((ar_odd_27 == 0) ? ar_lo_218 : ar_got_218);
                                _er_tload_1[6] = ((ar_odd_27 == 0) ? ar_got_218 : ar_hi_218);
                                float ar_lo_219 = _er_tload_1[3];
                                float ar_hi_219 = _er_tload_1[7];
                                float ar_send_219 = ((ar_odd_27 == 0) ? ar_hi_219 : ar_lo_219);
                                float ar_got_219 = __shfl_xor_sync(0xFFFFFFFF, ar_send_219, 1);
                                _er_tload_1[3] = ((ar_odd_27 == 0) ? ar_lo_219 : ar_got_219);
                                _er_tload_1[7] = ((ar_odd_27 == 0) ? ar_got_219 : ar_hi_219);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 48)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 48) + ldc) = _v4;
                                }
                                float ar_lo_220 = _er_tload_1[8];
                                float ar_hi_220 = _er_tload_1[12];
                                float ar_send_220 = ((ar_odd_27 == 0) ? ar_hi_220 : ar_lo_220);
                                float ar_got_220 = __shfl_xor_sync(0xFFFFFFFF, ar_send_220, 1);
                                _er_tload_1[8] = ((ar_odd_27 == 0) ? ar_lo_220 : ar_got_220);
                                _er_tload_1[12] = ((ar_odd_27 == 0) ? ar_got_220 : ar_hi_220);
                                float ar_lo_221 = _er_tload_1[9];
                                float ar_hi_221 = _er_tload_1[13];
                                float ar_send_221 = ((ar_odd_27 == 0) ? ar_hi_221 : ar_lo_221);
                                float ar_got_221 = __shfl_xor_sync(0xFFFFFFFF, ar_send_221, 1);
                                _er_tload_1[9] = ((ar_odd_27 == 0) ? ar_lo_221 : ar_got_221);
                                _er_tload_1[13] = ((ar_odd_27 == 0) ? ar_got_221 : ar_hi_221);
                                float ar_lo_222 = _er_tload_1[10];
                                float ar_hi_222 = _er_tload_1[14];
                                float ar_send_222 = ((ar_odd_27 == 0) ? ar_hi_222 : ar_lo_222);
                                float ar_got_222 = __shfl_xor_sync(0xFFFFFFFF, ar_send_222, 1);
                                _er_tload_1[10] = ((ar_odd_27 == 0) ? ar_lo_222 : ar_got_222);
                                _er_tload_1[14] = ((ar_odd_27 == 0) ? ar_got_222 : ar_hi_222);
                                float ar_lo_223 = _er_tload_1[11];
                                float ar_hi_223 = _er_tload_1[15];
                                float ar_send_223 = ((ar_odd_27 == 0) ? ar_hi_223 : ar_lo_223);
                                float ar_got_223 = __shfl_xor_sync(0xFFFFFFFF, ar_send_223, 1);
                                _er_tload_1[11] = ((ar_odd_27 == 0) ? ar_lo_223 : ar_got_223);
                                _er_tload_1[15] = ((ar_odd_27 == 0) ? ar_got_223 : ar_hi_223);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 48) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 48) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 48))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 48) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 48) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 48) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_b_1 + 64));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_28 = lane & 1;
                                float ar_lo_224 = _er_tload_1[0];
                                float ar_hi_224 = _er_tload_1[4];
                                float ar_send_224 = ((ar_odd_28 == 0) ? ar_hi_224 : ar_lo_224);
                                float ar_got_224 = __shfl_xor_sync(0xFFFFFFFF, ar_send_224, 1);
                                _er_tload_1[0] = ((ar_odd_28 == 0) ? ar_lo_224 : ar_got_224);
                                _er_tload_1[4] = ((ar_odd_28 == 0) ? ar_got_224 : ar_hi_224);
                                float ar_lo_225 = _er_tload_1[1];
                                float ar_hi_225 = _er_tload_1[5];
                                float ar_send_225 = ((ar_odd_28 == 0) ? ar_hi_225 : ar_lo_225);
                                float ar_got_225 = __shfl_xor_sync(0xFFFFFFFF, ar_send_225, 1);
                                _er_tload_1[1] = ((ar_odd_28 == 0) ? ar_lo_225 : ar_got_225);
                                _er_tload_1[5] = ((ar_odd_28 == 0) ? ar_got_225 : ar_hi_225);
                                float ar_lo_226 = _er_tload_1[2];
                                float ar_hi_226 = _er_tload_1[6];
                                float ar_send_226 = ((ar_odd_28 == 0) ? ar_hi_226 : ar_lo_226);
                                float ar_got_226 = __shfl_xor_sync(0xFFFFFFFF, ar_send_226, 1);
                                _er_tload_1[2] = ((ar_odd_28 == 0) ? ar_lo_226 : ar_got_226);
                                _er_tload_1[6] = ((ar_odd_28 == 0) ? ar_got_226 : ar_hi_226);
                                float ar_lo_227 = _er_tload_1[3];
                                float ar_hi_227 = _er_tload_1[7];
                                float ar_send_227 = ((ar_odd_28 == 0) ? ar_hi_227 : ar_lo_227);
                                float ar_got_227 = __shfl_xor_sync(0xFFFFFFFF, ar_send_227, 1);
                                _er_tload_1[3] = ((ar_odd_28 == 0) ? ar_lo_227 : ar_got_227);
                                _er_tload_1[7] = ((ar_odd_28 == 0) ? ar_got_227 : ar_hi_227);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 64)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 64) + ldc) = _v4;
                                }
                                float ar_lo_228 = _er_tload_1[8];
                                float ar_hi_228 = _er_tload_1[12];
                                float ar_send_228 = ((ar_odd_28 == 0) ? ar_hi_228 : ar_lo_228);
                                float ar_got_228 = __shfl_xor_sync(0xFFFFFFFF, ar_send_228, 1);
                                _er_tload_1[8] = ((ar_odd_28 == 0) ? ar_lo_228 : ar_got_228);
                                _er_tload_1[12] = ((ar_odd_28 == 0) ? ar_got_228 : ar_hi_228);
                                float ar_lo_229 = _er_tload_1[9];
                                float ar_hi_229 = _er_tload_1[13];
                                float ar_send_229 = ((ar_odd_28 == 0) ? ar_hi_229 : ar_lo_229);
                                float ar_got_229 = __shfl_xor_sync(0xFFFFFFFF, ar_send_229, 1);
                                _er_tload_1[9] = ((ar_odd_28 == 0) ? ar_lo_229 : ar_got_229);
                                _er_tload_1[13] = ((ar_odd_28 == 0) ? ar_got_229 : ar_hi_229);
                                float ar_lo_230 = _er_tload_1[10];
                                float ar_hi_230 = _er_tload_1[14];
                                float ar_send_230 = ((ar_odd_28 == 0) ? ar_hi_230 : ar_lo_230);
                                float ar_got_230 = __shfl_xor_sync(0xFFFFFFFF, ar_send_230, 1);
                                _er_tload_1[10] = ((ar_odd_28 == 0) ? ar_lo_230 : ar_got_230);
                                _er_tload_1[14] = ((ar_odd_28 == 0) ? ar_got_230 : ar_hi_230);
                                float ar_lo_231 = _er_tload_1[11];
                                float ar_hi_231 = _er_tload_1[15];
                                float ar_send_231 = ((ar_odd_28 == 0) ? ar_hi_231 : ar_lo_231);
                                float ar_got_231 = __shfl_xor_sync(0xFFFFFFFF, ar_send_231, 1);
                                _er_tload_1[11] = ((ar_odd_28 == 0) ? ar_lo_231 : ar_got_231);
                                _er_tload_1[15] = ((ar_odd_28 == 0) ? ar_got_231 : ar_hi_231);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 64) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 64) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 64))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 64) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 64) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 64) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_b_1 + 80));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_29 = lane & 1;
                                float ar_lo_232 = _er_tload_1[0];
                                float ar_hi_232 = _er_tload_1[4];
                                float ar_send_232 = ((ar_odd_29 == 0) ? ar_hi_232 : ar_lo_232);
                                float ar_got_232 = __shfl_xor_sync(0xFFFFFFFF, ar_send_232, 1);
                                _er_tload_1[0] = ((ar_odd_29 == 0) ? ar_lo_232 : ar_got_232);
                                _er_tload_1[4] = ((ar_odd_29 == 0) ? ar_got_232 : ar_hi_232);
                                float ar_lo_233 = _er_tload_1[1];
                                float ar_hi_233 = _er_tload_1[5];
                                float ar_send_233 = ((ar_odd_29 == 0) ? ar_hi_233 : ar_lo_233);
                                float ar_got_233 = __shfl_xor_sync(0xFFFFFFFF, ar_send_233, 1);
                                _er_tload_1[1] = ((ar_odd_29 == 0) ? ar_lo_233 : ar_got_233);
                                _er_tload_1[5] = ((ar_odd_29 == 0) ? ar_got_233 : ar_hi_233);
                                float ar_lo_234 = _er_tload_1[2];
                                float ar_hi_234 = _er_tload_1[6];
                                float ar_send_234 = ((ar_odd_29 == 0) ? ar_hi_234 : ar_lo_234);
                                float ar_got_234 = __shfl_xor_sync(0xFFFFFFFF, ar_send_234, 1);
                                _er_tload_1[2] = ((ar_odd_29 == 0) ? ar_lo_234 : ar_got_234);
                                _er_tload_1[6] = ((ar_odd_29 == 0) ? ar_got_234 : ar_hi_234);
                                float ar_lo_235 = _er_tload_1[3];
                                float ar_hi_235 = _er_tload_1[7];
                                float ar_send_235 = ((ar_odd_29 == 0) ? ar_hi_235 : ar_lo_235);
                                float ar_got_235 = __shfl_xor_sync(0xFFFFFFFF, ar_send_235, 1);
                                _er_tload_1[3] = ((ar_odd_29 == 0) ? ar_lo_235 : ar_got_235);
                                _er_tload_1[7] = ((ar_odd_29 == 0) ? ar_got_235 : ar_hi_235);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 80)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 80) + ldc) = _v4;
                                }
                                float ar_lo_236 = _er_tload_1[8];
                                float ar_hi_236 = _er_tload_1[12];
                                float ar_send_236 = ((ar_odd_29 == 0) ? ar_hi_236 : ar_lo_236);
                                float ar_got_236 = __shfl_xor_sync(0xFFFFFFFF, ar_send_236, 1);
                                _er_tload_1[8] = ((ar_odd_29 == 0) ? ar_lo_236 : ar_got_236);
                                _er_tload_1[12] = ((ar_odd_29 == 0) ? ar_got_236 : ar_hi_236);
                                float ar_lo_237 = _er_tload_1[9];
                                float ar_hi_237 = _er_tload_1[13];
                                float ar_send_237 = ((ar_odd_29 == 0) ? ar_hi_237 : ar_lo_237);
                                float ar_got_237 = __shfl_xor_sync(0xFFFFFFFF, ar_send_237, 1);
                                _er_tload_1[9] = ((ar_odd_29 == 0) ? ar_lo_237 : ar_got_237);
                                _er_tload_1[13] = ((ar_odd_29 == 0) ? ar_got_237 : ar_hi_237);
                                float ar_lo_238 = _er_tload_1[10];
                                float ar_hi_238 = _er_tload_1[14];
                                float ar_send_238 = ((ar_odd_29 == 0) ? ar_hi_238 : ar_lo_238);
                                float ar_got_238 = __shfl_xor_sync(0xFFFFFFFF, ar_send_238, 1);
                                _er_tload_1[10] = ((ar_odd_29 == 0) ? ar_lo_238 : ar_got_238);
                                _er_tload_1[14] = ((ar_odd_29 == 0) ? ar_got_238 : ar_hi_238);
                                float ar_lo_239 = _er_tload_1[11];
                                float ar_hi_239 = _er_tload_1[15];
                                float ar_send_239 = ((ar_odd_29 == 0) ? ar_hi_239 : ar_lo_239);
                                float ar_got_239 = __shfl_xor_sync(0xFFFFFFFF, ar_send_239, 1);
                                _er_tload_1[11] = ((ar_odd_29 == 0) ? ar_lo_239 : ar_got_239);
                                _er_tload_1[15] = ((ar_odd_29 == 0) ? ar_got_239 : ar_hi_239);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 80) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 80) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 80))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 80) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 80) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 80) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_b_1 + 96));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_30 = lane & 1;
                                float ar_lo_240 = _er_tload_1[0];
                                float ar_hi_240 = _er_tload_1[4];
                                float ar_send_240 = ((ar_odd_30 == 0) ? ar_hi_240 : ar_lo_240);
                                float ar_got_240 = __shfl_xor_sync(0xFFFFFFFF, ar_send_240, 1);
                                _er_tload_1[0] = ((ar_odd_30 == 0) ? ar_lo_240 : ar_got_240);
                                _er_tload_1[4] = ((ar_odd_30 == 0) ? ar_got_240 : ar_hi_240);
                                float ar_lo_241 = _er_tload_1[1];
                                float ar_hi_241 = _er_tload_1[5];
                                float ar_send_241 = ((ar_odd_30 == 0) ? ar_hi_241 : ar_lo_241);
                                float ar_got_241 = __shfl_xor_sync(0xFFFFFFFF, ar_send_241, 1);
                                _er_tload_1[1] = ((ar_odd_30 == 0) ? ar_lo_241 : ar_got_241);
                                _er_tload_1[5] = ((ar_odd_30 == 0) ? ar_got_241 : ar_hi_241);
                                float ar_lo_242 = _er_tload_1[2];
                                float ar_hi_242 = _er_tload_1[6];
                                float ar_send_242 = ((ar_odd_30 == 0) ? ar_hi_242 : ar_lo_242);
                                float ar_got_242 = __shfl_xor_sync(0xFFFFFFFF, ar_send_242, 1);
                                _er_tload_1[2] = ((ar_odd_30 == 0) ? ar_lo_242 : ar_got_242);
                                _er_tload_1[6] = ((ar_odd_30 == 0) ? ar_got_242 : ar_hi_242);
                                float ar_lo_243 = _er_tload_1[3];
                                float ar_hi_243 = _er_tload_1[7];
                                float ar_send_243 = ((ar_odd_30 == 0) ? ar_hi_243 : ar_lo_243);
                                float ar_got_243 = __shfl_xor_sync(0xFFFFFFFF, ar_send_243, 1);
                                _er_tload_1[3] = ((ar_odd_30 == 0) ? ar_lo_243 : ar_got_243);
                                _er_tload_1[7] = ((ar_odd_30 == 0) ? ar_got_243 : ar_hi_243);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 96)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 96) + ldc) = _v4;
                                }
                                float ar_lo_244 = _er_tload_1[8];
                                float ar_hi_244 = _er_tload_1[12];
                                float ar_send_244 = ((ar_odd_30 == 0) ? ar_hi_244 : ar_lo_244);
                                float ar_got_244 = __shfl_xor_sync(0xFFFFFFFF, ar_send_244, 1);
                                _er_tload_1[8] = ((ar_odd_30 == 0) ? ar_lo_244 : ar_got_244);
                                _er_tload_1[12] = ((ar_odd_30 == 0) ? ar_got_244 : ar_hi_244);
                                float ar_lo_245 = _er_tload_1[9];
                                float ar_hi_245 = _er_tload_1[13];
                                float ar_send_245 = ((ar_odd_30 == 0) ? ar_hi_245 : ar_lo_245);
                                float ar_got_245 = __shfl_xor_sync(0xFFFFFFFF, ar_send_245, 1);
                                _er_tload_1[9] = ((ar_odd_30 == 0) ? ar_lo_245 : ar_got_245);
                                _er_tload_1[13] = ((ar_odd_30 == 0) ? ar_got_245 : ar_hi_245);
                                float ar_lo_246 = _er_tload_1[10];
                                float ar_hi_246 = _er_tload_1[14];
                                float ar_send_246 = ((ar_odd_30 == 0) ? ar_hi_246 : ar_lo_246);
                                float ar_got_246 = __shfl_xor_sync(0xFFFFFFFF, ar_send_246, 1);
                                _er_tload_1[10] = ((ar_odd_30 == 0) ? ar_lo_246 : ar_got_246);
                                _er_tload_1[14] = ((ar_odd_30 == 0) ? ar_got_246 : ar_hi_246);
                                float ar_lo_247 = _er_tload_1[11];
                                float ar_hi_247 = _er_tload_1[15];
                                float ar_send_247 = ((ar_odd_30 == 0) ? ar_hi_247 : ar_lo_247);
                                float ar_got_247 = __shfl_xor_sync(0xFFFFFFFF, ar_send_247, 1);
                                _er_tload_1[11] = ((ar_odd_30 == 0) ? ar_lo_247 : ar_got_247);
                                _er_tload_1[15] = ((ar_odd_30 == 0) ? ar_got_247 : ar_hi_247);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 96) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 96) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 96))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 96) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 96) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 96) + 12)) + 0) = _v4;
                                }
                            }
                            tmem_ld_x16(&_er_tload_1[0], er_rowt_1 + (er_col_b_1 + 112));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (whole_te_1 == 1) {
                                int ar_odd_31 = lane & 1;
                                float ar_lo_248 = _er_tload_1[0];
                                float ar_hi_248 = _er_tload_1[4];
                                float ar_send_248 = ((ar_odd_31 == 0) ? ar_hi_248 : ar_lo_248);
                                float ar_got_248 = __shfl_xor_sync(0xFFFFFFFF, ar_send_248, 1);
                                _er_tload_1[0] = ((ar_odd_31 == 0) ? ar_lo_248 : ar_got_248);
                                _er_tload_1[4] = ((ar_odd_31 == 0) ? ar_got_248 : ar_hi_248);
                                float ar_lo_249 = _er_tload_1[1];
                                float ar_hi_249 = _er_tload_1[5];
                                float ar_send_249 = ((ar_odd_31 == 0) ? ar_hi_249 : ar_lo_249);
                                float ar_got_249 = __shfl_xor_sync(0xFFFFFFFF, ar_send_249, 1);
                                _er_tload_1[1] = ((ar_odd_31 == 0) ? ar_lo_249 : ar_got_249);
                                _er_tload_1[5] = ((ar_odd_31 == 0) ? ar_got_249 : ar_hi_249);
                                float ar_lo_250 = _er_tload_1[2];
                                float ar_hi_250 = _er_tload_1[6];
                                float ar_send_250 = ((ar_odd_31 == 0) ? ar_hi_250 : ar_lo_250);
                                float ar_got_250 = __shfl_xor_sync(0xFFFFFFFF, ar_send_250, 1);
                                _er_tload_1[2] = ((ar_odd_31 == 0) ? ar_lo_250 : ar_got_250);
                                _er_tload_1[6] = ((ar_odd_31 == 0) ? ar_got_250 : ar_hi_250);
                                float ar_lo_251 = _er_tload_1[3];
                                float ar_hi_251 = _er_tload_1[7];
                                float ar_send_251 = ((ar_odd_31 == 0) ? ar_hi_251 : ar_lo_251);
                                float ar_got_251 = __shfl_xor_sync(0xFFFFFFFF, ar_send_251, 1);
                                _er_tload_1[3] = ((ar_odd_31 == 0) ? ar_lo_251 : ar_got_251);
                                _er_tload_1[7] = ((ar_odd_31 == 0) ? ar_got_251 : ar_hi_251);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 112)) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 112) + ldc) = _v4;
                                }
                                float ar_lo_252 = _er_tload_1[8];
                                float ar_hi_252 = _er_tload_1[12];
                                float ar_send_252 = ((ar_odd_31 == 0) ? ar_hi_252 : ar_lo_252);
                                float ar_got_252 = __shfl_xor_sync(0xFFFFFFFF, ar_send_252, 1);
                                _er_tload_1[8] = ((ar_odd_31 == 0) ? ar_lo_252 : ar_got_252);
                                _er_tload_1[12] = ((ar_odd_31 == 0) ? ar_got_252 : ar_hi_252);
                                float ar_lo_253 = _er_tload_1[9];
                                float ar_hi_253 = _er_tload_1[13];
                                float ar_send_253 = ((ar_odd_31 == 0) ? ar_hi_253 : ar_lo_253);
                                float ar_got_253 = __shfl_xor_sync(0xFFFFFFFF, ar_send_253, 1);
                                _er_tload_1[9] = ((ar_odd_31 == 0) ? ar_lo_253 : ar_got_253);
                                _er_tload_1[13] = ((ar_odd_31 == 0) ? ar_got_253 : ar_hi_253);
                                float ar_lo_254 = _er_tload_1[10];
                                float ar_hi_254 = _er_tload_1[14];
                                float ar_send_254 = ((ar_odd_31 == 0) ? ar_hi_254 : ar_lo_254);
                                float ar_got_254 = __shfl_xor_sync(0xFFFFFFFF, ar_send_254, 1);
                                _er_tload_1[10] = ((ar_odd_31 == 0) ? ar_lo_254 : ar_got_254);
                                _er_tload_1[14] = ((ar_odd_31 == 0) ? ar_got_254 : ar_hi_254);
                                float ar_lo_255 = _er_tload_1[11];
                                float ar_hi_255 = _er_tload_1[15];
                                float ar_send_255 = ((ar_odd_31 == 0) ? ar_hi_255 : ar_lo_255);
                                float ar_got_255 = __shfl_xor_sync(0xFFFFFFFF, ar_send_255, 1);
                                _er_tload_1[11] = ((ar_odd_31 == 0) ? ar_lo_255 : ar_got_255);
                                _er_tload_1[15] = ((ar_odd_31 == 0) ? ar_got_255 : ar_hi_255);
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 112) + 8) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>(C + er_out_t_1 + (lane & 1) * (4 - ldc) + (er_col_b_1 + 112) + (8 + ldc)) = _v4;
                                }
                            }
                            if (whole_te_1 == 0) {
                                {
                                    float4 _v4 = make_float4(_er_tload_1[0 + 0], _er_tload_1[0 + 1], _er_tload_1[0 + 2], _er_tload_1[0 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 112))) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[4 + 0], _er_tload_1[4 + 1], _er_tload_1[4 + 2], _er_tload_1[4 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 112) + 4)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[8 + 0], _er_tload_1[8 + 1], _er_tload_1[8 + 2], _er_tload_1[8 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 112) + 8)) + 0) = _v4;
                                }
                                {
                                    float4 _v4 = make_float4(_er_tload_1[12 + 0], _er_tload_1[12 + 1], _er_tload_1[12 + 2], _er_tload_1[12 + 3]);
                                    *reinterpret_cast<float4*>((partials + (er_part_t_1 + (er_col_b_1 + 112) + 12)) + 0) = _v4;
                                }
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
