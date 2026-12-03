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

__device__ __forceinline__ void mbarrier_wait_cluster_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_CLUSTER_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE_CLUSTER_HINT;\n\t"
        "bra.uni LAB_WAIT_CLUSTER_HINT;\n\t"
        "DONE_CLUSTER_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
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
kernel_cake_moe_grouped_gemm_8ca0902085eec3278fe9_lead(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, __nv_bfloat16* __restrict__ C, int* __restrict__ offs, int* __restrict__ m_begin, uint8_t* __restrict__ tensormap_workspace, float* __restrict__ partials, int tail_splits, int raster_rows, int num_groups, int sum_m, int N, int K, int ldc, int stride_e, unsigned int* __restrict__ sched)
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
    #define work_full_addr (mbar_base + 88)
    #define work_empty_addr (mbar_base + 120)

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
    unsigned int* work_ring = reinterpret_cast<unsigned int*>(smem_raw + 197632);
    const int work_ring_addr = smem + 197632;

    // Mbarrier init (19 barriers at smem_raw[0..152))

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
            // --- pipeline 'work_pipe' ---
            // work_full: 4 barriers, init_count=1
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            mbarrier_init(smem + 112, 1);
            // work_empty: 4 barriers, init_count=546
            mbarrier_init(smem + 120, 546);
            mbarrier_init(smem + 128, 546);
            mbarrier_init(smem + 136, 546);
            mbarrier_init(smem + 144, 546);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 152);
    if (warp == 0) {
        int _tmem_hold = smem + 152;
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
            unsigned int work_stage = 0;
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
            unsigned int _phase_work_empty = 1;
            unsigned int _phase_work_full = 0;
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
                unsigned int q_end = 0;
                if (cta_rank == 0) {
                    mbarrier_wait_cluster_hint(work_empty_addr + (work_stage) * 8, _phase_work_empty, 10000000);
                    unsigned int _q_old = atomicAdd(&sched[0], 1);
                    work_ring[work_stage * 4] = _q_old;
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                        "}"
                        :: "r"(work_full_addr + (work_stage) * 8), "r"(1), "r"((uint32_t)(4)) : "memory");
                    uint32_t _cluster_mapa_0;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_cluster_mapa_0) : "r"(work_ring_addr + work_stage * 16), "r"(1));
                    uint32_t _mbar_peer_1;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_1) : "r"(work_full_addr + (work_stage) * 8), "r"(1));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                        :: "r"(_cluster_mapa_0), "r"(_q_old), "r"(_mbar_peer_1) : "memory");
                    mbarrier_arrive(work_full_addr + (work_stage) * 8);
                    unsigned int q_ticket = _q_old;
                    unsigned int q_first = q_ticket;
                    if (q_first >= reg_end) {
                        q_end = 1;
                    }
                }
                #pragma unroll 1
                for (unsigned int t = 0; t < reg_end + 1; t++) {
                    unsigned int w = t / num_clusters_u;
                    unsigned int p = t - w * num_clusters_u;
                    if (w % 2 == 1) {
                        if (w < full_waves) {
                            p = num_clusters_u - 1 - p;
                        }
                    }
                    unsigned int ts = w * num_clusters_u + p;
                    mbarrier_wait(work_full_addr + (work_stage) * 8, _phase_work_full);
                    unsigned int q_tk = work_ring[work_stage * 4];
                    if (cta_rank != 0) {
#if __CUDA_ARCH__ == 1030
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
#endif
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
#if __CUDA_ARCH__ == 1030
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
#else
                            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
#endif
                            "}"
                            :: "r"(work_empty_addr + (work_stage) * 8), "r"(0) : "memory");
                    } else {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(work_empty_addr + (work_stage) * 8), "r"(0) : "memory");
                    }
                    work_stage += 1;
                    if (work_stage == 4) { work_stage = 0; _phase_work_empty ^= 1; _phase_work_full ^= 1; }
                    if (cta_rank == 0) {
                        if (q_end == 0) {
                            mbarrier_wait_cluster_hint(work_empty_addr + (work_stage) * 8, _phase_work_empty, 10000000);
                            unsigned int _q_old_1 = atomicAdd(&sched[0], 1);
                            work_ring[work_stage * 4] = _q_old_1;
                            asm volatile(
                                "{\n\t"
                                ".reg .b32 remAddr32;\n\t"
                                "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                                "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                                "}"
                                :: "r"(work_full_addr + (work_stage) * 8), "r"(1), "r"((uint32_t)(4)) : "memory");
                            uint32_t _cluster_mapa_2;
                            asm volatile(
                                "mapa.shared::cluster.u32 %0, %1, %2;"
                                : "=r"(_cluster_mapa_2) : "r"(work_ring_addr + work_stage * 16), "r"(1));
                            uint32_t _mbar_peer_3;
                            asm(
                                "mapa.shared::cluster.u32 %0, %1, %2;"
                                : "=r"(_mbar_peer_3) : "r"(work_full_addr + (work_stage) * 8), "r"(1));
                            asm volatile(
                                "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                                :: "r"(_cluster_mapa_2), "r"(_q_old_1), "r"(_mbar_peer_3) : "memory");
                            mbarrier_arrive(work_full_addr + (work_stage) * 8);
                            unsigned int q_ticket_1 = _q_old_1;
                            unsigned int q_next = q_ticket_1;
                            if (q_next >= reg_end) {
                                q_end = 1;
                            }
                        }
                    }
                    if (q_tk >= reg_end) {
                        break;
                    }
                    ts = q_tk;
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
                #pragma unroll
                for (int _ = 0; _ < 4; _++) {
                    mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
                    load_stage += 1;
                    if (load_stage == 4) { load_stage = 0; _phase_mma_done ^= 1; }
                }
                if (cta_rank == 0) {
                    __threadfence();
                    unsigned int q_retired = atomicAdd(&sched[1], 1);
                    if (q_retired == (unsigned int)num_clusters - 1) {
                        __threadfence();
                        sched[0] = 0;
                        sched[1] = 0;
                    }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            unsigned int mma_tma_stage = 0;
            unsigned int work_stage_m = 0;
            unsigned int grid_n_m = (unsigned int)(N / BLOCK_N);
            unsigned int grid_k_m = (unsigned int)(K / TILE_K);
            unsigned int tiles_per_group_m = grid_n_m * grid_k_m;
            unsigned int total_tiles_m = (unsigned int)num_groups * tiles_per_group_m;
            unsigned int num_clusters_m = (unsigned int)num_clusters;
            unsigned int cluster_m = (unsigned int)cluster_id;
            unsigned int _phase_work_full_1 = 0;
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
                for (unsigned int t_m = 0; t_m < reg_end_m + 1; t_m++) {
                    unsigned int w_m = t_m / num_clusters_m;
                    unsigned int p_m = t_m - w_m * num_clusters_m;
                    if (w_m % 2 == 1) {
                        if (w_m < full_waves_m) {
                            p_m = num_clusters_m - 1 - p_m;
                        }
                    }
                    unsigned int ts_m = w_m * num_clusters_m + p_m;
                    mbarrier_wait(work_full_addr + (work_stage_m) * 8, _phase_work_full_1);
                    unsigned int q_tkm = work_ring[work_stage_m * 4];
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (work_stage_m) * 8), "r"(0) : "memory");
                    work_stage_m += 1;
                    if (work_stage_m == 4) { work_stage_m = 0; _phase_work_full_1 ^= 1; }
                    if (q_tkm >= reg_end_m) {
                        break;
                    }
                    ts_m = q_tkm;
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
            unsigned int work_stage_e = 0;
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
            unsigned int _phase_work_full_2 = 0;
            unsigned int _phase_mainloop_done = 0;
            #pragma unroll 1
            for (unsigned int t_e = 0; t_e < reg_end_e + 1; t_e++) {
                unsigned int w_e = t_e / num_clusters_e;
                unsigned int p_e = t_e - w_e * num_clusters_e;
                if (w_e % 2 == 1) {
                    if (w_e < full_waves_e) {
                        p_e = num_clusters_e - 1 - p_e;
                    }
                }
                unsigned int ts_e = w_e * num_clusters_e + p_e;
                mbarrier_wait(work_full_addr + (work_stage_e) * 8, _phase_work_full_2);
                unsigned int q_tke = work_ring[work_stage_e * 4];
                asm volatile("tcgen05.fence::before_thread_sync;");
                if (cta_rank != 0) {
                    asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (work_stage_e) * 8), "r"(0) : "memory");
                } else {
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (work_stage_e) * 8), "r"(0) : "memory");
                }
                work_stage_e += 1;
                if (work_stage_e == 4) { work_stage_e = 0; _phase_work_full_2 ^= 1; }
                if (q_tke >= reg_end_e) {
                    break;
                }
                ts_e = q_tke;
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
                unsigned int _er_packed[128];
                float _er_load[32];
                int er_row = taddr + (unsigned int)(cta_rank * 128 + epi_warp * 32 << 16) + (unsigned int)(epi_half * 128);
                int er_out = (int)e_ue * stride_e + row_n * ldc + col0 + epi_half * 128;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_load[0]), "=f"(_er_load[1]), "=f"(_er_load[2]), "=f"(_er_load[3]), "=f"(_er_load[4]), "=f"(_er_load[5]), "=f"(_er_load[6]), "=f"(_er_load[7]), "=f"(_er_load[8]), "=f"(_er_load[9]), "=f"(_er_load[10]), "=f"(_er_load[11]), "=f"(_er_load[12]), "=f"(_er_load[13]), "=f"(_er_load[14]), "=f"(_er_load[15]), "=f"(_er_load[16]), "=f"(_er_load[17]), "=f"(_er_load[18]), "=f"(_er_load[19]), "=f"(_er_load[20]), "=f"(_er_load[21]), "=f"(_er_load[22]), "=f"(_er_load[23]), "=f"(_er_load[24]), "=f"(_er_load[25]), "=f"(_er_load[26]), "=f"(_er_load[27]), "=f"(_er_load[28]), "=f"(_er_load[29]), "=f"(_er_load[30]), "=f"(_er_load[31])
                    : "r"(er_row));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 0], _er_load[_lp*2+1 + 0]));
                    _er_packed[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 2], _er_load[_lp*2+1 + 2]));
                    _er_packed[_lp + 1] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 4], _er_load[_lp*2+1 + 4]));
                    _er_packed[_lp + 2] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 6], _er_load[_lp*2+1 + 6]));
                    _er_packed[_lp + 3] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 8], _er_load[_lp*2+1 + 8]));
                    _er_packed[_lp + 4] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 10], _er_load[_lp*2+1 + 10]));
                    _er_packed[_lp + 5] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 12], _er_load[_lp*2+1 + 12]));
                    _er_packed[_lp + 6] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 14], _er_load[_lp*2+1 + 14]));
                    _er_packed[_lp + 7] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 16], _er_load[_lp*2+1 + 16]));
                    _er_packed[_lp + 8] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 18], _er_load[_lp*2+1 + 18]));
                    _er_packed[_lp + 9] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 20], _er_load[_lp*2+1 + 20]));
                    _er_packed[_lp + 10] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 22], _er_load[_lp*2+1 + 22]));
                    _er_packed[_lp + 11] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 24], _er_load[_lp*2+1 + 24]));
                    _er_packed[_lp + 12] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 26], _er_load[_lp*2+1 + 26]));
                    _er_packed[_lp + 13] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 28], _er_load[_lp*2+1 + 28]));
                    _er_packed[_lp + 14] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 30], _er_load[_lp*2+1 + 30]));
                    _er_packed[_lp + 15] = *(uint32_t*)&_bf2;
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_load[0]), "=f"(_er_load[1]), "=f"(_er_load[2]), "=f"(_er_load[3]), "=f"(_er_load[4]), "=f"(_er_load[5]), "=f"(_er_load[6]), "=f"(_er_load[7]), "=f"(_er_load[8]), "=f"(_er_load[9]), "=f"(_er_load[10]), "=f"(_er_load[11]), "=f"(_er_load[12]), "=f"(_er_load[13]), "=f"(_er_load[14]), "=f"(_er_load[15]), "=f"(_er_load[16]), "=f"(_er_load[17]), "=f"(_er_load[18]), "=f"(_er_load[19]), "=f"(_er_load[20]), "=f"(_er_load[21]), "=f"(_er_load[22]), "=f"(_er_load[23]), "=f"(_er_load[24]), "=f"(_er_load[25]), "=f"(_er_load[26]), "=f"(_er_load[27]), "=f"(_er_load[28]), "=f"(_er_load[29]), "=f"(_er_load[30]), "=f"(_er_load[31])
                    : "r"(er_row + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 0], _er_load[_lp*2+1 + 0]));
                    _er_packed[_lp + 16] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 2], _er_load[_lp*2+1 + 2]));
                    _er_packed[_lp + 17] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 4], _er_load[_lp*2+1 + 4]));
                    _er_packed[_lp + 18] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 6], _er_load[_lp*2+1 + 6]));
                    _er_packed[_lp + 19] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 8], _er_load[_lp*2+1 + 8]));
                    _er_packed[_lp + 20] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 10], _er_load[_lp*2+1 + 10]));
                    _er_packed[_lp + 21] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 12], _er_load[_lp*2+1 + 12]));
                    _er_packed[_lp + 22] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 14], _er_load[_lp*2+1 + 14]));
                    _er_packed[_lp + 23] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 16], _er_load[_lp*2+1 + 16]));
                    _er_packed[_lp + 24] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 18], _er_load[_lp*2+1 + 18]));
                    _er_packed[_lp + 25] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 20], _er_load[_lp*2+1 + 20]));
                    _er_packed[_lp + 26] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 22], _er_load[_lp*2+1 + 22]));
                    _er_packed[_lp + 27] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 24], _er_load[_lp*2+1 + 24]));
                    _er_packed[_lp + 28] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 26], _er_load[_lp*2+1 + 26]));
                    _er_packed[_lp + 29] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 28], _er_load[_lp*2+1 + 28]));
                    _er_packed[_lp + 30] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 30], _er_load[_lp*2+1 + 30]));
                    _er_packed[_lp + 31] = *(uint32_t*)&_bf2;
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_load[0]), "=f"(_er_load[1]), "=f"(_er_load[2]), "=f"(_er_load[3]), "=f"(_er_load[4]), "=f"(_er_load[5]), "=f"(_er_load[6]), "=f"(_er_load[7]), "=f"(_er_load[8]), "=f"(_er_load[9]), "=f"(_er_load[10]), "=f"(_er_load[11]), "=f"(_er_load[12]), "=f"(_er_load[13]), "=f"(_er_load[14]), "=f"(_er_load[15]), "=f"(_er_load[16]), "=f"(_er_load[17]), "=f"(_er_load[18]), "=f"(_er_load[19]), "=f"(_er_load[20]), "=f"(_er_load[21]), "=f"(_er_load[22]), "=f"(_er_load[23]), "=f"(_er_load[24]), "=f"(_er_load[25]), "=f"(_er_load[26]), "=f"(_er_load[27]), "=f"(_er_load[28]), "=f"(_er_load[29]), "=f"(_er_load[30]), "=f"(_er_load[31])
                    : "r"(er_row + 64));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 0], _er_load[_lp*2+1 + 0]));
                    _er_packed[_lp + 32] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 2], _er_load[_lp*2+1 + 2]));
                    _er_packed[_lp + 33] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 4], _er_load[_lp*2+1 + 4]));
                    _er_packed[_lp + 34] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 6], _er_load[_lp*2+1 + 6]));
                    _er_packed[_lp + 35] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 8], _er_load[_lp*2+1 + 8]));
                    _er_packed[_lp + 36] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 10], _er_load[_lp*2+1 + 10]));
                    _er_packed[_lp + 37] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 12], _er_load[_lp*2+1 + 12]));
                    _er_packed[_lp + 38] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 14], _er_load[_lp*2+1 + 14]));
                    _er_packed[_lp + 39] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 16], _er_load[_lp*2+1 + 16]));
                    _er_packed[_lp + 40] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 18], _er_load[_lp*2+1 + 18]));
                    _er_packed[_lp + 41] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 20], _er_load[_lp*2+1 + 20]));
                    _er_packed[_lp + 42] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 22], _er_load[_lp*2+1 + 22]));
                    _er_packed[_lp + 43] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 24], _er_load[_lp*2+1 + 24]));
                    _er_packed[_lp + 44] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 26], _er_load[_lp*2+1 + 26]));
                    _er_packed[_lp + 45] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 28], _er_load[_lp*2+1 + 28]));
                    _er_packed[_lp + 46] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 30], _er_load[_lp*2+1 + 30]));
                    _er_packed[_lp + 47] = *(uint32_t*)&_bf2;
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_load[0]), "=f"(_er_load[1]), "=f"(_er_load[2]), "=f"(_er_load[3]), "=f"(_er_load[4]), "=f"(_er_load[5]), "=f"(_er_load[6]), "=f"(_er_load[7]), "=f"(_er_load[8]), "=f"(_er_load[9]), "=f"(_er_load[10]), "=f"(_er_load[11]), "=f"(_er_load[12]), "=f"(_er_load[13]), "=f"(_er_load[14]), "=f"(_er_load[15]), "=f"(_er_load[16]), "=f"(_er_load[17]), "=f"(_er_load[18]), "=f"(_er_load[19]), "=f"(_er_load[20]), "=f"(_er_load[21]), "=f"(_er_load[22]), "=f"(_er_load[23]), "=f"(_er_load[24]), "=f"(_er_load[25]), "=f"(_er_load[26]), "=f"(_er_load[27]), "=f"(_er_load[28]), "=f"(_er_load[29]), "=f"(_er_load[30]), "=f"(_er_load[31])
                    : "r"(er_row + 96));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 0], _er_load[_lp*2+1 + 0]));
                    _er_packed[_lp + 48] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 2], _er_load[_lp*2+1 + 2]));
                    _er_packed[_lp + 49] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 4], _er_load[_lp*2+1 + 4]));
                    _er_packed[_lp + 50] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 6], _er_load[_lp*2+1 + 6]));
                    _er_packed[_lp + 51] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 8], _er_load[_lp*2+1 + 8]));
                    _er_packed[_lp + 52] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 10], _er_load[_lp*2+1 + 10]));
                    _er_packed[_lp + 53] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 12], _er_load[_lp*2+1 + 12]));
                    _er_packed[_lp + 54] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 14], _er_load[_lp*2+1 + 14]));
                    _er_packed[_lp + 55] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 16], _er_load[_lp*2+1 + 16]));
                    _er_packed[_lp + 56] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 18], _er_load[_lp*2+1 + 18]));
                    _er_packed[_lp + 57] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 20], _er_load[_lp*2+1 + 20]));
                    _er_packed[_lp + 58] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 22], _er_load[_lp*2+1 + 22]));
                    _er_packed[_lp + 59] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 24], _er_load[_lp*2+1 + 24]));
                    _er_packed[_lp + 60] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 26], _er_load[_lp*2+1 + 26]));
                    _er_packed[_lp + 61] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 28], _er_load[_lp*2+1 + 28]));
                    _er_packed[_lp + 62] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 30], _er_load[_lp*2+1 + 30]));
                    _er_packed[_lp + 63] = *(uint32_t*)&_bf2;
                }
                if (elect_sync()) {
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                        :: "r"((epi_free0_addr) & 0xFEFFFFFF) : "memory");
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_load[0]), "=f"(_er_load[1]), "=f"(_er_load[2]), "=f"(_er_load[3]), "=f"(_er_load[4]), "=f"(_er_load[5]), "=f"(_er_load[6]), "=f"(_er_load[7]), "=f"(_er_load[8]), "=f"(_er_load[9]), "=f"(_er_load[10]), "=f"(_er_load[11]), "=f"(_er_load[12]), "=f"(_er_load[13]), "=f"(_er_load[14]), "=f"(_er_load[15]), "=f"(_er_load[16]), "=f"(_er_load[17]), "=f"(_er_load[18]), "=f"(_er_load[19]), "=f"(_er_load[20]), "=f"(_er_load[21]), "=f"(_er_load[22]), "=f"(_er_load[23]), "=f"(_er_load[24]), "=f"(_er_load[25]), "=f"(_er_load[26]), "=f"(_er_load[27]), "=f"(_er_load[28]), "=f"(_er_load[29]), "=f"(_er_load[30]), "=f"(_er_load[31])
                    : "r"(er_row + 256));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 0], _er_load[_lp*2+1 + 0]));
                    _er_packed[_lp + 64] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 2], _er_load[_lp*2+1 + 2]));
                    _er_packed[_lp + 65] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 4], _er_load[_lp*2+1 + 4]));
                    _er_packed[_lp + 66] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 6], _er_load[_lp*2+1 + 6]));
                    _er_packed[_lp + 67] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 8], _er_load[_lp*2+1 + 8]));
                    _er_packed[_lp + 68] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 10], _er_load[_lp*2+1 + 10]));
                    _er_packed[_lp + 69] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 12], _er_load[_lp*2+1 + 12]));
                    _er_packed[_lp + 70] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 14], _er_load[_lp*2+1 + 14]));
                    _er_packed[_lp + 71] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 16], _er_load[_lp*2+1 + 16]));
                    _er_packed[_lp + 72] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 18], _er_load[_lp*2+1 + 18]));
                    _er_packed[_lp + 73] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 20], _er_load[_lp*2+1 + 20]));
                    _er_packed[_lp + 74] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 22], _er_load[_lp*2+1 + 22]));
                    _er_packed[_lp + 75] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 24], _er_load[_lp*2+1 + 24]));
                    _er_packed[_lp + 76] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 26], _er_load[_lp*2+1 + 26]));
                    _er_packed[_lp + 77] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 28], _er_load[_lp*2+1 + 28]));
                    _er_packed[_lp + 78] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 30], _er_load[_lp*2+1 + 30]));
                    _er_packed[_lp + 79] = *(uint32_t*)&_bf2;
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_load[0]), "=f"(_er_load[1]), "=f"(_er_load[2]), "=f"(_er_load[3]), "=f"(_er_load[4]), "=f"(_er_load[5]), "=f"(_er_load[6]), "=f"(_er_load[7]), "=f"(_er_load[8]), "=f"(_er_load[9]), "=f"(_er_load[10]), "=f"(_er_load[11]), "=f"(_er_load[12]), "=f"(_er_load[13]), "=f"(_er_load[14]), "=f"(_er_load[15]), "=f"(_er_load[16]), "=f"(_er_load[17]), "=f"(_er_load[18]), "=f"(_er_load[19]), "=f"(_er_load[20]), "=f"(_er_load[21]), "=f"(_er_load[22]), "=f"(_er_load[23]), "=f"(_er_load[24]), "=f"(_er_load[25]), "=f"(_er_load[26]), "=f"(_er_load[27]), "=f"(_er_load[28]), "=f"(_er_load[29]), "=f"(_er_load[30]), "=f"(_er_load[31])
                    : "r"(er_row + 288));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 0], _er_load[_lp*2+1 + 0]));
                    _er_packed[_lp + 80] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 2], _er_load[_lp*2+1 + 2]));
                    _er_packed[_lp + 81] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 4], _er_load[_lp*2+1 + 4]));
                    _er_packed[_lp + 82] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 6], _er_load[_lp*2+1 + 6]));
                    _er_packed[_lp + 83] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 8], _er_load[_lp*2+1 + 8]));
                    _er_packed[_lp + 84] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 10], _er_load[_lp*2+1 + 10]));
                    _er_packed[_lp + 85] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 12], _er_load[_lp*2+1 + 12]));
                    _er_packed[_lp + 86] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 14], _er_load[_lp*2+1 + 14]));
                    _er_packed[_lp + 87] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 16], _er_load[_lp*2+1 + 16]));
                    _er_packed[_lp + 88] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 18], _er_load[_lp*2+1 + 18]));
                    _er_packed[_lp + 89] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 20], _er_load[_lp*2+1 + 20]));
                    _er_packed[_lp + 90] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 22], _er_load[_lp*2+1 + 22]));
                    _er_packed[_lp + 91] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 24], _er_load[_lp*2+1 + 24]));
                    _er_packed[_lp + 92] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 26], _er_load[_lp*2+1 + 26]));
                    _er_packed[_lp + 93] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 28], _er_load[_lp*2+1 + 28]));
                    _er_packed[_lp + 94] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 30], _er_load[_lp*2+1 + 30]));
                    _er_packed[_lp + 95] = *(uint32_t*)&_bf2;
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_load[0]), "=f"(_er_load[1]), "=f"(_er_load[2]), "=f"(_er_load[3]), "=f"(_er_load[4]), "=f"(_er_load[5]), "=f"(_er_load[6]), "=f"(_er_load[7]), "=f"(_er_load[8]), "=f"(_er_load[9]), "=f"(_er_load[10]), "=f"(_er_load[11]), "=f"(_er_load[12]), "=f"(_er_load[13]), "=f"(_er_load[14]), "=f"(_er_load[15]), "=f"(_er_load[16]), "=f"(_er_load[17]), "=f"(_er_load[18]), "=f"(_er_load[19]), "=f"(_er_load[20]), "=f"(_er_load[21]), "=f"(_er_load[22]), "=f"(_er_load[23]), "=f"(_er_load[24]), "=f"(_er_load[25]), "=f"(_er_load[26]), "=f"(_er_load[27]), "=f"(_er_load[28]), "=f"(_er_load[29]), "=f"(_er_load[30]), "=f"(_er_load[31])
                    : "r"(er_row + 320));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 0], _er_load[_lp*2+1 + 0]));
                    _er_packed[_lp + 96] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 2], _er_load[_lp*2+1 + 2]));
                    _er_packed[_lp + 97] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 4], _er_load[_lp*2+1 + 4]));
                    _er_packed[_lp + 98] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 6], _er_load[_lp*2+1 + 6]));
                    _er_packed[_lp + 99] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 8], _er_load[_lp*2+1 + 8]));
                    _er_packed[_lp + 100] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 10], _er_load[_lp*2+1 + 10]));
                    _er_packed[_lp + 101] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 12], _er_load[_lp*2+1 + 12]));
                    _er_packed[_lp + 102] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 14], _er_load[_lp*2+1 + 14]));
                    _er_packed[_lp + 103] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 16], _er_load[_lp*2+1 + 16]));
                    _er_packed[_lp + 104] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 18], _er_load[_lp*2+1 + 18]));
                    _er_packed[_lp + 105] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 20], _er_load[_lp*2+1 + 20]));
                    _er_packed[_lp + 106] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 22], _er_load[_lp*2+1 + 22]));
                    _er_packed[_lp + 107] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 24], _er_load[_lp*2+1 + 24]));
                    _er_packed[_lp + 108] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 26], _er_load[_lp*2+1 + 26]));
                    _er_packed[_lp + 109] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 28], _er_load[_lp*2+1 + 28]));
                    _er_packed[_lp + 110] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 30], _er_load[_lp*2+1 + 30]));
                    _er_packed[_lp + 111] = *(uint32_t*)&_bf2;
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_er_load[0]), "=f"(_er_load[1]), "=f"(_er_load[2]), "=f"(_er_load[3]), "=f"(_er_load[4]), "=f"(_er_load[5]), "=f"(_er_load[6]), "=f"(_er_load[7]), "=f"(_er_load[8]), "=f"(_er_load[9]), "=f"(_er_load[10]), "=f"(_er_load[11]), "=f"(_er_load[12]), "=f"(_er_load[13]), "=f"(_er_load[14]), "=f"(_er_load[15]), "=f"(_er_load[16]), "=f"(_er_load[17]), "=f"(_er_load[18]), "=f"(_er_load[19]), "=f"(_er_load[20]), "=f"(_er_load[21]), "=f"(_er_load[22]), "=f"(_er_load[23]), "=f"(_er_load[24]), "=f"(_er_load[25]), "=f"(_er_load[26]), "=f"(_er_load[27]), "=f"(_er_load[28]), "=f"(_er_load[29]), "=f"(_er_load[30]), "=f"(_er_load[31])
                    : "r"(er_row + 352));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 0], _er_load[_lp*2+1 + 0]));
                    _er_packed[_lp + 112] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 2], _er_load[_lp*2+1 + 2]));
                    _er_packed[_lp + 113] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 4], _er_load[_lp*2+1 + 4]));
                    _er_packed[_lp + 114] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 6], _er_load[_lp*2+1 + 6]));
                    _er_packed[_lp + 115] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 8], _er_load[_lp*2+1 + 8]));
                    _er_packed[_lp + 116] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 10], _er_load[_lp*2+1 + 10]));
                    _er_packed[_lp + 117] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 12], _er_load[_lp*2+1 + 12]));
                    _er_packed[_lp + 118] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 14], _er_load[_lp*2+1 + 14]));
                    _er_packed[_lp + 119] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 16], _er_load[_lp*2+1 + 16]));
                    _er_packed[_lp + 120] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 18], _er_load[_lp*2+1 + 18]));
                    _er_packed[_lp + 121] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 20], _er_load[_lp*2+1 + 20]));
                    _er_packed[_lp + 122] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 22], _er_load[_lp*2+1 + 22]));
                    _er_packed[_lp + 123] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 24], _er_load[_lp*2+1 + 24]));
                    _er_packed[_lp + 124] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 26], _er_load[_lp*2+1 + 26]));
                    _er_packed[_lp + 125] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 28], _er_load[_lp*2+1 + 28]));
                    _er_packed[_lp + 126] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_load[_lp*2 + 30], _er_load[_lp*2+1 + 30]));
                    _er_packed[_lp + 127] = *(uint32_t*)&_bf2;
                }
                if (elect_sync()) {
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                        :: "r"((epilogue_done_addr) & 0xFEFFFFFF) : "memory");
                }
                _phase_mainloop_done ^= 1;
                int ac_live16 = 1;
                if (ac_live16 == 1) {
                    unsigned int _er_old[32];
                    float _er_aw[2];
                    {
                        uint4 _uv4_0 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + er_out) + 0);
                        _er_old[0 + 0] = _uv4_0.x;
                        _er_old[0 + 1] = _uv4_0.y;
                        _er_old[0 + 2] = _uv4_0.z;
                        _er_old[0 + 3] = _uv4_0.w;
                    }
                    {
                        uint4 _uv4_1 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 8)) + 0);
                        _er_old[4 + 0] = _uv4_1.x;
                        _er_old[4 + 1] = _uv4_1.y;
                        _er_old[4 + 2] = _uv4_1.z;
                        _er_old[4 + 3] = _uv4_1.w;
                    }
                    {
                        uint4 _uv4_2 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 16)) + 0);
                        _er_old[8 + 0] = _uv4_2.x;
                        _er_old[8 + 1] = _uv4_2.y;
                        _er_old[8 + 2] = _uv4_2.z;
                        _er_old[8 + 3] = _uv4_2.w;
                    }
                    {
                        uint4 _uv4_3 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 24)) + 0);
                        _er_old[12 + 0] = _uv4_3.x;
                        _er_old[12 + 1] = _uv4_3.y;
                        _er_old[12 + 2] = _uv4_3.z;
                        _er_old[12 + 3] = _uv4_3.w;
                    }
                    {
                        uint4 _uv4_4 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 32)) + 0);
                        _er_old[16 + 0] = _uv4_4.x;
                        _er_old[16 + 1] = _uv4_4.y;
                        _er_old[16 + 2] = _uv4_4.z;
                        _er_old[16 + 3] = _uv4_4.w;
                    }
                    {
                        uint4 _uv4_5 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 40)) + 0);
                        _er_old[20 + 0] = _uv4_5.x;
                        _er_old[20 + 1] = _uv4_5.y;
                        _er_old[20 + 2] = _uv4_5.z;
                        _er_old[20 + 3] = _uv4_5.w;
                    }
                    {
                        uint4 _uv4_6 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 48)) + 0);
                        _er_old[24 + 0] = _uv4_6.x;
                        _er_old[24 + 1] = _uv4_6.y;
                        _er_old[24 + 2] = _uv4_6.z;
                        _er_old[24 + 3] = _uv4_6.w;
                    }
                    {
                        uint4 _uv4_7 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 56)) + 0);
                        _er_old[28 + 0] = _uv4_7.x;
                        _er_old[28 + 1] = _uv4_7.y;
                        _er_old[28 + 2] = _uv4_7.z;
                        _er_old[28 + 3] = _uv4_7.w;
                    }
                    float _cvt_f32_bf16_8;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_8) : "h"((uint16_t)(_er_old[0])));
                    float _cvt_f32_bf16_9;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_9) : "h"((uint16_t)(_er_packed[0])));
                    _er_aw[0] = _cvt_f32_bf16_8 + _cvt_f32_bf16_9;
                    float _cvt_f32_bf16_10;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_10) : "h"((uint16_t)(_er_old[0] >> 16)));
                    float _cvt_f32_bf16_11;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_11) : "h"((uint16_t)(_er_packed[0] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_10 + _cvt_f32_bf16_11;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_12;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_12) : "h"((uint16_t)(_er_old[1])));
                    float _cvt_f32_bf16_13;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_13) : "h"((uint16_t)(_er_packed[1])));
                    _er_aw[0] = _cvt_f32_bf16_12 + _cvt_f32_bf16_13;
                    float _cvt_f32_bf16_14;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_14) : "h"((uint16_t)(_er_old[1] >> 16)));
                    float _cvt_f32_bf16_15;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_15) : "h"((uint16_t)(_er_packed[1] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_14 + _cvt_f32_bf16_15;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_16;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_16) : "h"((uint16_t)(_er_old[2])));
                    float _cvt_f32_bf16_17;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_17) : "h"((uint16_t)(_er_packed[2])));
                    _er_aw[0] = _cvt_f32_bf16_16 + _cvt_f32_bf16_17;
                    float _cvt_f32_bf16_18;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_18) : "h"((uint16_t)(_er_old[2] >> 16)));
                    float _cvt_f32_bf16_19;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_19) : "h"((uint16_t)(_er_packed[2] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_18 + _cvt_f32_bf16_19;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 2] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_20;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_20) : "h"((uint16_t)(_er_old[3])));
                    float _cvt_f32_bf16_21;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_21) : "h"((uint16_t)(_er_packed[3])));
                    _er_aw[0] = _cvt_f32_bf16_20 + _cvt_f32_bf16_21;
                    float _cvt_f32_bf16_22;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_22) : "h"((uint16_t)(_er_old[3] >> 16)));
                    float _cvt_f32_bf16_23;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_23) : "h"((uint16_t)(_er_packed[3] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_22 + _cvt_f32_bf16_23;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 3] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_24;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_24) : "h"((uint16_t)(_er_old[4])));
                    float _cvt_f32_bf16_25;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_25) : "h"((uint16_t)(_er_packed[4])));
                    _er_aw[0] = _cvt_f32_bf16_24 + _cvt_f32_bf16_25;
                    float _cvt_f32_bf16_26;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_26) : "h"((uint16_t)(_er_old[4] >> 16)));
                    float _cvt_f32_bf16_27;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_27) : "h"((uint16_t)(_er_packed[4] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_26 + _cvt_f32_bf16_27;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 4] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_28;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_28) : "h"((uint16_t)(_er_old[5])));
                    float _cvt_f32_bf16_29;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_29) : "h"((uint16_t)(_er_packed[5])));
                    _er_aw[0] = _cvt_f32_bf16_28 + _cvt_f32_bf16_29;
                    float _cvt_f32_bf16_30;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_30) : "h"((uint16_t)(_er_old[5] >> 16)));
                    float _cvt_f32_bf16_31;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_31) : "h"((uint16_t)(_er_packed[5] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_30 + _cvt_f32_bf16_31;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 5] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_32;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_32) : "h"((uint16_t)(_er_old[6])));
                    float _cvt_f32_bf16_33;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_33) : "h"((uint16_t)(_er_packed[6])));
                    _er_aw[0] = _cvt_f32_bf16_32 + _cvt_f32_bf16_33;
                    float _cvt_f32_bf16_34;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_34) : "h"((uint16_t)(_er_old[6] >> 16)));
                    float _cvt_f32_bf16_35;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_35) : "h"((uint16_t)(_er_packed[6] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_34 + _cvt_f32_bf16_35;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 6] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_36;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_36) : "h"((uint16_t)(_er_old[7])));
                    float _cvt_f32_bf16_37;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_37) : "h"((uint16_t)(_er_packed[7])));
                    _er_aw[0] = _cvt_f32_bf16_36 + _cvt_f32_bf16_37;
                    float _cvt_f32_bf16_38;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_38) : "h"((uint16_t)(_er_old[7] >> 16)));
                    float _cvt_f32_bf16_39;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_39) : "h"((uint16_t)(_er_packed[7] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_38 + _cvt_f32_bf16_39;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 7] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_40 = reinterpret_cast<const unsigned*>(_er_packed);
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + er_out)), "r"(_raw_stv8_40[0]), "r"(_raw_stv8_40[1]), "r"(_raw_stv8_40[2]), "r"(_raw_stv8_40[3]), "r"(_raw_stv8_40[4]), "r"(_raw_stv8_40[5]), "r"(_raw_stv8_40[6]), "r"(_raw_stv8_40[7]) : "memory");
                    }
                    float _cvt_f32_bf16_41;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_41) : "h"((uint16_t)(_er_old[8])));
                    float _cvt_f32_bf16_42;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_42) : "h"((uint16_t)(_er_packed[8])));
                    _er_aw[0] = _cvt_f32_bf16_41 + _cvt_f32_bf16_42;
                    float _cvt_f32_bf16_43;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_43) : "h"((uint16_t)(_er_old[8] >> 16)));
                    float _cvt_f32_bf16_44;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_44) : "h"((uint16_t)(_er_packed[8] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_43 + _cvt_f32_bf16_44;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 8] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_45;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_45) : "h"((uint16_t)(_er_old[9])));
                    float _cvt_f32_bf16_46;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_46) : "h"((uint16_t)(_er_packed[9])));
                    _er_aw[0] = _cvt_f32_bf16_45 + _cvt_f32_bf16_46;
                    float _cvt_f32_bf16_47;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_47) : "h"((uint16_t)(_er_old[9] >> 16)));
                    float _cvt_f32_bf16_48;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_48) : "h"((uint16_t)(_er_packed[9] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_47 + _cvt_f32_bf16_48;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 9] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_49;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_49) : "h"((uint16_t)(_er_old[10])));
                    float _cvt_f32_bf16_50;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_50) : "h"((uint16_t)(_er_packed[10])));
                    _er_aw[0] = _cvt_f32_bf16_49 + _cvt_f32_bf16_50;
                    float _cvt_f32_bf16_51;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_51) : "h"((uint16_t)(_er_old[10] >> 16)));
                    float _cvt_f32_bf16_52;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_52) : "h"((uint16_t)(_er_packed[10] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_51 + _cvt_f32_bf16_52;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 10] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_53;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_53) : "h"((uint16_t)(_er_old[11])));
                    float _cvt_f32_bf16_54;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_54) : "h"((uint16_t)(_er_packed[11])));
                    _er_aw[0] = _cvt_f32_bf16_53 + _cvt_f32_bf16_54;
                    float _cvt_f32_bf16_55;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_55) : "h"((uint16_t)(_er_old[11] >> 16)));
                    float _cvt_f32_bf16_56;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_56) : "h"((uint16_t)(_er_packed[11] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_55 + _cvt_f32_bf16_56;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 11] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_57;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_57) : "h"((uint16_t)(_er_old[12])));
                    float _cvt_f32_bf16_58;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_58) : "h"((uint16_t)(_er_packed[12])));
                    _er_aw[0] = _cvt_f32_bf16_57 + _cvt_f32_bf16_58;
                    float _cvt_f32_bf16_59;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_59) : "h"((uint16_t)(_er_old[12] >> 16)));
                    float _cvt_f32_bf16_60;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_60) : "h"((uint16_t)(_er_packed[12] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_59 + _cvt_f32_bf16_60;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 12] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_61;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_61) : "h"((uint16_t)(_er_old[13])));
                    float _cvt_f32_bf16_62;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_62) : "h"((uint16_t)(_er_packed[13])));
                    _er_aw[0] = _cvt_f32_bf16_61 + _cvt_f32_bf16_62;
                    float _cvt_f32_bf16_63;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_63) : "h"((uint16_t)(_er_old[13] >> 16)));
                    float _cvt_f32_bf16_64;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_64) : "h"((uint16_t)(_er_packed[13] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_63 + _cvt_f32_bf16_64;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 13] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_65;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_65) : "h"((uint16_t)(_er_old[14])));
                    float _cvt_f32_bf16_66;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_66) : "h"((uint16_t)(_er_packed[14])));
                    _er_aw[0] = _cvt_f32_bf16_65 + _cvt_f32_bf16_66;
                    float _cvt_f32_bf16_67;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_67) : "h"((uint16_t)(_er_old[14] >> 16)));
                    float _cvt_f32_bf16_68;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_68) : "h"((uint16_t)(_er_packed[14] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_67 + _cvt_f32_bf16_68;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 14] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_69;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_69) : "h"((uint16_t)(_er_old[15])));
                    float _cvt_f32_bf16_70;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_70) : "h"((uint16_t)(_er_packed[15])));
                    _er_aw[0] = _cvt_f32_bf16_69 + _cvt_f32_bf16_70;
                    float _cvt_f32_bf16_71;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_71) : "h"((uint16_t)(_er_old[15] >> 16)));
                    float _cvt_f32_bf16_72;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_72) : "h"((uint16_t)(_er_packed[15] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_71 + _cvt_f32_bf16_72;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 15] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_73 = reinterpret_cast<const unsigned*>(_er_packed + (8));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 16))), "r"(_raw_stv8_73[0]), "r"(_raw_stv8_73[1]), "r"(_raw_stv8_73[2]), "r"(_raw_stv8_73[3]), "r"(_raw_stv8_73[4]), "r"(_raw_stv8_73[5]), "r"(_raw_stv8_73[6]), "r"(_raw_stv8_73[7]) : "memory");
                    }
                    float _cvt_f32_bf16_74;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_74) : "h"((uint16_t)(_er_old[16])));
                    float _cvt_f32_bf16_75;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_75) : "h"((uint16_t)(_er_packed[16])));
                    _er_aw[0] = _cvt_f32_bf16_74 + _cvt_f32_bf16_75;
                    float _cvt_f32_bf16_76;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_76) : "h"((uint16_t)(_er_old[16] >> 16)));
                    float _cvt_f32_bf16_77;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_77) : "h"((uint16_t)(_er_packed[16] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_76 + _cvt_f32_bf16_77;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 16] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_78;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_78) : "h"((uint16_t)(_er_old[17])));
                    float _cvt_f32_bf16_79;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_79) : "h"((uint16_t)(_er_packed[17])));
                    _er_aw[0] = _cvt_f32_bf16_78 + _cvt_f32_bf16_79;
                    float _cvt_f32_bf16_80;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_80) : "h"((uint16_t)(_er_old[17] >> 16)));
                    float _cvt_f32_bf16_81;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_81) : "h"((uint16_t)(_er_packed[17] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_80 + _cvt_f32_bf16_81;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 17] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_82;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_82) : "h"((uint16_t)(_er_old[18])));
                    float _cvt_f32_bf16_83;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_83) : "h"((uint16_t)(_er_packed[18])));
                    _er_aw[0] = _cvt_f32_bf16_82 + _cvt_f32_bf16_83;
                    float _cvt_f32_bf16_84;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_84) : "h"((uint16_t)(_er_old[18] >> 16)));
                    float _cvt_f32_bf16_85;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_85) : "h"((uint16_t)(_er_packed[18] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_84 + _cvt_f32_bf16_85;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 18] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_86;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_86) : "h"((uint16_t)(_er_old[19])));
                    float _cvt_f32_bf16_87;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_87) : "h"((uint16_t)(_er_packed[19])));
                    _er_aw[0] = _cvt_f32_bf16_86 + _cvt_f32_bf16_87;
                    float _cvt_f32_bf16_88;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_88) : "h"((uint16_t)(_er_old[19] >> 16)));
                    float _cvt_f32_bf16_89;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_89) : "h"((uint16_t)(_er_packed[19] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_88 + _cvt_f32_bf16_89;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 19] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_90;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_90) : "h"((uint16_t)(_er_old[20])));
                    float _cvt_f32_bf16_91;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_91) : "h"((uint16_t)(_er_packed[20])));
                    _er_aw[0] = _cvt_f32_bf16_90 + _cvt_f32_bf16_91;
                    float _cvt_f32_bf16_92;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_92) : "h"((uint16_t)(_er_old[20] >> 16)));
                    float _cvt_f32_bf16_93;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_93) : "h"((uint16_t)(_er_packed[20] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_92 + _cvt_f32_bf16_93;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 20] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_94;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_94) : "h"((uint16_t)(_er_old[21])));
                    float _cvt_f32_bf16_95;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_95) : "h"((uint16_t)(_er_packed[21])));
                    _er_aw[0] = _cvt_f32_bf16_94 + _cvt_f32_bf16_95;
                    float _cvt_f32_bf16_96;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_96) : "h"((uint16_t)(_er_old[21] >> 16)));
                    float _cvt_f32_bf16_97;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_97) : "h"((uint16_t)(_er_packed[21] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_96 + _cvt_f32_bf16_97;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 21] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_98;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_98) : "h"((uint16_t)(_er_old[22])));
                    float _cvt_f32_bf16_99;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_99) : "h"((uint16_t)(_er_packed[22])));
                    _er_aw[0] = _cvt_f32_bf16_98 + _cvt_f32_bf16_99;
                    float _cvt_f32_bf16_100;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_100) : "h"((uint16_t)(_er_old[22] >> 16)));
                    float _cvt_f32_bf16_101;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_101) : "h"((uint16_t)(_er_packed[22] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_100 + _cvt_f32_bf16_101;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 22] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_102;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_102) : "h"((uint16_t)(_er_old[23])));
                    float _cvt_f32_bf16_103;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_103) : "h"((uint16_t)(_er_packed[23])));
                    _er_aw[0] = _cvt_f32_bf16_102 + _cvt_f32_bf16_103;
                    float _cvt_f32_bf16_104;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_104) : "h"((uint16_t)(_er_old[23] >> 16)));
                    float _cvt_f32_bf16_105;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_105) : "h"((uint16_t)(_er_packed[23] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_104 + _cvt_f32_bf16_105;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 23] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_106 = reinterpret_cast<const unsigned*>(_er_packed + (16));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 32))), "r"(_raw_stv8_106[0]), "r"(_raw_stv8_106[1]), "r"(_raw_stv8_106[2]), "r"(_raw_stv8_106[3]), "r"(_raw_stv8_106[4]), "r"(_raw_stv8_106[5]), "r"(_raw_stv8_106[6]), "r"(_raw_stv8_106[7]) : "memory");
                    }
                    float _cvt_f32_bf16_107;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_107) : "h"((uint16_t)(_er_old[24])));
                    float _cvt_f32_bf16_108;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_108) : "h"((uint16_t)(_er_packed[24])));
                    _er_aw[0] = _cvt_f32_bf16_107 + _cvt_f32_bf16_108;
                    float _cvt_f32_bf16_109;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_109) : "h"((uint16_t)(_er_old[24] >> 16)));
                    float _cvt_f32_bf16_110;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_110) : "h"((uint16_t)(_er_packed[24] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_109 + _cvt_f32_bf16_110;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 24] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_111;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_111) : "h"((uint16_t)(_er_old[25])));
                    float _cvt_f32_bf16_112;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_112) : "h"((uint16_t)(_er_packed[25])));
                    _er_aw[0] = _cvt_f32_bf16_111 + _cvt_f32_bf16_112;
                    float _cvt_f32_bf16_113;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_113) : "h"((uint16_t)(_er_old[25] >> 16)));
                    float _cvt_f32_bf16_114;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_114) : "h"((uint16_t)(_er_packed[25] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_113 + _cvt_f32_bf16_114;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 25] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_115;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_115) : "h"((uint16_t)(_er_old[26])));
                    float _cvt_f32_bf16_116;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_116) : "h"((uint16_t)(_er_packed[26])));
                    _er_aw[0] = _cvt_f32_bf16_115 + _cvt_f32_bf16_116;
                    float _cvt_f32_bf16_117;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_117) : "h"((uint16_t)(_er_old[26] >> 16)));
                    float _cvt_f32_bf16_118;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_118) : "h"((uint16_t)(_er_packed[26] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_117 + _cvt_f32_bf16_118;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 26] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_119;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_119) : "h"((uint16_t)(_er_old[27])));
                    float _cvt_f32_bf16_120;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_120) : "h"((uint16_t)(_er_packed[27])));
                    _er_aw[0] = _cvt_f32_bf16_119 + _cvt_f32_bf16_120;
                    float _cvt_f32_bf16_121;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_121) : "h"((uint16_t)(_er_old[27] >> 16)));
                    float _cvt_f32_bf16_122;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_122) : "h"((uint16_t)(_er_packed[27] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_121 + _cvt_f32_bf16_122;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 27] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_123;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_123) : "h"((uint16_t)(_er_old[28])));
                    float _cvt_f32_bf16_124;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_124) : "h"((uint16_t)(_er_packed[28])));
                    _er_aw[0] = _cvt_f32_bf16_123 + _cvt_f32_bf16_124;
                    float _cvt_f32_bf16_125;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_125) : "h"((uint16_t)(_er_old[28] >> 16)));
                    float _cvt_f32_bf16_126;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_126) : "h"((uint16_t)(_er_packed[28] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_125 + _cvt_f32_bf16_126;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 28] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_127;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_127) : "h"((uint16_t)(_er_old[29])));
                    float _cvt_f32_bf16_128;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_128) : "h"((uint16_t)(_er_packed[29])));
                    _er_aw[0] = _cvt_f32_bf16_127 + _cvt_f32_bf16_128;
                    float _cvt_f32_bf16_129;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_129) : "h"((uint16_t)(_er_old[29] >> 16)));
                    float _cvt_f32_bf16_130;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_130) : "h"((uint16_t)(_er_packed[29] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_129 + _cvt_f32_bf16_130;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 29] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_131;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_131) : "h"((uint16_t)(_er_old[30])));
                    float _cvt_f32_bf16_132;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_132) : "h"((uint16_t)(_er_packed[30])));
                    _er_aw[0] = _cvt_f32_bf16_131 + _cvt_f32_bf16_132;
                    float _cvt_f32_bf16_133;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_133) : "h"((uint16_t)(_er_old[30] >> 16)));
                    float _cvt_f32_bf16_134;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_134) : "h"((uint16_t)(_er_packed[30] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_133 + _cvt_f32_bf16_134;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 30] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_135;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_135) : "h"((uint16_t)(_er_old[31])));
                    float _cvt_f32_bf16_136;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_136) : "h"((uint16_t)(_er_packed[31])));
                    _er_aw[0] = _cvt_f32_bf16_135 + _cvt_f32_bf16_136;
                    float _cvt_f32_bf16_137;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_137) : "h"((uint16_t)(_er_old[31] >> 16)));
                    float _cvt_f32_bf16_138;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_138) : "h"((uint16_t)(_er_packed[31] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_137 + _cvt_f32_bf16_138;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 31] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_139 = reinterpret_cast<const unsigned*>(_er_packed + (24));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 48))), "r"(_raw_stv8_139[0]), "r"(_raw_stv8_139[1]), "r"(_raw_stv8_139[2]), "r"(_raw_stv8_139[3]), "r"(_raw_stv8_139[4]), "r"(_raw_stv8_139[5]), "r"(_raw_stv8_139[6]), "r"(_raw_stv8_139[7]) : "memory");
                    }
                    {
                        uint4 _uv4_140 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 64)) + 0);
                        _er_old[0 + 0] = _uv4_140.x;
                        _er_old[0 + 1] = _uv4_140.y;
                        _er_old[0 + 2] = _uv4_140.z;
                        _er_old[0 + 3] = _uv4_140.w;
                    }
                    {
                        uint4 _uv4_141 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 72)) + 0);
                        _er_old[4 + 0] = _uv4_141.x;
                        _er_old[4 + 1] = _uv4_141.y;
                        _er_old[4 + 2] = _uv4_141.z;
                        _er_old[4 + 3] = _uv4_141.w;
                    }
                    {
                        uint4 _uv4_142 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 80)) + 0);
                        _er_old[8 + 0] = _uv4_142.x;
                        _er_old[8 + 1] = _uv4_142.y;
                        _er_old[8 + 2] = _uv4_142.z;
                        _er_old[8 + 3] = _uv4_142.w;
                    }
                    {
                        uint4 _uv4_143 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 88)) + 0);
                        _er_old[12 + 0] = _uv4_143.x;
                        _er_old[12 + 1] = _uv4_143.y;
                        _er_old[12 + 2] = _uv4_143.z;
                        _er_old[12 + 3] = _uv4_143.w;
                    }
                    {
                        uint4 _uv4_144 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 96)) + 0);
                        _er_old[16 + 0] = _uv4_144.x;
                        _er_old[16 + 1] = _uv4_144.y;
                        _er_old[16 + 2] = _uv4_144.z;
                        _er_old[16 + 3] = _uv4_144.w;
                    }
                    {
                        uint4 _uv4_145 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 104)) + 0);
                        _er_old[20 + 0] = _uv4_145.x;
                        _er_old[20 + 1] = _uv4_145.y;
                        _er_old[20 + 2] = _uv4_145.z;
                        _er_old[20 + 3] = _uv4_145.w;
                    }
                    {
                        uint4 _uv4_146 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 112)) + 0);
                        _er_old[24 + 0] = _uv4_146.x;
                        _er_old[24 + 1] = _uv4_146.y;
                        _er_old[24 + 2] = _uv4_146.z;
                        _er_old[24 + 3] = _uv4_146.w;
                    }
                    {
                        uint4 _uv4_147 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 120)) + 0);
                        _er_old[28 + 0] = _uv4_147.x;
                        _er_old[28 + 1] = _uv4_147.y;
                        _er_old[28 + 2] = _uv4_147.z;
                        _er_old[28 + 3] = _uv4_147.w;
                    }
                    float _cvt_f32_bf16_148;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_148) : "h"((uint16_t)(_er_old[0])));
                    float _cvt_f32_bf16_149;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_149) : "h"((uint16_t)(_er_packed[32])));
                    _er_aw[0] = _cvt_f32_bf16_148 + _cvt_f32_bf16_149;
                    float _cvt_f32_bf16_150;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_150) : "h"((uint16_t)(_er_old[0] >> 16)));
                    float _cvt_f32_bf16_151;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_151) : "h"((uint16_t)(_er_packed[32] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_150 + _cvt_f32_bf16_151;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 32] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_152;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_152) : "h"((uint16_t)(_er_old[1])));
                    float _cvt_f32_bf16_153;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_153) : "h"((uint16_t)(_er_packed[33])));
                    _er_aw[0] = _cvt_f32_bf16_152 + _cvt_f32_bf16_153;
                    float _cvt_f32_bf16_154;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_154) : "h"((uint16_t)(_er_old[1] >> 16)));
                    float _cvt_f32_bf16_155;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_155) : "h"((uint16_t)(_er_packed[33] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_154 + _cvt_f32_bf16_155;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 33] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_156;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_156) : "h"((uint16_t)(_er_old[2])));
                    float _cvt_f32_bf16_157;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_157) : "h"((uint16_t)(_er_packed[34])));
                    _er_aw[0] = _cvt_f32_bf16_156 + _cvt_f32_bf16_157;
                    float _cvt_f32_bf16_158;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_158) : "h"((uint16_t)(_er_old[2] >> 16)));
                    float _cvt_f32_bf16_159;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_159) : "h"((uint16_t)(_er_packed[34] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_158 + _cvt_f32_bf16_159;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 34] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_160;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_160) : "h"((uint16_t)(_er_old[3])));
                    float _cvt_f32_bf16_161;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_161) : "h"((uint16_t)(_er_packed[35])));
                    _er_aw[0] = _cvt_f32_bf16_160 + _cvt_f32_bf16_161;
                    float _cvt_f32_bf16_162;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_162) : "h"((uint16_t)(_er_old[3] >> 16)));
                    float _cvt_f32_bf16_163;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_163) : "h"((uint16_t)(_er_packed[35] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_162 + _cvt_f32_bf16_163;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 35] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_164;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_164) : "h"((uint16_t)(_er_old[4])));
                    float _cvt_f32_bf16_165;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_165) : "h"((uint16_t)(_er_packed[36])));
                    _er_aw[0] = _cvt_f32_bf16_164 + _cvt_f32_bf16_165;
                    float _cvt_f32_bf16_166;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_166) : "h"((uint16_t)(_er_old[4] >> 16)));
                    float _cvt_f32_bf16_167;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_167) : "h"((uint16_t)(_er_packed[36] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_166 + _cvt_f32_bf16_167;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 36] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_168;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_168) : "h"((uint16_t)(_er_old[5])));
                    float _cvt_f32_bf16_169;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_169) : "h"((uint16_t)(_er_packed[37])));
                    _er_aw[0] = _cvt_f32_bf16_168 + _cvt_f32_bf16_169;
                    float _cvt_f32_bf16_170;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_170) : "h"((uint16_t)(_er_old[5] >> 16)));
                    float _cvt_f32_bf16_171;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_171) : "h"((uint16_t)(_er_packed[37] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_170 + _cvt_f32_bf16_171;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 37] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_172;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_172) : "h"((uint16_t)(_er_old[6])));
                    float _cvt_f32_bf16_173;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_173) : "h"((uint16_t)(_er_packed[38])));
                    _er_aw[0] = _cvt_f32_bf16_172 + _cvt_f32_bf16_173;
                    float _cvt_f32_bf16_174;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_174) : "h"((uint16_t)(_er_old[6] >> 16)));
                    float _cvt_f32_bf16_175;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_175) : "h"((uint16_t)(_er_packed[38] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_174 + _cvt_f32_bf16_175;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 38] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_176;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_176) : "h"((uint16_t)(_er_old[7])));
                    float _cvt_f32_bf16_177;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_177) : "h"((uint16_t)(_er_packed[39])));
                    _er_aw[0] = _cvt_f32_bf16_176 + _cvt_f32_bf16_177;
                    float _cvt_f32_bf16_178;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_178) : "h"((uint16_t)(_er_old[7] >> 16)));
                    float _cvt_f32_bf16_179;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_179) : "h"((uint16_t)(_er_packed[39] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_178 + _cvt_f32_bf16_179;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 39] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_180 = reinterpret_cast<const unsigned*>(_er_packed + (32));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 64))), "r"(_raw_stv8_180[0]), "r"(_raw_stv8_180[1]), "r"(_raw_stv8_180[2]), "r"(_raw_stv8_180[3]), "r"(_raw_stv8_180[4]), "r"(_raw_stv8_180[5]), "r"(_raw_stv8_180[6]), "r"(_raw_stv8_180[7]) : "memory");
                    }
                    float _cvt_f32_bf16_181;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_181) : "h"((uint16_t)(_er_old[8])));
                    float _cvt_f32_bf16_182;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_182) : "h"((uint16_t)(_er_packed[40])));
                    _er_aw[0] = _cvt_f32_bf16_181 + _cvt_f32_bf16_182;
                    float _cvt_f32_bf16_183;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_183) : "h"((uint16_t)(_er_old[8] >> 16)));
                    float _cvt_f32_bf16_184;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_184) : "h"((uint16_t)(_er_packed[40] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_183 + _cvt_f32_bf16_184;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 40] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_185;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_185) : "h"((uint16_t)(_er_old[9])));
                    float _cvt_f32_bf16_186;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_186) : "h"((uint16_t)(_er_packed[41])));
                    _er_aw[0] = _cvt_f32_bf16_185 + _cvt_f32_bf16_186;
                    float _cvt_f32_bf16_187;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_187) : "h"((uint16_t)(_er_old[9] >> 16)));
                    float _cvt_f32_bf16_188;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_188) : "h"((uint16_t)(_er_packed[41] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_187 + _cvt_f32_bf16_188;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 41] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_189;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_189) : "h"((uint16_t)(_er_old[10])));
                    float _cvt_f32_bf16_190;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_190) : "h"((uint16_t)(_er_packed[42])));
                    _er_aw[0] = _cvt_f32_bf16_189 + _cvt_f32_bf16_190;
                    float _cvt_f32_bf16_191;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_191) : "h"((uint16_t)(_er_old[10] >> 16)));
                    float _cvt_f32_bf16_192;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_192) : "h"((uint16_t)(_er_packed[42] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_191 + _cvt_f32_bf16_192;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 42] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_193;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_193) : "h"((uint16_t)(_er_old[11])));
                    float _cvt_f32_bf16_194;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_194) : "h"((uint16_t)(_er_packed[43])));
                    _er_aw[0] = _cvt_f32_bf16_193 + _cvt_f32_bf16_194;
                    float _cvt_f32_bf16_195;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_195) : "h"((uint16_t)(_er_old[11] >> 16)));
                    float _cvt_f32_bf16_196;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_196) : "h"((uint16_t)(_er_packed[43] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_195 + _cvt_f32_bf16_196;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 43] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_197;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_197) : "h"((uint16_t)(_er_old[12])));
                    float _cvt_f32_bf16_198;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_198) : "h"((uint16_t)(_er_packed[44])));
                    _er_aw[0] = _cvt_f32_bf16_197 + _cvt_f32_bf16_198;
                    float _cvt_f32_bf16_199;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_199) : "h"((uint16_t)(_er_old[12] >> 16)));
                    float _cvt_f32_bf16_200;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_200) : "h"((uint16_t)(_er_packed[44] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_199 + _cvt_f32_bf16_200;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 44] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_201;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_201) : "h"((uint16_t)(_er_old[13])));
                    float _cvt_f32_bf16_202;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_202) : "h"((uint16_t)(_er_packed[45])));
                    _er_aw[0] = _cvt_f32_bf16_201 + _cvt_f32_bf16_202;
                    float _cvt_f32_bf16_203;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_203) : "h"((uint16_t)(_er_old[13] >> 16)));
                    float _cvt_f32_bf16_204;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_204) : "h"((uint16_t)(_er_packed[45] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_203 + _cvt_f32_bf16_204;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 45] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_205;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_205) : "h"((uint16_t)(_er_old[14])));
                    float _cvt_f32_bf16_206;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_206) : "h"((uint16_t)(_er_packed[46])));
                    _er_aw[0] = _cvt_f32_bf16_205 + _cvt_f32_bf16_206;
                    float _cvt_f32_bf16_207;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_207) : "h"((uint16_t)(_er_old[14] >> 16)));
                    float _cvt_f32_bf16_208;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_208) : "h"((uint16_t)(_er_packed[46] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_207 + _cvt_f32_bf16_208;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 46] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_209;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_209) : "h"((uint16_t)(_er_old[15])));
                    float _cvt_f32_bf16_210;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_210) : "h"((uint16_t)(_er_packed[47])));
                    _er_aw[0] = _cvt_f32_bf16_209 + _cvt_f32_bf16_210;
                    float _cvt_f32_bf16_211;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_211) : "h"((uint16_t)(_er_old[15] >> 16)));
                    float _cvt_f32_bf16_212;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_212) : "h"((uint16_t)(_er_packed[47] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_211 + _cvt_f32_bf16_212;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 47] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_213 = reinterpret_cast<const unsigned*>(_er_packed + (40));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 80))), "r"(_raw_stv8_213[0]), "r"(_raw_stv8_213[1]), "r"(_raw_stv8_213[2]), "r"(_raw_stv8_213[3]), "r"(_raw_stv8_213[4]), "r"(_raw_stv8_213[5]), "r"(_raw_stv8_213[6]), "r"(_raw_stv8_213[7]) : "memory");
                    }
                    float _cvt_f32_bf16_214;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_214) : "h"((uint16_t)(_er_old[16])));
                    float _cvt_f32_bf16_215;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_215) : "h"((uint16_t)(_er_packed[48])));
                    _er_aw[0] = _cvt_f32_bf16_214 + _cvt_f32_bf16_215;
                    float _cvt_f32_bf16_216;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_216) : "h"((uint16_t)(_er_old[16] >> 16)));
                    float _cvt_f32_bf16_217;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_217) : "h"((uint16_t)(_er_packed[48] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_216 + _cvt_f32_bf16_217;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 48] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_218;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_218) : "h"((uint16_t)(_er_old[17])));
                    float _cvt_f32_bf16_219;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_219) : "h"((uint16_t)(_er_packed[49])));
                    _er_aw[0] = _cvt_f32_bf16_218 + _cvt_f32_bf16_219;
                    float _cvt_f32_bf16_220;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_220) : "h"((uint16_t)(_er_old[17] >> 16)));
                    float _cvt_f32_bf16_221;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_221) : "h"((uint16_t)(_er_packed[49] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_220 + _cvt_f32_bf16_221;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 49] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_222;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_222) : "h"((uint16_t)(_er_old[18])));
                    float _cvt_f32_bf16_223;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_223) : "h"((uint16_t)(_er_packed[50])));
                    _er_aw[0] = _cvt_f32_bf16_222 + _cvt_f32_bf16_223;
                    float _cvt_f32_bf16_224;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_224) : "h"((uint16_t)(_er_old[18] >> 16)));
                    float _cvt_f32_bf16_225;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_225) : "h"((uint16_t)(_er_packed[50] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_224 + _cvt_f32_bf16_225;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 50] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_226;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_226) : "h"((uint16_t)(_er_old[19])));
                    float _cvt_f32_bf16_227;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_227) : "h"((uint16_t)(_er_packed[51])));
                    _er_aw[0] = _cvt_f32_bf16_226 + _cvt_f32_bf16_227;
                    float _cvt_f32_bf16_228;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_228) : "h"((uint16_t)(_er_old[19] >> 16)));
                    float _cvt_f32_bf16_229;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_229) : "h"((uint16_t)(_er_packed[51] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_228 + _cvt_f32_bf16_229;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 51] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_230;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_230) : "h"((uint16_t)(_er_old[20])));
                    float _cvt_f32_bf16_231;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_231) : "h"((uint16_t)(_er_packed[52])));
                    _er_aw[0] = _cvt_f32_bf16_230 + _cvt_f32_bf16_231;
                    float _cvt_f32_bf16_232;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_232) : "h"((uint16_t)(_er_old[20] >> 16)));
                    float _cvt_f32_bf16_233;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_233) : "h"((uint16_t)(_er_packed[52] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_232 + _cvt_f32_bf16_233;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 52] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_234;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_234) : "h"((uint16_t)(_er_old[21])));
                    float _cvt_f32_bf16_235;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_235) : "h"((uint16_t)(_er_packed[53])));
                    _er_aw[0] = _cvt_f32_bf16_234 + _cvt_f32_bf16_235;
                    float _cvt_f32_bf16_236;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_236) : "h"((uint16_t)(_er_old[21] >> 16)));
                    float _cvt_f32_bf16_237;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_237) : "h"((uint16_t)(_er_packed[53] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_236 + _cvt_f32_bf16_237;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 53] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_238;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_238) : "h"((uint16_t)(_er_old[22])));
                    float _cvt_f32_bf16_239;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_239) : "h"((uint16_t)(_er_packed[54])));
                    _er_aw[0] = _cvt_f32_bf16_238 + _cvt_f32_bf16_239;
                    float _cvt_f32_bf16_240;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_240) : "h"((uint16_t)(_er_old[22] >> 16)));
                    float _cvt_f32_bf16_241;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_241) : "h"((uint16_t)(_er_packed[54] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_240 + _cvt_f32_bf16_241;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 54] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_242;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_242) : "h"((uint16_t)(_er_old[23])));
                    float _cvt_f32_bf16_243;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_243) : "h"((uint16_t)(_er_packed[55])));
                    _er_aw[0] = _cvt_f32_bf16_242 + _cvt_f32_bf16_243;
                    float _cvt_f32_bf16_244;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_244) : "h"((uint16_t)(_er_old[23] >> 16)));
                    float _cvt_f32_bf16_245;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_245) : "h"((uint16_t)(_er_packed[55] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_244 + _cvt_f32_bf16_245;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 55] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_246 = reinterpret_cast<const unsigned*>(_er_packed + (48));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 96))), "r"(_raw_stv8_246[0]), "r"(_raw_stv8_246[1]), "r"(_raw_stv8_246[2]), "r"(_raw_stv8_246[3]), "r"(_raw_stv8_246[4]), "r"(_raw_stv8_246[5]), "r"(_raw_stv8_246[6]), "r"(_raw_stv8_246[7]) : "memory");
                    }
                    float _cvt_f32_bf16_247;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_247) : "h"((uint16_t)(_er_old[24])));
                    float _cvt_f32_bf16_248;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_248) : "h"((uint16_t)(_er_packed[56])));
                    _er_aw[0] = _cvt_f32_bf16_247 + _cvt_f32_bf16_248;
                    float _cvt_f32_bf16_249;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_249) : "h"((uint16_t)(_er_old[24] >> 16)));
                    float _cvt_f32_bf16_250;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_250) : "h"((uint16_t)(_er_packed[56] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_249 + _cvt_f32_bf16_250;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 56] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_251;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_251) : "h"((uint16_t)(_er_old[25])));
                    float _cvt_f32_bf16_252;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_252) : "h"((uint16_t)(_er_packed[57])));
                    _er_aw[0] = _cvt_f32_bf16_251 + _cvt_f32_bf16_252;
                    float _cvt_f32_bf16_253;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_253) : "h"((uint16_t)(_er_old[25] >> 16)));
                    float _cvt_f32_bf16_254;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_254) : "h"((uint16_t)(_er_packed[57] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_253 + _cvt_f32_bf16_254;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 57] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_255;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_255) : "h"((uint16_t)(_er_old[26])));
                    float _cvt_f32_bf16_256;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_256) : "h"((uint16_t)(_er_packed[58])));
                    _er_aw[0] = _cvt_f32_bf16_255 + _cvt_f32_bf16_256;
                    float _cvt_f32_bf16_257;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_257) : "h"((uint16_t)(_er_old[26] >> 16)));
                    float _cvt_f32_bf16_258;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_258) : "h"((uint16_t)(_er_packed[58] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_257 + _cvt_f32_bf16_258;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 58] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_259;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_259) : "h"((uint16_t)(_er_old[27])));
                    float _cvt_f32_bf16_260;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_260) : "h"((uint16_t)(_er_packed[59])));
                    _er_aw[0] = _cvt_f32_bf16_259 + _cvt_f32_bf16_260;
                    float _cvt_f32_bf16_261;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_261) : "h"((uint16_t)(_er_old[27] >> 16)));
                    float _cvt_f32_bf16_262;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_262) : "h"((uint16_t)(_er_packed[59] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_261 + _cvt_f32_bf16_262;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 59] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_263;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_263) : "h"((uint16_t)(_er_old[28])));
                    float _cvt_f32_bf16_264;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_264) : "h"((uint16_t)(_er_packed[60])));
                    _er_aw[0] = _cvt_f32_bf16_263 + _cvt_f32_bf16_264;
                    float _cvt_f32_bf16_265;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_265) : "h"((uint16_t)(_er_old[28] >> 16)));
                    float _cvt_f32_bf16_266;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_266) : "h"((uint16_t)(_er_packed[60] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_265 + _cvt_f32_bf16_266;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 60] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_267;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_267) : "h"((uint16_t)(_er_old[29])));
                    float _cvt_f32_bf16_268;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_268) : "h"((uint16_t)(_er_packed[61])));
                    _er_aw[0] = _cvt_f32_bf16_267 + _cvt_f32_bf16_268;
                    float _cvt_f32_bf16_269;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_269) : "h"((uint16_t)(_er_old[29] >> 16)));
                    float _cvt_f32_bf16_270;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_270) : "h"((uint16_t)(_er_packed[61] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_269 + _cvt_f32_bf16_270;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 61] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_271;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_271) : "h"((uint16_t)(_er_old[30])));
                    float _cvt_f32_bf16_272;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_272) : "h"((uint16_t)(_er_packed[62])));
                    _er_aw[0] = _cvt_f32_bf16_271 + _cvt_f32_bf16_272;
                    float _cvt_f32_bf16_273;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_273) : "h"((uint16_t)(_er_old[30] >> 16)));
                    float _cvt_f32_bf16_274;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_274) : "h"((uint16_t)(_er_packed[62] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_273 + _cvt_f32_bf16_274;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 62] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_275;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_275) : "h"((uint16_t)(_er_old[31])));
                    float _cvt_f32_bf16_276;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_276) : "h"((uint16_t)(_er_packed[63])));
                    _er_aw[0] = _cvt_f32_bf16_275 + _cvt_f32_bf16_276;
                    float _cvt_f32_bf16_277;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_277) : "h"((uint16_t)(_er_old[31] >> 16)));
                    float _cvt_f32_bf16_278;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_278) : "h"((uint16_t)(_er_packed[63] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_277 + _cvt_f32_bf16_278;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 63] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_279 = reinterpret_cast<const unsigned*>(_er_packed + (56));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 112))), "r"(_raw_stv8_279[0]), "r"(_raw_stv8_279[1]), "r"(_raw_stv8_279[2]), "r"(_raw_stv8_279[3]), "r"(_raw_stv8_279[4]), "r"(_raw_stv8_279[5]), "r"(_raw_stv8_279[6]), "r"(_raw_stv8_279[7]) : "memory");
                    }
                    {
                        uint4 _uv4_280 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 256)) + 0);
                        _er_old[0 + 0] = _uv4_280.x;
                        _er_old[0 + 1] = _uv4_280.y;
                        _er_old[0 + 2] = _uv4_280.z;
                        _er_old[0 + 3] = _uv4_280.w;
                    }
                    {
                        uint4 _uv4_281 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 264)) + 0);
                        _er_old[4 + 0] = _uv4_281.x;
                        _er_old[4 + 1] = _uv4_281.y;
                        _er_old[4 + 2] = _uv4_281.z;
                        _er_old[4 + 3] = _uv4_281.w;
                    }
                    {
                        uint4 _uv4_282 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 272)) + 0);
                        _er_old[8 + 0] = _uv4_282.x;
                        _er_old[8 + 1] = _uv4_282.y;
                        _er_old[8 + 2] = _uv4_282.z;
                        _er_old[8 + 3] = _uv4_282.w;
                    }
                    {
                        uint4 _uv4_283 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 280)) + 0);
                        _er_old[12 + 0] = _uv4_283.x;
                        _er_old[12 + 1] = _uv4_283.y;
                        _er_old[12 + 2] = _uv4_283.z;
                        _er_old[12 + 3] = _uv4_283.w;
                    }
                    {
                        uint4 _uv4_284 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 288)) + 0);
                        _er_old[16 + 0] = _uv4_284.x;
                        _er_old[16 + 1] = _uv4_284.y;
                        _er_old[16 + 2] = _uv4_284.z;
                        _er_old[16 + 3] = _uv4_284.w;
                    }
                    {
                        uint4 _uv4_285 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 296)) + 0);
                        _er_old[20 + 0] = _uv4_285.x;
                        _er_old[20 + 1] = _uv4_285.y;
                        _er_old[20 + 2] = _uv4_285.z;
                        _er_old[20 + 3] = _uv4_285.w;
                    }
                    {
                        uint4 _uv4_286 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 304)) + 0);
                        _er_old[24 + 0] = _uv4_286.x;
                        _er_old[24 + 1] = _uv4_286.y;
                        _er_old[24 + 2] = _uv4_286.z;
                        _er_old[24 + 3] = _uv4_286.w;
                    }
                    {
                        uint4 _uv4_287 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 312)) + 0);
                        _er_old[28 + 0] = _uv4_287.x;
                        _er_old[28 + 1] = _uv4_287.y;
                        _er_old[28 + 2] = _uv4_287.z;
                        _er_old[28 + 3] = _uv4_287.w;
                    }
                    float _cvt_f32_bf16_288;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_288) : "h"((uint16_t)(_er_old[0])));
                    float _cvt_f32_bf16_289;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_289) : "h"((uint16_t)(_er_packed[64])));
                    _er_aw[0] = _cvt_f32_bf16_288 + _cvt_f32_bf16_289;
                    float _cvt_f32_bf16_290;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_290) : "h"((uint16_t)(_er_old[0] >> 16)));
                    float _cvt_f32_bf16_291;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_291) : "h"((uint16_t)(_er_packed[64] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_290 + _cvt_f32_bf16_291;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 64] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_292;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_292) : "h"((uint16_t)(_er_old[1])));
                    float _cvt_f32_bf16_293;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_293) : "h"((uint16_t)(_er_packed[65])));
                    _er_aw[0] = _cvt_f32_bf16_292 + _cvt_f32_bf16_293;
                    float _cvt_f32_bf16_294;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_294) : "h"((uint16_t)(_er_old[1] >> 16)));
                    float _cvt_f32_bf16_295;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_295) : "h"((uint16_t)(_er_packed[65] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_294 + _cvt_f32_bf16_295;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 65] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_296;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_296) : "h"((uint16_t)(_er_old[2])));
                    float _cvt_f32_bf16_297;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_297) : "h"((uint16_t)(_er_packed[66])));
                    _er_aw[0] = _cvt_f32_bf16_296 + _cvt_f32_bf16_297;
                    float _cvt_f32_bf16_298;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_298) : "h"((uint16_t)(_er_old[2] >> 16)));
                    float _cvt_f32_bf16_299;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_299) : "h"((uint16_t)(_er_packed[66] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_298 + _cvt_f32_bf16_299;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 66] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_300;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_300) : "h"((uint16_t)(_er_old[3])));
                    float _cvt_f32_bf16_301;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_301) : "h"((uint16_t)(_er_packed[67])));
                    _er_aw[0] = _cvt_f32_bf16_300 + _cvt_f32_bf16_301;
                    float _cvt_f32_bf16_302;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_302) : "h"((uint16_t)(_er_old[3] >> 16)));
                    float _cvt_f32_bf16_303;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_303) : "h"((uint16_t)(_er_packed[67] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_302 + _cvt_f32_bf16_303;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 67] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_304;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_304) : "h"((uint16_t)(_er_old[4])));
                    float _cvt_f32_bf16_305;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_305) : "h"((uint16_t)(_er_packed[68])));
                    _er_aw[0] = _cvt_f32_bf16_304 + _cvt_f32_bf16_305;
                    float _cvt_f32_bf16_306;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_306) : "h"((uint16_t)(_er_old[4] >> 16)));
                    float _cvt_f32_bf16_307;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_307) : "h"((uint16_t)(_er_packed[68] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_306 + _cvt_f32_bf16_307;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 68] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_308;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_308) : "h"((uint16_t)(_er_old[5])));
                    float _cvt_f32_bf16_309;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_309) : "h"((uint16_t)(_er_packed[69])));
                    _er_aw[0] = _cvt_f32_bf16_308 + _cvt_f32_bf16_309;
                    float _cvt_f32_bf16_310;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_310) : "h"((uint16_t)(_er_old[5] >> 16)));
                    float _cvt_f32_bf16_311;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_311) : "h"((uint16_t)(_er_packed[69] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_310 + _cvt_f32_bf16_311;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 69] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_312;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_312) : "h"((uint16_t)(_er_old[6])));
                    float _cvt_f32_bf16_313;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_313) : "h"((uint16_t)(_er_packed[70])));
                    _er_aw[0] = _cvt_f32_bf16_312 + _cvt_f32_bf16_313;
                    float _cvt_f32_bf16_314;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_314) : "h"((uint16_t)(_er_old[6] >> 16)));
                    float _cvt_f32_bf16_315;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_315) : "h"((uint16_t)(_er_packed[70] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_314 + _cvt_f32_bf16_315;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 70] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_316;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_316) : "h"((uint16_t)(_er_old[7])));
                    float _cvt_f32_bf16_317;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_317) : "h"((uint16_t)(_er_packed[71])));
                    _er_aw[0] = _cvt_f32_bf16_316 + _cvt_f32_bf16_317;
                    float _cvt_f32_bf16_318;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_318) : "h"((uint16_t)(_er_old[7] >> 16)));
                    float _cvt_f32_bf16_319;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_319) : "h"((uint16_t)(_er_packed[71] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_318 + _cvt_f32_bf16_319;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 71] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_320 = reinterpret_cast<const unsigned*>(_er_packed + (64));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 256))), "r"(_raw_stv8_320[0]), "r"(_raw_stv8_320[1]), "r"(_raw_stv8_320[2]), "r"(_raw_stv8_320[3]), "r"(_raw_stv8_320[4]), "r"(_raw_stv8_320[5]), "r"(_raw_stv8_320[6]), "r"(_raw_stv8_320[7]) : "memory");
                    }
                    float _cvt_f32_bf16_321;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_321) : "h"((uint16_t)(_er_old[8])));
                    float _cvt_f32_bf16_322;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_322) : "h"((uint16_t)(_er_packed[72])));
                    _er_aw[0] = _cvt_f32_bf16_321 + _cvt_f32_bf16_322;
                    float _cvt_f32_bf16_323;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_323) : "h"((uint16_t)(_er_old[8] >> 16)));
                    float _cvt_f32_bf16_324;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_324) : "h"((uint16_t)(_er_packed[72] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_323 + _cvt_f32_bf16_324;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 72] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_325;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_325) : "h"((uint16_t)(_er_old[9])));
                    float _cvt_f32_bf16_326;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_326) : "h"((uint16_t)(_er_packed[73])));
                    _er_aw[0] = _cvt_f32_bf16_325 + _cvt_f32_bf16_326;
                    float _cvt_f32_bf16_327;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_327) : "h"((uint16_t)(_er_old[9] >> 16)));
                    float _cvt_f32_bf16_328;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_328) : "h"((uint16_t)(_er_packed[73] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_327 + _cvt_f32_bf16_328;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 73] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_329;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_329) : "h"((uint16_t)(_er_old[10])));
                    float _cvt_f32_bf16_330;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_330) : "h"((uint16_t)(_er_packed[74])));
                    _er_aw[0] = _cvt_f32_bf16_329 + _cvt_f32_bf16_330;
                    float _cvt_f32_bf16_331;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_331) : "h"((uint16_t)(_er_old[10] >> 16)));
                    float _cvt_f32_bf16_332;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_332) : "h"((uint16_t)(_er_packed[74] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_331 + _cvt_f32_bf16_332;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 74] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_333;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_333) : "h"((uint16_t)(_er_old[11])));
                    float _cvt_f32_bf16_334;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_334) : "h"((uint16_t)(_er_packed[75])));
                    _er_aw[0] = _cvt_f32_bf16_333 + _cvt_f32_bf16_334;
                    float _cvt_f32_bf16_335;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_335) : "h"((uint16_t)(_er_old[11] >> 16)));
                    float _cvt_f32_bf16_336;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_336) : "h"((uint16_t)(_er_packed[75] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_335 + _cvt_f32_bf16_336;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 75] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_337;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_337) : "h"((uint16_t)(_er_old[12])));
                    float _cvt_f32_bf16_338;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_338) : "h"((uint16_t)(_er_packed[76])));
                    _er_aw[0] = _cvt_f32_bf16_337 + _cvt_f32_bf16_338;
                    float _cvt_f32_bf16_339;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_339) : "h"((uint16_t)(_er_old[12] >> 16)));
                    float _cvt_f32_bf16_340;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_340) : "h"((uint16_t)(_er_packed[76] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_339 + _cvt_f32_bf16_340;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 76] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_341;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_341) : "h"((uint16_t)(_er_old[13])));
                    float _cvt_f32_bf16_342;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_342) : "h"((uint16_t)(_er_packed[77])));
                    _er_aw[0] = _cvt_f32_bf16_341 + _cvt_f32_bf16_342;
                    float _cvt_f32_bf16_343;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_343) : "h"((uint16_t)(_er_old[13] >> 16)));
                    float _cvt_f32_bf16_344;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_344) : "h"((uint16_t)(_er_packed[77] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_343 + _cvt_f32_bf16_344;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 77] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_345;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_345) : "h"((uint16_t)(_er_old[14])));
                    float _cvt_f32_bf16_346;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_346) : "h"((uint16_t)(_er_packed[78])));
                    _er_aw[0] = _cvt_f32_bf16_345 + _cvt_f32_bf16_346;
                    float _cvt_f32_bf16_347;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_347) : "h"((uint16_t)(_er_old[14] >> 16)));
                    float _cvt_f32_bf16_348;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_348) : "h"((uint16_t)(_er_packed[78] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_347 + _cvt_f32_bf16_348;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 78] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_349;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_349) : "h"((uint16_t)(_er_old[15])));
                    float _cvt_f32_bf16_350;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_350) : "h"((uint16_t)(_er_packed[79])));
                    _er_aw[0] = _cvt_f32_bf16_349 + _cvt_f32_bf16_350;
                    float _cvt_f32_bf16_351;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_351) : "h"((uint16_t)(_er_old[15] >> 16)));
                    float _cvt_f32_bf16_352;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_352) : "h"((uint16_t)(_er_packed[79] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_351 + _cvt_f32_bf16_352;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 79] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_353 = reinterpret_cast<const unsigned*>(_er_packed + (72));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 272))), "r"(_raw_stv8_353[0]), "r"(_raw_stv8_353[1]), "r"(_raw_stv8_353[2]), "r"(_raw_stv8_353[3]), "r"(_raw_stv8_353[4]), "r"(_raw_stv8_353[5]), "r"(_raw_stv8_353[6]), "r"(_raw_stv8_353[7]) : "memory");
                    }
                    float _cvt_f32_bf16_354;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_354) : "h"((uint16_t)(_er_old[16])));
                    float _cvt_f32_bf16_355;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_355) : "h"((uint16_t)(_er_packed[80])));
                    _er_aw[0] = _cvt_f32_bf16_354 + _cvt_f32_bf16_355;
                    float _cvt_f32_bf16_356;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_356) : "h"((uint16_t)(_er_old[16] >> 16)));
                    float _cvt_f32_bf16_357;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_357) : "h"((uint16_t)(_er_packed[80] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_356 + _cvt_f32_bf16_357;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 80] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_358;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_358) : "h"((uint16_t)(_er_old[17])));
                    float _cvt_f32_bf16_359;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_359) : "h"((uint16_t)(_er_packed[81])));
                    _er_aw[0] = _cvt_f32_bf16_358 + _cvt_f32_bf16_359;
                    float _cvt_f32_bf16_360;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_360) : "h"((uint16_t)(_er_old[17] >> 16)));
                    float _cvt_f32_bf16_361;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_361) : "h"((uint16_t)(_er_packed[81] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_360 + _cvt_f32_bf16_361;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 81] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_362;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_362) : "h"((uint16_t)(_er_old[18])));
                    float _cvt_f32_bf16_363;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_363) : "h"((uint16_t)(_er_packed[82])));
                    _er_aw[0] = _cvt_f32_bf16_362 + _cvt_f32_bf16_363;
                    float _cvt_f32_bf16_364;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_364) : "h"((uint16_t)(_er_old[18] >> 16)));
                    float _cvt_f32_bf16_365;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_365) : "h"((uint16_t)(_er_packed[82] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_364 + _cvt_f32_bf16_365;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 82] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_366;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_366) : "h"((uint16_t)(_er_old[19])));
                    float _cvt_f32_bf16_367;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_367) : "h"((uint16_t)(_er_packed[83])));
                    _er_aw[0] = _cvt_f32_bf16_366 + _cvt_f32_bf16_367;
                    float _cvt_f32_bf16_368;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_368) : "h"((uint16_t)(_er_old[19] >> 16)));
                    float _cvt_f32_bf16_369;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_369) : "h"((uint16_t)(_er_packed[83] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_368 + _cvt_f32_bf16_369;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 83] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_370;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_370) : "h"((uint16_t)(_er_old[20])));
                    float _cvt_f32_bf16_371;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_371) : "h"((uint16_t)(_er_packed[84])));
                    _er_aw[0] = _cvt_f32_bf16_370 + _cvt_f32_bf16_371;
                    float _cvt_f32_bf16_372;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_372) : "h"((uint16_t)(_er_old[20] >> 16)));
                    float _cvt_f32_bf16_373;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_373) : "h"((uint16_t)(_er_packed[84] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_372 + _cvt_f32_bf16_373;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 84] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_374;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_374) : "h"((uint16_t)(_er_old[21])));
                    float _cvt_f32_bf16_375;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_375) : "h"((uint16_t)(_er_packed[85])));
                    _er_aw[0] = _cvt_f32_bf16_374 + _cvt_f32_bf16_375;
                    float _cvt_f32_bf16_376;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_376) : "h"((uint16_t)(_er_old[21] >> 16)));
                    float _cvt_f32_bf16_377;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_377) : "h"((uint16_t)(_er_packed[85] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_376 + _cvt_f32_bf16_377;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 85] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_378;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_378) : "h"((uint16_t)(_er_old[22])));
                    float _cvt_f32_bf16_379;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_379) : "h"((uint16_t)(_er_packed[86])));
                    _er_aw[0] = _cvt_f32_bf16_378 + _cvt_f32_bf16_379;
                    float _cvt_f32_bf16_380;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_380) : "h"((uint16_t)(_er_old[22] >> 16)));
                    float _cvt_f32_bf16_381;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_381) : "h"((uint16_t)(_er_packed[86] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_380 + _cvt_f32_bf16_381;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 86] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_382;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_382) : "h"((uint16_t)(_er_old[23])));
                    float _cvt_f32_bf16_383;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_383) : "h"((uint16_t)(_er_packed[87])));
                    _er_aw[0] = _cvt_f32_bf16_382 + _cvt_f32_bf16_383;
                    float _cvt_f32_bf16_384;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_384) : "h"((uint16_t)(_er_old[23] >> 16)));
                    float _cvt_f32_bf16_385;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_385) : "h"((uint16_t)(_er_packed[87] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_384 + _cvt_f32_bf16_385;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 87] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_386 = reinterpret_cast<const unsigned*>(_er_packed + (80));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 288))), "r"(_raw_stv8_386[0]), "r"(_raw_stv8_386[1]), "r"(_raw_stv8_386[2]), "r"(_raw_stv8_386[3]), "r"(_raw_stv8_386[4]), "r"(_raw_stv8_386[5]), "r"(_raw_stv8_386[6]), "r"(_raw_stv8_386[7]) : "memory");
                    }
                    float _cvt_f32_bf16_387;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_387) : "h"((uint16_t)(_er_old[24])));
                    float _cvt_f32_bf16_388;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_388) : "h"((uint16_t)(_er_packed[88])));
                    _er_aw[0] = _cvt_f32_bf16_387 + _cvt_f32_bf16_388;
                    float _cvt_f32_bf16_389;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_389) : "h"((uint16_t)(_er_old[24] >> 16)));
                    float _cvt_f32_bf16_390;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_390) : "h"((uint16_t)(_er_packed[88] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_389 + _cvt_f32_bf16_390;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 88] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_391;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_391) : "h"((uint16_t)(_er_old[25])));
                    float _cvt_f32_bf16_392;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_392) : "h"((uint16_t)(_er_packed[89])));
                    _er_aw[0] = _cvt_f32_bf16_391 + _cvt_f32_bf16_392;
                    float _cvt_f32_bf16_393;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_393) : "h"((uint16_t)(_er_old[25] >> 16)));
                    float _cvt_f32_bf16_394;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_394) : "h"((uint16_t)(_er_packed[89] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_393 + _cvt_f32_bf16_394;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 89] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_395;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_395) : "h"((uint16_t)(_er_old[26])));
                    float _cvt_f32_bf16_396;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_396) : "h"((uint16_t)(_er_packed[90])));
                    _er_aw[0] = _cvt_f32_bf16_395 + _cvt_f32_bf16_396;
                    float _cvt_f32_bf16_397;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_397) : "h"((uint16_t)(_er_old[26] >> 16)));
                    float _cvt_f32_bf16_398;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_398) : "h"((uint16_t)(_er_packed[90] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_397 + _cvt_f32_bf16_398;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 90] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_399;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_399) : "h"((uint16_t)(_er_old[27])));
                    float _cvt_f32_bf16_400;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_400) : "h"((uint16_t)(_er_packed[91])));
                    _er_aw[0] = _cvt_f32_bf16_399 + _cvt_f32_bf16_400;
                    float _cvt_f32_bf16_401;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_401) : "h"((uint16_t)(_er_old[27] >> 16)));
                    float _cvt_f32_bf16_402;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_402) : "h"((uint16_t)(_er_packed[91] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_401 + _cvt_f32_bf16_402;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 91] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_403;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_403) : "h"((uint16_t)(_er_old[28])));
                    float _cvt_f32_bf16_404;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_404) : "h"((uint16_t)(_er_packed[92])));
                    _er_aw[0] = _cvt_f32_bf16_403 + _cvt_f32_bf16_404;
                    float _cvt_f32_bf16_405;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_405) : "h"((uint16_t)(_er_old[28] >> 16)));
                    float _cvt_f32_bf16_406;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_406) : "h"((uint16_t)(_er_packed[92] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_405 + _cvt_f32_bf16_406;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 92] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_407;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_407) : "h"((uint16_t)(_er_old[29])));
                    float _cvt_f32_bf16_408;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_408) : "h"((uint16_t)(_er_packed[93])));
                    _er_aw[0] = _cvt_f32_bf16_407 + _cvt_f32_bf16_408;
                    float _cvt_f32_bf16_409;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_409) : "h"((uint16_t)(_er_old[29] >> 16)));
                    float _cvt_f32_bf16_410;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_410) : "h"((uint16_t)(_er_packed[93] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_409 + _cvt_f32_bf16_410;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 93] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_411;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_411) : "h"((uint16_t)(_er_old[30])));
                    float _cvt_f32_bf16_412;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_412) : "h"((uint16_t)(_er_packed[94])));
                    _er_aw[0] = _cvt_f32_bf16_411 + _cvt_f32_bf16_412;
                    float _cvt_f32_bf16_413;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_413) : "h"((uint16_t)(_er_old[30] >> 16)));
                    float _cvt_f32_bf16_414;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_414) : "h"((uint16_t)(_er_packed[94] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_413 + _cvt_f32_bf16_414;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 94] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_415;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_415) : "h"((uint16_t)(_er_old[31])));
                    float _cvt_f32_bf16_416;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_416) : "h"((uint16_t)(_er_packed[95])));
                    _er_aw[0] = _cvt_f32_bf16_415 + _cvt_f32_bf16_416;
                    float _cvt_f32_bf16_417;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_417) : "h"((uint16_t)(_er_old[31] >> 16)));
                    float _cvt_f32_bf16_418;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_418) : "h"((uint16_t)(_er_packed[95] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_417 + _cvt_f32_bf16_418;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 95] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_419 = reinterpret_cast<const unsigned*>(_er_packed + (88));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 304))), "r"(_raw_stv8_419[0]), "r"(_raw_stv8_419[1]), "r"(_raw_stv8_419[2]), "r"(_raw_stv8_419[3]), "r"(_raw_stv8_419[4]), "r"(_raw_stv8_419[5]), "r"(_raw_stv8_419[6]), "r"(_raw_stv8_419[7]) : "memory");
                    }
                    {
                        uint4 _uv4_420 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 320)) + 0);
                        _er_old[0 + 0] = _uv4_420.x;
                        _er_old[0 + 1] = _uv4_420.y;
                        _er_old[0 + 2] = _uv4_420.z;
                        _er_old[0 + 3] = _uv4_420.w;
                    }
                    {
                        uint4 _uv4_421 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 328)) + 0);
                        _er_old[4 + 0] = _uv4_421.x;
                        _er_old[4 + 1] = _uv4_421.y;
                        _er_old[4 + 2] = _uv4_421.z;
                        _er_old[4 + 3] = _uv4_421.w;
                    }
                    {
                        uint4 _uv4_422 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 336)) + 0);
                        _er_old[8 + 0] = _uv4_422.x;
                        _er_old[8 + 1] = _uv4_422.y;
                        _er_old[8 + 2] = _uv4_422.z;
                        _er_old[8 + 3] = _uv4_422.w;
                    }
                    {
                        uint4 _uv4_423 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 344)) + 0);
                        _er_old[12 + 0] = _uv4_423.x;
                        _er_old[12 + 1] = _uv4_423.y;
                        _er_old[12 + 2] = _uv4_423.z;
                        _er_old[12 + 3] = _uv4_423.w;
                    }
                    {
                        uint4 _uv4_424 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 352)) + 0);
                        _er_old[16 + 0] = _uv4_424.x;
                        _er_old[16 + 1] = _uv4_424.y;
                        _er_old[16 + 2] = _uv4_424.z;
                        _er_old[16 + 3] = _uv4_424.w;
                    }
                    {
                        uint4 _uv4_425 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 360)) + 0);
                        _er_old[20 + 0] = _uv4_425.x;
                        _er_old[20 + 1] = _uv4_425.y;
                        _er_old[20 + 2] = _uv4_425.z;
                        _er_old[20 + 3] = _uv4_425.w;
                    }
                    {
                        uint4 _uv4_426 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 368)) + 0);
                        _er_old[24 + 0] = _uv4_426.x;
                        _er_old[24 + 1] = _uv4_426.y;
                        _er_old[24 + 2] = _uv4_426.z;
                        _er_old[24 + 3] = _uv4_426.w;
                    }
                    {
                        uint4 _uv4_427 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out + 376)) + 0);
                        _er_old[28 + 0] = _uv4_427.x;
                        _er_old[28 + 1] = _uv4_427.y;
                        _er_old[28 + 2] = _uv4_427.z;
                        _er_old[28 + 3] = _uv4_427.w;
                    }
                    float _cvt_f32_bf16_428;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_428) : "h"((uint16_t)(_er_old[0])));
                    float _cvt_f32_bf16_429;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_429) : "h"((uint16_t)(_er_packed[96])));
                    _er_aw[0] = _cvt_f32_bf16_428 + _cvt_f32_bf16_429;
                    float _cvt_f32_bf16_430;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_430) : "h"((uint16_t)(_er_old[0] >> 16)));
                    float _cvt_f32_bf16_431;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_431) : "h"((uint16_t)(_er_packed[96] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_430 + _cvt_f32_bf16_431;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 96] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_432;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_432) : "h"((uint16_t)(_er_old[1])));
                    float _cvt_f32_bf16_433;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_433) : "h"((uint16_t)(_er_packed[97])));
                    _er_aw[0] = _cvt_f32_bf16_432 + _cvt_f32_bf16_433;
                    float _cvt_f32_bf16_434;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_434) : "h"((uint16_t)(_er_old[1] >> 16)));
                    float _cvt_f32_bf16_435;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_435) : "h"((uint16_t)(_er_packed[97] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_434 + _cvt_f32_bf16_435;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 97] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_436;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_436) : "h"((uint16_t)(_er_old[2])));
                    float _cvt_f32_bf16_437;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_437) : "h"((uint16_t)(_er_packed[98])));
                    _er_aw[0] = _cvt_f32_bf16_436 + _cvt_f32_bf16_437;
                    float _cvt_f32_bf16_438;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_438) : "h"((uint16_t)(_er_old[2] >> 16)));
                    float _cvt_f32_bf16_439;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_439) : "h"((uint16_t)(_er_packed[98] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_438 + _cvt_f32_bf16_439;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 98] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_440;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_440) : "h"((uint16_t)(_er_old[3])));
                    float _cvt_f32_bf16_441;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_441) : "h"((uint16_t)(_er_packed[99])));
                    _er_aw[0] = _cvt_f32_bf16_440 + _cvt_f32_bf16_441;
                    float _cvt_f32_bf16_442;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_442) : "h"((uint16_t)(_er_old[3] >> 16)));
                    float _cvt_f32_bf16_443;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_443) : "h"((uint16_t)(_er_packed[99] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_442 + _cvt_f32_bf16_443;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 99] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_444;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_444) : "h"((uint16_t)(_er_old[4])));
                    float _cvt_f32_bf16_445;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_445) : "h"((uint16_t)(_er_packed[100])));
                    _er_aw[0] = _cvt_f32_bf16_444 + _cvt_f32_bf16_445;
                    float _cvt_f32_bf16_446;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_446) : "h"((uint16_t)(_er_old[4] >> 16)));
                    float _cvt_f32_bf16_447;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_447) : "h"((uint16_t)(_er_packed[100] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_446 + _cvt_f32_bf16_447;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 100] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_448;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_448) : "h"((uint16_t)(_er_old[5])));
                    float _cvt_f32_bf16_449;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_449) : "h"((uint16_t)(_er_packed[101])));
                    _er_aw[0] = _cvt_f32_bf16_448 + _cvt_f32_bf16_449;
                    float _cvt_f32_bf16_450;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_450) : "h"((uint16_t)(_er_old[5] >> 16)));
                    float _cvt_f32_bf16_451;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_451) : "h"((uint16_t)(_er_packed[101] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_450 + _cvt_f32_bf16_451;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 101] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_452;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_452) : "h"((uint16_t)(_er_old[6])));
                    float _cvt_f32_bf16_453;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_453) : "h"((uint16_t)(_er_packed[102])));
                    _er_aw[0] = _cvt_f32_bf16_452 + _cvt_f32_bf16_453;
                    float _cvt_f32_bf16_454;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_454) : "h"((uint16_t)(_er_old[6] >> 16)));
                    float _cvt_f32_bf16_455;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_455) : "h"((uint16_t)(_er_packed[102] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_454 + _cvt_f32_bf16_455;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 102] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_456;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_456) : "h"((uint16_t)(_er_old[7])));
                    float _cvt_f32_bf16_457;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_457) : "h"((uint16_t)(_er_packed[103])));
                    _er_aw[0] = _cvt_f32_bf16_456 + _cvt_f32_bf16_457;
                    float _cvt_f32_bf16_458;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_458) : "h"((uint16_t)(_er_old[7] >> 16)));
                    float _cvt_f32_bf16_459;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_459) : "h"((uint16_t)(_er_packed[103] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_458 + _cvt_f32_bf16_459;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 103] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_460 = reinterpret_cast<const unsigned*>(_er_packed + (96));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 320))), "r"(_raw_stv8_460[0]), "r"(_raw_stv8_460[1]), "r"(_raw_stv8_460[2]), "r"(_raw_stv8_460[3]), "r"(_raw_stv8_460[4]), "r"(_raw_stv8_460[5]), "r"(_raw_stv8_460[6]), "r"(_raw_stv8_460[7]) : "memory");
                    }
                    float _cvt_f32_bf16_461;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_461) : "h"((uint16_t)(_er_old[8])));
                    float _cvt_f32_bf16_462;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_462) : "h"((uint16_t)(_er_packed[104])));
                    _er_aw[0] = _cvt_f32_bf16_461 + _cvt_f32_bf16_462;
                    float _cvt_f32_bf16_463;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_463) : "h"((uint16_t)(_er_old[8] >> 16)));
                    float _cvt_f32_bf16_464;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_464) : "h"((uint16_t)(_er_packed[104] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_463 + _cvt_f32_bf16_464;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 104] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_465;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_465) : "h"((uint16_t)(_er_old[9])));
                    float _cvt_f32_bf16_466;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_466) : "h"((uint16_t)(_er_packed[105])));
                    _er_aw[0] = _cvt_f32_bf16_465 + _cvt_f32_bf16_466;
                    float _cvt_f32_bf16_467;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_467) : "h"((uint16_t)(_er_old[9] >> 16)));
                    float _cvt_f32_bf16_468;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_468) : "h"((uint16_t)(_er_packed[105] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_467 + _cvt_f32_bf16_468;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 105] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_469;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_469) : "h"((uint16_t)(_er_old[10])));
                    float _cvt_f32_bf16_470;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_470) : "h"((uint16_t)(_er_packed[106])));
                    _er_aw[0] = _cvt_f32_bf16_469 + _cvt_f32_bf16_470;
                    float _cvt_f32_bf16_471;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_471) : "h"((uint16_t)(_er_old[10] >> 16)));
                    float _cvt_f32_bf16_472;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_472) : "h"((uint16_t)(_er_packed[106] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_471 + _cvt_f32_bf16_472;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 106] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_473;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_473) : "h"((uint16_t)(_er_old[11])));
                    float _cvt_f32_bf16_474;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_474) : "h"((uint16_t)(_er_packed[107])));
                    _er_aw[0] = _cvt_f32_bf16_473 + _cvt_f32_bf16_474;
                    float _cvt_f32_bf16_475;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_475) : "h"((uint16_t)(_er_old[11] >> 16)));
                    float _cvt_f32_bf16_476;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_476) : "h"((uint16_t)(_er_packed[107] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_475 + _cvt_f32_bf16_476;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 107] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_477;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_477) : "h"((uint16_t)(_er_old[12])));
                    float _cvt_f32_bf16_478;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_478) : "h"((uint16_t)(_er_packed[108])));
                    _er_aw[0] = _cvt_f32_bf16_477 + _cvt_f32_bf16_478;
                    float _cvt_f32_bf16_479;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_479) : "h"((uint16_t)(_er_old[12] >> 16)));
                    float _cvt_f32_bf16_480;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_480) : "h"((uint16_t)(_er_packed[108] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_479 + _cvt_f32_bf16_480;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 108] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_481;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_481) : "h"((uint16_t)(_er_old[13])));
                    float _cvt_f32_bf16_482;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_482) : "h"((uint16_t)(_er_packed[109])));
                    _er_aw[0] = _cvt_f32_bf16_481 + _cvt_f32_bf16_482;
                    float _cvt_f32_bf16_483;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_483) : "h"((uint16_t)(_er_old[13] >> 16)));
                    float _cvt_f32_bf16_484;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_484) : "h"((uint16_t)(_er_packed[109] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_483 + _cvt_f32_bf16_484;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 109] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_485;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_485) : "h"((uint16_t)(_er_old[14])));
                    float _cvt_f32_bf16_486;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_486) : "h"((uint16_t)(_er_packed[110])));
                    _er_aw[0] = _cvt_f32_bf16_485 + _cvt_f32_bf16_486;
                    float _cvt_f32_bf16_487;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_487) : "h"((uint16_t)(_er_old[14] >> 16)));
                    float _cvt_f32_bf16_488;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_488) : "h"((uint16_t)(_er_packed[110] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_487 + _cvt_f32_bf16_488;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 110] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_489;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_489) : "h"((uint16_t)(_er_old[15])));
                    float _cvt_f32_bf16_490;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_490) : "h"((uint16_t)(_er_packed[111])));
                    _er_aw[0] = _cvt_f32_bf16_489 + _cvt_f32_bf16_490;
                    float _cvt_f32_bf16_491;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_491) : "h"((uint16_t)(_er_old[15] >> 16)));
                    float _cvt_f32_bf16_492;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_492) : "h"((uint16_t)(_er_packed[111] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_491 + _cvt_f32_bf16_492;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 111] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_493 = reinterpret_cast<const unsigned*>(_er_packed + (104));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 336))), "r"(_raw_stv8_493[0]), "r"(_raw_stv8_493[1]), "r"(_raw_stv8_493[2]), "r"(_raw_stv8_493[3]), "r"(_raw_stv8_493[4]), "r"(_raw_stv8_493[5]), "r"(_raw_stv8_493[6]), "r"(_raw_stv8_493[7]) : "memory");
                    }
                    float _cvt_f32_bf16_494;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_494) : "h"((uint16_t)(_er_old[16])));
                    float _cvt_f32_bf16_495;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_495) : "h"((uint16_t)(_er_packed[112])));
                    _er_aw[0] = _cvt_f32_bf16_494 + _cvt_f32_bf16_495;
                    float _cvt_f32_bf16_496;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_496) : "h"((uint16_t)(_er_old[16] >> 16)));
                    float _cvt_f32_bf16_497;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_497) : "h"((uint16_t)(_er_packed[112] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_496 + _cvt_f32_bf16_497;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 112] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_498;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_498) : "h"((uint16_t)(_er_old[17])));
                    float _cvt_f32_bf16_499;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_499) : "h"((uint16_t)(_er_packed[113])));
                    _er_aw[0] = _cvt_f32_bf16_498 + _cvt_f32_bf16_499;
                    float _cvt_f32_bf16_500;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_500) : "h"((uint16_t)(_er_old[17] >> 16)));
                    float _cvt_f32_bf16_501;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_501) : "h"((uint16_t)(_er_packed[113] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_500 + _cvt_f32_bf16_501;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 113] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_502;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_502) : "h"((uint16_t)(_er_old[18])));
                    float _cvt_f32_bf16_503;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_503) : "h"((uint16_t)(_er_packed[114])));
                    _er_aw[0] = _cvt_f32_bf16_502 + _cvt_f32_bf16_503;
                    float _cvt_f32_bf16_504;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_504) : "h"((uint16_t)(_er_old[18] >> 16)));
                    float _cvt_f32_bf16_505;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_505) : "h"((uint16_t)(_er_packed[114] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_504 + _cvt_f32_bf16_505;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 114] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_506;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_506) : "h"((uint16_t)(_er_old[19])));
                    float _cvt_f32_bf16_507;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_507) : "h"((uint16_t)(_er_packed[115])));
                    _er_aw[0] = _cvt_f32_bf16_506 + _cvt_f32_bf16_507;
                    float _cvt_f32_bf16_508;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_508) : "h"((uint16_t)(_er_old[19] >> 16)));
                    float _cvt_f32_bf16_509;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_509) : "h"((uint16_t)(_er_packed[115] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_508 + _cvt_f32_bf16_509;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 115] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_510;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_510) : "h"((uint16_t)(_er_old[20])));
                    float _cvt_f32_bf16_511;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_511) : "h"((uint16_t)(_er_packed[116])));
                    _er_aw[0] = _cvt_f32_bf16_510 + _cvt_f32_bf16_511;
                    float _cvt_f32_bf16_512;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_512) : "h"((uint16_t)(_er_old[20] >> 16)));
                    float _cvt_f32_bf16_513;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_513) : "h"((uint16_t)(_er_packed[116] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_512 + _cvt_f32_bf16_513;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 116] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_514;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_514) : "h"((uint16_t)(_er_old[21])));
                    float _cvt_f32_bf16_515;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_515) : "h"((uint16_t)(_er_packed[117])));
                    _er_aw[0] = _cvt_f32_bf16_514 + _cvt_f32_bf16_515;
                    float _cvt_f32_bf16_516;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_516) : "h"((uint16_t)(_er_old[21] >> 16)));
                    float _cvt_f32_bf16_517;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_517) : "h"((uint16_t)(_er_packed[117] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_516 + _cvt_f32_bf16_517;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 117] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_518;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_518) : "h"((uint16_t)(_er_old[22])));
                    float _cvt_f32_bf16_519;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_519) : "h"((uint16_t)(_er_packed[118])));
                    _er_aw[0] = _cvt_f32_bf16_518 + _cvt_f32_bf16_519;
                    float _cvt_f32_bf16_520;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_520) : "h"((uint16_t)(_er_old[22] >> 16)));
                    float _cvt_f32_bf16_521;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_521) : "h"((uint16_t)(_er_packed[118] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_520 + _cvt_f32_bf16_521;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 118] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_522;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_522) : "h"((uint16_t)(_er_old[23])));
                    float _cvt_f32_bf16_523;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_523) : "h"((uint16_t)(_er_packed[119])));
                    _er_aw[0] = _cvt_f32_bf16_522 + _cvt_f32_bf16_523;
                    float _cvt_f32_bf16_524;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_524) : "h"((uint16_t)(_er_old[23] >> 16)));
                    float _cvt_f32_bf16_525;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_525) : "h"((uint16_t)(_er_packed[119] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_524 + _cvt_f32_bf16_525;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 119] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_526 = reinterpret_cast<const unsigned*>(_er_packed + (112));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 352))), "r"(_raw_stv8_526[0]), "r"(_raw_stv8_526[1]), "r"(_raw_stv8_526[2]), "r"(_raw_stv8_526[3]), "r"(_raw_stv8_526[4]), "r"(_raw_stv8_526[5]), "r"(_raw_stv8_526[6]), "r"(_raw_stv8_526[7]) : "memory");
                    }
                    float _cvt_f32_bf16_527;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_527) : "h"((uint16_t)(_er_old[24])));
                    float _cvt_f32_bf16_528;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_528) : "h"((uint16_t)(_er_packed[120])));
                    _er_aw[0] = _cvt_f32_bf16_527 + _cvt_f32_bf16_528;
                    float _cvt_f32_bf16_529;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_529) : "h"((uint16_t)(_er_old[24] >> 16)));
                    float _cvt_f32_bf16_530;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_530) : "h"((uint16_t)(_er_packed[120] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_529 + _cvt_f32_bf16_530;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 120] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_531;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_531) : "h"((uint16_t)(_er_old[25])));
                    float _cvt_f32_bf16_532;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_532) : "h"((uint16_t)(_er_packed[121])));
                    _er_aw[0] = _cvt_f32_bf16_531 + _cvt_f32_bf16_532;
                    float _cvt_f32_bf16_533;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_533) : "h"((uint16_t)(_er_old[25] >> 16)));
                    float _cvt_f32_bf16_534;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_534) : "h"((uint16_t)(_er_packed[121] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_533 + _cvt_f32_bf16_534;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 121] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_535;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_535) : "h"((uint16_t)(_er_old[26])));
                    float _cvt_f32_bf16_536;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_536) : "h"((uint16_t)(_er_packed[122])));
                    _er_aw[0] = _cvt_f32_bf16_535 + _cvt_f32_bf16_536;
                    float _cvt_f32_bf16_537;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_537) : "h"((uint16_t)(_er_old[26] >> 16)));
                    float _cvt_f32_bf16_538;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_538) : "h"((uint16_t)(_er_packed[122] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_537 + _cvt_f32_bf16_538;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 122] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_539;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_539) : "h"((uint16_t)(_er_old[27])));
                    float _cvt_f32_bf16_540;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_540) : "h"((uint16_t)(_er_packed[123])));
                    _er_aw[0] = _cvt_f32_bf16_539 + _cvt_f32_bf16_540;
                    float _cvt_f32_bf16_541;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_541) : "h"((uint16_t)(_er_old[27] >> 16)));
                    float _cvt_f32_bf16_542;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_542) : "h"((uint16_t)(_er_packed[123] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_541 + _cvt_f32_bf16_542;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 123] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_543;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_543) : "h"((uint16_t)(_er_old[28])));
                    float _cvt_f32_bf16_544;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_544) : "h"((uint16_t)(_er_packed[124])));
                    _er_aw[0] = _cvt_f32_bf16_543 + _cvt_f32_bf16_544;
                    float _cvt_f32_bf16_545;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_545) : "h"((uint16_t)(_er_old[28] >> 16)));
                    float _cvt_f32_bf16_546;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_546) : "h"((uint16_t)(_er_packed[124] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_545 + _cvt_f32_bf16_546;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 124] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_547;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_547) : "h"((uint16_t)(_er_old[29])));
                    float _cvt_f32_bf16_548;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_548) : "h"((uint16_t)(_er_packed[125])));
                    _er_aw[0] = _cvt_f32_bf16_547 + _cvt_f32_bf16_548;
                    float _cvt_f32_bf16_549;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_549) : "h"((uint16_t)(_er_old[29] >> 16)));
                    float _cvt_f32_bf16_550;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_550) : "h"((uint16_t)(_er_packed[125] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_549 + _cvt_f32_bf16_550;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 125] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_551;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_551) : "h"((uint16_t)(_er_old[30])));
                    float _cvt_f32_bf16_552;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_552) : "h"((uint16_t)(_er_packed[126])));
                    _er_aw[0] = _cvt_f32_bf16_551 + _cvt_f32_bf16_552;
                    float _cvt_f32_bf16_553;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_553) : "h"((uint16_t)(_er_old[30] >> 16)));
                    float _cvt_f32_bf16_554;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_554) : "h"((uint16_t)(_er_packed[126] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_553 + _cvt_f32_bf16_554;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 126] = *(uint32_t*)&_bf2;
                    }
                    float _cvt_f32_bf16_555;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_555) : "h"((uint16_t)(_er_old[31])));
                    float _cvt_f32_bf16_556;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_556) : "h"((uint16_t)(_er_packed[127])));
                    _er_aw[0] = _cvt_f32_bf16_555 + _cvt_f32_bf16_556;
                    float _cvt_f32_bf16_557;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_557) : "h"((uint16_t)(_er_old[31] >> 16)));
                    float _cvt_f32_bf16_558;
                    asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_558) : "h"((uint16_t)(_er_packed[127] >> 16)));
                    _er_aw[1] = _cvt_f32_bf16_557 + _cvt_f32_bf16_558;
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_aw[_lp*2 + 0], _er_aw[_lp*2+1 + 0]));
                        _er_packed[_lp + 127] = *(uint32_t*)&_bf2;
                    }
                    {
                        const unsigned* _raw_stv8_559 = reinterpret_cast<const unsigned*>(_er_packed + (120));
                        asm volatile(
                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                            :: "l"((void*)(C + (er_out + 368))), "r"(_raw_stv8_559[0]), "r"(_raw_stv8_559[1]), "r"(_raw_stv8_559[2]), "r"(_raw_stv8_559[3]), "r"(_raw_stv8_559[4]), "r"(_raw_stv8_559[5]), "r"(_raw_stv8_559[6]), "r"(_raw_stv8_559[7]) : "memory");
                    }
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
                    int ac_live_t = 1;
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
                        float _er_tload[16];
                        unsigned int _er_tpack[8];
                        int er_rowt = taddr + (unsigned int)(cta_rank * 128 + epi_warp * 32 << 16);
                        int er_out_t = (int)e_uet * stride_e + row_nt * ldc + col0t;
                        int er_part_t = slot_te * (CLUSTER_M * TILE_K) + (cta_rank * BLOCK_M + epi_tid) * TILE_K;
                        int er_col_a = epi_half * 128;
                        int er_col_b = epi_half * 128 + 256;
                        tmem_ld_x16(&_er_tload[0], er_rowt + er_col_a);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        if (whole_te == 1) {
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old[8];
                                float _tc_aw[2];
                                {
                                    uint4 _uv4_560 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + er_col_a)) + 0);
                                    _tc_old[0 + 0] = _uv4_560.x;
                                    _tc_old[0 + 1] = _uv4_560.y;
                                    _tc_old[0 + 2] = _uv4_560.z;
                                    _tc_old[0 + 3] = _uv4_560.w;
                                }
                                {
                                    uint4 _uv4_561 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + er_col_a + 8)) + 0);
                                    _tc_old[4 + 0] = _uv4_561.x;
                                    _tc_old[4 + 1] = _uv4_561.y;
                                    _tc_old[4 + 2] = _uv4_561.z;
                                    _tc_old[4 + 3] = _uv4_561.w;
                                }
                                float _cvt_f32_bf16_562;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_562) : "h"((uint16_t)(_tc_old[0])));
                                float _cvt_f32_bf16_563;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_563) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw[0] = _cvt_f32_bf16_562 + _cvt_f32_bf16_563;
                                float _cvt_f32_bf16_564;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_564) : "h"((uint16_t)(_tc_old[0] >> 16)));
                                float _cvt_f32_bf16_565;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_565) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw[1] = _cvt_f32_bf16_564 + _cvt_f32_bf16_565;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw[_lp*2 + 0], _tc_aw[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_566;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_566) : "h"((uint16_t)(_tc_old[1])));
                                float _cvt_f32_bf16_567;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_567) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw[0] = _cvt_f32_bf16_566 + _cvt_f32_bf16_567;
                                float _cvt_f32_bf16_568;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_568) : "h"((uint16_t)(_tc_old[1] >> 16)));
                                float _cvt_f32_bf16_569;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_569) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw[1] = _cvt_f32_bf16_568 + _cvt_f32_bf16_569;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw[_lp*2 + 0], _tc_aw[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_570;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_570) : "h"((uint16_t)(_tc_old[2])));
                                float _cvt_f32_bf16_571;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_571) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw[0] = _cvt_f32_bf16_570 + _cvt_f32_bf16_571;
                                float _cvt_f32_bf16_572;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_572) : "h"((uint16_t)(_tc_old[2] >> 16)));
                                float _cvt_f32_bf16_573;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_573) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw[1] = _cvt_f32_bf16_572 + _cvt_f32_bf16_573;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw[_lp*2 + 0], _tc_aw[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_574;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_574) : "h"((uint16_t)(_tc_old[3])));
                                float _cvt_f32_bf16_575;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_575) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw[0] = _cvt_f32_bf16_574 + _cvt_f32_bf16_575;
                                float _cvt_f32_bf16_576;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_576) : "h"((uint16_t)(_tc_old[3] >> 16)));
                                float _cvt_f32_bf16_577;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_577) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw[1] = _cvt_f32_bf16_576 + _cvt_f32_bf16_577;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw[_lp*2 + 0], _tc_aw[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_578;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_578) : "h"((uint16_t)(_tc_old[4])));
                                float _cvt_f32_bf16_579;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_579) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw[0] = _cvt_f32_bf16_578 + _cvt_f32_bf16_579;
                                float _cvt_f32_bf16_580;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_580) : "h"((uint16_t)(_tc_old[4] >> 16)));
                                float _cvt_f32_bf16_581;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_581) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw[1] = _cvt_f32_bf16_580 + _cvt_f32_bf16_581;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw[_lp*2 + 0], _tc_aw[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_582;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_582) : "h"((uint16_t)(_tc_old[5])));
                                float _cvt_f32_bf16_583;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_583) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw[0] = _cvt_f32_bf16_582 + _cvt_f32_bf16_583;
                                float _cvt_f32_bf16_584;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_584) : "h"((uint16_t)(_tc_old[5] >> 16)));
                                float _cvt_f32_bf16_585;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_585) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw[1] = _cvt_f32_bf16_584 + _cvt_f32_bf16_585;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw[_lp*2 + 0], _tc_aw[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_586;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_586) : "h"((uint16_t)(_tc_old[6])));
                                float _cvt_f32_bf16_587;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_587) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw[0] = _cvt_f32_bf16_586 + _cvt_f32_bf16_587;
                                float _cvt_f32_bf16_588;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_588) : "h"((uint16_t)(_tc_old[6] >> 16)));
                                float _cvt_f32_bf16_589;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_589) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw[1] = _cvt_f32_bf16_588 + _cvt_f32_bf16_589;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw[_lp*2 + 0], _tc_aw[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_590;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_590) : "h"((uint16_t)(_tc_old[7])));
                                float _cvt_f32_bf16_591;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_591) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw[0] = _cvt_f32_bf16_590 + _cvt_f32_bf16_591;
                                float _cvt_f32_bf16_592;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_592) : "h"((uint16_t)(_tc_old[7] >> 16)));
                                float _cvt_f32_bf16_593;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_593) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw[1] = _cvt_f32_bf16_592 + _cvt_f32_bf16_593;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw[_lp*2 + 0], _tc_aw[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_594 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + er_col_a))), "r"(_raw_stv8_594[0]), "r"(_raw_stv8_594[1]), "r"(_raw_stv8_594[2]), "r"(_raw_stv8_594[3]), "r"(_raw_stv8_594[4]), "r"(_raw_stv8_594[5]), "r"(_raw_stv8_594[6]), "r"(_raw_stv8_594[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_1[8];
                                float _tc_aw_1[2];
                                {
                                    uint4 _uv4_595 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 16))) + 0);
                                    _tc_old_1[0 + 0] = _uv4_595.x;
                                    _tc_old_1[0 + 1] = _uv4_595.y;
                                    _tc_old_1[0 + 2] = _uv4_595.z;
                                    _tc_old_1[0 + 3] = _uv4_595.w;
                                }
                                {
                                    uint4 _uv4_596 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 16) + 8)) + 0);
                                    _tc_old_1[4 + 0] = _uv4_596.x;
                                    _tc_old_1[4 + 1] = _uv4_596.y;
                                    _tc_old_1[4 + 2] = _uv4_596.z;
                                    _tc_old_1[4 + 3] = _uv4_596.w;
                                }
                                float _cvt_f32_bf16_597;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_597) : "h"((uint16_t)(_tc_old_1[0])));
                                float _cvt_f32_bf16_598;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_598) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_1[0] = _cvt_f32_bf16_597 + _cvt_f32_bf16_598;
                                float _cvt_f32_bf16_599;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_599) : "h"((uint16_t)(_tc_old_1[0] >> 16)));
                                float _cvt_f32_bf16_600;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_600) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_1[1] = _cvt_f32_bf16_599 + _cvt_f32_bf16_600;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_1[_lp*2 + 0], _tc_aw_1[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_601;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_601) : "h"((uint16_t)(_tc_old_1[1])));
                                float _cvt_f32_bf16_602;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_602) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_1[0] = _cvt_f32_bf16_601 + _cvt_f32_bf16_602;
                                float _cvt_f32_bf16_603;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_603) : "h"((uint16_t)(_tc_old_1[1] >> 16)));
                                float _cvt_f32_bf16_604;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_604) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_1[1] = _cvt_f32_bf16_603 + _cvt_f32_bf16_604;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_1[_lp*2 + 0], _tc_aw_1[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_605;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_605) : "h"((uint16_t)(_tc_old_1[2])));
                                float _cvt_f32_bf16_606;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_606) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_1[0] = _cvt_f32_bf16_605 + _cvt_f32_bf16_606;
                                float _cvt_f32_bf16_607;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_607) : "h"((uint16_t)(_tc_old_1[2] >> 16)));
                                float _cvt_f32_bf16_608;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_608) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_1[1] = _cvt_f32_bf16_607 + _cvt_f32_bf16_608;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_1[_lp*2 + 0], _tc_aw_1[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_609;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_609) : "h"((uint16_t)(_tc_old_1[3])));
                                float _cvt_f32_bf16_610;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_610) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_1[0] = _cvt_f32_bf16_609 + _cvt_f32_bf16_610;
                                float _cvt_f32_bf16_611;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_611) : "h"((uint16_t)(_tc_old_1[3] >> 16)));
                                float _cvt_f32_bf16_612;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_612) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_1[1] = _cvt_f32_bf16_611 + _cvt_f32_bf16_612;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_1[_lp*2 + 0], _tc_aw_1[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_613;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_613) : "h"((uint16_t)(_tc_old_1[4])));
                                float _cvt_f32_bf16_614;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_614) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_1[0] = _cvt_f32_bf16_613 + _cvt_f32_bf16_614;
                                float _cvt_f32_bf16_615;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_615) : "h"((uint16_t)(_tc_old_1[4] >> 16)));
                                float _cvt_f32_bf16_616;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_616) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_1[1] = _cvt_f32_bf16_615 + _cvt_f32_bf16_616;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_1[_lp*2 + 0], _tc_aw_1[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_617;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_617) : "h"((uint16_t)(_tc_old_1[5])));
                                float _cvt_f32_bf16_618;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_618) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_1[0] = _cvt_f32_bf16_617 + _cvt_f32_bf16_618;
                                float _cvt_f32_bf16_619;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_619) : "h"((uint16_t)(_tc_old_1[5] >> 16)));
                                float _cvt_f32_bf16_620;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_620) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_1[1] = _cvt_f32_bf16_619 + _cvt_f32_bf16_620;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_1[_lp*2 + 0], _tc_aw_1[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_621;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_621) : "h"((uint16_t)(_tc_old_1[6])));
                                float _cvt_f32_bf16_622;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_622) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_1[0] = _cvt_f32_bf16_621 + _cvt_f32_bf16_622;
                                float _cvt_f32_bf16_623;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_623) : "h"((uint16_t)(_tc_old_1[6] >> 16)));
                                float _cvt_f32_bf16_624;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_624) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_1[1] = _cvt_f32_bf16_623 + _cvt_f32_bf16_624;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_1[_lp*2 + 0], _tc_aw_1[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_625;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_625) : "h"((uint16_t)(_tc_old_1[7])));
                                float _cvt_f32_bf16_626;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_626) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_1[0] = _cvt_f32_bf16_625 + _cvt_f32_bf16_626;
                                float _cvt_f32_bf16_627;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_627) : "h"((uint16_t)(_tc_old_1[7] >> 16)));
                                float _cvt_f32_bf16_628;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_628) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_1[1] = _cvt_f32_bf16_627 + _cvt_f32_bf16_628;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_1[_lp*2 + 0], _tc_aw_1[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_629 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_a + 16)))), "r"(_raw_stv8_629[0]), "r"(_raw_stv8_629[1]), "r"(_raw_stv8_629[2]), "r"(_raw_stv8_629[3]), "r"(_raw_stv8_629[4]), "r"(_raw_stv8_629[5]), "r"(_raw_stv8_629[6]), "r"(_raw_stv8_629[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_2[8];
                                float _tc_aw_2[2];
                                {
                                    uint4 _uv4_630 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 32))) + 0);
                                    _tc_old_2[0 + 0] = _uv4_630.x;
                                    _tc_old_2[0 + 1] = _uv4_630.y;
                                    _tc_old_2[0 + 2] = _uv4_630.z;
                                    _tc_old_2[0 + 3] = _uv4_630.w;
                                }
                                {
                                    uint4 _uv4_631 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 32) + 8)) + 0);
                                    _tc_old_2[4 + 0] = _uv4_631.x;
                                    _tc_old_2[4 + 1] = _uv4_631.y;
                                    _tc_old_2[4 + 2] = _uv4_631.z;
                                    _tc_old_2[4 + 3] = _uv4_631.w;
                                }
                                float _cvt_f32_bf16_632;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_632) : "h"((uint16_t)(_tc_old_2[0])));
                                float _cvt_f32_bf16_633;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_633) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_2[0] = _cvt_f32_bf16_632 + _cvt_f32_bf16_633;
                                float _cvt_f32_bf16_634;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_634) : "h"((uint16_t)(_tc_old_2[0] >> 16)));
                                float _cvt_f32_bf16_635;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_635) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_2[1] = _cvt_f32_bf16_634 + _cvt_f32_bf16_635;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_2[_lp*2 + 0], _tc_aw_2[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_636;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_636) : "h"((uint16_t)(_tc_old_2[1])));
                                float _cvt_f32_bf16_637;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_637) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_2[0] = _cvt_f32_bf16_636 + _cvt_f32_bf16_637;
                                float _cvt_f32_bf16_638;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_638) : "h"((uint16_t)(_tc_old_2[1] >> 16)));
                                float _cvt_f32_bf16_639;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_639) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_2[1] = _cvt_f32_bf16_638 + _cvt_f32_bf16_639;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_2[_lp*2 + 0], _tc_aw_2[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_640;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_640) : "h"((uint16_t)(_tc_old_2[2])));
                                float _cvt_f32_bf16_641;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_641) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_2[0] = _cvt_f32_bf16_640 + _cvt_f32_bf16_641;
                                float _cvt_f32_bf16_642;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_642) : "h"((uint16_t)(_tc_old_2[2] >> 16)));
                                float _cvt_f32_bf16_643;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_643) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_2[1] = _cvt_f32_bf16_642 + _cvt_f32_bf16_643;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_2[_lp*2 + 0], _tc_aw_2[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_644;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_644) : "h"((uint16_t)(_tc_old_2[3])));
                                float _cvt_f32_bf16_645;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_645) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_2[0] = _cvt_f32_bf16_644 + _cvt_f32_bf16_645;
                                float _cvt_f32_bf16_646;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_646) : "h"((uint16_t)(_tc_old_2[3] >> 16)));
                                float _cvt_f32_bf16_647;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_647) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_2[1] = _cvt_f32_bf16_646 + _cvt_f32_bf16_647;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_2[_lp*2 + 0], _tc_aw_2[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_648;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_648) : "h"((uint16_t)(_tc_old_2[4])));
                                float _cvt_f32_bf16_649;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_649) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_2[0] = _cvt_f32_bf16_648 + _cvt_f32_bf16_649;
                                float _cvt_f32_bf16_650;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_650) : "h"((uint16_t)(_tc_old_2[4] >> 16)));
                                float _cvt_f32_bf16_651;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_651) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_2[1] = _cvt_f32_bf16_650 + _cvt_f32_bf16_651;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_2[_lp*2 + 0], _tc_aw_2[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_652;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_652) : "h"((uint16_t)(_tc_old_2[5])));
                                float _cvt_f32_bf16_653;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_653) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_2[0] = _cvt_f32_bf16_652 + _cvt_f32_bf16_653;
                                float _cvt_f32_bf16_654;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_654) : "h"((uint16_t)(_tc_old_2[5] >> 16)));
                                float _cvt_f32_bf16_655;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_655) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_2[1] = _cvt_f32_bf16_654 + _cvt_f32_bf16_655;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_2[_lp*2 + 0], _tc_aw_2[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_656;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_656) : "h"((uint16_t)(_tc_old_2[6])));
                                float _cvt_f32_bf16_657;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_657) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_2[0] = _cvt_f32_bf16_656 + _cvt_f32_bf16_657;
                                float _cvt_f32_bf16_658;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_658) : "h"((uint16_t)(_tc_old_2[6] >> 16)));
                                float _cvt_f32_bf16_659;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_659) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_2[1] = _cvt_f32_bf16_658 + _cvt_f32_bf16_659;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_2[_lp*2 + 0], _tc_aw_2[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_660;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_660) : "h"((uint16_t)(_tc_old_2[7])));
                                float _cvt_f32_bf16_661;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_661) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_2[0] = _cvt_f32_bf16_660 + _cvt_f32_bf16_661;
                                float _cvt_f32_bf16_662;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_662) : "h"((uint16_t)(_tc_old_2[7] >> 16)));
                                float _cvt_f32_bf16_663;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_663) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_2[1] = _cvt_f32_bf16_662 + _cvt_f32_bf16_663;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_2[_lp*2 + 0], _tc_aw_2[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_664 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_a + 32)))), "r"(_raw_stv8_664[0]), "r"(_raw_stv8_664[1]), "r"(_raw_stv8_664[2]), "r"(_raw_stv8_664[3]), "r"(_raw_stv8_664[4]), "r"(_raw_stv8_664[5]), "r"(_raw_stv8_664[6]), "r"(_raw_stv8_664[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_3[8];
                                float _tc_aw_3[2];
                                {
                                    uint4 _uv4_665 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 48))) + 0);
                                    _tc_old_3[0 + 0] = _uv4_665.x;
                                    _tc_old_3[0 + 1] = _uv4_665.y;
                                    _tc_old_3[0 + 2] = _uv4_665.z;
                                    _tc_old_3[0 + 3] = _uv4_665.w;
                                }
                                {
                                    uint4 _uv4_666 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 48) + 8)) + 0);
                                    _tc_old_3[4 + 0] = _uv4_666.x;
                                    _tc_old_3[4 + 1] = _uv4_666.y;
                                    _tc_old_3[4 + 2] = _uv4_666.z;
                                    _tc_old_3[4 + 3] = _uv4_666.w;
                                }
                                float _cvt_f32_bf16_667;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_667) : "h"((uint16_t)(_tc_old_3[0])));
                                float _cvt_f32_bf16_668;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_668) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_3[0] = _cvt_f32_bf16_667 + _cvt_f32_bf16_668;
                                float _cvt_f32_bf16_669;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_669) : "h"((uint16_t)(_tc_old_3[0] >> 16)));
                                float _cvt_f32_bf16_670;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_670) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_3[1] = _cvt_f32_bf16_669 + _cvt_f32_bf16_670;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_3[_lp*2 + 0], _tc_aw_3[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_671;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_671) : "h"((uint16_t)(_tc_old_3[1])));
                                float _cvt_f32_bf16_672;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_672) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_3[0] = _cvt_f32_bf16_671 + _cvt_f32_bf16_672;
                                float _cvt_f32_bf16_673;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_673) : "h"((uint16_t)(_tc_old_3[1] >> 16)));
                                float _cvt_f32_bf16_674;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_674) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_3[1] = _cvt_f32_bf16_673 + _cvt_f32_bf16_674;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_3[_lp*2 + 0], _tc_aw_3[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_675;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_675) : "h"((uint16_t)(_tc_old_3[2])));
                                float _cvt_f32_bf16_676;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_676) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_3[0] = _cvt_f32_bf16_675 + _cvt_f32_bf16_676;
                                float _cvt_f32_bf16_677;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_677) : "h"((uint16_t)(_tc_old_3[2] >> 16)));
                                float _cvt_f32_bf16_678;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_678) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_3[1] = _cvt_f32_bf16_677 + _cvt_f32_bf16_678;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_3[_lp*2 + 0], _tc_aw_3[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_679;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_679) : "h"((uint16_t)(_tc_old_3[3])));
                                float _cvt_f32_bf16_680;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_680) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_3[0] = _cvt_f32_bf16_679 + _cvt_f32_bf16_680;
                                float _cvt_f32_bf16_681;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_681) : "h"((uint16_t)(_tc_old_3[3] >> 16)));
                                float _cvt_f32_bf16_682;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_682) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_3[1] = _cvt_f32_bf16_681 + _cvt_f32_bf16_682;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_3[_lp*2 + 0], _tc_aw_3[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_683;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_683) : "h"((uint16_t)(_tc_old_3[4])));
                                float _cvt_f32_bf16_684;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_684) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_3[0] = _cvt_f32_bf16_683 + _cvt_f32_bf16_684;
                                float _cvt_f32_bf16_685;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_685) : "h"((uint16_t)(_tc_old_3[4] >> 16)));
                                float _cvt_f32_bf16_686;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_686) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_3[1] = _cvt_f32_bf16_685 + _cvt_f32_bf16_686;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_3[_lp*2 + 0], _tc_aw_3[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_687;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_687) : "h"((uint16_t)(_tc_old_3[5])));
                                float _cvt_f32_bf16_688;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_688) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_3[0] = _cvt_f32_bf16_687 + _cvt_f32_bf16_688;
                                float _cvt_f32_bf16_689;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_689) : "h"((uint16_t)(_tc_old_3[5] >> 16)));
                                float _cvt_f32_bf16_690;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_690) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_3[1] = _cvt_f32_bf16_689 + _cvt_f32_bf16_690;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_3[_lp*2 + 0], _tc_aw_3[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_691;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_691) : "h"((uint16_t)(_tc_old_3[6])));
                                float _cvt_f32_bf16_692;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_692) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_3[0] = _cvt_f32_bf16_691 + _cvt_f32_bf16_692;
                                float _cvt_f32_bf16_693;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_693) : "h"((uint16_t)(_tc_old_3[6] >> 16)));
                                float _cvt_f32_bf16_694;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_694) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_3[1] = _cvt_f32_bf16_693 + _cvt_f32_bf16_694;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_3[_lp*2 + 0], _tc_aw_3[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_695;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_695) : "h"((uint16_t)(_tc_old_3[7])));
                                float _cvt_f32_bf16_696;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_696) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_3[0] = _cvt_f32_bf16_695 + _cvt_f32_bf16_696;
                                float _cvt_f32_bf16_697;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_697) : "h"((uint16_t)(_tc_old_3[7] >> 16)));
                                float _cvt_f32_bf16_698;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_698) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_3[1] = _cvt_f32_bf16_697 + _cvt_f32_bf16_698;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_3[_lp*2 + 0], _tc_aw_3[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_699 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_a + 48)))), "r"(_raw_stv8_699[0]), "r"(_raw_stv8_699[1]), "r"(_raw_stv8_699[2]), "r"(_raw_stv8_699[3]), "r"(_raw_stv8_699[4]), "r"(_raw_stv8_699[5]), "r"(_raw_stv8_699[6]), "r"(_raw_stv8_699[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_4[8];
                                float _tc_aw_4[2];
                                {
                                    uint4 _uv4_700 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 64))) + 0);
                                    _tc_old_4[0 + 0] = _uv4_700.x;
                                    _tc_old_4[0 + 1] = _uv4_700.y;
                                    _tc_old_4[0 + 2] = _uv4_700.z;
                                    _tc_old_4[0 + 3] = _uv4_700.w;
                                }
                                {
                                    uint4 _uv4_701 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 64) + 8)) + 0);
                                    _tc_old_4[4 + 0] = _uv4_701.x;
                                    _tc_old_4[4 + 1] = _uv4_701.y;
                                    _tc_old_4[4 + 2] = _uv4_701.z;
                                    _tc_old_4[4 + 3] = _uv4_701.w;
                                }
                                float _cvt_f32_bf16_702;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_702) : "h"((uint16_t)(_tc_old_4[0])));
                                float _cvt_f32_bf16_703;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_703) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_4[0] = _cvt_f32_bf16_702 + _cvt_f32_bf16_703;
                                float _cvt_f32_bf16_704;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_704) : "h"((uint16_t)(_tc_old_4[0] >> 16)));
                                float _cvt_f32_bf16_705;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_705) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_4[1] = _cvt_f32_bf16_704 + _cvt_f32_bf16_705;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_4[_lp*2 + 0], _tc_aw_4[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_706;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_706) : "h"((uint16_t)(_tc_old_4[1])));
                                float _cvt_f32_bf16_707;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_707) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_4[0] = _cvt_f32_bf16_706 + _cvt_f32_bf16_707;
                                float _cvt_f32_bf16_708;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_708) : "h"((uint16_t)(_tc_old_4[1] >> 16)));
                                float _cvt_f32_bf16_709;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_709) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_4[1] = _cvt_f32_bf16_708 + _cvt_f32_bf16_709;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_4[_lp*2 + 0], _tc_aw_4[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_710;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_710) : "h"((uint16_t)(_tc_old_4[2])));
                                float _cvt_f32_bf16_711;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_711) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_4[0] = _cvt_f32_bf16_710 + _cvt_f32_bf16_711;
                                float _cvt_f32_bf16_712;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_712) : "h"((uint16_t)(_tc_old_4[2] >> 16)));
                                float _cvt_f32_bf16_713;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_713) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_4[1] = _cvt_f32_bf16_712 + _cvt_f32_bf16_713;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_4[_lp*2 + 0], _tc_aw_4[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_714;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_714) : "h"((uint16_t)(_tc_old_4[3])));
                                float _cvt_f32_bf16_715;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_715) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_4[0] = _cvt_f32_bf16_714 + _cvt_f32_bf16_715;
                                float _cvt_f32_bf16_716;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_716) : "h"((uint16_t)(_tc_old_4[3] >> 16)));
                                float _cvt_f32_bf16_717;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_717) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_4[1] = _cvt_f32_bf16_716 + _cvt_f32_bf16_717;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_4[_lp*2 + 0], _tc_aw_4[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_718;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_718) : "h"((uint16_t)(_tc_old_4[4])));
                                float _cvt_f32_bf16_719;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_719) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_4[0] = _cvt_f32_bf16_718 + _cvt_f32_bf16_719;
                                float _cvt_f32_bf16_720;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_720) : "h"((uint16_t)(_tc_old_4[4] >> 16)));
                                float _cvt_f32_bf16_721;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_721) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_4[1] = _cvt_f32_bf16_720 + _cvt_f32_bf16_721;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_4[_lp*2 + 0], _tc_aw_4[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_722;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_722) : "h"((uint16_t)(_tc_old_4[5])));
                                float _cvt_f32_bf16_723;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_723) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_4[0] = _cvt_f32_bf16_722 + _cvt_f32_bf16_723;
                                float _cvt_f32_bf16_724;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_724) : "h"((uint16_t)(_tc_old_4[5] >> 16)));
                                float _cvt_f32_bf16_725;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_725) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_4[1] = _cvt_f32_bf16_724 + _cvt_f32_bf16_725;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_4[_lp*2 + 0], _tc_aw_4[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_726;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_726) : "h"((uint16_t)(_tc_old_4[6])));
                                float _cvt_f32_bf16_727;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_727) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_4[0] = _cvt_f32_bf16_726 + _cvt_f32_bf16_727;
                                float _cvt_f32_bf16_728;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_728) : "h"((uint16_t)(_tc_old_4[6] >> 16)));
                                float _cvt_f32_bf16_729;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_729) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_4[1] = _cvt_f32_bf16_728 + _cvt_f32_bf16_729;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_4[_lp*2 + 0], _tc_aw_4[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_730;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_730) : "h"((uint16_t)(_tc_old_4[7])));
                                float _cvt_f32_bf16_731;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_731) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_4[0] = _cvt_f32_bf16_730 + _cvt_f32_bf16_731;
                                float _cvt_f32_bf16_732;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_732) : "h"((uint16_t)(_tc_old_4[7] >> 16)));
                                float _cvt_f32_bf16_733;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_733) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_4[1] = _cvt_f32_bf16_732 + _cvt_f32_bf16_733;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_4[_lp*2 + 0], _tc_aw_4[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_734 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_a + 64)))), "r"(_raw_stv8_734[0]), "r"(_raw_stv8_734[1]), "r"(_raw_stv8_734[2]), "r"(_raw_stv8_734[3]), "r"(_raw_stv8_734[4]), "r"(_raw_stv8_734[5]), "r"(_raw_stv8_734[6]), "r"(_raw_stv8_734[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_5[8];
                                float _tc_aw_5[2];
                                {
                                    uint4 _uv4_735 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 80))) + 0);
                                    _tc_old_5[0 + 0] = _uv4_735.x;
                                    _tc_old_5[0 + 1] = _uv4_735.y;
                                    _tc_old_5[0 + 2] = _uv4_735.z;
                                    _tc_old_5[0 + 3] = _uv4_735.w;
                                }
                                {
                                    uint4 _uv4_736 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 80) + 8)) + 0);
                                    _tc_old_5[4 + 0] = _uv4_736.x;
                                    _tc_old_5[4 + 1] = _uv4_736.y;
                                    _tc_old_5[4 + 2] = _uv4_736.z;
                                    _tc_old_5[4 + 3] = _uv4_736.w;
                                }
                                float _cvt_f32_bf16_737;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_737) : "h"((uint16_t)(_tc_old_5[0])));
                                float _cvt_f32_bf16_738;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_738) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_5[0] = _cvt_f32_bf16_737 + _cvt_f32_bf16_738;
                                float _cvt_f32_bf16_739;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_739) : "h"((uint16_t)(_tc_old_5[0] >> 16)));
                                float _cvt_f32_bf16_740;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_740) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_5[1] = _cvt_f32_bf16_739 + _cvt_f32_bf16_740;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_5[_lp*2 + 0], _tc_aw_5[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_741;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_741) : "h"((uint16_t)(_tc_old_5[1])));
                                float _cvt_f32_bf16_742;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_742) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_5[0] = _cvt_f32_bf16_741 + _cvt_f32_bf16_742;
                                float _cvt_f32_bf16_743;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_743) : "h"((uint16_t)(_tc_old_5[1] >> 16)));
                                float _cvt_f32_bf16_744;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_744) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_5[1] = _cvt_f32_bf16_743 + _cvt_f32_bf16_744;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_5[_lp*2 + 0], _tc_aw_5[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_745;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_745) : "h"((uint16_t)(_tc_old_5[2])));
                                float _cvt_f32_bf16_746;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_746) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_5[0] = _cvt_f32_bf16_745 + _cvt_f32_bf16_746;
                                float _cvt_f32_bf16_747;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_747) : "h"((uint16_t)(_tc_old_5[2] >> 16)));
                                float _cvt_f32_bf16_748;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_748) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_5[1] = _cvt_f32_bf16_747 + _cvt_f32_bf16_748;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_5[_lp*2 + 0], _tc_aw_5[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_749;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_749) : "h"((uint16_t)(_tc_old_5[3])));
                                float _cvt_f32_bf16_750;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_750) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_5[0] = _cvt_f32_bf16_749 + _cvt_f32_bf16_750;
                                float _cvt_f32_bf16_751;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_751) : "h"((uint16_t)(_tc_old_5[3] >> 16)));
                                float _cvt_f32_bf16_752;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_752) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_5[1] = _cvt_f32_bf16_751 + _cvt_f32_bf16_752;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_5[_lp*2 + 0], _tc_aw_5[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_753;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_753) : "h"((uint16_t)(_tc_old_5[4])));
                                float _cvt_f32_bf16_754;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_754) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_5[0] = _cvt_f32_bf16_753 + _cvt_f32_bf16_754;
                                float _cvt_f32_bf16_755;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_755) : "h"((uint16_t)(_tc_old_5[4] >> 16)));
                                float _cvt_f32_bf16_756;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_756) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_5[1] = _cvt_f32_bf16_755 + _cvt_f32_bf16_756;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_5[_lp*2 + 0], _tc_aw_5[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_757;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_757) : "h"((uint16_t)(_tc_old_5[5])));
                                float _cvt_f32_bf16_758;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_758) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_5[0] = _cvt_f32_bf16_757 + _cvt_f32_bf16_758;
                                float _cvt_f32_bf16_759;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_759) : "h"((uint16_t)(_tc_old_5[5] >> 16)));
                                float _cvt_f32_bf16_760;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_760) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_5[1] = _cvt_f32_bf16_759 + _cvt_f32_bf16_760;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_5[_lp*2 + 0], _tc_aw_5[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_761;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_761) : "h"((uint16_t)(_tc_old_5[6])));
                                float _cvt_f32_bf16_762;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_762) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_5[0] = _cvt_f32_bf16_761 + _cvt_f32_bf16_762;
                                float _cvt_f32_bf16_763;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_763) : "h"((uint16_t)(_tc_old_5[6] >> 16)));
                                float _cvt_f32_bf16_764;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_764) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_5[1] = _cvt_f32_bf16_763 + _cvt_f32_bf16_764;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_5[_lp*2 + 0], _tc_aw_5[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_765;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_765) : "h"((uint16_t)(_tc_old_5[7])));
                                float _cvt_f32_bf16_766;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_766) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_5[0] = _cvt_f32_bf16_765 + _cvt_f32_bf16_766;
                                float _cvt_f32_bf16_767;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_767) : "h"((uint16_t)(_tc_old_5[7] >> 16)));
                                float _cvt_f32_bf16_768;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_768) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_5[1] = _cvt_f32_bf16_767 + _cvt_f32_bf16_768;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_5[_lp*2 + 0], _tc_aw_5[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_769 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_a + 80)))), "r"(_raw_stv8_769[0]), "r"(_raw_stv8_769[1]), "r"(_raw_stv8_769[2]), "r"(_raw_stv8_769[3]), "r"(_raw_stv8_769[4]), "r"(_raw_stv8_769[5]), "r"(_raw_stv8_769[6]), "r"(_raw_stv8_769[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_6[8];
                                float _tc_aw_6[2];
                                {
                                    uint4 _uv4_770 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 96))) + 0);
                                    _tc_old_6[0 + 0] = _uv4_770.x;
                                    _tc_old_6[0 + 1] = _uv4_770.y;
                                    _tc_old_6[0 + 2] = _uv4_770.z;
                                    _tc_old_6[0 + 3] = _uv4_770.w;
                                }
                                {
                                    uint4 _uv4_771 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 96) + 8)) + 0);
                                    _tc_old_6[4 + 0] = _uv4_771.x;
                                    _tc_old_6[4 + 1] = _uv4_771.y;
                                    _tc_old_6[4 + 2] = _uv4_771.z;
                                    _tc_old_6[4 + 3] = _uv4_771.w;
                                }
                                float _cvt_f32_bf16_772;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_772) : "h"((uint16_t)(_tc_old_6[0])));
                                float _cvt_f32_bf16_773;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_773) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_6[0] = _cvt_f32_bf16_772 + _cvt_f32_bf16_773;
                                float _cvt_f32_bf16_774;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_774) : "h"((uint16_t)(_tc_old_6[0] >> 16)));
                                float _cvt_f32_bf16_775;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_775) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_6[1] = _cvt_f32_bf16_774 + _cvt_f32_bf16_775;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_6[_lp*2 + 0], _tc_aw_6[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_776;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_776) : "h"((uint16_t)(_tc_old_6[1])));
                                float _cvt_f32_bf16_777;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_777) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_6[0] = _cvt_f32_bf16_776 + _cvt_f32_bf16_777;
                                float _cvt_f32_bf16_778;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_778) : "h"((uint16_t)(_tc_old_6[1] >> 16)));
                                float _cvt_f32_bf16_779;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_779) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_6[1] = _cvt_f32_bf16_778 + _cvt_f32_bf16_779;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_6[_lp*2 + 0], _tc_aw_6[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_780;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_780) : "h"((uint16_t)(_tc_old_6[2])));
                                float _cvt_f32_bf16_781;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_781) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_6[0] = _cvt_f32_bf16_780 + _cvt_f32_bf16_781;
                                float _cvt_f32_bf16_782;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_782) : "h"((uint16_t)(_tc_old_6[2] >> 16)));
                                float _cvt_f32_bf16_783;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_783) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_6[1] = _cvt_f32_bf16_782 + _cvt_f32_bf16_783;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_6[_lp*2 + 0], _tc_aw_6[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_784;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_784) : "h"((uint16_t)(_tc_old_6[3])));
                                float _cvt_f32_bf16_785;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_785) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_6[0] = _cvt_f32_bf16_784 + _cvt_f32_bf16_785;
                                float _cvt_f32_bf16_786;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_786) : "h"((uint16_t)(_tc_old_6[3] >> 16)));
                                float _cvt_f32_bf16_787;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_787) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_6[1] = _cvt_f32_bf16_786 + _cvt_f32_bf16_787;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_6[_lp*2 + 0], _tc_aw_6[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_788;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_788) : "h"((uint16_t)(_tc_old_6[4])));
                                float _cvt_f32_bf16_789;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_789) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_6[0] = _cvt_f32_bf16_788 + _cvt_f32_bf16_789;
                                float _cvt_f32_bf16_790;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_790) : "h"((uint16_t)(_tc_old_6[4] >> 16)));
                                float _cvt_f32_bf16_791;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_791) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_6[1] = _cvt_f32_bf16_790 + _cvt_f32_bf16_791;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_6[_lp*2 + 0], _tc_aw_6[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_792;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_792) : "h"((uint16_t)(_tc_old_6[5])));
                                float _cvt_f32_bf16_793;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_793) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_6[0] = _cvt_f32_bf16_792 + _cvt_f32_bf16_793;
                                float _cvt_f32_bf16_794;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_794) : "h"((uint16_t)(_tc_old_6[5] >> 16)));
                                float _cvt_f32_bf16_795;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_795) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_6[1] = _cvt_f32_bf16_794 + _cvt_f32_bf16_795;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_6[_lp*2 + 0], _tc_aw_6[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_796;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_796) : "h"((uint16_t)(_tc_old_6[6])));
                                float _cvt_f32_bf16_797;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_797) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_6[0] = _cvt_f32_bf16_796 + _cvt_f32_bf16_797;
                                float _cvt_f32_bf16_798;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_798) : "h"((uint16_t)(_tc_old_6[6] >> 16)));
                                float _cvt_f32_bf16_799;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_799) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_6[1] = _cvt_f32_bf16_798 + _cvt_f32_bf16_799;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_6[_lp*2 + 0], _tc_aw_6[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_800;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_800) : "h"((uint16_t)(_tc_old_6[7])));
                                float _cvt_f32_bf16_801;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_801) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_6[0] = _cvt_f32_bf16_800 + _cvt_f32_bf16_801;
                                float _cvt_f32_bf16_802;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_802) : "h"((uint16_t)(_tc_old_6[7] >> 16)));
                                float _cvt_f32_bf16_803;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_803) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_6[1] = _cvt_f32_bf16_802 + _cvt_f32_bf16_803;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_6[_lp*2 + 0], _tc_aw_6[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_804 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_a + 96)))), "r"(_raw_stv8_804[0]), "r"(_raw_stv8_804[1]), "r"(_raw_stv8_804[2]), "r"(_raw_stv8_804[3]), "r"(_raw_stv8_804[4]), "r"(_raw_stv8_804[5]), "r"(_raw_stv8_804[6]), "r"(_raw_stv8_804[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_7[8];
                                float _tc_aw_7[2];
                                {
                                    uint4 _uv4_805 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 112))) + 0);
                                    _tc_old_7[0 + 0] = _uv4_805.x;
                                    _tc_old_7[0 + 1] = _uv4_805.y;
                                    _tc_old_7[0 + 2] = _uv4_805.z;
                                    _tc_old_7[0 + 3] = _uv4_805.w;
                                }
                                {
                                    uint4 _uv4_806 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_a + 112) + 8)) + 0);
                                    _tc_old_7[4 + 0] = _uv4_806.x;
                                    _tc_old_7[4 + 1] = _uv4_806.y;
                                    _tc_old_7[4 + 2] = _uv4_806.z;
                                    _tc_old_7[4 + 3] = _uv4_806.w;
                                }
                                float _cvt_f32_bf16_807;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_807) : "h"((uint16_t)(_tc_old_7[0])));
                                float _cvt_f32_bf16_808;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_808) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_7[0] = _cvt_f32_bf16_807 + _cvt_f32_bf16_808;
                                float _cvt_f32_bf16_809;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_809) : "h"((uint16_t)(_tc_old_7[0] >> 16)));
                                float _cvt_f32_bf16_810;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_810) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_7[1] = _cvt_f32_bf16_809 + _cvt_f32_bf16_810;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_7[_lp*2 + 0], _tc_aw_7[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_811;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_811) : "h"((uint16_t)(_tc_old_7[1])));
                                float _cvt_f32_bf16_812;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_812) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_7[0] = _cvt_f32_bf16_811 + _cvt_f32_bf16_812;
                                float _cvt_f32_bf16_813;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_813) : "h"((uint16_t)(_tc_old_7[1] >> 16)));
                                float _cvt_f32_bf16_814;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_814) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_7[1] = _cvt_f32_bf16_813 + _cvt_f32_bf16_814;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_7[_lp*2 + 0], _tc_aw_7[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_815;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_815) : "h"((uint16_t)(_tc_old_7[2])));
                                float _cvt_f32_bf16_816;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_816) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_7[0] = _cvt_f32_bf16_815 + _cvt_f32_bf16_816;
                                float _cvt_f32_bf16_817;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_817) : "h"((uint16_t)(_tc_old_7[2] >> 16)));
                                float _cvt_f32_bf16_818;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_818) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_7[1] = _cvt_f32_bf16_817 + _cvt_f32_bf16_818;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_7[_lp*2 + 0], _tc_aw_7[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_819;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_819) : "h"((uint16_t)(_tc_old_7[3])));
                                float _cvt_f32_bf16_820;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_820) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_7[0] = _cvt_f32_bf16_819 + _cvt_f32_bf16_820;
                                float _cvt_f32_bf16_821;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_821) : "h"((uint16_t)(_tc_old_7[3] >> 16)));
                                float _cvt_f32_bf16_822;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_822) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_7[1] = _cvt_f32_bf16_821 + _cvt_f32_bf16_822;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_7[_lp*2 + 0], _tc_aw_7[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_823;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_823) : "h"((uint16_t)(_tc_old_7[4])));
                                float _cvt_f32_bf16_824;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_824) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_7[0] = _cvt_f32_bf16_823 + _cvt_f32_bf16_824;
                                float _cvt_f32_bf16_825;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_825) : "h"((uint16_t)(_tc_old_7[4] >> 16)));
                                float _cvt_f32_bf16_826;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_826) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_7[1] = _cvt_f32_bf16_825 + _cvt_f32_bf16_826;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_7[_lp*2 + 0], _tc_aw_7[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_827;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_827) : "h"((uint16_t)(_tc_old_7[5])));
                                float _cvt_f32_bf16_828;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_828) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_7[0] = _cvt_f32_bf16_827 + _cvt_f32_bf16_828;
                                float _cvt_f32_bf16_829;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_829) : "h"((uint16_t)(_tc_old_7[5] >> 16)));
                                float _cvt_f32_bf16_830;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_830) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_7[1] = _cvt_f32_bf16_829 + _cvt_f32_bf16_830;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_7[_lp*2 + 0], _tc_aw_7[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_831;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_831) : "h"((uint16_t)(_tc_old_7[6])));
                                float _cvt_f32_bf16_832;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_832) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_7[0] = _cvt_f32_bf16_831 + _cvt_f32_bf16_832;
                                float _cvt_f32_bf16_833;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_833) : "h"((uint16_t)(_tc_old_7[6] >> 16)));
                                float _cvt_f32_bf16_834;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_834) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_7[1] = _cvt_f32_bf16_833 + _cvt_f32_bf16_834;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_7[_lp*2 + 0], _tc_aw_7[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_835;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_835) : "h"((uint16_t)(_tc_old_7[7])));
                                float _cvt_f32_bf16_836;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_836) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_7[0] = _cvt_f32_bf16_835 + _cvt_f32_bf16_836;
                                float _cvt_f32_bf16_837;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_837) : "h"((uint16_t)(_tc_old_7[7] >> 16)));
                                float _cvt_f32_bf16_838;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_838) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_7[1] = _cvt_f32_bf16_837 + _cvt_f32_bf16_838;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_7[_lp*2 + 0], _tc_aw_7[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_839 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_a + 112)))), "r"(_raw_stv8_839[0]), "r"(_raw_stv8_839[1]), "r"(_raw_stv8_839[2]), "r"(_raw_stv8_839[3]), "r"(_raw_stv8_839[4]), "r"(_raw_stv8_839[5]), "r"(_raw_stv8_839[6]), "r"(_raw_stv8_839[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_8[8];
                                float _tc_aw_8[2];
                                {
                                    uint4 _uv4_840 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + er_col_b)) + 0);
                                    _tc_old_8[0 + 0] = _uv4_840.x;
                                    _tc_old_8[0 + 1] = _uv4_840.y;
                                    _tc_old_8[0 + 2] = _uv4_840.z;
                                    _tc_old_8[0 + 3] = _uv4_840.w;
                                }
                                {
                                    uint4 _uv4_841 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + er_col_b + 8)) + 0);
                                    _tc_old_8[4 + 0] = _uv4_841.x;
                                    _tc_old_8[4 + 1] = _uv4_841.y;
                                    _tc_old_8[4 + 2] = _uv4_841.z;
                                    _tc_old_8[4 + 3] = _uv4_841.w;
                                }
                                float _cvt_f32_bf16_842;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_842) : "h"((uint16_t)(_tc_old_8[0])));
                                float _cvt_f32_bf16_843;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_843) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_8[0] = _cvt_f32_bf16_842 + _cvt_f32_bf16_843;
                                float _cvt_f32_bf16_844;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_844) : "h"((uint16_t)(_tc_old_8[0] >> 16)));
                                float _cvt_f32_bf16_845;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_845) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_8[1] = _cvt_f32_bf16_844 + _cvt_f32_bf16_845;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_8[_lp*2 + 0], _tc_aw_8[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_846;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_846) : "h"((uint16_t)(_tc_old_8[1])));
                                float _cvt_f32_bf16_847;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_847) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_8[0] = _cvt_f32_bf16_846 + _cvt_f32_bf16_847;
                                float _cvt_f32_bf16_848;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_848) : "h"((uint16_t)(_tc_old_8[1] >> 16)));
                                float _cvt_f32_bf16_849;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_849) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_8[1] = _cvt_f32_bf16_848 + _cvt_f32_bf16_849;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_8[_lp*2 + 0], _tc_aw_8[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_850;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_850) : "h"((uint16_t)(_tc_old_8[2])));
                                float _cvt_f32_bf16_851;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_851) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_8[0] = _cvt_f32_bf16_850 + _cvt_f32_bf16_851;
                                float _cvt_f32_bf16_852;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_852) : "h"((uint16_t)(_tc_old_8[2] >> 16)));
                                float _cvt_f32_bf16_853;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_853) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_8[1] = _cvt_f32_bf16_852 + _cvt_f32_bf16_853;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_8[_lp*2 + 0], _tc_aw_8[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_854;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_854) : "h"((uint16_t)(_tc_old_8[3])));
                                float _cvt_f32_bf16_855;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_855) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_8[0] = _cvt_f32_bf16_854 + _cvt_f32_bf16_855;
                                float _cvt_f32_bf16_856;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_856) : "h"((uint16_t)(_tc_old_8[3] >> 16)));
                                float _cvt_f32_bf16_857;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_857) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_8[1] = _cvt_f32_bf16_856 + _cvt_f32_bf16_857;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_8[_lp*2 + 0], _tc_aw_8[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_858;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_858) : "h"((uint16_t)(_tc_old_8[4])));
                                float _cvt_f32_bf16_859;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_859) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_8[0] = _cvt_f32_bf16_858 + _cvt_f32_bf16_859;
                                float _cvt_f32_bf16_860;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_860) : "h"((uint16_t)(_tc_old_8[4] >> 16)));
                                float _cvt_f32_bf16_861;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_861) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_8[1] = _cvt_f32_bf16_860 + _cvt_f32_bf16_861;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_8[_lp*2 + 0], _tc_aw_8[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_862;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_862) : "h"((uint16_t)(_tc_old_8[5])));
                                float _cvt_f32_bf16_863;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_863) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_8[0] = _cvt_f32_bf16_862 + _cvt_f32_bf16_863;
                                float _cvt_f32_bf16_864;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_864) : "h"((uint16_t)(_tc_old_8[5] >> 16)));
                                float _cvt_f32_bf16_865;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_865) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_8[1] = _cvt_f32_bf16_864 + _cvt_f32_bf16_865;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_8[_lp*2 + 0], _tc_aw_8[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_866;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_866) : "h"((uint16_t)(_tc_old_8[6])));
                                float _cvt_f32_bf16_867;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_867) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_8[0] = _cvt_f32_bf16_866 + _cvt_f32_bf16_867;
                                float _cvt_f32_bf16_868;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_868) : "h"((uint16_t)(_tc_old_8[6] >> 16)));
                                float _cvt_f32_bf16_869;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_869) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_8[1] = _cvt_f32_bf16_868 + _cvt_f32_bf16_869;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_8[_lp*2 + 0], _tc_aw_8[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_870;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_870) : "h"((uint16_t)(_tc_old_8[7])));
                                float _cvt_f32_bf16_871;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_871) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_8[0] = _cvt_f32_bf16_870 + _cvt_f32_bf16_871;
                                float _cvt_f32_bf16_872;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_872) : "h"((uint16_t)(_tc_old_8[7] >> 16)));
                                float _cvt_f32_bf16_873;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_873) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_8[1] = _cvt_f32_bf16_872 + _cvt_f32_bf16_873;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_8[_lp*2 + 0], _tc_aw_8[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_874 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + er_col_b))), "r"(_raw_stv8_874[0]), "r"(_raw_stv8_874[1]), "r"(_raw_stv8_874[2]), "r"(_raw_stv8_874[3]), "r"(_raw_stv8_874[4]), "r"(_raw_stv8_874[5]), "r"(_raw_stv8_874[6]), "r"(_raw_stv8_874[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_9[8];
                                float _tc_aw_9[2];
                                {
                                    uint4 _uv4_875 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 16))) + 0);
                                    _tc_old_9[0 + 0] = _uv4_875.x;
                                    _tc_old_9[0 + 1] = _uv4_875.y;
                                    _tc_old_9[0 + 2] = _uv4_875.z;
                                    _tc_old_9[0 + 3] = _uv4_875.w;
                                }
                                {
                                    uint4 _uv4_876 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 16) + 8)) + 0);
                                    _tc_old_9[4 + 0] = _uv4_876.x;
                                    _tc_old_9[4 + 1] = _uv4_876.y;
                                    _tc_old_9[4 + 2] = _uv4_876.z;
                                    _tc_old_9[4 + 3] = _uv4_876.w;
                                }
                                float _cvt_f32_bf16_877;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_877) : "h"((uint16_t)(_tc_old_9[0])));
                                float _cvt_f32_bf16_878;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_878) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_9[0] = _cvt_f32_bf16_877 + _cvt_f32_bf16_878;
                                float _cvt_f32_bf16_879;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_879) : "h"((uint16_t)(_tc_old_9[0] >> 16)));
                                float _cvt_f32_bf16_880;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_880) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_9[1] = _cvt_f32_bf16_879 + _cvt_f32_bf16_880;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_9[_lp*2 + 0], _tc_aw_9[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_881;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_881) : "h"((uint16_t)(_tc_old_9[1])));
                                float _cvt_f32_bf16_882;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_882) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_9[0] = _cvt_f32_bf16_881 + _cvt_f32_bf16_882;
                                float _cvt_f32_bf16_883;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_883) : "h"((uint16_t)(_tc_old_9[1] >> 16)));
                                float _cvt_f32_bf16_884;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_884) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_9[1] = _cvt_f32_bf16_883 + _cvt_f32_bf16_884;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_9[_lp*2 + 0], _tc_aw_9[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_885;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_885) : "h"((uint16_t)(_tc_old_9[2])));
                                float _cvt_f32_bf16_886;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_886) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_9[0] = _cvt_f32_bf16_885 + _cvt_f32_bf16_886;
                                float _cvt_f32_bf16_887;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_887) : "h"((uint16_t)(_tc_old_9[2] >> 16)));
                                float _cvt_f32_bf16_888;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_888) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_9[1] = _cvt_f32_bf16_887 + _cvt_f32_bf16_888;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_9[_lp*2 + 0], _tc_aw_9[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_889;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_889) : "h"((uint16_t)(_tc_old_9[3])));
                                float _cvt_f32_bf16_890;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_890) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_9[0] = _cvt_f32_bf16_889 + _cvt_f32_bf16_890;
                                float _cvt_f32_bf16_891;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_891) : "h"((uint16_t)(_tc_old_9[3] >> 16)));
                                float _cvt_f32_bf16_892;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_892) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_9[1] = _cvt_f32_bf16_891 + _cvt_f32_bf16_892;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_9[_lp*2 + 0], _tc_aw_9[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_893;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_893) : "h"((uint16_t)(_tc_old_9[4])));
                                float _cvt_f32_bf16_894;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_894) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_9[0] = _cvt_f32_bf16_893 + _cvt_f32_bf16_894;
                                float _cvt_f32_bf16_895;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_895) : "h"((uint16_t)(_tc_old_9[4] >> 16)));
                                float _cvt_f32_bf16_896;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_896) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_9[1] = _cvt_f32_bf16_895 + _cvt_f32_bf16_896;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_9[_lp*2 + 0], _tc_aw_9[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_897;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_897) : "h"((uint16_t)(_tc_old_9[5])));
                                float _cvt_f32_bf16_898;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_898) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_9[0] = _cvt_f32_bf16_897 + _cvt_f32_bf16_898;
                                float _cvt_f32_bf16_899;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_899) : "h"((uint16_t)(_tc_old_9[5] >> 16)));
                                float _cvt_f32_bf16_900;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_900) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_9[1] = _cvt_f32_bf16_899 + _cvt_f32_bf16_900;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_9[_lp*2 + 0], _tc_aw_9[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_901;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_901) : "h"((uint16_t)(_tc_old_9[6])));
                                float _cvt_f32_bf16_902;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_902) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_9[0] = _cvt_f32_bf16_901 + _cvt_f32_bf16_902;
                                float _cvt_f32_bf16_903;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_903) : "h"((uint16_t)(_tc_old_9[6] >> 16)));
                                float _cvt_f32_bf16_904;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_904) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_9[1] = _cvt_f32_bf16_903 + _cvt_f32_bf16_904;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_9[_lp*2 + 0], _tc_aw_9[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_905;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_905) : "h"((uint16_t)(_tc_old_9[7])));
                                float _cvt_f32_bf16_906;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_906) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_9[0] = _cvt_f32_bf16_905 + _cvt_f32_bf16_906;
                                float _cvt_f32_bf16_907;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_907) : "h"((uint16_t)(_tc_old_9[7] >> 16)));
                                float _cvt_f32_bf16_908;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_908) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_9[1] = _cvt_f32_bf16_907 + _cvt_f32_bf16_908;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_9[_lp*2 + 0], _tc_aw_9[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_909 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_b + 16)))), "r"(_raw_stv8_909[0]), "r"(_raw_stv8_909[1]), "r"(_raw_stv8_909[2]), "r"(_raw_stv8_909[3]), "r"(_raw_stv8_909[4]), "r"(_raw_stv8_909[5]), "r"(_raw_stv8_909[6]), "r"(_raw_stv8_909[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_10[8];
                                float _tc_aw_10[2];
                                {
                                    uint4 _uv4_910 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 32))) + 0);
                                    _tc_old_10[0 + 0] = _uv4_910.x;
                                    _tc_old_10[0 + 1] = _uv4_910.y;
                                    _tc_old_10[0 + 2] = _uv4_910.z;
                                    _tc_old_10[0 + 3] = _uv4_910.w;
                                }
                                {
                                    uint4 _uv4_911 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 32) + 8)) + 0);
                                    _tc_old_10[4 + 0] = _uv4_911.x;
                                    _tc_old_10[4 + 1] = _uv4_911.y;
                                    _tc_old_10[4 + 2] = _uv4_911.z;
                                    _tc_old_10[4 + 3] = _uv4_911.w;
                                }
                                float _cvt_f32_bf16_912;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_912) : "h"((uint16_t)(_tc_old_10[0])));
                                float _cvt_f32_bf16_913;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_913) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_10[0] = _cvt_f32_bf16_912 + _cvt_f32_bf16_913;
                                float _cvt_f32_bf16_914;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_914) : "h"((uint16_t)(_tc_old_10[0] >> 16)));
                                float _cvt_f32_bf16_915;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_915) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_10[1] = _cvt_f32_bf16_914 + _cvt_f32_bf16_915;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_10[_lp*2 + 0], _tc_aw_10[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_916;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_916) : "h"((uint16_t)(_tc_old_10[1])));
                                float _cvt_f32_bf16_917;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_917) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_10[0] = _cvt_f32_bf16_916 + _cvt_f32_bf16_917;
                                float _cvt_f32_bf16_918;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_918) : "h"((uint16_t)(_tc_old_10[1] >> 16)));
                                float _cvt_f32_bf16_919;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_919) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_10[1] = _cvt_f32_bf16_918 + _cvt_f32_bf16_919;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_10[_lp*2 + 0], _tc_aw_10[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_920;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_920) : "h"((uint16_t)(_tc_old_10[2])));
                                float _cvt_f32_bf16_921;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_921) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_10[0] = _cvt_f32_bf16_920 + _cvt_f32_bf16_921;
                                float _cvt_f32_bf16_922;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_922) : "h"((uint16_t)(_tc_old_10[2] >> 16)));
                                float _cvt_f32_bf16_923;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_923) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_10[1] = _cvt_f32_bf16_922 + _cvt_f32_bf16_923;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_10[_lp*2 + 0], _tc_aw_10[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_924;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_924) : "h"((uint16_t)(_tc_old_10[3])));
                                float _cvt_f32_bf16_925;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_925) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_10[0] = _cvt_f32_bf16_924 + _cvt_f32_bf16_925;
                                float _cvt_f32_bf16_926;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_926) : "h"((uint16_t)(_tc_old_10[3] >> 16)));
                                float _cvt_f32_bf16_927;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_927) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_10[1] = _cvt_f32_bf16_926 + _cvt_f32_bf16_927;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_10[_lp*2 + 0], _tc_aw_10[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_928;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_928) : "h"((uint16_t)(_tc_old_10[4])));
                                float _cvt_f32_bf16_929;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_929) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_10[0] = _cvt_f32_bf16_928 + _cvt_f32_bf16_929;
                                float _cvt_f32_bf16_930;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_930) : "h"((uint16_t)(_tc_old_10[4] >> 16)));
                                float _cvt_f32_bf16_931;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_931) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_10[1] = _cvt_f32_bf16_930 + _cvt_f32_bf16_931;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_10[_lp*2 + 0], _tc_aw_10[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_932;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_932) : "h"((uint16_t)(_tc_old_10[5])));
                                float _cvt_f32_bf16_933;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_933) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_10[0] = _cvt_f32_bf16_932 + _cvt_f32_bf16_933;
                                float _cvt_f32_bf16_934;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_934) : "h"((uint16_t)(_tc_old_10[5] >> 16)));
                                float _cvt_f32_bf16_935;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_935) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_10[1] = _cvt_f32_bf16_934 + _cvt_f32_bf16_935;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_10[_lp*2 + 0], _tc_aw_10[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_936;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_936) : "h"((uint16_t)(_tc_old_10[6])));
                                float _cvt_f32_bf16_937;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_937) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_10[0] = _cvt_f32_bf16_936 + _cvt_f32_bf16_937;
                                float _cvt_f32_bf16_938;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_938) : "h"((uint16_t)(_tc_old_10[6] >> 16)));
                                float _cvt_f32_bf16_939;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_939) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_10[1] = _cvt_f32_bf16_938 + _cvt_f32_bf16_939;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_10[_lp*2 + 0], _tc_aw_10[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_940;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_940) : "h"((uint16_t)(_tc_old_10[7])));
                                float _cvt_f32_bf16_941;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_941) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_10[0] = _cvt_f32_bf16_940 + _cvt_f32_bf16_941;
                                float _cvt_f32_bf16_942;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_942) : "h"((uint16_t)(_tc_old_10[7] >> 16)));
                                float _cvt_f32_bf16_943;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_943) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_10[1] = _cvt_f32_bf16_942 + _cvt_f32_bf16_943;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_10[_lp*2 + 0], _tc_aw_10[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_944 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_b + 32)))), "r"(_raw_stv8_944[0]), "r"(_raw_stv8_944[1]), "r"(_raw_stv8_944[2]), "r"(_raw_stv8_944[3]), "r"(_raw_stv8_944[4]), "r"(_raw_stv8_944[5]), "r"(_raw_stv8_944[6]), "r"(_raw_stv8_944[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_11[8];
                                float _tc_aw_11[2];
                                {
                                    uint4 _uv4_945 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 48))) + 0);
                                    _tc_old_11[0 + 0] = _uv4_945.x;
                                    _tc_old_11[0 + 1] = _uv4_945.y;
                                    _tc_old_11[0 + 2] = _uv4_945.z;
                                    _tc_old_11[0 + 3] = _uv4_945.w;
                                }
                                {
                                    uint4 _uv4_946 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 48) + 8)) + 0);
                                    _tc_old_11[4 + 0] = _uv4_946.x;
                                    _tc_old_11[4 + 1] = _uv4_946.y;
                                    _tc_old_11[4 + 2] = _uv4_946.z;
                                    _tc_old_11[4 + 3] = _uv4_946.w;
                                }
                                float _cvt_f32_bf16_947;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_947) : "h"((uint16_t)(_tc_old_11[0])));
                                float _cvt_f32_bf16_948;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_948) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_11[0] = _cvt_f32_bf16_947 + _cvt_f32_bf16_948;
                                float _cvt_f32_bf16_949;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_949) : "h"((uint16_t)(_tc_old_11[0] >> 16)));
                                float _cvt_f32_bf16_950;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_950) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_11[1] = _cvt_f32_bf16_949 + _cvt_f32_bf16_950;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_11[_lp*2 + 0], _tc_aw_11[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_951;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_951) : "h"((uint16_t)(_tc_old_11[1])));
                                float _cvt_f32_bf16_952;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_952) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_11[0] = _cvt_f32_bf16_951 + _cvt_f32_bf16_952;
                                float _cvt_f32_bf16_953;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_953) : "h"((uint16_t)(_tc_old_11[1] >> 16)));
                                float _cvt_f32_bf16_954;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_954) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_11[1] = _cvt_f32_bf16_953 + _cvt_f32_bf16_954;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_11[_lp*2 + 0], _tc_aw_11[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_955;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_955) : "h"((uint16_t)(_tc_old_11[2])));
                                float _cvt_f32_bf16_956;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_956) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_11[0] = _cvt_f32_bf16_955 + _cvt_f32_bf16_956;
                                float _cvt_f32_bf16_957;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_957) : "h"((uint16_t)(_tc_old_11[2] >> 16)));
                                float _cvt_f32_bf16_958;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_958) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_11[1] = _cvt_f32_bf16_957 + _cvt_f32_bf16_958;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_11[_lp*2 + 0], _tc_aw_11[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_959;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_959) : "h"((uint16_t)(_tc_old_11[3])));
                                float _cvt_f32_bf16_960;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_960) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_11[0] = _cvt_f32_bf16_959 + _cvt_f32_bf16_960;
                                float _cvt_f32_bf16_961;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_961) : "h"((uint16_t)(_tc_old_11[3] >> 16)));
                                float _cvt_f32_bf16_962;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_962) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_11[1] = _cvt_f32_bf16_961 + _cvt_f32_bf16_962;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_11[_lp*2 + 0], _tc_aw_11[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_963;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_963) : "h"((uint16_t)(_tc_old_11[4])));
                                float _cvt_f32_bf16_964;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_964) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_11[0] = _cvt_f32_bf16_963 + _cvt_f32_bf16_964;
                                float _cvt_f32_bf16_965;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_965) : "h"((uint16_t)(_tc_old_11[4] >> 16)));
                                float _cvt_f32_bf16_966;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_966) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_11[1] = _cvt_f32_bf16_965 + _cvt_f32_bf16_966;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_11[_lp*2 + 0], _tc_aw_11[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_967;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_967) : "h"((uint16_t)(_tc_old_11[5])));
                                float _cvt_f32_bf16_968;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_968) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_11[0] = _cvt_f32_bf16_967 + _cvt_f32_bf16_968;
                                float _cvt_f32_bf16_969;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_969) : "h"((uint16_t)(_tc_old_11[5] >> 16)));
                                float _cvt_f32_bf16_970;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_970) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_11[1] = _cvt_f32_bf16_969 + _cvt_f32_bf16_970;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_11[_lp*2 + 0], _tc_aw_11[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_971;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_971) : "h"((uint16_t)(_tc_old_11[6])));
                                float _cvt_f32_bf16_972;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_972) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_11[0] = _cvt_f32_bf16_971 + _cvt_f32_bf16_972;
                                float _cvt_f32_bf16_973;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_973) : "h"((uint16_t)(_tc_old_11[6] >> 16)));
                                float _cvt_f32_bf16_974;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_974) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_11[1] = _cvt_f32_bf16_973 + _cvt_f32_bf16_974;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_11[_lp*2 + 0], _tc_aw_11[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_975;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_975) : "h"((uint16_t)(_tc_old_11[7])));
                                float _cvt_f32_bf16_976;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_976) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_11[0] = _cvt_f32_bf16_975 + _cvt_f32_bf16_976;
                                float _cvt_f32_bf16_977;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_977) : "h"((uint16_t)(_tc_old_11[7] >> 16)));
                                float _cvt_f32_bf16_978;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_978) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_11[1] = _cvt_f32_bf16_977 + _cvt_f32_bf16_978;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_11[_lp*2 + 0], _tc_aw_11[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_979 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_b + 48)))), "r"(_raw_stv8_979[0]), "r"(_raw_stv8_979[1]), "r"(_raw_stv8_979[2]), "r"(_raw_stv8_979[3]), "r"(_raw_stv8_979[4]), "r"(_raw_stv8_979[5]), "r"(_raw_stv8_979[6]), "r"(_raw_stv8_979[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_12[8];
                                float _tc_aw_12[2];
                                {
                                    uint4 _uv4_980 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 64))) + 0);
                                    _tc_old_12[0 + 0] = _uv4_980.x;
                                    _tc_old_12[0 + 1] = _uv4_980.y;
                                    _tc_old_12[0 + 2] = _uv4_980.z;
                                    _tc_old_12[0 + 3] = _uv4_980.w;
                                }
                                {
                                    uint4 _uv4_981 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 64) + 8)) + 0);
                                    _tc_old_12[4 + 0] = _uv4_981.x;
                                    _tc_old_12[4 + 1] = _uv4_981.y;
                                    _tc_old_12[4 + 2] = _uv4_981.z;
                                    _tc_old_12[4 + 3] = _uv4_981.w;
                                }
                                float _cvt_f32_bf16_982;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_982) : "h"((uint16_t)(_tc_old_12[0])));
                                float _cvt_f32_bf16_983;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_983) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_12[0] = _cvt_f32_bf16_982 + _cvt_f32_bf16_983;
                                float _cvt_f32_bf16_984;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_984) : "h"((uint16_t)(_tc_old_12[0] >> 16)));
                                float _cvt_f32_bf16_985;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_985) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_12[1] = _cvt_f32_bf16_984 + _cvt_f32_bf16_985;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_12[_lp*2 + 0], _tc_aw_12[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_986;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_986) : "h"((uint16_t)(_tc_old_12[1])));
                                float _cvt_f32_bf16_987;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_987) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_12[0] = _cvt_f32_bf16_986 + _cvt_f32_bf16_987;
                                float _cvt_f32_bf16_988;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_988) : "h"((uint16_t)(_tc_old_12[1] >> 16)));
                                float _cvt_f32_bf16_989;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_989) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_12[1] = _cvt_f32_bf16_988 + _cvt_f32_bf16_989;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_12[_lp*2 + 0], _tc_aw_12[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_990;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_990) : "h"((uint16_t)(_tc_old_12[2])));
                                float _cvt_f32_bf16_991;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_991) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_12[0] = _cvt_f32_bf16_990 + _cvt_f32_bf16_991;
                                float _cvt_f32_bf16_992;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_992) : "h"((uint16_t)(_tc_old_12[2] >> 16)));
                                float _cvt_f32_bf16_993;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_993) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_12[1] = _cvt_f32_bf16_992 + _cvt_f32_bf16_993;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_12[_lp*2 + 0], _tc_aw_12[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_994;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_994) : "h"((uint16_t)(_tc_old_12[3])));
                                float _cvt_f32_bf16_995;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_995) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_12[0] = _cvt_f32_bf16_994 + _cvt_f32_bf16_995;
                                float _cvt_f32_bf16_996;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_996) : "h"((uint16_t)(_tc_old_12[3] >> 16)));
                                float _cvt_f32_bf16_997;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_997) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_12[1] = _cvt_f32_bf16_996 + _cvt_f32_bf16_997;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_12[_lp*2 + 0], _tc_aw_12[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_998;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_998) : "h"((uint16_t)(_tc_old_12[4])));
                                float _cvt_f32_bf16_999;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_999) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_12[0] = _cvt_f32_bf16_998 + _cvt_f32_bf16_999;
                                float _cvt_f32_bf16_1000;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1000) : "h"((uint16_t)(_tc_old_12[4] >> 16)));
                                float _cvt_f32_bf16_1001;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1001) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_12[1] = _cvt_f32_bf16_1000 + _cvt_f32_bf16_1001;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_12[_lp*2 + 0], _tc_aw_12[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1002;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1002) : "h"((uint16_t)(_tc_old_12[5])));
                                float _cvt_f32_bf16_1003;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1003) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_12[0] = _cvt_f32_bf16_1002 + _cvt_f32_bf16_1003;
                                float _cvt_f32_bf16_1004;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1004) : "h"((uint16_t)(_tc_old_12[5] >> 16)));
                                float _cvt_f32_bf16_1005;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1005) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_12[1] = _cvt_f32_bf16_1004 + _cvt_f32_bf16_1005;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_12[_lp*2 + 0], _tc_aw_12[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1006;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1006) : "h"((uint16_t)(_tc_old_12[6])));
                                float _cvt_f32_bf16_1007;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1007) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_12[0] = _cvt_f32_bf16_1006 + _cvt_f32_bf16_1007;
                                float _cvt_f32_bf16_1008;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1008) : "h"((uint16_t)(_tc_old_12[6] >> 16)));
                                float _cvt_f32_bf16_1009;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1009) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_12[1] = _cvt_f32_bf16_1008 + _cvt_f32_bf16_1009;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_12[_lp*2 + 0], _tc_aw_12[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1010;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1010) : "h"((uint16_t)(_tc_old_12[7])));
                                float _cvt_f32_bf16_1011;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1011) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_12[0] = _cvt_f32_bf16_1010 + _cvt_f32_bf16_1011;
                                float _cvt_f32_bf16_1012;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1012) : "h"((uint16_t)(_tc_old_12[7] >> 16)));
                                float _cvt_f32_bf16_1013;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1013) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_12[1] = _cvt_f32_bf16_1012 + _cvt_f32_bf16_1013;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_12[_lp*2 + 0], _tc_aw_12[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_1014 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_b + 64)))), "r"(_raw_stv8_1014[0]), "r"(_raw_stv8_1014[1]), "r"(_raw_stv8_1014[2]), "r"(_raw_stv8_1014[3]), "r"(_raw_stv8_1014[4]), "r"(_raw_stv8_1014[5]), "r"(_raw_stv8_1014[6]), "r"(_raw_stv8_1014[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_13[8];
                                float _tc_aw_13[2];
                                {
                                    uint4 _uv4_1015 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 80))) + 0);
                                    _tc_old_13[0 + 0] = _uv4_1015.x;
                                    _tc_old_13[0 + 1] = _uv4_1015.y;
                                    _tc_old_13[0 + 2] = _uv4_1015.z;
                                    _tc_old_13[0 + 3] = _uv4_1015.w;
                                }
                                {
                                    uint4 _uv4_1016 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 80) + 8)) + 0);
                                    _tc_old_13[4 + 0] = _uv4_1016.x;
                                    _tc_old_13[4 + 1] = _uv4_1016.y;
                                    _tc_old_13[4 + 2] = _uv4_1016.z;
                                    _tc_old_13[4 + 3] = _uv4_1016.w;
                                }
                                float _cvt_f32_bf16_1017;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1017) : "h"((uint16_t)(_tc_old_13[0])));
                                float _cvt_f32_bf16_1018;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1018) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_13[0] = _cvt_f32_bf16_1017 + _cvt_f32_bf16_1018;
                                float _cvt_f32_bf16_1019;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1019) : "h"((uint16_t)(_tc_old_13[0] >> 16)));
                                float _cvt_f32_bf16_1020;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1020) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_13[1] = _cvt_f32_bf16_1019 + _cvt_f32_bf16_1020;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_13[_lp*2 + 0], _tc_aw_13[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1021;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1021) : "h"((uint16_t)(_tc_old_13[1])));
                                float _cvt_f32_bf16_1022;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1022) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_13[0] = _cvt_f32_bf16_1021 + _cvt_f32_bf16_1022;
                                float _cvt_f32_bf16_1023;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1023) : "h"((uint16_t)(_tc_old_13[1] >> 16)));
                                float _cvt_f32_bf16_1024;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1024) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_13[1] = _cvt_f32_bf16_1023 + _cvt_f32_bf16_1024;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_13[_lp*2 + 0], _tc_aw_13[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1025;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1025) : "h"((uint16_t)(_tc_old_13[2])));
                                float _cvt_f32_bf16_1026;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1026) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_13[0] = _cvt_f32_bf16_1025 + _cvt_f32_bf16_1026;
                                float _cvt_f32_bf16_1027;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1027) : "h"((uint16_t)(_tc_old_13[2] >> 16)));
                                float _cvt_f32_bf16_1028;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1028) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_13[1] = _cvt_f32_bf16_1027 + _cvt_f32_bf16_1028;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_13[_lp*2 + 0], _tc_aw_13[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1029;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1029) : "h"((uint16_t)(_tc_old_13[3])));
                                float _cvt_f32_bf16_1030;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1030) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_13[0] = _cvt_f32_bf16_1029 + _cvt_f32_bf16_1030;
                                float _cvt_f32_bf16_1031;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1031) : "h"((uint16_t)(_tc_old_13[3] >> 16)));
                                float _cvt_f32_bf16_1032;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1032) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_13[1] = _cvt_f32_bf16_1031 + _cvt_f32_bf16_1032;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_13[_lp*2 + 0], _tc_aw_13[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1033;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1033) : "h"((uint16_t)(_tc_old_13[4])));
                                float _cvt_f32_bf16_1034;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1034) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_13[0] = _cvt_f32_bf16_1033 + _cvt_f32_bf16_1034;
                                float _cvt_f32_bf16_1035;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1035) : "h"((uint16_t)(_tc_old_13[4] >> 16)));
                                float _cvt_f32_bf16_1036;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1036) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_13[1] = _cvt_f32_bf16_1035 + _cvt_f32_bf16_1036;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_13[_lp*2 + 0], _tc_aw_13[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1037;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1037) : "h"((uint16_t)(_tc_old_13[5])));
                                float _cvt_f32_bf16_1038;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1038) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_13[0] = _cvt_f32_bf16_1037 + _cvt_f32_bf16_1038;
                                float _cvt_f32_bf16_1039;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1039) : "h"((uint16_t)(_tc_old_13[5] >> 16)));
                                float _cvt_f32_bf16_1040;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1040) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_13[1] = _cvt_f32_bf16_1039 + _cvt_f32_bf16_1040;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_13[_lp*2 + 0], _tc_aw_13[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1041;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1041) : "h"((uint16_t)(_tc_old_13[6])));
                                float _cvt_f32_bf16_1042;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1042) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_13[0] = _cvt_f32_bf16_1041 + _cvt_f32_bf16_1042;
                                float _cvt_f32_bf16_1043;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1043) : "h"((uint16_t)(_tc_old_13[6] >> 16)));
                                float _cvt_f32_bf16_1044;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1044) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_13[1] = _cvt_f32_bf16_1043 + _cvt_f32_bf16_1044;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_13[_lp*2 + 0], _tc_aw_13[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1045;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1045) : "h"((uint16_t)(_tc_old_13[7])));
                                float _cvt_f32_bf16_1046;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1046) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_13[0] = _cvt_f32_bf16_1045 + _cvt_f32_bf16_1046;
                                float _cvt_f32_bf16_1047;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1047) : "h"((uint16_t)(_tc_old_13[7] >> 16)));
                                float _cvt_f32_bf16_1048;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1048) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_13[1] = _cvt_f32_bf16_1047 + _cvt_f32_bf16_1048;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_13[_lp*2 + 0], _tc_aw_13[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_1049 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_b + 80)))), "r"(_raw_stv8_1049[0]), "r"(_raw_stv8_1049[1]), "r"(_raw_stv8_1049[2]), "r"(_raw_stv8_1049[3]), "r"(_raw_stv8_1049[4]), "r"(_raw_stv8_1049[5]), "r"(_raw_stv8_1049[6]), "r"(_raw_stv8_1049[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_14[8];
                                float _tc_aw_14[2];
                                {
                                    uint4 _uv4_1050 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 96))) + 0);
                                    _tc_old_14[0 + 0] = _uv4_1050.x;
                                    _tc_old_14[0 + 1] = _uv4_1050.y;
                                    _tc_old_14[0 + 2] = _uv4_1050.z;
                                    _tc_old_14[0 + 3] = _uv4_1050.w;
                                }
                                {
                                    uint4 _uv4_1051 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 96) + 8)) + 0);
                                    _tc_old_14[4 + 0] = _uv4_1051.x;
                                    _tc_old_14[4 + 1] = _uv4_1051.y;
                                    _tc_old_14[4 + 2] = _uv4_1051.z;
                                    _tc_old_14[4 + 3] = _uv4_1051.w;
                                }
                                float _cvt_f32_bf16_1052;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1052) : "h"((uint16_t)(_tc_old_14[0])));
                                float _cvt_f32_bf16_1053;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1053) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_14[0] = _cvt_f32_bf16_1052 + _cvt_f32_bf16_1053;
                                float _cvt_f32_bf16_1054;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1054) : "h"((uint16_t)(_tc_old_14[0] >> 16)));
                                float _cvt_f32_bf16_1055;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1055) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_14[1] = _cvt_f32_bf16_1054 + _cvt_f32_bf16_1055;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_14[_lp*2 + 0], _tc_aw_14[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1056;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1056) : "h"((uint16_t)(_tc_old_14[1])));
                                float _cvt_f32_bf16_1057;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1057) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_14[0] = _cvt_f32_bf16_1056 + _cvt_f32_bf16_1057;
                                float _cvt_f32_bf16_1058;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1058) : "h"((uint16_t)(_tc_old_14[1] >> 16)));
                                float _cvt_f32_bf16_1059;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1059) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_14[1] = _cvt_f32_bf16_1058 + _cvt_f32_bf16_1059;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_14[_lp*2 + 0], _tc_aw_14[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1060;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1060) : "h"((uint16_t)(_tc_old_14[2])));
                                float _cvt_f32_bf16_1061;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1061) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_14[0] = _cvt_f32_bf16_1060 + _cvt_f32_bf16_1061;
                                float _cvt_f32_bf16_1062;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1062) : "h"((uint16_t)(_tc_old_14[2] >> 16)));
                                float _cvt_f32_bf16_1063;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1063) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_14[1] = _cvt_f32_bf16_1062 + _cvt_f32_bf16_1063;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_14[_lp*2 + 0], _tc_aw_14[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1064;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1064) : "h"((uint16_t)(_tc_old_14[3])));
                                float _cvt_f32_bf16_1065;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1065) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_14[0] = _cvt_f32_bf16_1064 + _cvt_f32_bf16_1065;
                                float _cvt_f32_bf16_1066;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1066) : "h"((uint16_t)(_tc_old_14[3] >> 16)));
                                float _cvt_f32_bf16_1067;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1067) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_14[1] = _cvt_f32_bf16_1066 + _cvt_f32_bf16_1067;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_14[_lp*2 + 0], _tc_aw_14[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1068;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1068) : "h"((uint16_t)(_tc_old_14[4])));
                                float _cvt_f32_bf16_1069;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1069) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_14[0] = _cvt_f32_bf16_1068 + _cvt_f32_bf16_1069;
                                float _cvt_f32_bf16_1070;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1070) : "h"((uint16_t)(_tc_old_14[4] >> 16)));
                                float _cvt_f32_bf16_1071;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1071) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_14[1] = _cvt_f32_bf16_1070 + _cvt_f32_bf16_1071;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_14[_lp*2 + 0], _tc_aw_14[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1072;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1072) : "h"((uint16_t)(_tc_old_14[5])));
                                float _cvt_f32_bf16_1073;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1073) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_14[0] = _cvt_f32_bf16_1072 + _cvt_f32_bf16_1073;
                                float _cvt_f32_bf16_1074;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1074) : "h"((uint16_t)(_tc_old_14[5] >> 16)));
                                float _cvt_f32_bf16_1075;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1075) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_14[1] = _cvt_f32_bf16_1074 + _cvt_f32_bf16_1075;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_14[_lp*2 + 0], _tc_aw_14[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1076;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1076) : "h"((uint16_t)(_tc_old_14[6])));
                                float _cvt_f32_bf16_1077;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1077) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_14[0] = _cvt_f32_bf16_1076 + _cvt_f32_bf16_1077;
                                float _cvt_f32_bf16_1078;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1078) : "h"((uint16_t)(_tc_old_14[6] >> 16)));
                                float _cvt_f32_bf16_1079;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1079) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_14[1] = _cvt_f32_bf16_1078 + _cvt_f32_bf16_1079;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_14[_lp*2 + 0], _tc_aw_14[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1080;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1080) : "h"((uint16_t)(_tc_old_14[7])));
                                float _cvt_f32_bf16_1081;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1081) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_14[0] = _cvt_f32_bf16_1080 + _cvt_f32_bf16_1081;
                                float _cvt_f32_bf16_1082;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1082) : "h"((uint16_t)(_tc_old_14[7] >> 16)));
                                float _cvt_f32_bf16_1083;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1083) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_14[1] = _cvt_f32_bf16_1082 + _cvt_f32_bf16_1083;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_14[_lp*2 + 0], _tc_aw_14[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_1084 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_b + 96)))), "r"(_raw_stv8_1084[0]), "r"(_raw_stv8_1084[1]), "r"(_raw_stv8_1084[2]), "r"(_raw_stv8_1084[3]), "r"(_raw_stv8_1084[4]), "r"(_raw_stv8_1084[5]), "r"(_raw_stv8_1084[6]), "r"(_raw_stv8_1084[7]) : "memory");
                                }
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
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 0], _er_tload[_lp*2+1 + 0]));
                                _er_tpack[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 2], _er_tload[_lp*2+1 + 2]));
                                _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 4], _er_tload[_lp*2+1 + 4]));
                                _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 6], _er_tload[_lp*2+1 + 6]));
                                _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 8], _er_tload[_lp*2+1 + 8]));
                                _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 10], _er_tload[_lp*2+1 + 10]));
                                _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 12], _er_tload[_lp*2+1 + 12]));
                                _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_er_tload[_lp*2 + 14], _er_tload[_lp*2+1 + 14]));
                                _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            if (ac_live_t == 1) {
                                unsigned int _tc_old_15[8];
                                float _tc_aw_15[2];
                                {
                                    uint4 _uv4_1085 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 112))) + 0);
                                    _tc_old_15[0 + 0] = _uv4_1085.x;
                                    _tc_old_15[0 + 1] = _uv4_1085.y;
                                    _tc_old_15[0 + 2] = _uv4_1085.z;
                                    _tc_old_15[0 + 3] = _uv4_1085.w;
                                }
                                {
                                    uint4 _uv4_1086 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(C + (er_out_t + (er_col_b + 112) + 8)) + 0);
                                    _tc_old_15[4 + 0] = _uv4_1086.x;
                                    _tc_old_15[4 + 1] = _uv4_1086.y;
                                    _tc_old_15[4 + 2] = _uv4_1086.z;
                                    _tc_old_15[4 + 3] = _uv4_1086.w;
                                }
                                float _cvt_f32_bf16_1087;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1087) : "h"((uint16_t)(_tc_old_15[0])));
                                float _cvt_f32_bf16_1088;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1088) : "h"((uint16_t)(_er_tpack[0])));
                                _tc_aw_15[0] = _cvt_f32_bf16_1087 + _cvt_f32_bf16_1088;
                                float _cvt_f32_bf16_1089;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1089) : "h"((uint16_t)(_tc_old_15[0] >> 16)));
                                float _cvt_f32_bf16_1090;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1090) : "h"((uint16_t)(_er_tpack[0] >> 16)));
                                _tc_aw_15[1] = _cvt_f32_bf16_1089 + _cvt_f32_bf16_1090;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_15[_lp*2 + 0], _tc_aw_15[_lp*2+1 + 0]));
                                    _er_tpack[_lp] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1091;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1091) : "h"((uint16_t)(_tc_old_15[1])));
                                float _cvt_f32_bf16_1092;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1092) : "h"((uint16_t)(_er_tpack[1])));
                                _tc_aw_15[0] = _cvt_f32_bf16_1091 + _cvt_f32_bf16_1092;
                                float _cvt_f32_bf16_1093;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1093) : "h"((uint16_t)(_tc_old_15[1] >> 16)));
                                float _cvt_f32_bf16_1094;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1094) : "h"((uint16_t)(_er_tpack[1] >> 16)));
                                _tc_aw_15[1] = _cvt_f32_bf16_1093 + _cvt_f32_bf16_1094;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_15[_lp*2 + 0], _tc_aw_15[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1095;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1095) : "h"((uint16_t)(_tc_old_15[2])));
                                float _cvt_f32_bf16_1096;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1096) : "h"((uint16_t)(_er_tpack[2])));
                                _tc_aw_15[0] = _cvt_f32_bf16_1095 + _cvt_f32_bf16_1096;
                                float _cvt_f32_bf16_1097;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1097) : "h"((uint16_t)(_tc_old_15[2] >> 16)));
                                float _cvt_f32_bf16_1098;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1098) : "h"((uint16_t)(_er_tpack[2] >> 16)));
                                _tc_aw_15[1] = _cvt_f32_bf16_1097 + _cvt_f32_bf16_1098;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_15[_lp*2 + 0], _tc_aw_15[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1099;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1099) : "h"((uint16_t)(_tc_old_15[3])));
                                float _cvt_f32_bf16_1100;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1100) : "h"((uint16_t)(_er_tpack[3])));
                                _tc_aw_15[0] = _cvt_f32_bf16_1099 + _cvt_f32_bf16_1100;
                                float _cvt_f32_bf16_1101;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1101) : "h"((uint16_t)(_tc_old_15[3] >> 16)));
                                float _cvt_f32_bf16_1102;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1102) : "h"((uint16_t)(_er_tpack[3] >> 16)));
                                _tc_aw_15[1] = _cvt_f32_bf16_1101 + _cvt_f32_bf16_1102;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_15[_lp*2 + 0], _tc_aw_15[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1103;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1103) : "h"((uint16_t)(_tc_old_15[4])));
                                float _cvt_f32_bf16_1104;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1104) : "h"((uint16_t)(_er_tpack[4])));
                                _tc_aw_15[0] = _cvt_f32_bf16_1103 + _cvt_f32_bf16_1104;
                                float _cvt_f32_bf16_1105;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1105) : "h"((uint16_t)(_tc_old_15[4] >> 16)));
                                float _cvt_f32_bf16_1106;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1106) : "h"((uint16_t)(_er_tpack[4] >> 16)));
                                _tc_aw_15[1] = _cvt_f32_bf16_1105 + _cvt_f32_bf16_1106;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_15[_lp*2 + 0], _tc_aw_15[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1107;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1107) : "h"((uint16_t)(_tc_old_15[5])));
                                float _cvt_f32_bf16_1108;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1108) : "h"((uint16_t)(_er_tpack[5])));
                                _tc_aw_15[0] = _cvt_f32_bf16_1107 + _cvt_f32_bf16_1108;
                                float _cvt_f32_bf16_1109;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1109) : "h"((uint16_t)(_tc_old_15[5] >> 16)));
                                float _cvt_f32_bf16_1110;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1110) : "h"((uint16_t)(_er_tpack[5] >> 16)));
                                _tc_aw_15[1] = _cvt_f32_bf16_1109 + _cvt_f32_bf16_1110;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_15[_lp*2 + 0], _tc_aw_15[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1111;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1111) : "h"((uint16_t)(_tc_old_15[6])));
                                float _cvt_f32_bf16_1112;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1112) : "h"((uint16_t)(_er_tpack[6])));
                                _tc_aw_15[0] = _cvt_f32_bf16_1111 + _cvt_f32_bf16_1112;
                                float _cvt_f32_bf16_1113;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1113) : "h"((uint16_t)(_tc_old_15[6] >> 16)));
                                float _cvt_f32_bf16_1114;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1114) : "h"((uint16_t)(_er_tpack[6] >> 16)));
                                _tc_aw_15[1] = _cvt_f32_bf16_1113 + _cvt_f32_bf16_1114;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_15[_lp*2 + 0], _tc_aw_15[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                float _cvt_f32_bf16_1115;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1115) : "h"((uint16_t)(_tc_old_15[7])));
                                float _cvt_f32_bf16_1116;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1116) : "h"((uint16_t)(_er_tpack[7])));
                                _tc_aw_15[0] = _cvt_f32_bf16_1115 + _cvt_f32_bf16_1116;
                                float _cvt_f32_bf16_1117;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1117) : "h"((uint16_t)(_tc_old_15[7] >> 16)));
                                float _cvt_f32_bf16_1118;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_1118) : "h"((uint16_t)(_er_tpack[7] >> 16)));
                                _tc_aw_15[1] = _cvt_f32_bf16_1117 + _cvt_f32_bf16_1118;
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tc_aw_15[_lp*2 + 0], _tc_aw_15[_lp*2+1 + 0]));
                                    _er_tpack[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                {
                                    const unsigned* _raw_stv8_1119 = reinterpret_cast<const unsigned*>(_er_tpack);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(C + (er_out_t + (er_col_b + 112)))), "r"(_raw_stv8_1119[0]), "r"(_raw_stv8_1119[1]), "r"(_raw_stv8_1119[2]), "r"(_raw_stv8_1119[3]), "r"(_raw_stv8_1119[4]), "r"(_raw_stv8_1119[5]), "r"(_raw_stv8_1119[6]), "r"(_raw_stv8_1119[7]) : "memory");
                                }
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
