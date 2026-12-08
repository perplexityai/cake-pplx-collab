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



__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}




__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}









__device__ __forceinline__ void tma_store_3d(
    const void *tmap, int x, int y, int z, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3}], [%4];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_addr) : "memory");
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


__device__ __forceinline__ unsigned int __as_u32(float v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "f"(v));
    return u;
}
__device__ __forceinline__ unsigned int __as_u32(__nv_bfloat162 v) {
    return *reinterpret_cast<const unsigned int*>(&v);
}
__device__ __forceinline__ unsigned int __as_u32(unsigned int v) { return v; }
__device__ __forceinline__ unsigned int __as_u32(int v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(v));
    return u;
}

extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_dsa_h64_det_train_74ece35580f5aeca9779(const __grid_constant__ CUtensorMap q_k, const __grid_constant__ CUtensorMap q_mn, const __grid_constant__ CUtensorMap q_rope, const __grid_constant__ CUtensorMap do_k, const __grid_constant__ CUtensorMap do_mn, const __grid_constant__ CUtensorMap kv_latent, const __grid_constant__ CUtensorMap k_rope, const __grid_constant__ CUtensorMap ds_out, int* __restrict__ dkv_acc, int* __restrict__ e_lat, unsigned long long* __restrict__ cnt64, float* __restrict__ lse, float* __restrict__ delta, int* __restrict__ indices, int* __restrict__ topk_length, int num_queries, int num_heads, int num_kv, int topk, int idx_stride, int indices_offset, int has_topk_length, int dkv_stride, float sm_scale, float scale_log2)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define qs_full_addr (mbar_base + 0)
    #define v_full_addr (mbar_base + 8)
    #define kr_full_addr (mbar_base + 24)
    #define mux_full_addr (mbar_base + 32)
    #define v_empty_addr (mbar_base + 48)
    #define kr_empty_addr (mbar_base + 64)
    #define mux_empty_addr (mbar_base + 72)
    #define s_full_addr (mbar_base + 88)
    #define dp_full_addr (mbar_base + 96)
    #define p_used_addr (mbar_base + 104)
    #define ds_used_addr (mbar_base + 112)
    #define dkv_full_addr (mbar_base + 120)
    #define s_empty_addr (mbar_base + 136)
    #define dp_empty_addr (mbar_base + 144)
    #define p_full_addr (mbar_base + 152)
    #define ds_full_addr (mbar_base + 160)
    #define dkv_empty_addr (mbar_base + 168)
    #define stats_full_addr (mbar_base + 184)
    #define blocks_ready_addr (mbar_base + 192)
    #define idx_full_addr (mbar_base + 200)
    #define idx_free_addr (mbar_base + 224)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    __nv_bfloat16* qvb = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int qvb_addr = smem + 1024;
    __nv_bfloat16* qr = reinterpret_cast<__nv_bfloat16*>(smem_raw + 66560);
    const int qr_addr = smem + 66560;
    __nv_bfloat16* v_ring = reinterpret_cast<__nv_bfloat16*>(smem_raw + 74752);
    const int v_ring_addr = smem + 74752;
    __nv_bfloat16* kr = reinterpret_cast<__nv_bfloat16*>(smem_raw + 140288);
    const int kr_addr = smem + 140288;
    __nv_bfloat16* mux_k = reinterpret_cast<__nv_bfloat16*>(smem_raw + 148480);
    const int mux_k_addr = smem + 148480;
    __nv_bfloat16* mux_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 148480);
    const int mux_mn_addr = smem + 148480;
    __nv_bfloat16* pds_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 214016);
    const int pds_addr = smem + 214016;
    int* tile_idx = reinterpret_cast<int*>(smem_raw + 230400);
    const int tile_idx_addr = smem + 230400;
    int* blocks_word = reinterpret_cast<int*>(smem_raw + 231936);
    const int blocks_word_addr = smem + 231936;

    // Kernel setup ops
    if (warp == 8 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&q_k))) : "memory"); }
    if (warp == 8 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&q_mn))) : "memory"); }
    if (warp == 8 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&q_rope))) : "memory"); }
    if (warp == 8 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&do_k))) : "memory"); }
    if (warp == 8 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&do_mn))) : "memory"); }
    if (warp == 12 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&kv_latent))) : "memory"); }
    if (warp == 12 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&k_rope))) : "memory"); }
    if (warp == 0 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&ds_out))) : "memory"); }

    // Mbarrier init (31 barriers at smem_raw[0..248))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // qs_full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // v_full: 2 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            // kr_full: 1 barriers, init_count=1
            mbarrier_init(smem + 24, 1);
            // mux_full: 2 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            // v_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // kr_empty: 1 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            // mux_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 72, 1);
            mbarrier_init(smem + 80, 1);
            // s_full: 1 barriers, init_count=1
            mbarrier_init(smem + 88, 1);
            // dp_full: 1 barriers, init_count=1
            mbarrier_init(smem + 96, 1);
            // p_used: 1 barriers, init_count=1
            mbarrier_init(smem + 104, 1);
            // ds_used: 1 barriers, init_count=1
            mbarrier_init(smem + 112, 1);
            // dkv_full: 2 barriers, init_count=1
            mbarrier_init(smem + 120, 1);
            mbarrier_init(smem + 128, 1);
            // s_empty: 1 barriers, init_count=256
            mbarrier_init(smem + 136, 256);
            // dp_empty: 1 barriers, init_count=256
            mbarrier_init(smem + 144, 256);
            // p_full: 1 barriers, init_count=256
            mbarrier_init(smem + 152, 256);
            // ds_full: 1 barriers, init_count=256
            mbarrier_init(smem + 160, 256);
            // dkv_empty: 2 barriers, init_count=256
            mbarrier_init(smem + 168, 256);
            mbarrier_init(smem + 176, 256);
            // stats_full: 1 barriers, init_count=32
            mbarrier_init(smem + 184, 32);
            // blocks_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 192, 1);
            // idx_full: 3 barriers, init_count=16
            mbarrier_init(smem + 200, 16);
            mbarrier_init(smem + 208, 16);
            mbarrier_init(smem + 216, 16);
            // idx_free: 3 barriers, init_count=260
            mbarrier_init(smem + 224, 260);
            mbarrier_init(smem + 232, 260);
            mbarrier_init(smem + 240, 260);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 248);
    if (warp == 4) {
        int _tmem_hold = smem + 248;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_tmem = taddr;

    // Kernel post-init ops
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 96;");
    }

    // ---- Role: compute ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 200;");
        { // compute_main
            int token = num_queries - 1 - blockIdx.x / 2;
            int rank = cta_rank;
            int q = warp;
            int lane_0 = lane;
            int lane_base = (tid & 96) << 16;
            int kbase = 32 * (q % 2) + lane_0 / 4;
            int hbase = 64 * (q / 2) + 2 * (lane_0 % 4);
            int r8 = lane_0 % 8;
            int m4 = lane_0 / 8;
            int st_row = 64 * (q / 2) + 8 * (m4 / 2) + r8;
            int st_chunk0 = 4 * (q % 2) + m4 % 2;
            int own = rank * 64;
            mbarrier_wait(blocks_ready_addr, 0);
            int blocks = blocks_word[0];
            int gc = 0;
            mbarrier_wait(stats_full_addr, 0);
            alignas(8) float lse2[16];
            alignas(8) float dl[16];
            int hc_0 = hbase;
            lse2[0] = CUDART_INF_F;
            dl[0] = 0.0f;
            if (hc_0 < num_heads) {
                long long hidx_0 = (long long)token * (long long)num_heads + (long long)hc_0;
                lse2[0] = lse[hidx_0] * 1.442695f;
                dl[0] = delta[hidx_0];
            }
            int hc_1 = hbase + 1;
            lse2[1] = CUDART_INF_F;
            dl[1] = 0.0f;
            if (hc_1 < num_heads) {
                long long hidx_1 = (long long)token * (long long)num_heads + (long long)hc_1;
                lse2[1] = lse[hidx_1] * 1.442695f;
                dl[1] = delta[hidx_1];
            }
            int hc_2 = hbase + 8;
            lse2[2] = CUDART_INF_F;
            dl[2] = 0.0f;
            if (hc_2 < num_heads) {
                long long hidx_2 = (long long)token * (long long)num_heads + (long long)hc_2;
                lse2[2] = lse[hidx_2] * 1.442695f;
                dl[2] = delta[hidx_2];
            }
            int hc_3 = hbase + 8 + 1;
            lse2[3] = CUDART_INF_F;
            dl[3] = 0.0f;
            if (hc_3 < num_heads) {
                long long hidx_3 = (long long)token * (long long)num_heads + (long long)hc_3;
                lse2[3] = lse[hidx_3] * 1.442695f;
                dl[3] = delta[hidx_3];
            }
            int hc_4 = hbase + 16;
            lse2[4] = CUDART_INF_F;
            dl[4] = 0.0f;
            if (hc_4 < num_heads) {
                long long hidx_4 = (long long)token * (long long)num_heads + (long long)hc_4;
                lse2[4] = lse[hidx_4] * 1.442695f;
                dl[4] = delta[hidx_4];
            }
            int hc_5 = hbase + 16 + 1;
            lse2[5] = CUDART_INF_F;
            dl[5] = 0.0f;
            if (hc_5 < num_heads) {
                long long hidx_5 = (long long)token * (long long)num_heads + (long long)hc_5;
                lse2[5] = lse[hidx_5] * 1.442695f;
                dl[5] = delta[hidx_5];
            }
            int hc_6 = hbase + 24;
            lse2[6] = CUDART_INF_F;
            dl[6] = 0.0f;
            if (hc_6 < num_heads) {
                long long hidx_6 = (long long)token * (long long)num_heads + (long long)hc_6;
                lse2[6] = lse[hidx_6] * 1.442695f;
                dl[6] = delta[hidx_6];
            }
            int hc_7 = hbase + 24 + 1;
            lse2[7] = CUDART_INF_F;
            dl[7] = 0.0f;
            if (hc_7 < num_heads) {
                long long hidx_7 = (long long)token * (long long)num_heads + (long long)hc_7;
                lse2[7] = lse[hidx_7] * 1.442695f;
                dl[7] = delta[hidx_7];
            }
            int hc_8 = hbase + 32;
            lse2[8] = CUDART_INF_F;
            dl[8] = 0.0f;
            if (hc_8 < num_heads) {
                long long hidx_8 = (long long)token * (long long)num_heads + (long long)hc_8;
                lse2[8] = lse[hidx_8] * 1.442695f;
                dl[8] = delta[hidx_8];
            }
            int hc_9 = hbase + 32 + 1;
            lse2[9] = CUDART_INF_F;
            dl[9] = 0.0f;
            if (hc_9 < num_heads) {
                long long hidx_9 = (long long)token * (long long)num_heads + (long long)hc_9;
                lse2[9] = lse[hidx_9] * 1.442695f;
                dl[9] = delta[hidx_9];
            }
            int hc_10 = hbase + 40;
            lse2[10] = CUDART_INF_F;
            dl[10] = 0.0f;
            if (hc_10 < num_heads) {
                long long hidx_10 = (long long)token * (long long)num_heads + (long long)hc_10;
                lse2[10] = lse[hidx_10] * 1.442695f;
                dl[10] = delta[hidx_10];
            }
            int hc_11 = hbase + 40 + 1;
            lse2[11] = CUDART_INF_F;
            dl[11] = 0.0f;
            if (hc_11 < num_heads) {
                long long hidx_11 = (long long)token * (long long)num_heads + (long long)hc_11;
                lse2[11] = lse[hidx_11] * 1.442695f;
                dl[11] = delta[hidx_11];
            }
            int hc_12 = hbase + 48;
            lse2[12] = CUDART_INF_F;
            dl[12] = 0.0f;
            if (hc_12 < num_heads) {
                long long hidx_12 = (long long)token * (long long)num_heads + (long long)hc_12;
                lse2[12] = lse[hidx_12] * 1.442695f;
                dl[12] = delta[hidx_12];
            }
            int hc_13 = hbase + 48 + 1;
            lse2[13] = CUDART_INF_F;
            dl[13] = 0.0f;
            if (hc_13 < num_heads) {
                long long hidx_13 = (long long)token * (long long)num_heads + (long long)hc_13;
                lse2[13] = lse[hidx_13] * 1.442695f;
                dl[13] = delta[hidx_13];
            }
            int hc_14 = hbase + 56;
            lse2[14] = CUDART_INF_F;
            dl[14] = 0.0f;
            if (hc_14 < num_heads) {
                long long hidx_14 = (long long)token * (long long)num_heads + (long long)hc_14;
                lse2[14] = lse[hidx_14] * 1.442695f;
                dl[14] = delta[hidx_14];
            }
            int hc_15 = hbase + 56 + 1;
            lse2[15] = CUDART_INF_F;
            dl[15] = 0.0f;
            if (hc_15 < num_heads) {
                long long hidx_15 = (long long)token * (long long)num_heads + (long long)hc_15;
                lse2[15] = lse[hidx_15] * 1.442695f;
                dl[15] = delta[hidx_15];
            }
            #pragma unroll 1
            for (int i = 0; i < blocks; i++) {
                int n = blocks - 1 - i;
                int _stage_idx_full = (int)((unsigned int)(gc + i) % 3);
                int _parity_idx_full = (int)((unsigned int)(gc + i) / 3 % 2);
                mbarrier_wait(idx_full_addr + (_stage_idx_full) * 8, _parity_idx_full);
                alignas(8) int keyrow[4];
                keyrow[0] = tile_idx[(gc + i) % 3 * 128 + own + kbase];
                keyrow[1] = tile_idx[(gc + i) % 3 * 128 + own + kbase + 8];
                keyrow[2] = tile_idx[(gc + i) % 3 * 128 + own + kbase + 16];
                keyrow[3] = tile_idx[(gc + i) % 3 * 128 + own + kbase + 16 + 8];
                mbarrier_arrive(idx_free_addr + ((int)((unsigned int)(gc + i) % 3)) * 8);
                int _parity_s_full = (int)((unsigned int)(gc + i) % 2);
                mbarrier_wait(s_full_addr, _parity_s_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) float p[64];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&p[0])), "=r"(*reinterpret_cast<uint32_t*>(&p[1])), "=r"(*reinterpret_cast<uint32_t*>(&p[2])), "=r"(*reinterpret_cast<uint32_t*>(&p[3])), "=r"(*reinterpret_cast<uint32_t*>(&p[4])), "=r"(*reinterpret_cast<uint32_t*>(&p[5])), "=r"(*reinterpret_cast<uint32_t*>(&p[6])), "=r"(*reinterpret_cast<uint32_t*>(&p[7])), "=r"(*reinterpret_cast<uint32_t*>(&p[8])), "=r"(*reinterpret_cast<uint32_t*>(&p[9])), "=r"(*reinterpret_cast<uint32_t*>(&p[10])), "=r"(*reinterpret_cast<uint32_t*>(&p[11])), "=r"(*reinterpret_cast<uint32_t*>(&p[12])), "=r"(*reinterpret_cast<uint32_t*>(&p[13])), "=r"(*reinterpret_cast<uint32_t*>(&p[14])), "=r"(*reinterpret_cast<uint32_t*>(&p[15])), "=r"(*reinterpret_cast<uint32_t*>(&p[16])), "=r"(*reinterpret_cast<uint32_t*>(&p[17])), "=r"(*reinterpret_cast<uint32_t*>(&p[18])), "=r"(*reinterpret_cast<uint32_t*>(&p[19])), "=r"(*reinterpret_cast<uint32_t*>(&p[20])), "=r"(*reinterpret_cast<uint32_t*>(&p[21])), "=r"(*reinterpret_cast<uint32_t*>(&p[22])), "=r"(*reinterpret_cast<uint32_t*>(&p[23])), "=r"(*reinterpret_cast<uint32_t*>(&p[24])), "=r"(*reinterpret_cast<uint32_t*>(&p[25])), "=r"(*reinterpret_cast<uint32_t*>(&p[26])), "=r"(*reinterpret_cast<uint32_t*>(&p[27])), "=r"(*reinterpret_cast<uint32_t*>(&p[28])), "=r"(*reinterpret_cast<uint32_t*>(&p[29])), "=r"(*reinterpret_cast<uint32_t*>(&p[30])), "=r"(*reinterpret_cast<uint32_t*>(&p[31]))
                    : "r"(tmem_tmem + lane_base));
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[0])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[1])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[2])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[3])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[4])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[5])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[6])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[7])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[8])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[9])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[10])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[11])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[12])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[13])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[14])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[15])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[16])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[17])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[18])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[19])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[20])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[21])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[22])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[23])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[24])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[25])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[26])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[27])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[28])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[29])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[30])), "=r"(*reinterpret_cast<uint32_t*>(&(p + 32)[31]))
                    : "r"(tmem_tmem + lane_base + 1048576));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(s_empty_addr), "r"(0) : "memory");
                float _exp2_0 = approx_exp2(__fmaf_rn(p[0], scale_log2, -lse2[0]));
                p[0] = _exp2_0;
                if (keyrow[0] < 0) {
                    p[0] = 0.0f;
                }
                float _exp2_1 = approx_exp2(__fmaf_rn(p[1], scale_log2, -lse2[1]));
                p[1] = _exp2_1;
                if (keyrow[0] < 0) {
                    p[1] = 0.0f;
                }
                float _exp2_2 = approx_exp2(__fmaf_rn(p[2], scale_log2, -lse2[0]));
                p[2] = _exp2_2;
                if (keyrow[1] < 0) {
                    p[2] = 0.0f;
                }
                float _exp2_3 = approx_exp2(__fmaf_rn(p[3], scale_log2, -lse2[1]));
                p[3] = _exp2_3;
                if (keyrow[1] < 0) {
                    p[3] = 0.0f;
                }
                float _exp2_4 = approx_exp2(__fmaf_rn(p[4], scale_log2, -lse2[2]));
                p[4] = _exp2_4;
                if (keyrow[0] < 0) {
                    p[4] = 0.0f;
                }
                float _exp2_5 = approx_exp2(__fmaf_rn(p[5], scale_log2, -lse2[3]));
                p[5] = _exp2_5;
                if (keyrow[0] < 0) {
                    p[5] = 0.0f;
                }
                float _exp2_6 = approx_exp2(__fmaf_rn(p[6], scale_log2, -lse2[2]));
                p[6] = _exp2_6;
                if (keyrow[1] < 0) {
                    p[6] = 0.0f;
                }
                float _exp2_7 = approx_exp2(__fmaf_rn(p[7], scale_log2, -lse2[3]));
                p[7] = _exp2_7;
                if (keyrow[1] < 0) {
                    p[7] = 0.0f;
                }
                float _exp2_8 = approx_exp2(__fmaf_rn(p[8], scale_log2, -lse2[4]));
                p[8] = _exp2_8;
                if (keyrow[0] < 0) {
                    p[8] = 0.0f;
                }
                float _exp2_9 = approx_exp2(__fmaf_rn(p[9], scale_log2, -lse2[5]));
                p[9] = _exp2_9;
                if (keyrow[0] < 0) {
                    p[9] = 0.0f;
                }
                float _exp2_10 = approx_exp2(__fmaf_rn(p[10], scale_log2, -lse2[4]));
                p[10] = _exp2_10;
                if (keyrow[1] < 0) {
                    p[10] = 0.0f;
                }
                float _exp2_11 = approx_exp2(__fmaf_rn(p[11], scale_log2, -lse2[5]));
                p[11] = _exp2_11;
                if (keyrow[1] < 0) {
                    p[11] = 0.0f;
                }
                float _exp2_12 = approx_exp2(__fmaf_rn(p[12], scale_log2, -lse2[6]));
                p[12] = _exp2_12;
                if (keyrow[0] < 0) {
                    p[12] = 0.0f;
                }
                float _exp2_13 = approx_exp2(__fmaf_rn(p[13], scale_log2, -lse2[7]));
                p[13] = _exp2_13;
                if (keyrow[0] < 0) {
                    p[13] = 0.0f;
                }
                float _exp2_14 = approx_exp2(__fmaf_rn(p[14], scale_log2, -lse2[6]));
                p[14] = _exp2_14;
                if (keyrow[1] < 0) {
                    p[14] = 0.0f;
                }
                float _exp2_15 = approx_exp2(__fmaf_rn(p[15], scale_log2, -lse2[7]));
                p[15] = _exp2_15;
                if (keyrow[1] < 0) {
                    p[15] = 0.0f;
                }
                float _exp2_16 = approx_exp2(__fmaf_rn(p[16], scale_log2, -lse2[8]));
                p[16] = _exp2_16;
                if (keyrow[0] < 0) {
                    p[16] = 0.0f;
                }
                float _exp2_17 = approx_exp2(__fmaf_rn(p[17], scale_log2, -lse2[9]));
                p[17] = _exp2_17;
                if (keyrow[0] < 0) {
                    p[17] = 0.0f;
                }
                float _exp2_18 = approx_exp2(__fmaf_rn(p[18], scale_log2, -lse2[8]));
                p[18] = _exp2_18;
                if (keyrow[1] < 0) {
                    p[18] = 0.0f;
                }
                float _exp2_19 = approx_exp2(__fmaf_rn(p[19], scale_log2, -lse2[9]));
                p[19] = _exp2_19;
                if (keyrow[1] < 0) {
                    p[19] = 0.0f;
                }
                float _exp2_20 = approx_exp2(__fmaf_rn(p[20], scale_log2, -lse2[10]));
                p[20] = _exp2_20;
                if (keyrow[0] < 0) {
                    p[20] = 0.0f;
                }
                float _exp2_21 = approx_exp2(__fmaf_rn(p[21], scale_log2, -lse2[11]));
                p[21] = _exp2_21;
                if (keyrow[0] < 0) {
                    p[21] = 0.0f;
                }
                float _exp2_22 = approx_exp2(__fmaf_rn(p[22], scale_log2, -lse2[10]));
                p[22] = _exp2_22;
                if (keyrow[1] < 0) {
                    p[22] = 0.0f;
                }
                float _exp2_23 = approx_exp2(__fmaf_rn(p[23], scale_log2, -lse2[11]));
                p[23] = _exp2_23;
                if (keyrow[1] < 0) {
                    p[23] = 0.0f;
                }
                float _exp2_24 = approx_exp2(__fmaf_rn(p[24], scale_log2, -lse2[12]));
                p[24] = _exp2_24;
                if (keyrow[0] < 0) {
                    p[24] = 0.0f;
                }
                float _exp2_25 = approx_exp2(__fmaf_rn(p[25], scale_log2, -lse2[13]));
                p[25] = _exp2_25;
                if (keyrow[0] < 0) {
                    p[25] = 0.0f;
                }
                float _exp2_26 = approx_exp2(__fmaf_rn(p[26], scale_log2, -lse2[12]));
                p[26] = _exp2_26;
                if (keyrow[1] < 0) {
                    p[26] = 0.0f;
                }
                float _exp2_27 = approx_exp2(__fmaf_rn(p[27], scale_log2, -lse2[13]));
                p[27] = _exp2_27;
                if (keyrow[1] < 0) {
                    p[27] = 0.0f;
                }
                float _exp2_28 = approx_exp2(__fmaf_rn(p[28], scale_log2, -lse2[14]));
                p[28] = _exp2_28;
                if (keyrow[0] < 0) {
                    p[28] = 0.0f;
                }
                float _exp2_29 = approx_exp2(__fmaf_rn(p[29], scale_log2, -lse2[15]));
                p[29] = _exp2_29;
                if (keyrow[0] < 0) {
                    p[29] = 0.0f;
                }
                float _exp2_30 = approx_exp2(__fmaf_rn(p[30], scale_log2, -lse2[14]));
                p[30] = _exp2_30;
                if (keyrow[1] < 0) {
                    p[30] = 0.0f;
                }
                float _exp2_31 = approx_exp2(__fmaf_rn(p[31], scale_log2, -lse2[15]));
                p[31] = _exp2_31;
                if (keyrow[1] < 0) {
                    p[31] = 0.0f;
                }
                float _exp2_32 = approx_exp2(__fmaf_rn(p[32], scale_log2, -lse2[0]));
                p[32] = _exp2_32;
                if (keyrow[2] < 0) {
                    p[32] = 0.0f;
                }
                float _exp2_33 = approx_exp2(__fmaf_rn(p[33], scale_log2, -lse2[1]));
                p[33] = _exp2_33;
                if (keyrow[2] < 0) {
                    p[33] = 0.0f;
                }
                float _exp2_34 = approx_exp2(__fmaf_rn(p[34], scale_log2, -lse2[0]));
                p[34] = _exp2_34;
                if (keyrow[3] < 0) {
                    p[34] = 0.0f;
                }
                float _exp2_35 = approx_exp2(__fmaf_rn(p[35], scale_log2, -lse2[1]));
                p[35] = _exp2_35;
                if (keyrow[3] < 0) {
                    p[35] = 0.0f;
                }
                float _exp2_36 = approx_exp2(__fmaf_rn(p[36], scale_log2, -lse2[2]));
                p[36] = _exp2_36;
                if (keyrow[2] < 0) {
                    p[36] = 0.0f;
                }
                float _exp2_37 = approx_exp2(__fmaf_rn(p[37], scale_log2, -lse2[3]));
                p[37] = _exp2_37;
                if (keyrow[2] < 0) {
                    p[37] = 0.0f;
                }
                float _exp2_38 = approx_exp2(__fmaf_rn(p[38], scale_log2, -lse2[2]));
                p[38] = _exp2_38;
                if (keyrow[3] < 0) {
                    p[38] = 0.0f;
                }
                float _exp2_39 = approx_exp2(__fmaf_rn(p[39], scale_log2, -lse2[3]));
                p[39] = _exp2_39;
                if (keyrow[3] < 0) {
                    p[39] = 0.0f;
                }
                float _exp2_40 = approx_exp2(__fmaf_rn(p[40], scale_log2, -lse2[4]));
                p[40] = _exp2_40;
                if (keyrow[2] < 0) {
                    p[40] = 0.0f;
                }
                float _exp2_41 = approx_exp2(__fmaf_rn(p[41], scale_log2, -lse2[5]));
                p[41] = _exp2_41;
                if (keyrow[2] < 0) {
                    p[41] = 0.0f;
                }
                float _exp2_42 = approx_exp2(__fmaf_rn(p[42], scale_log2, -lse2[4]));
                p[42] = _exp2_42;
                if (keyrow[3] < 0) {
                    p[42] = 0.0f;
                }
                float _exp2_43 = approx_exp2(__fmaf_rn(p[43], scale_log2, -lse2[5]));
                p[43] = _exp2_43;
                if (keyrow[3] < 0) {
                    p[43] = 0.0f;
                }
                float _exp2_44 = approx_exp2(__fmaf_rn(p[44], scale_log2, -lse2[6]));
                p[44] = _exp2_44;
                if (keyrow[2] < 0) {
                    p[44] = 0.0f;
                }
                float _exp2_45 = approx_exp2(__fmaf_rn(p[45], scale_log2, -lse2[7]));
                p[45] = _exp2_45;
                if (keyrow[2] < 0) {
                    p[45] = 0.0f;
                }
                float _exp2_46 = approx_exp2(__fmaf_rn(p[46], scale_log2, -lse2[6]));
                p[46] = _exp2_46;
                if (keyrow[3] < 0) {
                    p[46] = 0.0f;
                }
                float _exp2_47 = approx_exp2(__fmaf_rn(p[47], scale_log2, -lse2[7]));
                p[47] = _exp2_47;
                if (keyrow[3] < 0) {
                    p[47] = 0.0f;
                }
                float _exp2_48 = approx_exp2(__fmaf_rn(p[48], scale_log2, -lse2[8]));
                p[48] = _exp2_48;
                if (keyrow[2] < 0) {
                    p[48] = 0.0f;
                }
                float _exp2_49 = approx_exp2(__fmaf_rn(p[49], scale_log2, -lse2[9]));
                p[49] = _exp2_49;
                if (keyrow[2] < 0) {
                    p[49] = 0.0f;
                }
                float _exp2_50 = approx_exp2(__fmaf_rn(p[50], scale_log2, -lse2[8]));
                p[50] = _exp2_50;
                if (keyrow[3] < 0) {
                    p[50] = 0.0f;
                }
                float _exp2_51 = approx_exp2(__fmaf_rn(p[51], scale_log2, -lse2[9]));
                p[51] = _exp2_51;
                if (keyrow[3] < 0) {
                    p[51] = 0.0f;
                }
                float _exp2_52 = approx_exp2(__fmaf_rn(p[52], scale_log2, -lse2[10]));
                p[52] = _exp2_52;
                if (keyrow[2] < 0) {
                    p[52] = 0.0f;
                }
                float _exp2_53 = approx_exp2(__fmaf_rn(p[53], scale_log2, -lse2[11]));
                p[53] = _exp2_53;
                if (keyrow[2] < 0) {
                    p[53] = 0.0f;
                }
                float _exp2_54 = approx_exp2(__fmaf_rn(p[54], scale_log2, -lse2[10]));
                p[54] = _exp2_54;
                if (keyrow[3] < 0) {
                    p[54] = 0.0f;
                }
                float _exp2_55 = approx_exp2(__fmaf_rn(p[55], scale_log2, -lse2[11]));
                p[55] = _exp2_55;
                if (keyrow[3] < 0) {
                    p[55] = 0.0f;
                }
                float _exp2_56 = approx_exp2(__fmaf_rn(p[56], scale_log2, -lse2[12]));
                p[56] = _exp2_56;
                if (keyrow[2] < 0) {
                    p[56] = 0.0f;
                }
                float _exp2_57 = approx_exp2(__fmaf_rn(p[57], scale_log2, -lse2[13]));
                p[57] = _exp2_57;
                if (keyrow[2] < 0) {
                    p[57] = 0.0f;
                }
                float _exp2_58 = approx_exp2(__fmaf_rn(p[58], scale_log2, -lse2[12]));
                p[58] = _exp2_58;
                if (keyrow[3] < 0) {
                    p[58] = 0.0f;
                }
                float _exp2_59 = approx_exp2(__fmaf_rn(p[59], scale_log2, -lse2[13]));
                p[59] = _exp2_59;
                if (keyrow[3] < 0) {
                    p[59] = 0.0f;
                }
                float _exp2_60 = approx_exp2(__fmaf_rn(p[60], scale_log2, -lse2[14]));
                p[60] = _exp2_60;
                if (keyrow[2] < 0) {
                    p[60] = 0.0f;
                }
                float _exp2_61 = approx_exp2(__fmaf_rn(p[61], scale_log2, -lse2[15]));
                p[61] = _exp2_61;
                if (keyrow[2] < 0) {
                    p[61] = 0.0f;
                }
                float _exp2_62 = approx_exp2(__fmaf_rn(p[62], scale_log2, -lse2[14]));
                p[62] = _exp2_62;
                if (keyrow[3] < 0) {
                    p[62] = 0.0f;
                }
                float _exp2_63 = approx_exp2(__fmaf_rn(p[63], scale_log2, -lse2[15]));
                p[63] = _exp2_63;
                if (keyrow[3] < 0) {
                    p[63] = 0.0f;
                }
                alignas(8) unsigned int pb0[16];
                alignas(8) unsigned int pb1[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(p[_lp*2 + 0], p[_lp*2+1 + 0]));
                    pb0[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(p[_lp*2 + 32], p[_lp*2+1 + 32]));
                    pb1[_lp] = *(uint32_t*)&_bf2;
                }
                int _parity_ds_used = (int)((unsigned int)(gc + i) % 2) ^ 1;
                mbarrier_wait(ds_used_addr, _parity_ds_used);
                if (i > 0) {
                    if (warp == 0) {
                        if (lane == 0) {
                            asm volatile("cp.async.bulk.wait_group.read 0;");
                        }
                    }
                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                }
                uint32_t _stmatrix_addr_64 = static_cast<uint32_t>(pds_addr + (unsigned int)(st_row * 128) + (unsigned int)((st_chunk0 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_64), "r"(*reinterpret_cast<const uint32_t*>(&pb0[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[2])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[3]))
                    : "memory");
                uint32_t _stmatrix_addr_65 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 16) * 128) + (unsigned int)((st_chunk0 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_65), "r"(*reinterpret_cast<const uint32_t*>(&pb0[4])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[5])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[6])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[7]))
                    : "memory");
                uint32_t _stmatrix_addr_66 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 32) * 128) + (unsigned int)((st_chunk0 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_66), "r"(*reinterpret_cast<const uint32_t*>(&pb0[8])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[9])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[10])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[11]))
                    : "memory");
                uint32_t _stmatrix_addr_67 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 48) * 128) + (unsigned int)((st_chunk0 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_67), "r"(*reinterpret_cast<const uint32_t*>(&pb0[12])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[13])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[14])), "r"(*reinterpret_cast<const uint32_t*>(&pb0[15]))
                    : "memory");
                uint32_t _stmatrix_addr_68 = static_cast<uint32_t>(pds_addr + (unsigned int)(st_row * 128) + (unsigned int)((st_chunk0 + 2 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_68), "r"(*reinterpret_cast<const uint32_t*>(&pb1[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[2])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[3]))
                    : "memory");
                uint32_t _stmatrix_addr_69 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 16) * 128) + (unsigned int)((st_chunk0 + 2 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_69), "r"(*reinterpret_cast<const uint32_t*>(&pb1[4])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[5])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[6])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[7]))
                    : "memory");
                uint32_t _stmatrix_addr_70 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 32) * 128) + (unsigned int)((st_chunk0 + 2 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_70), "r"(*reinterpret_cast<const uint32_t*>(&pb1[8])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[9])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[10])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[11]))
                    : "memory");
                uint32_t _stmatrix_addr_71 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 48) * 128) + (unsigned int)((st_chunk0 + 2 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_71), "r"(*reinterpret_cast<const uint32_t*>(&pb1[12])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[13])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[14])), "r"(*reinterpret_cast<const uint32_t*>(&pb1[15]))
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(p_full_addr), "r"(0) : "memory");
                int _parity_dp_full = (int)((unsigned int)(gc + i) % 2);
                mbarrier_wait(dp_full_addr, _parity_dp_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) unsigned int ds0[16];
                alignas(8) unsigned int ds1[16];
                alignas(8) float dp_0[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&dp_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&dp_0[31]))
                    : "r"(tmem_tmem + lane_base + 64 + 0));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                dp_0[0] = p[0] * (dp_0[0] - dl[0]) * sm_scale;
                dp_0[1] = p[1] * (dp_0[1] - dl[1]) * sm_scale;
                dp_0[2] = p[2] * (dp_0[2] - dl[0]) * sm_scale;
                dp_0[3] = p[3] * (dp_0[3] - dl[1]) * sm_scale;
                dp_0[4] = p[4] * (dp_0[4] - dl[2]) * sm_scale;
                dp_0[5] = p[5] * (dp_0[5] - dl[3]) * sm_scale;
                dp_0[6] = p[6] * (dp_0[6] - dl[2]) * sm_scale;
                dp_0[7] = p[7] * (dp_0[7] - dl[3]) * sm_scale;
                dp_0[8] = p[8] * (dp_0[8] - dl[4]) * sm_scale;
                dp_0[9] = p[9] * (dp_0[9] - dl[5]) * sm_scale;
                dp_0[10] = p[10] * (dp_0[10] - dl[4]) * sm_scale;
                dp_0[11] = p[11] * (dp_0[11] - dl[5]) * sm_scale;
                dp_0[12] = p[12] * (dp_0[12] - dl[6]) * sm_scale;
                dp_0[13] = p[13] * (dp_0[13] - dl[7]) * sm_scale;
                dp_0[14] = p[14] * (dp_0[14] - dl[6]) * sm_scale;
                dp_0[15] = p[15] * (dp_0[15] - dl[7]) * sm_scale;
                dp_0[16] = p[16] * (dp_0[16] - dl[8]) * sm_scale;
                dp_0[17] = p[17] * (dp_0[17] - dl[9]) * sm_scale;
                dp_0[18] = p[18] * (dp_0[18] - dl[8]) * sm_scale;
                dp_0[19] = p[19] * (dp_0[19] - dl[9]) * sm_scale;
                dp_0[20] = p[20] * (dp_0[20] - dl[10]) * sm_scale;
                dp_0[21] = p[21] * (dp_0[21] - dl[11]) * sm_scale;
                dp_0[22] = p[22] * (dp_0[22] - dl[10]) * sm_scale;
                dp_0[23] = p[23] * (dp_0[23] - dl[11]) * sm_scale;
                dp_0[24] = p[24] * (dp_0[24] - dl[12]) * sm_scale;
                dp_0[25] = p[25] * (dp_0[25] - dl[13]) * sm_scale;
                dp_0[26] = p[26] * (dp_0[26] - dl[12]) * sm_scale;
                dp_0[27] = p[27] * (dp_0[27] - dl[13]) * sm_scale;
                dp_0[28] = p[28] * (dp_0[28] - dl[14]) * sm_scale;
                dp_0[29] = p[29] * (dp_0[29] - dl[15]) * sm_scale;
                dp_0[30] = p[30] * (dp_0[30] - dl[14]) * sm_scale;
                dp_0[31] = p[31] * (dp_0[31] - dl[15]) * sm_scale;
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dp_0[_lp*2 + 0], dp_0[_lp*2+1 + 0]));
                    ds0[_lp] = *(uint32_t*)&_bf2;
                }
                alignas(8) float dp_1[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&dp_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[15])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[16])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[17])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[18])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[19])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[20])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[21])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[22])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[23])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[24])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[25])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[26])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[27])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[28])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[29])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[30])), "=r"(*reinterpret_cast<uint32_t*>(&dp_1[31]))
                    : "r"(tmem_tmem + lane_base + 64 + 1048576));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                dp_1[0] = p[32] * (dp_1[0] - dl[0]) * sm_scale;
                dp_1[1] = p[33] * (dp_1[1] - dl[1]) * sm_scale;
                dp_1[2] = p[34] * (dp_1[2] - dl[0]) * sm_scale;
                dp_1[3] = p[35] * (dp_1[3] - dl[1]) * sm_scale;
                dp_1[4] = p[36] * (dp_1[4] - dl[2]) * sm_scale;
                dp_1[5] = p[37] * (dp_1[5] - dl[3]) * sm_scale;
                dp_1[6] = p[38] * (dp_1[6] - dl[2]) * sm_scale;
                dp_1[7] = p[39] * (dp_1[7] - dl[3]) * sm_scale;
                dp_1[8] = p[40] * (dp_1[8] - dl[4]) * sm_scale;
                dp_1[9] = p[41] * (dp_1[9] - dl[5]) * sm_scale;
                dp_1[10] = p[42] * (dp_1[10] - dl[4]) * sm_scale;
                dp_1[11] = p[43] * (dp_1[11] - dl[5]) * sm_scale;
                dp_1[12] = p[44] * (dp_1[12] - dl[6]) * sm_scale;
                dp_1[13] = p[45] * (dp_1[13] - dl[7]) * sm_scale;
                dp_1[14] = p[46] * (dp_1[14] - dl[6]) * sm_scale;
                dp_1[15] = p[47] * (dp_1[15] - dl[7]) * sm_scale;
                dp_1[16] = p[48] * (dp_1[16] - dl[8]) * sm_scale;
                dp_1[17] = p[49] * (dp_1[17] - dl[9]) * sm_scale;
                dp_1[18] = p[50] * (dp_1[18] - dl[8]) * sm_scale;
                dp_1[19] = p[51] * (dp_1[19] - dl[9]) * sm_scale;
                dp_1[20] = p[52] * (dp_1[20] - dl[10]) * sm_scale;
                dp_1[21] = p[53] * (dp_1[21] - dl[11]) * sm_scale;
                dp_1[22] = p[54] * (dp_1[22] - dl[10]) * sm_scale;
                dp_1[23] = p[55] * (dp_1[23] - dl[11]) * sm_scale;
                dp_1[24] = p[56] * (dp_1[24] - dl[12]) * sm_scale;
                dp_1[25] = p[57] * (dp_1[25] - dl[13]) * sm_scale;
                dp_1[26] = p[58] * (dp_1[26] - dl[12]) * sm_scale;
                dp_1[27] = p[59] * (dp_1[27] - dl[13]) * sm_scale;
                dp_1[28] = p[60] * (dp_1[28] - dl[14]) * sm_scale;
                dp_1[29] = p[61] * (dp_1[29] - dl[15]) * sm_scale;
                dp_1[30] = p[62] * (dp_1[30] - dl[14]) * sm_scale;
                dp_1[31] = p[63] * (dp_1[31] - dl[15]) * sm_scale;
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dp_1[_lp*2 + 0], dp_1[_lp*2+1 + 0]));
                    ds1[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(dp_empty_addr), "r"(0) : "memory");
                int _parity_p_used = (int)((unsigned int)(gc + i) % 2);
                mbarrier_wait(p_used_addr, _parity_p_used);
                uint32_t _stmatrix_addr_72 = static_cast<uint32_t>(pds_addr + (unsigned int)(st_row * 128) + (unsigned int)((st_chunk0 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_72), "r"(*reinterpret_cast<const uint32_t*>(&ds0[0])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[1])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[2])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[3]))
                    : "memory");
                uint32_t _stmatrix_addr_73 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 16) * 128) + (unsigned int)((st_chunk0 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_73), "r"(*reinterpret_cast<const uint32_t*>(&ds0[4])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[5])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[6])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[7]))
                    : "memory");
                uint32_t _stmatrix_addr_74 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 32) * 128) + (unsigned int)((st_chunk0 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_74), "r"(*reinterpret_cast<const uint32_t*>(&ds0[8])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[9])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[10])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[11]))
                    : "memory");
                uint32_t _stmatrix_addr_75 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 48) * 128) + (unsigned int)((st_chunk0 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_75), "r"(*reinterpret_cast<const uint32_t*>(&ds0[12])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[13])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[14])), "r"(*reinterpret_cast<const uint32_t*>(&ds0[15]))
                    : "memory");
                uint32_t _stmatrix_addr_76 = static_cast<uint32_t>(pds_addr + (unsigned int)(st_row * 128) + (unsigned int)((st_chunk0 + 2 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_76), "r"(*reinterpret_cast<const uint32_t*>(&ds1[0])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[1])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[2])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[3]))
                    : "memory");
                uint32_t _stmatrix_addr_77 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 16) * 128) + (unsigned int)((st_chunk0 + 2 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_77), "r"(*reinterpret_cast<const uint32_t*>(&ds1[4])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[5])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[6])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[7]))
                    : "memory");
                uint32_t _stmatrix_addr_78 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 32) * 128) + (unsigned int)((st_chunk0 + 2 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_78), "r"(*reinterpret_cast<const uint32_t*>(&ds1[8])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[9])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[10])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[11]))
                    : "memory");
                uint32_t _stmatrix_addr_79 = static_cast<uint32_t>(pds_addr + (unsigned int)((st_row + 48) * 128) + (unsigned int)((st_chunk0 + 2 ^ r8) * 16));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_79), "r"(*reinterpret_cast<const uint32_t*>(&ds1[12])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[13])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[14])), "r"(*reinterpret_cast<const uint32_t*>(&ds1[15]))
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(ds_full_addr), "r"(0) : "memory");
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (warp == 0) {
                    if (lane == 0) {
                        tma_store_3d((&ds_out), n * 128 + rank * 64, 0, token, pds_addr);
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                }
            }
            gc += blocks;
            int _parity_ds_used_1 = (int)((unsigned int)gc % 2) ^ 1;
            mbarrier_wait(ds_used_addr, _parity_ds_used_1);
            if (warp == 0) {
                if (lane == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
            }
        }
    }
    // ---- Role: drain ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 120;");
        { // drain_main
            int wq = warp - 4;
            int lane_0_1 = lane;
            int lane_base_1 = (tid & 96) << 16;
            mbarrier_wait(blocks_ready_addr, 0);
            int blocks_1 = blocks_word[0];
            int gc_1 = 0;
            int dcol = 128 * cta_rank + 32 * wq + lane_0_1;
            alignas(8) int n_row[4];
            alignas(8) int n_el[4];
            alignas(8) int row[4];
            alignas(8) int roff[4];
            alignas(8) float scale[4];
            alignas(8) unsigned int vmask[4];
            alignas(8) unsigned int thr[4];
            alignas(8) unsigned int thr_w[4];
            alignas(8) unsigned int mx[4];
            if (blocks_1 > 0) {
                int _stage_idx_full_1 = (int)((unsigned int)(gc_1 + 0) % 3);
                int _parity_idx_full_1 = (int)((unsigned int)(gc_1 + 0) / 3 % 2);
                mbarrier_wait(idx_full_addr + (_stage_idx_full_1) * 8, _parity_idx_full_1);
                n_row[0] = tile_idx[(gc_1 + 0) % 3 * 128 + lane_0_1];
                n_row[1] = tile_idx[(gc_1 + 0) % 3 * 128 + 32 + lane_0_1];
                n_row[2] = tile_idx[(gc_1 + 0) % 3 * 128 + 64 + lane_0_1];
                n_row[3] = tile_idx[(gc_1 + 0) % 3 * 128 + 96 + lane_0_1];
                mbarrier_arrive(idx_free_addr + ((int)((unsigned int)(gc_1 + 0) % 3)) * 8);
                int w_el_0 = 0;
                if (n_row[0] >= 0) {
                    w_el_0 = e_lat[(long long)n_row[0]];
                }
                n_el[0] = w_el_0;
                int w_el_1 = 0;
                if (n_row[1] >= 0) {
                    w_el_1 = e_lat[(long long)n_row[1]];
                }
                n_el[1] = w_el_1;
                int w_el_2 = 0;
                if (n_row[2] >= 0) {
                    w_el_2 = e_lat[(long long)n_row[2]];
                }
                n_el[2] = w_el_2;
                int w_el_3 = 0;
                if (n_row[3] >= 0) {
                    w_el_3 = e_lat[(long long)n_row[3]];
                }
                n_el[3] = w_el_3;
            }
            #pragma unroll 1
            for (int i_1 = 0; i_1 < blocks_1; i_1++) {
                row[0] = n_row[0];
                int el_0 = n_el[0] << 16 >> 16;
                float sc_0 = 0.0f;
                int ro_0 = 0;
                if (row[0] >= 0) {
                    sc_0 = __uint_as_float((unsigned int)(127 - el_0) << 23);
                    ro_0 = row[0] * dkv_stride;
                }
                unsigned int _warp_vote_0 = __ballot_sync(0xFFFFFFFF, row[0] >= 0);
                vmask[0] = _warp_vote_0;
                int _find_first_set_1 = __ffs((int)vmask[0]);
                int first_0 = _find_first_set_1 - 1 & 31;
                int ro_v_0 = __shfl_sync(0xFFFFFFFF, ro_0, first_0);
                if (row[0] < 0) {
                    ro_0 = ro_v_0;
                }
                roff[0] = ro_0;
                scale[0] = sc_0;
                thr[0] = (unsigned int)(127 + (n_el[0] >> 16)) << 23;
                unsigned int thr_l_0 = 4294967295u;
                if (row[0] >= 0) {
                    thr_l_0 = thr[0];
                }
                unsigned int _warp_redux_2;
                asm volatile("redux.sync.min.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_2) : "r"(thr_l_0));
                thr_w[0] = _warp_redux_2;
                mx[0] = 0;
                row[1] = n_row[1];
                int el_1 = n_el[1] << 16 >> 16;
                float sc_1 = 0.0f;
                int ro_1 = 0;
                if (row[1] >= 0) {
                    sc_1 = __uint_as_float((unsigned int)(127 - el_1) << 23);
                    ro_1 = row[1] * dkv_stride;
                }
                unsigned int _warp_vote_3 = __ballot_sync(0xFFFFFFFF, row[1] >= 0);
                vmask[1] = _warp_vote_3;
                int _find_first_set_4 = __ffs((int)vmask[1]);
                int first_1 = _find_first_set_4 - 1 & 31;
                int ro_v_1 = __shfl_sync(0xFFFFFFFF, ro_1, first_1);
                if (row[1] < 0) {
                    ro_1 = ro_v_1;
                }
                roff[1] = ro_1;
                scale[1] = sc_1;
                thr[1] = (unsigned int)(127 + (n_el[1] >> 16)) << 23;
                unsigned int thr_l_1 = 4294967295u;
                if (row[1] >= 0) {
                    thr_l_1 = thr[1];
                }
                unsigned int _warp_redux_5;
                asm volatile("redux.sync.min.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_5) : "r"(thr_l_1));
                thr_w[1] = _warp_redux_5;
                mx[1] = 0;
                row[2] = n_row[2];
                int el_2 = n_el[2] << 16 >> 16;
                float sc_2 = 0.0f;
                int ro_2 = 0;
                if (row[2] >= 0) {
                    sc_2 = __uint_as_float((unsigned int)(127 - el_2) << 23);
                    ro_2 = row[2] * dkv_stride;
                }
                unsigned int _warp_vote_6 = __ballot_sync(0xFFFFFFFF, row[2] >= 0);
                vmask[2] = _warp_vote_6;
                int _find_first_set_7 = __ffs((int)vmask[2]);
                int first_2 = _find_first_set_7 - 1 & 31;
                int ro_v_2 = __shfl_sync(0xFFFFFFFF, ro_2, first_2);
                if (row[2] < 0) {
                    ro_2 = ro_v_2;
                }
                roff[2] = ro_2;
                scale[2] = sc_2;
                thr[2] = (unsigned int)(127 + (n_el[2] >> 16)) << 23;
                unsigned int thr_l_2 = 4294967295u;
                if (row[2] >= 0) {
                    thr_l_2 = thr[2];
                }
                unsigned int _warp_redux_8;
                asm volatile("redux.sync.min.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_8) : "r"(thr_l_2));
                thr_w[2] = _warp_redux_8;
                mx[2] = 0;
                row[3] = n_row[3];
                int el_3 = n_el[3] << 16 >> 16;
                float sc_3 = 0.0f;
                int ro_3 = 0;
                if (row[3] >= 0) {
                    sc_3 = __uint_as_float((unsigned int)(127 - el_3) << 23);
                    ro_3 = row[3] * dkv_stride;
                }
                unsigned int _warp_vote_9 = __ballot_sync(0xFFFFFFFF, row[3] >= 0);
                vmask[3] = _warp_vote_9;
                int _find_first_set_10 = __ffs((int)vmask[3]);
                int first_3 = _find_first_set_10 - 1 & 31;
                int ro_v_3 = __shfl_sync(0xFFFFFFFF, ro_3, first_3);
                if (row[3] < 0) {
                    ro_3 = ro_v_3;
                }
                roff[3] = ro_3;
                scale[3] = sc_3;
                thr[3] = (unsigned int)(127 + (n_el[3] >> 16)) << 23;
                unsigned int thr_l_3 = 4294967295u;
                if (row[3] >= 0) {
                    thr_l_3 = thr[3];
                }
                unsigned int _warp_redux_11;
                asm volatile("redux.sync.min.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_11) : "r"(thr_l_3));
                thr_w[3] = _warp_redux_11;
                mx[3] = 0;
                if (i_1 + 1 < blocks_1) {
                    int _stage_idx_full_2 = (int)((unsigned int)(gc_1 + i_1 + 1) % 3);
                    int _parity_idx_full_2 = (int)((unsigned int)(gc_1 + i_1 + 1) / 3 % 2);
                    mbarrier_wait(idx_full_addr + (_stage_idx_full_2) * 8, _parity_idx_full_2);
                    n_row[0] = tile_idx[(gc_1 + i_1 + 1) % 3 * 128 + lane_0_1];
                    n_row[1] = tile_idx[(gc_1 + i_1 + 1) % 3 * 128 + 32 + lane_0_1];
                    n_row[2] = tile_idx[(gc_1 + i_1 + 1) % 3 * 128 + 64 + lane_0_1];
                    n_row[3] = tile_idx[(gc_1 + i_1 + 1) % 3 * 128 + 96 + lane_0_1];
                    mbarrier_arrive(idx_free_addr + ((int)((unsigned int)(gc_1 + i_1 + 1) % 3)) * 8);
                    int w_el_4 = 0;
                    if (n_row[0] >= 0) {
                        w_el_4 = e_lat[(long long)n_row[0]];
                    }
                    n_el[0] = w_el_4;
                    int w_el_5 = 0;
                    if (n_row[1] >= 0) {
                        w_el_5 = e_lat[(long long)n_row[1]];
                    }
                    n_el[1] = w_el_5;
                    int w_el_6 = 0;
                    if (n_row[2] >= 0) {
                        w_el_6 = e_lat[(long long)n_row[2]];
                    }
                    n_el[2] = w_el_6;
                    int w_el_7 = 0;
                    if (n_row[3] >= 0) {
                        w_el_7 = e_lat[(long long)n_row[3]];
                    }
                    n_el[3] = w_el_7;
                }
                int _stage_dkv_full = (int)((unsigned int)(2 * (gc_1 + i_1)) % 2);
                int _parity_dkv_full = (int)((unsigned int)(2 * (gc_1 + i_1)) / 2 % 2);
                mbarrier_wait(dkv_full_addr + (_stage_dkv_full) * 8, _parity_dkv_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) float a_0[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(a_0[0]), "=f"(a_0[1]), "=f"(a_0[2]), "=f"(a_0[3]), "=f"(a_0[4]), "=f"(a_0[5]), "=f"(a_0[6]), "=f"(a_0[7]), "=f"(a_0[8]), "=f"(a_0[9]), "=f"(a_0[10]), "=f"(a_0[11]), "=f"(a_0[12]), "=f"(a_0[13]), "=f"(a_0[14]), "=f"(a_0[15]), "=f"(a_0[16]), "=f"(a_0[17]), "=f"(a_0[18]), "=f"(a_0[19]), "=f"(a_0[20]), "=f"(a_0[21]), "=f"(a_0[22]), "=f"(a_0[23]), "=f"(a_0[24]), "=f"(a_0[25]), "=f"(a_0[26]), "=f"(a_0[27]), "=f"(a_0[28]), "=f"(a_0[29]), "=f"(a_0[30]), "=f"(a_0[31])
                    : "r"(tmem_tmem + lane_base_1 + 128));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (vmask[0] != 0) {
                    float lm_0 = 0.0f;
                    int rj_0 = __shfl_sync(0xFFFFFFFF, roff[0], 0);
                    float sj_0 = __shfl_sync(0xFFFFFFFF, scale[0], 0);
                    float y_0 = a_0[0] * sj_0;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_0 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_0))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_12;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_12) : "f"(y_0));
                    a_0[0] = _abs_12;
                    float _max_13;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_13) : "f"(lm_0), "f"(a_0[0]));
                    lm_0 = _max_13;
                    int rj_1 = __shfl_sync(0xFFFFFFFF, roff[0], 1);
                    float sj_1 = __shfl_sync(0xFFFFFFFF, scale[0], 1);
                    float y_1 = a_0[1] * sj_1;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_1 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_1))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_14;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_14) : "f"(y_1));
                    a_0[1] = _abs_14;
                    float _max_15;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_15) : "f"(lm_0), "f"(a_0[1]));
                    lm_0 = _max_15;
                    int rj_2 = __shfl_sync(0xFFFFFFFF, roff[0], 2);
                    float sj_2 = __shfl_sync(0xFFFFFFFF, scale[0], 2);
                    float y_2 = a_0[2] * sj_2;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_2 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_2))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_16;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_16) : "f"(y_2));
                    a_0[2] = _abs_16;
                    float _max_17;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_17) : "f"(lm_0), "f"(a_0[2]));
                    lm_0 = _max_17;
                    int rj_3 = __shfl_sync(0xFFFFFFFF, roff[0], 3);
                    float sj_3 = __shfl_sync(0xFFFFFFFF, scale[0], 3);
                    float y_3 = a_0[3] * sj_3;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_3 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_3))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_18;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_18) : "f"(y_3));
                    a_0[3] = _abs_18;
                    float _max_19;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_19) : "f"(lm_0), "f"(a_0[3]));
                    lm_0 = _max_19;
                    int rj_4 = __shfl_sync(0xFFFFFFFF, roff[0], 4);
                    float sj_4 = __shfl_sync(0xFFFFFFFF, scale[0], 4);
                    float y_4 = a_0[4] * sj_4;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_4 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_4))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_20;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_20) : "f"(y_4));
                    a_0[4] = _abs_20;
                    float _max_21;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_21) : "f"(lm_0), "f"(a_0[4]));
                    lm_0 = _max_21;
                    int rj_5 = __shfl_sync(0xFFFFFFFF, roff[0], 5);
                    float sj_5 = __shfl_sync(0xFFFFFFFF, scale[0], 5);
                    float y_5 = a_0[5] * sj_5;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_5 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_5))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_22;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_22) : "f"(y_5));
                    a_0[5] = _abs_22;
                    float _max_23;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_23) : "f"(lm_0), "f"(a_0[5]));
                    lm_0 = _max_23;
                    int rj_6 = __shfl_sync(0xFFFFFFFF, roff[0], 6);
                    float sj_6 = __shfl_sync(0xFFFFFFFF, scale[0], 6);
                    float y_6 = a_0[6] * sj_6;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_6 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_6))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_24;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_24) : "f"(y_6));
                    a_0[6] = _abs_24;
                    float _max_25;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_25) : "f"(lm_0), "f"(a_0[6]));
                    lm_0 = _max_25;
                    int rj_7 = __shfl_sync(0xFFFFFFFF, roff[0], 7);
                    float sj_7 = __shfl_sync(0xFFFFFFFF, scale[0], 7);
                    float y_7 = a_0[7] * sj_7;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_7 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_7))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_26;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_26) : "f"(y_7));
                    a_0[7] = _abs_26;
                    float _max_27;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_27) : "f"(lm_0), "f"(a_0[7]));
                    lm_0 = _max_27;
                    int rj_8 = __shfl_sync(0xFFFFFFFF, roff[0], 8);
                    float sj_8 = __shfl_sync(0xFFFFFFFF, scale[0], 8);
                    float y_8 = a_0[8] * sj_8;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_8 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_8))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_28;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_28) : "f"(y_8));
                    a_0[8] = _abs_28;
                    float _max_29;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_29) : "f"(lm_0), "f"(a_0[8]));
                    lm_0 = _max_29;
                    int rj_9 = __shfl_sync(0xFFFFFFFF, roff[0], 9);
                    float sj_9 = __shfl_sync(0xFFFFFFFF, scale[0], 9);
                    float y_9 = a_0[9] * sj_9;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_9 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_9))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_30;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_30) : "f"(y_9));
                    a_0[9] = _abs_30;
                    float _max_31;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_31) : "f"(lm_0), "f"(a_0[9]));
                    lm_0 = _max_31;
                    int rj_10 = __shfl_sync(0xFFFFFFFF, roff[0], 10);
                    float sj_10 = __shfl_sync(0xFFFFFFFF, scale[0], 10);
                    float y_10 = a_0[10] * sj_10;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_10 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_10))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_32;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_32) : "f"(y_10));
                    a_0[10] = _abs_32;
                    float _max_33;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_33) : "f"(lm_0), "f"(a_0[10]));
                    lm_0 = _max_33;
                    int rj_11 = __shfl_sync(0xFFFFFFFF, roff[0], 11);
                    float sj_11 = __shfl_sync(0xFFFFFFFF, scale[0], 11);
                    float y_11 = a_0[11] * sj_11;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_11 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_11))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_34;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_34) : "f"(y_11));
                    a_0[11] = _abs_34;
                    float _max_35;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_35) : "f"(lm_0), "f"(a_0[11]));
                    lm_0 = _max_35;
                    int rj_12 = __shfl_sync(0xFFFFFFFF, roff[0], 12);
                    float sj_12 = __shfl_sync(0xFFFFFFFF, scale[0], 12);
                    float y_12 = a_0[12] * sj_12;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_12 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_12))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_36;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_36) : "f"(y_12));
                    a_0[12] = _abs_36;
                    float _max_37;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_37) : "f"(lm_0), "f"(a_0[12]));
                    lm_0 = _max_37;
                    int rj_13 = __shfl_sync(0xFFFFFFFF, roff[0], 13);
                    float sj_13 = __shfl_sync(0xFFFFFFFF, scale[0], 13);
                    float y_13 = a_0[13] * sj_13;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_13 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_13))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_38;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_38) : "f"(y_13));
                    a_0[13] = _abs_38;
                    float _max_39;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_39) : "f"(lm_0), "f"(a_0[13]));
                    lm_0 = _max_39;
                    int rj_14 = __shfl_sync(0xFFFFFFFF, roff[0], 14);
                    float sj_14 = __shfl_sync(0xFFFFFFFF, scale[0], 14);
                    float y_14 = a_0[14] * sj_14;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_14 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_14))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_40;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_40) : "f"(y_14));
                    a_0[14] = _abs_40;
                    float _max_41;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_41) : "f"(lm_0), "f"(a_0[14]));
                    lm_0 = _max_41;
                    int rj_15 = __shfl_sync(0xFFFFFFFF, roff[0], 15);
                    float sj_15 = __shfl_sync(0xFFFFFFFF, scale[0], 15);
                    float y_15 = a_0[15] * sj_15;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_15 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_15))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_42;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_42) : "f"(y_15));
                    a_0[15] = _abs_42;
                    float _max_43;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_43) : "f"(lm_0), "f"(a_0[15]));
                    lm_0 = _max_43;
                    int rj_16 = __shfl_sync(0xFFFFFFFF, roff[0], 16);
                    float sj_16 = __shfl_sync(0xFFFFFFFF, scale[0], 16);
                    float y_16 = a_0[16] * sj_16;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_16 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_16))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_44;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_44) : "f"(y_16));
                    a_0[16] = _abs_44;
                    float _max_45;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_45) : "f"(lm_0), "f"(a_0[16]));
                    lm_0 = _max_45;
                    int rj_17 = __shfl_sync(0xFFFFFFFF, roff[0], 17);
                    float sj_17 = __shfl_sync(0xFFFFFFFF, scale[0], 17);
                    float y_17 = a_0[17] * sj_17;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_17 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_17))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_46;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_46) : "f"(y_17));
                    a_0[17] = _abs_46;
                    float _max_47;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_47) : "f"(lm_0), "f"(a_0[17]));
                    lm_0 = _max_47;
                    int rj_18 = __shfl_sync(0xFFFFFFFF, roff[0], 18);
                    float sj_18 = __shfl_sync(0xFFFFFFFF, scale[0], 18);
                    float y_18 = a_0[18] * sj_18;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_18 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_18))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_48;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_48) : "f"(y_18));
                    a_0[18] = _abs_48;
                    float _max_49;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_49) : "f"(lm_0), "f"(a_0[18]));
                    lm_0 = _max_49;
                    int rj_19 = __shfl_sync(0xFFFFFFFF, roff[0], 19);
                    float sj_19 = __shfl_sync(0xFFFFFFFF, scale[0], 19);
                    float y_19 = a_0[19] * sj_19;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_19 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_19))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_50;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_50) : "f"(y_19));
                    a_0[19] = _abs_50;
                    float _max_51;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_51) : "f"(lm_0), "f"(a_0[19]));
                    lm_0 = _max_51;
                    int rj_20 = __shfl_sync(0xFFFFFFFF, roff[0], 20);
                    float sj_20 = __shfl_sync(0xFFFFFFFF, scale[0], 20);
                    float y_20 = a_0[20] * sj_20;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_20 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_20))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_52;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_52) : "f"(y_20));
                    a_0[20] = _abs_52;
                    float _max_53;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_53) : "f"(lm_0), "f"(a_0[20]));
                    lm_0 = _max_53;
                    int rj_21 = __shfl_sync(0xFFFFFFFF, roff[0], 21);
                    float sj_21 = __shfl_sync(0xFFFFFFFF, scale[0], 21);
                    float y_21 = a_0[21] * sj_21;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_21 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_21))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_54;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_54) : "f"(y_21));
                    a_0[21] = _abs_54;
                    float _max_55;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_55) : "f"(lm_0), "f"(a_0[21]));
                    lm_0 = _max_55;
                    int rj_22 = __shfl_sync(0xFFFFFFFF, roff[0], 22);
                    float sj_22 = __shfl_sync(0xFFFFFFFF, scale[0], 22);
                    float y_22 = a_0[22] * sj_22;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_22 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_22))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_56;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_56) : "f"(y_22));
                    a_0[22] = _abs_56;
                    float _max_57;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_57) : "f"(lm_0), "f"(a_0[22]));
                    lm_0 = _max_57;
                    int rj_23 = __shfl_sync(0xFFFFFFFF, roff[0], 23);
                    float sj_23 = __shfl_sync(0xFFFFFFFF, scale[0], 23);
                    float y_23 = a_0[23] * sj_23;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_23 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_23))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_58;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_58) : "f"(y_23));
                    a_0[23] = _abs_58;
                    float _max_59;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_59) : "f"(lm_0), "f"(a_0[23]));
                    lm_0 = _max_59;
                    int rj_24 = __shfl_sync(0xFFFFFFFF, roff[0], 24);
                    float sj_24 = __shfl_sync(0xFFFFFFFF, scale[0], 24);
                    float y_24 = a_0[24] * sj_24;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_24 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_24))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_60;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_60) : "f"(y_24));
                    a_0[24] = _abs_60;
                    float _max_61;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_61) : "f"(lm_0), "f"(a_0[24]));
                    lm_0 = _max_61;
                    int rj_25 = __shfl_sync(0xFFFFFFFF, roff[0], 25);
                    float sj_25 = __shfl_sync(0xFFFFFFFF, scale[0], 25);
                    float y_25 = a_0[25] * sj_25;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_25 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_25))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_62;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_62) : "f"(y_25));
                    a_0[25] = _abs_62;
                    float _max_63;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_63) : "f"(lm_0), "f"(a_0[25]));
                    lm_0 = _max_63;
                    int rj_26 = __shfl_sync(0xFFFFFFFF, roff[0], 26);
                    float sj_26 = __shfl_sync(0xFFFFFFFF, scale[0], 26);
                    float y_26 = a_0[26] * sj_26;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_26 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_26))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_64;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_64) : "f"(y_26));
                    a_0[26] = _abs_64;
                    float _max_65;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_65) : "f"(lm_0), "f"(a_0[26]));
                    lm_0 = _max_65;
                    int rj_27 = __shfl_sync(0xFFFFFFFF, roff[0], 27);
                    float sj_27 = __shfl_sync(0xFFFFFFFF, scale[0], 27);
                    float y_27 = a_0[27] * sj_27;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_27 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_27))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_66;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_66) : "f"(y_27));
                    a_0[27] = _abs_66;
                    float _max_67;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_67) : "f"(lm_0), "f"(a_0[27]));
                    lm_0 = _max_67;
                    int rj_28 = __shfl_sync(0xFFFFFFFF, roff[0], 28);
                    float sj_28 = __shfl_sync(0xFFFFFFFF, scale[0], 28);
                    float y_28 = a_0[28] * sj_28;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_28 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_28))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_68;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_68) : "f"(y_28));
                    a_0[28] = _abs_68;
                    float _max_69;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_69) : "f"(lm_0), "f"(a_0[28]));
                    lm_0 = _max_69;
                    int rj_29 = __shfl_sync(0xFFFFFFFF, roff[0], 29);
                    float sj_29 = __shfl_sync(0xFFFFFFFF, scale[0], 29);
                    float y_29 = a_0[29] * sj_29;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_29 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_29))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_70;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_70) : "f"(y_29));
                    a_0[29] = _abs_70;
                    float _max_71;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_71) : "f"(lm_0), "f"(a_0[29]));
                    lm_0 = _max_71;
                    int rj_30 = __shfl_sync(0xFFFFFFFF, roff[0], 30);
                    float sj_30 = __shfl_sync(0xFFFFFFFF, scale[0], 30);
                    float y_30 = a_0[30] * sj_30;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_30 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_30))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_72;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_72) : "f"(y_30));
                    a_0[30] = _abs_72;
                    float _max_73;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_73) : "f"(lm_0), "f"(a_0[30]));
                    lm_0 = _max_73;
                    int rj_31 = __shfl_sync(0xFFFFFFFF, roff[0], 31);
                    float sj_31 = __shfl_sync(0xFFFFFFFF, scale[0], 31);
                    float y_31 = a_0[31] * sj_31;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_31 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_31))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_74;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_74) : "f"(y_31));
                    a_0[31] = _abs_74;
                    float _max_75;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_75) : "f"(lm_0), "f"(a_0[31]));
                    lm_0 = _max_75;
                    unsigned int _warp_redux_76;
                    asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_76) : "r"(__as_u32(lm_0)));
                    if (_warp_redux_76 >= thr_w[0]) {
                        unsigned int m_j_0;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_0) : "r"(__as_u32(a_0[0])));
                        if (lane_0_1 == 0) {
                            unsigned int _max_77 = ((mx[0]) > (m_j_0) ? (mx[0]) : (m_j_0));
                            mx[0] = _max_77;
                        }
                        unsigned int m_j_1;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_1) : "r"(__as_u32(a_0[1])));
                        if (lane_0_1 == 1) {
                            unsigned int _max_78 = ((mx[0]) > (m_j_1) ? (mx[0]) : (m_j_1));
                            mx[0] = _max_78;
                        }
                        unsigned int m_j_2;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_2) : "r"(__as_u32(a_0[2])));
                        if (lane_0_1 == 2) {
                            unsigned int _max_79 = ((mx[0]) > (m_j_2) ? (mx[0]) : (m_j_2));
                            mx[0] = _max_79;
                        }
                        unsigned int m_j_3;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_3) : "r"(__as_u32(a_0[3])));
                        if (lane_0_1 == 3) {
                            unsigned int _max_80 = ((mx[0]) > (m_j_3) ? (mx[0]) : (m_j_3));
                            mx[0] = _max_80;
                        }
                        unsigned int m_j_4;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_4) : "r"(__as_u32(a_0[4])));
                        if (lane_0_1 == 4) {
                            unsigned int _max_81 = ((mx[0]) > (m_j_4) ? (mx[0]) : (m_j_4));
                            mx[0] = _max_81;
                        }
                        unsigned int m_j_5;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_5) : "r"(__as_u32(a_0[5])));
                        if (lane_0_1 == 5) {
                            unsigned int _max_82 = ((mx[0]) > (m_j_5) ? (mx[0]) : (m_j_5));
                            mx[0] = _max_82;
                        }
                        unsigned int m_j_6;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_6) : "r"(__as_u32(a_0[6])));
                        if (lane_0_1 == 6) {
                            unsigned int _max_83 = ((mx[0]) > (m_j_6) ? (mx[0]) : (m_j_6));
                            mx[0] = _max_83;
                        }
                        unsigned int m_j_7;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_7) : "r"(__as_u32(a_0[7])));
                        if (lane_0_1 == 7) {
                            unsigned int _max_84 = ((mx[0]) > (m_j_7) ? (mx[0]) : (m_j_7));
                            mx[0] = _max_84;
                        }
                        unsigned int m_j_8;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_8) : "r"(__as_u32(a_0[8])));
                        if (lane_0_1 == 8) {
                            unsigned int _max_85 = ((mx[0]) > (m_j_8) ? (mx[0]) : (m_j_8));
                            mx[0] = _max_85;
                        }
                        unsigned int m_j_9;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_9) : "r"(__as_u32(a_0[9])));
                        if (lane_0_1 == 9) {
                            unsigned int _max_86 = ((mx[0]) > (m_j_9) ? (mx[0]) : (m_j_9));
                            mx[0] = _max_86;
                        }
                        unsigned int m_j_10;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_10) : "r"(__as_u32(a_0[10])));
                        if (lane_0_1 == 10) {
                            unsigned int _max_87 = ((mx[0]) > (m_j_10) ? (mx[0]) : (m_j_10));
                            mx[0] = _max_87;
                        }
                        unsigned int m_j_11;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_11) : "r"(__as_u32(a_0[11])));
                        if (lane_0_1 == 11) {
                            unsigned int _max_88 = ((mx[0]) > (m_j_11) ? (mx[0]) : (m_j_11));
                            mx[0] = _max_88;
                        }
                        unsigned int m_j_12;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_12) : "r"(__as_u32(a_0[12])));
                        if (lane_0_1 == 12) {
                            unsigned int _max_89 = ((mx[0]) > (m_j_12) ? (mx[0]) : (m_j_12));
                            mx[0] = _max_89;
                        }
                        unsigned int m_j_13;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_13) : "r"(__as_u32(a_0[13])));
                        if (lane_0_1 == 13) {
                            unsigned int _max_90 = ((mx[0]) > (m_j_13) ? (mx[0]) : (m_j_13));
                            mx[0] = _max_90;
                        }
                        unsigned int m_j_14;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_14) : "r"(__as_u32(a_0[14])));
                        if (lane_0_1 == 14) {
                            unsigned int _max_91 = ((mx[0]) > (m_j_14) ? (mx[0]) : (m_j_14));
                            mx[0] = _max_91;
                        }
                        unsigned int m_j_15;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_15) : "r"(__as_u32(a_0[15])));
                        if (lane_0_1 == 15) {
                            unsigned int _max_92 = ((mx[0]) > (m_j_15) ? (mx[0]) : (m_j_15));
                            mx[0] = _max_92;
                        }
                        unsigned int m_j_16;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_16) : "r"(__as_u32(a_0[16])));
                        if (lane_0_1 == 16) {
                            unsigned int _max_93 = ((mx[0]) > (m_j_16) ? (mx[0]) : (m_j_16));
                            mx[0] = _max_93;
                        }
                        unsigned int m_j_17;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_17) : "r"(__as_u32(a_0[17])));
                        if (lane_0_1 == 17) {
                            unsigned int _max_94 = ((mx[0]) > (m_j_17) ? (mx[0]) : (m_j_17));
                            mx[0] = _max_94;
                        }
                        unsigned int m_j_18;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_18) : "r"(__as_u32(a_0[18])));
                        if (lane_0_1 == 18) {
                            unsigned int _max_95 = ((mx[0]) > (m_j_18) ? (mx[0]) : (m_j_18));
                            mx[0] = _max_95;
                        }
                        unsigned int m_j_19;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_19) : "r"(__as_u32(a_0[19])));
                        if (lane_0_1 == 19) {
                            unsigned int _max_96 = ((mx[0]) > (m_j_19) ? (mx[0]) : (m_j_19));
                            mx[0] = _max_96;
                        }
                        unsigned int m_j_20;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_20) : "r"(__as_u32(a_0[20])));
                        if (lane_0_1 == 20) {
                            unsigned int _max_97 = ((mx[0]) > (m_j_20) ? (mx[0]) : (m_j_20));
                            mx[0] = _max_97;
                        }
                        unsigned int m_j_21;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_21) : "r"(__as_u32(a_0[21])));
                        if (lane_0_1 == 21) {
                            unsigned int _max_98 = ((mx[0]) > (m_j_21) ? (mx[0]) : (m_j_21));
                            mx[0] = _max_98;
                        }
                        unsigned int m_j_22;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_22) : "r"(__as_u32(a_0[22])));
                        if (lane_0_1 == 22) {
                            unsigned int _max_99 = ((mx[0]) > (m_j_22) ? (mx[0]) : (m_j_22));
                            mx[0] = _max_99;
                        }
                        unsigned int m_j_23;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_23) : "r"(__as_u32(a_0[23])));
                        if (lane_0_1 == 23) {
                            unsigned int _max_100 = ((mx[0]) > (m_j_23) ? (mx[0]) : (m_j_23));
                            mx[0] = _max_100;
                        }
                        unsigned int m_j_24;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_24) : "r"(__as_u32(a_0[24])));
                        if (lane_0_1 == 24) {
                            unsigned int _max_101 = ((mx[0]) > (m_j_24) ? (mx[0]) : (m_j_24));
                            mx[0] = _max_101;
                        }
                        unsigned int m_j_25;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_25) : "r"(__as_u32(a_0[25])));
                        if (lane_0_1 == 25) {
                            unsigned int _max_102 = ((mx[0]) > (m_j_25) ? (mx[0]) : (m_j_25));
                            mx[0] = _max_102;
                        }
                        unsigned int m_j_26;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_26) : "r"(__as_u32(a_0[26])));
                        if (lane_0_1 == 26) {
                            unsigned int _max_103 = ((mx[0]) > (m_j_26) ? (mx[0]) : (m_j_26));
                            mx[0] = _max_103;
                        }
                        unsigned int m_j_27;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_27) : "r"(__as_u32(a_0[27])));
                        if (lane_0_1 == 27) {
                            unsigned int _max_104 = ((mx[0]) > (m_j_27) ? (mx[0]) : (m_j_27));
                            mx[0] = _max_104;
                        }
                        unsigned int m_j_28;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_28) : "r"(__as_u32(a_0[28])));
                        if (lane_0_1 == 28) {
                            unsigned int _max_105 = ((mx[0]) > (m_j_28) ? (mx[0]) : (m_j_28));
                            mx[0] = _max_105;
                        }
                        unsigned int m_j_29;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_29) : "r"(__as_u32(a_0[29])));
                        if (lane_0_1 == 29) {
                            unsigned int _max_106 = ((mx[0]) > (m_j_29) ? (mx[0]) : (m_j_29));
                            mx[0] = _max_106;
                        }
                        unsigned int m_j_30;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_30) : "r"(__as_u32(a_0[30])));
                        if (lane_0_1 == 30) {
                            unsigned int _max_107 = ((mx[0]) > (m_j_30) ? (mx[0]) : (m_j_30));
                            mx[0] = _max_107;
                        }
                        unsigned int m_j_31;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_31) : "r"(__as_u32(a_0[31])));
                        if (lane_0_1 == 31) {
                            unsigned int _max_108 = ((mx[0]) > (m_j_31) ? (mx[0]) : (m_j_31));
                            mx[0] = _max_108;
                        }
                    }
                }
                alignas(8) float a_1[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(a_1[0]), "=f"(a_1[1]), "=f"(a_1[2]), "=f"(a_1[3]), "=f"(a_1[4]), "=f"(a_1[5]), "=f"(a_1[6]), "=f"(a_1[7]), "=f"(a_1[8]), "=f"(a_1[9]), "=f"(a_1[10]), "=f"(a_1[11]), "=f"(a_1[12]), "=f"(a_1[13]), "=f"(a_1[14]), "=f"(a_1[15]), "=f"(a_1[16]), "=f"(a_1[17]), "=f"(a_1[18]), "=f"(a_1[19]), "=f"(a_1[20]), "=f"(a_1[21]), "=f"(a_1[22]), "=f"(a_1[23]), "=f"(a_1[24]), "=f"(a_1[25]), "=f"(a_1[26]), "=f"(a_1[27]), "=f"(a_1[28]), "=f"(a_1[29]), "=f"(a_1[30]), "=f"(a_1[31])
                    : "r"(tmem_tmem + lane_base_1 + 160));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (vmask[1] != 0) {
                    float lm_1 = 0.0f;
                    int rj_32 = __shfl_sync(0xFFFFFFFF, roff[1], 0);
                    float sj_32 = __shfl_sync(0xFFFFFFFF, scale[1], 0);
                    float y_32 = a_1[0] * sj_32;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_32 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_32))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_109;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_109) : "f"(y_32));
                    a_1[0] = _abs_109;
                    float _max_110;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_110) : "f"(lm_1), "f"(a_1[0]));
                    lm_1 = _max_110;
                    int rj_33 = __shfl_sync(0xFFFFFFFF, roff[1], 1);
                    float sj_33 = __shfl_sync(0xFFFFFFFF, scale[1], 1);
                    float y_33 = a_1[1] * sj_33;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_33 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_33))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_111;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_111) : "f"(y_33));
                    a_1[1] = _abs_111;
                    float _max_112;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_112) : "f"(lm_1), "f"(a_1[1]));
                    lm_1 = _max_112;
                    int rj_34 = __shfl_sync(0xFFFFFFFF, roff[1], 2);
                    float sj_34 = __shfl_sync(0xFFFFFFFF, scale[1], 2);
                    float y_34 = a_1[2] * sj_34;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_34 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_34))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_113;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_113) : "f"(y_34));
                    a_1[2] = _abs_113;
                    float _max_114;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_114) : "f"(lm_1), "f"(a_1[2]));
                    lm_1 = _max_114;
                    int rj_35 = __shfl_sync(0xFFFFFFFF, roff[1], 3);
                    float sj_35 = __shfl_sync(0xFFFFFFFF, scale[1], 3);
                    float y_35 = a_1[3] * sj_35;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_35 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_35))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_115;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_115) : "f"(y_35));
                    a_1[3] = _abs_115;
                    float _max_116;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_116) : "f"(lm_1), "f"(a_1[3]));
                    lm_1 = _max_116;
                    int rj_36 = __shfl_sync(0xFFFFFFFF, roff[1], 4);
                    float sj_36 = __shfl_sync(0xFFFFFFFF, scale[1], 4);
                    float y_36 = a_1[4] * sj_36;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_36 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_36))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_117;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_117) : "f"(y_36));
                    a_1[4] = _abs_117;
                    float _max_118;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_118) : "f"(lm_1), "f"(a_1[4]));
                    lm_1 = _max_118;
                    int rj_37 = __shfl_sync(0xFFFFFFFF, roff[1], 5);
                    float sj_37 = __shfl_sync(0xFFFFFFFF, scale[1], 5);
                    float y_37 = a_1[5] * sj_37;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_37 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_37))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_119;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_119) : "f"(y_37));
                    a_1[5] = _abs_119;
                    float _max_120;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_120) : "f"(lm_1), "f"(a_1[5]));
                    lm_1 = _max_120;
                    int rj_38 = __shfl_sync(0xFFFFFFFF, roff[1], 6);
                    float sj_38 = __shfl_sync(0xFFFFFFFF, scale[1], 6);
                    float y_38 = a_1[6] * sj_38;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_38 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_38))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_121;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_121) : "f"(y_38));
                    a_1[6] = _abs_121;
                    float _max_122;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_122) : "f"(lm_1), "f"(a_1[6]));
                    lm_1 = _max_122;
                    int rj_39 = __shfl_sync(0xFFFFFFFF, roff[1], 7);
                    float sj_39 = __shfl_sync(0xFFFFFFFF, scale[1], 7);
                    float y_39 = a_1[7] * sj_39;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_39 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_39))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_123;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_123) : "f"(y_39));
                    a_1[7] = _abs_123;
                    float _max_124;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_124) : "f"(lm_1), "f"(a_1[7]));
                    lm_1 = _max_124;
                    int rj_40 = __shfl_sync(0xFFFFFFFF, roff[1], 8);
                    float sj_40 = __shfl_sync(0xFFFFFFFF, scale[1], 8);
                    float y_40 = a_1[8] * sj_40;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_40 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_40))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_125;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_125) : "f"(y_40));
                    a_1[8] = _abs_125;
                    float _max_126;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_126) : "f"(lm_1), "f"(a_1[8]));
                    lm_1 = _max_126;
                    int rj_41 = __shfl_sync(0xFFFFFFFF, roff[1], 9);
                    float sj_41 = __shfl_sync(0xFFFFFFFF, scale[1], 9);
                    float y_41 = a_1[9] * sj_41;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_41 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_41))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_127;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_127) : "f"(y_41));
                    a_1[9] = _abs_127;
                    float _max_128;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_128) : "f"(lm_1), "f"(a_1[9]));
                    lm_1 = _max_128;
                    int rj_42 = __shfl_sync(0xFFFFFFFF, roff[1], 10);
                    float sj_42 = __shfl_sync(0xFFFFFFFF, scale[1], 10);
                    float y_42 = a_1[10] * sj_42;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_42 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_42))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_129;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_129) : "f"(y_42));
                    a_1[10] = _abs_129;
                    float _max_130;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_130) : "f"(lm_1), "f"(a_1[10]));
                    lm_1 = _max_130;
                    int rj_43 = __shfl_sync(0xFFFFFFFF, roff[1], 11);
                    float sj_43 = __shfl_sync(0xFFFFFFFF, scale[1], 11);
                    float y_43 = a_1[11] * sj_43;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_43 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_43))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_131;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_131) : "f"(y_43));
                    a_1[11] = _abs_131;
                    float _max_132;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_132) : "f"(lm_1), "f"(a_1[11]));
                    lm_1 = _max_132;
                    int rj_44 = __shfl_sync(0xFFFFFFFF, roff[1], 12);
                    float sj_44 = __shfl_sync(0xFFFFFFFF, scale[1], 12);
                    float y_44 = a_1[12] * sj_44;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_44 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_44))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_133;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_133) : "f"(y_44));
                    a_1[12] = _abs_133;
                    float _max_134;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_134) : "f"(lm_1), "f"(a_1[12]));
                    lm_1 = _max_134;
                    int rj_45 = __shfl_sync(0xFFFFFFFF, roff[1], 13);
                    float sj_45 = __shfl_sync(0xFFFFFFFF, scale[1], 13);
                    float y_45 = a_1[13] * sj_45;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_45 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_45))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_135;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_135) : "f"(y_45));
                    a_1[13] = _abs_135;
                    float _max_136;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_136) : "f"(lm_1), "f"(a_1[13]));
                    lm_1 = _max_136;
                    int rj_46 = __shfl_sync(0xFFFFFFFF, roff[1], 14);
                    float sj_46 = __shfl_sync(0xFFFFFFFF, scale[1], 14);
                    float y_46 = a_1[14] * sj_46;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_46 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_46))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_137;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_137) : "f"(y_46));
                    a_1[14] = _abs_137;
                    float _max_138;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_138) : "f"(lm_1), "f"(a_1[14]));
                    lm_1 = _max_138;
                    int rj_47 = __shfl_sync(0xFFFFFFFF, roff[1], 15);
                    float sj_47 = __shfl_sync(0xFFFFFFFF, scale[1], 15);
                    float y_47 = a_1[15] * sj_47;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_47 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_47))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_139;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_139) : "f"(y_47));
                    a_1[15] = _abs_139;
                    float _max_140;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_140) : "f"(lm_1), "f"(a_1[15]));
                    lm_1 = _max_140;
                    int rj_48 = __shfl_sync(0xFFFFFFFF, roff[1], 16);
                    float sj_48 = __shfl_sync(0xFFFFFFFF, scale[1], 16);
                    float y_48 = a_1[16] * sj_48;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_48 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_48))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_141;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_141) : "f"(y_48));
                    a_1[16] = _abs_141;
                    float _max_142;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_142) : "f"(lm_1), "f"(a_1[16]));
                    lm_1 = _max_142;
                    int rj_49 = __shfl_sync(0xFFFFFFFF, roff[1], 17);
                    float sj_49 = __shfl_sync(0xFFFFFFFF, scale[1], 17);
                    float y_49 = a_1[17] * sj_49;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_49 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_49))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_143;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_143) : "f"(y_49));
                    a_1[17] = _abs_143;
                    float _max_144;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_144) : "f"(lm_1), "f"(a_1[17]));
                    lm_1 = _max_144;
                    int rj_50 = __shfl_sync(0xFFFFFFFF, roff[1], 18);
                    float sj_50 = __shfl_sync(0xFFFFFFFF, scale[1], 18);
                    float y_50 = a_1[18] * sj_50;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_50 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_50))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_145;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_145) : "f"(y_50));
                    a_1[18] = _abs_145;
                    float _max_146;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_146) : "f"(lm_1), "f"(a_1[18]));
                    lm_1 = _max_146;
                    int rj_51 = __shfl_sync(0xFFFFFFFF, roff[1], 19);
                    float sj_51 = __shfl_sync(0xFFFFFFFF, scale[1], 19);
                    float y_51 = a_1[19] * sj_51;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_51 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_51))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_147;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_147) : "f"(y_51));
                    a_1[19] = _abs_147;
                    float _max_148;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_148) : "f"(lm_1), "f"(a_1[19]));
                    lm_1 = _max_148;
                    int rj_52 = __shfl_sync(0xFFFFFFFF, roff[1], 20);
                    float sj_52 = __shfl_sync(0xFFFFFFFF, scale[1], 20);
                    float y_52 = a_1[20] * sj_52;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_52 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_52))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_149;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_149) : "f"(y_52));
                    a_1[20] = _abs_149;
                    float _max_150;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_150) : "f"(lm_1), "f"(a_1[20]));
                    lm_1 = _max_150;
                    int rj_53 = __shfl_sync(0xFFFFFFFF, roff[1], 21);
                    float sj_53 = __shfl_sync(0xFFFFFFFF, scale[1], 21);
                    float y_53 = a_1[21] * sj_53;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_53 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_53))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_151;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_151) : "f"(y_53));
                    a_1[21] = _abs_151;
                    float _max_152;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_152) : "f"(lm_1), "f"(a_1[21]));
                    lm_1 = _max_152;
                    int rj_54 = __shfl_sync(0xFFFFFFFF, roff[1], 22);
                    float sj_54 = __shfl_sync(0xFFFFFFFF, scale[1], 22);
                    float y_54 = a_1[22] * sj_54;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_54 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_54))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_153;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_153) : "f"(y_54));
                    a_1[22] = _abs_153;
                    float _max_154;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_154) : "f"(lm_1), "f"(a_1[22]));
                    lm_1 = _max_154;
                    int rj_55 = __shfl_sync(0xFFFFFFFF, roff[1], 23);
                    float sj_55 = __shfl_sync(0xFFFFFFFF, scale[1], 23);
                    float y_55 = a_1[23] * sj_55;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_55 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_55))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_155;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_155) : "f"(y_55));
                    a_1[23] = _abs_155;
                    float _max_156;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_156) : "f"(lm_1), "f"(a_1[23]));
                    lm_1 = _max_156;
                    int rj_56 = __shfl_sync(0xFFFFFFFF, roff[1], 24);
                    float sj_56 = __shfl_sync(0xFFFFFFFF, scale[1], 24);
                    float y_56 = a_1[24] * sj_56;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_56 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_56))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_157;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_157) : "f"(y_56));
                    a_1[24] = _abs_157;
                    float _max_158;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_158) : "f"(lm_1), "f"(a_1[24]));
                    lm_1 = _max_158;
                    int rj_57 = __shfl_sync(0xFFFFFFFF, roff[1], 25);
                    float sj_57 = __shfl_sync(0xFFFFFFFF, scale[1], 25);
                    float y_57 = a_1[25] * sj_57;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_57 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_57))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_159;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_159) : "f"(y_57));
                    a_1[25] = _abs_159;
                    float _max_160;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_160) : "f"(lm_1), "f"(a_1[25]));
                    lm_1 = _max_160;
                    int rj_58 = __shfl_sync(0xFFFFFFFF, roff[1], 26);
                    float sj_58 = __shfl_sync(0xFFFFFFFF, scale[1], 26);
                    float y_58 = a_1[26] * sj_58;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_58 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_58))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_161;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_161) : "f"(y_58));
                    a_1[26] = _abs_161;
                    float _max_162;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_162) : "f"(lm_1), "f"(a_1[26]));
                    lm_1 = _max_162;
                    int rj_59 = __shfl_sync(0xFFFFFFFF, roff[1], 27);
                    float sj_59 = __shfl_sync(0xFFFFFFFF, scale[1], 27);
                    float y_59 = a_1[27] * sj_59;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_59 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_59))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_163;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_163) : "f"(y_59));
                    a_1[27] = _abs_163;
                    float _max_164;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_164) : "f"(lm_1), "f"(a_1[27]));
                    lm_1 = _max_164;
                    int rj_60 = __shfl_sync(0xFFFFFFFF, roff[1], 28);
                    float sj_60 = __shfl_sync(0xFFFFFFFF, scale[1], 28);
                    float y_60 = a_1[28] * sj_60;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_60 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_60))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_165;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_165) : "f"(y_60));
                    a_1[28] = _abs_165;
                    float _max_166;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_166) : "f"(lm_1), "f"(a_1[28]));
                    lm_1 = _max_166;
                    int rj_61 = __shfl_sync(0xFFFFFFFF, roff[1], 29);
                    float sj_61 = __shfl_sync(0xFFFFFFFF, scale[1], 29);
                    float y_61 = a_1[29] * sj_61;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_61 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_61))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_167;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_167) : "f"(y_61));
                    a_1[29] = _abs_167;
                    float _max_168;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_168) : "f"(lm_1), "f"(a_1[29]));
                    lm_1 = _max_168;
                    int rj_62 = __shfl_sync(0xFFFFFFFF, roff[1], 30);
                    float sj_62 = __shfl_sync(0xFFFFFFFF, scale[1], 30);
                    float y_62 = a_1[30] * sj_62;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_62 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_62))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_169;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_169) : "f"(y_62));
                    a_1[30] = _abs_169;
                    float _max_170;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_170) : "f"(lm_1), "f"(a_1[30]));
                    lm_1 = _max_170;
                    int rj_63 = __shfl_sync(0xFFFFFFFF, roff[1], 31);
                    float sj_63 = __shfl_sync(0xFFFFFFFF, scale[1], 31);
                    float y_63 = a_1[31] * sj_63;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_63 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_63))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_171;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_171) : "f"(y_63));
                    a_1[31] = _abs_171;
                    float _max_172;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_172) : "f"(lm_1), "f"(a_1[31]));
                    lm_1 = _max_172;
                    unsigned int _warp_redux_173;
                    asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_173) : "r"(__as_u32(lm_1)));
                    if (_warp_redux_173 >= thr_w[1]) {
                        unsigned int m_j_32;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_32) : "r"(__as_u32(a_1[0])));
                        if (lane_0_1 == 0) {
                            unsigned int _max_174 = ((mx[1]) > (m_j_32) ? (mx[1]) : (m_j_32));
                            mx[1] = _max_174;
                        }
                        unsigned int m_j_33;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_33) : "r"(__as_u32(a_1[1])));
                        if (lane_0_1 == 1) {
                            unsigned int _max_175 = ((mx[1]) > (m_j_33) ? (mx[1]) : (m_j_33));
                            mx[1] = _max_175;
                        }
                        unsigned int m_j_34;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_34) : "r"(__as_u32(a_1[2])));
                        if (lane_0_1 == 2) {
                            unsigned int _max_176 = ((mx[1]) > (m_j_34) ? (mx[1]) : (m_j_34));
                            mx[1] = _max_176;
                        }
                        unsigned int m_j_35;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_35) : "r"(__as_u32(a_1[3])));
                        if (lane_0_1 == 3) {
                            unsigned int _max_177 = ((mx[1]) > (m_j_35) ? (mx[1]) : (m_j_35));
                            mx[1] = _max_177;
                        }
                        unsigned int m_j_36;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_36) : "r"(__as_u32(a_1[4])));
                        if (lane_0_1 == 4) {
                            unsigned int _max_178 = ((mx[1]) > (m_j_36) ? (mx[1]) : (m_j_36));
                            mx[1] = _max_178;
                        }
                        unsigned int m_j_37;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_37) : "r"(__as_u32(a_1[5])));
                        if (lane_0_1 == 5) {
                            unsigned int _max_179 = ((mx[1]) > (m_j_37) ? (mx[1]) : (m_j_37));
                            mx[1] = _max_179;
                        }
                        unsigned int m_j_38;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_38) : "r"(__as_u32(a_1[6])));
                        if (lane_0_1 == 6) {
                            unsigned int _max_180 = ((mx[1]) > (m_j_38) ? (mx[1]) : (m_j_38));
                            mx[1] = _max_180;
                        }
                        unsigned int m_j_39;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_39) : "r"(__as_u32(a_1[7])));
                        if (lane_0_1 == 7) {
                            unsigned int _max_181 = ((mx[1]) > (m_j_39) ? (mx[1]) : (m_j_39));
                            mx[1] = _max_181;
                        }
                        unsigned int m_j_40;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_40) : "r"(__as_u32(a_1[8])));
                        if (lane_0_1 == 8) {
                            unsigned int _max_182 = ((mx[1]) > (m_j_40) ? (mx[1]) : (m_j_40));
                            mx[1] = _max_182;
                        }
                        unsigned int m_j_41;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_41) : "r"(__as_u32(a_1[9])));
                        if (lane_0_1 == 9) {
                            unsigned int _max_183 = ((mx[1]) > (m_j_41) ? (mx[1]) : (m_j_41));
                            mx[1] = _max_183;
                        }
                        unsigned int m_j_42;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_42) : "r"(__as_u32(a_1[10])));
                        if (lane_0_1 == 10) {
                            unsigned int _max_184 = ((mx[1]) > (m_j_42) ? (mx[1]) : (m_j_42));
                            mx[1] = _max_184;
                        }
                        unsigned int m_j_43;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_43) : "r"(__as_u32(a_1[11])));
                        if (lane_0_1 == 11) {
                            unsigned int _max_185 = ((mx[1]) > (m_j_43) ? (mx[1]) : (m_j_43));
                            mx[1] = _max_185;
                        }
                        unsigned int m_j_44;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_44) : "r"(__as_u32(a_1[12])));
                        if (lane_0_1 == 12) {
                            unsigned int _max_186 = ((mx[1]) > (m_j_44) ? (mx[1]) : (m_j_44));
                            mx[1] = _max_186;
                        }
                        unsigned int m_j_45;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_45) : "r"(__as_u32(a_1[13])));
                        if (lane_0_1 == 13) {
                            unsigned int _max_187 = ((mx[1]) > (m_j_45) ? (mx[1]) : (m_j_45));
                            mx[1] = _max_187;
                        }
                        unsigned int m_j_46;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_46) : "r"(__as_u32(a_1[14])));
                        if (lane_0_1 == 14) {
                            unsigned int _max_188 = ((mx[1]) > (m_j_46) ? (mx[1]) : (m_j_46));
                            mx[1] = _max_188;
                        }
                        unsigned int m_j_47;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_47) : "r"(__as_u32(a_1[15])));
                        if (lane_0_1 == 15) {
                            unsigned int _max_189 = ((mx[1]) > (m_j_47) ? (mx[1]) : (m_j_47));
                            mx[1] = _max_189;
                        }
                        unsigned int m_j_48;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_48) : "r"(__as_u32(a_1[16])));
                        if (lane_0_1 == 16) {
                            unsigned int _max_190 = ((mx[1]) > (m_j_48) ? (mx[1]) : (m_j_48));
                            mx[1] = _max_190;
                        }
                        unsigned int m_j_49;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_49) : "r"(__as_u32(a_1[17])));
                        if (lane_0_1 == 17) {
                            unsigned int _max_191 = ((mx[1]) > (m_j_49) ? (mx[1]) : (m_j_49));
                            mx[1] = _max_191;
                        }
                        unsigned int m_j_50;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_50) : "r"(__as_u32(a_1[18])));
                        if (lane_0_1 == 18) {
                            unsigned int _max_192 = ((mx[1]) > (m_j_50) ? (mx[1]) : (m_j_50));
                            mx[1] = _max_192;
                        }
                        unsigned int m_j_51;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_51) : "r"(__as_u32(a_1[19])));
                        if (lane_0_1 == 19) {
                            unsigned int _max_193 = ((mx[1]) > (m_j_51) ? (mx[1]) : (m_j_51));
                            mx[1] = _max_193;
                        }
                        unsigned int m_j_52;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_52) : "r"(__as_u32(a_1[20])));
                        if (lane_0_1 == 20) {
                            unsigned int _max_194 = ((mx[1]) > (m_j_52) ? (mx[1]) : (m_j_52));
                            mx[1] = _max_194;
                        }
                        unsigned int m_j_53;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_53) : "r"(__as_u32(a_1[21])));
                        if (lane_0_1 == 21) {
                            unsigned int _max_195 = ((mx[1]) > (m_j_53) ? (mx[1]) : (m_j_53));
                            mx[1] = _max_195;
                        }
                        unsigned int m_j_54;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_54) : "r"(__as_u32(a_1[22])));
                        if (lane_0_1 == 22) {
                            unsigned int _max_196 = ((mx[1]) > (m_j_54) ? (mx[1]) : (m_j_54));
                            mx[1] = _max_196;
                        }
                        unsigned int m_j_55;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_55) : "r"(__as_u32(a_1[23])));
                        if (lane_0_1 == 23) {
                            unsigned int _max_197 = ((mx[1]) > (m_j_55) ? (mx[1]) : (m_j_55));
                            mx[1] = _max_197;
                        }
                        unsigned int m_j_56;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_56) : "r"(__as_u32(a_1[24])));
                        if (lane_0_1 == 24) {
                            unsigned int _max_198 = ((mx[1]) > (m_j_56) ? (mx[1]) : (m_j_56));
                            mx[1] = _max_198;
                        }
                        unsigned int m_j_57;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_57) : "r"(__as_u32(a_1[25])));
                        if (lane_0_1 == 25) {
                            unsigned int _max_199 = ((mx[1]) > (m_j_57) ? (mx[1]) : (m_j_57));
                            mx[1] = _max_199;
                        }
                        unsigned int m_j_58;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_58) : "r"(__as_u32(a_1[26])));
                        if (lane_0_1 == 26) {
                            unsigned int _max_200 = ((mx[1]) > (m_j_58) ? (mx[1]) : (m_j_58));
                            mx[1] = _max_200;
                        }
                        unsigned int m_j_59;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_59) : "r"(__as_u32(a_1[27])));
                        if (lane_0_1 == 27) {
                            unsigned int _max_201 = ((mx[1]) > (m_j_59) ? (mx[1]) : (m_j_59));
                            mx[1] = _max_201;
                        }
                        unsigned int m_j_60;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_60) : "r"(__as_u32(a_1[28])));
                        if (lane_0_1 == 28) {
                            unsigned int _max_202 = ((mx[1]) > (m_j_60) ? (mx[1]) : (m_j_60));
                            mx[1] = _max_202;
                        }
                        unsigned int m_j_61;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_61) : "r"(__as_u32(a_1[29])));
                        if (lane_0_1 == 29) {
                            unsigned int _max_203 = ((mx[1]) > (m_j_61) ? (mx[1]) : (m_j_61));
                            mx[1] = _max_203;
                        }
                        unsigned int m_j_62;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_62) : "r"(__as_u32(a_1[30])));
                        if (lane_0_1 == 30) {
                            unsigned int _max_204 = ((mx[1]) > (m_j_62) ? (mx[1]) : (m_j_62));
                            mx[1] = _max_204;
                        }
                        unsigned int m_j_63;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_63) : "r"(__as_u32(a_1[31])));
                        if (lane_0_1 == 31) {
                            unsigned int _max_205 = ((mx[1]) > (m_j_63) ? (mx[1]) : (m_j_63));
                            mx[1] = _max_205;
                        }
                    }
                }
                alignas(8) float a_2[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(a_2[0]), "=f"(a_2[1]), "=f"(a_2[2]), "=f"(a_2[3]), "=f"(a_2[4]), "=f"(a_2[5]), "=f"(a_2[6]), "=f"(a_2[7]), "=f"(a_2[8]), "=f"(a_2[9]), "=f"(a_2[10]), "=f"(a_2[11]), "=f"(a_2[12]), "=f"(a_2[13]), "=f"(a_2[14]), "=f"(a_2[15]), "=f"(a_2[16]), "=f"(a_2[17]), "=f"(a_2[18]), "=f"(a_2[19]), "=f"(a_2[20]), "=f"(a_2[21]), "=f"(a_2[22]), "=f"(a_2[23]), "=f"(a_2[24]), "=f"(a_2[25]), "=f"(a_2[26]), "=f"(a_2[27]), "=f"(a_2[28]), "=f"(a_2[29]), "=f"(a_2[30]), "=f"(a_2[31])
                    : "r"(tmem_tmem + lane_base_1 + 192));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (vmask[2] != 0) {
                    float lm_2 = 0.0f;
                    int rj_64 = __shfl_sync(0xFFFFFFFF, roff[2], 0);
                    float sj_64 = __shfl_sync(0xFFFFFFFF, scale[2], 0);
                    float y_64 = a_2[0] * sj_64;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_64 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_64))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_206;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_206) : "f"(y_64));
                    a_2[0] = _abs_206;
                    float _max_207;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_207) : "f"(lm_2), "f"(a_2[0]));
                    lm_2 = _max_207;
                    int rj_65 = __shfl_sync(0xFFFFFFFF, roff[2], 1);
                    float sj_65 = __shfl_sync(0xFFFFFFFF, scale[2], 1);
                    float y_65 = a_2[1] * sj_65;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_65 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_65))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_208;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_208) : "f"(y_65));
                    a_2[1] = _abs_208;
                    float _max_209;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_209) : "f"(lm_2), "f"(a_2[1]));
                    lm_2 = _max_209;
                    int rj_66 = __shfl_sync(0xFFFFFFFF, roff[2], 2);
                    float sj_66 = __shfl_sync(0xFFFFFFFF, scale[2], 2);
                    float y_66 = a_2[2] * sj_66;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_66 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_66))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_210;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_210) : "f"(y_66));
                    a_2[2] = _abs_210;
                    float _max_211;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_211) : "f"(lm_2), "f"(a_2[2]));
                    lm_2 = _max_211;
                    int rj_67 = __shfl_sync(0xFFFFFFFF, roff[2], 3);
                    float sj_67 = __shfl_sync(0xFFFFFFFF, scale[2], 3);
                    float y_67 = a_2[3] * sj_67;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_67 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_67))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_212;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_212) : "f"(y_67));
                    a_2[3] = _abs_212;
                    float _max_213;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_213) : "f"(lm_2), "f"(a_2[3]));
                    lm_2 = _max_213;
                    int rj_68 = __shfl_sync(0xFFFFFFFF, roff[2], 4);
                    float sj_68 = __shfl_sync(0xFFFFFFFF, scale[2], 4);
                    float y_68 = a_2[4] * sj_68;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_68 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_68))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_214;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_214) : "f"(y_68));
                    a_2[4] = _abs_214;
                    float _max_215;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_215) : "f"(lm_2), "f"(a_2[4]));
                    lm_2 = _max_215;
                    int rj_69 = __shfl_sync(0xFFFFFFFF, roff[2], 5);
                    float sj_69 = __shfl_sync(0xFFFFFFFF, scale[2], 5);
                    float y_69 = a_2[5] * sj_69;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_69 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_69))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_216;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_216) : "f"(y_69));
                    a_2[5] = _abs_216;
                    float _max_217;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_217) : "f"(lm_2), "f"(a_2[5]));
                    lm_2 = _max_217;
                    int rj_70 = __shfl_sync(0xFFFFFFFF, roff[2], 6);
                    float sj_70 = __shfl_sync(0xFFFFFFFF, scale[2], 6);
                    float y_70 = a_2[6] * sj_70;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_70 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_70))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_218;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_218) : "f"(y_70));
                    a_2[6] = _abs_218;
                    float _max_219;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_219) : "f"(lm_2), "f"(a_2[6]));
                    lm_2 = _max_219;
                    int rj_71 = __shfl_sync(0xFFFFFFFF, roff[2], 7);
                    float sj_71 = __shfl_sync(0xFFFFFFFF, scale[2], 7);
                    float y_71 = a_2[7] * sj_71;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_71 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_71))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_220;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_220) : "f"(y_71));
                    a_2[7] = _abs_220;
                    float _max_221;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_221) : "f"(lm_2), "f"(a_2[7]));
                    lm_2 = _max_221;
                    int rj_72 = __shfl_sync(0xFFFFFFFF, roff[2], 8);
                    float sj_72 = __shfl_sync(0xFFFFFFFF, scale[2], 8);
                    float y_72 = a_2[8] * sj_72;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_72 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_72))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_222;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_222) : "f"(y_72));
                    a_2[8] = _abs_222;
                    float _max_223;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_223) : "f"(lm_2), "f"(a_2[8]));
                    lm_2 = _max_223;
                    int rj_73 = __shfl_sync(0xFFFFFFFF, roff[2], 9);
                    float sj_73 = __shfl_sync(0xFFFFFFFF, scale[2], 9);
                    float y_73 = a_2[9] * sj_73;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_73 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_73))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_224;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_224) : "f"(y_73));
                    a_2[9] = _abs_224;
                    float _max_225;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_225) : "f"(lm_2), "f"(a_2[9]));
                    lm_2 = _max_225;
                    int rj_74 = __shfl_sync(0xFFFFFFFF, roff[2], 10);
                    float sj_74 = __shfl_sync(0xFFFFFFFF, scale[2], 10);
                    float y_74 = a_2[10] * sj_74;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_74 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_74))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_226;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_226) : "f"(y_74));
                    a_2[10] = _abs_226;
                    float _max_227;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_227) : "f"(lm_2), "f"(a_2[10]));
                    lm_2 = _max_227;
                    int rj_75 = __shfl_sync(0xFFFFFFFF, roff[2], 11);
                    float sj_75 = __shfl_sync(0xFFFFFFFF, scale[2], 11);
                    float y_75 = a_2[11] * sj_75;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_75 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_75))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_228;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_228) : "f"(y_75));
                    a_2[11] = _abs_228;
                    float _max_229;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_229) : "f"(lm_2), "f"(a_2[11]));
                    lm_2 = _max_229;
                    int rj_76 = __shfl_sync(0xFFFFFFFF, roff[2], 12);
                    float sj_76 = __shfl_sync(0xFFFFFFFF, scale[2], 12);
                    float y_76 = a_2[12] * sj_76;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_76 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_76))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_230;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_230) : "f"(y_76));
                    a_2[12] = _abs_230;
                    float _max_231;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_231) : "f"(lm_2), "f"(a_2[12]));
                    lm_2 = _max_231;
                    int rj_77 = __shfl_sync(0xFFFFFFFF, roff[2], 13);
                    float sj_77 = __shfl_sync(0xFFFFFFFF, scale[2], 13);
                    float y_77 = a_2[13] * sj_77;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_77 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_77))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_232;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_232) : "f"(y_77));
                    a_2[13] = _abs_232;
                    float _max_233;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_233) : "f"(lm_2), "f"(a_2[13]));
                    lm_2 = _max_233;
                    int rj_78 = __shfl_sync(0xFFFFFFFF, roff[2], 14);
                    float sj_78 = __shfl_sync(0xFFFFFFFF, scale[2], 14);
                    float y_78 = a_2[14] * sj_78;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_78 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_78))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_234;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_234) : "f"(y_78));
                    a_2[14] = _abs_234;
                    float _max_235;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_235) : "f"(lm_2), "f"(a_2[14]));
                    lm_2 = _max_235;
                    int rj_79 = __shfl_sync(0xFFFFFFFF, roff[2], 15);
                    float sj_79 = __shfl_sync(0xFFFFFFFF, scale[2], 15);
                    float y_79 = a_2[15] * sj_79;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_79 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_79))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_236;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_236) : "f"(y_79));
                    a_2[15] = _abs_236;
                    float _max_237;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_237) : "f"(lm_2), "f"(a_2[15]));
                    lm_2 = _max_237;
                    int rj_80 = __shfl_sync(0xFFFFFFFF, roff[2], 16);
                    float sj_80 = __shfl_sync(0xFFFFFFFF, scale[2], 16);
                    float y_80 = a_2[16] * sj_80;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_80 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_80))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_238;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_238) : "f"(y_80));
                    a_2[16] = _abs_238;
                    float _max_239;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_239) : "f"(lm_2), "f"(a_2[16]));
                    lm_2 = _max_239;
                    int rj_81 = __shfl_sync(0xFFFFFFFF, roff[2], 17);
                    float sj_81 = __shfl_sync(0xFFFFFFFF, scale[2], 17);
                    float y_81 = a_2[17] * sj_81;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_81 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_81))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_240;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_240) : "f"(y_81));
                    a_2[17] = _abs_240;
                    float _max_241;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_241) : "f"(lm_2), "f"(a_2[17]));
                    lm_2 = _max_241;
                    int rj_82 = __shfl_sync(0xFFFFFFFF, roff[2], 18);
                    float sj_82 = __shfl_sync(0xFFFFFFFF, scale[2], 18);
                    float y_82 = a_2[18] * sj_82;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_82 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_82))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_242;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_242) : "f"(y_82));
                    a_2[18] = _abs_242;
                    float _max_243;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_243) : "f"(lm_2), "f"(a_2[18]));
                    lm_2 = _max_243;
                    int rj_83 = __shfl_sync(0xFFFFFFFF, roff[2], 19);
                    float sj_83 = __shfl_sync(0xFFFFFFFF, scale[2], 19);
                    float y_83 = a_2[19] * sj_83;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_83 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_83))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_244;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_244) : "f"(y_83));
                    a_2[19] = _abs_244;
                    float _max_245;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_245) : "f"(lm_2), "f"(a_2[19]));
                    lm_2 = _max_245;
                    int rj_84 = __shfl_sync(0xFFFFFFFF, roff[2], 20);
                    float sj_84 = __shfl_sync(0xFFFFFFFF, scale[2], 20);
                    float y_84 = a_2[20] * sj_84;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_84 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_84))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_246;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_246) : "f"(y_84));
                    a_2[20] = _abs_246;
                    float _max_247;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_247) : "f"(lm_2), "f"(a_2[20]));
                    lm_2 = _max_247;
                    int rj_85 = __shfl_sync(0xFFFFFFFF, roff[2], 21);
                    float sj_85 = __shfl_sync(0xFFFFFFFF, scale[2], 21);
                    float y_85 = a_2[21] * sj_85;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_85 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_85))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_248;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_248) : "f"(y_85));
                    a_2[21] = _abs_248;
                    float _max_249;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_249) : "f"(lm_2), "f"(a_2[21]));
                    lm_2 = _max_249;
                    int rj_86 = __shfl_sync(0xFFFFFFFF, roff[2], 22);
                    float sj_86 = __shfl_sync(0xFFFFFFFF, scale[2], 22);
                    float y_86 = a_2[22] * sj_86;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_86 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_86))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_250;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_250) : "f"(y_86));
                    a_2[22] = _abs_250;
                    float _max_251;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_251) : "f"(lm_2), "f"(a_2[22]));
                    lm_2 = _max_251;
                    int rj_87 = __shfl_sync(0xFFFFFFFF, roff[2], 23);
                    float sj_87 = __shfl_sync(0xFFFFFFFF, scale[2], 23);
                    float y_87 = a_2[23] * sj_87;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_87 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_87))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_252;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_252) : "f"(y_87));
                    a_2[23] = _abs_252;
                    float _max_253;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_253) : "f"(lm_2), "f"(a_2[23]));
                    lm_2 = _max_253;
                    int rj_88 = __shfl_sync(0xFFFFFFFF, roff[2], 24);
                    float sj_88 = __shfl_sync(0xFFFFFFFF, scale[2], 24);
                    float y_88 = a_2[24] * sj_88;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_88 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_88))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_254;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_254) : "f"(y_88));
                    a_2[24] = _abs_254;
                    float _max_255;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_255) : "f"(lm_2), "f"(a_2[24]));
                    lm_2 = _max_255;
                    int rj_89 = __shfl_sync(0xFFFFFFFF, roff[2], 25);
                    float sj_89 = __shfl_sync(0xFFFFFFFF, scale[2], 25);
                    float y_89 = a_2[25] * sj_89;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_89 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_89))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_256;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_256) : "f"(y_89));
                    a_2[25] = _abs_256;
                    float _max_257;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_257) : "f"(lm_2), "f"(a_2[25]));
                    lm_2 = _max_257;
                    int rj_90 = __shfl_sync(0xFFFFFFFF, roff[2], 26);
                    float sj_90 = __shfl_sync(0xFFFFFFFF, scale[2], 26);
                    float y_90 = a_2[26] * sj_90;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_90 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_90))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_258;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_258) : "f"(y_90));
                    a_2[26] = _abs_258;
                    float _max_259;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_259) : "f"(lm_2), "f"(a_2[26]));
                    lm_2 = _max_259;
                    int rj_91 = __shfl_sync(0xFFFFFFFF, roff[2], 27);
                    float sj_91 = __shfl_sync(0xFFFFFFFF, scale[2], 27);
                    float y_91 = a_2[27] * sj_91;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_91 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_91))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_260;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_260) : "f"(y_91));
                    a_2[27] = _abs_260;
                    float _max_261;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_261) : "f"(lm_2), "f"(a_2[27]));
                    lm_2 = _max_261;
                    int rj_92 = __shfl_sync(0xFFFFFFFF, roff[2], 28);
                    float sj_92 = __shfl_sync(0xFFFFFFFF, scale[2], 28);
                    float y_92 = a_2[28] * sj_92;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_92 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_92))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_262;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_262) : "f"(y_92));
                    a_2[28] = _abs_262;
                    float _max_263;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_263) : "f"(lm_2), "f"(a_2[28]));
                    lm_2 = _max_263;
                    int rj_93 = __shfl_sync(0xFFFFFFFF, roff[2], 29);
                    float sj_93 = __shfl_sync(0xFFFFFFFF, scale[2], 29);
                    float y_93 = a_2[29] * sj_93;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_93 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_93))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_264;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_264) : "f"(y_93));
                    a_2[29] = _abs_264;
                    float _max_265;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_265) : "f"(lm_2), "f"(a_2[29]));
                    lm_2 = _max_265;
                    int rj_94 = __shfl_sync(0xFFFFFFFF, roff[2], 30);
                    float sj_94 = __shfl_sync(0xFFFFFFFF, scale[2], 30);
                    float y_94 = a_2[30] * sj_94;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_94 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_94))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_266;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_266) : "f"(y_94));
                    a_2[30] = _abs_266;
                    float _max_267;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_267) : "f"(lm_2), "f"(a_2[30]));
                    lm_2 = _max_267;
                    int rj_95 = __shfl_sync(0xFFFFFFFF, roff[2], 31);
                    float sj_95 = __shfl_sync(0xFFFFFFFF, scale[2], 31);
                    float y_95 = a_2[31] * sj_95;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_95 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_95))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_268;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_268) : "f"(y_95));
                    a_2[31] = _abs_268;
                    float _max_269;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_269) : "f"(lm_2), "f"(a_2[31]));
                    lm_2 = _max_269;
                    unsigned int _warp_redux_270;
                    asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_270) : "r"(__as_u32(lm_2)));
                    if (_warp_redux_270 >= thr_w[2]) {
                        unsigned int m_j_64;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_64) : "r"(__as_u32(a_2[0])));
                        if (lane_0_1 == 0) {
                            unsigned int _max_271 = ((mx[2]) > (m_j_64) ? (mx[2]) : (m_j_64));
                            mx[2] = _max_271;
                        }
                        unsigned int m_j_65;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_65) : "r"(__as_u32(a_2[1])));
                        if (lane_0_1 == 1) {
                            unsigned int _max_272 = ((mx[2]) > (m_j_65) ? (mx[2]) : (m_j_65));
                            mx[2] = _max_272;
                        }
                        unsigned int m_j_66;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_66) : "r"(__as_u32(a_2[2])));
                        if (lane_0_1 == 2) {
                            unsigned int _max_273 = ((mx[2]) > (m_j_66) ? (mx[2]) : (m_j_66));
                            mx[2] = _max_273;
                        }
                        unsigned int m_j_67;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_67) : "r"(__as_u32(a_2[3])));
                        if (lane_0_1 == 3) {
                            unsigned int _max_274 = ((mx[2]) > (m_j_67) ? (mx[2]) : (m_j_67));
                            mx[2] = _max_274;
                        }
                        unsigned int m_j_68;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_68) : "r"(__as_u32(a_2[4])));
                        if (lane_0_1 == 4) {
                            unsigned int _max_275 = ((mx[2]) > (m_j_68) ? (mx[2]) : (m_j_68));
                            mx[2] = _max_275;
                        }
                        unsigned int m_j_69;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_69) : "r"(__as_u32(a_2[5])));
                        if (lane_0_1 == 5) {
                            unsigned int _max_276 = ((mx[2]) > (m_j_69) ? (mx[2]) : (m_j_69));
                            mx[2] = _max_276;
                        }
                        unsigned int m_j_70;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_70) : "r"(__as_u32(a_2[6])));
                        if (lane_0_1 == 6) {
                            unsigned int _max_277 = ((mx[2]) > (m_j_70) ? (mx[2]) : (m_j_70));
                            mx[2] = _max_277;
                        }
                        unsigned int m_j_71;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_71) : "r"(__as_u32(a_2[7])));
                        if (lane_0_1 == 7) {
                            unsigned int _max_278 = ((mx[2]) > (m_j_71) ? (mx[2]) : (m_j_71));
                            mx[2] = _max_278;
                        }
                        unsigned int m_j_72;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_72) : "r"(__as_u32(a_2[8])));
                        if (lane_0_1 == 8) {
                            unsigned int _max_279 = ((mx[2]) > (m_j_72) ? (mx[2]) : (m_j_72));
                            mx[2] = _max_279;
                        }
                        unsigned int m_j_73;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_73) : "r"(__as_u32(a_2[9])));
                        if (lane_0_1 == 9) {
                            unsigned int _max_280 = ((mx[2]) > (m_j_73) ? (mx[2]) : (m_j_73));
                            mx[2] = _max_280;
                        }
                        unsigned int m_j_74;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_74) : "r"(__as_u32(a_2[10])));
                        if (lane_0_1 == 10) {
                            unsigned int _max_281 = ((mx[2]) > (m_j_74) ? (mx[2]) : (m_j_74));
                            mx[2] = _max_281;
                        }
                        unsigned int m_j_75;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_75) : "r"(__as_u32(a_2[11])));
                        if (lane_0_1 == 11) {
                            unsigned int _max_282 = ((mx[2]) > (m_j_75) ? (mx[2]) : (m_j_75));
                            mx[2] = _max_282;
                        }
                        unsigned int m_j_76;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_76) : "r"(__as_u32(a_2[12])));
                        if (lane_0_1 == 12) {
                            unsigned int _max_283 = ((mx[2]) > (m_j_76) ? (mx[2]) : (m_j_76));
                            mx[2] = _max_283;
                        }
                        unsigned int m_j_77;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_77) : "r"(__as_u32(a_2[13])));
                        if (lane_0_1 == 13) {
                            unsigned int _max_284 = ((mx[2]) > (m_j_77) ? (mx[2]) : (m_j_77));
                            mx[2] = _max_284;
                        }
                        unsigned int m_j_78;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_78) : "r"(__as_u32(a_2[14])));
                        if (lane_0_1 == 14) {
                            unsigned int _max_285 = ((mx[2]) > (m_j_78) ? (mx[2]) : (m_j_78));
                            mx[2] = _max_285;
                        }
                        unsigned int m_j_79;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_79) : "r"(__as_u32(a_2[15])));
                        if (lane_0_1 == 15) {
                            unsigned int _max_286 = ((mx[2]) > (m_j_79) ? (mx[2]) : (m_j_79));
                            mx[2] = _max_286;
                        }
                        unsigned int m_j_80;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_80) : "r"(__as_u32(a_2[16])));
                        if (lane_0_1 == 16) {
                            unsigned int _max_287 = ((mx[2]) > (m_j_80) ? (mx[2]) : (m_j_80));
                            mx[2] = _max_287;
                        }
                        unsigned int m_j_81;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_81) : "r"(__as_u32(a_2[17])));
                        if (lane_0_1 == 17) {
                            unsigned int _max_288 = ((mx[2]) > (m_j_81) ? (mx[2]) : (m_j_81));
                            mx[2] = _max_288;
                        }
                        unsigned int m_j_82;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_82) : "r"(__as_u32(a_2[18])));
                        if (lane_0_1 == 18) {
                            unsigned int _max_289 = ((mx[2]) > (m_j_82) ? (mx[2]) : (m_j_82));
                            mx[2] = _max_289;
                        }
                        unsigned int m_j_83;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_83) : "r"(__as_u32(a_2[19])));
                        if (lane_0_1 == 19) {
                            unsigned int _max_290 = ((mx[2]) > (m_j_83) ? (mx[2]) : (m_j_83));
                            mx[2] = _max_290;
                        }
                        unsigned int m_j_84;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_84) : "r"(__as_u32(a_2[20])));
                        if (lane_0_1 == 20) {
                            unsigned int _max_291 = ((mx[2]) > (m_j_84) ? (mx[2]) : (m_j_84));
                            mx[2] = _max_291;
                        }
                        unsigned int m_j_85;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_85) : "r"(__as_u32(a_2[21])));
                        if (lane_0_1 == 21) {
                            unsigned int _max_292 = ((mx[2]) > (m_j_85) ? (mx[2]) : (m_j_85));
                            mx[2] = _max_292;
                        }
                        unsigned int m_j_86;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_86) : "r"(__as_u32(a_2[22])));
                        if (lane_0_1 == 22) {
                            unsigned int _max_293 = ((mx[2]) > (m_j_86) ? (mx[2]) : (m_j_86));
                            mx[2] = _max_293;
                        }
                        unsigned int m_j_87;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_87) : "r"(__as_u32(a_2[23])));
                        if (lane_0_1 == 23) {
                            unsigned int _max_294 = ((mx[2]) > (m_j_87) ? (mx[2]) : (m_j_87));
                            mx[2] = _max_294;
                        }
                        unsigned int m_j_88;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_88) : "r"(__as_u32(a_2[24])));
                        if (lane_0_1 == 24) {
                            unsigned int _max_295 = ((mx[2]) > (m_j_88) ? (mx[2]) : (m_j_88));
                            mx[2] = _max_295;
                        }
                        unsigned int m_j_89;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_89) : "r"(__as_u32(a_2[25])));
                        if (lane_0_1 == 25) {
                            unsigned int _max_296 = ((mx[2]) > (m_j_89) ? (mx[2]) : (m_j_89));
                            mx[2] = _max_296;
                        }
                        unsigned int m_j_90;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_90) : "r"(__as_u32(a_2[26])));
                        if (lane_0_1 == 26) {
                            unsigned int _max_297 = ((mx[2]) > (m_j_90) ? (mx[2]) : (m_j_90));
                            mx[2] = _max_297;
                        }
                        unsigned int m_j_91;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_91) : "r"(__as_u32(a_2[27])));
                        if (lane_0_1 == 27) {
                            unsigned int _max_298 = ((mx[2]) > (m_j_91) ? (mx[2]) : (m_j_91));
                            mx[2] = _max_298;
                        }
                        unsigned int m_j_92;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_92) : "r"(__as_u32(a_2[28])));
                        if (lane_0_1 == 28) {
                            unsigned int _max_299 = ((mx[2]) > (m_j_92) ? (mx[2]) : (m_j_92));
                            mx[2] = _max_299;
                        }
                        unsigned int m_j_93;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_93) : "r"(__as_u32(a_2[29])));
                        if (lane_0_1 == 29) {
                            unsigned int _max_300 = ((mx[2]) > (m_j_93) ? (mx[2]) : (m_j_93));
                            mx[2] = _max_300;
                        }
                        unsigned int m_j_94;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_94) : "r"(__as_u32(a_2[30])));
                        if (lane_0_1 == 30) {
                            unsigned int _max_301 = ((mx[2]) > (m_j_94) ? (mx[2]) : (m_j_94));
                            mx[2] = _max_301;
                        }
                        unsigned int m_j_95;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_95) : "r"(__as_u32(a_2[31])));
                        if (lane_0_1 == 31) {
                            unsigned int _max_302 = ((mx[2]) > (m_j_95) ? (mx[2]) : (m_j_95));
                            mx[2] = _max_302;
                        }
                    }
                }
                alignas(8) float a_3[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(a_3[0]), "=f"(a_3[1]), "=f"(a_3[2]), "=f"(a_3[3]), "=f"(a_3[4]), "=f"(a_3[5]), "=f"(a_3[6]), "=f"(a_3[7]), "=f"(a_3[8]), "=f"(a_3[9]), "=f"(a_3[10]), "=f"(a_3[11]), "=f"(a_3[12]), "=f"(a_3[13]), "=f"(a_3[14]), "=f"(a_3[15]), "=f"(a_3[16]), "=f"(a_3[17]), "=f"(a_3[18]), "=f"(a_3[19]), "=f"(a_3[20]), "=f"(a_3[21]), "=f"(a_3[22]), "=f"(a_3[23]), "=f"(a_3[24]), "=f"(a_3[25]), "=f"(a_3[26]), "=f"(a_3[27]), "=f"(a_3[28]), "=f"(a_3[29]), "=f"(a_3[30]), "=f"(a_3[31])
                    : "r"(tmem_tmem + lane_base_1 + 224));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(dkv_empty_addr + ((int)((unsigned int)(2 * (gc_1 + i_1)) % 2)) * 8), "r"(0) : "memory");
                if (vmask[3] != 0) {
                    float lm_3 = 0.0f;
                    int rj_96 = __shfl_sync(0xFFFFFFFF, roff[3], 0);
                    float sj_96 = __shfl_sync(0xFFFFFFFF, scale[3], 0);
                    float y_96 = a_3[0] * sj_96;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_96 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_96))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_303;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_303) : "f"(y_96));
                    a_3[0] = _abs_303;
                    float _max_304;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_304) : "f"(lm_3), "f"(a_3[0]));
                    lm_3 = _max_304;
                    int rj_97 = __shfl_sync(0xFFFFFFFF, roff[3], 1);
                    float sj_97 = __shfl_sync(0xFFFFFFFF, scale[3], 1);
                    float y_97 = a_3[1] * sj_97;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_97 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_97))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_305;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_305) : "f"(y_97));
                    a_3[1] = _abs_305;
                    float _max_306;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_306) : "f"(lm_3), "f"(a_3[1]));
                    lm_3 = _max_306;
                    int rj_98 = __shfl_sync(0xFFFFFFFF, roff[3], 2);
                    float sj_98 = __shfl_sync(0xFFFFFFFF, scale[3], 2);
                    float y_98 = a_3[2] * sj_98;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_98 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_98))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_307;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_307) : "f"(y_98));
                    a_3[2] = _abs_307;
                    float _max_308;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_308) : "f"(lm_3), "f"(a_3[2]));
                    lm_3 = _max_308;
                    int rj_99 = __shfl_sync(0xFFFFFFFF, roff[3], 3);
                    float sj_99 = __shfl_sync(0xFFFFFFFF, scale[3], 3);
                    float y_99 = a_3[3] * sj_99;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_99 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_99))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_309;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_309) : "f"(y_99));
                    a_3[3] = _abs_309;
                    float _max_310;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_310) : "f"(lm_3), "f"(a_3[3]));
                    lm_3 = _max_310;
                    int rj_100 = __shfl_sync(0xFFFFFFFF, roff[3], 4);
                    float sj_100 = __shfl_sync(0xFFFFFFFF, scale[3], 4);
                    float y_100 = a_3[4] * sj_100;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_100 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_100))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_311;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_311) : "f"(y_100));
                    a_3[4] = _abs_311;
                    float _max_312;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_312) : "f"(lm_3), "f"(a_3[4]));
                    lm_3 = _max_312;
                    int rj_101 = __shfl_sync(0xFFFFFFFF, roff[3], 5);
                    float sj_101 = __shfl_sync(0xFFFFFFFF, scale[3], 5);
                    float y_101 = a_3[5] * sj_101;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_101 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_101))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_313;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_313) : "f"(y_101));
                    a_3[5] = _abs_313;
                    float _max_314;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_314) : "f"(lm_3), "f"(a_3[5]));
                    lm_3 = _max_314;
                    int rj_102 = __shfl_sync(0xFFFFFFFF, roff[3], 6);
                    float sj_102 = __shfl_sync(0xFFFFFFFF, scale[3], 6);
                    float y_102 = a_3[6] * sj_102;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_102 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_102))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_315;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_315) : "f"(y_102));
                    a_3[6] = _abs_315;
                    float _max_316;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_316) : "f"(lm_3), "f"(a_3[6]));
                    lm_3 = _max_316;
                    int rj_103 = __shfl_sync(0xFFFFFFFF, roff[3], 7);
                    float sj_103 = __shfl_sync(0xFFFFFFFF, scale[3], 7);
                    float y_103 = a_3[7] * sj_103;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_103 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_103))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_317;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_317) : "f"(y_103));
                    a_3[7] = _abs_317;
                    float _max_318;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_318) : "f"(lm_3), "f"(a_3[7]));
                    lm_3 = _max_318;
                    int rj_104 = __shfl_sync(0xFFFFFFFF, roff[3], 8);
                    float sj_104 = __shfl_sync(0xFFFFFFFF, scale[3], 8);
                    float y_104 = a_3[8] * sj_104;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_104 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_104))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_319;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_319) : "f"(y_104));
                    a_3[8] = _abs_319;
                    float _max_320;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_320) : "f"(lm_3), "f"(a_3[8]));
                    lm_3 = _max_320;
                    int rj_105 = __shfl_sync(0xFFFFFFFF, roff[3], 9);
                    float sj_105 = __shfl_sync(0xFFFFFFFF, scale[3], 9);
                    float y_105 = a_3[9] * sj_105;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_105 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_105))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_321;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_321) : "f"(y_105));
                    a_3[9] = _abs_321;
                    float _max_322;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_322) : "f"(lm_3), "f"(a_3[9]));
                    lm_3 = _max_322;
                    int rj_106 = __shfl_sync(0xFFFFFFFF, roff[3], 10);
                    float sj_106 = __shfl_sync(0xFFFFFFFF, scale[3], 10);
                    float y_106 = a_3[10] * sj_106;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_106 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_106))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_323;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_323) : "f"(y_106));
                    a_3[10] = _abs_323;
                    float _max_324;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_324) : "f"(lm_3), "f"(a_3[10]));
                    lm_3 = _max_324;
                    int rj_107 = __shfl_sync(0xFFFFFFFF, roff[3], 11);
                    float sj_107 = __shfl_sync(0xFFFFFFFF, scale[3], 11);
                    float y_107 = a_3[11] * sj_107;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_107 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_107))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_325;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_325) : "f"(y_107));
                    a_3[11] = _abs_325;
                    float _max_326;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_326) : "f"(lm_3), "f"(a_3[11]));
                    lm_3 = _max_326;
                    int rj_108 = __shfl_sync(0xFFFFFFFF, roff[3], 12);
                    float sj_108 = __shfl_sync(0xFFFFFFFF, scale[3], 12);
                    float y_108 = a_3[12] * sj_108;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_108 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_108))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_327;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_327) : "f"(y_108));
                    a_3[12] = _abs_327;
                    float _max_328;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_328) : "f"(lm_3), "f"(a_3[12]));
                    lm_3 = _max_328;
                    int rj_109 = __shfl_sync(0xFFFFFFFF, roff[3], 13);
                    float sj_109 = __shfl_sync(0xFFFFFFFF, scale[3], 13);
                    float y_109 = a_3[13] * sj_109;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_109 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_109))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_329;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_329) : "f"(y_109));
                    a_3[13] = _abs_329;
                    float _max_330;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_330) : "f"(lm_3), "f"(a_3[13]));
                    lm_3 = _max_330;
                    int rj_110 = __shfl_sync(0xFFFFFFFF, roff[3], 14);
                    float sj_110 = __shfl_sync(0xFFFFFFFF, scale[3], 14);
                    float y_110 = a_3[14] * sj_110;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_110 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_110))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_331;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_331) : "f"(y_110));
                    a_3[14] = _abs_331;
                    float _max_332;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_332) : "f"(lm_3), "f"(a_3[14]));
                    lm_3 = _max_332;
                    int rj_111 = __shfl_sync(0xFFFFFFFF, roff[3], 15);
                    float sj_111 = __shfl_sync(0xFFFFFFFF, scale[3], 15);
                    float y_111 = a_3[15] * sj_111;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_111 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_111))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_333;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_333) : "f"(y_111));
                    a_3[15] = _abs_333;
                    float _max_334;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_334) : "f"(lm_3), "f"(a_3[15]));
                    lm_3 = _max_334;
                    int rj_112 = __shfl_sync(0xFFFFFFFF, roff[3], 16);
                    float sj_112 = __shfl_sync(0xFFFFFFFF, scale[3], 16);
                    float y_112 = a_3[16] * sj_112;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_112 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_112))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_335;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_335) : "f"(y_112));
                    a_3[16] = _abs_335;
                    float _max_336;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_336) : "f"(lm_3), "f"(a_3[16]));
                    lm_3 = _max_336;
                    int rj_113 = __shfl_sync(0xFFFFFFFF, roff[3], 17);
                    float sj_113 = __shfl_sync(0xFFFFFFFF, scale[3], 17);
                    float y_113 = a_3[17] * sj_113;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_113 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_113))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_337;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_337) : "f"(y_113));
                    a_3[17] = _abs_337;
                    float _max_338;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_338) : "f"(lm_3), "f"(a_3[17]));
                    lm_3 = _max_338;
                    int rj_114 = __shfl_sync(0xFFFFFFFF, roff[3], 18);
                    float sj_114 = __shfl_sync(0xFFFFFFFF, scale[3], 18);
                    float y_114 = a_3[18] * sj_114;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_114 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_114))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_339;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_339) : "f"(y_114));
                    a_3[18] = _abs_339;
                    float _max_340;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_340) : "f"(lm_3), "f"(a_3[18]));
                    lm_3 = _max_340;
                    int rj_115 = __shfl_sync(0xFFFFFFFF, roff[3], 19);
                    float sj_115 = __shfl_sync(0xFFFFFFFF, scale[3], 19);
                    float y_115 = a_3[19] * sj_115;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_115 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_115))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_341;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_341) : "f"(y_115));
                    a_3[19] = _abs_341;
                    float _max_342;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_342) : "f"(lm_3), "f"(a_3[19]));
                    lm_3 = _max_342;
                    int rj_116 = __shfl_sync(0xFFFFFFFF, roff[3], 20);
                    float sj_116 = __shfl_sync(0xFFFFFFFF, scale[3], 20);
                    float y_116 = a_3[20] * sj_116;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_116 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_116))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_343;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_343) : "f"(y_116));
                    a_3[20] = _abs_343;
                    float _max_344;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_344) : "f"(lm_3), "f"(a_3[20]));
                    lm_3 = _max_344;
                    int rj_117 = __shfl_sync(0xFFFFFFFF, roff[3], 21);
                    float sj_117 = __shfl_sync(0xFFFFFFFF, scale[3], 21);
                    float y_117 = a_3[21] * sj_117;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_117 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_117))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_345;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_345) : "f"(y_117));
                    a_3[21] = _abs_345;
                    float _max_346;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_346) : "f"(lm_3), "f"(a_3[21]));
                    lm_3 = _max_346;
                    int rj_118 = __shfl_sync(0xFFFFFFFF, roff[3], 22);
                    float sj_118 = __shfl_sync(0xFFFFFFFF, scale[3], 22);
                    float y_118 = a_3[22] * sj_118;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_118 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_118))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_347;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_347) : "f"(y_118));
                    a_3[22] = _abs_347;
                    float _max_348;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_348) : "f"(lm_3), "f"(a_3[22]));
                    lm_3 = _max_348;
                    int rj_119 = __shfl_sync(0xFFFFFFFF, roff[3], 23);
                    float sj_119 = __shfl_sync(0xFFFFFFFF, scale[3], 23);
                    float y_119 = a_3[23] * sj_119;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_119 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_119))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_349;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_349) : "f"(y_119));
                    a_3[23] = _abs_349;
                    float _max_350;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_350) : "f"(lm_3), "f"(a_3[23]));
                    lm_3 = _max_350;
                    int rj_120 = __shfl_sync(0xFFFFFFFF, roff[3], 24);
                    float sj_120 = __shfl_sync(0xFFFFFFFF, scale[3], 24);
                    float y_120 = a_3[24] * sj_120;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_120 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_120))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_351;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_351) : "f"(y_120));
                    a_3[24] = _abs_351;
                    float _max_352;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_352) : "f"(lm_3), "f"(a_3[24]));
                    lm_3 = _max_352;
                    int rj_121 = __shfl_sync(0xFFFFFFFF, roff[3], 25);
                    float sj_121 = __shfl_sync(0xFFFFFFFF, scale[3], 25);
                    float y_121 = a_3[25] * sj_121;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_121 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_121))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_353;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_353) : "f"(y_121));
                    a_3[25] = _abs_353;
                    float _max_354;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_354) : "f"(lm_3), "f"(a_3[25]));
                    lm_3 = _max_354;
                    int rj_122 = __shfl_sync(0xFFFFFFFF, roff[3], 26);
                    float sj_122 = __shfl_sync(0xFFFFFFFF, scale[3], 26);
                    float y_122 = a_3[26] * sj_122;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_122 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_122))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_355;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_355) : "f"(y_122));
                    a_3[26] = _abs_355;
                    float _max_356;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_356) : "f"(lm_3), "f"(a_3[26]));
                    lm_3 = _max_356;
                    int rj_123 = __shfl_sync(0xFFFFFFFF, roff[3], 27);
                    float sj_123 = __shfl_sync(0xFFFFFFFF, scale[3], 27);
                    float y_123 = a_3[27] * sj_123;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_123 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_123))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_357;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_357) : "f"(y_123));
                    a_3[27] = _abs_357;
                    float _max_358;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_358) : "f"(lm_3), "f"(a_3[27]));
                    lm_3 = _max_358;
                    int rj_124 = __shfl_sync(0xFFFFFFFF, roff[3], 28);
                    float sj_124 = __shfl_sync(0xFFFFFFFF, scale[3], 28);
                    float y_124 = a_3[28] * sj_124;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_124 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_124))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_359;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_359) : "f"(y_124));
                    a_3[28] = _abs_359;
                    float _max_360;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_360) : "f"(lm_3), "f"(a_3[28]));
                    lm_3 = _max_360;
                    int rj_125 = __shfl_sync(0xFFFFFFFF, roff[3], 29);
                    float sj_125 = __shfl_sync(0xFFFFFFFF, scale[3], 29);
                    float y_125 = a_3[29] * sj_125;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_125 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_125))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_361;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_361) : "f"(y_125));
                    a_3[29] = _abs_361;
                    float _max_362;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_362) : "f"(lm_3), "f"(a_3[29]));
                    lm_3 = _max_362;
                    int rj_126 = __shfl_sync(0xFFFFFFFF, roff[3], 30);
                    float sj_126 = __shfl_sync(0xFFFFFFFF, scale[3], 30);
                    float y_126 = a_3[30] * sj_126;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_126 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_126))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_363;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_363) : "f"(y_126));
                    a_3[30] = _abs_363;
                    float _max_364;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_364) : "f"(lm_3), "f"(a_3[30]));
                    lm_3 = _max_364;
                    int rj_127 = __shfl_sync(0xFFFFFFFF, roff[3], 31);
                    float sj_127 = __shfl_sync(0xFFFFFFFF, scale[3], 31);
                    float y_127 = a_3[31] * sj_127;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_127 + dcol)))), "r"(static_cast<int>(__float2int_rn(y_127))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_365;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_365) : "f"(y_127));
                    a_3[31] = _abs_365;
                    float _max_366;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_366) : "f"(lm_3), "f"(a_3[31]));
                    lm_3 = _max_366;
                    unsigned int _warp_redux_367;
                    asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_367) : "r"(__as_u32(lm_3)));
                    if (_warp_redux_367 >= thr_w[3]) {
                        unsigned int m_j_96;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_96) : "r"(__as_u32(a_3[0])));
                        if (lane_0_1 == 0) {
                            unsigned int _max_368 = ((mx[3]) > (m_j_96) ? (mx[3]) : (m_j_96));
                            mx[3] = _max_368;
                        }
                        unsigned int m_j_97;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_97) : "r"(__as_u32(a_3[1])));
                        if (lane_0_1 == 1) {
                            unsigned int _max_369 = ((mx[3]) > (m_j_97) ? (mx[3]) : (m_j_97));
                            mx[3] = _max_369;
                        }
                        unsigned int m_j_98;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_98) : "r"(__as_u32(a_3[2])));
                        if (lane_0_1 == 2) {
                            unsigned int _max_370 = ((mx[3]) > (m_j_98) ? (mx[3]) : (m_j_98));
                            mx[3] = _max_370;
                        }
                        unsigned int m_j_99;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_99) : "r"(__as_u32(a_3[3])));
                        if (lane_0_1 == 3) {
                            unsigned int _max_371 = ((mx[3]) > (m_j_99) ? (mx[3]) : (m_j_99));
                            mx[3] = _max_371;
                        }
                        unsigned int m_j_100;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_100) : "r"(__as_u32(a_3[4])));
                        if (lane_0_1 == 4) {
                            unsigned int _max_372 = ((mx[3]) > (m_j_100) ? (mx[3]) : (m_j_100));
                            mx[3] = _max_372;
                        }
                        unsigned int m_j_101;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_101) : "r"(__as_u32(a_3[5])));
                        if (lane_0_1 == 5) {
                            unsigned int _max_373 = ((mx[3]) > (m_j_101) ? (mx[3]) : (m_j_101));
                            mx[3] = _max_373;
                        }
                        unsigned int m_j_102;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_102) : "r"(__as_u32(a_3[6])));
                        if (lane_0_1 == 6) {
                            unsigned int _max_374 = ((mx[3]) > (m_j_102) ? (mx[3]) : (m_j_102));
                            mx[3] = _max_374;
                        }
                        unsigned int m_j_103;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_103) : "r"(__as_u32(a_3[7])));
                        if (lane_0_1 == 7) {
                            unsigned int _max_375 = ((mx[3]) > (m_j_103) ? (mx[3]) : (m_j_103));
                            mx[3] = _max_375;
                        }
                        unsigned int m_j_104;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_104) : "r"(__as_u32(a_3[8])));
                        if (lane_0_1 == 8) {
                            unsigned int _max_376 = ((mx[3]) > (m_j_104) ? (mx[3]) : (m_j_104));
                            mx[3] = _max_376;
                        }
                        unsigned int m_j_105;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_105) : "r"(__as_u32(a_3[9])));
                        if (lane_0_1 == 9) {
                            unsigned int _max_377 = ((mx[3]) > (m_j_105) ? (mx[3]) : (m_j_105));
                            mx[3] = _max_377;
                        }
                        unsigned int m_j_106;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_106) : "r"(__as_u32(a_3[10])));
                        if (lane_0_1 == 10) {
                            unsigned int _max_378 = ((mx[3]) > (m_j_106) ? (mx[3]) : (m_j_106));
                            mx[3] = _max_378;
                        }
                        unsigned int m_j_107;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_107) : "r"(__as_u32(a_3[11])));
                        if (lane_0_1 == 11) {
                            unsigned int _max_379 = ((mx[3]) > (m_j_107) ? (mx[3]) : (m_j_107));
                            mx[3] = _max_379;
                        }
                        unsigned int m_j_108;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_108) : "r"(__as_u32(a_3[12])));
                        if (lane_0_1 == 12) {
                            unsigned int _max_380 = ((mx[3]) > (m_j_108) ? (mx[3]) : (m_j_108));
                            mx[3] = _max_380;
                        }
                        unsigned int m_j_109;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_109) : "r"(__as_u32(a_3[13])));
                        if (lane_0_1 == 13) {
                            unsigned int _max_381 = ((mx[3]) > (m_j_109) ? (mx[3]) : (m_j_109));
                            mx[3] = _max_381;
                        }
                        unsigned int m_j_110;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_110) : "r"(__as_u32(a_3[14])));
                        if (lane_0_1 == 14) {
                            unsigned int _max_382 = ((mx[3]) > (m_j_110) ? (mx[3]) : (m_j_110));
                            mx[3] = _max_382;
                        }
                        unsigned int m_j_111;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_111) : "r"(__as_u32(a_3[15])));
                        if (lane_0_1 == 15) {
                            unsigned int _max_383 = ((mx[3]) > (m_j_111) ? (mx[3]) : (m_j_111));
                            mx[3] = _max_383;
                        }
                        unsigned int m_j_112;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_112) : "r"(__as_u32(a_3[16])));
                        if (lane_0_1 == 16) {
                            unsigned int _max_384 = ((mx[3]) > (m_j_112) ? (mx[3]) : (m_j_112));
                            mx[3] = _max_384;
                        }
                        unsigned int m_j_113;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_113) : "r"(__as_u32(a_3[17])));
                        if (lane_0_1 == 17) {
                            unsigned int _max_385 = ((mx[3]) > (m_j_113) ? (mx[3]) : (m_j_113));
                            mx[3] = _max_385;
                        }
                        unsigned int m_j_114;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_114) : "r"(__as_u32(a_3[18])));
                        if (lane_0_1 == 18) {
                            unsigned int _max_386 = ((mx[3]) > (m_j_114) ? (mx[3]) : (m_j_114));
                            mx[3] = _max_386;
                        }
                        unsigned int m_j_115;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_115) : "r"(__as_u32(a_3[19])));
                        if (lane_0_1 == 19) {
                            unsigned int _max_387 = ((mx[3]) > (m_j_115) ? (mx[3]) : (m_j_115));
                            mx[3] = _max_387;
                        }
                        unsigned int m_j_116;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_116) : "r"(__as_u32(a_3[20])));
                        if (lane_0_1 == 20) {
                            unsigned int _max_388 = ((mx[3]) > (m_j_116) ? (mx[3]) : (m_j_116));
                            mx[3] = _max_388;
                        }
                        unsigned int m_j_117;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_117) : "r"(__as_u32(a_3[21])));
                        if (lane_0_1 == 21) {
                            unsigned int _max_389 = ((mx[3]) > (m_j_117) ? (mx[3]) : (m_j_117));
                            mx[3] = _max_389;
                        }
                        unsigned int m_j_118;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_118) : "r"(__as_u32(a_3[22])));
                        if (lane_0_1 == 22) {
                            unsigned int _max_390 = ((mx[3]) > (m_j_118) ? (mx[3]) : (m_j_118));
                            mx[3] = _max_390;
                        }
                        unsigned int m_j_119;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_119) : "r"(__as_u32(a_3[23])));
                        if (lane_0_1 == 23) {
                            unsigned int _max_391 = ((mx[3]) > (m_j_119) ? (mx[3]) : (m_j_119));
                            mx[3] = _max_391;
                        }
                        unsigned int m_j_120;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_120) : "r"(__as_u32(a_3[24])));
                        if (lane_0_1 == 24) {
                            unsigned int _max_392 = ((mx[3]) > (m_j_120) ? (mx[3]) : (m_j_120));
                            mx[3] = _max_392;
                        }
                        unsigned int m_j_121;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_121) : "r"(__as_u32(a_3[25])));
                        if (lane_0_1 == 25) {
                            unsigned int _max_393 = ((mx[3]) > (m_j_121) ? (mx[3]) : (m_j_121));
                            mx[3] = _max_393;
                        }
                        unsigned int m_j_122;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_122) : "r"(__as_u32(a_3[26])));
                        if (lane_0_1 == 26) {
                            unsigned int _max_394 = ((mx[3]) > (m_j_122) ? (mx[3]) : (m_j_122));
                            mx[3] = _max_394;
                        }
                        unsigned int m_j_123;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_123) : "r"(__as_u32(a_3[27])));
                        if (lane_0_1 == 27) {
                            unsigned int _max_395 = ((mx[3]) > (m_j_123) ? (mx[3]) : (m_j_123));
                            mx[3] = _max_395;
                        }
                        unsigned int m_j_124;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_124) : "r"(__as_u32(a_3[28])));
                        if (lane_0_1 == 28) {
                            unsigned int _max_396 = ((mx[3]) > (m_j_124) ? (mx[3]) : (m_j_124));
                            mx[3] = _max_396;
                        }
                        unsigned int m_j_125;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_125) : "r"(__as_u32(a_3[29])));
                        if (lane_0_1 == 29) {
                            unsigned int _max_397 = ((mx[3]) > (m_j_125) ? (mx[3]) : (m_j_125));
                            mx[3] = _max_397;
                        }
                        unsigned int m_j_126;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_126) : "r"(__as_u32(a_3[30])));
                        if (lane_0_1 == 30) {
                            unsigned int _max_398 = ((mx[3]) > (m_j_126) ? (mx[3]) : (m_j_126));
                            mx[3] = _max_398;
                        }
                        unsigned int m_j_127;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_127) : "r"(__as_u32(a_3[31])));
                        if (lane_0_1 == 31) {
                            unsigned int _max_399 = ((mx[3]) > (m_j_127) ? (mx[3]) : (m_j_127));
                            mx[3] = _max_399;
                        }
                    }
                }
                int _stage_dkv_full_1 = (int)((unsigned int)(2 * (gc_1 + i_1) + 1) % 2);
                int _parity_dkv_full_1 = (int)((unsigned int)(2 * (gc_1 + i_1) + 1) / 2 % 2);
                mbarrier_wait(dkv_full_addr + (_stage_dkv_full_1) * 8, _parity_dkv_full_1);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) float a_4[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(a_4[0]), "=f"(a_4[1]), "=f"(a_4[2]), "=f"(a_4[3]), "=f"(a_4[4]), "=f"(a_4[5]), "=f"(a_4[6]), "=f"(a_4[7]), "=f"(a_4[8]), "=f"(a_4[9]), "=f"(a_4[10]), "=f"(a_4[11]), "=f"(a_4[12]), "=f"(a_4[13]), "=f"(a_4[14]), "=f"(a_4[15]), "=f"(a_4[16]), "=f"(a_4[17]), "=f"(a_4[18]), "=f"(a_4[19]), "=f"(a_4[20]), "=f"(a_4[21]), "=f"(a_4[22]), "=f"(a_4[23]), "=f"(a_4[24]), "=f"(a_4[25]), "=f"(a_4[26]), "=f"(a_4[27]), "=f"(a_4[28]), "=f"(a_4[29]), "=f"(a_4[30]), "=f"(a_4[31])
                    : "r"(tmem_tmem + lane_base_1 + 256));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (vmask[0] != 0) {
                    float lm_4 = 0.0f;
                    int rj_128 = __shfl_sync(0xFFFFFFFF, roff[0], 0);
                    float sj_128 = __shfl_sync(0xFFFFFFFF, scale[0], 0);
                    float y_128 = a_4[0] * sj_128;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_128 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_128))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_400;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_400) : "f"(y_128));
                    a_4[0] = _abs_400;
                    float _max_401;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_401) : "f"(lm_4), "f"(a_4[0]));
                    lm_4 = _max_401;
                    int rj_129 = __shfl_sync(0xFFFFFFFF, roff[0], 1);
                    float sj_129 = __shfl_sync(0xFFFFFFFF, scale[0], 1);
                    float y_129 = a_4[1] * sj_129;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_129 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_129))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_402;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_402) : "f"(y_129));
                    a_4[1] = _abs_402;
                    float _max_403;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_403) : "f"(lm_4), "f"(a_4[1]));
                    lm_4 = _max_403;
                    int rj_130 = __shfl_sync(0xFFFFFFFF, roff[0], 2);
                    float sj_130 = __shfl_sync(0xFFFFFFFF, scale[0], 2);
                    float y_130 = a_4[2] * sj_130;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_130 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_130))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_404;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_404) : "f"(y_130));
                    a_4[2] = _abs_404;
                    float _max_405;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_405) : "f"(lm_4), "f"(a_4[2]));
                    lm_4 = _max_405;
                    int rj_131 = __shfl_sync(0xFFFFFFFF, roff[0], 3);
                    float sj_131 = __shfl_sync(0xFFFFFFFF, scale[0], 3);
                    float y_131 = a_4[3] * sj_131;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_131 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_131))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_406;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_406) : "f"(y_131));
                    a_4[3] = _abs_406;
                    float _max_407;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_407) : "f"(lm_4), "f"(a_4[3]));
                    lm_4 = _max_407;
                    int rj_132 = __shfl_sync(0xFFFFFFFF, roff[0], 4);
                    float sj_132 = __shfl_sync(0xFFFFFFFF, scale[0], 4);
                    float y_132 = a_4[4] * sj_132;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_132 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_132))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_408;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_408) : "f"(y_132));
                    a_4[4] = _abs_408;
                    float _max_409;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_409) : "f"(lm_4), "f"(a_4[4]));
                    lm_4 = _max_409;
                    int rj_133 = __shfl_sync(0xFFFFFFFF, roff[0], 5);
                    float sj_133 = __shfl_sync(0xFFFFFFFF, scale[0], 5);
                    float y_133 = a_4[5] * sj_133;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_133 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_133))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_410;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_410) : "f"(y_133));
                    a_4[5] = _abs_410;
                    float _max_411;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_411) : "f"(lm_4), "f"(a_4[5]));
                    lm_4 = _max_411;
                    int rj_134 = __shfl_sync(0xFFFFFFFF, roff[0], 6);
                    float sj_134 = __shfl_sync(0xFFFFFFFF, scale[0], 6);
                    float y_134 = a_4[6] * sj_134;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_134 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_134))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_412;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_412) : "f"(y_134));
                    a_4[6] = _abs_412;
                    float _max_413;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_413) : "f"(lm_4), "f"(a_4[6]));
                    lm_4 = _max_413;
                    int rj_135 = __shfl_sync(0xFFFFFFFF, roff[0], 7);
                    float sj_135 = __shfl_sync(0xFFFFFFFF, scale[0], 7);
                    float y_135 = a_4[7] * sj_135;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_135 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_135))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_414;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_414) : "f"(y_135));
                    a_4[7] = _abs_414;
                    float _max_415;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_415) : "f"(lm_4), "f"(a_4[7]));
                    lm_4 = _max_415;
                    int rj_136 = __shfl_sync(0xFFFFFFFF, roff[0], 8);
                    float sj_136 = __shfl_sync(0xFFFFFFFF, scale[0], 8);
                    float y_136 = a_4[8] * sj_136;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_136 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_136))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_416;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_416) : "f"(y_136));
                    a_4[8] = _abs_416;
                    float _max_417;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_417) : "f"(lm_4), "f"(a_4[8]));
                    lm_4 = _max_417;
                    int rj_137 = __shfl_sync(0xFFFFFFFF, roff[0], 9);
                    float sj_137 = __shfl_sync(0xFFFFFFFF, scale[0], 9);
                    float y_137 = a_4[9] * sj_137;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_137 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_137))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_418;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_418) : "f"(y_137));
                    a_4[9] = _abs_418;
                    float _max_419;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_419) : "f"(lm_4), "f"(a_4[9]));
                    lm_4 = _max_419;
                    int rj_138 = __shfl_sync(0xFFFFFFFF, roff[0], 10);
                    float sj_138 = __shfl_sync(0xFFFFFFFF, scale[0], 10);
                    float y_138 = a_4[10] * sj_138;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_138 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_138))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_420;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_420) : "f"(y_138));
                    a_4[10] = _abs_420;
                    float _max_421;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_421) : "f"(lm_4), "f"(a_4[10]));
                    lm_4 = _max_421;
                    int rj_139 = __shfl_sync(0xFFFFFFFF, roff[0], 11);
                    float sj_139 = __shfl_sync(0xFFFFFFFF, scale[0], 11);
                    float y_139 = a_4[11] * sj_139;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_139 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_139))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_422;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_422) : "f"(y_139));
                    a_4[11] = _abs_422;
                    float _max_423;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_423) : "f"(lm_4), "f"(a_4[11]));
                    lm_4 = _max_423;
                    int rj_140 = __shfl_sync(0xFFFFFFFF, roff[0], 12);
                    float sj_140 = __shfl_sync(0xFFFFFFFF, scale[0], 12);
                    float y_140 = a_4[12] * sj_140;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_140 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_140))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_424;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_424) : "f"(y_140));
                    a_4[12] = _abs_424;
                    float _max_425;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_425) : "f"(lm_4), "f"(a_4[12]));
                    lm_4 = _max_425;
                    int rj_141 = __shfl_sync(0xFFFFFFFF, roff[0], 13);
                    float sj_141 = __shfl_sync(0xFFFFFFFF, scale[0], 13);
                    float y_141 = a_4[13] * sj_141;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_141 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_141))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_426;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_426) : "f"(y_141));
                    a_4[13] = _abs_426;
                    float _max_427;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_427) : "f"(lm_4), "f"(a_4[13]));
                    lm_4 = _max_427;
                    int rj_142 = __shfl_sync(0xFFFFFFFF, roff[0], 14);
                    float sj_142 = __shfl_sync(0xFFFFFFFF, scale[0], 14);
                    float y_142 = a_4[14] * sj_142;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_142 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_142))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_428;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_428) : "f"(y_142));
                    a_4[14] = _abs_428;
                    float _max_429;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_429) : "f"(lm_4), "f"(a_4[14]));
                    lm_4 = _max_429;
                    int rj_143 = __shfl_sync(0xFFFFFFFF, roff[0], 15);
                    float sj_143 = __shfl_sync(0xFFFFFFFF, scale[0], 15);
                    float y_143 = a_4[15] * sj_143;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_143 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_143))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_430;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_430) : "f"(y_143));
                    a_4[15] = _abs_430;
                    float _max_431;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_431) : "f"(lm_4), "f"(a_4[15]));
                    lm_4 = _max_431;
                    int rj_144 = __shfl_sync(0xFFFFFFFF, roff[0], 16);
                    float sj_144 = __shfl_sync(0xFFFFFFFF, scale[0], 16);
                    float y_144 = a_4[16] * sj_144;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_144 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_144))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_432;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_432) : "f"(y_144));
                    a_4[16] = _abs_432;
                    float _max_433;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_433) : "f"(lm_4), "f"(a_4[16]));
                    lm_4 = _max_433;
                    int rj_145 = __shfl_sync(0xFFFFFFFF, roff[0], 17);
                    float sj_145 = __shfl_sync(0xFFFFFFFF, scale[0], 17);
                    float y_145 = a_4[17] * sj_145;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_145 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_145))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_434;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_434) : "f"(y_145));
                    a_4[17] = _abs_434;
                    float _max_435;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_435) : "f"(lm_4), "f"(a_4[17]));
                    lm_4 = _max_435;
                    int rj_146 = __shfl_sync(0xFFFFFFFF, roff[0], 18);
                    float sj_146 = __shfl_sync(0xFFFFFFFF, scale[0], 18);
                    float y_146 = a_4[18] * sj_146;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_146 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_146))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_436;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_436) : "f"(y_146));
                    a_4[18] = _abs_436;
                    float _max_437;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_437) : "f"(lm_4), "f"(a_4[18]));
                    lm_4 = _max_437;
                    int rj_147 = __shfl_sync(0xFFFFFFFF, roff[0], 19);
                    float sj_147 = __shfl_sync(0xFFFFFFFF, scale[0], 19);
                    float y_147 = a_4[19] * sj_147;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_147 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_147))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_438;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_438) : "f"(y_147));
                    a_4[19] = _abs_438;
                    float _max_439;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_439) : "f"(lm_4), "f"(a_4[19]));
                    lm_4 = _max_439;
                    int rj_148 = __shfl_sync(0xFFFFFFFF, roff[0], 20);
                    float sj_148 = __shfl_sync(0xFFFFFFFF, scale[0], 20);
                    float y_148 = a_4[20] * sj_148;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_148 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_148))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_440;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_440) : "f"(y_148));
                    a_4[20] = _abs_440;
                    float _max_441;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_441) : "f"(lm_4), "f"(a_4[20]));
                    lm_4 = _max_441;
                    int rj_149 = __shfl_sync(0xFFFFFFFF, roff[0], 21);
                    float sj_149 = __shfl_sync(0xFFFFFFFF, scale[0], 21);
                    float y_149 = a_4[21] * sj_149;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_149 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_149))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_442;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_442) : "f"(y_149));
                    a_4[21] = _abs_442;
                    float _max_443;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_443) : "f"(lm_4), "f"(a_4[21]));
                    lm_4 = _max_443;
                    int rj_150 = __shfl_sync(0xFFFFFFFF, roff[0], 22);
                    float sj_150 = __shfl_sync(0xFFFFFFFF, scale[0], 22);
                    float y_150 = a_4[22] * sj_150;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_150 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_150))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_444;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_444) : "f"(y_150));
                    a_4[22] = _abs_444;
                    float _max_445;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_445) : "f"(lm_4), "f"(a_4[22]));
                    lm_4 = _max_445;
                    int rj_151 = __shfl_sync(0xFFFFFFFF, roff[0], 23);
                    float sj_151 = __shfl_sync(0xFFFFFFFF, scale[0], 23);
                    float y_151 = a_4[23] * sj_151;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_151 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_151))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_446;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_446) : "f"(y_151));
                    a_4[23] = _abs_446;
                    float _max_447;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_447) : "f"(lm_4), "f"(a_4[23]));
                    lm_4 = _max_447;
                    int rj_152 = __shfl_sync(0xFFFFFFFF, roff[0], 24);
                    float sj_152 = __shfl_sync(0xFFFFFFFF, scale[0], 24);
                    float y_152 = a_4[24] * sj_152;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_152 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_152))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_448;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_448) : "f"(y_152));
                    a_4[24] = _abs_448;
                    float _max_449;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_449) : "f"(lm_4), "f"(a_4[24]));
                    lm_4 = _max_449;
                    int rj_153 = __shfl_sync(0xFFFFFFFF, roff[0], 25);
                    float sj_153 = __shfl_sync(0xFFFFFFFF, scale[0], 25);
                    float y_153 = a_4[25] * sj_153;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_153 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_153))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_450;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_450) : "f"(y_153));
                    a_4[25] = _abs_450;
                    float _max_451;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_451) : "f"(lm_4), "f"(a_4[25]));
                    lm_4 = _max_451;
                    int rj_154 = __shfl_sync(0xFFFFFFFF, roff[0], 26);
                    float sj_154 = __shfl_sync(0xFFFFFFFF, scale[0], 26);
                    float y_154 = a_4[26] * sj_154;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_154 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_154))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_452;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_452) : "f"(y_154));
                    a_4[26] = _abs_452;
                    float _max_453;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_453) : "f"(lm_4), "f"(a_4[26]));
                    lm_4 = _max_453;
                    int rj_155 = __shfl_sync(0xFFFFFFFF, roff[0], 27);
                    float sj_155 = __shfl_sync(0xFFFFFFFF, scale[0], 27);
                    float y_155 = a_4[27] * sj_155;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_155 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_155))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_454;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_454) : "f"(y_155));
                    a_4[27] = _abs_454;
                    float _max_455;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_455) : "f"(lm_4), "f"(a_4[27]));
                    lm_4 = _max_455;
                    int rj_156 = __shfl_sync(0xFFFFFFFF, roff[0], 28);
                    float sj_156 = __shfl_sync(0xFFFFFFFF, scale[0], 28);
                    float y_156 = a_4[28] * sj_156;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_156 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_156))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_456;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_456) : "f"(y_156));
                    a_4[28] = _abs_456;
                    float _max_457;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_457) : "f"(lm_4), "f"(a_4[28]));
                    lm_4 = _max_457;
                    int rj_157 = __shfl_sync(0xFFFFFFFF, roff[0], 29);
                    float sj_157 = __shfl_sync(0xFFFFFFFF, scale[0], 29);
                    float y_157 = a_4[29] * sj_157;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_157 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_157))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_458;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_458) : "f"(y_157));
                    a_4[29] = _abs_458;
                    float _max_459;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_459) : "f"(lm_4), "f"(a_4[29]));
                    lm_4 = _max_459;
                    int rj_158 = __shfl_sync(0xFFFFFFFF, roff[0], 30);
                    float sj_158 = __shfl_sync(0xFFFFFFFF, scale[0], 30);
                    float y_158 = a_4[30] * sj_158;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_158 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_158))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_460;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_460) : "f"(y_158));
                    a_4[30] = _abs_460;
                    float _max_461;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_461) : "f"(lm_4), "f"(a_4[30]));
                    lm_4 = _max_461;
                    int rj_159 = __shfl_sync(0xFFFFFFFF, roff[0], 31);
                    float sj_159 = __shfl_sync(0xFFFFFFFF, scale[0], 31);
                    float y_159 = a_4[31] * sj_159;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_159 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_159))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_462;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_462) : "f"(y_159));
                    a_4[31] = _abs_462;
                    float _max_463;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_463) : "f"(lm_4), "f"(a_4[31]));
                    lm_4 = _max_463;
                    unsigned int _warp_redux_464;
                    asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_464) : "r"(__as_u32(lm_4)));
                    if (_warp_redux_464 >= thr_w[0]) {
                        unsigned int m_j_128;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_128) : "r"(__as_u32(a_4[0])));
                        if (lane_0_1 == 0) {
                            unsigned int _max_465 = ((mx[0]) > (m_j_128) ? (mx[0]) : (m_j_128));
                            mx[0] = _max_465;
                        }
                        unsigned int m_j_129;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_129) : "r"(__as_u32(a_4[1])));
                        if (lane_0_1 == 1) {
                            unsigned int _max_466 = ((mx[0]) > (m_j_129) ? (mx[0]) : (m_j_129));
                            mx[0] = _max_466;
                        }
                        unsigned int m_j_130;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_130) : "r"(__as_u32(a_4[2])));
                        if (lane_0_1 == 2) {
                            unsigned int _max_467 = ((mx[0]) > (m_j_130) ? (mx[0]) : (m_j_130));
                            mx[0] = _max_467;
                        }
                        unsigned int m_j_131;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_131) : "r"(__as_u32(a_4[3])));
                        if (lane_0_1 == 3) {
                            unsigned int _max_468 = ((mx[0]) > (m_j_131) ? (mx[0]) : (m_j_131));
                            mx[0] = _max_468;
                        }
                        unsigned int m_j_132;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_132) : "r"(__as_u32(a_4[4])));
                        if (lane_0_1 == 4) {
                            unsigned int _max_469 = ((mx[0]) > (m_j_132) ? (mx[0]) : (m_j_132));
                            mx[0] = _max_469;
                        }
                        unsigned int m_j_133;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_133) : "r"(__as_u32(a_4[5])));
                        if (lane_0_1 == 5) {
                            unsigned int _max_470 = ((mx[0]) > (m_j_133) ? (mx[0]) : (m_j_133));
                            mx[0] = _max_470;
                        }
                        unsigned int m_j_134;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_134) : "r"(__as_u32(a_4[6])));
                        if (lane_0_1 == 6) {
                            unsigned int _max_471 = ((mx[0]) > (m_j_134) ? (mx[0]) : (m_j_134));
                            mx[0] = _max_471;
                        }
                        unsigned int m_j_135;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_135) : "r"(__as_u32(a_4[7])));
                        if (lane_0_1 == 7) {
                            unsigned int _max_472 = ((mx[0]) > (m_j_135) ? (mx[0]) : (m_j_135));
                            mx[0] = _max_472;
                        }
                        unsigned int m_j_136;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_136) : "r"(__as_u32(a_4[8])));
                        if (lane_0_1 == 8) {
                            unsigned int _max_473 = ((mx[0]) > (m_j_136) ? (mx[0]) : (m_j_136));
                            mx[0] = _max_473;
                        }
                        unsigned int m_j_137;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_137) : "r"(__as_u32(a_4[9])));
                        if (lane_0_1 == 9) {
                            unsigned int _max_474 = ((mx[0]) > (m_j_137) ? (mx[0]) : (m_j_137));
                            mx[0] = _max_474;
                        }
                        unsigned int m_j_138;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_138) : "r"(__as_u32(a_4[10])));
                        if (lane_0_1 == 10) {
                            unsigned int _max_475 = ((mx[0]) > (m_j_138) ? (mx[0]) : (m_j_138));
                            mx[0] = _max_475;
                        }
                        unsigned int m_j_139;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_139) : "r"(__as_u32(a_4[11])));
                        if (lane_0_1 == 11) {
                            unsigned int _max_476 = ((mx[0]) > (m_j_139) ? (mx[0]) : (m_j_139));
                            mx[0] = _max_476;
                        }
                        unsigned int m_j_140;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_140) : "r"(__as_u32(a_4[12])));
                        if (lane_0_1 == 12) {
                            unsigned int _max_477 = ((mx[0]) > (m_j_140) ? (mx[0]) : (m_j_140));
                            mx[0] = _max_477;
                        }
                        unsigned int m_j_141;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_141) : "r"(__as_u32(a_4[13])));
                        if (lane_0_1 == 13) {
                            unsigned int _max_478 = ((mx[0]) > (m_j_141) ? (mx[0]) : (m_j_141));
                            mx[0] = _max_478;
                        }
                        unsigned int m_j_142;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_142) : "r"(__as_u32(a_4[14])));
                        if (lane_0_1 == 14) {
                            unsigned int _max_479 = ((mx[0]) > (m_j_142) ? (mx[0]) : (m_j_142));
                            mx[0] = _max_479;
                        }
                        unsigned int m_j_143;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_143) : "r"(__as_u32(a_4[15])));
                        if (lane_0_1 == 15) {
                            unsigned int _max_480 = ((mx[0]) > (m_j_143) ? (mx[0]) : (m_j_143));
                            mx[0] = _max_480;
                        }
                        unsigned int m_j_144;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_144) : "r"(__as_u32(a_4[16])));
                        if (lane_0_1 == 16) {
                            unsigned int _max_481 = ((mx[0]) > (m_j_144) ? (mx[0]) : (m_j_144));
                            mx[0] = _max_481;
                        }
                        unsigned int m_j_145;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_145) : "r"(__as_u32(a_4[17])));
                        if (lane_0_1 == 17) {
                            unsigned int _max_482 = ((mx[0]) > (m_j_145) ? (mx[0]) : (m_j_145));
                            mx[0] = _max_482;
                        }
                        unsigned int m_j_146;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_146) : "r"(__as_u32(a_4[18])));
                        if (lane_0_1 == 18) {
                            unsigned int _max_483 = ((mx[0]) > (m_j_146) ? (mx[0]) : (m_j_146));
                            mx[0] = _max_483;
                        }
                        unsigned int m_j_147;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_147) : "r"(__as_u32(a_4[19])));
                        if (lane_0_1 == 19) {
                            unsigned int _max_484 = ((mx[0]) > (m_j_147) ? (mx[0]) : (m_j_147));
                            mx[0] = _max_484;
                        }
                        unsigned int m_j_148;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_148) : "r"(__as_u32(a_4[20])));
                        if (lane_0_1 == 20) {
                            unsigned int _max_485 = ((mx[0]) > (m_j_148) ? (mx[0]) : (m_j_148));
                            mx[0] = _max_485;
                        }
                        unsigned int m_j_149;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_149) : "r"(__as_u32(a_4[21])));
                        if (lane_0_1 == 21) {
                            unsigned int _max_486 = ((mx[0]) > (m_j_149) ? (mx[0]) : (m_j_149));
                            mx[0] = _max_486;
                        }
                        unsigned int m_j_150;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_150) : "r"(__as_u32(a_4[22])));
                        if (lane_0_1 == 22) {
                            unsigned int _max_487 = ((mx[0]) > (m_j_150) ? (mx[0]) : (m_j_150));
                            mx[0] = _max_487;
                        }
                        unsigned int m_j_151;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_151) : "r"(__as_u32(a_4[23])));
                        if (lane_0_1 == 23) {
                            unsigned int _max_488 = ((mx[0]) > (m_j_151) ? (mx[0]) : (m_j_151));
                            mx[0] = _max_488;
                        }
                        unsigned int m_j_152;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_152) : "r"(__as_u32(a_4[24])));
                        if (lane_0_1 == 24) {
                            unsigned int _max_489 = ((mx[0]) > (m_j_152) ? (mx[0]) : (m_j_152));
                            mx[0] = _max_489;
                        }
                        unsigned int m_j_153;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_153) : "r"(__as_u32(a_4[25])));
                        if (lane_0_1 == 25) {
                            unsigned int _max_490 = ((mx[0]) > (m_j_153) ? (mx[0]) : (m_j_153));
                            mx[0] = _max_490;
                        }
                        unsigned int m_j_154;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_154) : "r"(__as_u32(a_4[26])));
                        if (lane_0_1 == 26) {
                            unsigned int _max_491 = ((mx[0]) > (m_j_154) ? (mx[0]) : (m_j_154));
                            mx[0] = _max_491;
                        }
                        unsigned int m_j_155;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_155) : "r"(__as_u32(a_4[27])));
                        if (lane_0_1 == 27) {
                            unsigned int _max_492 = ((mx[0]) > (m_j_155) ? (mx[0]) : (m_j_155));
                            mx[0] = _max_492;
                        }
                        unsigned int m_j_156;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_156) : "r"(__as_u32(a_4[28])));
                        if (lane_0_1 == 28) {
                            unsigned int _max_493 = ((mx[0]) > (m_j_156) ? (mx[0]) : (m_j_156));
                            mx[0] = _max_493;
                        }
                        unsigned int m_j_157;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_157) : "r"(__as_u32(a_4[29])));
                        if (lane_0_1 == 29) {
                            unsigned int _max_494 = ((mx[0]) > (m_j_157) ? (mx[0]) : (m_j_157));
                            mx[0] = _max_494;
                        }
                        unsigned int m_j_158;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_158) : "r"(__as_u32(a_4[30])));
                        if (lane_0_1 == 30) {
                            unsigned int _max_495 = ((mx[0]) > (m_j_158) ? (mx[0]) : (m_j_158));
                            mx[0] = _max_495;
                        }
                        unsigned int m_j_159;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_159) : "r"(__as_u32(a_4[31])));
                        if (lane_0_1 == 31) {
                            unsigned int _max_496 = ((mx[0]) > (m_j_159) ? (mx[0]) : (m_j_159));
                            mx[0] = _max_496;
                        }
                    }
                }
                alignas(8) float a_5[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(a_5[0]), "=f"(a_5[1]), "=f"(a_5[2]), "=f"(a_5[3]), "=f"(a_5[4]), "=f"(a_5[5]), "=f"(a_5[6]), "=f"(a_5[7]), "=f"(a_5[8]), "=f"(a_5[9]), "=f"(a_5[10]), "=f"(a_5[11]), "=f"(a_5[12]), "=f"(a_5[13]), "=f"(a_5[14]), "=f"(a_5[15]), "=f"(a_5[16]), "=f"(a_5[17]), "=f"(a_5[18]), "=f"(a_5[19]), "=f"(a_5[20]), "=f"(a_5[21]), "=f"(a_5[22]), "=f"(a_5[23]), "=f"(a_5[24]), "=f"(a_5[25]), "=f"(a_5[26]), "=f"(a_5[27]), "=f"(a_5[28]), "=f"(a_5[29]), "=f"(a_5[30]), "=f"(a_5[31])
                    : "r"(tmem_tmem + lane_base_1 + 288));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (vmask[1] != 0) {
                    float lm_5 = 0.0f;
                    int rj_160 = __shfl_sync(0xFFFFFFFF, roff[1], 0);
                    float sj_160 = __shfl_sync(0xFFFFFFFF, scale[1], 0);
                    float y_160 = a_5[0] * sj_160;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_160 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_160))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_497;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_497) : "f"(y_160));
                    a_5[0] = _abs_497;
                    float _max_498;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_498) : "f"(lm_5), "f"(a_5[0]));
                    lm_5 = _max_498;
                    int rj_161 = __shfl_sync(0xFFFFFFFF, roff[1], 1);
                    float sj_161 = __shfl_sync(0xFFFFFFFF, scale[1], 1);
                    float y_161 = a_5[1] * sj_161;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_161 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_161))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_499;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_499) : "f"(y_161));
                    a_5[1] = _abs_499;
                    float _max_500;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_500) : "f"(lm_5), "f"(a_5[1]));
                    lm_5 = _max_500;
                    int rj_162 = __shfl_sync(0xFFFFFFFF, roff[1], 2);
                    float sj_162 = __shfl_sync(0xFFFFFFFF, scale[1], 2);
                    float y_162 = a_5[2] * sj_162;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_162 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_162))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_501;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_501) : "f"(y_162));
                    a_5[2] = _abs_501;
                    float _max_502;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_502) : "f"(lm_5), "f"(a_5[2]));
                    lm_5 = _max_502;
                    int rj_163 = __shfl_sync(0xFFFFFFFF, roff[1], 3);
                    float sj_163 = __shfl_sync(0xFFFFFFFF, scale[1], 3);
                    float y_163 = a_5[3] * sj_163;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_163 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_163))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_503;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_503) : "f"(y_163));
                    a_5[3] = _abs_503;
                    float _max_504;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_504) : "f"(lm_5), "f"(a_5[3]));
                    lm_5 = _max_504;
                    int rj_164 = __shfl_sync(0xFFFFFFFF, roff[1], 4);
                    float sj_164 = __shfl_sync(0xFFFFFFFF, scale[1], 4);
                    float y_164 = a_5[4] * sj_164;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_164 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_164))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_505;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_505) : "f"(y_164));
                    a_5[4] = _abs_505;
                    float _max_506;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_506) : "f"(lm_5), "f"(a_5[4]));
                    lm_5 = _max_506;
                    int rj_165 = __shfl_sync(0xFFFFFFFF, roff[1], 5);
                    float sj_165 = __shfl_sync(0xFFFFFFFF, scale[1], 5);
                    float y_165 = a_5[5] * sj_165;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_165 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_165))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_507;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_507) : "f"(y_165));
                    a_5[5] = _abs_507;
                    float _max_508;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_508) : "f"(lm_5), "f"(a_5[5]));
                    lm_5 = _max_508;
                    int rj_166 = __shfl_sync(0xFFFFFFFF, roff[1], 6);
                    float sj_166 = __shfl_sync(0xFFFFFFFF, scale[1], 6);
                    float y_166 = a_5[6] * sj_166;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_166 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_166))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_509;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_509) : "f"(y_166));
                    a_5[6] = _abs_509;
                    float _max_510;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_510) : "f"(lm_5), "f"(a_5[6]));
                    lm_5 = _max_510;
                    int rj_167 = __shfl_sync(0xFFFFFFFF, roff[1], 7);
                    float sj_167 = __shfl_sync(0xFFFFFFFF, scale[1], 7);
                    float y_167 = a_5[7] * sj_167;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_167 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_167))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_511;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_511) : "f"(y_167));
                    a_5[7] = _abs_511;
                    float _max_512;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_512) : "f"(lm_5), "f"(a_5[7]));
                    lm_5 = _max_512;
                    int rj_168 = __shfl_sync(0xFFFFFFFF, roff[1], 8);
                    float sj_168 = __shfl_sync(0xFFFFFFFF, scale[1], 8);
                    float y_168 = a_5[8] * sj_168;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_168 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_168))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_513;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_513) : "f"(y_168));
                    a_5[8] = _abs_513;
                    float _max_514;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_514) : "f"(lm_5), "f"(a_5[8]));
                    lm_5 = _max_514;
                    int rj_169 = __shfl_sync(0xFFFFFFFF, roff[1], 9);
                    float sj_169 = __shfl_sync(0xFFFFFFFF, scale[1], 9);
                    float y_169 = a_5[9] * sj_169;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_169 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_169))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_515;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_515) : "f"(y_169));
                    a_5[9] = _abs_515;
                    float _max_516;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_516) : "f"(lm_5), "f"(a_5[9]));
                    lm_5 = _max_516;
                    int rj_170 = __shfl_sync(0xFFFFFFFF, roff[1], 10);
                    float sj_170 = __shfl_sync(0xFFFFFFFF, scale[1], 10);
                    float y_170 = a_5[10] * sj_170;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_170 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_170))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_517;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_517) : "f"(y_170));
                    a_5[10] = _abs_517;
                    float _max_518;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_518) : "f"(lm_5), "f"(a_5[10]));
                    lm_5 = _max_518;
                    int rj_171 = __shfl_sync(0xFFFFFFFF, roff[1], 11);
                    float sj_171 = __shfl_sync(0xFFFFFFFF, scale[1], 11);
                    float y_171 = a_5[11] * sj_171;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_171 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_171))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_519;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_519) : "f"(y_171));
                    a_5[11] = _abs_519;
                    float _max_520;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_520) : "f"(lm_5), "f"(a_5[11]));
                    lm_5 = _max_520;
                    int rj_172 = __shfl_sync(0xFFFFFFFF, roff[1], 12);
                    float sj_172 = __shfl_sync(0xFFFFFFFF, scale[1], 12);
                    float y_172 = a_5[12] * sj_172;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_172 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_172))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_521;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_521) : "f"(y_172));
                    a_5[12] = _abs_521;
                    float _max_522;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_522) : "f"(lm_5), "f"(a_5[12]));
                    lm_5 = _max_522;
                    int rj_173 = __shfl_sync(0xFFFFFFFF, roff[1], 13);
                    float sj_173 = __shfl_sync(0xFFFFFFFF, scale[1], 13);
                    float y_173 = a_5[13] * sj_173;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_173 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_173))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_523;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_523) : "f"(y_173));
                    a_5[13] = _abs_523;
                    float _max_524;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_524) : "f"(lm_5), "f"(a_5[13]));
                    lm_5 = _max_524;
                    int rj_174 = __shfl_sync(0xFFFFFFFF, roff[1], 14);
                    float sj_174 = __shfl_sync(0xFFFFFFFF, scale[1], 14);
                    float y_174 = a_5[14] * sj_174;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_174 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_174))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_525;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_525) : "f"(y_174));
                    a_5[14] = _abs_525;
                    float _max_526;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_526) : "f"(lm_5), "f"(a_5[14]));
                    lm_5 = _max_526;
                    int rj_175 = __shfl_sync(0xFFFFFFFF, roff[1], 15);
                    float sj_175 = __shfl_sync(0xFFFFFFFF, scale[1], 15);
                    float y_175 = a_5[15] * sj_175;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_175 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_175))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_527;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_527) : "f"(y_175));
                    a_5[15] = _abs_527;
                    float _max_528;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_528) : "f"(lm_5), "f"(a_5[15]));
                    lm_5 = _max_528;
                    int rj_176 = __shfl_sync(0xFFFFFFFF, roff[1], 16);
                    float sj_176 = __shfl_sync(0xFFFFFFFF, scale[1], 16);
                    float y_176 = a_5[16] * sj_176;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_176 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_176))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_529;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_529) : "f"(y_176));
                    a_5[16] = _abs_529;
                    float _max_530;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_530) : "f"(lm_5), "f"(a_5[16]));
                    lm_5 = _max_530;
                    int rj_177 = __shfl_sync(0xFFFFFFFF, roff[1], 17);
                    float sj_177 = __shfl_sync(0xFFFFFFFF, scale[1], 17);
                    float y_177 = a_5[17] * sj_177;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_177 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_177))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_531;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_531) : "f"(y_177));
                    a_5[17] = _abs_531;
                    float _max_532;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_532) : "f"(lm_5), "f"(a_5[17]));
                    lm_5 = _max_532;
                    int rj_178 = __shfl_sync(0xFFFFFFFF, roff[1], 18);
                    float sj_178 = __shfl_sync(0xFFFFFFFF, scale[1], 18);
                    float y_178 = a_5[18] * sj_178;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_178 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_178))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_533;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_533) : "f"(y_178));
                    a_5[18] = _abs_533;
                    float _max_534;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_534) : "f"(lm_5), "f"(a_5[18]));
                    lm_5 = _max_534;
                    int rj_179 = __shfl_sync(0xFFFFFFFF, roff[1], 19);
                    float sj_179 = __shfl_sync(0xFFFFFFFF, scale[1], 19);
                    float y_179 = a_5[19] * sj_179;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_179 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_179))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_535;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_535) : "f"(y_179));
                    a_5[19] = _abs_535;
                    float _max_536;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_536) : "f"(lm_5), "f"(a_5[19]));
                    lm_5 = _max_536;
                    int rj_180 = __shfl_sync(0xFFFFFFFF, roff[1], 20);
                    float sj_180 = __shfl_sync(0xFFFFFFFF, scale[1], 20);
                    float y_180 = a_5[20] * sj_180;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_180 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_180))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_537;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_537) : "f"(y_180));
                    a_5[20] = _abs_537;
                    float _max_538;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_538) : "f"(lm_5), "f"(a_5[20]));
                    lm_5 = _max_538;
                    int rj_181 = __shfl_sync(0xFFFFFFFF, roff[1], 21);
                    float sj_181 = __shfl_sync(0xFFFFFFFF, scale[1], 21);
                    float y_181 = a_5[21] * sj_181;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_181 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_181))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_539;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_539) : "f"(y_181));
                    a_5[21] = _abs_539;
                    float _max_540;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_540) : "f"(lm_5), "f"(a_5[21]));
                    lm_5 = _max_540;
                    int rj_182 = __shfl_sync(0xFFFFFFFF, roff[1], 22);
                    float sj_182 = __shfl_sync(0xFFFFFFFF, scale[1], 22);
                    float y_182 = a_5[22] * sj_182;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_182 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_182))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_541;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_541) : "f"(y_182));
                    a_5[22] = _abs_541;
                    float _max_542;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_542) : "f"(lm_5), "f"(a_5[22]));
                    lm_5 = _max_542;
                    int rj_183 = __shfl_sync(0xFFFFFFFF, roff[1], 23);
                    float sj_183 = __shfl_sync(0xFFFFFFFF, scale[1], 23);
                    float y_183 = a_5[23] * sj_183;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_183 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_183))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_543;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_543) : "f"(y_183));
                    a_5[23] = _abs_543;
                    float _max_544;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_544) : "f"(lm_5), "f"(a_5[23]));
                    lm_5 = _max_544;
                    int rj_184 = __shfl_sync(0xFFFFFFFF, roff[1], 24);
                    float sj_184 = __shfl_sync(0xFFFFFFFF, scale[1], 24);
                    float y_184 = a_5[24] * sj_184;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_184 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_184))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_545;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_545) : "f"(y_184));
                    a_5[24] = _abs_545;
                    float _max_546;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_546) : "f"(lm_5), "f"(a_5[24]));
                    lm_5 = _max_546;
                    int rj_185 = __shfl_sync(0xFFFFFFFF, roff[1], 25);
                    float sj_185 = __shfl_sync(0xFFFFFFFF, scale[1], 25);
                    float y_185 = a_5[25] * sj_185;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_185 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_185))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_547;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_547) : "f"(y_185));
                    a_5[25] = _abs_547;
                    float _max_548;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_548) : "f"(lm_5), "f"(a_5[25]));
                    lm_5 = _max_548;
                    int rj_186 = __shfl_sync(0xFFFFFFFF, roff[1], 26);
                    float sj_186 = __shfl_sync(0xFFFFFFFF, scale[1], 26);
                    float y_186 = a_5[26] * sj_186;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_186 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_186))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_549;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_549) : "f"(y_186));
                    a_5[26] = _abs_549;
                    float _max_550;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_550) : "f"(lm_5), "f"(a_5[26]));
                    lm_5 = _max_550;
                    int rj_187 = __shfl_sync(0xFFFFFFFF, roff[1], 27);
                    float sj_187 = __shfl_sync(0xFFFFFFFF, scale[1], 27);
                    float y_187 = a_5[27] * sj_187;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_187 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_187))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_551;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_551) : "f"(y_187));
                    a_5[27] = _abs_551;
                    float _max_552;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_552) : "f"(lm_5), "f"(a_5[27]));
                    lm_5 = _max_552;
                    int rj_188 = __shfl_sync(0xFFFFFFFF, roff[1], 28);
                    float sj_188 = __shfl_sync(0xFFFFFFFF, scale[1], 28);
                    float y_188 = a_5[28] * sj_188;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_188 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_188))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_553;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_553) : "f"(y_188));
                    a_5[28] = _abs_553;
                    float _max_554;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_554) : "f"(lm_5), "f"(a_5[28]));
                    lm_5 = _max_554;
                    int rj_189 = __shfl_sync(0xFFFFFFFF, roff[1], 29);
                    float sj_189 = __shfl_sync(0xFFFFFFFF, scale[1], 29);
                    float y_189 = a_5[29] * sj_189;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_189 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_189))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_555;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_555) : "f"(y_189));
                    a_5[29] = _abs_555;
                    float _max_556;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_556) : "f"(lm_5), "f"(a_5[29]));
                    lm_5 = _max_556;
                    int rj_190 = __shfl_sync(0xFFFFFFFF, roff[1], 30);
                    float sj_190 = __shfl_sync(0xFFFFFFFF, scale[1], 30);
                    float y_190 = a_5[30] * sj_190;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_190 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_190))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_557;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_557) : "f"(y_190));
                    a_5[30] = _abs_557;
                    float _max_558;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_558) : "f"(lm_5), "f"(a_5[30]));
                    lm_5 = _max_558;
                    int rj_191 = __shfl_sync(0xFFFFFFFF, roff[1], 31);
                    float sj_191 = __shfl_sync(0xFFFFFFFF, scale[1], 31);
                    float y_191 = a_5[31] * sj_191;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_191 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_191))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_559;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_559) : "f"(y_191));
                    a_5[31] = _abs_559;
                    float _max_560;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_560) : "f"(lm_5), "f"(a_5[31]));
                    lm_5 = _max_560;
                    unsigned int _warp_redux_561;
                    asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_561) : "r"(__as_u32(lm_5)));
                    if (_warp_redux_561 >= thr_w[1]) {
                        unsigned int m_j_160;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_160) : "r"(__as_u32(a_5[0])));
                        if (lane_0_1 == 0) {
                            unsigned int _max_562 = ((mx[1]) > (m_j_160) ? (mx[1]) : (m_j_160));
                            mx[1] = _max_562;
                        }
                        unsigned int m_j_161;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_161) : "r"(__as_u32(a_5[1])));
                        if (lane_0_1 == 1) {
                            unsigned int _max_563 = ((mx[1]) > (m_j_161) ? (mx[1]) : (m_j_161));
                            mx[1] = _max_563;
                        }
                        unsigned int m_j_162;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_162) : "r"(__as_u32(a_5[2])));
                        if (lane_0_1 == 2) {
                            unsigned int _max_564 = ((mx[1]) > (m_j_162) ? (mx[1]) : (m_j_162));
                            mx[1] = _max_564;
                        }
                        unsigned int m_j_163;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_163) : "r"(__as_u32(a_5[3])));
                        if (lane_0_1 == 3) {
                            unsigned int _max_565 = ((mx[1]) > (m_j_163) ? (mx[1]) : (m_j_163));
                            mx[1] = _max_565;
                        }
                        unsigned int m_j_164;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_164) : "r"(__as_u32(a_5[4])));
                        if (lane_0_1 == 4) {
                            unsigned int _max_566 = ((mx[1]) > (m_j_164) ? (mx[1]) : (m_j_164));
                            mx[1] = _max_566;
                        }
                        unsigned int m_j_165;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_165) : "r"(__as_u32(a_5[5])));
                        if (lane_0_1 == 5) {
                            unsigned int _max_567 = ((mx[1]) > (m_j_165) ? (mx[1]) : (m_j_165));
                            mx[1] = _max_567;
                        }
                        unsigned int m_j_166;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_166) : "r"(__as_u32(a_5[6])));
                        if (lane_0_1 == 6) {
                            unsigned int _max_568 = ((mx[1]) > (m_j_166) ? (mx[1]) : (m_j_166));
                            mx[1] = _max_568;
                        }
                        unsigned int m_j_167;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_167) : "r"(__as_u32(a_5[7])));
                        if (lane_0_1 == 7) {
                            unsigned int _max_569 = ((mx[1]) > (m_j_167) ? (mx[1]) : (m_j_167));
                            mx[1] = _max_569;
                        }
                        unsigned int m_j_168;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_168) : "r"(__as_u32(a_5[8])));
                        if (lane_0_1 == 8) {
                            unsigned int _max_570 = ((mx[1]) > (m_j_168) ? (mx[1]) : (m_j_168));
                            mx[1] = _max_570;
                        }
                        unsigned int m_j_169;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_169) : "r"(__as_u32(a_5[9])));
                        if (lane_0_1 == 9) {
                            unsigned int _max_571 = ((mx[1]) > (m_j_169) ? (mx[1]) : (m_j_169));
                            mx[1] = _max_571;
                        }
                        unsigned int m_j_170;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_170) : "r"(__as_u32(a_5[10])));
                        if (lane_0_1 == 10) {
                            unsigned int _max_572 = ((mx[1]) > (m_j_170) ? (mx[1]) : (m_j_170));
                            mx[1] = _max_572;
                        }
                        unsigned int m_j_171;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_171) : "r"(__as_u32(a_5[11])));
                        if (lane_0_1 == 11) {
                            unsigned int _max_573 = ((mx[1]) > (m_j_171) ? (mx[1]) : (m_j_171));
                            mx[1] = _max_573;
                        }
                        unsigned int m_j_172;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_172) : "r"(__as_u32(a_5[12])));
                        if (lane_0_1 == 12) {
                            unsigned int _max_574 = ((mx[1]) > (m_j_172) ? (mx[1]) : (m_j_172));
                            mx[1] = _max_574;
                        }
                        unsigned int m_j_173;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_173) : "r"(__as_u32(a_5[13])));
                        if (lane_0_1 == 13) {
                            unsigned int _max_575 = ((mx[1]) > (m_j_173) ? (mx[1]) : (m_j_173));
                            mx[1] = _max_575;
                        }
                        unsigned int m_j_174;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_174) : "r"(__as_u32(a_5[14])));
                        if (lane_0_1 == 14) {
                            unsigned int _max_576 = ((mx[1]) > (m_j_174) ? (mx[1]) : (m_j_174));
                            mx[1] = _max_576;
                        }
                        unsigned int m_j_175;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_175) : "r"(__as_u32(a_5[15])));
                        if (lane_0_1 == 15) {
                            unsigned int _max_577 = ((mx[1]) > (m_j_175) ? (mx[1]) : (m_j_175));
                            mx[1] = _max_577;
                        }
                        unsigned int m_j_176;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_176) : "r"(__as_u32(a_5[16])));
                        if (lane_0_1 == 16) {
                            unsigned int _max_578 = ((mx[1]) > (m_j_176) ? (mx[1]) : (m_j_176));
                            mx[1] = _max_578;
                        }
                        unsigned int m_j_177;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_177) : "r"(__as_u32(a_5[17])));
                        if (lane_0_1 == 17) {
                            unsigned int _max_579 = ((mx[1]) > (m_j_177) ? (mx[1]) : (m_j_177));
                            mx[1] = _max_579;
                        }
                        unsigned int m_j_178;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_178) : "r"(__as_u32(a_5[18])));
                        if (lane_0_1 == 18) {
                            unsigned int _max_580 = ((mx[1]) > (m_j_178) ? (mx[1]) : (m_j_178));
                            mx[1] = _max_580;
                        }
                        unsigned int m_j_179;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_179) : "r"(__as_u32(a_5[19])));
                        if (lane_0_1 == 19) {
                            unsigned int _max_581 = ((mx[1]) > (m_j_179) ? (mx[1]) : (m_j_179));
                            mx[1] = _max_581;
                        }
                        unsigned int m_j_180;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_180) : "r"(__as_u32(a_5[20])));
                        if (lane_0_1 == 20) {
                            unsigned int _max_582 = ((mx[1]) > (m_j_180) ? (mx[1]) : (m_j_180));
                            mx[1] = _max_582;
                        }
                        unsigned int m_j_181;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_181) : "r"(__as_u32(a_5[21])));
                        if (lane_0_1 == 21) {
                            unsigned int _max_583 = ((mx[1]) > (m_j_181) ? (mx[1]) : (m_j_181));
                            mx[1] = _max_583;
                        }
                        unsigned int m_j_182;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_182) : "r"(__as_u32(a_5[22])));
                        if (lane_0_1 == 22) {
                            unsigned int _max_584 = ((mx[1]) > (m_j_182) ? (mx[1]) : (m_j_182));
                            mx[1] = _max_584;
                        }
                        unsigned int m_j_183;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_183) : "r"(__as_u32(a_5[23])));
                        if (lane_0_1 == 23) {
                            unsigned int _max_585 = ((mx[1]) > (m_j_183) ? (mx[1]) : (m_j_183));
                            mx[1] = _max_585;
                        }
                        unsigned int m_j_184;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_184) : "r"(__as_u32(a_5[24])));
                        if (lane_0_1 == 24) {
                            unsigned int _max_586 = ((mx[1]) > (m_j_184) ? (mx[1]) : (m_j_184));
                            mx[1] = _max_586;
                        }
                        unsigned int m_j_185;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_185) : "r"(__as_u32(a_5[25])));
                        if (lane_0_1 == 25) {
                            unsigned int _max_587 = ((mx[1]) > (m_j_185) ? (mx[1]) : (m_j_185));
                            mx[1] = _max_587;
                        }
                        unsigned int m_j_186;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_186) : "r"(__as_u32(a_5[26])));
                        if (lane_0_1 == 26) {
                            unsigned int _max_588 = ((mx[1]) > (m_j_186) ? (mx[1]) : (m_j_186));
                            mx[1] = _max_588;
                        }
                        unsigned int m_j_187;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_187) : "r"(__as_u32(a_5[27])));
                        if (lane_0_1 == 27) {
                            unsigned int _max_589 = ((mx[1]) > (m_j_187) ? (mx[1]) : (m_j_187));
                            mx[1] = _max_589;
                        }
                        unsigned int m_j_188;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_188) : "r"(__as_u32(a_5[28])));
                        if (lane_0_1 == 28) {
                            unsigned int _max_590 = ((mx[1]) > (m_j_188) ? (mx[1]) : (m_j_188));
                            mx[1] = _max_590;
                        }
                        unsigned int m_j_189;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_189) : "r"(__as_u32(a_5[29])));
                        if (lane_0_1 == 29) {
                            unsigned int _max_591 = ((mx[1]) > (m_j_189) ? (mx[1]) : (m_j_189));
                            mx[1] = _max_591;
                        }
                        unsigned int m_j_190;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_190) : "r"(__as_u32(a_5[30])));
                        if (lane_0_1 == 30) {
                            unsigned int _max_592 = ((mx[1]) > (m_j_190) ? (mx[1]) : (m_j_190));
                            mx[1] = _max_592;
                        }
                        unsigned int m_j_191;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_191) : "r"(__as_u32(a_5[31])));
                        if (lane_0_1 == 31) {
                            unsigned int _max_593 = ((mx[1]) > (m_j_191) ? (mx[1]) : (m_j_191));
                            mx[1] = _max_593;
                        }
                    }
                }
                alignas(8) float a_6[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(a_6[0]), "=f"(a_6[1]), "=f"(a_6[2]), "=f"(a_6[3]), "=f"(a_6[4]), "=f"(a_6[5]), "=f"(a_6[6]), "=f"(a_6[7]), "=f"(a_6[8]), "=f"(a_6[9]), "=f"(a_6[10]), "=f"(a_6[11]), "=f"(a_6[12]), "=f"(a_6[13]), "=f"(a_6[14]), "=f"(a_6[15]), "=f"(a_6[16]), "=f"(a_6[17]), "=f"(a_6[18]), "=f"(a_6[19]), "=f"(a_6[20]), "=f"(a_6[21]), "=f"(a_6[22]), "=f"(a_6[23]), "=f"(a_6[24]), "=f"(a_6[25]), "=f"(a_6[26]), "=f"(a_6[27]), "=f"(a_6[28]), "=f"(a_6[29]), "=f"(a_6[30]), "=f"(a_6[31])
                    : "r"(tmem_tmem + lane_base_1 + 320));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (vmask[2] != 0) {
                    float lm_6 = 0.0f;
                    int rj_192 = __shfl_sync(0xFFFFFFFF, roff[2], 0);
                    float sj_192 = __shfl_sync(0xFFFFFFFF, scale[2], 0);
                    float y_192 = a_6[0] * sj_192;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_192 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_192))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_594;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_594) : "f"(y_192));
                    a_6[0] = _abs_594;
                    float _max_595;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_595) : "f"(lm_6), "f"(a_6[0]));
                    lm_6 = _max_595;
                    int rj_193 = __shfl_sync(0xFFFFFFFF, roff[2], 1);
                    float sj_193 = __shfl_sync(0xFFFFFFFF, scale[2], 1);
                    float y_193 = a_6[1] * sj_193;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_193 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_193))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_596;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_596) : "f"(y_193));
                    a_6[1] = _abs_596;
                    float _max_597;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_597) : "f"(lm_6), "f"(a_6[1]));
                    lm_6 = _max_597;
                    int rj_194 = __shfl_sync(0xFFFFFFFF, roff[2], 2);
                    float sj_194 = __shfl_sync(0xFFFFFFFF, scale[2], 2);
                    float y_194 = a_6[2] * sj_194;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_194 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_194))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_598;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_598) : "f"(y_194));
                    a_6[2] = _abs_598;
                    float _max_599;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_599) : "f"(lm_6), "f"(a_6[2]));
                    lm_6 = _max_599;
                    int rj_195 = __shfl_sync(0xFFFFFFFF, roff[2], 3);
                    float sj_195 = __shfl_sync(0xFFFFFFFF, scale[2], 3);
                    float y_195 = a_6[3] * sj_195;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_195 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_195))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_600;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_600) : "f"(y_195));
                    a_6[3] = _abs_600;
                    float _max_601;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_601) : "f"(lm_6), "f"(a_6[3]));
                    lm_6 = _max_601;
                    int rj_196 = __shfl_sync(0xFFFFFFFF, roff[2], 4);
                    float sj_196 = __shfl_sync(0xFFFFFFFF, scale[2], 4);
                    float y_196 = a_6[4] * sj_196;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_196 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_196))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_602;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_602) : "f"(y_196));
                    a_6[4] = _abs_602;
                    float _max_603;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_603) : "f"(lm_6), "f"(a_6[4]));
                    lm_6 = _max_603;
                    int rj_197 = __shfl_sync(0xFFFFFFFF, roff[2], 5);
                    float sj_197 = __shfl_sync(0xFFFFFFFF, scale[2], 5);
                    float y_197 = a_6[5] * sj_197;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_197 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_197))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_604;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_604) : "f"(y_197));
                    a_6[5] = _abs_604;
                    float _max_605;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_605) : "f"(lm_6), "f"(a_6[5]));
                    lm_6 = _max_605;
                    int rj_198 = __shfl_sync(0xFFFFFFFF, roff[2], 6);
                    float sj_198 = __shfl_sync(0xFFFFFFFF, scale[2], 6);
                    float y_198 = a_6[6] * sj_198;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_198 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_198))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_606;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_606) : "f"(y_198));
                    a_6[6] = _abs_606;
                    float _max_607;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_607) : "f"(lm_6), "f"(a_6[6]));
                    lm_6 = _max_607;
                    int rj_199 = __shfl_sync(0xFFFFFFFF, roff[2], 7);
                    float sj_199 = __shfl_sync(0xFFFFFFFF, scale[2], 7);
                    float y_199 = a_6[7] * sj_199;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_199 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_199))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_608;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_608) : "f"(y_199));
                    a_6[7] = _abs_608;
                    float _max_609;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_609) : "f"(lm_6), "f"(a_6[7]));
                    lm_6 = _max_609;
                    int rj_200 = __shfl_sync(0xFFFFFFFF, roff[2], 8);
                    float sj_200 = __shfl_sync(0xFFFFFFFF, scale[2], 8);
                    float y_200 = a_6[8] * sj_200;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_200 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_200))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_610;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_610) : "f"(y_200));
                    a_6[8] = _abs_610;
                    float _max_611;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_611) : "f"(lm_6), "f"(a_6[8]));
                    lm_6 = _max_611;
                    int rj_201 = __shfl_sync(0xFFFFFFFF, roff[2], 9);
                    float sj_201 = __shfl_sync(0xFFFFFFFF, scale[2], 9);
                    float y_201 = a_6[9] * sj_201;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_201 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_201))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_612;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_612) : "f"(y_201));
                    a_6[9] = _abs_612;
                    float _max_613;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_613) : "f"(lm_6), "f"(a_6[9]));
                    lm_6 = _max_613;
                    int rj_202 = __shfl_sync(0xFFFFFFFF, roff[2], 10);
                    float sj_202 = __shfl_sync(0xFFFFFFFF, scale[2], 10);
                    float y_202 = a_6[10] * sj_202;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_202 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_202))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_614;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_614) : "f"(y_202));
                    a_6[10] = _abs_614;
                    float _max_615;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_615) : "f"(lm_6), "f"(a_6[10]));
                    lm_6 = _max_615;
                    int rj_203 = __shfl_sync(0xFFFFFFFF, roff[2], 11);
                    float sj_203 = __shfl_sync(0xFFFFFFFF, scale[2], 11);
                    float y_203 = a_6[11] * sj_203;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_203 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_203))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_616;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_616) : "f"(y_203));
                    a_6[11] = _abs_616;
                    float _max_617;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_617) : "f"(lm_6), "f"(a_6[11]));
                    lm_6 = _max_617;
                    int rj_204 = __shfl_sync(0xFFFFFFFF, roff[2], 12);
                    float sj_204 = __shfl_sync(0xFFFFFFFF, scale[2], 12);
                    float y_204 = a_6[12] * sj_204;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_204 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_204))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_618;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_618) : "f"(y_204));
                    a_6[12] = _abs_618;
                    float _max_619;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_619) : "f"(lm_6), "f"(a_6[12]));
                    lm_6 = _max_619;
                    int rj_205 = __shfl_sync(0xFFFFFFFF, roff[2], 13);
                    float sj_205 = __shfl_sync(0xFFFFFFFF, scale[2], 13);
                    float y_205 = a_6[13] * sj_205;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_205 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_205))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_620;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_620) : "f"(y_205));
                    a_6[13] = _abs_620;
                    float _max_621;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_621) : "f"(lm_6), "f"(a_6[13]));
                    lm_6 = _max_621;
                    int rj_206 = __shfl_sync(0xFFFFFFFF, roff[2], 14);
                    float sj_206 = __shfl_sync(0xFFFFFFFF, scale[2], 14);
                    float y_206 = a_6[14] * sj_206;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_206 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_206))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_622;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_622) : "f"(y_206));
                    a_6[14] = _abs_622;
                    float _max_623;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_623) : "f"(lm_6), "f"(a_6[14]));
                    lm_6 = _max_623;
                    int rj_207 = __shfl_sync(0xFFFFFFFF, roff[2], 15);
                    float sj_207 = __shfl_sync(0xFFFFFFFF, scale[2], 15);
                    float y_207 = a_6[15] * sj_207;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_207 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_207))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_624;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_624) : "f"(y_207));
                    a_6[15] = _abs_624;
                    float _max_625;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_625) : "f"(lm_6), "f"(a_6[15]));
                    lm_6 = _max_625;
                    int rj_208 = __shfl_sync(0xFFFFFFFF, roff[2], 16);
                    float sj_208 = __shfl_sync(0xFFFFFFFF, scale[2], 16);
                    float y_208 = a_6[16] * sj_208;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_208 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_208))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_626;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_626) : "f"(y_208));
                    a_6[16] = _abs_626;
                    float _max_627;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_627) : "f"(lm_6), "f"(a_6[16]));
                    lm_6 = _max_627;
                    int rj_209 = __shfl_sync(0xFFFFFFFF, roff[2], 17);
                    float sj_209 = __shfl_sync(0xFFFFFFFF, scale[2], 17);
                    float y_209 = a_6[17] * sj_209;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_209 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_209))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_628;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_628) : "f"(y_209));
                    a_6[17] = _abs_628;
                    float _max_629;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_629) : "f"(lm_6), "f"(a_6[17]));
                    lm_6 = _max_629;
                    int rj_210 = __shfl_sync(0xFFFFFFFF, roff[2], 18);
                    float sj_210 = __shfl_sync(0xFFFFFFFF, scale[2], 18);
                    float y_210 = a_6[18] * sj_210;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_210 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_210))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_630;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_630) : "f"(y_210));
                    a_6[18] = _abs_630;
                    float _max_631;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_631) : "f"(lm_6), "f"(a_6[18]));
                    lm_6 = _max_631;
                    int rj_211 = __shfl_sync(0xFFFFFFFF, roff[2], 19);
                    float sj_211 = __shfl_sync(0xFFFFFFFF, scale[2], 19);
                    float y_211 = a_6[19] * sj_211;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_211 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_211))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_632;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_632) : "f"(y_211));
                    a_6[19] = _abs_632;
                    float _max_633;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_633) : "f"(lm_6), "f"(a_6[19]));
                    lm_6 = _max_633;
                    int rj_212 = __shfl_sync(0xFFFFFFFF, roff[2], 20);
                    float sj_212 = __shfl_sync(0xFFFFFFFF, scale[2], 20);
                    float y_212 = a_6[20] * sj_212;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_212 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_212))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_634;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_634) : "f"(y_212));
                    a_6[20] = _abs_634;
                    float _max_635;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_635) : "f"(lm_6), "f"(a_6[20]));
                    lm_6 = _max_635;
                    int rj_213 = __shfl_sync(0xFFFFFFFF, roff[2], 21);
                    float sj_213 = __shfl_sync(0xFFFFFFFF, scale[2], 21);
                    float y_213 = a_6[21] * sj_213;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_213 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_213))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_636;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_636) : "f"(y_213));
                    a_6[21] = _abs_636;
                    float _max_637;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_637) : "f"(lm_6), "f"(a_6[21]));
                    lm_6 = _max_637;
                    int rj_214 = __shfl_sync(0xFFFFFFFF, roff[2], 22);
                    float sj_214 = __shfl_sync(0xFFFFFFFF, scale[2], 22);
                    float y_214 = a_6[22] * sj_214;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_214 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_214))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_638;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_638) : "f"(y_214));
                    a_6[22] = _abs_638;
                    float _max_639;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_639) : "f"(lm_6), "f"(a_6[22]));
                    lm_6 = _max_639;
                    int rj_215 = __shfl_sync(0xFFFFFFFF, roff[2], 23);
                    float sj_215 = __shfl_sync(0xFFFFFFFF, scale[2], 23);
                    float y_215 = a_6[23] * sj_215;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_215 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_215))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_640;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_640) : "f"(y_215));
                    a_6[23] = _abs_640;
                    float _max_641;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_641) : "f"(lm_6), "f"(a_6[23]));
                    lm_6 = _max_641;
                    int rj_216 = __shfl_sync(0xFFFFFFFF, roff[2], 24);
                    float sj_216 = __shfl_sync(0xFFFFFFFF, scale[2], 24);
                    float y_216 = a_6[24] * sj_216;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_216 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_216))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_642;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_642) : "f"(y_216));
                    a_6[24] = _abs_642;
                    float _max_643;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_643) : "f"(lm_6), "f"(a_6[24]));
                    lm_6 = _max_643;
                    int rj_217 = __shfl_sync(0xFFFFFFFF, roff[2], 25);
                    float sj_217 = __shfl_sync(0xFFFFFFFF, scale[2], 25);
                    float y_217 = a_6[25] * sj_217;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_217 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_217))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_644;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_644) : "f"(y_217));
                    a_6[25] = _abs_644;
                    float _max_645;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_645) : "f"(lm_6), "f"(a_6[25]));
                    lm_6 = _max_645;
                    int rj_218 = __shfl_sync(0xFFFFFFFF, roff[2], 26);
                    float sj_218 = __shfl_sync(0xFFFFFFFF, scale[2], 26);
                    float y_218 = a_6[26] * sj_218;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_218 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_218))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_646;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_646) : "f"(y_218));
                    a_6[26] = _abs_646;
                    float _max_647;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_647) : "f"(lm_6), "f"(a_6[26]));
                    lm_6 = _max_647;
                    int rj_219 = __shfl_sync(0xFFFFFFFF, roff[2], 27);
                    float sj_219 = __shfl_sync(0xFFFFFFFF, scale[2], 27);
                    float y_219 = a_6[27] * sj_219;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_219 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_219))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_648;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_648) : "f"(y_219));
                    a_6[27] = _abs_648;
                    float _max_649;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_649) : "f"(lm_6), "f"(a_6[27]));
                    lm_6 = _max_649;
                    int rj_220 = __shfl_sync(0xFFFFFFFF, roff[2], 28);
                    float sj_220 = __shfl_sync(0xFFFFFFFF, scale[2], 28);
                    float y_220 = a_6[28] * sj_220;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_220 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_220))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_650;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_650) : "f"(y_220));
                    a_6[28] = _abs_650;
                    float _max_651;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_651) : "f"(lm_6), "f"(a_6[28]));
                    lm_6 = _max_651;
                    int rj_221 = __shfl_sync(0xFFFFFFFF, roff[2], 29);
                    float sj_221 = __shfl_sync(0xFFFFFFFF, scale[2], 29);
                    float y_221 = a_6[29] * sj_221;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_221 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_221))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_652;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_652) : "f"(y_221));
                    a_6[29] = _abs_652;
                    float _max_653;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_653) : "f"(lm_6), "f"(a_6[29]));
                    lm_6 = _max_653;
                    int rj_222 = __shfl_sync(0xFFFFFFFF, roff[2], 30);
                    float sj_222 = __shfl_sync(0xFFFFFFFF, scale[2], 30);
                    float y_222 = a_6[30] * sj_222;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_222 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_222))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_654;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_654) : "f"(y_222));
                    a_6[30] = _abs_654;
                    float _max_655;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_655) : "f"(lm_6), "f"(a_6[30]));
                    lm_6 = _max_655;
                    int rj_223 = __shfl_sync(0xFFFFFFFF, roff[2], 31);
                    float sj_223 = __shfl_sync(0xFFFFFFFF, scale[2], 31);
                    float y_223 = a_6[31] * sj_223;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_223 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_223))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_656;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_656) : "f"(y_223));
                    a_6[31] = _abs_656;
                    float _max_657;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_657) : "f"(lm_6), "f"(a_6[31]));
                    lm_6 = _max_657;
                    unsigned int _warp_redux_658;
                    asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_658) : "r"(__as_u32(lm_6)));
                    if (_warp_redux_658 >= thr_w[2]) {
                        unsigned int m_j_192;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_192) : "r"(__as_u32(a_6[0])));
                        if (lane_0_1 == 0) {
                            unsigned int _max_659 = ((mx[2]) > (m_j_192) ? (mx[2]) : (m_j_192));
                            mx[2] = _max_659;
                        }
                        unsigned int m_j_193;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_193) : "r"(__as_u32(a_6[1])));
                        if (lane_0_1 == 1) {
                            unsigned int _max_660 = ((mx[2]) > (m_j_193) ? (mx[2]) : (m_j_193));
                            mx[2] = _max_660;
                        }
                        unsigned int m_j_194;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_194) : "r"(__as_u32(a_6[2])));
                        if (lane_0_1 == 2) {
                            unsigned int _max_661 = ((mx[2]) > (m_j_194) ? (mx[2]) : (m_j_194));
                            mx[2] = _max_661;
                        }
                        unsigned int m_j_195;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_195) : "r"(__as_u32(a_6[3])));
                        if (lane_0_1 == 3) {
                            unsigned int _max_662 = ((mx[2]) > (m_j_195) ? (mx[2]) : (m_j_195));
                            mx[2] = _max_662;
                        }
                        unsigned int m_j_196;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_196) : "r"(__as_u32(a_6[4])));
                        if (lane_0_1 == 4) {
                            unsigned int _max_663 = ((mx[2]) > (m_j_196) ? (mx[2]) : (m_j_196));
                            mx[2] = _max_663;
                        }
                        unsigned int m_j_197;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_197) : "r"(__as_u32(a_6[5])));
                        if (lane_0_1 == 5) {
                            unsigned int _max_664 = ((mx[2]) > (m_j_197) ? (mx[2]) : (m_j_197));
                            mx[2] = _max_664;
                        }
                        unsigned int m_j_198;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_198) : "r"(__as_u32(a_6[6])));
                        if (lane_0_1 == 6) {
                            unsigned int _max_665 = ((mx[2]) > (m_j_198) ? (mx[2]) : (m_j_198));
                            mx[2] = _max_665;
                        }
                        unsigned int m_j_199;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_199) : "r"(__as_u32(a_6[7])));
                        if (lane_0_1 == 7) {
                            unsigned int _max_666 = ((mx[2]) > (m_j_199) ? (mx[2]) : (m_j_199));
                            mx[2] = _max_666;
                        }
                        unsigned int m_j_200;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_200) : "r"(__as_u32(a_6[8])));
                        if (lane_0_1 == 8) {
                            unsigned int _max_667 = ((mx[2]) > (m_j_200) ? (mx[2]) : (m_j_200));
                            mx[2] = _max_667;
                        }
                        unsigned int m_j_201;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_201) : "r"(__as_u32(a_6[9])));
                        if (lane_0_1 == 9) {
                            unsigned int _max_668 = ((mx[2]) > (m_j_201) ? (mx[2]) : (m_j_201));
                            mx[2] = _max_668;
                        }
                        unsigned int m_j_202;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_202) : "r"(__as_u32(a_6[10])));
                        if (lane_0_1 == 10) {
                            unsigned int _max_669 = ((mx[2]) > (m_j_202) ? (mx[2]) : (m_j_202));
                            mx[2] = _max_669;
                        }
                        unsigned int m_j_203;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_203) : "r"(__as_u32(a_6[11])));
                        if (lane_0_1 == 11) {
                            unsigned int _max_670 = ((mx[2]) > (m_j_203) ? (mx[2]) : (m_j_203));
                            mx[2] = _max_670;
                        }
                        unsigned int m_j_204;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_204) : "r"(__as_u32(a_6[12])));
                        if (lane_0_1 == 12) {
                            unsigned int _max_671 = ((mx[2]) > (m_j_204) ? (mx[2]) : (m_j_204));
                            mx[2] = _max_671;
                        }
                        unsigned int m_j_205;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_205) : "r"(__as_u32(a_6[13])));
                        if (lane_0_1 == 13) {
                            unsigned int _max_672 = ((mx[2]) > (m_j_205) ? (mx[2]) : (m_j_205));
                            mx[2] = _max_672;
                        }
                        unsigned int m_j_206;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_206) : "r"(__as_u32(a_6[14])));
                        if (lane_0_1 == 14) {
                            unsigned int _max_673 = ((mx[2]) > (m_j_206) ? (mx[2]) : (m_j_206));
                            mx[2] = _max_673;
                        }
                        unsigned int m_j_207;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_207) : "r"(__as_u32(a_6[15])));
                        if (lane_0_1 == 15) {
                            unsigned int _max_674 = ((mx[2]) > (m_j_207) ? (mx[2]) : (m_j_207));
                            mx[2] = _max_674;
                        }
                        unsigned int m_j_208;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_208) : "r"(__as_u32(a_6[16])));
                        if (lane_0_1 == 16) {
                            unsigned int _max_675 = ((mx[2]) > (m_j_208) ? (mx[2]) : (m_j_208));
                            mx[2] = _max_675;
                        }
                        unsigned int m_j_209;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_209) : "r"(__as_u32(a_6[17])));
                        if (lane_0_1 == 17) {
                            unsigned int _max_676 = ((mx[2]) > (m_j_209) ? (mx[2]) : (m_j_209));
                            mx[2] = _max_676;
                        }
                        unsigned int m_j_210;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_210) : "r"(__as_u32(a_6[18])));
                        if (lane_0_1 == 18) {
                            unsigned int _max_677 = ((mx[2]) > (m_j_210) ? (mx[2]) : (m_j_210));
                            mx[2] = _max_677;
                        }
                        unsigned int m_j_211;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_211) : "r"(__as_u32(a_6[19])));
                        if (lane_0_1 == 19) {
                            unsigned int _max_678 = ((mx[2]) > (m_j_211) ? (mx[2]) : (m_j_211));
                            mx[2] = _max_678;
                        }
                        unsigned int m_j_212;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_212) : "r"(__as_u32(a_6[20])));
                        if (lane_0_1 == 20) {
                            unsigned int _max_679 = ((mx[2]) > (m_j_212) ? (mx[2]) : (m_j_212));
                            mx[2] = _max_679;
                        }
                        unsigned int m_j_213;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_213) : "r"(__as_u32(a_6[21])));
                        if (lane_0_1 == 21) {
                            unsigned int _max_680 = ((mx[2]) > (m_j_213) ? (mx[2]) : (m_j_213));
                            mx[2] = _max_680;
                        }
                        unsigned int m_j_214;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_214) : "r"(__as_u32(a_6[22])));
                        if (lane_0_1 == 22) {
                            unsigned int _max_681 = ((mx[2]) > (m_j_214) ? (mx[2]) : (m_j_214));
                            mx[2] = _max_681;
                        }
                        unsigned int m_j_215;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_215) : "r"(__as_u32(a_6[23])));
                        if (lane_0_1 == 23) {
                            unsigned int _max_682 = ((mx[2]) > (m_j_215) ? (mx[2]) : (m_j_215));
                            mx[2] = _max_682;
                        }
                        unsigned int m_j_216;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_216) : "r"(__as_u32(a_6[24])));
                        if (lane_0_1 == 24) {
                            unsigned int _max_683 = ((mx[2]) > (m_j_216) ? (mx[2]) : (m_j_216));
                            mx[2] = _max_683;
                        }
                        unsigned int m_j_217;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_217) : "r"(__as_u32(a_6[25])));
                        if (lane_0_1 == 25) {
                            unsigned int _max_684 = ((mx[2]) > (m_j_217) ? (mx[2]) : (m_j_217));
                            mx[2] = _max_684;
                        }
                        unsigned int m_j_218;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_218) : "r"(__as_u32(a_6[26])));
                        if (lane_0_1 == 26) {
                            unsigned int _max_685 = ((mx[2]) > (m_j_218) ? (mx[2]) : (m_j_218));
                            mx[2] = _max_685;
                        }
                        unsigned int m_j_219;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_219) : "r"(__as_u32(a_6[27])));
                        if (lane_0_1 == 27) {
                            unsigned int _max_686 = ((mx[2]) > (m_j_219) ? (mx[2]) : (m_j_219));
                            mx[2] = _max_686;
                        }
                        unsigned int m_j_220;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_220) : "r"(__as_u32(a_6[28])));
                        if (lane_0_1 == 28) {
                            unsigned int _max_687 = ((mx[2]) > (m_j_220) ? (mx[2]) : (m_j_220));
                            mx[2] = _max_687;
                        }
                        unsigned int m_j_221;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_221) : "r"(__as_u32(a_6[29])));
                        if (lane_0_1 == 29) {
                            unsigned int _max_688 = ((mx[2]) > (m_j_221) ? (mx[2]) : (m_j_221));
                            mx[2] = _max_688;
                        }
                        unsigned int m_j_222;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_222) : "r"(__as_u32(a_6[30])));
                        if (lane_0_1 == 30) {
                            unsigned int _max_689 = ((mx[2]) > (m_j_222) ? (mx[2]) : (m_j_222));
                            mx[2] = _max_689;
                        }
                        unsigned int m_j_223;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_223) : "r"(__as_u32(a_6[31])));
                        if (lane_0_1 == 31) {
                            unsigned int _max_690 = ((mx[2]) > (m_j_223) ? (mx[2]) : (m_j_223));
                            mx[2] = _max_690;
                        }
                    }
                }
                alignas(8) float a_7[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(a_7[0]), "=f"(a_7[1]), "=f"(a_7[2]), "=f"(a_7[3]), "=f"(a_7[4]), "=f"(a_7[5]), "=f"(a_7[6]), "=f"(a_7[7]), "=f"(a_7[8]), "=f"(a_7[9]), "=f"(a_7[10]), "=f"(a_7[11]), "=f"(a_7[12]), "=f"(a_7[13]), "=f"(a_7[14]), "=f"(a_7[15]), "=f"(a_7[16]), "=f"(a_7[17]), "=f"(a_7[18]), "=f"(a_7[19]), "=f"(a_7[20]), "=f"(a_7[21]), "=f"(a_7[22]), "=f"(a_7[23]), "=f"(a_7[24]), "=f"(a_7[25]), "=f"(a_7[26]), "=f"(a_7[27]), "=f"(a_7[28]), "=f"(a_7[29]), "=f"(a_7[30]), "=f"(a_7[31])
                    : "r"(tmem_tmem + lane_base_1 + 352));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(dkv_empty_addr + ((int)((unsigned int)(2 * (gc_1 + i_1) + 1) % 2)) * 8), "r"(0) : "memory");
                if (vmask[3] != 0) {
                    float lm_7 = 0.0f;
                    int rj_224 = __shfl_sync(0xFFFFFFFF, roff[3], 0);
                    float sj_224 = __shfl_sync(0xFFFFFFFF, scale[3], 0);
                    float y_224 = a_7[0] * sj_224;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_224 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_224))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_691;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_691) : "f"(y_224));
                    a_7[0] = _abs_691;
                    float _max_692;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_692) : "f"(lm_7), "f"(a_7[0]));
                    lm_7 = _max_692;
                    int rj_225 = __shfl_sync(0xFFFFFFFF, roff[3], 1);
                    float sj_225 = __shfl_sync(0xFFFFFFFF, scale[3], 1);
                    float y_225 = a_7[1] * sj_225;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_225 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_225))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_693;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_693) : "f"(y_225));
                    a_7[1] = _abs_693;
                    float _max_694;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_694) : "f"(lm_7), "f"(a_7[1]));
                    lm_7 = _max_694;
                    int rj_226 = __shfl_sync(0xFFFFFFFF, roff[3], 2);
                    float sj_226 = __shfl_sync(0xFFFFFFFF, scale[3], 2);
                    float y_226 = a_7[2] * sj_226;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_226 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_226))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_695;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_695) : "f"(y_226));
                    a_7[2] = _abs_695;
                    float _max_696;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_696) : "f"(lm_7), "f"(a_7[2]));
                    lm_7 = _max_696;
                    int rj_227 = __shfl_sync(0xFFFFFFFF, roff[3], 3);
                    float sj_227 = __shfl_sync(0xFFFFFFFF, scale[3], 3);
                    float y_227 = a_7[3] * sj_227;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_227 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_227))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_697;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_697) : "f"(y_227));
                    a_7[3] = _abs_697;
                    float _max_698;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_698) : "f"(lm_7), "f"(a_7[3]));
                    lm_7 = _max_698;
                    int rj_228 = __shfl_sync(0xFFFFFFFF, roff[3], 4);
                    float sj_228 = __shfl_sync(0xFFFFFFFF, scale[3], 4);
                    float y_228 = a_7[4] * sj_228;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_228 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_228))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_699;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_699) : "f"(y_228));
                    a_7[4] = _abs_699;
                    float _max_700;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_700) : "f"(lm_7), "f"(a_7[4]));
                    lm_7 = _max_700;
                    int rj_229 = __shfl_sync(0xFFFFFFFF, roff[3], 5);
                    float sj_229 = __shfl_sync(0xFFFFFFFF, scale[3], 5);
                    float y_229 = a_7[5] * sj_229;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_229 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_229))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_701;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_701) : "f"(y_229));
                    a_7[5] = _abs_701;
                    float _max_702;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_702) : "f"(lm_7), "f"(a_7[5]));
                    lm_7 = _max_702;
                    int rj_230 = __shfl_sync(0xFFFFFFFF, roff[3], 6);
                    float sj_230 = __shfl_sync(0xFFFFFFFF, scale[3], 6);
                    float y_230 = a_7[6] * sj_230;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_230 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_230))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_703;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_703) : "f"(y_230));
                    a_7[6] = _abs_703;
                    float _max_704;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_704) : "f"(lm_7), "f"(a_7[6]));
                    lm_7 = _max_704;
                    int rj_231 = __shfl_sync(0xFFFFFFFF, roff[3], 7);
                    float sj_231 = __shfl_sync(0xFFFFFFFF, scale[3], 7);
                    float y_231 = a_7[7] * sj_231;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_231 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_231))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_705;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_705) : "f"(y_231));
                    a_7[7] = _abs_705;
                    float _max_706;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_706) : "f"(lm_7), "f"(a_7[7]));
                    lm_7 = _max_706;
                    int rj_232 = __shfl_sync(0xFFFFFFFF, roff[3], 8);
                    float sj_232 = __shfl_sync(0xFFFFFFFF, scale[3], 8);
                    float y_232 = a_7[8] * sj_232;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_232 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_232))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_707;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_707) : "f"(y_232));
                    a_7[8] = _abs_707;
                    float _max_708;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_708) : "f"(lm_7), "f"(a_7[8]));
                    lm_7 = _max_708;
                    int rj_233 = __shfl_sync(0xFFFFFFFF, roff[3], 9);
                    float sj_233 = __shfl_sync(0xFFFFFFFF, scale[3], 9);
                    float y_233 = a_7[9] * sj_233;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_233 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_233))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_709;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_709) : "f"(y_233));
                    a_7[9] = _abs_709;
                    float _max_710;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_710) : "f"(lm_7), "f"(a_7[9]));
                    lm_7 = _max_710;
                    int rj_234 = __shfl_sync(0xFFFFFFFF, roff[3], 10);
                    float sj_234 = __shfl_sync(0xFFFFFFFF, scale[3], 10);
                    float y_234 = a_7[10] * sj_234;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_234 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_234))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_711;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_711) : "f"(y_234));
                    a_7[10] = _abs_711;
                    float _max_712;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_712) : "f"(lm_7), "f"(a_7[10]));
                    lm_7 = _max_712;
                    int rj_235 = __shfl_sync(0xFFFFFFFF, roff[3], 11);
                    float sj_235 = __shfl_sync(0xFFFFFFFF, scale[3], 11);
                    float y_235 = a_7[11] * sj_235;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_235 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_235))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_713;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_713) : "f"(y_235));
                    a_7[11] = _abs_713;
                    float _max_714;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_714) : "f"(lm_7), "f"(a_7[11]));
                    lm_7 = _max_714;
                    int rj_236 = __shfl_sync(0xFFFFFFFF, roff[3], 12);
                    float sj_236 = __shfl_sync(0xFFFFFFFF, scale[3], 12);
                    float y_236 = a_7[12] * sj_236;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_236 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_236))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_715;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_715) : "f"(y_236));
                    a_7[12] = _abs_715;
                    float _max_716;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_716) : "f"(lm_7), "f"(a_7[12]));
                    lm_7 = _max_716;
                    int rj_237 = __shfl_sync(0xFFFFFFFF, roff[3], 13);
                    float sj_237 = __shfl_sync(0xFFFFFFFF, scale[3], 13);
                    float y_237 = a_7[13] * sj_237;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_237 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_237))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_717;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_717) : "f"(y_237));
                    a_7[13] = _abs_717;
                    float _max_718;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_718) : "f"(lm_7), "f"(a_7[13]));
                    lm_7 = _max_718;
                    int rj_238 = __shfl_sync(0xFFFFFFFF, roff[3], 14);
                    float sj_238 = __shfl_sync(0xFFFFFFFF, scale[3], 14);
                    float y_238 = a_7[14] * sj_238;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_238 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_238))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_719;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_719) : "f"(y_238));
                    a_7[14] = _abs_719;
                    float _max_720;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_720) : "f"(lm_7), "f"(a_7[14]));
                    lm_7 = _max_720;
                    int rj_239 = __shfl_sync(0xFFFFFFFF, roff[3], 15);
                    float sj_239 = __shfl_sync(0xFFFFFFFF, scale[3], 15);
                    float y_239 = a_7[15] * sj_239;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_239 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_239))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_721;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_721) : "f"(y_239));
                    a_7[15] = _abs_721;
                    float _max_722;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_722) : "f"(lm_7), "f"(a_7[15]));
                    lm_7 = _max_722;
                    int rj_240 = __shfl_sync(0xFFFFFFFF, roff[3], 16);
                    float sj_240 = __shfl_sync(0xFFFFFFFF, scale[3], 16);
                    float y_240 = a_7[16] * sj_240;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_240 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_240))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_723;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_723) : "f"(y_240));
                    a_7[16] = _abs_723;
                    float _max_724;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_724) : "f"(lm_7), "f"(a_7[16]));
                    lm_7 = _max_724;
                    int rj_241 = __shfl_sync(0xFFFFFFFF, roff[3], 17);
                    float sj_241 = __shfl_sync(0xFFFFFFFF, scale[3], 17);
                    float y_241 = a_7[17] * sj_241;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_241 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_241))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_725;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_725) : "f"(y_241));
                    a_7[17] = _abs_725;
                    float _max_726;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_726) : "f"(lm_7), "f"(a_7[17]));
                    lm_7 = _max_726;
                    int rj_242 = __shfl_sync(0xFFFFFFFF, roff[3], 18);
                    float sj_242 = __shfl_sync(0xFFFFFFFF, scale[3], 18);
                    float y_242 = a_7[18] * sj_242;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_242 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_242))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_727;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_727) : "f"(y_242));
                    a_7[18] = _abs_727;
                    float _max_728;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_728) : "f"(lm_7), "f"(a_7[18]));
                    lm_7 = _max_728;
                    int rj_243 = __shfl_sync(0xFFFFFFFF, roff[3], 19);
                    float sj_243 = __shfl_sync(0xFFFFFFFF, scale[3], 19);
                    float y_243 = a_7[19] * sj_243;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_243 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_243))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_729;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_729) : "f"(y_243));
                    a_7[19] = _abs_729;
                    float _max_730;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_730) : "f"(lm_7), "f"(a_7[19]));
                    lm_7 = _max_730;
                    int rj_244 = __shfl_sync(0xFFFFFFFF, roff[3], 20);
                    float sj_244 = __shfl_sync(0xFFFFFFFF, scale[3], 20);
                    float y_244 = a_7[20] * sj_244;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_244 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_244))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_731;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_731) : "f"(y_244));
                    a_7[20] = _abs_731;
                    float _max_732;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_732) : "f"(lm_7), "f"(a_7[20]));
                    lm_7 = _max_732;
                    int rj_245 = __shfl_sync(0xFFFFFFFF, roff[3], 21);
                    float sj_245 = __shfl_sync(0xFFFFFFFF, scale[3], 21);
                    float y_245 = a_7[21] * sj_245;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_245 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_245))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_733;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_733) : "f"(y_245));
                    a_7[21] = _abs_733;
                    float _max_734;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_734) : "f"(lm_7), "f"(a_7[21]));
                    lm_7 = _max_734;
                    int rj_246 = __shfl_sync(0xFFFFFFFF, roff[3], 22);
                    float sj_246 = __shfl_sync(0xFFFFFFFF, scale[3], 22);
                    float y_246 = a_7[22] * sj_246;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_246 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_246))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_735;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_735) : "f"(y_246));
                    a_7[22] = _abs_735;
                    float _max_736;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_736) : "f"(lm_7), "f"(a_7[22]));
                    lm_7 = _max_736;
                    int rj_247 = __shfl_sync(0xFFFFFFFF, roff[3], 23);
                    float sj_247 = __shfl_sync(0xFFFFFFFF, scale[3], 23);
                    float y_247 = a_7[23] * sj_247;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_247 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_247))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_737;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_737) : "f"(y_247));
                    a_7[23] = _abs_737;
                    float _max_738;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_738) : "f"(lm_7), "f"(a_7[23]));
                    lm_7 = _max_738;
                    int rj_248 = __shfl_sync(0xFFFFFFFF, roff[3], 24);
                    float sj_248 = __shfl_sync(0xFFFFFFFF, scale[3], 24);
                    float y_248 = a_7[24] * sj_248;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_248 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_248))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_739;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_739) : "f"(y_248));
                    a_7[24] = _abs_739;
                    float _max_740;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_740) : "f"(lm_7), "f"(a_7[24]));
                    lm_7 = _max_740;
                    int rj_249 = __shfl_sync(0xFFFFFFFF, roff[3], 25);
                    float sj_249 = __shfl_sync(0xFFFFFFFF, scale[3], 25);
                    float y_249 = a_7[25] * sj_249;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_249 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_249))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_741;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_741) : "f"(y_249));
                    a_7[25] = _abs_741;
                    float _max_742;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_742) : "f"(lm_7), "f"(a_7[25]));
                    lm_7 = _max_742;
                    int rj_250 = __shfl_sync(0xFFFFFFFF, roff[3], 26);
                    float sj_250 = __shfl_sync(0xFFFFFFFF, scale[3], 26);
                    float y_250 = a_7[26] * sj_250;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_250 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_250))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_743;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_743) : "f"(y_250));
                    a_7[26] = _abs_743;
                    float _max_744;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_744) : "f"(lm_7), "f"(a_7[26]));
                    lm_7 = _max_744;
                    int rj_251 = __shfl_sync(0xFFFFFFFF, roff[3], 27);
                    float sj_251 = __shfl_sync(0xFFFFFFFF, scale[3], 27);
                    float y_251 = a_7[27] * sj_251;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_251 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_251))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_745;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_745) : "f"(y_251));
                    a_7[27] = _abs_745;
                    float _max_746;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_746) : "f"(lm_7), "f"(a_7[27]));
                    lm_7 = _max_746;
                    int rj_252 = __shfl_sync(0xFFFFFFFF, roff[3], 28);
                    float sj_252 = __shfl_sync(0xFFFFFFFF, scale[3], 28);
                    float y_252 = a_7[28] * sj_252;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_252 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_252))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_747;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_747) : "f"(y_252));
                    a_7[28] = _abs_747;
                    float _max_748;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_748) : "f"(lm_7), "f"(a_7[28]));
                    lm_7 = _max_748;
                    int rj_253 = __shfl_sync(0xFFFFFFFF, roff[3], 29);
                    float sj_253 = __shfl_sync(0xFFFFFFFF, scale[3], 29);
                    float y_253 = a_7[29] * sj_253;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_253 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_253))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_749;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_749) : "f"(y_253));
                    a_7[29] = _abs_749;
                    float _max_750;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_750) : "f"(lm_7), "f"(a_7[29]));
                    lm_7 = _max_750;
                    int rj_254 = __shfl_sync(0xFFFFFFFF, roff[3], 30);
                    float sj_254 = __shfl_sync(0xFFFFFFFF, scale[3], 30);
                    float y_254 = a_7[30] * sj_254;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_254 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_254))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_751;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_751) : "f"(y_254));
                    a_7[30] = _abs_751;
                    float _max_752;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_752) : "f"(lm_7), "f"(a_7[30]));
                    lm_7 = _max_752;
                    int rj_255 = __shfl_sync(0xFFFFFFFF, roff[3], 31);
                    float sj_255 = __shfl_sync(0xFFFFFFFF, scale[3], 31);
                    float y_255 = a_7[31] * sj_255;
                    asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkv_acc) + ((long long)(rj_255 + (256 + dcol))))), "r"(static_cast<int>(__float2int_rn(y_255))), "l"(0x14F0000000000000ULL) : "memory");
                    float _abs_753;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_753) : "f"(y_255));
                    a_7[31] = _abs_753;
                    float _max_754;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_754) : "f"(lm_7), "f"(a_7[31]));
                    lm_7 = _max_754;
                    unsigned int _warp_redux_755;
                    asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_755) : "r"(__as_u32(lm_7)));
                    if (_warp_redux_755 >= thr_w[3]) {
                        unsigned int m_j_224;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_224) : "r"(__as_u32(a_7[0])));
                        if (lane_0_1 == 0) {
                            unsigned int _max_756 = ((mx[3]) > (m_j_224) ? (mx[3]) : (m_j_224));
                            mx[3] = _max_756;
                        }
                        unsigned int m_j_225;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_225) : "r"(__as_u32(a_7[1])));
                        if (lane_0_1 == 1) {
                            unsigned int _max_757 = ((mx[3]) > (m_j_225) ? (mx[3]) : (m_j_225));
                            mx[3] = _max_757;
                        }
                        unsigned int m_j_226;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_226) : "r"(__as_u32(a_7[2])));
                        if (lane_0_1 == 2) {
                            unsigned int _max_758 = ((mx[3]) > (m_j_226) ? (mx[3]) : (m_j_226));
                            mx[3] = _max_758;
                        }
                        unsigned int m_j_227;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_227) : "r"(__as_u32(a_7[3])));
                        if (lane_0_1 == 3) {
                            unsigned int _max_759 = ((mx[3]) > (m_j_227) ? (mx[3]) : (m_j_227));
                            mx[3] = _max_759;
                        }
                        unsigned int m_j_228;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_228) : "r"(__as_u32(a_7[4])));
                        if (lane_0_1 == 4) {
                            unsigned int _max_760 = ((mx[3]) > (m_j_228) ? (mx[3]) : (m_j_228));
                            mx[3] = _max_760;
                        }
                        unsigned int m_j_229;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_229) : "r"(__as_u32(a_7[5])));
                        if (lane_0_1 == 5) {
                            unsigned int _max_761 = ((mx[3]) > (m_j_229) ? (mx[3]) : (m_j_229));
                            mx[3] = _max_761;
                        }
                        unsigned int m_j_230;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_230) : "r"(__as_u32(a_7[6])));
                        if (lane_0_1 == 6) {
                            unsigned int _max_762 = ((mx[3]) > (m_j_230) ? (mx[3]) : (m_j_230));
                            mx[3] = _max_762;
                        }
                        unsigned int m_j_231;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_231) : "r"(__as_u32(a_7[7])));
                        if (lane_0_1 == 7) {
                            unsigned int _max_763 = ((mx[3]) > (m_j_231) ? (mx[3]) : (m_j_231));
                            mx[3] = _max_763;
                        }
                        unsigned int m_j_232;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_232) : "r"(__as_u32(a_7[8])));
                        if (lane_0_1 == 8) {
                            unsigned int _max_764 = ((mx[3]) > (m_j_232) ? (mx[3]) : (m_j_232));
                            mx[3] = _max_764;
                        }
                        unsigned int m_j_233;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_233) : "r"(__as_u32(a_7[9])));
                        if (lane_0_1 == 9) {
                            unsigned int _max_765 = ((mx[3]) > (m_j_233) ? (mx[3]) : (m_j_233));
                            mx[3] = _max_765;
                        }
                        unsigned int m_j_234;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_234) : "r"(__as_u32(a_7[10])));
                        if (lane_0_1 == 10) {
                            unsigned int _max_766 = ((mx[3]) > (m_j_234) ? (mx[3]) : (m_j_234));
                            mx[3] = _max_766;
                        }
                        unsigned int m_j_235;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_235) : "r"(__as_u32(a_7[11])));
                        if (lane_0_1 == 11) {
                            unsigned int _max_767 = ((mx[3]) > (m_j_235) ? (mx[3]) : (m_j_235));
                            mx[3] = _max_767;
                        }
                        unsigned int m_j_236;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_236) : "r"(__as_u32(a_7[12])));
                        if (lane_0_1 == 12) {
                            unsigned int _max_768 = ((mx[3]) > (m_j_236) ? (mx[3]) : (m_j_236));
                            mx[3] = _max_768;
                        }
                        unsigned int m_j_237;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_237) : "r"(__as_u32(a_7[13])));
                        if (lane_0_1 == 13) {
                            unsigned int _max_769 = ((mx[3]) > (m_j_237) ? (mx[3]) : (m_j_237));
                            mx[3] = _max_769;
                        }
                        unsigned int m_j_238;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_238) : "r"(__as_u32(a_7[14])));
                        if (lane_0_1 == 14) {
                            unsigned int _max_770 = ((mx[3]) > (m_j_238) ? (mx[3]) : (m_j_238));
                            mx[3] = _max_770;
                        }
                        unsigned int m_j_239;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_239) : "r"(__as_u32(a_7[15])));
                        if (lane_0_1 == 15) {
                            unsigned int _max_771 = ((mx[3]) > (m_j_239) ? (mx[3]) : (m_j_239));
                            mx[3] = _max_771;
                        }
                        unsigned int m_j_240;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_240) : "r"(__as_u32(a_7[16])));
                        if (lane_0_1 == 16) {
                            unsigned int _max_772 = ((mx[3]) > (m_j_240) ? (mx[3]) : (m_j_240));
                            mx[3] = _max_772;
                        }
                        unsigned int m_j_241;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_241) : "r"(__as_u32(a_7[17])));
                        if (lane_0_1 == 17) {
                            unsigned int _max_773 = ((mx[3]) > (m_j_241) ? (mx[3]) : (m_j_241));
                            mx[3] = _max_773;
                        }
                        unsigned int m_j_242;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_242) : "r"(__as_u32(a_7[18])));
                        if (lane_0_1 == 18) {
                            unsigned int _max_774 = ((mx[3]) > (m_j_242) ? (mx[3]) : (m_j_242));
                            mx[3] = _max_774;
                        }
                        unsigned int m_j_243;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_243) : "r"(__as_u32(a_7[19])));
                        if (lane_0_1 == 19) {
                            unsigned int _max_775 = ((mx[3]) > (m_j_243) ? (mx[3]) : (m_j_243));
                            mx[3] = _max_775;
                        }
                        unsigned int m_j_244;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_244) : "r"(__as_u32(a_7[20])));
                        if (lane_0_1 == 20) {
                            unsigned int _max_776 = ((mx[3]) > (m_j_244) ? (mx[3]) : (m_j_244));
                            mx[3] = _max_776;
                        }
                        unsigned int m_j_245;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_245) : "r"(__as_u32(a_7[21])));
                        if (lane_0_1 == 21) {
                            unsigned int _max_777 = ((mx[3]) > (m_j_245) ? (mx[3]) : (m_j_245));
                            mx[3] = _max_777;
                        }
                        unsigned int m_j_246;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_246) : "r"(__as_u32(a_7[22])));
                        if (lane_0_1 == 22) {
                            unsigned int _max_778 = ((mx[3]) > (m_j_246) ? (mx[3]) : (m_j_246));
                            mx[3] = _max_778;
                        }
                        unsigned int m_j_247;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_247) : "r"(__as_u32(a_7[23])));
                        if (lane_0_1 == 23) {
                            unsigned int _max_779 = ((mx[3]) > (m_j_247) ? (mx[3]) : (m_j_247));
                            mx[3] = _max_779;
                        }
                        unsigned int m_j_248;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_248) : "r"(__as_u32(a_7[24])));
                        if (lane_0_1 == 24) {
                            unsigned int _max_780 = ((mx[3]) > (m_j_248) ? (mx[3]) : (m_j_248));
                            mx[3] = _max_780;
                        }
                        unsigned int m_j_249;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_249) : "r"(__as_u32(a_7[25])));
                        if (lane_0_1 == 25) {
                            unsigned int _max_781 = ((mx[3]) > (m_j_249) ? (mx[3]) : (m_j_249));
                            mx[3] = _max_781;
                        }
                        unsigned int m_j_250;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_250) : "r"(__as_u32(a_7[26])));
                        if (lane_0_1 == 26) {
                            unsigned int _max_782 = ((mx[3]) > (m_j_250) ? (mx[3]) : (m_j_250));
                            mx[3] = _max_782;
                        }
                        unsigned int m_j_251;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_251) : "r"(__as_u32(a_7[27])));
                        if (lane_0_1 == 27) {
                            unsigned int _max_783 = ((mx[3]) > (m_j_251) ? (mx[3]) : (m_j_251));
                            mx[3] = _max_783;
                        }
                        unsigned int m_j_252;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_252) : "r"(__as_u32(a_7[28])));
                        if (lane_0_1 == 28) {
                            unsigned int _max_784 = ((mx[3]) > (m_j_252) ? (mx[3]) : (m_j_252));
                            mx[3] = _max_784;
                        }
                        unsigned int m_j_253;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_253) : "r"(__as_u32(a_7[29])));
                        if (lane_0_1 == 29) {
                            unsigned int _max_785 = ((mx[3]) > (m_j_253) ? (mx[3]) : (m_j_253));
                            mx[3] = _max_785;
                        }
                        unsigned int m_j_254;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_254) : "r"(__as_u32(a_7[30])));
                        if (lane_0_1 == 30) {
                            unsigned int _max_786 = ((mx[3]) > (m_j_254) ? (mx[3]) : (m_j_254));
                            mx[3] = _max_786;
                        }
                        unsigned int m_j_255;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(m_j_255) : "r"(__as_u32(a_7[31])));
                        if (lane_0_1 == 31) {
                            unsigned int _max_787 = ((mx[3]) > (m_j_255) ? (mx[3]) : (m_j_255));
                            mx[3] = _max_787;
                        }
                    }
                }
                if (row[0] >= 0) {
                    if (mx[0] >= thr[0]) {
                        unsigned long long t_wide = 2147483648ull;
                        if (mx[0] < 1325400064) {
                            t_wide = (unsigned long long)(unsigned int)__uint_as_float(mx[0]) + 1ull;
                        }
                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)row[0] * 4ll + (long long)wq))), "l"(static_cast<unsigned long long>(t_wide)) : "memory");
                    }
                }
                if (row[1] >= 0) {
                    if (mx[1] >= thr[1]) {
                        unsigned long long t_wide_1 = 2147483648ull;
                        if (mx[1] < 1325400064) {
                            t_wide_1 = (unsigned long long)(unsigned int)__uint_as_float(mx[1]) + 1ull;
                        }
                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)row[1] * 4ll + (long long)wq))), "l"(static_cast<unsigned long long>(t_wide_1)) : "memory");
                    }
                }
                if (row[2] >= 0) {
                    if (mx[2] >= thr[2]) {
                        unsigned long long t_wide_2 = 2147483648ull;
                        if (mx[2] < 1325400064) {
                            t_wide_2 = (unsigned long long)(unsigned int)__uint_as_float(mx[2]) + 1ull;
                        }
                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)row[2] * 4ll + (long long)wq))), "l"(static_cast<unsigned long long>(t_wide_2)) : "memory");
                    }
                }
                if (row[3] >= 0) {
                    if (mx[3] >= thr[3]) {
                        unsigned long long t_wide_3 = 2147483648ull;
                        if (mx[3] < 1325400064) {
                            t_wide_3 = (unsigned long long)(unsigned int)__uint_as_float(mx[3]) + 1ull;
                        }
                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)row[3] * 4ll + (long long)wq))), "l"(static_cast<unsigned long long>(t_wide_3)) : "memory");
                    }
                }
            }
            gc_1 += blocks_1;
            asm volatile("tcgen05.fence::before_thread_sync;");
            asm volatile("barrier.sync 2, 128;" ::: "memory");
            if (warp == 4) {
                asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(0), "r"(512));
            }
        }
    }
    // ---- Role: load ----
    if (warp == 8) {
        { // load_main
            int token_1 = num_queries - 1 - blockIdx.x / 2;
            int rank_1 = cta_rank;
            mbarrier_arrive(stats_full_addr);
            mbarrier_wait(blocks_ready_addr, 0);
            int blocks_2 = blocks_word[0];
            int gc_2 = 0;
            if (elect_sync()) {
                asm volatile(
                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                    :: "r"(qvb_addr), "l"((&q_k)), "r"(0), "r"(rank_1 * 64), "r"(0), "r"(token_1),
                       "r"(((qs_full_addr) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                asm volatile(
                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                    :: "r"(qr_addr), "l"((&q_rope)), "r"(0), "r"(rank_1 * 64), "r"(0), "r"(token_1),
                       "r"(((qs_full_addr) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                #pragma unroll 1
                for (int i_2 = 0; i_2 < blocks_2; i_2++) {
                    int _stage_mux_empty = (int)((unsigned int)(6 * (gc_2 + i_2)) % 2);
                    int _parity_mux_empty = (int)((unsigned int)(6 * (gc_2 + i_2)) / 2 % 2) ^ 1;
                    mbarrier_wait(mux_empty_addr + (_stage_mux_empty) * 8, _parity_mux_empty);
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                        :: "r"(mux_k_addr + (unsigned int)(6 * (gc_2 + i_2) % 2 * 32768)), "l"((&do_k)), "r"(0), "r"(rank_1 * 64), "r"(0), "r"(token_1),
                           "r"(((mux_full_addr + ((int)((unsigned int)(6 * (gc_2 + i_2)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    int _stage_mux_empty_1 = (int)((unsigned int)(6 * (gc_2 + i_2) + 1) % 2);
                    int _parity_mux_empty_1 = (int)((unsigned int)(6 * (gc_2 + i_2) + 1) / 2 % 2) ^ 1;
                    mbarrier_wait(mux_empty_addr + (_stage_mux_empty_1) * 8, _parity_mux_empty_1);
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                        :: "r"(mux_k_addr + (unsigned int)((6 * (gc_2 + i_2) + 1) % 2 * 32768)), "l"((&do_k)), "r"(0), "r"(rank_1 * 64), "r"(4), "r"(token_1),
                           "r"(((mux_full_addr + ((int)((unsigned int)(6 * (gc_2 + i_2) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    int _stage_mux_empty_2 = (int)((unsigned int)(6 * (gc_2 + i_2) + 2) % 2);
                    int _parity_mux_empty_2 = (int)((unsigned int)(6 * (gc_2 + i_2) + 2) / 2 % 2) ^ 1;
                    mbarrier_wait(mux_empty_addr + (_stage_mux_empty_2) * 8, _parity_mux_empty_2);
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                        :: "r"(mux_k_addr + (unsigned int)((6 * (gc_2 + i_2) + 2) % 2 * 32768)), "l"((&do_mn)), "r"(0), "r"(0), "r"(2 * rank_1), "r"(token_1),
                           "r"(((mux_full_addr + ((int)((unsigned int)(6 * (gc_2 + i_2) + 2) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    int _stage_mux_empty_3 = (int)((unsigned int)(6 * (gc_2 + i_2) + 3) % 2);
                    int _parity_mux_empty_3 = (int)((unsigned int)(6 * (gc_2 + i_2) + 3) / 2 % 2) ^ 1;
                    mbarrier_wait(mux_empty_addr + (_stage_mux_empty_3) * 8, _parity_mux_empty_3);
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                        :: "r"(mux_k_addr + (unsigned int)((6 * (gc_2 + i_2) + 3) % 2 * 32768)), "l"((&do_mn)), "r"(0), "r"(0), "r"(4 + 2 * rank_1), "r"(token_1),
                           "r"(((mux_full_addr + ((int)((unsigned int)(6 * (gc_2 + i_2) + 3) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    int _stage_mux_empty_4 = (int)((unsigned int)(6 * (gc_2 + i_2) + 4) % 2);
                    int _parity_mux_empty_4 = (int)((unsigned int)(6 * (gc_2 + i_2) + 4) / 2 % 2) ^ 1;
                    mbarrier_wait(mux_empty_addr + (_stage_mux_empty_4) * 8, _parity_mux_empty_4);
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                        :: "r"(mux_k_addr + (unsigned int)((6 * (gc_2 + i_2) + 4) % 2 * 32768)), "l"((&q_mn)), "r"(0), "r"(0), "r"(2 * rank_1), "r"(token_1),
                           "r"(((mux_full_addr + ((int)((unsigned int)(6 * (gc_2 + i_2) + 4) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    int _stage_mux_empty_5 = (int)((unsigned int)(6 * (gc_2 + i_2) + 5) % 2);
                    int _parity_mux_empty_5 = (int)((unsigned int)(6 * (gc_2 + i_2) + 5) / 2 % 2) ^ 1;
                    mbarrier_wait(mux_empty_addr + (_stage_mux_empty_5) * 8, _parity_mux_empty_5);
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                        :: "r"(mux_k_addr + (unsigned int)((6 * (gc_2 + i_2) + 5) % 2 * 32768)), "l"((&q_mn)), "r"(0), "r"(0), "r"(4 + 2 * rank_1), "r"(token_1),
                           "r"(((mux_full_addr + ((int)((unsigned int)(6 * (gc_2 + i_2) + 5) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                }
                gc_2 += blocks_2;
                int _stage_mux_empty_6 = (int)((unsigned int)(6 * gc_2) % 2);
                int _parity_mux_empty_6 = (int)((unsigned int)(6 * gc_2) / 2 % 2) ^ 1;
                mbarrier_wait(mux_empty_addr + (_stage_mux_empty_6) * 8, _parity_mux_empty_6);
                int _stage_mux_empty_7 = (int)((unsigned int)(6 * gc_2 + 1) % 2);
                int _parity_mux_empty_7 = (int)((unsigned int)(6 * gc_2 + 1) / 2 % 2) ^ 1;
                mbarrier_wait(mux_empty_addr + (_stage_mux_empty_7) * 8, _parity_mux_empty_7);
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 9) {
        { // mma_main
            mbarrier_wait(blocks_ready_addr, 0);
            int blocks_3 = blocks_word[0];
            int gc_3 = 0;
            if (cta_rank == 0) {
                if (elect_sync()) {
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                        :: "r"((qs_full_addr) & 0xFEFFFFFF), "r"((uint32_t)(147456)) : "memory");
                    mbarrier_wait(qs_full_addr, 0);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll 1
                    for (int i_3 = 0; i_3 < blocks_3; i_3++) {
                        int _parity_s_empty = (int)((unsigned int)(gc_3 + i_3) % 2) ^ 1;
                        mbarrier_wait(s_empty_addr, _parity_s_empty);
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((v_full_addr + ((int)((unsigned int)(2 * (gc_3 + i_3)) % 2)) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        int _stage_v_full = (int)((unsigned int)(2 * (gc_3 + i_3)) % 2);
                        int _parity_v_full = (int)((unsigned int)(2 * (gc_3 + i_3)) / 2 % 2);
                        mbarrier_wait(v_full_addr + (_stage_v_full) * 8, _parity_v_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_0 = (((v_ring_addr) >> 4) & 0x3FFF) + (2 * (gc_3 + i_3) % 2) * 2048;
                        int _smem_desc_lo_1 = ((qvb_addr) >> 4) & 0x3FFF;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136316048;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_0), "r"(_smem_desc_lo_1), "r"(tmem_tmem), "r"(0) : "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((v_full_addr + ((int)((unsigned int)(2 * (gc_3 + i_3) + 1) % 2)) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        int _stage_v_full_1 = (int)((unsigned int)(2 * (gc_3 + i_3) + 1) % 2);
                        int _parity_v_full_1 = (int)((unsigned int)(2 * (gc_3 + i_3) + 1) / 2 % 2);
                        mbarrier_wait(v_full_addr + (_stage_v_full_1) * 8, _parity_v_full_1);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_2 = (((v_ring_addr) >> 4) & 0x3FFF) + ((2 * (gc_3 + i_3) + 1) % 2) * 2048;
                        int _smem_desc_lo_3 = ((qvb_addr + 32768) >> 4) & 0x3FFF;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136316048;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_2), "r"(_smem_desc_lo_3), "r"(tmem_tmem), "r"(1) : "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((kr_full_addr) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                        int _parity_kr_full = (int)((unsigned int)(gc_3 + i_3) % 2);
                        mbarrier_wait(kr_full_addr, _parity_kr_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_4 = ((kr_addr) >> 4) & 0x3FFF;
                        int _smem_desc_lo_5 = ((qr_addr) >> 4) & 0x3FFF;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136316048;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_4), "r"(_smem_desc_lo_5), "r"(tmem_tmem), "r"(1) : "memory");
                        tcgen05_commit_cg2_multicast(kr_empty_addr, (uint16_t)(3));
                        tcgen05_commit_cg2_multicast(s_full_addr, (uint16_t)(3));
                        int _parity_dp_empty = (int)((unsigned int)(gc_3 + i_3) % 2) ^ 1;
                        mbarrier_wait(dp_empty_addr, _parity_dp_empty);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((mux_full_addr + ((int)((unsigned int)(6 * (gc_3 + i_3)) % 2)) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        int _stage_mux_full = (int)((unsigned int)(6 * (gc_3 + i_3)) % 2);
                        int _parity_mux_full = (int)((unsigned int)(6 * (gc_3 + i_3)) / 2 % 2);
                        mbarrier_wait(mux_full_addr + (_stage_mux_full) * 8, _parity_mux_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_6 = (((v_ring_addr) >> 4) & 0x3FFF) + (2 * (gc_3 + i_3) % 2) * 2048;
                        int _smem_desc_lo_7 = (((mux_k_addr) >> 4) & 0x3FFF) + (6 * (gc_3 + i_3) % 2) * 2048;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136316048;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_6), "r"(_smem_desc_lo_7), "r"((tmem_tmem + (64))), "r"(0) : "memory");
                        tcgen05_commit_cg2_multicast(v_empty_addr + ((int)((unsigned int)(2 * (gc_3 + i_3)) % 2)) * 8, (uint16_t)(3));
                        tcgen05_commit_cg2_multicast(mux_empty_addr + ((int)((unsigned int)(6 * (gc_3 + i_3)) % 2)) * 8, (uint16_t)(3));
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((mux_full_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 1) % 2)) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        int _stage_mux_full_1 = (int)((unsigned int)(6 * (gc_3 + i_3) + 1) % 2);
                        int _parity_mux_full_1 = (int)((unsigned int)(6 * (gc_3 + i_3) + 1) / 2 % 2);
                        mbarrier_wait(mux_full_addr + (_stage_mux_full_1) * 8, _parity_mux_full_1);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_8 = (((v_ring_addr) >> 4) & 0x3FFF) + ((2 * (gc_3 + i_3) + 1) % 2) * 2048;
                        int _smem_desc_lo_9 = (((mux_k_addr) >> 4) & 0x3FFF) + ((6 * (gc_3 + i_3) + 1) % 2) * 2048;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136316048;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_8), "r"(_smem_desc_lo_9), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        tcgen05_commit_cg2_multicast(v_empty_addr + ((int)((unsigned int)(2 * (gc_3 + i_3) + 1) % 2)) * 8, (uint16_t)(3));
                        tcgen05_commit_cg2_multicast(mux_empty_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 1) % 2)) * 8, (uint16_t)(3));
                        tcgen05_commit_cg2_multicast(dp_full_addr, (uint16_t)(3));
                        int _parity_p_full = (int)((unsigned int)(gc_3 + i_3) % 2);
                        mbarrier_wait(p_full_addr, _parity_p_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _stage_dkv_empty = (int)((unsigned int)(2 * (gc_3 + i_3)) % 2);
                        int _parity_dkv_empty = (int)((unsigned int)(2 * (gc_3 + i_3)) / 2 % 2) ^ 1;
                        mbarrier_wait(dkv_empty_addr + (_stage_dkv_empty) * 8, _parity_dkv_empty);
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((mux_full_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 2) % 2)) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        int _stage_mux_full_2 = (int)((unsigned int)(6 * (gc_3 + i_3) + 2) % 2);
                        int _parity_mux_full_2 = (int)((unsigned int)(6 * (gc_3 + i_3) + 2) / 2 % 2);
                        mbarrier_wait(mux_full_addr + (_stage_mux_full_2) * 8, _parity_mux_full_2);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_10 = ((((mux_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + ((6 * (gc_3 + i_3) + 2) % 2) * 2048;
                        int _smem_desc_lo_11 = (((pds_addr) >> 4) & 0x3FFF) | 0x4000000;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 270632080;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_10), "r"(_smem_desc_lo_11), "r"((tmem_tmem + (128))), "r"(0) : "memory");
                        tcgen05_commit_cg2_multicast(mux_empty_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 2) % 2)) * 8, (uint16_t)(3));
                        int _stage_dkv_empty_1 = (int)((unsigned int)(2 * (gc_3 + i_3) + 1) % 2);
                        int _parity_dkv_empty_1 = (int)((unsigned int)(2 * (gc_3 + i_3) + 1) / 2 % 2) ^ 1;
                        mbarrier_wait(dkv_empty_addr + (_stage_dkv_empty_1) * 8, _parity_dkv_empty_1);
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((mux_full_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 2 + 1) % 2)) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        int _stage_mux_full_3 = (int)((unsigned int)(6 * (gc_3 + i_3) + 2 + 1) % 2);
                        int _parity_mux_full_3 = (int)((unsigned int)(6 * (gc_3 + i_3) + 2 + 1) / 2 % 2);
                        mbarrier_wait(mux_full_addr + (_stage_mux_full_3) * 8, _parity_mux_full_3);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_12 = ((((mux_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + ((6 * (gc_3 + i_3) + 2 + 1) % 2) * 2048;
                        int _smem_desc_lo_13 = (((pds_addr) >> 4) & 0x3FFF) | 0x4000000;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 270632080;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_12), "r"(_smem_desc_lo_13), "r"((tmem_tmem + (256))), "r"(0) : "memory");
                        tcgen05_commit_cg2_multicast(mux_empty_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 2 + 1) % 2)) * 8, (uint16_t)(3));
                        tcgen05_commit_cg2_multicast(p_used_addr, (uint16_t)(3));
                        int _parity_ds_full = (int)((unsigned int)(gc_3 + i_3) % 2);
                        mbarrier_wait(ds_full_addr, _parity_ds_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((mux_full_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 4) % 2)) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        int _stage_mux_full_4 = (int)((unsigned int)(6 * (gc_3 + i_3) + 4) % 2);
                        int _parity_mux_full_4 = (int)((unsigned int)(6 * (gc_3 + i_3) + 4) / 2 % 2);
                        mbarrier_wait(mux_full_addr + (_stage_mux_full_4) * 8, _parity_mux_full_4);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_14 = ((((mux_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + ((6 * (gc_3 + i_3) + 4) % 2) * 2048;
                        int _smem_desc_lo_15 = (((pds_addr) >> 4) & 0x3FFF) | 0x4000000;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 270632080;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_14), "r"(_smem_desc_lo_15), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        tcgen05_commit_cg2_multicast(mux_empty_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 4) % 2)) * 8, (uint16_t)(3));
                        tcgen05_commit_cg2_multicast(dkv_full_addr + ((int)((unsigned int)(2 * (gc_3 + i_3)) % 2)) * 8, (uint16_t)(3));
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((mux_full_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 4 + 1) % 2)) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        int _stage_mux_full_5 = (int)((unsigned int)(6 * (gc_3 + i_3) + 4 + 1) % 2);
                        int _parity_mux_full_5 = (int)((unsigned int)(6 * (gc_3 + i_3) + 4 + 1) / 2 % 2);
                        mbarrier_wait(mux_full_addr + (_stage_mux_full_5) * 8, _parity_mux_full_5);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_16 = ((((mux_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + ((6 * (gc_3 + i_3) + 4 + 1) % 2) * 2048;
                        int _smem_desc_lo_17 = (((pds_addr) >> 4) & 0x3FFF) | 0x4000000;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 270632080;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_16), "r"(_smem_desc_lo_17), "r"((tmem_tmem + (256))), "r"(1) : "memory");
                        tcgen05_commit_cg2_multicast(mux_empty_addr + ((int)((unsigned int)(6 * (gc_3 + i_3) + 4 + 1) % 2)) * 8, (uint16_t)(3));
                        tcgen05_commit_cg2_multicast(dkv_full_addr + ((int)((unsigned int)(2 * (gc_3 + i_3) + 1) % 2)) * 8, (uint16_t)(3));
                        tcgen05_commit_cg2_multicast(ds_used_addr, (uint16_t)(3));
                    }
                    gc_3 += blocks_3;
                    int _parity_s_empty_1 = (int)((unsigned int)gc_3 % 2) ^ 1;
                    mbarrier_wait(s_empty_addr, _parity_s_empty_1);
                    int _parity_dp_empty_1 = (int)((unsigned int)gc_3 % 2) ^ 1;
                    mbarrier_wait(dp_empty_addr, _parity_dp_empty_1);
                    int _stage_dkv_empty_2 = (int)((unsigned int)(2 * gc_3) % 2);
                    int _parity_dkv_empty_2 = (int)((unsigned int)(2 * gc_3) / 2 % 2) ^ 1;
                    mbarrier_wait(dkv_empty_addr + (_stage_dkv_empty_2) * 8, _parity_dkv_empty_2);
                    int _stage_dkv_empty_3 = (int)((unsigned int)(2 * gc_3 + 1) % 2);
                    int _parity_dkv_empty_3 = (int)((unsigned int)(2 * gc_3 + 1) / 2 % 2) ^ 1;
                    mbarrier_wait(dkv_empty_addr + (_stage_dkv_empty_3) * 8, _parity_dkv_empty_3);
                }
            }
        }
    }
    // ---- Role: metadata ----
    if (warp == 10) {
        { // metadata_main
            int token_2 = num_queries - 1 - blockIdx.x / 2;
            int lane_0_2 = lane;
            int active = topk;
            if (has_topk_length != 0) {
                int _max_1 = ((topk_length[token_2]) > (0) ? (topk_length[token_2]) : (0));
                int _min_0 = ((_max_1) < (topk) ? (_max_1) : (topk));
                active = _min_0;
            }
            long long row_base = (long long)indices_offset + (long long)token_2 * (long long)idx_stride;
            int aligned4 = (int)(((idx_stride | indices_offset) & 3) == 0);
            int last_valid = -1;
            for (int blk = (active + 127) / 128 - 1; blk >= 0; blk--) {
                int pos = blk * 128 + lane_0_2 * 4;
                int best = -1;
                if (pos < active) {
                    if (aligned4 != 0) {
                        alignas(8) int _vec_load_0[4];
                        {
                            const int4* _ivptr_2 = reinterpret_cast<const int4*>(indices + (row_base + (long long)pos) + 0);
                            int4 _ivld_2;
                            _ivld_2 = *_ivptr_2;
                            _vec_load_0[0 + 0] = _ivld_2.x;
                            _vec_load_0[0 + 1] = _ivld_2.y;
                            _vec_load_0[0 + 2] = _ivld_2.z;
                            _vec_load_0[0 + 3] = _ivld_2.w;
                        }
                        if (_vec_load_0[0] >= 0 && _vec_load_0[0] < num_kv && active > pos) {
                            best = pos;
                        }
                        if (_vec_load_0[1] >= 0 && _vec_load_0[1] < num_kv && active > pos + 1) {
                            best = pos + 1;
                        }
                        if (_vec_load_0[2] >= 0 && _vec_load_0[2] < num_kv && active > pos + 2) {
                            best = pos + 2;
                        }
                        if (_vec_load_0[3] >= 0 && _vec_load_0[3] < num_kv && active > pos + 3) {
                            best = pos + 3;
                        }
                    } else {
                        int _min_3 = ((pos) < (topk - 1) ? (pos) : (topk - 1));
                        int sv_3_0 = indices[row_base + (long long)_min_3];
                        if (sv_3_0 >= 0 && sv_3_0 < num_kv && active > pos) {
                            best = pos;
                        }
                        int _min_4 = ((pos + 1) < (topk - 1) ? (pos + 1) : (topk - 1));
                        int sv_3_1 = indices[row_base + (long long)_min_4];
                        if (sv_3_1 >= 0 && sv_3_1 < num_kv && active > pos + 1) {
                            best = pos + 1;
                        }
                        int _min_5 = ((pos + 2) < (topk - 1) ? (pos + 2) : (topk - 1));
                        int sv_3_2 = indices[row_base + (long long)_min_5];
                        if (sv_3_2 >= 0 && sv_3_2 < num_kv && active > pos + 2) {
                            best = pos + 2;
                        }
                        int _min_6 = ((pos + 3) < (topk - 1) ? (pos + 3) : (topk - 1));
                        int sv_3_3 = indices[row_base + (long long)_min_6];
                        if (sv_3_3 >= 0 && sv_3_3 < num_kv && active > pos + 3) {
                            best = pos + 3;
                        }
                    }
                }
                int _warp_redux_7;
                asm volatile("redux.sync.max.s32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_7) : "r"(best));
                best = _warp_redux_7;
                if (best >= 0) {
                    last_valid = best;
                    break;
                }
            }
            if (lane_0_2 == 0) {
                int _max_8 = (((last_valid + 128) / 128) > (1) ? ((last_valid + 128) / 128) : (1));
                blocks_word[0] = _max_8;
                mbarrier_arrive(blocks_ready_addr);
            }
            __syncwarp();
            int blocks_4 = blocks_word[0];
            int gc_4 = 0;
            if (lane_0_2 < 16) {
                #pragma unroll 1
                for (int i_4 = 0; i_4 < blocks_4; i_4++) {
                    int n_1 = blocks_4 - 1 - i_4;
                    int position = n_1 * 128 + lane_0_2 * 8;
                    alignas(8) int values[8];
                    int whole = (int)(active >= position + 8 && ((idx_stride | indices_offset) & 7) == 0);
                    if (whole != 0) {
                        alignas(8) int _vec_load_1[8];
                        {
                            uint32_t _iv_9_0;
                            uint32_t _iv_9_1;
                            uint32_t _iv_9_2;
                            uint32_t _iv_9_3;
                            uint32_t _iv_9_4;
                            uint32_t _iv_9_5;
                            uint32_t _iv_9_6;
                            uint32_t _iv_9_7;
                            asm volatile("ld.global.nc.L1::evict_first.L2::evict_normal.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                                : "=r"(_iv_9_0), "=r"(_iv_9_1), "=r"(_iv_9_2), "=r"(_iv_9_3), "=r"(_iv_9_4), "=r"(_iv_9_5), "=r"(_iv_9_6), "=r"(_iv_9_7) : "l"((const void*)(indices + (row_base + (long long)position) + (0))) : "memory");
                            _vec_load_1[0 + 0] = (int32_t)_iv_9_0;
                            _vec_load_1[0 + 1] = (int32_t)_iv_9_1;
                            _vec_load_1[0 + 2] = (int32_t)_iv_9_2;
                            _vec_load_1[0 + 3] = (int32_t)_iv_9_3;
                            _vec_load_1[0 + 4] = (int32_t)_iv_9_4;
                            _vec_load_1[0 + 5] = (int32_t)_iv_9_5;
                            _vec_load_1[0 + 6] = (int32_t)_iv_9_6;
                            _vec_load_1[0 + 7] = (int32_t)_iv_9_7;
                        }
                        values[0] = _vec_load_1[0];
                        values[1] = _vec_load_1[1];
                        values[2] = _vec_load_1[2];
                        values[3] = _vec_load_1[3];
                        values[4] = _vec_load_1[4];
                        values[5] = _vec_load_1[5];
                        values[6] = _vec_load_1[6];
                        values[7] = _vec_load_1[7];
                    } else {
                        int _min_10 = ((position) < (topk - 1) ? (position) : (topk - 1));
                        int value_2_0 = indices[row_base + (long long)_min_10];
                        if (active <= position) {
                            value_2_0 = -1;
                        }
                        values[0] = value_2_0;
                        int _min_11 = ((position + 1) < (topk - 1) ? (position + 1) : (topk - 1));
                        int value_2_1 = indices[row_base + (long long)_min_11];
                        if (active <= position + 1) {
                            value_2_1 = -1;
                        }
                        values[1] = value_2_1;
                        int _min_12 = ((position + 2) < (topk - 1) ? (position + 2) : (topk - 1));
                        int value_2_2 = indices[row_base + (long long)_min_12];
                        if (active <= position + 2) {
                            value_2_2 = -1;
                        }
                        values[2] = value_2_2;
                        int _min_13 = ((position + 3) < (topk - 1) ? (position + 3) : (topk - 1));
                        int value_2_3 = indices[row_base + (long long)_min_13];
                        if (active <= position + 3) {
                            value_2_3 = -1;
                        }
                        values[3] = value_2_3;
                        int _min_14 = ((position + 4) < (topk - 1) ? (position + 4) : (topk - 1));
                        int value_2_4 = indices[row_base + (long long)_min_14];
                        if (active <= position + 4) {
                            value_2_4 = -1;
                        }
                        values[4] = value_2_4;
                        int _min_15 = ((position + 5) < (topk - 1) ? (position + 5) : (topk - 1));
                        int value_2_5 = indices[row_base + (long long)_min_15];
                        if (active <= position + 5) {
                            value_2_5 = -1;
                        }
                        values[5] = value_2_5;
                        int _min_16 = ((position + 6) < (topk - 1) ? (position + 6) : (topk - 1));
                        int value_2_6 = indices[row_base + (long long)_min_16];
                        if (active <= position + 6) {
                            value_2_6 = -1;
                        }
                        values[6] = value_2_6;
                        int _min_17 = ((position + 7) < (topk - 1) ? (position + 7) : (topk - 1));
                        int value_2_7 = indices[row_base + (long long)_min_17];
                        if (active <= position + 7) {
                            value_2_7 = -1;
                        }
                        values[7] = value_2_7;
                    }
                    int _stage_idx_free = (int)((unsigned int)(gc_4 + i_4) % 3);
                    int _parity_idx_free = (int)((unsigned int)(gc_4 + i_4) / 3 % 2) ^ 1;
                    mbarrier_wait(idx_free_addr + (_stage_idx_free) * 8, _parity_idx_free);
                    int ok_7_0 = (int)(values[0] >= 0 && values[0] < num_kv);
                    if (ok_7_0 == 0) {
                        values[0] = -1;
                    }
                    tile_idx[(gc_4 + i_4) % 3 * 128 + lane_0_2 * 8] = values[0];
                    int ok_7_1 = (int)(values[1] >= 0 && values[1] < num_kv);
                    if (ok_7_1 == 0) {
                        values[1] = -1;
                    }
                    tile_idx[(gc_4 + i_4) % 3 * 128 + lane_0_2 * 8 + 1] = values[1];
                    int ok_7_2 = (int)(values[2] >= 0 && values[2] < num_kv);
                    if (ok_7_2 == 0) {
                        values[2] = -1;
                    }
                    tile_idx[(gc_4 + i_4) % 3 * 128 + lane_0_2 * 8 + 2] = values[2];
                    int ok_7_3 = (int)(values[3] >= 0 && values[3] < num_kv);
                    if (ok_7_3 == 0) {
                        values[3] = -1;
                    }
                    tile_idx[(gc_4 + i_4) % 3 * 128 + lane_0_2 * 8 + 3] = values[3];
                    int ok_7_4 = (int)(values[4] >= 0 && values[4] < num_kv);
                    if (ok_7_4 == 0) {
                        values[4] = -1;
                    }
                    tile_idx[(gc_4 + i_4) % 3 * 128 + lane_0_2 * 8 + 4] = values[4];
                    int ok_7_5 = (int)(values[5] >= 0 && values[5] < num_kv);
                    if (ok_7_5 == 0) {
                        values[5] = -1;
                    }
                    tile_idx[(gc_4 + i_4) % 3 * 128 + lane_0_2 * 8 + 5] = values[5];
                    int ok_7_6 = (int)(values[6] >= 0 && values[6] < num_kv);
                    if (ok_7_6 == 0) {
                        values[6] = -1;
                    }
                    tile_idx[(gc_4 + i_4) % 3 * 128 + lane_0_2 * 8 + 6] = values[6];
                    int ok_7_7 = (int)(values[7] >= 0 && values[7] < num_kv);
                    if (ok_7_7 == 0) {
                        values[7] = -1;
                    }
                    tile_idx[(gc_4 + i_4) % 3 * 128 + lane_0_2 * 8 + 7] = values[7];
                    mbarrier_arrive(idx_full_addr + ((int)((unsigned int)(gc_4 + i_4) % 3)) * 8);
                }
            }
            gc_4 += blocks_4;
        }
    }
    // ---- Role: spare ----
    if (warp == 11) {
        // idle — no tasks assigned
    }
    // ---- Role: gather ----
    if (warp >= 12 && warp <= 15) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 96;");
        { // gather_main
            int gw = warp - 12;
            int own_1 = cta_rank * 64;
            mbarrier_wait(blocks_ready_addr, 0);
            int blocks_5 = blocks_word[0];
            int gc_5 = 0;
            if (elect_sync()) {
                #pragma unroll 1
                for (int i_5 = 0; i_5 < blocks_5; i_5++) {
                    int _stage_idx_full_3 = (int)((unsigned int)(gc_5 + i_5) % 3);
                    int _parity_idx_full_3 = (int)((unsigned int)(gc_5 + i_5) / 3 % 2);
                    mbarrier_wait(idx_full_addr + (_stage_idx_full_3) * 8, _parity_idx_full_3);
                    alignas(8) int idx[16];
                    idx[0] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 4 * gw];
                    idx[1] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 4 * gw + 1];
                    idx[2] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 4 * gw + 2];
                    idx[3] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 4 * gw + 3];
                    idx[4] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 16 + 4 * gw];
                    idx[5] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 16 + 4 * gw + 1];
                    idx[6] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 16 + 4 * gw + 2];
                    idx[7] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 16 + 4 * gw + 3];
                    idx[8] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 32 + 4 * gw];
                    idx[9] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 32 + 4 * gw + 1];
                    idx[10] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 32 + 4 * gw + 2];
                    idx[11] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 32 + 4 * gw + 3];
                    idx[12] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 48 + 4 * gw];
                    idx[13] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 48 + 4 * gw + 1];
                    idx[14] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 48 + 4 * gw + 2];
                    idx[15] = tile_idx[(gc_5 + i_5) % 3 * 128 + own_1 + 48 + 4 * gw + 3];
                    mbarrier_arrive(idx_free_addr + ((int)((unsigned int)(gc_5 + i_5) % 3)) * 8);
                    int _stage_v_empty = (int)((unsigned int)(2 * (gc_5 + i_5)) % 2);
                    int _parity_v_empty = (int)((unsigned int)(2 * (gc_5 + i_5)) / 2 % 2) ^ 1;
                    mbarrier_wait(v_empty_addr + (_stage_v_empty) * 8, _parity_v_empty);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512)), "l"((&kv_latent)), "r"(0), "r"(idx[0]), "r"(idx[1]), "r"(idx[2]), "r"(idx[3]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 8192), "l"((&kv_latent)), "r"(64), "r"(idx[0]), "r"(idx[1]), "r"(idx[2]), "r"(idx[3]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 16384), "l"((&kv_latent)), "r"(128), "r"(idx[0]), "r"(idx[1]), "r"(idx[2]), "r"(idx[3]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 24576), "l"((&kv_latent)), "r"(192), "r"(idx[0]), "r"(idx[1]), "r"(idx[2]), "r"(idx[3]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 2048), "l"((&kv_latent)), "r"(0), "r"(idx[4]), "r"(idx[5]), "r"(idx[6]), "r"(idx[7]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 10240), "l"((&kv_latent)), "r"(64), "r"(idx[4]), "r"(idx[5]), "r"(idx[6]), "r"(idx[7]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 18432), "l"((&kv_latent)), "r"(128), "r"(idx[4]), "r"(idx[5]), "r"(idx[6]), "r"(idx[7]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 26624), "l"((&kv_latent)), "r"(192), "r"(idx[4]), "r"(idx[5]), "r"(idx[6]), "r"(idx[7]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 4096), "l"((&kv_latent)), "r"(0), "r"(idx[8]), "r"(idx[9]), "r"(idx[10]), "r"(idx[11]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 12288), "l"((&kv_latent)), "r"(64), "r"(idx[8]), "r"(idx[9]), "r"(idx[10]), "r"(idx[11]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 20480), "l"((&kv_latent)), "r"(128), "r"(idx[8]), "r"(idx[9]), "r"(idx[10]), "r"(idx[11]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 28672), "l"((&kv_latent)), "r"(192), "r"(idx[8]), "r"(idx[9]), "r"(idx[10]), "r"(idx[11]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 6144), "l"((&kv_latent)), "r"(0), "r"(idx[12]), "r"(idx[13]), "r"(idx[14]), "r"(idx[15]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 14336), "l"((&kv_latent)), "r"(64), "r"(idx[12]), "r"(idx[13]), "r"(idx[14]), "r"(idx[15]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 22528), "l"((&kv_latent)), "r"(128), "r"(idx[12]), "r"(idx[13]), "r"(idx[14]), "r"(idx[15]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)(2 * (gc_5 + i_5) % 2 * 32768 + gw * 512) + 30720), "l"((&kv_latent)), "r"(192), "r"(idx[12]), "r"(idx[13]), "r"(idx[14]), "r"(idx[15]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5)) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    int _stage_v_empty_1 = (int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2);
                    int _parity_v_empty_1 = (int)((unsigned int)(2 * (gc_5 + i_5) + 1) / 2 % 2) ^ 1;
                    mbarrier_wait(v_empty_addr + (_stage_v_empty_1) * 8, _parity_v_empty_1);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512)), "l"((&kv_latent)), "r"(256), "r"(idx[0]), "r"(idx[1]), "r"(idx[2]), "r"(idx[3]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 8192), "l"((&kv_latent)), "r"(320), "r"(idx[0]), "r"(idx[1]), "r"(idx[2]), "r"(idx[3]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 16384), "l"((&kv_latent)), "r"(384), "r"(idx[0]), "r"(idx[1]), "r"(idx[2]), "r"(idx[3]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 24576), "l"((&kv_latent)), "r"(448), "r"(idx[0]), "r"(idx[1]), "r"(idx[2]), "r"(idx[3]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 2048), "l"((&kv_latent)), "r"(256), "r"(idx[4]), "r"(idx[5]), "r"(idx[6]), "r"(idx[7]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 10240), "l"((&kv_latent)), "r"(320), "r"(idx[4]), "r"(idx[5]), "r"(idx[6]), "r"(idx[7]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 18432), "l"((&kv_latent)), "r"(384), "r"(idx[4]), "r"(idx[5]), "r"(idx[6]), "r"(idx[7]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 26624), "l"((&kv_latent)), "r"(448), "r"(idx[4]), "r"(idx[5]), "r"(idx[6]), "r"(idx[7]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 4096), "l"((&kv_latent)), "r"(256), "r"(idx[8]), "r"(idx[9]), "r"(idx[10]), "r"(idx[11]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 12288), "l"((&kv_latent)), "r"(320), "r"(idx[8]), "r"(idx[9]), "r"(idx[10]), "r"(idx[11]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 20480), "l"((&kv_latent)), "r"(384), "r"(idx[8]), "r"(idx[9]), "r"(idx[10]), "r"(idx[11]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 28672), "l"((&kv_latent)), "r"(448), "r"(idx[8]), "r"(idx[9]), "r"(idx[10]), "r"(idx[11]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 6144), "l"((&kv_latent)), "r"(256), "r"(idx[12]), "r"(idx[13]), "r"(idx[14]), "r"(idx[15]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 14336), "l"((&kv_latent)), "r"(320), "r"(idx[12]), "r"(idx[13]), "r"(idx[14]), "r"(idx[15]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 22528), "l"((&kv_latent)), "r"(384), "r"(idx[12]), "r"(idx[13]), "r"(idx[14]), "r"(idx[15]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(v_ring_addr + (unsigned int)((2 * (gc_5 + i_5) + 1) % 2 * 32768 + gw * 512) + 30720), "l"((&kv_latent)), "r"(448), "r"(idx[12]), "r"(idx[13]), "r"(idx[14]), "r"(idx[15]), "r"(((v_full_addr + ((int)((unsigned int)(2 * (gc_5 + i_5) + 1) % 2)) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    int _parity_kr_empty = (int)((unsigned int)(gc_5 + i_5) % 2) ^ 1;
                    mbarrier_wait(kr_empty_addr, _parity_kr_empty);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kr_addr + (unsigned int)(gw * 512)), "l"((&k_rope)), "r"(0), "r"(idx[0]), "r"(idx[1]), "r"(idx[2]), "r"(idx[3]), "r"(((kr_full_addr) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kr_addr + (unsigned int)(gw * 512) + 2048), "l"((&k_rope)), "r"(0), "r"(idx[4]), "r"(idx[5]), "r"(idx[6]), "r"(idx[7]), "r"(((kr_full_addr) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kr_addr + (unsigned int)(gw * 512) + 4096), "l"((&k_rope)), "r"(0), "r"(idx[8]), "r"(idx[9]), "r"(idx[10]), "r"(idx[11]), "r"(((kr_full_addr) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kr_addr + (unsigned int)(gw * 512) + 6144), "l"((&k_rope)), "r"(0), "r"(idx[12]), "r"(idx[13]), "r"(idx[14]), "r"(idx[15]), "r"(((kr_full_addr) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                }
                gc_5 += blocks_5;
                int _stage_v_empty_2 = (int)((unsigned int)(2 * gc_5) % 2);
                int _parity_v_empty_2 = (int)((unsigned int)(2 * gc_5) / 2 % 2) ^ 1;
                mbarrier_wait(v_empty_addr + (_stage_v_empty_2) * 8, _parity_v_empty_2);
                int _stage_v_empty_3 = (int)((unsigned int)(2 * gc_5 + 1) % 2);
                int _parity_v_empty_3 = (int)((unsigned int)(2 * gc_5 + 1) / 2 % 2) ^ 1;
                mbarrier_wait(v_empty_addr + (_stage_v_empty_3) * 8, _parity_v_empty_3);
                int _parity_kr_empty_1 = (int)((unsigned int)gc_5 % 2) ^ 1;
                mbarrier_wait(kr_empty_addr, _parity_kr_empty_1);
            }
        }
    }

    // Cleanup
}

} // extern "C"
