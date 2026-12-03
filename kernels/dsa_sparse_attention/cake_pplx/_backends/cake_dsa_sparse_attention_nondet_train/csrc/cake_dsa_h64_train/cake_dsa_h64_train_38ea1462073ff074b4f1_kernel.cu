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




union MmaSmemDesc {
    uint64_t u64;
    uint32_t u32[2];
};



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




__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}





__device__ __forceinline__ void tma_4d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int w, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5}], [%6];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(w),
           "r"(mbar_addr) : "memory");
}



__device__ __forceinline__ void tma_store_4d(
    const void *tmap, int x, int y, int z, int w, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3, %4}], [%5];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(w), "r"(smem_addr) : "memory");
}


__device__ __forceinline__ void tcgen05_commit(int mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
}

extern "C" {

__global__ __launch_bounds__(640, LAUNCH_MIN_BLOCKS) void
kernel_cake_dsa_h64_train_38ea1462073ff074b4f1(const __grid_constant__ CUtensorMap q_latent, const __grid_constant__ CUtensorMap q_rope, const __grid_constant__ CUtensorMap dout, const __grid_constant__ CUtensorMap dq_latent, const __grid_constant__ CUtensorMap dq_rope, const __grid_constant__ CUtensorMap kv_latent, const __grid_constant__ CUtensorMap k_rope, float* __restrict__ lse, float* __restrict__ delta, __nv_bfloat16* __restrict__ out, __nv_bfloat16* __restrict__ o_lo, int* __restrict__ indices, int* __restrict__ topk_length, float* __restrict__ dkv_f32, float* __restrict__ dkr_f32, int dkv_stride, int dkr_stride, int dkr_col0, int* __restrict__ dkv_dst_map, int dkv_has_map, int num_queries, int num_kv, int topk, int idx_stride, int indices_offset, int has_topk_length, int token_base, int token_step, float scale_log2, float sm_scale, int pass_lo, int pass_hi, int dq_mode, float* __restrict__ dq_partial, int* __restrict__ key_scratch, int* __restrict__ pass_counts, int num_heads, int wsel)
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
    #define qdo_full_addr (mbar_base + 0)
    #define stats_lse_addr (mbar_base + 8)
    #define stats_delta_addr (mbar_base + 16)
    #define blocks_ready_addr (mbar_base + 24)
    #define dq_done_addr (mbar_base + 32)
    #define idx_full_addr (mbar_base + 40)
    #define idx_free_addr (mbar_base + 56)
    #define k_full_addr (mbar_base + 72)
    #define k_free_addr (mbar_base + 80)
    #define s_full_addr (mbar_base + 88)
    #define s_free_addr (mbar_base + 96)
    #define dp_full_addr (mbar_base + 104)
    #define dp_free_addr (mbar_base + 112)
    #define p_full_addr (mbar_base + 120)
    #define p_free_addr (mbar_base + 128)
    #define ds_full_addr (mbar_base + 136)
    #define ds_free_addr (mbar_base + 144)
    #define dkr_full_addr (mbar_base + 152)
    #define dkr_drained_addr (mbar_base + 160)
    #define dkv_a_full_addr (mbar_base + 168)
    #define dkv_a_drained_addr (mbar_base + 176)
    #define dkv_b_full_addr (mbar_base + 184)
    #define dkv_b_drained_addr (mbar_base + 192)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    __nv_bfloat16* qdo_k = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int qdo_k_addr = smem + 1024;
    __nv_bfloat16* qdo_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int qdo_mn_addr = smem + 1024;
    __nv_bfloat16* qr_k = reinterpret_cast<__nv_bfloat16*>(smem_raw + 132096);
    const int qr_k_addr = smem + 132096;
    __nv_bfloat16* qr_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 132096);
    const int qr_mn_addr = smem + 132096;
    __nv_bfloat16* v_k = reinterpret_cast<__nv_bfloat16*>(smem_raw + 140288);
    const int v_k_addr = smem + 140288;
    __nv_bfloat16* k_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 140288);
    const int k_mn_addr = smem + 140288;
    __nv_bfloat16* kr_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 205824);
    const int kr_mn_addr = smem + 205824;
    __nv_bfloat16* kr_k = reinterpret_cast<__nv_bfloat16*>(smem_raw + 205824);
    const int kr_k_addr = smem + 205824;
    __nv_bfloat16* k_blk = reinterpret_cast<__nv_bfloat16*>(smem_raw + 140288);
    const int k_blk_addr = smem + 140288;
    __nv_bfloat16* p_k = reinterpret_cast<__nv_bfloat16*>(smem_raw + 214016);
    const int p_k_addr = smem + 214016;
    __nv_bfloat16* ds_k = reinterpret_cast<__nv_bfloat16*>(smem_raw + 222208);
    const int ds_k_addr = smem + 222208;
    __nv_bfloat16* ds_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 222208);
    const int ds_mn_addr = smem + 222208;
    float* stats = reinterpret_cast<float*>(smem_raw + 230400);
    const int stats_addr = smem + 230400;
    int* tile_idx = reinterpret_cast<int*>(smem_raw + 230912);
    const int tile_idx_addr = smem + 230912;
    uint8_t* validity8 = reinterpret_cast<uint8_t*>(smem_raw + 230912);
    const int validity8_addr = smem + 230912;
    unsigned int* validity32 = reinterpret_cast<unsigned int*>(smem_raw + 230912);
    const int validity32_addr = smem + 230912;
    int* blocks_word = reinterpret_cast<int*>(smem_raw + 231552);
    const int blocks_word_addr = smem + 231552;

    // Kernel setup ops
    if (warp == 17 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&q_latent))) : "memory"); }
    if (warp == 17 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&q_rope))) : "memory"); }
    if (warp == 17 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&dout))) : "memory"); }
    if (warp == 0 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&kv_latent))) : "memory"); }
    if (warp == 0 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&k_rope))) : "memory"); }
    if (warp == 4 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&dq_latent))) : "memory"); }
    if (warp == 4 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&dq_rope))) : "memory"); }

    // Mbarrier init (25 barriers at smem_raw[0..200))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // qdo_full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // stats_lse: 1 barriers, init_count=32
            mbarrier_init(smem + 8, 32);
            // stats_delta: 1 barriers, init_count=256
            mbarrier_init(smem + 16, 256);
            // blocks_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 24, 1);
            // dq_done: 1 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            // idx_full: 2 barriers, init_count=8
            mbarrier_init(smem + 40, 8);
            mbarrier_init(smem + 48, 8);
            // idx_free: 2 barriers, init_count=388
            mbarrier_init(smem + 56, 388);
            mbarrier_init(smem + 64, 388);
            // k_full: 1 barriers, init_count=4
            mbarrier_init(smem + 72, 4);
            // k_free: 1 barriers, init_count=1
            mbarrier_init(smem + 80, 1);
            // s_full: 1 barriers, init_count=1
            mbarrier_init(smem + 88, 1);
            // s_free: 1 barriers, init_count=128
            mbarrier_init(smem + 96, 128);
            // dp_full: 1 barriers, init_count=1
            mbarrier_init(smem + 104, 1);
            // dp_free: 1 barriers, init_count=128
            mbarrier_init(smem + 112, 128);
            // p_full: 1 barriers, init_count=128
            mbarrier_init(smem + 120, 128);
            // p_free: 1 barriers, init_count=1
            mbarrier_init(smem + 128, 1);
            // ds_full: 1 barriers, init_count=128
            mbarrier_init(smem + 136, 128);
            // ds_free: 1 barriers, init_count=1
            mbarrier_init(smem + 144, 1);
            // dkr_full: 1 barriers, init_count=1
            mbarrier_init(smem + 152, 1);
            // dkr_drained: 1 barriers, init_count=256
            mbarrier_init(smem + 160, 256);
            // dkv_a_full: 1 barriers, init_count=1
            mbarrier_init(smem + 168, 1);
            // dkv_a_drained: 1 barriers, init_count=256
            mbarrier_init(smem + 176, 256);
            // dkv_b_full: 1 barriers, init_count=1
            mbarrier_init(smem + 184, 1);
            // dkv_b_drained: 1 barriers, init_count=256
            mbarrier_init(smem + 192, 256);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 200);
    if (warp == 4) {
        int _tmem_hold = smem + 200;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_tmem = taddr;

    // ---- Role: gather ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
        { // gather_main
            int pw = warp;
            mbarrier_wait_hint(blocks_ready_addr, 0, 10000000);
            int blocks = blocks_word[0];
            if (elect_sync()) {
                #pragma unroll 1
                for (int i = 0; i < blocks; i++) {
                    int slot = i % 2;
                    int _stage_idx_full = (int)((unsigned int)i % 2);
                    int _parity_idx_full = (int)((unsigned int)i / 2 % 2);
                    mbarrier_wait_hint(idx_full_addr + (_stage_idx_full) * 8, _parity_idx_full, 10000000);
                    alignas(8) int rows[16];
                    rows[0] = tile_idx[slot * 80 + pw * 4];
                    rows[1] = tile_idx[slot * 80 + pw * 4 + 1];
                    rows[2] = tile_idx[slot * 80 + pw * 4 + 2];
                    rows[3] = tile_idx[slot * 80 + pw * 4 + 3];
                    rows[4] = tile_idx[slot * 80 + 16 + pw * 4];
                    rows[5] = tile_idx[slot * 80 + 16 + pw * 4 + 1];
                    rows[6] = tile_idx[slot * 80 + 16 + pw * 4 + 2];
                    rows[7] = tile_idx[slot * 80 + 16 + pw * 4 + 3];
                    rows[8] = tile_idx[slot * 80 + 32 + pw * 4];
                    rows[9] = tile_idx[slot * 80 + 32 + pw * 4 + 1];
                    rows[10] = tile_idx[slot * 80 + 32 + pw * 4 + 2];
                    rows[11] = tile_idx[slot * 80 + 32 + pw * 4 + 3];
                    rows[12] = tile_idx[slot * 80 + 48 + pw * 4];
                    rows[13] = tile_idx[slot * 80 + 48 + pw * 4 + 1];
                    rows[14] = tile_idx[slot * 80 + 48 + pw * 4 + 2];
                    rows[15] = tile_idx[slot * 80 + 48 + pw * 4 + 3];
                    mbarrier_arrive(idx_free_addr + ((int)((unsigned int)i % 2)) * 8);
                    int _parity_k_free = (int)((unsigned int)i % 2) ^ 1;
                    mbarrier_wait_hint(k_free_addr, _parity_k_free, 10000000);
                    mbarrier_arrive_expect_tx(k_full_addr, 18432);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(0), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 2048 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(0), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 4096 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(0), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 6144 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(0), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 8192 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(64), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 8192 + 2048 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(64), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 8192 + 4096 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(64), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 8192 + 6144 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(64), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 16384 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(128), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 16384 + 2048 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(128), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 16384 + 4096 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(128), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 16384 + 6144 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(128), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 24576 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(192), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 24576 + 2048 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(192), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 24576 + 4096 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(192), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 24576 + 6144 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(192), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 32768 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(256), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 32768 + 2048 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(256), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 32768 + 4096 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(256), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 32768 + 6144 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(256), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 40960 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(320), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 40960 + 2048 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(320), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 40960 + 4096 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(320), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 40960 + 6144 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(320), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 49152 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(384), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 49152 + 2048 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(384), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 49152 + 4096 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(384), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 49152 + 6144 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(384), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 57344 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(448), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 57344 + 2048 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(448), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 57344 + 4096 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(448), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 57344 + 6144 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(448), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 65536 + (unsigned int)(pw * 512)), "l"((&k_rope)), "r"(0), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 65536 + 2048 + (unsigned int)(pw * 512)), "l"((&k_rope)), "r"(0), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 65536 + 4096 + (unsigned int)(pw * 512)), "l"((&k_rope)), "r"(0), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(k_blk_addr + 65536 + 6144 + (unsigned int)(pw * 512)), "l"((&k_rope)), "r"(0), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                }
            }
        }
    }
    // ---- Role: compute ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 128;");
        { // compute_main
            int item = token_base + token_step * blockIdx.x;
            int item_token = ((wsel < 0) ? item >> 1 : item);
            int item_head = ((wsel < 0) ? (item & 1) * 64 : wsel * 64);
            int lane_0 = lane;
            int w = warp - 4;
            int lane_base = (tid & 96) << 16;
            mbarrier_wait_hint(blocks_ready_addr, 0, 10000000);
            int blocks_1 = blocks_word[0];
            mbarrier_wait_hint(stats_lse_addr, 0, 10000000);
            int h0 = w * 16 + lane_0 / 4;
            float lse0 = stats[h0];
            float lse1 = stats[h0 + 8];
            float dl0 = 0.0f;
            float dl1 = 0.0f;
            int kb = 2 * (lane_0 % 4);
            int r8 = lane_0 % 8;
            int m4 = lane_0 / 8;
            int kbase = m4 / 2 * 8 + r8;
            int hchunk = (2 * w + m4 % 2 ^ r8) * 16;
            #pragma unroll 1
            for (int i_1 = 0; i_1 < blocks_1; i_1++) {
                int slot_1 = i_1 % 2;
                int _stage_idx_full_1 = (int)((unsigned int)i_1 % 2);
                int _parity_idx_full_1 = (int)((unsigned int)i_1 / 2 % 2);
                mbarrier_wait_hint(idx_full_addr + (_stage_idx_full_1) * 8, _parity_idx_full_1, 10000000);
                unsigned int v0 = validity32[slot_1 * 80 + 64];
                unsigned int v1 = validity32[slot_1 * 80 + 65];
                mbarrier_arrive(idx_free_addr + ((int)((unsigned int)i_1 % 2)) * 8);
                int _parity_s_full = (int)((unsigned int)i_1 % 2);
                mbarrier_wait_hint(s_full_addr, _parity_s_full, 10000000);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) float s[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&s[0])), "=r"(*reinterpret_cast<uint32_t*>(&s[1])), "=r"(*reinterpret_cast<uint32_t*>(&s[2])), "=r"(*reinterpret_cast<uint32_t*>(&s[3])), "=r"(*reinterpret_cast<uint32_t*>(&s[4])), "=r"(*reinterpret_cast<uint32_t*>(&s[5])), "=r"(*reinterpret_cast<uint32_t*>(&s[6])), "=r"(*reinterpret_cast<uint32_t*>(&s[7])), "=r"(*reinterpret_cast<uint32_t*>(&s[8])), "=r"(*reinterpret_cast<uint32_t*>(&s[9])), "=r"(*reinterpret_cast<uint32_t*>(&s[10])), "=r"(*reinterpret_cast<uint32_t*>(&s[11])), "=r"(*reinterpret_cast<uint32_t*>(&s[12])), "=r"(*reinterpret_cast<uint32_t*>(&s[13])), "=r"(*reinterpret_cast<uint32_t*>(&s[14])), "=r"(*reinterpret_cast<uint32_t*>(&s[15])), "=r"(*reinterpret_cast<uint32_t*>(&s[16])), "=r"(*reinterpret_cast<uint32_t*>(&s[17])), "=r"(*reinterpret_cast<uint32_t*>(&s[18])), "=r"(*reinterpret_cast<uint32_t*>(&s[19])), "=r"(*reinterpret_cast<uint32_t*>(&s[20])), "=r"(*reinterpret_cast<uint32_t*>(&s[21])), "=r"(*reinterpret_cast<uint32_t*>(&s[22])), "=r"(*reinterpret_cast<uint32_t*>(&s[23])), "=r"(*reinterpret_cast<uint32_t*>(&s[24])), "=r"(*reinterpret_cast<uint32_t*>(&s[25])), "=r"(*reinterpret_cast<uint32_t*>(&s[26])), "=r"(*reinterpret_cast<uint32_t*>(&s[27])), "=r"(*reinterpret_cast<uint32_t*>(&s[28])), "=r"(*reinterpret_cast<uint32_t*>(&s[29])), "=r"(*reinterpret_cast<uint32_t*>(&s[30])), "=r"(*reinterpret_cast<uint32_t*>(&s[31]))
                    : "r"(tmem_tmem + lane_base + 0));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                alignas(8) float p[32];
                float _exp2_0 = approx_exp2(__fmaf_rn(s[0], scale_log2, -lse0));
                p[0] = _exp2_0;
                float _exp2_1 = approx_exp2(__fmaf_rn(s[2], scale_log2, -lse1));
                p[2] = _exp2_1;
                unsigned int bit_15_0 = v0 >> (unsigned int)kb & 1;
                if (bit_15_0 == 0) {
                    p[0] = 0.0f;
                    p[2] = 0.0f;
                }
                float _exp2_2 = approx_exp2(__fmaf_rn(s[1], scale_log2, -lse0));
                p[1] = _exp2_2;
                float _exp2_3 = approx_exp2(__fmaf_rn(s[3], scale_log2, -lse1));
                p[3] = _exp2_3;
                unsigned int bit_15_1 = v0 >> (unsigned int)(1 + kb) & 1;
                if (bit_15_1 == 0) {
                    p[1] = 0.0f;
                    p[3] = 0.0f;
                }
                float _exp2_4 = approx_exp2(__fmaf_rn(s[4], scale_log2, -lse0));
                p[4] = _exp2_4;
                float _exp2_5 = approx_exp2(__fmaf_rn(s[6], scale_log2, -lse1));
                p[6] = _exp2_5;
                unsigned int bit_15_2 = v0 >> (unsigned int)(8 + kb) & 1;
                if (bit_15_2 == 0) {
                    p[4] = 0.0f;
                    p[6] = 0.0f;
                }
                float _exp2_6 = approx_exp2(__fmaf_rn(s[5], scale_log2, -lse0));
                p[5] = _exp2_6;
                float _exp2_7 = approx_exp2(__fmaf_rn(s[7], scale_log2, -lse1));
                p[7] = _exp2_7;
                unsigned int bit_15_3 = v0 >> (unsigned int)(9 + kb) & 1;
                if (bit_15_3 == 0) {
                    p[5] = 0.0f;
                    p[7] = 0.0f;
                }
                float _exp2_8 = approx_exp2(__fmaf_rn(s[8], scale_log2, -lse0));
                p[8] = _exp2_8;
                float _exp2_9 = approx_exp2(__fmaf_rn(s[10], scale_log2, -lse1));
                p[10] = _exp2_9;
                unsigned int bit_15_4 = v0 >> (unsigned int)(16 + kb) & 1;
                if (bit_15_4 == 0) {
                    p[8] = 0.0f;
                    p[10] = 0.0f;
                }
                float _exp2_10 = approx_exp2(__fmaf_rn(s[9], scale_log2, -lse0));
                p[9] = _exp2_10;
                float _exp2_11 = approx_exp2(__fmaf_rn(s[11], scale_log2, -lse1));
                p[11] = _exp2_11;
                unsigned int bit_15_5 = v0 >> (unsigned int)(17 + kb) & 1;
                if (bit_15_5 == 0) {
                    p[9] = 0.0f;
                    p[11] = 0.0f;
                }
                float _exp2_12 = approx_exp2(__fmaf_rn(s[12], scale_log2, -lse0));
                p[12] = _exp2_12;
                float _exp2_13 = approx_exp2(__fmaf_rn(s[14], scale_log2, -lse1));
                p[14] = _exp2_13;
                unsigned int bit_15_6 = v0 >> (unsigned int)(24 + kb) & 1;
                if (bit_15_6 == 0) {
                    p[12] = 0.0f;
                    p[14] = 0.0f;
                }
                float _exp2_14 = approx_exp2(__fmaf_rn(s[13], scale_log2, -lse0));
                p[13] = _exp2_14;
                float _exp2_15 = approx_exp2(__fmaf_rn(s[15], scale_log2, -lse1));
                p[15] = _exp2_15;
                unsigned int bit_15_7 = v0 >> (unsigned int)(25 + kb) & 1;
                if (bit_15_7 == 0) {
                    p[13] = 0.0f;
                    p[15] = 0.0f;
                }
                float _exp2_16 = approx_exp2(__fmaf_rn(s[16], scale_log2, -lse0));
                p[16] = _exp2_16;
                float _exp2_17 = approx_exp2(__fmaf_rn(s[18], scale_log2, -lse1));
                p[18] = _exp2_17;
                unsigned int bit_15_8 = v1 >> (unsigned int)kb & 1;
                if (bit_15_8 == 0) {
                    p[16] = 0.0f;
                    p[18] = 0.0f;
                }
                float _exp2_18 = approx_exp2(__fmaf_rn(s[17], scale_log2, -lse0));
                p[17] = _exp2_18;
                float _exp2_19 = approx_exp2(__fmaf_rn(s[19], scale_log2, -lse1));
                p[19] = _exp2_19;
                unsigned int bit_15_9 = v1 >> (unsigned int)(1 + kb) & 1;
                if (bit_15_9 == 0) {
                    p[17] = 0.0f;
                    p[19] = 0.0f;
                }
                float _exp2_20 = approx_exp2(__fmaf_rn(s[20], scale_log2, -lse0));
                p[20] = _exp2_20;
                float _exp2_21 = approx_exp2(__fmaf_rn(s[22], scale_log2, -lse1));
                p[22] = _exp2_21;
                unsigned int bit_15_10 = v1 >> (unsigned int)(8 + kb) & 1;
                if (bit_15_10 == 0) {
                    p[20] = 0.0f;
                    p[22] = 0.0f;
                }
                float _exp2_22 = approx_exp2(__fmaf_rn(s[21], scale_log2, -lse0));
                p[21] = _exp2_22;
                float _exp2_23 = approx_exp2(__fmaf_rn(s[23], scale_log2, -lse1));
                p[23] = _exp2_23;
                unsigned int bit_15_11 = v1 >> (unsigned int)(9 + kb) & 1;
                if (bit_15_11 == 0) {
                    p[21] = 0.0f;
                    p[23] = 0.0f;
                }
                float _exp2_24 = approx_exp2(__fmaf_rn(s[24], scale_log2, -lse0));
                p[24] = _exp2_24;
                float _exp2_25 = approx_exp2(__fmaf_rn(s[26], scale_log2, -lse1));
                p[26] = _exp2_25;
                unsigned int bit_15_12 = v1 >> (unsigned int)(16 + kb) & 1;
                if (bit_15_12 == 0) {
                    p[24] = 0.0f;
                    p[26] = 0.0f;
                }
                float _exp2_26 = approx_exp2(__fmaf_rn(s[25], scale_log2, -lse0));
                p[25] = _exp2_26;
                float _exp2_27 = approx_exp2(__fmaf_rn(s[27], scale_log2, -lse1));
                p[27] = _exp2_27;
                unsigned int bit_15_13 = v1 >> (unsigned int)(17 + kb) & 1;
                if (bit_15_13 == 0) {
                    p[25] = 0.0f;
                    p[27] = 0.0f;
                }
                float _exp2_28 = approx_exp2(__fmaf_rn(s[28], scale_log2, -lse0));
                p[28] = _exp2_28;
                float _exp2_29 = approx_exp2(__fmaf_rn(s[30], scale_log2, -lse1));
                p[30] = _exp2_29;
                unsigned int bit_15_14 = v1 >> (unsigned int)(24 + kb) & 1;
                if (bit_15_14 == 0) {
                    p[28] = 0.0f;
                    p[30] = 0.0f;
                }
                float _exp2_30 = approx_exp2(__fmaf_rn(s[29], scale_log2, -lse0));
                p[29] = _exp2_30;
                float _exp2_31 = approx_exp2(__fmaf_rn(s[31], scale_log2, -lse1));
                p[31] = _exp2_31;
                unsigned int bit_15_15 = v1 >> (unsigned int)(25 + kb) & 1;
                if (bit_15_15 == 0) {
                    p[29] = 0.0f;
                    p[31] = 0.0f;
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(s_free_addr);
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                int _parity_p_free = (int)((unsigned int)i_1 % 2) ^ 1;
                mbarrier_wait_hint(p_free_addr, _parity_p_free, 10000000);
                alignas(8) unsigned int p_bf16[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(p[_lp*2 + 0], p[_lp*2+1 + 0]));
                    p_bf16[_lp] = *(uint32_t*)&_bf2;
                }
                unsigned int paddr_1_0 = p_k_addr + (unsigned int)(kbase * 128) + (unsigned int)hchunk;
                uint32_t _stmatrix_addr_32 = static_cast<uint32_t>(paddr_1_0);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_32), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[3]))
                    : "memory");
                unsigned int paddr_1_1 = p_k_addr + (unsigned int)((kbase + 16) * 128) + (unsigned int)hchunk;
                uint32_t _stmatrix_addr_33 = static_cast<uint32_t>(paddr_1_1);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_33), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[7]))
                    : "memory");
                unsigned int paddr_1_2 = p_k_addr + (unsigned int)((kbase + 32) * 128) + (unsigned int)hchunk;
                uint32_t _stmatrix_addr_34 = static_cast<uint32_t>(paddr_1_2);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_34), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[11]))
                    : "memory");
                unsigned int paddr_1_3 = p_k_addr + (unsigned int)((kbase + 48) * 128) + (unsigned int)hchunk;
                uint32_t _stmatrix_addr_35 = static_cast<uint32_t>(paddr_1_3);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_35), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&p_bf16[15]))
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(p_full_addr);
                int _parity_dp_full = (int)((unsigned int)i_1 % 2);
                mbarrier_wait_hint(dp_full_addr, _parity_dp_full, 10000000);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) float dp[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&dp[0])), "=r"(*reinterpret_cast<uint32_t*>(&dp[1])), "=r"(*reinterpret_cast<uint32_t*>(&dp[2])), "=r"(*reinterpret_cast<uint32_t*>(&dp[3])), "=r"(*reinterpret_cast<uint32_t*>(&dp[4])), "=r"(*reinterpret_cast<uint32_t*>(&dp[5])), "=r"(*reinterpret_cast<uint32_t*>(&dp[6])), "=r"(*reinterpret_cast<uint32_t*>(&dp[7])), "=r"(*reinterpret_cast<uint32_t*>(&dp[8])), "=r"(*reinterpret_cast<uint32_t*>(&dp[9])), "=r"(*reinterpret_cast<uint32_t*>(&dp[10])), "=r"(*reinterpret_cast<uint32_t*>(&dp[11])), "=r"(*reinterpret_cast<uint32_t*>(&dp[12])), "=r"(*reinterpret_cast<uint32_t*>(&dp[13])), "=r"(*reinterpret_cast<uint32_t*>(&dp[14])), "=r"(*reinterpret_cast<uint32_t*>(&dp[15])), "=r"(*reinterpret_cast<uint32_t*>(&dp[16])), "=r"(*reinterpret_cast<uint32_t*>(&dp[17])), "=r"(*reinterpret_cast<uint32_t*>(&dp[18])), "=r"(*reinterpret_cast<uint32_t*>(&dp[19])), "=r"(*reinterpret_cast<uint32_t*>(&dp[20])), "=r"(*reinterpret_cast<uint32_t*>(&dp[21])), "=r"(*reinterpret_cast<uint32_t*>(&dp[22])), "=r"(*reinterpret_cast<uint32_t*>(&dp[23])), "=r"(*reinterpret_cast<uint32_t*>(&dp[24])), "=r"(*reinterpret_cast<uint32_t*>(&dp[25])), "=r"(*reinterpret_cast<uint32_t*>(&dp[26])), "=r"(*reinterpret_cast<uint32_t*>(&dp[27])), "=r"(*reinterpret_cast<uint32_t*>(&dp[28])), "=r"(*reinterpret_cast<uint32_t*>(&dp[29])), "=r"(*reinterpret_cast<uint32_t*>(&dp[30])), "=r"(*reinterpret_cast<uint32_t*>(&dp[31]))
                    : "r"(tmem_tmem + lane_base + 0 + 1048576));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(dp_free_addr);
                if (i_1 == 0) {
                    mbarrier_wait_hint(stats_delta_addr, 0, 10000000);
                    dl0 = stats[64 + h0];
                    dl1 = stats[64 + h0 + 8];
                }
                alignas(8) float ds[32];
                ds[0] = p[0] * (dp[0] - dl0) * sm_scale;
                ds[2] = p[2] * (dp[2] - dl1) * sm_scale;
                ds[1] = p[1] * (dp[1] - dl0) * sm_scale;
                ds[3] = p[3] * (dp[3] - dl1) * sm_scale;
                ds[4] = p[4] * (dp[4] - dl0) * sm_scale;
                ds[6] = p[6] * (dp[6] - dl1) * sm_scale;
                ds[5] = p[5] * (dp[5] - dl0) * sm_scale;
                ds[7] = p[7] * (dp[7] - dl1) * sm_scale;
                ds[8] = p[8] * (dp[8] - dl0) * sm_scale;
                ds[10] = p[10] * (dp[10] - dl1) * sm_scale;
                ds[9] = p[9] * (dp[9] - dl0) * sm_scale;
                ds[11] = p[11] * (dp[11] - dl1) * sm_scale;
                ds[12] = p[12] * (dp[12] - dl0) * sm_scale;
                ds[14] = p[14] * (dp[14] - dl1) * sm_scale;
                ds[13] = p[13] * (dp[13] - dl0) * sm_scale;
                ds[15] = p[15] * (dp[15] - dl1) * sm_scale;
                ds[16] = p[16] * (dp[16] - dl0) * sm_scale;
                ds[18] = p[18] * (dp[18] - dl1) * sm_scale;
                ds[17] = p[17] * (dp[17] - dl0) * sm_scale;
                ds[19] = p[19] * (dp[19] - dl1) * sm_scale;
                ds[20] = p[20] * (dp[20] - dl0) * sm_scale;
                ds[22] = p[22] * (dp[22] - dl1) * sm_scale;
                ds[21] = p[21] * (dp[21] - dl0) * sm_scale;
                ds[23] = p[23] * (dp[23] - dl1) * sm_scale;
                ds[24] = p[24] * (dp[24] - dl0) * sm_scale;
                ds[26] = p[26] * (dp[26] - dl1) * sm_scale;
                ds[25] = p[25] * (dp[25] - dl0) * sm_scale;
                ds[27] = p[27] * (dp[27] - dl1) * sm_scale;
                ds[28] = p[28] * (dp[28] - dl0) * sm_scale;
                ds[30] = p[30] * (dp[30] - dl1) * sm_scale;
                ds[29] = p[29] * (dp[29] - dl0) * sm_scale;
                ds[31] = p[31] * (dp[31] - dl1) * sm_scale;
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                int _parity_ds_free = (int)((unsigned int)i_1 % 2) ^ 1;
                mbarrier_wait_hint(ds_free_addr, _parity_ds_free, 10000000);
                alignas(8) unsigned int ds_bf16[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ds[_lp*2 + 0], ds[_lp*2+1 + 0]));
                    ds_bf16[_lp] = *(uint32_t*)&_bf2;
                }
                unsigned int daddr_1_0 = ds_k_addr + (unsigned int)(kbase * 128) + (unsigned int)hchunk;
                uint32_t _stmatrix_addr_36 = static_cast<uint32_t>(daddr_1_0);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_36), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[3]))
                    : "memory");
                unsigned int daddr_1_1 = ds_k_addr + (unsigned int)((kbase + 16) * 128) + (unsigned int)hchunk;
                uint32_t _stmatrix_addr_37 = static_cast<uint32_t>(daddr_1_1);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_37), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[7]))
                    : "memory");
                unsigned int daddr_1_2 = ds_k_addr + (unsigned int)((kbase + 32) * 128) + (unsigned int)hchunk;
                uint32_t _stmatrix_addr_38 = static_cast<uint32_t>(daddr_1_2);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_38), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[11]))
                    : "memory");
                unsigned int daddr_1_3 = ds_k_addr + (unsigned int)((kbase + 48) * 128) + (unsigned int)hchunk;
                uint32_t _stmatrix_addr_39 = static_cast<uint32_t>(daddr_1_3);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(_stmatrix_addr_39), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&ds_bf16[15]))
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(ds_full_addr);
            }
            mbarrier_wait_hint(dq_done_addr, 0, 10000000);
            asm volatile("tcgen05.fence::after_thread_sync;");
            alignas(8) float dq_1_0[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_0[31]))
                : "r"(tmem_tmem + lane_base + 192 + 0 + 0));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int dq_bf16_1_0[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dq_1_0[_lp*2 + 0], dq_1_0[_lp*2+1 + 0]));
                dq_bf16_1_0[_lp] = *(uint32_t*)&_bf2;
            }
            int qhead_2_0 = 8 * (m4 / 2) + r8;
            int qchunk_1_0 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_0 = k_blk_addr + (unsigned int)(w / 2 * 8192) + (unsigned int)(qhead_2_0 * 128) + (unsigned int)((qchunk_1_0 ^ r8) * 16);
            uint32_t _stmatrix_addr_40 = static_cast<uint32_t>(qaddr_1_0);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_40), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[3]))
                : "memory");
            int qhead_2_1 = 16 + 8 * (m4 / 2) + r8;
            int qchunk_1_1 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_1 = k_blk_addr + (unsigned int)(w / 2 * 8192) + (unsigned int)(qhead_2_1 * 128) + (unsigned int)((qchunk_1_1 ^ r8) * 16);
            uint32_t _stmatrix_addr_41 = static_cast<uint32_t>(qaddr_1_1);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_41), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[7]))
                : "memory");
            int qhead_2_2 = 32 + 8 * (m4 / 2) + r8;
            int qchunk_1_2 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_2 = k_blk_addr + (unsigned int)(w / 2 * 8192) + (unsigned int)(qhead_2_2 * 128) + (unsigned int)((qchunk_1_2 ^ r8) * 16);
            uint32_t _stmatrix_addr_42 = static_cast<uint32_t>(qaddr_1_2);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_42), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[11]))
                : "memory");
            int qhead_2_3 = 48 + 8 * (m4 / 2) + r8;
            int qchunk_1_3 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_3 = k_blk_addr + (unsigned int)(w / 2 * 8192) + (unsigned int)(qhead_2_3 * 128) + (unsigned int)((qchunk_1_3 ^ r8) * 16);
            uint32_t _stmatrix_addr_43 = static_cast<uint32_t>(qaddr_1_3);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_43), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_0[15]))
                : "memory");
            alignas(8) float dq_1_1[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[15])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[16])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[17])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[18])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[19])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[20])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[21])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[22])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[23])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[24])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[25])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[26])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[27])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[28])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[29])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[30])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_1[31]))
                : "r"(tmem_tmem + lane_base + 192 + 0 + 1048576));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int dq_bf16_1_1[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dq_1_1[_lp*2 + 0], dq_1_1[_lp*2+1 + 0]));
                dq_bf16_1_1[_lp] = *(uint32_t*)&_bf2;
            }
            int qhead_2_4 = 8 * (m4 / 2) + r8;
            int qchunk_1_4 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_4 = k_blk_addr + (unsigned int)(w / 2 * 8192) + (unsigned int)(qhead_2_4 * 128) + (unsigned int)((qchunk_1_4 ^ r8) * 16);
            uint32_t _stmatrix_addr_44 = static_cast<uint32_t>(qaddr_1_4);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_44), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[0])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[1])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[2])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[3]))
                : "memory");
            int qhead_2_5 = 16 + 8 * (m4 / 2) + r8;
            int qchunk_1_5 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_5 = k_blk_addr + (unsigned int)(w / 2 * 8192) + (unsigned int)(qhead_2_5 * 128) + (unsigned int)((qchunk_1_5 ^ r8) * 16);
            uint32_t _stmatrix_addr_45 = static_cast<uint32_t>(qaddr_1_5);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_45), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[4])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[5])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[6])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[7]))
                : "memory");
            int qhead_2_6 = 32 + 8 * (m4 / 2) + r8;
            int qchunk_1_6 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_6 = k_blk_addr + (unsigned int)(w / 2 * 8192) + (unsigned int)(qhead_2_6 * 128) + (unsigned int)((qchunk_1_6 ^ r8) * 16);
            uint32_t _stmatrix_addr_46 = static_cast<uint32_t>(qaddr_1_6);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_46), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[8])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[9])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[10])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[11]))
                : "memory");
            int qhead_2_7 = 48 + 8 * (m4 / 2) + r8;
            int qchunk_1_7 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_7 = k_blk_addr + (unsigned int)(w / 2 * 8192) + (unsigned int)(qhead_2_7 * 128) + (unsigned int)((qchunk_1_7 ^ r8) * 16);
            uint32_t _stmatrix_addr_47 = static_cast<uint32_t>(qaddr_1_7);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_47), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[12])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[13])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[14])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_1[15]))
                : "memory");
            alignas(8) float dq_1_2[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[1])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[3])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[5])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[6])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[7])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[8])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[9])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[10])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[11])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[12])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[13])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[14])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[15])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[16])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[17])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[18])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[19])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[20])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[21])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[22])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[23])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[24])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[25])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[26])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[27])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[28])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[29])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[30])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_2[31]))
                : "r"(tmem_tmem + lane_base + 192 + 64 + 0));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int dq_bf16_1_r_0[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dq_1_2[_lp*2 + 0], dq_1_2[_lp*2+1 + 0]));
                dq_bf16_1_r_0[_lp] = *(uint32_t*)&_bf2;
            }
            int qhead_2_8 = 8 * (m4 / 2) + r8;
            int qchunk_1_8 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_8 = k_blk_addr + (unsigned int)((2 + w / 2) * 8192) + (unsigned int)(qhead_2_8 * 128) + (unsigned int)((qchunk_1_8 ^ r8) * 16);
            uint32_t _stmatrix_addr_48 = static_cast<uint32_t>(qaddr_1_8);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_48), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[3]))
                : "memory");
            int qhead_2_9 = 16 + 8 * (m4 / 2) + r8;
            int qchunk_1_9 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_9 = k_blk_addr + (unsigned int)((2 + w / 2) * 8192) + (unsigned int)(qhead_2_9 * 128) + (unsigned int)((qchunk_1_9 ^ r8) * 16);
            uint32_t _stmatrix_addr_49 = static_cast<uint32_t>(qaddr_1_9);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_49), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[7]))
                : "memory");
            int qhead_2_10 = 32 + 8 * (m4 / 2) + r8;
            int qchunk_1_10 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_10 = k_blk_addr + (unsigned int)((2 + w / 2) * 8192) + (unsigned int)(qhead_2_10 * 128) + (unsigned int)((qchunk_1_10 ^ r8) * 16);
            uint32_t _stmatrix_addr_50 = static_cast<uint32_t>(qaddr_1_10);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_50), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[11]))
                : "memory");
            int qhead_2_11 = 48 + 8 * (m4 / 2) + r8;
            int qchunk_1_11 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_11 = k_blk_addr + (unsigned int)((2 + w / 2) * 8192) + (unsigned int)(qhead_2_11 * 128) + (unsigned int)((qchunk_1_11 ^ r8) * 16);
            uint32_t _stmatrix_addr_51 = static_cast<uint32_t>(qaddr_1_11);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_51), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_0[15]))
                : "memory");
            alignas(8) float dq_1_3[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[1])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[2])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[3])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[5])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[6])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[7])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[8])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[9])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[10])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[11])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[12])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[13])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[14])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[15])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[16])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[17])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[18])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[19])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[20])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[21])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[22])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[23])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[24])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[25])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[26])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[27])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[28])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[29])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[30])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_3[31]))
                : "r"(tmem_tmem + lane_base + 192 + 64 + 1048576));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int dq_bf16_1_r_1[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dq_1_3[_lp*2 + 0], dq_1_3[_lp*2+1 + 0]));
                dq_bf16_1_r_1[_lp] = *(uint32_t*)&_bf2;
            }
            int qhead_2_12 = 8 * (m4 / 2) + r8;
            int qchunk_1_12 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_12 = k_blk_addr + (unsigned int)((2 + w / 2) * 8192) + (unsigned int)(qhead_2_12 * 128) + (unsigned int)((qchunk_1_12 ^ r8) * 16);
            uint32_t _stmatrix_addr_52 = static_cast<uint32_t>(qaddr_1_12);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_52), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[0])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[1])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[2])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[3]))
                : "memory");
            int qhead_2_13 = 16 + 8 * (m4 / 2) + r8;
            int qchunk_1_13 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_13 = k_blk_addr + (unsigned int)((2 + w / 2) * 8192) + (unsigned int)(qhead_2_13 * 128) + (unsigned int)((qchunk_1_13 ^ r8) * 16);
            uint32_t _stmatrix_addr_53 = static_cast<uint32_t>(qaddr_1_13);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_53), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[4])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[5])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[6])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[7]))
                : "memory");
            int qhead_2_14 = 32 + 8 * (m4 / 2) + r8;
            int qchunk_1_14 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_14 = k_blk_addr + (unsigned int)((2 + w / 2) * 8192) + (unsigned int)(qhead_2_14 * 128) + (unsigned int)((qchunk_1_14 ^ r8) * 16);
            uint32_t _stmatrix_addr_54 = static_cast<uint32_t>(qaddr_1_14);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_54), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[8])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[9])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[10])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[11]))
                : "memory");
            int qhead_2_15 = 48 + 8 * (m4 / 2) + r8;
            int qchunk_1_15 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_15 = k_blk_addr + (unsigned int)((2 + w / 2) * 8192) + (unsigned int)(qhead_2_15 * 128) + (unsigned int)((qchunk_1_15 ^ r8) * 16);
            uint32_t _stmatrix_addr_55 = static_cast<uint32_t>(qaddr_1_15);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_55), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[12])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[13])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[14])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_1[15]))
                : "memory");
            alignas(8) float dq_1_4[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[1])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[2])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[3])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[4])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[5])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[6])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[7])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[8])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[9])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[10])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[11])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[12])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[13])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[14])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[15])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[16])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[17])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[18])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[19])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[20])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[21])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[22])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[23])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[24])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[25])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[26])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[27])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[28])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[29])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[30])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_4[31]))
                : "r"(tmem_tmem + lane_base + 192 + 128 + 0));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int dq_bf16_1_r_2[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dq_1_4[_lp*2 + 0], dq_1_4[_lp*2+1 + 0]));
                dq_bf16_1_r_2[_lp] = *(uint32_t*)&_bf2;
            }
            int qhead_2_16 = 8 * (m4 / 2) + r8;
            int qchunk_1_16 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_16 = k_blk_addr + (unsigned int)((4 + w / 2) * 8192) + (unsigned int)(qhead_2_16 * 128) + (unsigned int)((qchunk_1_16 ^ r8) * 16);
            uint32_t _stmatrix_addr_56 = static_cast<uint32_t>(qaddr_1_16);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_56), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[0])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[1])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[2])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[3]))
                : "memory");
            int qhead_2_17 = 16 + 8 * (m4 / 2) + r8;
            int qchunk_1_17 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_17 = k_blk_addr + (unsigned int)((4 + w / 2) * 8192) + (unsigned int)(qhead_2_17 * 128) + (unsigned int)((qchunk_1_17 ^ r8) * 16);
            uint32_t _stmatrix_addr_57 = static_cast<uint32_t>(qaddr_1_17);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_57), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[4])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[5])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[6])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[7]))
                : "memory");
            int qhead_2_18 = 32 + 8 * (m4 / 2) + r8;
            int qchunk_1_18 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_18 = k_blk_addr + (unsigned int)((4 + w / 2) * 8192) + (unsigned int)(qhead_2_18 * 128) + (unsigned int)((qchunk_1_18 ^ r8) * 16);
            uint32_t _stmatrix_addr_58 = static_cast<uint32_t>(qaddr_1_18);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_58), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[8])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[9])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[10])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[11]))
                : "memory");
            int qhead_2_19 = 48 + 8 * (m4 / 2) + r8;
            int qchunk_1_19 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_19 = k_blk_addr + (unsigned int)((4 + w / 2) * 8192) + (unsigned int)(qhead_2_19 * 128) + (unsigned int)((qchunk_1_19 ^ r8) * 16);
            uint32_t _stmatrix_addr_59 = static_cast<uint32_t>(qaddr_1_19);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_59), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[12])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[13])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[14])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_2[15]))
                : "memory");
            alignas(8) float dq_1_5[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[1])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[2])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[3])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[4])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[5])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[6])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[7])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[8])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[9])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[10])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[11])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[12])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[13])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[14])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[15])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[16])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[17])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[18])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[19])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[20])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[21])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[22])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[23])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[24])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[25])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[26])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[27])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[28])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[29])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[30])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_5[31]))
                : "r"(tmem_tmem + lane_base + 192 + 128 + 1048576));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int dq_bf16_1_r_3[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dq_1_5[_lp*2 + 0], dq_1_5[_lp*2+1 + 0]));
                dq_bf16_1_r_3[_lp] = *(uint32_t*)&_bf2;
            }
            int qhead_2_20 = 8 * (m4 / 2) + r8;
            int qchunk_1_20 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_20 = k_blk_addr + (unsigned int)((4 + w / 2) * 8192) + (unsigned int)(qhead_2_20 * 128) + (unsigned int)((qchunk_1_20 ^ r8) * 16);
            uint32_t _stmatrix_addr_60 = static_cast<uint32_t>(qaddr_1_20);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_60), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[0])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[1])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[2])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[3]))
                : "memory");
            int qhead_2_21 = 16 + 8 * (m4 / 2) + r8;
            int qchunk_1_21 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_21 = k_blk_addr + (unsigned int)((4 + w / 2) * 8192) + (unsigned int)(qhead_2_21 * 128) + (unsigned int)((qchunk_1_21 ^ r8) * 16);
            uint32_t _stmatrix_addr_61 = static_cast<uint32_t>(qaddr_1_21);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_61), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[4])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[5])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[6])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[7]))
                : "memory");
            int qhead_2_22 = 32 + 8 * (m4 / 2) + r8;
            int qchunk_1_22 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_22 = k_blk_addr + (unsigned int)((4 + w / 2) * 8192) + (unsigned int)(qhead_2_22 * 128) + (unsigned int)((qchunk_1_22 ^ r8) * 16);
            uint32_t _stmatrix_addr_62 = static_cast<uint32_t>(qaddr_1_22);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_62), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[8])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[9])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[10])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[11]))
                : "memory");
            int qhead_2_23 = 48 + 8 * (m4 / 2) + r8;
            int qchunk_1_23 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_23 = k_blk_addr + (unsigned int)((4 + w / 2) * 8192) + (unsigned int)(qhead_2_23 * 128) + (unsigned int)((qchunk_1_23 ^ r8) * 16);
            uint32_t _stmatrix_addr_63 = static_cast<uint32_t>(qaddr_1_23);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_63), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[12])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[13])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[14])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_3[15]))
                : "memory");
            alignas(8) float dq_1_6[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[1])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[2])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[3])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[4])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[5])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[6])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[7])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[8])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[9])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[10])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[11])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[12])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[13])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[14])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[15])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[16])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[17])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[18])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[19])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[20])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[21])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[22])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[23])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[24])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[25])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[26])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[27])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[28])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[29])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[30])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_6[31]))
                : "r"(tmem_tmem + lane_base + 192 + 192 + 0));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int dq_bf16_1_r_4[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dq_1_6[_lp*2 + 0], dq_1_6[_lp*2+1 + 0]));
                dq_bf16_1_r_4[_lp] = *(uint32_t*)&_bf2;
            }
            int qhead_2_24 = 8 * (m4 / 2) + r8;
            int qchunk_1_24 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_24 = k_blk_addr + (unsigned int)((6 + w / 2) * 8192) + (unsigned int)(qhead_2_24 * 128) + (unsigned int)((qchunk_1_24 ^ r8) * 16);
            uint32_t _stmatrix_addr_64 = static_cast<uint32_t>(qaddr_1_24);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_64), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[0])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[1])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[2])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[3]))
                : "memory");
            int qhead_2_25 = 16 + 8 * (m4 / 2) + r8;
            int qchunk_1_25 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_25 = k_blk_addr + (unsigned int)((6 + w / 2) * 8192) + (unsigned int)(qhead_2_25 * 128) + (unsigned int)((qchunk_1_25 ^ r8) * 16);
            uint32_t _stmatrix_addr_65 = static_cast<uint32_t>(qaddr_1_25);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_65), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[4])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[5])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[6])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[7]))
                : "memory");
            int qhead_2_26 = 32 + 8 * (m4 / 2) + r8;
            int qchunk_1_26 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_26 = k_blk_addr + (unsigned int)((6 + w / 2) * 8192) + (unsigned int)(qhead_2_26 * 128) + (unsigned int)((qchunk_1_26 ^ r8) * 16);
            uint32_t _stmatrix_addr_66 = static_cast<uint32_t>(qaddr_1_26);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_66), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[8])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[9])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[10])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[11]))
                : "memory");
            int qhead_2_27 = 48 + 8 * (m4 / 2) + r8;
            int qchunk_1_27 = 4 * (w % 2) + m4 % 2;
            unsigned int qaddr_1_27 = k_blk_addr + (unsigned int)((6 + w / 2) * 8192) + (unsigned int)(qhead_2_27 * 128) + (unsigned int)((qchunk_1_27 ^ r8) * 16);
            uint32_t _stmatrix_addr_67 = static_cast<uint32_t>(qaddr_1_27);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_67), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[12])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[13])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[14])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_4[15]))
                : "memory");
            alignas(8) float dq_1_7[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[1])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[2])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[3])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[4])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[5])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[6])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[7])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[8])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[9])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[10])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[11])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[12])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[13])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[14])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[15])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[16])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[17])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[18])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[19])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[20])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[21])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[22])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[23])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[24])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[25])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[26])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[27])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[28])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[29])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[30])), "=r"(*reinterpret_cast<uint32_t*>(&dq_1_7[31]))
                : "r"(tmem_tmem + lane_base + 192 + 192 + 1048576));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int dq_bf16_1_r_5[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dq_1_7[_lp*2 + 0], dq_1_7[_lp*2+1 + 0]));
                dq_bf16_1_r_5[_lp] = *(uint32_t*)&_bf2;
            }
            int qhead_2_28 = 8 * (m4 / 2) + r8;
            int qchunk_1_28 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_28 = k_blk_addr + (unsigned int)((6 + w / 2) * 8192) + (unsigned int)(qhead_2_28 * 128) + (unsigned int)((qchunk_1_28 ^ r8) * 16);
            uint32_t _stmatrix_addr_68 = static_cast<uint32_t>(qaddr_1_28);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_68), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[0])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[1])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[2])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[3]))
                : "memory");
            int qhead_2_29 = 16 + 8 * (m4 / 2) + r8;
            int qchunk_1_29 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_29 = k_blk_addr + (unsigned int)((6 + w / 2) * 8192) + (unsigned int)(qhead_2_29 * 128) + (unsigned int)((qchunk_1_29 ^ r8) * 16);
            uint32_t _stmatrix_addr_69 = static_cast<uint32_t>(qaddr_1_29);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_69), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[4])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[5])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[6])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[7]))
                : "memory");
            int qhead_2_30 = 32 + 8 * (m4 / 2) + r8;
            int qchunk_1_30 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_30 = k_blk_addr + (unsigned int)((6 + w / 2) * 8192) + (unsigned int)(qhead_2_30 * 128) + (unsigned int)((qchunk_1_30 ^ r8) * 16);
            uint32_t _stmatrix_addr_70 = static_cast<uint32_t>(qaddr_1_30);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_70), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[8])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[9])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[10])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[11]))
                : "memory");
            int qhead_2_31 = 48 + 8 * (m4 / 2) + r8;
            int qchunk_1_31 = 4 * (w % 2) + 2 + m4 % 2;
            unsigned int qaddr_1_31 = k_blk_addr + (unsigned int)((6 + w / 2) * 8192) + (unsigned int)(qhead_2_31 * 128) + (unsigned int)((qchunk_1_31 ^ r8) * 16);
            uint32_t _stmatrix_addr_71 = static_cast<uint32_t>(qaddr_1_31);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_71), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[12])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[13])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[14])), "r"(*reinterpret_cast<const uint32_t*>(&dq_bf16_1_r_5[15]))
                : "memory");
            alignas(8) float dqr[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=r"(*reinterpret_cast<uint32_t*>(&dqr[0])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[1])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[2])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[3])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[4])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[5])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[6])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[7])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[8])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[9])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[10])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[11])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[12])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[13])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[14])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[15])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[16])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[17])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[18])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[19])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[20])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[21])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[22])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[23])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[24])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[25])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[26])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[27])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[28])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[29])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[30])), "=r"(*reinterpret_cast<uint32_t*>(&dqr[31]))
                : "r"(tmem_tmem + lane_base + 448));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int dqr_bf16[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(dqr[_lp*2 + 0], dqr[_lp*2+1 + 0]));
                dqr_bf16[_lp] = *(uint32_t*)&_bf2;
            }
            int rhead_1_0 = 8 * (m4 / 2) + r8;
            int rchunk_1_0 = 2 * w + m4 % 2;
            unsigned int raddr_1_0 = k_blk_addr + 65536 + (unsigned int)(rhead_1_0 * 128) + (unsigned int)((rchunk_1_0 ^ r8) * 16);
            uint32_t _stmatrix_addr_72 = static_cast<uint32_t>(raddr_1_0);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_72), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[3]))
                : "memory");
            int rhead_1_1 = 16 + 8 * (m4 / 2) + r8;
            int rchunk_1_1 = 2 * w + m4 % 2;
            unsigned int raddr_1_1 = k_blk_addr + 65536 + (unsigned int)(rhead_1_1 * 128) + (unsigned int)((rchunk_1_1 ^ r8) * 16);
            uint32_t _stmatrix_addr_73 = static_cast<uint32_t>(raddr_1_1);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_73), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[7]))
                : "memory");
            int rhead_1_2 = 32 + 8 * (m4 / 2) + r8;
            int rchunk_1_2 = 2 * w + m4 % 2;
            unsigned int raddr_1_2 = k_blk_addr + 65536 + (unsigned int)(rhead_1_2 * 128) + (unsigned int)((rchunk_1_2 ^ r8) * 16);
            uint32_t _stmatrix_addr_74 = static_cast<uint32_t>(raddr_1_2);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_74), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[11]))
                : "memory");
            int rhead_1_3 = 48 + 8 * (m4 / 2) + r8;
            int rchunk_1_3 = 2 * w + m4 % 2;
            unsigned int raddr_1_3 = k_blk_addr + 65536 + (unsigned int)(rhead_1_3 * 128) + (unsigned int)((rchunk_1_3 ^ r8) * 16);
            uint32_t _stmatrix_addr_75 = static_cast<uint32_t>(raddr_1_3);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                :: "r"(_stmatrix_addr_75), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&dqr_bf16[15]))
                : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;");
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (w == 0) {
                if (elect_sync()) {
                    tma_store_4d((&dq_latent), 0, item_head, 0, item_token, k_blk_addr);
                    tma_store_4d((&dq_latent), 0, item_head, 1, item_token, k_blk_addr + 8192);
                    tma_store_4d((&dq_latent), 0, item_head, 2, item_token, k_blk_addr + 16384);
                    tma_store_4d((&dq_latent), 0, item_head, 3, item_token, k_blk_addr + 24576);
                    tma_store_4d((&dq_latent), 0, item_head, 4, item_token, k_blk_addr + 32768);
                    tma_store_4d((&dq_latent), 0, item_head, 5, item_token, k_blk_addr + 40960);
                    tma_store_4d((&dq_latent), 0, item_head, 6, item_token, k_blk_addr + 49152);
                    tma_store_4d((&dq_latent), 0, item_head, 7, item_token, k_blk_addr + 57344);
                    tma_store_4d((&dq_rope), 0, item_head, 0, item_token, k_blk_addr + 65536);
                    asm volatile("cp.async.bulk.commit_group;");
                    asm volatile("cp.async.bulk.wait_group 0;");
                }
            }
        }
    }
    // ---- Role: reduce ----
    if (warp >= 8 && warp <= 15) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 112;");
        { // reduce_main
            int lane_0_1 = lane;
            int w2 = (warp - 8) % 4;
            int wg = (warp - 8) / 4;
            int lane_base_1 = (tid & 96) << 16;
            int item_1 = token_base + token_step * blockIdx.x;
            int item_token_1 = ((wsel < 0) ? item_1 >> 1 : item_1);
            int item_head_1 = ((wsel < 0) ? (item_1 & 1) * 64 : wsel * 64);
            int dv = warp - 8;
            int dunit = 2 * (lane_0_1 % 4);
            int dchunk = 8192 * (lane_0_1 / 4);
            int lrow = dv;
            long long gidx = ((long long)item_token_1 * (long long)num_heads + (long long)(item_head_1 + lrow)) * 512ll + (long long)(lane_0_1 * 16);
            alignas(8) unsigned int o0[4];
            alignas(8) unsigned int l0[4];
            alignas(8) unsigned int o1[4];
            alignas(8) unsigned int l1[4];
            if (item_head_1 + lrow < num_heads) {
                {
                    uint4 _uv4_0 = *reinterpret_cast<const uint4*>(out + gidx + 0);
                    o0[0 + 0] = _uv4_0.x;
                    o0[0 + 1] = _uv4_0.y;
                    o0[0 + 2] = _uv4_0.z;
                    o0[0 + 3] = _uv4_0.w;
                }
                {
                    uint4 _uv4_1 = *reinterpret_cast<const uint4*>(o_lo + gidx + 0);
                    l0[0 + 0] = _uv4_1.x;
                    l0[0 + 1] = _uv4_1.y;
                    l0[0 + 2] = _uv4_1.z;
                    l0[0 + 3] = _uv4_1.w;
                }
                {
                    uint4 _uv4_2 = *reinterpret_cast<const uint4*>(out + (gidx + 8ll) + 0);
                    o1[0 + 0] = _uv4_2.x;
                    o1[0 + 1] = _uv4_2.y;
                    o1[0 + 2] = _uv4_2.z;
                    o1[0 + 3] = _uv4_2.w;
                }
                {
                    uint4 _uv4_3 = *reinterpret_cast<const uint4*>(o_lo + (gidx + 8ll) + 0);
                    l1[0 + 0] = _uv4_3.x;
                    l1[0 + 1] = _uv4_3.y;
                    l1[0 + 2] = _uv4_3.z;
                    l1[0 + 3] = _uv4_3.w;
                }
            }
            int lrow_0 = dv + 8;
            long long gidx_0 = ((long long)item_token_1 * (long long)num_heads + (long long)(item_head_1 + lrow_0)) * 512ll + (long long)(lane_0_1 * 16);
            alignas(8) unsigned int o0_0[4];
            alignas(8) unsigned int l0_0[4];
            alignas(8) unsigned int o1_0[4];
            alignas(8) unsigned int l1_0[4];
            if (item_head_1 + lrow_0 < num_heads) {
                {
                    uint4 _uv4_4 = *reinterpret_cast<const uint4*>(out + gidx_0 + 0);
                    o0_0[0 + 0] = _uv4_4.x;
                    o0_0[0 + 1] = _uv4_4.y;
                    o0_0[0 + 2] = _uv4_4.z;
                    o0_0[0 + 3] = _uv4_4.w;
                }
                {
                    uint4 _uv4_5 = *reinterpret_cast<const uint4*>(o_lo + gidx_0 + 0);
                    l0_0[0 + 0] = _uv4_5.x;
                    l0_0[0 + 1] = _uv4_5.y;
                    l0_0[0 + 2] = _uv4_5.z;
                    l0_0[0 + 3] = _uv4_5.w;
                }
                {
                    uint4 _uv4_6 = *reinterpret_cast<const uint4*>(out + (gidx_0 + 8ll) + 0);
                    o1_0[0 + 0] = _uv4_6.x;
                    o1_0[0 + 1] = _uv4_6.y;
                    o1_0[0 + 2] = _uv4_6.z;
                    o1_0[0 + 3] = _uv4_6.w;
                }
                {
                    uint4 _uv4_7 = *reinterpret_cast<const uint4*>(o_lo + (gidx_0 + 8ll) + 0);
                    l1_0[0 + 0] = _uv4_7.x;
                    l1_0[0 + 1] = _uv4_7.y;
                    l1_0[0 + 2] = _uv4_7.z;
                    l1_0[0 + 3] = _uv4_7.w;
                }
            }
            int lrow_1 = dv + 16;
            long long gidx_1 = ((long long)item_token_1 * (long long)num_heads + (long long)(item_head_1 + lrow_1)) * 512ll + (long long)(lane_0_1 * 16);
            alignas(8) unsigned int o0_1[4];
            alignas(8) unsigned int l0_1[4];
            alignas(8) unsigned int o1_1[4];
            alignas(8) unsigned int l1_1[4];
            if (item_head_1 + lrow_1 < num_heads) {
                {
                    uint4 _uv4_8 = *reinterpret_cast<const uint4*>(out + gidx_1 + 0);
                    o0_1[0 + 0] = _uv4_8.x;
                    o0_1[0 + 1] = _uv4_8.y;
                    o0_1[0 + 2] = _uv4_8.z;
                    o0_1[0 + 3] = _uv4_8.w;
                }
                {
                    uint4 _uv4_9 = *reinterpret_cast<const uint4*>(o_lo + gidx_1 + 0);
                    l0_1[0 + 0] = _uv4_9.x;
                    l0_1[0 + 1] = _uv4_9.y;
                    l0_1[0 + 2] = _uv4_9.z;
                    l0_1[0 + 3] = _uv4_9.w;
                }
                {
                    uint4 _uv4_10 = *reinterpret_cast<const uint4*>(out + (gidx_1 + 8ll) + 0);
                    o1_1[0 + 0] = _uv4_10.x;
                    o1_1[0 + 1] = _uv4_10.y;
                    o1_1[0 + 2] = _uv4_10.z;
                    o1_1[0 + 3] = _uv4_10.w;
                }
                {
                    uint4 _uv4_11 = *reinterpret_cast<const uint4*>(o_lo + (gidx_1 + 8ll) + 0);
                    l1_1[0 + 0] = _uv4_11.x;
                    l1_1[0 + 1] = _uv4_11.y;
                    l1_1[0 + 2] = _uv4_11.z;
                    l1_1[0 + 3] = _uv4_11.w;
                }
            }
            int lrow_2 = dv + 24;
            long long gidx_2 = ((long long)item_token_1 * (long long)num_heads + (long long)(item_head_1 + lrow_2)) * 512ll + (long long)(lane_0_1 * 16);
            alignas(8) unsigned int o0_2[4];
            alignas(8) unsigned int l0_2[4];
            alignas(8) unsigned int o1_2[4];
            alignas(8) unsigned int l1_2[4];
            if (item_head_1 + lrow_2 < num_heads) {
                {
                    uint4 _uv4_12 = *reinterpret_cast<const uint4*>(out + gidx_2 + 0);
                    o0_2[0 + 0] = _uv4_12.x;
                    o0_2[0 + 1] = _uv4_12.y;
                    o0_2[0 + 2] = _uv4_12.z;
                    o0_2[0 + 3] = _uv4_12.w;
                }
                {
                    uint4 _uv4_13 = *reinterpret_cast<const uint4*>(o_lo + gidx_2 + 0);
                    l0_2[0 + 0] = _uv4_13.x;
                    l0_2[0 + 1] = _uv4_13.y;
                    l0_2[0 + 2] = _uv4_13.z;
                    l0_2[0 + 3] = _uv4_13.w;
                }
                {
                    uint4 _uv4_14 = *reinterpret_cast<const uint4*>(out + (gidx_2 + 8ll) + 0);
                    o1_2[0 + 0] = _uv4_14.x;
                    o1_2[0 + 1] = _uv4_14.y;
                    o1_2[0 + 2] = _uv4_14.z;
                    o1_2[0 + 3] = _uv4_14.w;
                }
                {
                    uint4 _uv4_15 = *reinterpret_cast<const uint4*>(o_lo + (gidx_2 + 8ll) + 0);
                    l1_2[0 + 0] = _uv4_15.x;
                    l1_2[0 + 1] = _uv4_15.y;
                    l1_2[0 + 2] = _uv4_15.z;
                    l1_2[0 + 3] = _uv4_15.w;
                }
            }
            mbarrier_wait_hint(qdo_full_addr, 0, 10000000);
            int lrow_3 = dv;
            float total = 0.0f;
            if (item_head_1 + lrow_3 < num_heads) {
                int drow = dchunk + lrow_3 / 16 * 2048 + 1024 + lrow_3 % 16 * 64;
                alignas(8) unsigned int smem_bf16x2[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow + (dunit ^ lrow_3 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2[_pair]) << 16);
                    (&unpack_bf16[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2[_pair]) & 0xffff0000u);
                }
                alignas(8) unsigned int smem_bf16x2_0[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_0[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow + (dunit + 1 ^ lrow_3 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_0[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_0[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_0[_pair]) << 16);
                    (&unpack_bf16_0[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_0[_pair]) & 0xffff0000u);
                }
                float _cvt_f32_bf16_16;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_16) : "h"((uint16_t)(o1[3] >> 16)));
                float _cvt_f32_bf16_17;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_17) : "h"((uint16_t)(l1[3] >> 16)));
                float _cvt_f32_bf16_18;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_18) : "h"((uint16_t)(o1[3] & 65535)));
                float _cvt_f32_bf16_19;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_19) : "h"((uint16_t)(l1[3] & 65535)));
                float _cvt_f32_bf16_20;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_20) : "h"((uint16_t)(o1[2] >> 16)));
                float _cvt_f32_bf16_21;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_21) : "h"((uint16_t)(l1[2] >> 16)));
                float _cvt_f32_bf16_22;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_22) : "h"((uint16_t)(o1[2] & 65535)));
                float _cvt_f32_bf16_23;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_23) : "h"((uint16_t)(l1[2] & 65535)));
                float _cvt_f32_bf16_24;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_24) : "h"((uint16_t)(o1[1] >> 16)));
                float _cvt_f32_bf16_25;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_25) : "h"((uint16_t)(l1[1] >> 16)));
                float _cvt_f32_bf16_26;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_26) : "h"((uint16_t)(o1[1] & 65535)));
                float _cvt_f32_bf16_27;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_27) : "h"((uint16_t)(l1[1] & 65535)));
                float _cvt_f32_bf16_28;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_28) : "h"((uint16_t)(o1[0] >> 16)));
                float _cvt_f32_bf16_29;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_29) : "h"((uint16_t)(l1[0] >> 16)));
                float _cvt_f32_bf16_30;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_30) : "h"((uint16_t)(o1[0] & 65535)));
                float _cvt_f32_bf16_31;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_31) : "h"((uint16_t)(l1[0] & 65535)));
                float _cvt_f32_bf16_32;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_32) : "h"((uint16_t)(o0[3] >> 16)));
                float _cvt_f32_bf16_33;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_33) : "h"((uint16_t)(l0[3] >> 16)));
                float _cvt_f32_bf16_34;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_34) : "h"((uint16_t)(o0[3] & 65535)));
                float _cvt_f32_bf16_35;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_35) : "h"((uint16_t)(l0[3] & 65535)));
                float _cvt_f32_bf16_36;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_36) : "h"((uint16_t)(o0[2] >> 16)));
                float _cvt_f32_bf16_37;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_37) : "h"((uint16_t)(l0[2] >> 16)));
                float _cvt_f32_bf16_38;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_38) : "h"((uint16_t)(o0[2] & 65535)));
                float _cvt_f32_bf16_39;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_39) : "h"((uint16_t)(l0[2] & 65535)));
                float _cvt_f32_bf16_40;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_40) : "h"((uint16_t)(o0[1] >> 16)));
                float _cvt_f32_bf16_41;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_41) : "h"((uint16_t)(l0[1] >> 16)));
                float _cvt_f32_bf16_42;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_42) : "h"((uint16_t)(o0[1] & 65535)));
                float _cvt_f32_bf16_43;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_43) : "h"((uint16_t)(l0[1] & 65535)));
                float _cvt_f32_bf16_44;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_44) : "h"((uint16_t)(o0[0] >> 16)));
                float _cvt_f32_bf16_45;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_45) : "h"((uint16_t)(l0[0] >> 16)));
                float _cvt_f32_bf16_46;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_46) : "h"((uint16_t)(o0[0] & 65535)));
                float _cvt_f32_bf16_47;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_47) : "h"((uint16_t)(l0[0] & 65535)));
                float dacc = __fmaf_rn(unpack_bf16_0[7], _cvt_f32_bf16_16 + _cvt_f32_bf16_17, __fmaf_rn(unpack_bf16_0[6], _cvt_f32_bf16_18 + _cvt_f32_bf16_19, __fmaf_rn(unpack_bf16_0[5], _cvt_f32_bf16_20 + _cvt_f32_bf16_21, __fmaf_rn(unpack_bf16_0[4], _cvt_f32_bf16_22 + _cvt_f32_bf16_23, __fmaf_rn(unpack_bf16_0[3], _cvt_f32_bf16_24 + _cvt_f32_bf16_25, __fmaf_rn(unpack_bf16_0[2], _cvt_f32_bf16_26 + _cvt_f32_bf16_27, __fmaf_rn(unpack_bf16_0[1], _cvt_f32_bf16_28 + _cvt_f32_bf16_29, __fmaf_rn(unpack_bf16_0[0], _cvt_f32_bf16_30 + _cvt_f32_bf16_31, __fmaf_rn(unpack_bf16[7], _cvt_f32_bf16_32 + _cvt_f32_bf16_33, __fmaf_rn(unpack_bf16[6], _cvt_f32_bf16_34 + _cvt_f32_bf16_35, __fmaf_rn(unpack_bf16[5], _cvt_f32_bf16_36 + _cvt_f32_bf16_37, __fmaf_rn(unpack_bf16[4], _cvt_f32_bf16_38 + _cvt_f32_bf16_39, __fmaf_rn(unpack_bf16[3], _cvt_f32_bf16_40 + _cvt_f32_bf16_41, __fmaf_rn(unpack_bf16[2], _cvt_f32_bf16_42 + _cvt_f32_bf16_43, __fmaf_rn(unpack_bf16[1], _cvt_f32_bf16_44 + _cvt_f32_bf16_45, __fmaf_rn(unpack_bf16[0], _cvt_f32_bf16_46 + _cvt_f32_bf16_47, 0.0f))))))))))))))));
                float _warp_reduce_48 = dacc;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_48 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_48, offset);
                total = _warp_reduce_48;
            }
            if (lane_0_1 == 0) {
                stats[64 + lrow_3] = total;
            }
            int lrow_4 = dv + 32;
            long long gidx_3 = ((long long)item_token_1 * (long long)num_heads + (long long)(item_head_1 + lrow_4)) * 512ll + (long long)(lane_0_1 * 16);
            alignas(8) unsigned int o0_3[4];
            alignas(8) unsigned int l0_3[4];
            alignas(8) unsigned int o1_3[4];
            alignas(8) unsigned int l1_3[4];
            if (item_head_1 + lrow_4 < num_heads) {
                {
                    uint4 _uv4_49 = *reinterpret_cast<const uint4*>(out + gidx_3 + 0);
                    o0_3[0 + 0] = _uv4_49.x;
                    o0_3[0 + 1] = _uv4_49.y;
                    o0_3[0 + 2] = _uv4_49.z;
                    o0_3[0 + 3] = _uv4_49.w;
                }
                {
                    uint4 _uv4_50 = *reinterpret_cast<const uint4*>(o_lo + gidx_3 + 0);
                    l0_3[0 + 0] = _uv4_50.x;
                    l0_3[0 + 1] = _uv4_50.y;
                    l0_3[0 + 2] = _uv4_50.z;
                    l0_3[0 + 3] = _uv4_50.w;
                }
                {
                    uint4 _uv4_51 = *reinterpret_cast<const uint4*>(out + (gidx_3 + 8ll) + 0);
                    o1_3[0 + 0] = _uv4_51.x;
                    o1_3[0 + 1] = _uv4_51.y;
                    o1_3[0 + 2] = _uv4_51.z;
                    o1_3[0 + 3] = _uv4_51.w;
                }
                {
                    uint4 _uv4_52 = *reinterpret_cast<const uint4*>(o_lo + (gidx_3 + 8ll) + 0);
                    l1_3[0 + 0] = _uv4_52.x;
                    l1_3[0 + 1] = _uv4_52.y;
                    l1_3[0 + 2] = _uv4_52.z;
                    l1_3[0 + 3] = _uv4_52.w;
                }
            }
            int lrow_5 = dv + 8;
            float total_0 = 0.0f;
            if (item_head_1 + lrow_5 < num_heads) {
                int drow_1 = dchunk + lrow_5 / 16 * 2048 + 1024 + lrow_5 % 16 * 64;
                alignas(8) unsigned int smem_bf16x2_1[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_1[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_1 + (dunit ^ lrow_5 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_1[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_1[_pair]) << 16);
                    (&unpack_bf16_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_1[_pair]) & 0xffff0000u);
                }
                alignas(8) unsigned int smem_bf16x2_1_1[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_1_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_1_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_1_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_1_1[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_1 + (dunit + 1 ^ lrow_5 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_1_1[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_1_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_1_1[_pair]) << 16);
                    (&unpack_bf16_1_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_1_1[_pair]) & 0xffff0000u);
                }
                float _cvt_f32_bf16_53;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_53) : "h"((uint16_t)(o1_0[3] >> 16)));
                float _cvt_f32_bf16_54;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_54) : "h"((uint16_t)(l1_0[3] >> 16)));
                float _cvt_f32_bf16_55;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_55) : "h"((uint16_t)(o1_0[3] & 65535)));
                float _cvt_f32_bf16_56;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_56) : "h"((uint16_t)(l1_0[3] & 65535)));
                float _cvt_f32_bf16_57;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_57) : "h"((uint16_t)(o1_0[2] >> 16)));
                float _cvt_f32_bf16_58;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_58) : "h"((uint16_t)(l1_0[2] >> 16)));
                float _cvt_f32_bf16_59;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_59) : "h"((uint16_t)(o1_0[2] & 65535)));
                float _cvt_f32_bf16_60;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_60) : "h"((uint16_t)(l1_0[2] & 65535)));
                float _cvt_f32_bf16_61;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_61) : "h"((uint16_t)(o1_0[1] >> 16)));
                float _cvt_f32_bf16_62;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_62) : "h"((uint16_t)(l1_0[1] >> 16)));
                float _cvt_f32_bf16_63;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_63) : "h"((uint16_t)(o1_0[1] & 65535)));
                float _cvt_f32_bf16_64;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_64) : "h"((uint16_t)(l1_0[1] & 65535)));
                float _cvt_f32_bf16_65;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_65) : "h"((uint16_t)(o1_0[0] >> 16)));
                float _cvt_f32_bf16_66;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_66) : "h"((uint16_t)(l1_0[0] >> 16)));
                float _cvt_f32_bf16_67;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_67) : "h"((uint16_t)(o1_0[0] & 65535)));
                float _cvt_f32_bf16_68;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_68) : "h"((uint16_t)(l1_0[0] & 65535)));
                float _cvt_f32_bf16_69;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_69) : "h"((uint16_t)(o0_0[3] >> 16)));
                float _cvt_f32_bf16_70;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_70) : "h"((uint16_t)(l0_0[3] >> 16)));
                float _cvt_f32_bf16_71;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_71) : "h"((uint16_t)(o0_0[3] & 65535)));
                float _cvt_f32_bf16_72;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_72) : "h"((uint16_t)(l0_0[3] & 65535)));
                float _cvt_f32_bf16_73;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_73) : "h"((uint16_t)(o0_0[2] >> 16)));
                float _cvt_f32_bf16_74;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_74) : "h"((uint16_t)(l0_0[2] >> 16)));
                float _cvt_f32_bf16_75;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_75) : "h"((uint16_t)(o0_0[2] & 65535)));
                float _cvt_f32_bf16_76;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_76) : "h"((uint16_t)(l0_0[2] & 65535)));
                float _cvt_f32_bf16_77;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_77) : "h"((uint16_t)(o0_0[1] >> 16)));
                float _cvt_f32_bf16_78;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_78) : "h"((uint16_t)(l0_0[1] >> 16)));
                float _cvt_f32_bf16_79;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_79) : "h"((uint16_t)(o0_0[1] & 65535)));
                float _cvt_f32_bf16_80;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_80) : "h"((uint16_t)(l0_0[1] & 65535)));
                float _cvt_f32_bf16_81;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_81) : "h"((uint16_t)(o0_0[0] >> 16)));
                float _cvt_f32_bf16_82;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_82) : "h"((uint16_t)(l0_0[0] >> 16)));
                float _cvt_f32_bf16_83;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_83) : "h"((uint16_t)(o0_0[0] & 65535)));
                float _cvt_f32_bf16_84;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_84) : "h"((uint16_t)(l0_0[0] & 65535)));
                float dacc_1 = __fmaf_rn(unpack_bf16_1_1[7], _cvt_f32_bf16_53 + _cvt_f32_bf16_54, __fmaf_rn(unpack_bf16_1_1[6], _cvt_f32_bf16_55 + _cvt_f32_bf16_56, __fmaf_rn(unpack_bf16_1_1[5], _cvt_f32_bf16_57 + _cvt_f32_bf16_58, __fmaf_rn(unpack_bf16_1_1[4], _cvt_f32_bf16_59 + _cvt_f32_bf16_60, __fmaf_rn(unpack_bf16_1_1[3], _cvt_f32_bf16_61 + _cvt_f32_bf16_62, __fmaf_rn(unpack_bf16_1_1[2], _cvt_f32_bf16_63 + _cvt_f32_bf16_64, __fmaf_rn(unpack_bf16_1_1[1], _cvt_f32_bf16_65 + _cvt_f32_bf16_66, __fmaf_rn(unpack_bf16_1_1[0], _cvt_f32_bf16_67 + _cvt_f32_bf16_68, __fmaf_rn(unpack_bf16_1[7], _cvt_f32_bf16_69 + _cvt_f32_bf16_70, __fmaf_rn(unpack_bf16_1[6], _cvt_f32_bf16_71 + _cvt_f32_bf16_72, __fmaf_rn(unpack_bf16_1[5], _cvt_f32_bf16_73 + _cvt_f32_bf16_74, __fmaf_rn(unpack_bf16_1[4], _cvt_f32_bf16_75 + _cvt_f32_bf16_76, __fmaf_rn(unpack_bf16_1[3], _cvt_f32_bf16_77 + _cvt_f32_bf16_78, __fmaf_rn(unpack_bf16_1[2], _cvt_f32_bf16_79 + _cvt_f32_bf16_80, __fmaf_rn(unpack_bf16_1[1], _cvt_f32_bf16_81 + _cvt_f32_bf16_82, __fmaf_rn(unpack_bf16_1[0], _cvt_f32_bf16_83 + _cvt_f32_bf16_84, 0.0f))))))))))))))));
                float _warp_reduce_85 = dacc_1;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_85 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_85, offset);
                total_0 = _warp_reduce_85;
            }
            if (lane_0_1 == 0) {
                stats[64 + lrow_5] = total_0;
            }
            int lrow_6 = dv + 40;
            long long gidx_4 = ((long long)item_token_1 * (long long)num_heads + (long long)(item_head_1 + lrow_6)) * 512ll + (long long)(lane_0_1 * 16);
            alignas(8) unsigned int o0_4[4];
            alignas(8) unsigned int l0_4[4];
            alignas(8) unsigned int o1_4[4];
            alignas(8) unsigned int l1_4[4];
            if (item_head_1 + lrow_6 < num_heads) {
                {
                    uint4 _uv4_86 = *reinterpret_cast<const uint4*>(out + gidx_4 + 0);
                    o0_4[0 + 0] = _uv4_86.x;
                    o0_4[0 + 1] = _uv4_86.y;
                    o0_4[0 + 2] = _uv4_86.z;
                    o0_4[0 + 3] = _uv4_86.w;
                }
                {
                    uint4 _uv4_87 = *reinterpret_cast<const uint4*>(o_lo + gidx_4 + 0);
                    l0_4[0 + 0] = _uv4_87.x;
                    l0_4[0 + 1] = _uv4_87.y;
                    l0_4[0 + 2] = _uv4_87.z;
                    l0_4[0 + 3] = _uv4_87.w;
                }
                {
                    uint4 _uv4_88 = *reinterpret_cast<const uint4*>(out + (gidx_4 + 8ll) + 0);
                    o1_4[0 + 0] = _uv4_88.x;
                    o1_4[0 + 1] = _uv4_88.y;
                    o1_4[0 + 2] = _uv4_88.z;
                    o1_4[0 + 3] = _uv4_88.w;
                }
                {
                    uint4 _uv4_89 = *reinterpret_cast<const uint4*>(o_lo + (gidx_4 + 8ll) + 0);
                    l1_4[0 + 0] = _uv4_89.x;
                    l1_4[0 + 1] = _uv4_89.y;
                    l1_4[0 + 2] = _uv4_89.z;
                    l1_4[0 + 3] = _uv4_89.w;
                }
            }
            int lrow_7 = dv + 16;
            float total_1 = 0.0f;
            if (item_head_1 + lrow_7 < num_heads) {
                int drow_2 = dchunk + lrow_7 / 16 * 2048 + 1024 + lrow_7 % 16 * 64;
                alignas(8) unsigned int smem_bf16x2_2[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_2[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_2 + (dunit ^ lrow_7 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_2[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_2[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_2[_pair]) << 16);
                    (&unpack_bf16_2[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_2[_pair]) & 0xffff0000u);
                }
                alignas(8) unsigned int smem_bf16x2_2_1[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_2_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_2_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_2_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_2_1[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_2 + (dunit + 1 ^ lrow_7 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_2_1[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_2_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_2_1[_pair]) << 16);
                    (&unpack_bf16_2_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_2_1[_pair]) & 0xffff0000u);
                }
                float _cvt_f32_bf16_90;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_90) : "h"((uint16_t)(o1_1[3] >> 16)));
                float _cvt_f32_bf16_91;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_91) : "h"((uint16_t)(l1_1[3] >> 16)));
                float _cvt_f32_bf16_92;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_92) : "h"((uint16_t)(o1_1[3] & 65535)));
                float _cvt_f32_bf16_93;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_93) : "h"((uint16_t)(l1_1[3] & 65535)));
                float _cvt_f32_bf16_94;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_94) : "h"((uint16_t)(o1_1[2] >> 16)));
                float _cvt_f32_bf16_95;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_95) : "h"((uint16_t)(l1_1[2] >> 16)));
                float _cvt_f32_bf16_96;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_96) : "h"((uint16_t)(o1_1[2] & 65535)));
                float _cvt_f32_bf16_97;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_97) : "h"((uint16_t)(l1_1[2] & 65535)));
                float _cvt_f32_bf16_98;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_98) : "h"((uint16_t)(o1_1[1] >> 16)));
                float _cvt_f32_bf16_99;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_99) : "h"((uint16_t)(l1_1[1] >> 16)));
                float _cvt_f32_bf16_100;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_100) : "h"((uint16_t)(o1_1[1] & 65535)));
                float _cvt_f32_bf16_101;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_101) : "h"((uint16_t)(l1_1[1] & 65535)));
                float _cvt_f32_bf16_102;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_102) : "h"((uint16_t)(o1_1[0] >> 16)));
                float _cvt_f32_bf16_103;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_103) : "h"((uint16_t)(l1_1[0] >> 16)));
                float _cvt_f32_bf16_104;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_104) : "h"((uint16_t)(o1_1[0] & 65535)));
                float _cvt_f32_bf16_105;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_105) : "h"((uint16_t)(l1_1[0] & 65535)));
                float _cvt_f32_bf16_106;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_106) : "h"((uint16_t)(o0_1[3] >> 16)));
                float _cvt_f32_bf16_107;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_107) : "h"((uint16_t)(l0_1[3] >> 16)));
                float _cvt_f32_bf16_108;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_108) : "h"((uint16_t)(o0_1[3] & 65535)));
                float _cvt_f32_bf16_109;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_109) : "h"((uint16_t)(l0_1[3] & 65535)));
                float _cvt_f32_bf16_110;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_110) : "h"((uint16_t)(o0_1[2] >> 16)));
                float _cvt_f32_bf16_111;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_111) : "h"((uint16_t)(l0_1[2] >> 16)));
                float _cvt_f32_bf16_112;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_112) : "h"((uint16_t)(o0_1[2] & 65535)));
                float _cvt_f32_bf16_113;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_113) : "h"((uint16_t)(l0_1[2] & 65535)));
                float _cvt_f32_bf16_114;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_114) : "h"((uint16_t)(o0_1[1] >> 16)));
                float _cvt_f32_bf16_115;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_115) : "h"((uint16_t)(l0_1[1] >> 16)));
                float _cvt_f32_bf16_116;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_116) : "h"((uint16_t)(o0_1[1] & 65535)));
                float _cvt_f32_bf16_117;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_117) : "h"((uint16_t)(l0_1[1] & 65535)));
                float _cvt_f32_bf16_118;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_118) : "h"((uint16_t)(o0_1[0] >> 16)));
                float _cvt_f32_bf16_119;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_119) : "h"((uint16_t)(l0_1[0] >> 16)));
                float _cvt_f32_bf16_120;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_120) : "h"((uint16_t)(o0_1[0] & 65535)));
                float _cvt_f32_bf16_121;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_121) : "h"((uint16_t)(l0_1[0] & 65535)));
                float dacc_2 = __fmaf_rn(unpack_bf16_2_1[7], _cvt_f32_bf16_90 + _cvt_f32_bf16_91, __fmaf_rn(unpack_bf16_2_1[6], _cvt_f32_bf16_92 + _cvt_f32_bf16_93, __fmaf_rn(unpack_bf16_2_1[5], _cvt_f32_bf16_94 + _cvt_f32_bf16_95, __fmaf_rn(unpack_bf16_2_1[4], _cvt_f32_bf16_96 + _cvt_f32_bf16_97, __fmaf_rn(unpack_bf16_2_1[3], _cvt_f32_bf16_98 + _cvt_f32_bf16_99, __fmaf_rn(unpack_bf16_2_1[2], _cvt_f32_bf16_100 + _cvt_f32_bf16_101, __fmaf_rn(unpack_bf16_2_1[1], _cvt_f32_bf16_102 + _cvt_f32_bf16_103, __fmaf_rn(unpack_bf16_2_1[0], _cvt_f32_bf16_104 + _cvt_f32_bf16_105, __fmaf_rn(unpack_bf16_2[7], _cvt_f32_bf16_106 + _cvt_f32_bf16_107, __fmaf_rn(unpack_bf16_2[6], _cvt_f32_bf16_108 + _cvt_f32_bf16_109, __fmaf_rn(unpack_bf16_2[5], _cvt_f32_bf16_110 + _cvt_f32_bf16_111, __fmaf_rn(unpack_bf16_2[4], _cvt_f32_bf16_112 + _cvt_f32_bf16_113, __fmaf_rn(unpack_bf16_2[3], _cvt_f32_bf16_114 + _cvt_f32_bf16_115, __fmaf_rn(unpack_bf16_2[2], _cvt_f32_bf16_116 + _cvt_f32_bf16_117, __fmaf_rn(unpack_bf16_2[1], _cvt_f32_bf16_118 + _cvt_f32_bf16_119, __fmaf_rn(unpack_bf16_2[0], _cvt_f32_bf16_120 + _cvt_f32_bf16_121, 0.0f))))))))))))))));
                float _warp_reduce_122 = dacc_2;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_122 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_122, offset);
                total_1 = _warp_reduce_122;
            }
            if (lane_0_1 == 0) {
                stats[64 + lrow_7] = total_1;
            }
            int lrow_8 = dv + 48;
            long long gidx_5 = ((long long)item_token_1 * (long long)num_heads + (long long)(item_head_1 + lrow_8)) * 512ll + (long long)(lane_0_1 * 16);
            alignas(8) unsigned int o0_5[4];
            alignas(8) unsigned int l0_5[4];
            alignas(8) unsigned int o1_5[4];
            alignas(8) unsigned int l1_5[4];
            if (item_head_1 + lrow_8 < num_heads) {
                {
                    uint4 _uv4_123 = *reinterpret_cast<const uint4*>(out + gidx_5 + 0);
                    o0_5[0 + 0] = _uv4_123.x;
                    o0_5[0 + 1] = _uv4_123.y;
                    o0_5[0 + 2] = _uv4_123.z;
                    o0_5[0 + 3] = _uv4_123.w;
                }
                {
                    uint4 _uv4_124 = *reinterpret_cast<const uint4*>(o_lo + gidx_5 + 0);
                    l0_5[0 + 0] = _uv4_124.x;
                    l0_5[0 + 1] = _uv4_124.y;
                    l0_5[0 + 2] = _uv4_124.z;
                    l0_5[0 + 3] = _uv4_124.w;
                }
                {
                    uint4 _uv4_125 = *reinterpret_cast<const uint4*>(out + (gidx_5 + 8ll) + 0);
                    o1_5[0 + 0] = _uv4_125.x;
                    o1_5[0 + 1] = _uv4_125.y;
                    o1_5[0 + 2] = _uv4_125.z;
                    o1_5[0 + 3] = _uv4_125.w;
                }
                {
                    uint4 _uv4_126 = *reinterpret_cast<const uint4*>(o_lo + (gidx_5 + 8ll) + 0);
                    l1_5[0 + 0] = _uv4_126.x;
                    l1_5[0 + 1] = _uv4_126.y;
                    l1_5[0 + 2] = _uv4_126.z;
                    l1_5[0 + 3] = _uv4_126.w;
                }
            }
            int lrow_9 = dv + 24;
            float total_2 = 0.0f;
            if (item_head_1 + lrow_9 < num_heads) {
                int drow_3 = dchunk + lrow_9 / 16 * 2048 + 1024 + lrow_9 % 16 * 64;
                alignas(8) unsigned int smem_bf16x2_3[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_3[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_3 + (dunit ^ lrow_9 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_3[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_3[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_3[_pair]) << 16);
                    (&unpack_bf16_3[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_3[_pair]) & 0xffff0000u);
                }
                alignas(8) unsigned int smem_bf16x2_3_1[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_3_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_3_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_3_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_3_1[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_3 + (dunit + 1 ^ lrow_9 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_3_1[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_3_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_3_1[_pair]) << 16);
                    (&unpack_bf16_3_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_3_1[_pair]) & 0xffff0000u);
                }
                float _cvt_f32_bf16_127;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_127) : "h"((uint16_t)(o1_2[3] >> 16)));
                float _cvt_f32_bf16_128;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_128) : "h"((uint16_t)(l1_2[3] >> 16)));
                float _cvt_f32_bf16_129;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_129) : "h"((uint16_t)(o1_2[3] & 65535)));
                float _cvt_f32_bf16_130;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_130) : "h"((uint16_t)(l1_2[3] & 65535)));
                float _cvt_f32_bf16_131;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_131) : "h"((uint16_t)(o1_2[2] >> 16)));
                float _cvt_f32_bf16_132;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_132) : "h"((uint16_t)(l1_2[2] >> 16)));
                float _cvt_f32_bf16_133;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_133) : "h"((uint16_t)(o1_2[2] & 65535)));
                float _cvt_f32_bf16_134;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_134) : "h"((uint16_t)(l1_2[2] & 65535)));
                float _cvt_f32_bf16_135;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_135) : "h"((uint16_t)(o1_2[1] >> 16)));
                float _cvt_f32_bf16_136;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_136) : "h"((uint16_t)(l1_2[1] >> 16)));
                float _cvt_f32_bf16_137;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_137) : "h"((uint16_t)(o1_2[1] & 65535)));
                float _cvt_f32_bf16_138;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_138) : "h"((uint16_t)(l1_2[1] & 65535)));
                float _cvt_f32_bf16_139;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_139) : "h"((uint16_t)(o1_2[0] >> 16)));
                float _cvt_f32_bf16_140;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_140) : "h"((uint16_t)(l1_2[0] >> 16)));
                float _cvt_f32_bf16_141;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_141) : "h"((uint16_t)(o1_2[0] & 65535)));
                float _cvt_f32_bf16_142;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_142) : "h"((uint16_t)(l1_2[0] & 65535)));
                float _cvt_f32_bf16_143;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_143) : "h"((uint16_t)(o0_2[3] >> 16)));
                float _cvt_f32_bf16_144;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_144) : "h"((uint16_t)(l0_2[3] >> 16)));
                float _cvt_f32_bf16_145;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_145) : "h"((uint16_t)(o0_2[3] & 65535)));
                float _cvt_f32_bf16_146;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_146) : "h"((uint16_t)(l0_2[3] & 65535)));
                float _cvt_f32_bf16_147;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_147) : "h"((uint16_t)(o0_2[2] >> 16)));
                float _cvt_f32_bf16_148;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_148) : "h"((uint16_t)(l0_2[2] >> 16)));
                float _cvt_f32_bf16_149;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_149) : "h"((uint16_t)(o0_2[2] & 65535)));
                float _cvt_f32_bf16_150;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_150) : "h"((uint16_t)(l0_2[2] & 65535)));
                float _cvt_f32_bf16_151;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_151) : "h"((uint16_t)(o0_2[1] >> 16)));
                float _cvt_f32_bf16_152;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_152) : "h"((uint16_t)(l0_2[1] >> 16)));
                float _cvt_f32_bf16_153;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_153) : "h"((uint16_t)(o0_2[1] & 65535)));
                float _cvt_f32_bf16_154;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_154) : "h"((uint16_t)(l0_2[1] & 65535)));
                float _cvt_f32_bf16_155;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_155) : "h"((uint16_t)(o0_2[0] >> 16)));
                float _cvt_f32_bf16_156;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_156) : "h"((uint16_t)(l0_2[0] >> 16)));
                float _cvt_f32_bf16_157;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_157) : "h"((uint16_t)(o0_2[0] & 65535)));
                float _cvt_f32_bf16_158;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_158) : "h"((uint16_t)(l0_2[0] & 65535)));
                float dacc_3 = __fmaf_rn(unpack_bf16_3_1[7], _cvt_f32_bf16_127 + _cvt_f32_bf16_128, __fmaf_rn(unpack_bf16_3_1[6], _cvt_f32_bf16_129 + _cvt_f32_bf16_130, __fmaf_rn(unpack_bf16_3_1[5], _cvt_f32_bf16_131 + _cvt_f32_bf16_132, __fmaf_rn(unpack_bf16_3_1[4], _cvt_f32_bf16_133 + _cvt_f32_bf16_134, __fmaf_rn(unpack_bf16_3_1[3], _cvt_f32_bf16_135 + _cvt_f32_bf16_136, __fmaf_rn(unpack_bf16_3_1[2], _cvt_f32_bf16_137 + _cvt_f32_bf16_138, __fmaf_rn(unpack_bf16_3_1[1], _cvt_f32_bf16_139 + _cvt_f32_bf16_140, __fmaf_rn(unpack_bf16_3_1[0], _cvt_f32_bf16_141 + _cvt_f32_bf16_142, __fmaf_rn(unpack_bf16_3[7], _cvt_f32_bf16_143 + _cvt_f32_bf16_144, __fmaf_rn(unpack_bf16_3[6], _cvt_f32_bf16_145 + _cvt_f32_bf16_146, __fmaf_rn(unpack_bf16_3[5], _cvt_f32_bf16_147 + _cvt_f32_bf16_148, __fmaf_rn(unpack_bf16_3[4], _cvt_f32_bf16_149 + _cvt_f32_bf16_150, __fmaf_rn(unpack_bf16_3[3], _cvt_f32_bf16_151 + _cvt_f32_bf16_152, __fmaf_rn(unpack_bf16_3[2], _cvt_f32_bf16_153 + _cvt_f32_bf16_154, __fmaf_rn(unpack_bf16_3[1], _cvt_f32_bf16_155 + _cvt_f32_bf16_156, __fmaf_rn(unpack_bf16_3[0], _cvt_f32_bf16_157 + _cvt_f32_bf16_158, 0.0f))))))))))))))));
                float _warp_reduce_159 = dacc_3;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_159 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_159, offset);
                total_2 = _warp_reduce_159;
            }
            if (lane_0_1 == 0) {
                stats[64 + lrow_9] = total_2;
            }
            int lrow_10 = dv + 56;
            long long gidx_6 = ((long long)item_token_1 * (long long)num_heads + (long long)(item_head_1 + lrow_10)) * 512ll + (long long)(lane_0_1 * 16);
            alignas(8) unsigned int o0_6[4];
            alignas(8) unsigned int l0_6[4];
            alignas(8) unsigned int o1_6[4];
            alignas(8) unsigned int l1_6[4];
            if (item_head_1 + lrow_10 < num_heads) {
                {
                    uint4 _uv4_160 = *reinterpret_cast<const uint4*>(out + gidx_6 + 0);
                    o0_6[0 + 0] = _uv4_160.x;
                    o0_6[0 + 1] = _uv4_160.y;
                    o0_6[0 + 2] = _uv4_160.z;
                    o0_6[0 + 3] = _uv4_160.w;
                }
                {
                    uint4 _uv4_161 = *reinterpret_cast<const uint4*>(o_lo + gidx_6 + 0);
                    l0_6[0 + 0] = _uv4_161.x;
                    l0_6[0 + 1] = _uv4_161.y;
                    l0_6[0 + 2] = _uv4_161.z;
                    l0_6[0 + 3] = _uv4_161.w;
                }
                {
                    uint4 _uv4_162 = *reinterpret_cast<const uint4*>(out + (gidx_6 + 8ll) + 0);
                    o1_6[0 + 0] = _uv4_162.x;
                    o1_6[0 + 1] = _uv4_162.y;
                    o1_6[0 + 2] = _uv4_162.z;
                    o1_6[0 + 3] = _uv4_162.w;
                }
                {
                    uint4 _uv4_163 = *reinterpret_cast<const uint4*>(o_lo + (gidx_6 + 8ll) + 0);
                    l1_6[0 + 0] = _uv4_163.x;
                    l1_6[0 + 1] = _uv4_163.y;
                    l1_6[0 + 2] = _uv4_163.z;
                    l1_6[0 + 3] = _uv4_163.w;
                }
            }
            int lrow_11 = dv + 32;
            float total_3 = 0.0f;
            if (item_head_1 + lrow_11 < num_heads) {
                int drow_4 = dchunk + lrow_11 / 16 * 2048 + 1024 + lrow_11 % 16 * 64;
                alignas(8) unsigned int smem_bf16x2_4[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_4[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_4 + (dunit ^ lrow_11 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_4[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_4[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_4[_pair]) << 16);
                    (&unpack_bf16_4[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_4[_pair]) & 0xffff0000u);
                }
                alignas(8) unsigned int smem_bf16x2_4_1[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_4_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_4_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_4_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_4_1[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_4 + (dunit + 1 ^ lrow_11 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_4_1[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_4_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_4_1[_pair]) << 16);
                    (&unpack_bf16_4_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_4_1[_pair]) & 0xffff0000u);
                }
                float _cvt_f32_bf16_164;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_164) : "h"((uint16_t)(o1_3[3] >> 16)));
                float _cvt_f32_bf16_165;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_165) : "h"((uint16_t)(l1_3[3] >> 16)));
                float _cvt_f32_bf16_166;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_166) : "h"((uint16_t)(o1_3[3] & 65535)));
                float _cvt_f32_bf16_167;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_167) : "h"((uint16_t)(l1_3[3] & 65535)));
                float _cvt_f32_bf16_168;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_168) : "h"((uint16_t)(o1_3[2] >> 16)));
                float _cvt_f32_bf16_169;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_169) : "h"((uint16_t)(l1_3[2] >> 16)));
                float _cvt_f32_bf16_170;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_170) : "h"((uint16_t)(o1_3[2] & 65535)));
                float _cvt_f32_bf16_171;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_171) : "h"((uint16_t)(l1_3[2] & 65535)));
                float _cvt_f32_bf16_172;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_172) : "h"((uint16_t)(o1_3[1] >> 16)));
                float _cvt_f32_bf16_173;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_173) : "h"((uint16_t)(l1_3[1] >> 16)));
                float _cvt_f32_bf16_174;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_174) : "h"((uint16_t)(o1_3[1] & 65535)));
                float _cvt_f32_bf16_175;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_175) : "h"((uint16_t)(l1_3[1] & 65535)));
                float _cvt_f32_bf16_176;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_176) : "h"((uint16_t)(o1_3[0] >> 16)));
                float _cvt_f32_bf16_177;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_177) : "h"((uint16_t)(l1_3[0] >> 16)));
                float _cvt_f32_bf16_178;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_178) : "h"((uint16_t)(o1_3[0] & 65535)));
                float _cvt_f32_bf16_179;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_179) : "h"((uint16_t)(l1_3[0] & 65535)));
                float _cvt_f32_bf16_180;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_180) : "h"((uint16_t)(o0_3[3] >> 16)));
                float _cvt_f32_bf16_181;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_181) : "h"((uint16_t)(l0_3[3] >> 16)));
                float _cvt_f32_bf16_182;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_182) : "h"((uint16_t)(o0_3[3] & 65535)));
                float _cvt_f32_bf16_183;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_183) : "h"((uint16_t)(l0_3[3] & 65535)));
                float _cvt_f32_bf16_184;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_184) : "h"((uint16_t)(o0_3[2] >> 16)));
                float _cvt_f32_bf16_185;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_185) : "h"((uint16_t)(l0_3[2] >> 16)));
                float _cvt_f32_bf16_186;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_186) : "h"((uint16_t)(o0_3[2] & 65535)));
                float _cvt_f32_bf16_187;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_187) : "h"((uint16_t)(l0_3[2] & 65535)));
                float _cvt_f32_bf16_188;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_188) : "h"((uint16_t)(o0_3[1] >> 16)));
                float _cvt_f32_bf16_189;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_189) : "h"((uint16_t)(l0_3[1] >> 16)));
                float _cvt_f32_bf16_190;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_190) : "h"((uint16_t)(o0_3[1] & 65535)));
                float _cvt_f32_bf16_191;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_191) : "h"((uint16_t)(l0_3[1] & 65535)));
                float _cvt_f32_bf16_192;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_192) : "h"((uint16_t)(o0_3[0] >> 16)));
                float _cvt_f32_bf16_193;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_193) : "h"((uint16_t)(l0_3[0] >> 16)));
                float _cvt_f32_bf16_194;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_194) : "h"((uint16_t)(o0_3[0] & 65535)));
                float _cvt_f32_bf16_195;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_195) : "h"((uint16_t)(l0_3[0] & 65535)));
                float dacc_4 = __fmaf_rn(unpack_bf16_4_1[7], _cvt_f32_bf16_164 + _cvt_f32_bf16_165, __fmaf_rn(unpack_bf16_4_1[6], _cvt_f32_bf16_166 + _cvt_f32_bf16_167, __fmaf_rn(unpack_bf16_4_1[5], _cvt_f32_bf16_168 + _cvt_f32_bf16_169, __fmaf_rn(unpack_bf16_4_1[4], _cvt_f32_bf16_170 + _cvt_f32_bf16_171, __fmaf_rn(unpack_bf16_4_1[3], _cvt_f32_bf16_172 + _cvt_f32_bf16_173, __fmaf_rn(unpack_bf16_4_1[2], _cvt_f32_bf16_174 + _cvt_f32_bf16_175, __fmaf_rn(unpack_bf16_4_1[1], _cvt_f32_bf16_176 + _cvt_f32_bf16_177, __fmaf_rn(unpack_bf16_4_1[0], _cvt_f32_bf16_178 + _cvt_f32_bf16_179, __fmaf_rn(unpack_bf16_4[7], _cvt_f32_bf16_180 + _cvt_f32_bf16_181, __fmaf_rn(unpack_bf16_4[6], _cvt_f32_bf16_182 + _cvt_f32_bf16_183, __fmaf_rn(unpack_bf16_4[5], _cvt_f32_bf16_184 + _cvt_f32_bf16_185, __fmaf_rn(unpack_bf16_4[4], _cvt_f32_bf16_186 + _cvt_f32_bf16_187, __fmaf_rn(unpack_bf16_4[3], _cvt_f32_bf16_188 + _cvt_f32_bf16_189, __fmaf_rn(unpack_bf16_4[2], _cvt_f32_bf16_190 + _cvt_f32_bf16_191, __fmaf_rn(unpack_bf16_4[1], _cvt_f32_bf16_192 + _cvt_f32_bf16_193, __fmaf_rn(unpack_bf16_4[0], _cvt_f32_bf16_194 + _cvt_f32_bf16_195, 0.0f))))))))))))))));
                float _warp_reduce_196 = dacc_4;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_196 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_196, offset);
                total_3 = _warp_reduce_196;
            }
            if (lane_0_1 == 0) {
                stats[64 + lrow_11] = total_3;
            }
            int lrow_12 = dv + 40;
            float total_4 = 0.0f;
            if (item_head_1 + lrow_12 < num_heads) {
                int drow_5 = dchunk + lrow_12 / 16 * 2048 + 1024 + lrow_12 % 16 * 64;
                alignas(8) unsigned int smem_bf16x2_5[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_5[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_5[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_5[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_5 + (dunit ^ lrow_12 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_5[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_5[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_5[_pair]) << 16);
                    (&unpack_bf16_5[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_5[_pair]) & 0xffff0000u);
                }
                alignas(8) unsigned int smem_bf16x2_5_1[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_5_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_5_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_5_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_5_1[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_5 + (dunit + 1 ^ lrow_12 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_5_1[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_5_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_5_1[_pair]) << 16);
                    (&unpack_bf16_5_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_5_1[_pair]) & 0xffff0000u);
                }
                float _cvt_f32_bf16_197;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_197) : "h"((uint16_t)(o1_4[3] >> 16)));
                float _cvt_f32_bf16_198;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_198) : "h"((uint16_t)(l1_4[3] >> 16)));
                float _cvt_f32_bf16_199;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_199) : "h"((uint16_t)(o1_4[3] & 65535)));
                float _cvt_f32_bf16_200;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_200) : "h"((uint16_t)(l1_4[3] & 65535)));
                float _cvt_f32_bf16_201;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_201) : "h"((uint16_t)(o1_4[2] >> 16)));
                float _cvt_f32_bf16_202;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_202) : "h"((uint16_t)(l1_4[2] >> 16)));
                float _cvt_f32_bf16_203;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_203) : "h"((uint16_t)(o1_4[2] & 65535)));
                float _cvt_f32_bf16_204;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_204) : "h"((uint16_t)(l1_4[2] & 65535)));
                float _cvt_f32_bf16_205;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_205) : "h"((uint16_t)(o1_4[1] >> 16)));
                float _cvt_f32_bf16_206;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_206) : "h"((uint16_t)(l1_4[1] >> 16)));
                float _cvt_f32_bf16_207;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_207) : "h"((uint16_t)(o1_4[1] & 65535)));
                float _cvt_f32_bf16_208;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_208) : "h"((uint16_t)(l1_4[1] & 65535)));
                float _cvt_f32_bf16_209;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_209) : "h"((uint16_t)(o1_4[0] >> 16)));
                float _cvt_f32_bf16_210;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_210) : "h"((uint16_t)(l1_4[0] >> 16)));
                float _cvt_f32_bf16_211;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_211) : "h"((uint16_t)(o1_4[0] & 65535)));
                float _cvt_f32_bf16_212;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_212) : "h"((uint16_t)(l1_4[0] & 65535)));
                float _cvt_f32_bf16_213;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_213) : "h"((uint16_t)(o0_4[3] >> 16)));
                float _cvt_f32_bf16_214;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_214) : "h"((uint16_t)(l0_4[3] >> 16)));
                float _cvt_f32_bf16_215;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_215) : "h"((uint16_t)(o0_4[3] & 65535)));
                float _cvt_f32_bf16_216;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_216) : "h"((uint16_t)(l0_4[3] & 65535)));
                float _cvt_f32_bf16_217;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_217) : "h"((uint16_t)(o0_4[2] >> 16)));
                float _cvt_f32_bf16_218;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_218) : "h"((uint16_t)(l0_4[2] >> 16)));
                float _cvt_f32_bf16_219;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_219) : "h"((uint16_t)(o0_4[2] & 65535)));
                float _cvt_f32_bf16_220;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_220) : "h"((uint16_t)(l0_4[2] & 65535)));
                float _cvt_f32_bf16_221;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_221) : "h"((uint16_t)(o0_4[1] >> 16)));
                float _cvt_f32_bf16_222;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_222) : "h"((uint16_t)(l0_4[1] >> 16)));
                float _cvt_f32_bf16_223;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_223) : "h"((uint16_t)(o0_4[1] & 65535)));
                float _cvt_f32_bf16_224;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_224) : "h"((uint16_t)(l0_4[1] & 65535)));
                float _cvt_f32_bf16_225;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_225) : "h"((uint16_t)(o0_4[0] >> 16)));
                float _cvt_f32_bf16_226;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_226) : "h"((uint16_t)(l0_4[0] >> 16)));
                float _cvt_f32_bf16_227;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_227) : "h"((uint16_t)(o0_4[0] & 65535)));
                float _cvt_f32_bf16_228;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_228) : "h"((uint16_t)(l0_4[0] & 65535)));
                float dacc_5 = __fmaf_rn(unpack_bf16_5_1[7], _cvt_f32_bf16_197 + _cvt_f32_bf16_198, __fmaf_rn(unpack_bf16_5_1[6], _cvt_f32_bf16_199 + _cvt_f32_bf16_200, __fmaf_rn(unpack_bf16_5_1[5], _cvt_f32_bf16_201 + _cvt_f32_bf16_202, __fmaf_rn(unpack_bf16_5_1[4], _cvt_f32_bf16_203 + _cvt_f32_bf16_204, __fmaf_rn(unpack_bf16_5_1[3], _cvt_f32_bf16_205 + _cvt_f32_bf16_206, __fmaf_rn(unpack_bf16_5_1[2], _cvt_f32_bf16_207 + _cvt_f32_bf16_208, __fmaf_rn(unpack_bf16_5_1[1], _cvt_f32_bf16_209 + _cvt_f32_bf16_210, __fmaf_rn(unpack_bf16_5_1[0], _cvt_f32_bf16_211 + _cvt_f32_bf16_212, __fmaf_rn(unpack_bf16_5[7], _cvt_f32_bf16_213 + _cvt_f32_bf16_214, __fmaf_rn(unpack_bf16_5[6], _cvt_f32_bf16_215 + _cvt_f32_bf16_216, __fmaf_rn(unpack_bf16_5[5], _cvt_f32_bf16_217 + _cvt_f32_bf16_218, __fmaf_rn(unpack_bf16_5[4], _cvt_f32_bf16_219 + _cvt_f32_bf16_220, __fmaf_rn(unpack_bf16_5[3], _cvt_f32_bf16_221 + _cvt_f32_bf16_222, __fmaf_rn(unpack_bf16_5[2], _cvt_f32_bf16_223 + _cvt_f32_bf16_224, __fmaf_rn(unpack_bf16_5[1], _cvt_f32_bf16_225 + _cvt_f32_bf16_226, __fmaf_rn(unpack_bf16_5[0], _cvt_f32_bf16_227 + _cvt_f32_bf16_228, 0.0f))))))))))))))));
                float _warp_reduce_229 = dacc_5;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_229 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_229, offset);
                total_4 = _warp_reduce_229;
            }
            if (lane_0_1 == 0) {
                stats[64 + lrow_12] = total_4;
            }
            int lrow_13 = dv + 48;
            float total_5 = 0.0f;
            if (item_head_1 + lrow_13 < num_heads) {
                int drow_6 = dchunk + lrow_13 / 16 * 2048 + 1024 + lrow_13 % 16 * 64;
                alignas(8) unsigned int smem_bf16x2_6[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_6[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_6[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_6[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_6 + (dunit ^ lrow_13 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_6[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_6[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_6[_pair]) << 16);
                    (&unpack_bf16_6[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_6[_pair]) & 0xffff0000u);
                }
                alignas(8) unsigned int smem_bf16x2_6_1[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_6_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_6_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_6_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_6_1[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_6 + (dunit + 1 ^ lrow_13 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_6_1[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_6_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_6_1[_pair]) << 16);
                    (&unpack_bf16_6_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_6_1[_pair]) & 0xffff0000u);
                }
                float _cvt_f32_bf16_230;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_230) : "h"((uint16_t)(o1_5[3] >> 16)));
                float _cvt_f32_bf16_231;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_231) : "h"((uint16_t)(l1_5[3] >> 16)));
                float _cvt_f32_bf16_232;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_232) : "h"((uint16_t)(o1_5[3] & 65535)));
                float _cvt_f32_bf16_233;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_233) : "h"((uint16_t)(l1_5[3] & 65535)));
                float _cvt_f32_bf16_234;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_234) : "h"((uint16_t)(o1_5[2] >> 16)));
                float _cvt_f32_bf16_235;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_235) : "h"((uint16_t)(l1_5[2] >> 16)));
                float _cvt_f32_bf16_236;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_236) : "h"((uint16_t)(o1_5[2] & 65535)));
                float _cvt_f32_bf16_237;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_237) : "h"((uint16_t)(l1_5[2] & 65535)));
                float _cvt_f32_bf16_238;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_238) : "h"((uint16_t)(o1_5[1] >> 16)));
                float _cvt_f32_bf16_239;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_239) : "h"((uint16_t)(l1_5[1] >> 16)));
                float _cvt_f32_bf16_240;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_240) : "h"((uint16_t)(o1_5[1] & 65535)));
                float _cvt_f32_bf16_241;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_241) : "h"((uint16_t)(l1_5[1] & 65535)));
                float _cvt_f32_bf16_242;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_242) : "h"((uint16_t)(o1_5[0] >> 16)));
                float _cvt_f32_bf16_243;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_243) : "h"((uint16_t)(l1_5[0] >> 16)));
                float _cvt_f32_bf16_244;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_244) : "h"((uint16_t)(o1_5[0] & 65535)));
                float _cvt_f32_bf16_245;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_245) : "h"((uint16_t)(l1_5[0] & 65535)));
                float _cvt_f32_bf16_246;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_246) : "h"((uint16_t)(o0_5[3] >> 16)));
                float _cvt_f32_bf16_247;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_247) : "h"((uint16_t)(l0_5[3] >> 16)));
                float _cvt_f32_bf16_248;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_248) : "h"((uint16_t)(o0_5[3] & 65535)));
                float _cvt_f32_bf16_249;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_249) : "h"((uint16_t)(l0_5[3] & 65535)));
                float _cvt_f32_bf16_250;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_250) : "h"((uint16_t)(o0_5[2] >> 16)));
                float _cvt_f32_bf16_251;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_251) : "h"((uint16_t)(l0_5[2] >> 16)));
                float _cvt_f32_bf16_252;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_252) : "h"((uint16_t)(o0_5[2] & 65535)));
                float _cvt_f32_bf16_253;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_253) : "h"((uint16_t)(l0_5[2] & 65535)));
                float _cvt_f32_bf16_254;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_254) : "h"((uint16_t)(o0_5[1] >> 16)));
                float _cvt_f32_bf16_255;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_255) : "h"((uint16_t)(l0_5[1] >> 16)));
                float _cvt_f32_bf16_256;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_256) : "h"((uint16_t)(o0_5[1] & 65535)));
                float _cvt_f32_bf16_257;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_257) : "h"((uint16_t)(l0_5[1] & 65535)));
                float _cvt_f32_bf16_258;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_258) : "h"((uint16_t)(o0_5[0] >> 16)));
                float _cvt_f32_bf16_259;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_259) : "h"((uint16_t)(l0_5[0] >> 16)));
                float _cvt_f32_bf16_260;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_260) : "h"((uint16_t)(o0_5[0] & 65535)));
                float _cvt_f32_bf16_261;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_261) : "h"((uint16_t)(l0_5[0] & 65535)));
                float dacc_6 = __fmaf_rn(unpack_bf16_6_1[7], _cvt_f32_bf16_230 + _cvt_f32_bf16_231, __fmaf_rn(unpack_bf16_6_1[6], _cvt_f32_bf16_232 + _cvt_f32_bf16_233, __fmaf_rn(unpack_bf16_6_1[5], _cvt_f32_bf16_234 + _cvt_f32_bf16_235, __fmaf_rn(unpack_bf16_6_1[4], _cvt_f32_bf16_236 + _cvt_f32_bf16_237, __fmaf_rn(unpack_bf16_6_1[3], _cvt_f32_bf16_238 + _cvt_f32_bf16_239, __fmaf_rn(unpack_bf16_6_1[2], _cvt_f32_bf16_240 + _cvt_f32_bf16_241, __fmaf_rn(unpack_bf16_6_1[1], _cvt_f32_bf16_242 + _cvt_f32_bf16_243, __fmaf_rn(unpack_bf16_6_1[0], _cvt_f32_bf16_244 + _cvt_f32_bf16_245, __fmaf_rn(unpack_bf16_6[7], _cvt_f32_bf16_246 + _cvt_f32_bf16_247, __fmaf_rn(unpack_bf16_6[6], _cvt_f32_bf16_248 + _cvt_f32_bf16_249, __fmaf_rn(unpack_bf16_6[5], _cvt_f32_bf16_250 + _cvt_f32_bf16_251, __fmaf_rn(unpack_bf16_6[4], _cvt_f32_bf16_252 + _cvt_f32_bf16_253, __fmaf_rn(unpack_bf16_6[3], _cvt_f32_bf16_254 + _cvt_f32_bf16_255, __fmaf_rn(unpack_bf16_6[2], _cvt_f32_bf16_256 + _cvt_f32_bf16_257, __fmaf_rn(unpack_bf16_6[1], _cvt_f32_bf16_258 + _cvt_f32_bf16_259, __fmaf_rn(unpack_bf16_6[0], _cvt_f32_bf16_260 + _cvt_f32_bf16_261, 0.0f))))))))))))))));
                float _warp_reduce_262 = dacc_6;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_262 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_262, offset);
                total_5 = _warp_reduce_262;
            }
            if (lane_0_1 == 0) {
                stats[64 + lrow_13] = total_5;
            }
            int lrow_14 = dv + 56;
            float total_6 = 0.0f;
            if (item_head_1 + lrow_14 < num_heads) {
                int drow_7 = dchunk + lrow_14 / 16 * 2048 + 1024 + lrow_14 % 16 * 64;
                alignas(8) unsigned int smem_bf16x2_7[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_7[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_7[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_7[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_7 + (dunit ^ lrow_14 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_7[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_7[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_7[_pair]) << 16);
                    (&unpack_bf16_7[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_7[_pair]) & 0xffff0000u);
                }
                alignas(8) unsigned int smem_bf16x2_7_1[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_7_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_7_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_7_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&smem_bf16x2_7_1[(0) + 3]))
                    : "r"(qdo_k_addr + (unsigned int)((drow_7 + (dunit + 1 ^ lrow_14 % 8) * 8) * 2)) : "memory");
                alignas(8) float unpack_bf16_7_1[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&unpack_bf16_7_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_7_1[_pair]) << 16);
                    (&unpack_bf16_7_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(smem_bf16x2_7_1[_pair]) & 0xffff0000u);
                }
                float _cvt_f32_bf16_263;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_263) : "h"((uint16_t)(o1_6[3] >> 16)));
                float _cvt_f32_bf16_264;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_264) : "h"((uint16_t)(l1_6[3] >> 16)));
                float _cvt_f32_bf16_265;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_265) : "h"((uint16_t)(o1_6[3] & 65535)));
                float _cvt_f32_bf16_266;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_266) : "h"((uint16_t)(l1_6[3] & 65535)));
                float _cvt_f32_bf16_267;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_267) : "h"((uint16_t)(o1_6[2] >> 16)));
                float _cvt_f32_bf16_268;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_268) : "h"((uint16_t)(l1_6[2] >> 16)));
                float _cvt_f32_bf16_269;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_269) : "h"((uint16_t)(o1_6[2] & 65535)));
                float _cvt_f32_bf16_270;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_270) : "h"((uint16_t)(l1_6[2] & 65535)));
                float _cvt_f32_bf16_271;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_271) : "h"((uint16_t)(o1_6[1] >> 16)));
                float _cvt_f32_bf16_272;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_272) : "h"((uint16_t)(l1_6[1] >> 16)));
                float _cvt_f32_bf16_273;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_273) : "h"((uint16_t)(o1_6[1] & 65535)));
                float _cvt_f32_bf16_274;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_274) : "h"((uint16_t)(l1_6[1] & 65535)));
                float _cvt_f32_bf16_275;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_275) : "h"((uint16_t)(o1_6[0] >> 16)));
                float _cvt_f32_bf16_276;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_276) : "h"((uint16_t)(l1_6[0] >> 16)));
                float _cvt_f32_bf16_277;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_277) : "h"((uint16_t)(o1_6[0] & 65535)));
                float _cvt_f32_bf16_278;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_278) : "h"((uint16_t)(l1_6[0] & 65535)));
                float _cvt_f32_bf16_279;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_279) : "h"((uint16_t)(o0_6[3] >> 16)));
                float _cvt_f32_bf16_280;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_280) : "h"((uint16_t)(l0_6[3] >> 16)));
                float _cvt_f32_bf16_281;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_281) : "h"((uint16_t)(o0_6[3] & 65535)));
                float _cvt_f32_bf16_282;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_282) : "h"((uint16_t)(l0_6[3] & 65535)));
                float _cvt_f32_bf16_283;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_283) : "h"((uint16_t)(o0_6[2] >> 16)));
                float _cvt_f32_bf16_284;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_284) : "h"((uint16_t)(l0_6[2] >> 16)));
                float _cvt_f32_bf16_285;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_285) : "h"((uint16_t)(o0_6[2] & 65535)));
                float _cvt_f32_bf16_286;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_286) : "h"((uint16_t)(l0_6[2] & 65535)));
                float _cvt_f32_bf16_287;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_287) : "h"((uint16_t)(o0_6[1] >> 16)));
                float _cvt_f32_bf16_288;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_288) : "h"((uint16_t)(l0_6[1] >> 16)));
                float _cvt_f32_bf16_289;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_289) : "h"((uint16_t)(o0_6[1] & 65535)));
                float _cvt_f32_bf16_290;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_290) : "h"((uint16_t)(l0_6[1] & 65535)));
                float _cvt_f32_bf16_291;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_291) : "h"((uint16_t)(o0_6[0] >> 16)));
                float _cvt_f32_bf16_292;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_292) : "h"((uint16_t)(l0_6[0] >> 16)));
                float _cvt_f32_bf16_293;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_293) : "h"((uint16_t)(o0_6[0] & 65535)));
                float _cvt_f32_bf16_294;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_294) : "h"((uint16_t)(l0_6[0] & 65535)));
                float dacc_7 = __fmaf_rn(unpack_bf16_7_1[7], _cvt_f32_bf16_263 + _cvt_f32_bf16_264, __fmaf_rn(unpack_bf16_7_1[6], _cvt_f32_bf16_265 + _cvt_f32_bf16_266, __fmaf_rn(unpack_bf16_7_1[5], _cvt_f32_bf16_267 + _cvt_f32_bf16_268, __fmaf_rn(unpack_bf16_7_1[4], _cvt_f32_bf16_269 + _cvt_f32_bf16_270, __fmaf_rn(unpack_bf16_7_1[3], _cvt_f32_bf16_271 + _cvt_f32_bf16_272, __fmaf_rn(unpack_bf16_7_1[2], _cvt_f32_bf16_273 + _cvt_f32_bf16_274, __fmaf_rn(unpack_bf16_7_1[1], _cvt_f32_bf16_275 + _cvt_f32_bf16_276, __fmaf_rn(unpack_bf16_7_1[0], _cvt_f32_bf16_277 + _cvt_f32_bf16_278, __fmaf_rn(unpack_bf16_7[7], _cvt_f32_bf16_279 + _cvt_f32_bf16_280, __fmaf_rn(unpack_bf16_7[6], _cvt_f32_bf16_281 + _cvt_f32_bf16_282, __fmaf_rn(unpack_bf16_7[5], _cvt_f32_bf16_283 + _cvt_f32_bf16_284, __fmaf_rn(unpack_bf16_7[4], _cvt_f32_bf16_285 + _cvt_f32_bf16_286, __fmaf_rn(unpack_bf16_7[3], _cvt_f32_bf16_287 + _cvt_f32_bf16_288, __fmaf_rn(unpack_bf16_7[2], _cvt_f32_bf16_289 + _cvt_f32_bf16_290, __fmaf_rn(unpack_bf16_7[1], _cvt_f32_bf16_291 + _cvt_f32_bf16_292, __fmaf_rn(unpack_bf16_7[0], _cvt_f32_bf16_293 + _cvt_f32_bf16_294, 0.0f))))))))))))))));
                float _warp_reduce_295 = dacc_7;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    _warp_reduce_295 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_295, offset);
                total_6 = _warp_reduce_295;
            }
            if (lane_0_1 == 0) {
                stats[64 + lrow_14] = total_6;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(stats_delta_addr);
            mbarrier_wait_hint(blocks_ready_addr, 0, 10000000);
            int blocks_2 = blocks_word[0];
            int lpos = 32 * w2 + 4 * (lane_0_1 / 4);
            int rpos = 16 * w2 + 2 * (lane_0_1 / 4);
            #pragma unroll 1
            for (int i_2 = 0; i_2 < blocks_2; i_2++) {
                int slot_2 = i_2 % 2;
                int _stage_idx_full_2 = (int)((unsigned int)i_2 % 2);
                int _parity_idx_full_2 = (int)((unsigned int)i_2 / 2 % 2);
                mbarrier_wait_hint(idx_full_addr + (_stage_idx_full_2) * 8, _parity_idx_full_2, 10000000);
                alignas(8) int keys[8];
                keys[0] = tile_idx[slot_2 * 80 + wg * 32 + 2 * (lane_0_1 % 4)];
                keys[1] = tile_idx[slot_2 * 80 + wg * 32 + 2 * (lane_0_1 % 4) + 1];
                keys[2] = tile_idx[slot_2 * 80 + wg * 32 + 8 + 2 * (lane_0_1 % 4)];
                keys[3] = tile_idx[slot_2 * 80 + wg * 32 + 8 + 2 * (lane_0_1 % 4) + 1];
                keys[4] = tile_idx[slot_2 * 80 + wg * 32 + 16 + 2 * (lane_0_1 % 4)];
                keys[5] = tile_idx[slot_2 * 80 + wg * 32 + 16 + 2 * (lane_0_1 % 4) + 1];
                keys[6] = tile_idx[slot_2 * 80 + wg * 32 + 24 + 2 * (lane_0_1 % 4)];
                keys[7] = tile_idx[slot_2 * 80 + wg * 32 + 24 + 2 * (lane_0_1 % 4) + 1];
                mbarrier_arrive(idx_free_addr + ((int)((unsigned int)i_2 % 2)) * 8);
                int _parity_dkv_a_full = (int)((unsigned int)i_2 % 2);
                mbarrier_wait_hint(dkv_a_full_addr, _parity_dkv_a_full, 10000000);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) float a0[32];
                alignas(8) float a1[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&a0[0])), "=r"(*reinterpret_cast<uint32_t*>(&a0[1])), "=r"(*reinterpret_cast<uint32_t*>(&a0[2])), "=r"(*reinterpret_cast<uint32_t*>(&a0[3])), "=r"(*reinterpret_cast<uint32_t*>(&a0[4])), "=r"(*reinterpret_cast<uint32_t*>(&a0[5])), "=r"(*reinterpret_cast<uint32_t*>(&a0[6])), "=r"(*reinterpret_cast<uint32_t*>(&a0[7])), "=r"(*reinterpret_cast<uint32_t*>(&a0[8])), "=r"(*reinterpret_cast<uint32_t*>(&a0[9])), "=r"(*reinterpret_cast<uint32_t*>(&a0[10])), "=r"(*reinterpret_cast<uint32_t*>(&a0[11])), "=r"(*reinterpret_cast<uint32_t*>(&a0[12])), "=r"(*reinterpret_cast<uint32_t*>(&a0[13])), "=r"(*reinterpret_cast<uint32_t*>(&a0[14])), "=r"(*reinterpret_cast<uint32_t*>(&a0[15]))
                    : "r"(tmem_tmem + lane_base_1 + 64 + wg * 32));
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[0])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[1])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[2])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[3])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[4])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[5])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[6])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[7])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[8])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[9])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[10])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[11])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[12])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[13])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[14])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[15]))
                    : "r"(tmem_tmem + lane_base_1 + 64 + wg * 32 + 1048576));
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&a1[0])), "=r"(*reinterpret_cast<uint32_t*>(&a1[1])), "=r"(*reinterpret_cast<uint32_t*>(&a1[2])), "=r"(*reinterpret_cast<uint32_t*>(&a1[3])), "=r"(*reinterpret_cast<uint32_t*>(&a1[4])), "=r"(*reinterpret_cast<uint32_t*>(&a1[5])), "=r"(*reinterpret_cast<uint32_t*>(&a1[6])), "=r"(*reinterpret_cast<uint32_t*>(&a1[7])), "=r"(*reinterpret_cast<uint32_t*>(&a1[8])), "=r"(*reinterpret_cast<uint32_t*>(&a1[9])), "=r"(*reinterpret_cast<uint32_t*>(&a1[10])), "=r"(*reinterpret_cast<uint32_t*>(&a1[11])), "=r"(*reinterpret_cast<uint32_t*>(&a1[12])), "=r"(*reinterpret_cast<uint32_t*>(&a1[13])), "=r"(*reinterpret_cast<uint32_t*>(&a1[14])), "=r"(*reinterpret_cast<uint32_t*>(&a1[15]))
                    : "r"(tmem_tmem + lane_base_1 + 128 + wg * 32));
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[0])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[1])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[2])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[3])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[4])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[5])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[6])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[7])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[8])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[9])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[10])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[11])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[12])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[13])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[14])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[15]))
                    : "r"(tmem_tmem + lane_base_1 + 128 + wg * 32 + 1048576));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(dkv_a_drained_addr);
                alignas(8) float rk[16];
                int _parity_dkr_full = (int)((unsigned int)i_2 % 2);
                mbarrier_wait_hint(dkr_full_addr, _parity_dkr_full, 10000000);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rk[0])), "=r"(*reinterpret_cast<uint32_t*>(&rk[1])), "=r"(*reinterpret_cast<uint32_t*>(&rk[2])), "=r"(*reinterpret_cast<uint32_t*>(&rk[3])), "=r"(*reinterpret_cast<uint32_t*>(&rk[4])), "=r"(*reinterpret_cast<uint32_t*>(&rk[5])), "=r"(*reinterpret_cast<uint32_t*>(&rk[6])), "=r"(*reinterpret_cast<uint32_t*>(&rk[7])), "=r"(*reinterpret_cast<uint32_t*>(&rk[8])), "=r"(*reinterpret_cast<uint32_t*>(&rk[9])), "=r"(*reinterpret_cast<uint32_t*>(&rk[10])), "=r"(*reinterpret_cast<uint32_t*>(&rk[11])), "=r"(*reinterpret_cast<uint32_t*>(&rk[12])), "=r"(*reinterpret_cast<uint32_t*>(&rk[13])), "=r"(*reinterpret_cast<uint32_t*>(&rk[14])), "=r"(*reinterpret_cast<uint32_t*>(&rk[15]))
                    : "r"(tmem_tmem + lane_base_1 + 0 + wg * 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(dkr_drained_addr);
                int key_7_0 = keys[0];
                if (key_7_0 >= 0) {
                    long long base_1_0 = (long long)key_7_0 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_0])), "f"(a0[0]), "f"(a0[2]), "f"(a0[16]), "f"(a0[18]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_0 + 128ll])), "f"(a1[0]), "f"(a1[2]), "f"(a1[16]), "f"(a1[18]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(reinterpret_cast<uint64_t>(&dkr_f32[(long long)key_7_0 * 64ll + (long long)rpos])), "f"(rk[0]), "f"(rk[2]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_1 = keys[1];
                if (key_7_1 >= 0) {
                    long long base_1_1 = (long long)key_7_1 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_1])), "f"(a0[1]), "f"(a0[3]), "f"(a0[17]), "f"(a0[19]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_1 + 128ll])), "f"(a1[1]), "f"(a1[3]), "f"(a1[17]), "f"(a1[19]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(reinterpret_cast<uint64_t>(&dkr_f32[(long long)key_7_1 * 64ll + (long long)rpos])), "f"(rk[1]), "f"(rk[3]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_2 = keys[2];
                if (key_7_2 >= 0) {
                    long long base_1_2 = (long long)key_7_2 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_2])), "f"(a0[4]), "f"(a0[6]), "f"(a0[20]), "f"(a0[22]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_2 + 128ll])), "f"(a1[4]), "f"(a1[6]), "f"(a1[20]), "f"(a1[22]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(reinterpret_cast<uint64_t>(&dkr_f32[(long long)key_7_2 * 64ll + (long long)rpos])), "f"(rk[4]), "f"(rk[6]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_3 = keys[3];
                if (key_7_3 >= 0) {
                    long long base_1_3 = (long long)key_7_3 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_3])), "f"(a0[5]), "f"(a0[7]), "f"(a0[21]), "f"(a0[23]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_3 + 128ll])), "f"(a1[5]), "f"(a1[7]), "f"(a1[21]), "f"(a1[23]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(reinterpret_cast<uint64_t>(&dkr_f32[(long long)key_7_3 * 64ll + (long long)rpos])), "f"(rk[5]), "f"(rk[7]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_4 = keys[4];
                if (key_7_4 >= 0) {
                    long long base_1_4 = (long long)key_7_4 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_4])), "f"(a0[8]), "f"(a0[10]), "f"(a0[24]), "f"(a0[26]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_4 + 128ll])), "f"(a1[8]), "f"(a1[10]), "f"(a1[24]), "f"(a1[26]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(reinterpret_cast<uint64_t>(&dkr_f32[(long long)key_7_4 * 64ll + (long long)rpos])), "f"(rk[8]), "f"(rk[10]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_5 = keys[5];
                if (key_7_5 >= 0) {
                    long long base_1_5 = (long long)key_7_5 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_5])), "f"(a0[9]), "f"(a0[11]), "f"(a0[25]), "f"(a0[27]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_5 + 128ll])), "f"(a1[9]), "f"(a1[11]), "f"(a1[25]), "f"(a1[27]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(reinterpret_cast<uint64_t>(&dkr_f32[(long long)key_7_5 * 64ll + (long long)rpos])), "f"(rk[9]), "f"(rk[11]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_6 = keys[6];
                if (key_7_6 >= 0) {
                    long long base_1_6 = (long long)key_7_6 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_6])), "f"(a0[12]), "f"(a0[14]), "f"(a0[28]), "f"(a0[30]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_6 + 128ll])), "f"(a1[12]), "f"(a1[14]), "f"(a1[28]), "f"(a1[30]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(reinterpret_cast<uint64_t>(&dkr_f32[(long long)key_7_6 * 64ll + (long long)rpos])), "f"(rk[12]), "f"(rk[14]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_7 = keys[7];
                if (key_7_7 >= 0) {
                    long long base_1_7 = (long long)key_7_7 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_7])), "f"(a0[13]), "f"(a0[15]), "f"(a0[29]), "f"(a0[31]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_7 + 128ll])), "f"(a1[13]), "f"(a1[15]), "f"(a1[29]), "f"(a1[31]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(reinterpret_cast<uint64_t>(&dkr_f32[(long long)key_7_7 * 64ll + (long long)rpos])), "f"(rk[13]), "f"(rk[15]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int _parity_dkv_b_full = (int)((unsigned int)i_2 % 2);
                mbarrier_wait_hint(dkv_b_full_addr, _parity_dkv_b_full, 10000000);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&a0[0])), "=r"(*reinterpret_cast<uint32_t*>(&a0[1])), "=r"(*reinterpret_cast<uint32_t*>(&a0[2])), "=r"(*reinterpret_cast<uint32_t*>(&a0[3])), "=r"(*reinterpret_cast<uint32_t*>(&a0[4])), "=r"(*reinterpret_cast<uint32_t*>(&a0[5])), "=r"(*reinterpret_cast<uint32_t*>(&a0[6])), "=r"(*reinterpret_cast<uint32_t*>(&a0[7])), "=r"(*reinterpret_cast<uint32_t*>(&a0[8])), "=r"(*reinterpret_cast<uint32_t*>(&a0[9])), "=r"(*reinterpret_cast<uint32_t*>(&a0[10])), "=r"(*reinterpret_cast<uint32_t*>(&a0[11])), "=r"(*reinterpret_cast<uint32_t*>(&a0[12])), "=r"(*reinterpret_cast<uint32_t*>(&a0[13])), "=r"(*reinterpret_cast<uint32_t*>(&a0[14])), "=r"(*reinterpret_cast<uint32_t*>(&a0[15]))
                    : "r"(tmem_tmem + lane_base_1 + 64 + wg * 32));
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[0])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[1])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[2])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[3])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[4])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[5])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[6])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[7])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[8])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[9])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[10])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[11])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[12])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[13])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[14])), "=r"(*reinterpret_cast<uint32_t*>(&(a0 + 16)[15]))
                    : "r"(tmem_tmem + lane_base_1 + 64 + wg * 32 + 1048576));
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&a1[0])), "=r"(*reinterpret_cast<uint32_t*>(&a1[1])), "=r"(*reinterpret_cast<uint32_t*>(&a1[2])), "=r"(*reinterpret_cast<uint32_t*>(&a1[3])), "=r"(*reinterpret_cast<uint32_t*>(&a1[4])), "=r"(*reinterpret_cast<uint32_t*>(&a1[5])), "=r"(*reinterpret_cast<uint32_t*>(&a1[6])), "=r"(*reinterpret_cast<uint32_t*>(&a1[7])), "=r"(*reinterpret_cast<uint32_t*>(&a1[8])), "=r"(*reinterpret_cast<uint32_t*>(&a1[9])), "=r"(*reinterpret_cast<uint32_t*>(&a1[10])), "=r"(*reinterpret_cast<uint32_t*>(&a1[11])), "=r"(*reinterpret_cast<uint32_t*>(&a1[12])), "=r"(*reinterpret_cast<uint32_t*>(&a1[13])), "=r"(*reinterpret_cast<uint32_t*>(&a1[14])), "=r"(*reinterpret_cast<uint32_t*>(&a1[15]))
                    : "r"(tmem_tmem + lane_base_1 + 128 + wg * 32));
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[0])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[1])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[2])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[3])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[4])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[5])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[6])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[7])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[8])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[9])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[10])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[11])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[12])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[13])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[14])), "=r"(*reinterpret_cast<uint32_t*>(&(a1 + 16)[15]))
                    : "r"(tmem_tmem + lane_base_1 + 128 + wg * 32 + 1048576));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(dkv_b_drained_addr);
                int key_7_8 = keys[0];
                if (key_7_8 >= 0) {
                    long long base_1_8 = (long long)key_7_8 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_8 + 256ll])), "f"(a0[0]), "f"(a0[2]), "f"(a0[16]), "f"(a0[18]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_8 + 384ll])), "f"(a1[0]), "f"(a1[2]), "f"(a1[16]), "f"(a1[18]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_9 = keys[1];
                if (key_7_9 >= 0) {
                    long long base_1_9 = (long long)key_7_9 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_9 + 256ll])), "f"(a0[1]), "f"(a0[3]), "f"(a0[17]), "f"(a0[19]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_9 + 384ll])), "f"(a1[1]), "f"(a1[3]), "f"(a1[17]), "f"(a1[19]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_10 = keys[2];
                if (key_7_10 >= 0) {
                    long long base_1_10 = (long long)key_7_10 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_10 + 256ll])), "f"(a0[4]), "f"(a0[6]), "f"(a0[20]), "f"(a0[22]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_10 + 384ll])), "f"(a1[4]), "f"(a1[6]), "f"(a1[20]), "f"(a1[22]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_11 = keys[3];
                if (key_7_11 >= 0) {
                    long long base_1_11 = (long long)key_7_11 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_11 + 256ll])), "f"(a0[5]), "f"(a0[7]), "f"(a0[21]), "f"(a0[23]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_11 + 384ll])), "f"(a1[5]), "f"(a1[7]), "f"(a1[21]), "f"(a1[23]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_12 = keys[4];
                if (key_7_12 >= 0) {
                    long long base_1_12 = (long long)key_7_12 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_12 + 256ll])), "f"(a0[8]), "f"(a0[10]), "f"(a0[24]), "f"(a0[26]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_12 + 384ll])), "f"(a1[8]), "f"(a1[10]), "f"(a1[24]), "f"(a1[26]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_13 = keys[5];
                if (key_7_13 >= 0) {
                    long long base_1_13 = (long long)key_7_13 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_13 + 256ll])), "f"(a0[9]), "f"(a0[11]), "f"(a0[25]), "f"(a0[27]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_13 + 384ll])), "f"(a1[9]), "f"(a1[11]), "f"(a1[25]), "f"(a1[27]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_14 = keys[6];
                if (key_7_14 >= 0) {
                    long long base_1_14 = (long long)key_7_14 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_14 + 256ll])), "f"(a0[12]), "f"(a0[14]), "f"(a0[28]), "f"(a0[30]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_14 + 384ll])), "f"(a1[12]), "f"(a1[14]), "f"(a1[28]), "f"(a1[30]), "l"(0x14F0000000000000ULL) : "memory");
                }
                int key_7_15 = keys[7];
                if (key_7_15 >= 0) {
                    long long base_1_15 = (long long)key_7_15 * 512ll + (long long)lpos;
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_15 + 256ll])), "f"(a0[13]), "f"(a0[15]), "f"(a0[29]), "f"(a0[31]), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile("red.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint64_t>(&dkv_f32[base_1_15 + 384ll])), "f"(a1[13]), "f"(a1[15]), "f"(a1[29]), "f"(a1[31]), "l"(0x14F0000000000000ULL) : "memory");
                }
            }
        }
    }
    // ---- Warpgroup: 4 ----
    if (warp >= 16 && warp <= 19) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 96;");
        // ---- Role: mma ----
        if (warp == 16) {
            { // mma_main
                int item_2 = token_base + token_step * blockIdx.x;
                int item_token_2 = ((wsel < 0) ? item_2 >> 1 : item_2);
                int item_head_2 = ((wsel < 0) ? (item_2 & 1) * 64 : wsel * 64);
                int real_heads = num_heads - item_head_2;
                mbarrier_wait_hint(blocks_ready_addr, 0, 10000000);
                int blocks_3 = blocks_word[0];
                mbarrier_wait_hint(qdo_full_addr, 0, 10000000);
                if (elect_sync()) {
                    #pragma unroll 1
                    for (int i_3 = 0; i_3 < blocks_3; i_3++) {
                        if (i_3 == 0) {
                            mbarrier_wait_hint(k_full_addr, 0, 10000000);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _smem_desc_lo_0 = ((qdo_k_addr) >> 4) & 0x3FFF;
                            int _smem_desc_lo_1 = ((v_k_addr) >> 4) & 0x3FFF;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135267472;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_0), "r"(_smem_desc_lo_1), "r"(tmem_tmem), "r"(0) : "memory");
                            int _smem_desc_lo_2 = ((qr_k_addr) >> 4) & 0x3FFF;
                            int _smem_desc_lo_3 = ((kr_k_addr) >> 4) & 0x3FFF;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 68158608;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_2), "r"(_smem_desc_lo_3), "r"(tmem_tmem), "r"(1) : "memory");
                            tcgen05_commit(s_full_addr);
                            tcgen05_commit(dp_full_addr);
                        }
                        int _parity_p_full = (int)((unsigned int)i_3 % 2);
                        mbarrier_wait_hint(p_full_addr, _parity_p_full, 10000000);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        if (i_3 > 0) {
                            int _parity_dkv_b_drained = (int)((unsigned int)(int)(unsigned int)(i_3 - 1) % 2);
                            mbarrier_wait_hint(dkv_b_drained_addr, _parity_dkv_b_drained, 10000000);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                        }
                        int _smem_desc_lo_4 = ((((qdo_mn_addr + 2048) >> 4) & 0x3FFF) | 0x4000000) + (0) * 2048;
                        int _smem_desc_lo_5 = (((p_k_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_4), "r"(_smem_desc_lo_5), "r"((tmem_tmem + (64))), "r"(0) : "memory");
                        if (real_heads > 16) {
                            int _smem_desc_lo_6 = ((((qdo_mn_addr + 6144) >> 4) & 0x3FFF) | 0x4000000) + (0) * 2048;
                            int _smem_desc_lo_7 = (((p_k_addr + 32) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_6), "r"(_smem_desc_lo_7), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        if (real_heads > 32) {
                            int _smem_desc_lo_8 = ((((qdo_mn_addr + 10240) >> 4) & 0x3FFF) | 0x4000000) + (0) * 2048;
                            int _smem_desc_lo_9 = (((p_k_addr + 64) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_8), "r"(_smem_desc_lo_9), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        if (real_heads > 48) {
                            int _smem_desc_lo_10 = ((((qdo_mn_addr + 14336) >> 4) & 0x3FFF) | 0x4000000) + (0) * 2048;
                            int _smem_desc_lo_11 = (((p_k_addr + 96) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_10), "r"(_smem_desc_lo_11), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        int _smem_desc_lo_12 = ((((qdo_mn_addr + 2048) >> 4) & 0x3FFF) | 0x4000000) + (1) * 2048;
                        int _smem_desc_lo_13 = (((p_k_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_12), "r"(_smem_desc_lo_13), "r"((tmem_tmem + (128))), "r"(0) : "memory");
                        if (real_heads > 16) {
                            int _smem_desc_lo_14 = ((((qdo_mn_addr + 6144) >> 4) & 0x3FFF) | 0x4000000) + (1) * 2048;
                            int _smem_desc_lo_15 = (((p_k_addr + 32) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_14), "r"(_smem_desc_lo_15), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        if (real_heads > 32) {
                            int _smem_desc_lo_16 = ((((qdo_mn_addr + 10240) >> 4) & 0x3FFF) | 0x4000000) + (1) * 2048;
                            int _smem_desc_lo_17 = (((p_k_addr + 64) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_16), "r"(_smem_desc_lo_17), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        if (real_heads > 48) {
                            int _smem_desc_lo_18 = ((((qdo_mn_addr + 14336) >> 4) & 0x3FFF) | 0x4000000) + (1) * 2048;
                            int _smem_desc_lo_19 = (((p_k_addr + 96) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_18), "r"(_smem_desc_lo_19), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        int _parity_ds_full = (int)((unsigned int)i_3 % 2);
                        mbarrier_wait_hint(ds_full_addr, _parity_ds_full, 10000000);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _mma_a_lo_1 = ((((k_mn_addr) >> 4) & 0x3FFF) | 0x2000000) + (0) * 1024;
                        int _mma_b_lo_1 = (((ds_mn_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135365776;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_mma_a_lo_1), "r"(_mma_b_lo_1), "r"((tmem_tmem + (192))), "r"(((i_3 == 0) ? 0 : 1)) : "memory");
                        int _smem_desc_lo_20 = ((((k_mn_addr) >> 4) & 0x3FFF) | 0x2000000) + (1) * 1024;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135365776;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_20), "r"(_mma_b_lo_1), "r"((tmem_tmem + (256))), "r"(((i_3 == 0) ? 0 : 1)) : "memory");
                        int _smem_desc_lo_21 = ((((k_mn_addr) >> 4) & 0x3FFF) | 0x2000000) + (2) * 1024;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135365776;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_21), "r"(_mma_b_lo_1), "r"((tmem_tmem + (320))), "r"(((i_3 == 0) ? 0 : 1)) : "memory");
                        int _smem_desc_lo_22 = ((((k_mn_addr) >> 4) & 0x3FFF) | 0x2000000) + (3) * 1024;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135365776;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_22), "r"(_mma_b_lo_1), "r"((tmem_tmem + (384))), "r"(((i_3 == 0) ? 0 : 1)) : "memory");
                        int _smem_desc_lo_23 = (((kr_mn_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 68256912;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_23), "r"(_mma_b_lo_1), "r"((tmem_tmem + (448))), "r"(((i_3 == 0) ? 0 : 1)) : "memory");
                        tcgen05_commit(k_free_addr);
                        int _smem_desc_lo_24 = ((((qdo_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + (0) * 2048;
                        int _smem_desc_lo_25 = (((ds_k_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_24), "r"(_smem_desc_lo_25), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        if (real_heads > 16) {
                            int _smem_desc_lo_26 = ((((qdo_mn_addr + 4096) >> 4) & 0x3FFF) | 0x4000000) + (0) * 2048;
                            int _smem_desc_lo_27 = (((ds_k_addr + 32) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_26), "r"(_smem_desc_lo_27), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        if (real_heads > 32) {
                            int _smem_desc_lo_28 = ((((qdo_mn_addr + 8192) >> 4) & 0x3FFF) | 0x4000000) + (0) * 2048;
                            int _smem_desc_lo_29 = (((ds_k_addr + 64) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_28), "r"(_smem_desc_lo_29), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        if (real_heads > 48) {
                            int _smem_desc_lo_30 = ((((qdo_mn_addr + 12288) >> 4) & 0x3FFF) | 0x4000000) + (0) * 2048;
                            int _smem_desc_lo_31 = (((ds_k_addr + 96) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_30), "r"(_smem_desc_lo_31), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        int _smem_desc_lo_32 = ((((qdo_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + (1) * 2048;
                        int _smem_desc_lo_33 = (((ds_k_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_32), "r"(_smem_desc_lo_33), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        if (real_heads > 16) {
                            int _smem_desc_lo_34 = ((((qdo_mn_addr + 4096) >> 4) & 0x3FFF) | 0x4000000) + (1) * 2048;
                            int _smem_desc_lo_35 = (((ds_k_addr + 32) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_34), "r"(_smem_desc_lo_35), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        if (real_heads > 32) {
                            int _smem_desc_lo_36 = ((((qdo_mn_addr + 8192) >> 4) & 0x3FFF) | 0x4000000) + (1) * 2048;
                            int _smem_desc_lo_37 = (((ds_k_addr + 64) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_36), "r"(_smem_desc_lo_37), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        if (real_heads > 48) {
                            int _smem_desc_lo_38 = ((((qdo_mn_addr + 12288) >> 4) & 0x3FFF) | 0x4000000) + (1) * 2048;
                            int _smem_desc_lo_39 = (((ds_k_addr + 96) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_38), "r"(_smem_desc_lo_39), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        tcgen05_commit(dkv_a_full_addr);
                        int _smem_desc_lo_40 = (((qr_mn_addr) >> 4) & 0x3FFF) | 0x2000000;
                        int _smem_desc_lo_41 = (((ds_k_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 68191376;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_40), "r"(_smem_desc_lo_41), "r"(tmem_tmem), "r"(0) : "memory");
                        tcgen05_commit(dkr_full_addr);
                        int _parity_dkv_a_drained = (int)((unsigned int)i_3 % 2);
                        mbarrier_wait_hint(dkv_a_drained_addr, _parity_dkv_a_drained, 10000000);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_42 = ((((qdo_mn_addr + 2048) >> 4) & 0x3FFF) | 0x4000000) + (2) * 2048;
                        int _smem_desc_lo_43 = (((p_k_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_42), "r"(_smem_desc_lo_43), "r"((tmem_tmem + (64))), "r"(0) : "memory");
                        if (real_heads > 16) {
                            int _smem_desc_lo_44 = ((((qdo_mn_addr + 6144) >> 4) & 0x3FFF) | 0x4000000) + (2) * 2048;
                            int _smem_desc_lo_45 = (((p_k_addr + 32) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_44), "r"(_smem_desc_lo_45), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        if (real_heads > 32) {
                            int _smem_desc_lo_46 = ((((qdo_mn_addr + 10240) >> 4) & 0x3FFF) | 0x4000000) + (2) * 2048;
                            int _smem_desc_lo_47 = (((p_k_addr + 64) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_46), "r"(_smem_desc_lo_47), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        if (real_heads > 48) {
                            int _smem_desc_lo_48 = ((((qdo_mn_addr + 14336) >> 4) & 0x3FFF) | 0x4000000) + (2) * 2048;
                            int _smem_desc_lo_49 = (((p_k_addr + 96) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_48), "r"(_smem_desc_lo_49), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        int _smem_desc_lo_50 = ((((qdo_mn_addr + 2048) >> 4) & 0x3FFF) | 0x4000000) + (3) * 2048;
                        int _smem_desc_lo_51 = (((p_k_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_50), "r"(_smem_desc_lo_51), "r"((tmem_tmem + (128))), "r"(0) : "memory");
                        if (real_heads > 16) {
                            int _smem_desc_lo_52 = ((((qdo_mn_addr + 6144) >> 4) & 0x3FFF) | 0x4000000) + (3) * 2048;
                            int _smem_desc_lo_53 = (((p_k_addr + 32) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_52), "r"(_smem_desc_lo_53), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        if (real_heads > 32) {
                            int _smem_desc_lo_54 = ((((qdo_mn_addr + 10240) >> 4) & 0x3FFF) | 0x4000000) + (3) * 2048;
                            int _smem_desc_lo_55 = (((p_k_addr + 64) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_54), "r"(_smem_desc_lo_55), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        if (real_heads > 48) {
                            int _smem_desc_lo_56 = ((((qdo_mn_addr + 14336) >> 4) & 0x3FFF) | 0x4000000) + (3) * 2048;
                            int _smem_desc_lo_57 = (((p_k_addr + 96) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_56), "r"(_smem_desc_lo_57), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        tcgen05_commit(p_free_addr);
                        int _smem_desc_lo_58 = ((((qdo_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + (2) * 2048;
                        int _smem_desc_lo_59 = (((ds_k_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_58), "r"(_smem_desc_lo_59), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        if (real_heads > 16) {
                            int _smem_desc_lo_60 = ((((qdo_mn_addr + 4096) >> 4) & 0x3FFF) | 0x4000000) + (2) * 2048;
                            int _smem_desc_lo_61 = (((ds_k_addr + 32) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_60), "r"(_smem_desc_lo_61), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        if (real_heads > 32) {
                            int _smem_desc_lo_62 = ((((qdo_mn_addr + 8192) >> 4) & 0x3FFF) | 0x4000000) + (2) * 2048;
                            int _smem_desc_lo_63 = (((ds_k_addr + 64) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_62), "r"(_smem_desc_lo_63), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        if (real_heads > 48) {
                            int _smem_desc_lo_64 = ((((qdo_mn_addr + 12288) >> 4) & 0x3FFF) | 0x4000000) + (2) * 2048;
                            int _smem_desc_lo_65 = (((ds_k_addr + 96) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_64), "r"(_smem_desc_lo_65), "r"((tmem_tmem + (64))), "r"(1) : "memory");
                        }
                        int _smem_desc_lo_66 = ((((qdo_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + (3) * 2048;
                        int _smem_desc_lo_67 = (((ds_k_addr) >> 4) & 0x3FFF) | 0x2000000;
                        asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_66), "r"(_smem_desc_lo_67), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        if (real_heads > 16) {
                            int _smem_desc_lo_68 = ((((qdo_mn_addr + 4096) >> 4) & 0x3FFF) | 0x4000000) + (3) * 2048;
                            int _smem_desc_lo_69 = (((ds_k_addr + 32) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_68), "r"(_smem_desc_lo_69), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        if (real_heads > 32) {
                            int _smem_desc_lo_70 = ((((qdo_mn_addr + 8192) >> 4) & 0x3FFF) | 0x4000000) + (3) * 2048;
                            int _smem_desc_lo_71 = (((ds_k_addr + 64) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_70), "r"(_smem_desc_lo_71), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        if (real_heads > 48) {
                            int _smem_desc_lo_72 = ((((qdo_mn_addr + 12288) >> 4) & 0x3FFF) | 0x4000000) + (3) * 2048;
                            int _smem_desc_lo_73 = (((ds_k_addr + 96) >> 4) & 0x3FFF) | 0x2000000;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135300240;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_72), "r"(_smem_desc_lo_73), "r"((tmem_tmem + (128))), "r"(1) : "memory");
                        }
                        tcgen05_commit(dkv_b_full_addr);
                        tcgen05_commit(ds_free_addr);
                        if (blocks_3 > i_3 + 1) {
                            int _parity_dkr_drained = (int)((unsigned int)i_3 % 2);
                            mbarrier_wait_hint(dkr_drained_addr, _parity_dkr_drained, 10000000);
                            int _parity_k_full = (int)((unsigned int)(int)(unsigned int)(i_3 + 1) % 2);
                            mbarrier_wait_hint(k_full_addr, _parity_k_full, 10000000);
                            int _parity_s_free = (int)((unsigned int)(int)(unsigned int)(i_3 + 1) % 2) ^ 1;
                            mbarrier_wait_hint(s_free_addr, _parity_s_free, 10000000);
                            int _parity_dp_free = (int)((unsigned int)i_3 % 2);
                            mbarrier_wait_hint(dp_free_addr, _parity_dp_free, 10000000);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _smem_desc_lo_74 = ((qdo_k_addr) >> 4) & 0x3FFF;
                            int _smem_desc_lo_75 = ((v_k_addr) >> 4) & 0x3FFF;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 135267472;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 1018;\n\t"
                        "add.u32 blo, blo, 506;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_74), "r"(_smem_desc_lo_75), "r"(tmem_tmem), "r"(0) : "memory");
                            int _smem_desc_lo_76 = ((qr_k_addr) >> 4) & 0x3FFF;
                            int _smem_desc_lo_77 = ((kr_k_addr) >> 4) & 0x3FFF;
                            asm volatile(
                        "{\n\t"
                        ".reg .pred p0, p1;\n\t"
                        ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                        ".reg .b64 da, db;\n\t"
                        ""
                        "setp.ne.b32 p0, %3, 0;\n\t"
                        "setp.ne.b32 p1, 1, 0;\n\t"
                        ""
                        "mov.b32 adhi, 0x40004040;\n\t"
                        "mov.b32 bdhi, 0x40004040;\n\t"
                        "mov.b32 id, 68158608;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 2;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_76), "r"(_smem_desc_lo_77), "r"(tmem_tmem), "r"(1) : "memory");
                            tcgen05_commit(s_full_addr);
                            tcgen05_commit(dp_full_addr);
                        }
                    }
                    tcgen05_commit(dq_done_addr);
                }
            }
        // ---- Role: load ----
        } else if (warp == 17) {
            { // load_main
                int item_3 = token_base + token_step * blockIdx.x;
                int item_token_3 = ((wsel < 0) ? item_3 >> 1 : item_3);
                int item_head_3 = ((wsel < 0) ? (item_3 & 1) * 64 : wsel * 64);
                int lane_0_2 = lane;
                if (elect_sync()) {
                    #pragma unroll 1
                    for (int c = 0; c < 8; c++) {
                        unsigned int dst_0 = (unsigned int)(16384 * c);
                        tma_4d_gmem2smem(qdo_k_addr + dst_0, (&q_latent), 0, item_head_3, c, item_token_3, qdo_full_addr);
                        tma_4d_gmem2smem(qdo_k_addr + (dst_0 + 2048), (&dout), 0, item_head_3, c, item_token_3, qdo_full_addr);
                        unsigned int dst_1 = (unsigned int)(16384 * c + 4096);
                        tma_4d_gmem2smem(qdo_k_addr + dst_1, (&q_latent), 0, item_head_3 + 16, c, item_token_3, qdo_full_addr);
                        tma_4d_gmem2smem(qdo_k_addr + (dst_1 + 2048), (&dout), 0, item_head_3 + 16, c, item_token_3, qdo_full_addr);
                        unsigned int dst_2 = (unsigned int)(16384 * c + 8192);
                        tma_4d_gmem2smem(qdo_k_addr + dst_2, (&q_latent), 0, item_head_3 + 32, c, item_token_3, qdo_full_addr);
                        tma_4d_gmem2smem(qdo_k_addr + (dst_2 + 2048), (&dout), 0, item_head_3 + 32, c, item_token_3, qdo_full_addr);
                        unsigned int dst_3 = (unsigned int)(16384 * c + 12288);
                        tma_4d_gmem2smem(qdo_k_addr + dst_3, (&q_latent), 0, item_head_3 + 48, c, item_token_3, qdo_full_addr);
                        tma_4d_gmem2smem(qdo_k_addr + (dst_3 + 2048), (&dout), 0, item_head_3 + 48, c, item_token_3, qdo_full_addr);
                    }
                    tma_4d_gmem2smem(qr_k_addr, (&q_rope), 0, item_head_3, 0, item_token_3, qdo_full_addr);
                    mbarrier_arrive_expect_tx(qdo_full_addr, 139264);
                }
                int srow_0 = item_head_3 + lane_0_2;
                float srow_lse_0 = CUDART_INF_F;
                if (srow_0 < num_heads) {
                    long long sidx_0 = (long long)item_token_3 * (long long)num_heads + (long long)srow_0;
                    srow_lse_0 = lse[sidx_0] * 1.442695f;
                }
                stats[lane_0_2] = srow_lse_0;
                int srow_2 = item_head_3 + 32 + lane_0_2;
                float srow_lse_1 = CUDART_INF_F;
                if (srow_2 < num_heads) {
                    long long sidx_1 = (long long)item_token_3 * (long long)num_heads + (long long)srow_2;
                    srow_lse_1 = lse[sidx_1] * 1.442695f;
                }
                stats[32 + lane_0_2] = srow_lse_1;
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(stats_lse_addr);
            }
        // ---- Role: metadata ----
        } else if (warp == 18) {
            { // metadata_main
                int item_4 = token_base + token_step * blockIdx.x;
                int item_token_4 = ((wsel < 0) ? item_4 >> 1 : item_4);
                int item_head_4 = ((wsel < 0) ? (item_4 & 1) * 64 : wsel * 64);
                int lane_0_3 = lane;
                int active = topk;
                if (has_topk_length != 0) {
                    int _max_1 = ((topk_length[item_token_4]) > (0) ? (topk_length[item_token_4]) : (0));
                    int _min_0 = ((_max_1) < (topk) ? (_max_1) : (topk));
                    active = _min_0;
                }
                long long row_base = (long long)indices_offset + (long long)item_token_4 * (long long)idx_stride;
                int aligned4 = (int)(((idx_stride | indices_offset) & 3) == 0);
                int last_valid = -1;
                for (int blk = (active + 127) / 128 - 1; blk >= 0; blk--) {
                    int pos = blk * 128 + lane_0_3 * 4;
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
                int blocks_4 = (((last_valid + 64) / 64) > (1) ? ((last_valid + 64) / 64) : (1));
                if (lane_0_3 == 0) {
                    blocks_word[0] = blocks_4;
                    mbarrier_arrive(blocks_ready_addr);
                }
                if (lane_0_3 < 8) {
                    #pragma unroll 1
                    for (int i_4 = 0; i_4 < blocks_4; i_4++) {
                        int n = blocks_4 - 1 - i_4;
                        int slot_3 = i_4 % 2;
                        unsigned int mask = 0;
                        int position = n * 64 + lane_0_3 * 8;
                        alignas(8) int values[8];
                        int whole_tile = (int)(active >= n * 64 + 64 && ((idx_stride | indices_offset) & 7) == 0);
                        if (whole_tile != 0) {
                            alignas(8) int _vec_load_1[8];
                            {
                                uint32_t _iv_8_0;
                                uint32_t _iv_8_1;
                                uint32_t _iv_8_2;
                                uint32_t _iv_8_3;
                                uint32_t _iv_8_4;
                                uint32_t _iv_8_5;
                                uint32_t _iv_8_6;
                                uint32_t _iv_8_7;
                                asm volatile("ld.global.nc.L1::evict_first.L2::evict_normal.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                                    : "=r"(_iv_8_0), "=r"(_iv_8_1), "=r"(_iv_8_2), "=r"(_iv_8_3), "=r"(_iv_8_4), "=r"(_iv_8_5), "=r"(_iv_8_6), "=r"(_iv_8_7) : "l"((const void*)(indices + (row_base + (long long)position) + (0))) : "memory");
                                _vec_load_1[0 + 0] = (int32_t)_iv_8_0;
                                _vec_load_1[0 + 1] = (int32_t)_iv_8_1;
                                _vec_load_1[0 + 2] = (int32_t)_iv_8_2;
                                _vec_load_1[0 + 3] = (int32_t)_iv_8_3;
                                _vec_load_1[0 + 4] = (int32_t)_iv_8_4;
                                _vec_load_1[0 + 5] = (int32_t)_iv_8_5;
                                _vec_load_1[0 + 6] = (int32_t)_iv_8_6;
                                _vec_load_1[0 + 7] = (int32_t)_iv_8_7;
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
                            int clamped_1_0 = ((position) < (topk - 1) ? (position) : (topk - 1));
                            int value_2_0 = indices[row_base + (long long)clamped_1_0];
                            if (active <= position) {
                                value_2_0 = -1;
                            }
                            values[0] = value_2_0;
                            int clamped_1_1 = ((position + 1) < (topk - 1) ? (position + 1) : (topk - 1));
                            int value_2_1 = indices[row_base + (long long)clamped_1_1];
                            if (active <= position + 1) {
                                value_2_1 = -1;
                            }
                            values[1] = value_2_1;
                            int clamped_1_2 = ((position + 2) < (topk - 1) ? (position + 2) : (topk - 1));
                            int value_2_2 = indices[row_base + (long long)clamped_1_2];
                            if (active <= position + 2) {
                                value_2_2 = -1;
                            }
                            values[2] = value_2_2;
                            int clamped_1_3 = ((position + 3) < (topk - 1) ? (position + 3) : (topk - 1));
                            int value_2_3 = indices[row_base + (long long)clamped_1_3];
                            if (active <= position + 3) {
                                value_2_3 = -1;
                            }
                            values[3] = value_2_3;
                            int clamped_1_4 = ((position + 4) < (topk - 1) ? (position + 4) : (topk - 1));
                            int value_2_4 = indices[row_base + (long long)clamped_1_4];
                            if (active <= position + 4) {
                                value_2_4 = -1;
                            }
                            values[4] = value_2_4;
                            int clamped_1_5 = ((position + 5) < (topk - 1) ? (position + 5) : (topk - 1));
                            int value_2_5 = indices[row_base + (long long)clamped_1_5];
                            if (active <= position + 5) {
                                value_2_5 = -1;
                            }
                            values[5] = value_2_5;
                            int clamped_1_6 = ((position + 6) < (topk - 1) ? (position + 6) : (topk - 1));
                            int value_2_6 = indices[row_base + (long long)clamped_1_6];
                            if (active <= position + 6) {
                                value_2_6 = -1;
                            }
                            values[6] = value_2_6;
                            int clamped_1_7 = ((position + 7) < (topk - 1) ? (position + 7) : (topk - 1));
                            int value_2_7 = indices[row_base + (long long)clamped_1_7];
                            if (active <= position + 7) {
                                value_2_7 = -1;
                            }
                            values[7] = value_2_7;
                        }
                        int _stage_idx_free = (int)((unsigned int)i_4 % 2);
                        int _parity_idx_free = (int)((unsigned int)i_4 / 2 % 2) ^ 1;
                        mbarrier_wait_hint(idx_free_addr + (_stage_idx_free) * 8, _parity_idx_free, 10000000);
                        int ok_7_0 = (int)(values[0] >= 0 && values[0] < num_kv);
                        if (ok_7_0 != 0) {
                            mask = mask | 1;
                        } else {
                            values[0] = -1;
                        }
                        tile_idx[slot_3 * 80 + lane_0_3 * 8] = values[0];
                        int ok_7_1 = (int)(values[1] >= 0 && values[1] < num_kv);
                        if (ok_7_1 != 0) {
                            mask = mask | 2;
                        } else {
                            values[1] = -1;
                        }
                        tile_idx[slot_3 * 80 + lane_0_3 * 8 + 1] = values[1];
                        int ok_7_2 = (int)(values[2] >= 0 && values[2] < num_kv);
                        if (ok_7_2 != 0) {
                            mask = mask | 4;
                        } else {
                            values[2] = -1;
                        }
                        tile_idx[slot_3 * 80 + lane_0_3 * 8 + 2] = values[2];
                        int ok_7_3 = (int)(values[3] >= 0 && values[3] < num_kv);
                        if (ok_7_3 != 0) {
                            mask = mask | 8;
                        } else {
                            values[3] = -1;
                        }
                        tile_idx[slot_3 * 80 + lane_0_3 * 8 + 3] = values[3];
                        int ok_7_4 = (int)(values[4] >= 0 && values[4] < num_kv);
                        if (ok_7_4 != 0) {
                            mask = mask | 16;
                        } else {
                            values[4] = -1;
                        }
                        tile_idx[slot_3 * 80 + lane_0_3 * 8 + 4] = values[4];
                        int ok_7_5 = (int)(values[5] >= 0 && values[5] < num_kv);
                        if (ok_7_5 != 0) {
                            mask = mask | 32;
                        } else {
                            values[5] = -1;
                        }
                        tile_idx[slot_3 * 80 + lane_0_3 * 8 + 5] = values[5];
                        int ok_7_6 = (int)(values[6] >= 0 && values[6] < num_kv);
                        if (ok_7_6 != 0) {
                            mask = mask | 64;
                        } else {
                            values[6] = -1;
                        }
                        tile_idx[slot_3 * 80 + lane_0_3 * 8 + 6] = values[6];
                        int ok_7_7 = (int)(values[7] >= 0 && values[7] < num_kv);
                        if (ok_7_7 != 0) {
                            mask = mask | 128;
                        } else {
                            values[7] = -1;
                        }
                        tile_idx[slot_3 * 80 + lane_0_3 * 8 + 7] = values[7];
                        validity8[slot_3 * 320 + 256 + lane_0_3] = mask;
                        mbarrier_arrive(idx_full_addr + ((int)((unsigned int)i_4 % 2)) * 8);
                    }
                }
            }
        // ---- Role: spare ----
        } else if (warp == 19) {
            // idle — no tasks assigned
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 4) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"
