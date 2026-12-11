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

__global__ __launch_bounds__(640, LAUNCH_MIN_BLOCKS) void
kernel_cake_dsa_h64_det_train_061d356cd9a8047d7360(const __grid_constant__ CUtensorMap q_rope, const __grid_constant__ CUtensorMap ds_in, const __grid_constant__ CUtensorMap kv_latent, const __grid_constant__ CUtensorMap k_rope, __nv_bfloat16* __restrict__ dq_latent, __nv_bfloat16* __restrict__ dq_rope, int* __restrict__ indices, int* __restrict__ topk_length, int* __restrict__ dkr_acc, int* __restrict__ e_rope, int* __restrict__ e_lat, unsigned long long* __restrict__ cnt64, int dkr_stride, int dkr_col0, int num_queries, int num_kv, int topk, int idx_stride, int indices_offset, int has_topk_length, int num_heads)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define qr_full_addr (mbar_base + 0)
    #define blocks_ready_addr (mbar_base + 8)
    #define dq_done_addr (mbar_base + 16)
    #define idx_full_addr (mbar_base + 24)
    #define idx_free_addr (mbar_base + 56)
    #define k_full_addr (mbar_base + 88)
    #define k_free_addr (mbar_base + 120)
    #define kr_free_addr (mbar_base + 152)
    #define ds_full_addr (mbar_base + 168)
    #define ds_free_addr (mbar_base + 200)
    #define dkr_full_addr (mbar_base + 232)
    #define dkr_drained_addr (mbar_base + 264)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    __nv_bfloat16* klat = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int klat_addr = smem + 1024;
    __nv_bfloat16* ds_k = reinterpret_cast<__nv_bfloat16*>(smem_raw + 132096);
    const int ds_k_addr = smem + 132096;
    __nv_bfloat16* ds_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 132096);
    const int ds_mn_addr = smem + 132096;
    __nv_bfloat16* kr_mn4 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 197632);
    const int kr_mn4_addr = smem + 197632;
    __nv_bfloat16* kr_mn2 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 197632);
    const int kr_mn2_addr = smem + 197632;
    __nv_bfloat16* qr_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 214016);
    const int qr_mn_addr = smem + 214016;
    int* tile_idx = reinterpret_cast<int*>(smem_raw + 230400);
    const int tile_idx_addr = smem + 230400;
    int* blocks_word = reinterpret_cast<int*>(smem_raw + 231424);
    const int blocks_word_addr = smem + 231424;

    // Kernel setup ops
    if (warp == 17 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&q_rope))) : "memory"); }
    if (warp == 17 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&ds_in))) : "memory"); }
    if (warp == 0 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&kv_latent))) : "memory"); }
    if (warp == 0 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&k_rope))) : "memory"); }

    // Mbarrier init (37 barriers at smem_raw[0..296))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // qr_full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // blocks_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            // dq_done: 1 barriers, init_count=1
            mbarrier_init(smem + 16, 1);
            // idx_full: 4 barriers, init_count=8
            mbarrier_init(smem + 24, 8);
            mbarrier_init(smem + 32, 8);
            mbarrier_init(smem + 40, 8);
            mbarrier_init(smem + 48, 8);
            // idx_free: 4 barriers, init_count=260
            mbarrier_init(smem + 56, 260);
            mbarrier_init(smem + 64, 260);
            mbarrier_init(smem + 72, 260);
            mbarrier_init(smem + 80, 260);
            // k_full: 4 barriers, init_count=4
            mbarrier_init(smem + 88, 4);
            mbarrier_init(smem + 96, 4);
            mbarrier_init(smem + 104, 4);
            mbarrier_init(smem + 112, 4);
            // k_free: 4 barriers, init_count=1
            mbarrier_init(smem + 120, 1);
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            mbarrier_init(smem + 144, 1);
            // kr_free: 2 barriers, init_count=1
            mbarrier_init(smem + 152, 1);
            mbarrier_init(smem + 160, 1);
            // ds_full: 4 barriers, init_count=1
            mbarrier_init(smem + 168, 1);
            mbarrier_init(smem + 176, 1);
            mbarrier_init(smem + 184, 1);
            mbarrier_init(smem + 192, 1);
            // ds_free: 4 barriers, init_count=1
            mbarrier_init(smem + 200, 1);
            mbarrier_init(smem + 208, 1);
            mbarrier_init(smem + 216, 1);
            mbarrier_init(smem + 224, 1);
            // dkr_full: 4 barriers, init_count=1
            mbarrier_init(smem + 232, 1);
            mbarrier_init(smem + 240, 1);
            mbarrier_init(smem + 248, 1);
            mbarrier_init(smem + 256, 1);
            // dkr_drained: 4 barriers, init_count=256
            mbarrier_init(smem + 264, 256);
            mbarrier_init(smem + 272, 256);
            mbarrier_init(smem + 280, 256);
            mbarrier_init(smem + 288, 256);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 296);
    if (warp == 4) {
        int _tmem_hold = smem + 296;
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
            int item = blockIdx.x;
            int pw = warp;
            mbarrier_wait_hint(blocks_ready_addr, 0, 10000000);
            int blocks = blocks_word[0];
            int do_split = (int)(num_kv <= 65536);
            if (elect_sync()) {
                #pragma unroll 1
                for (int i = 0; i < blocks; i++) {
                    int slot = i % 4;
                    int _stage_idx_full = (int)((unsigned int)i % 4);
                    int _parity_idx_full = (int)((unsigned int)i / 4 % 2);
                    mbarrier_wait_hint(idx_full_addr + (_stage_idx_full) * 8, _parity_idx_full, 10000000);
                    alignas(8) int rows[16];
                    rows[0] = tile_idx[slot * 64 + pw * 4];
                    rows[1] = tile_idx[slot * 64 + pw * 4 + 1];
                    rows[2] = tile_idx[slot * 64 + pw * 4 + 2];
                    rows[3] = tile_idx[slot * 64 + pw * 4 + 3];
                    rows[4] = tile_idx[slot * 64 + 16 + pw * 4];
                    rows[5] = tile_idx[slot * 64 + 16 + pw * 4 + 1];
                    rows[6] = tile_idx[slot * 64 + 16 + pw * 4 + 2];
                    rows[7] = tile_idx[slot * 64 + 16 + pw * 4 + 3];
                    rows[8] = tile_idx[slot * 64 + 32 + pw * 4];
                    rows[9] = tile_idx[slot * 64 + 32 + pw * 4 + 1];
                    rows[10] = tile_idx[slot * 64 + 32 + pw * 4 + 2];
                    rows[11] = tile_idx[slot * 64 + 32 + pw * 4 + 3];
                    rows[12] = tile_idx[slot * 64 + 48 + pw * 4];
                    rows[13] = tile_idx[slot * 64 + 48 + pw * 4 + 1];
                    rows[14] = tile_idx[slot * 64 + 48 + pw * 4 + 2];
                    rows[15] = tile_idx[slot * 64 + 48 + pw * 4 + 3];
                    mbarrier_arrive(idx_free_addr + ((int)((unsigned int)i % 4)) * 8);
                    int _stage_k_free = (int)((unsigned int)i % 4);
                    int _parity_k_free = (int)((unsigned int)i / 4 % 2) ^ 1;
                    mbarrier_wait_hint(k_free_addr + (_stage_k_free) * 8, _parity_k_free, 10000000);
                    if ((item & 1) == 0) {
                        if (do_split != 0) {
                            int _stage_kr_free = (int)((unsigned int)i % 2);
                            int _parity_kr_free = (int)((unsigned int)i / 2 % 2) ^ 1;
                            mbarrier_wait_hint(kr_free_addr + (_stage_kr_free) * 8, _parity_kr_free, 10000000);
                        }
                        mbarrier_arrive_expect_tx(k_full_addr + ((int)((unsigned int)i % 4)) * 8, 10240);
                    } else {
                        mbarrier_arrive_expect_tx(k_full_addr + ((int)((unsigned int)i % 4)) * 8, 8192);
                    }
                    unsigned int kaddr = klat_addr + (unsigned int)(slot * 32768);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 0 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"((item & 1) * 4 * 64), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 2048 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"((item & 1) * 4 * 64), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 4096 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"((item & 1) * 4 * 64), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 6144 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"((item & 1) * 4 * 64), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 8192 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 1) * 64), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 10240 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 1) * 64), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 12288 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 1) * 64), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 14336 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 1) * 64), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 16384 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 2) * 64), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 18432 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 2) * 64), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 20480 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 2) * 64), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 22528 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 2) * 64), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 24576 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 3) * 64), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 26624 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 3) * 64), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 28672 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 3) * 64), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                        ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                        :: "r"(kaddr + 30720 + (unsigned int)(pw * 512)), "l"((&kv_latent)), "r"(((item & 1) * 4 + 3) * 64), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    if ((item & 1) == 0) {
                        int krs = ((do_split != 0) ? i % 2 : slot);
                        unsigned int raddr = kr_mn4_addr + (unsigned int)(krs * 8192);
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                            :: "r"(raddr + 0 + (unsigned int)(pw * 512)), "l"((&k_rope)), "r"(0), "r"(rows[0]), "r"(rows[1]), "r"(rows[2]), "r"(rows[3]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                            :: "r"(raddr + 2048 + (unsigned int)(pw * 512)), "l"((&k_rope)), "r"(0), "r"(rows[4]), "r"(rows[5]), "r"(rows[6]), "r"(rows[7]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                            :: "r"(raddr + 4096 + (unsigned int)(pw * 512)), "l"((&k_rope)), "r"(0), "r"(rows[8]), "r"(rows[9]), "r"(rows[10]), "r"(rows[11]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                            :: "r"(raddr + 6144 + (unsigned int)(pw * 512)), "l"((&k_rope)), "r"(0), "r"(rows[12]), "r"(rows[13]), "r"(rows[14]), "r"(rows[15]), "r"(k_full_addr + ((int)((unsigned int)i % 4)) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                }
            }
        }
    }
    // ---- Role: compute ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 128;");
        { // compute_main
            int item_1 = blockIdx.x;
            int lane_0 = lane;
            int w = warp - 4;
            int lane_base = (tid & 96) << 16;
            int head = w * 32 + lane_0;
            int ok = (int)(head < num_heads);
            long long hrow = (long long)(num_queries - 1 - (item_1 >> 1)) * (long long)num_heads + (long long)head;
            long long lat_base = hrow * 512ll + (long long)((item_1 & 1) * 256);
            long long rope_base = hrow * 64ll;
            mbarrier_wait_hint(dq_done_addr, 0, 10000000);
            asm volatile("tcgen05.fence::after_thread_sync;");
            alignas(8) float acc_0[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(acc_0[0]), "=f"(acc_0[1]), "=f"(acc_0[2]), "=f"(acc_0[3]), "=f"(acc_0[4]), "=f"(acc_0[5]), "=f"(acc_0[6]), "=f"(acc_0[7]), "=f"(acc_0[8]), "=f"(acc_0[9]), "=f"(acc_0[10]), "=f"(acc_0[11]), "=f"(acc_0[12]), "=f"(acc_0[13]), "=f"(acc_0[14]), "=f"(acc_0[15]), "=f"(acc_0[16]), "=f"(acc_0[17]), "=f"(acc_0[18]), "=f"(acc_0[19]), "=f"(acc_0[20]), "=f"(acc_0[21]), "=f"(acc_0[22]), "=f"(acc_0[23]), "=f"(acc_0[24]), "=f"(acc_0[25]), "=f"(acc_0[26]), "=f"(acc_0[27]), "=f"(acc_0[28]), "=f"(acc_0[29]), "=f"(acc_0[30]), "=f"(acc_0[31])
                : "r"(tmem_tmem + lane_base + 0));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int pk_0[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_0[_lp*2 + 0], acc_0[_lp*2+1 + 0]));
                pk_0[_lp] = *(uint32_t*)&_bf2;
            }
            if (ok != 0) {
                reinterpret_cast<int4*>(dq_latent + (lat_base + 0ll))[0] = reinterpret_cast<int4*>(pk_0)[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 8ll))[0] = reinterpret_cast<int4*>(pk_0 + (4))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 16ll))[0] = reinterpret_cast<int4*>(pk_0 + (8))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 24ll))[0] = reinterpret_cast<int4*>(pk_0 + (12))[0];
            }
            alignas(8) float acc_1[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(acc_1[0]), "=f"(acc_1[1]), "=f"(acc_1[2]), "=f"(acc_1[3]), "=f"(acc_1[4]), "=f"(acc_1[5]), "=f"(acc_1[6]), "=f"(acc_1[7]), "=f"(acc_1[8]), "=f"(acc_1[9]), "=f"(acc_1[10]), "=f"(acc_1[11]), "=f"(acc_1[12]), "=f"(acc_1[13]), "=f"(acc_1[14]), "=f"(acc_1[15]), "=f"(acc_1[16]), "=f"(acc_1[17]), "=f"(acc_1[18]), "=f"(acc_1[19]), "=f"(acc_1[20]), "=f"(acc_1[21]), "=f"(acc_1[22]), "=f"(acc_1[23]), "=f"(acc_1[24]), "=f"(acc_1[25]), "=f"(acc_1[26]), "=f"(acc_1[27]), "=f"(acc_1[28]), "=f"(acc_1[29]), "=f"(acc_1[30]), "=f"(acc_1[31])
                : "r"(tmem_tmem + lane_base + 32));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int pk_1[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_1[_lp*2 + 0], acc_1[_lp*2+1 + 0]));
                pk_1[_lp] = *(uint32_t*)&_bf2;
            }
            if (ok != 0) {
                reinterpret_cast<int4*>(dq_latent + (lat_base + 32ll))[0] = reinterpret_cast<int4*>(pk_1)[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 40ll))[0] = reinterpret_cast<int4*>(pk_1 + (4))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 48ll))[0] = reinterpret_cast<int4*>(pk_1 + (8))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 56ll))[0] = reinterpret_cast<int4*>(pk_1 + (12))[0];
            }
            alignas(8) float acc_2[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(acc_2[0]), "=f"(acc_2[1]), "=f"(acc_2[2]), "=f"(acc_2[3]), "=f"(acc_2[4]), "=f"(acc_2[5]), "=f"(acc_2[6]), "=f"(acc_2[7]), "=f"(acc_2[8]), "=f"(acc_2[9]), "=f"(acc_2[10]), "=f"(acc_2[11]), "=f"(acc_2[12]), "=f"(acc_2[13]), "=f"(acc_2[14]), "=f"(acc_2[15]), "=f"(acc_2[16]), "=f"(acc_2[17]), "=f"(acc_2[18]), "=f"(acc_2[19]), "=f"(acc_2[20]), "=f"(acc_2[21]), "=f"(acc_2[22]), "=f"(acc_2[23]), "=f"(acc_2[24]), "=f"(acc_2[25]), "=f"(acc_2[26]), "=f"(acc_2[27]), "=f"(acc_2[28]), "=f"(acc_2[29]), "=f"(acc_2[30]), "=f"(acc_2[31])
                : "r"(tmem_tmem + lane_base + 64));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int pk_2[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_2[_lp*2 + 0], acc_2[_lp*2+1 + 0]));
                pk_2[_lp] = *(uint32_t*)&_bf2;
            }
            if (ok != 0) {
                reinterpret_cast<int4*>(dq_latent + (lat_base + 64ll))[0] = reinterpret_cast<int4*>(pk_2)[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 72ll))[0] = reinterpret_cast<int4*>(pk_2 + (4))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 80ll))[0] = reinterpret_cast<int4*>(pk_2 + (8))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 88ll))[0] = reinterpret_cast<int4*>(pk_2 + (12))[0];
            }
            alignas(8) float acc_3[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(acc_3[0]), "=f"(acc_3[1]), "=f"(acc_3[2]), "=f"(acc_3[3]), "=f"(acc_3[4]), "=f"(acc_3[5]), "=f"(acc_3[6]), "=f"(acc_3[7]), "=f"(acc_3[8]), "=f"(acc_3[9]), "=f"(acc_3[10]), "=f"(acc_3[11]), "=f"(acc_3[12]), "=f"(acc_3[13]), "=f"(acc_3[14]), "=f"(acc_3[15]), "=f"(acc_3[16]), "=f"(acc_3[17]), "=f"(acc_3[18]), "=f"(acc_3[19]), "=f"(acc_3[20]), "=f"(acc_3[21]), "=f"(acc_3[22]), "=f"(acc_3[23]), "=f"(acc_3[24]), "=f"(acc_3[25]), "=f"(acc_3[26]), "=f"(acc_3[27]), "=f"(acc_3[28]), "=f"(acc_3[29]), "=f"(acc_3[30]), "=f"(acc_3[31])
                : "r"(tmem_tmem + lane_base + 96));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int pk_3[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_3[_lp*2 + 0], acc_3[_lp*2+1 + 0]));
                pk_3[_lp] = *(uint32_t*)&_bf2;
            }
            if (ok != 0) {
                reinterpret_cast<int4*>(dq_latent + (lat_base + 96ll))[0] = reinterpret_cast<int4*>(pk_3)[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 104ll))[0] = reinterpret_cast<int4*>(pk_3 + (4))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 112ll))[0] = reinterpret_cast<int4*>(pk_3 + (8))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 120ll))[0] = reinterpret_cast<int4*>(pk_3 + (12))[0];
            }
            alignas(8) float acc_4[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(acc_4[0]), "=f"(acc_4[1]), "=f"(acc_4[2]), "=f"(acc_4[3]), "=f"(acc_4[4]), "=f"(acc_4[5]), "=f"(acc_4[6]), "=f"(acc_4[7]), "=f"(acc_4[8]), "=f"(acc_4[9]), "=f"(acc_4[10]), "=f"(acc_4[11]), "=f"(acc_4[12]), "=f"(acc_4[13]), "=f"(acc_4[14]), "=f"(acc_4[15]), "=f"(acc_4[16]), "=f"(acc_4[17]), "=f"(acc_4[18]), "=f"(acc_4[19]), "=f"(acc_4[20]), "=f"(acc_4[21]), "=f"(acc_4[22]), "=f"(acc_4[23]), "=f"(acc_4[24]), "=f"(acc_4[25]), "=f"(acc_4[26]), "=f"(acc_4[27]), "=f"(acc_4[28]), "=f"(acc_4[29]), "=f"(acc_4[30]), "=f"(acc_4[31])
                : "r"(tmem_tmem + lane_base + 128));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int pk_4[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_4[_lp*2 + 0], acc_4[_lp*2+1 + 0]));
                pk_4[_lp] = *(uint32_t*)&_bf2;
            }
            if (ok != 0) {
                reinterpret_cast<int4*>(dq_latent + (lat_base + 128ll))[0] = reinterpret_cast<int4*>(pk_4)[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 136ll))[0] = reinterpret_cast<int4*>(pk_4 + (4))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 144ll))[0] = reinterpret_cast<int4*>(pk_4 + (8))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 152ll))[0] = reinterpret_cast<int4*>(pk_4 + (12))[0];
            }
            alignas(8) float acc_5[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(acc_5[0]), "=f"(acc_5[1]), "=f"(acc_5[2]), "=f"(acc_5[3]), "=f"(acc_5[4]), "=f"(acc_5[5]), "=f"(acc_5[6]), "=f"(acc_5[7]), "=f"(acc_5[8]), "=f"(acc_5[9]), "=f"(acc_5[10]), "=f"(acc_5[11]), "=f"(acc_5[12]), "=f"(acc_5[13]), "=f"(acc_5[14]), "=f"(acc_5[15]), "=f"(acc_5[16]), "=f"(acc_5[17]), "=f"(acc_5[18]), "=f"(acc_5[19]), "=f"(acc_5[20]), "=f"(acc_5[21]), "=f"(acc_5[22]), "=f"(acc_5[23]), "=f"(acc_5[24]), "=f"(acc_5[25]), "=f"(acc_5[26]), "=f"(acc_5[27]), "=f"(acc_5[28]), "=f"(acc_5[29]), "=f"(acc_5[30]), "=f"(acc_5[31])
                : "r"(tmem_tmem + lane_base + 160));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int pk_5[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_5[_lp*2 + 0], acc_5[_lp*2+1 + 0]));
                pk_5[_lp] = *(uint32_t*)&_bf2;
            }
            if (ok != 0) {
                reinterpret_cast<int4*>(dq_latent + (lat_base + 160ll))[0] = reinterpret_cast<int4*>(pk_5)[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 168ll))[0] = reinterpret_cast<int4*>(pk_5 + (4))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 176ll))[0] = reinterpret_cast<int4*>(pk_5 + (8))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 184ll))[0] = reinterpret_cast<int4*>(pk_5 + (12))[0];
            }
            alignas(8) float acc_6[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(acc_6[0]), "=f"(acc_6[1]), "=f"(acc_6[2]), "=f"(acc_6[3]), "=f"(acc_6[4]), "=f"(acc_6[5]), "=f"(acc_6[6]), "=f"(acc_6[7]), "=f"(acc_6[8]), "=f"(acc_6[9]), "=f"(acc_6[10]), "=f"(acc_6[11]), "=f"(acc_6[12]), "=f"(acc_6[13]), "=f"(acc_6[14]), "=f"(acc_6[15]), "=f"(acc_6[16]), "=f"(acc_6[17]), "=f"(acc_6[18]), "=f"(acc_6[19]), "=f"(acc_6[20]), "=f"(acc_6[21]), "=f"(acc_6[22]), "=f"(acc_6[23]), "=f"(acc_6[24]), "=f"(acc_6[25]), "=f"(acc_6[26]), "=f"(acc_6[27]), "=f"(acc_6[28]), "=f"(acc_6[29]), "=f"(acc_6[30]), "=f"(acc_6[31])
                : "r"(tmem_tmem + lane_base + 192));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int pk_6[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_6[_lp*2 + 0], acc_6[_lp*2+1 + 0]));
                pk_6[_lp] = *(uint32_t*)&_bf2;
            }
            if (ok != 0) {
                reinterpret_cast<int4*>(dq_latent + (lat_base + 192ll))[0] = reinterpret_cast<int4*>(pk_6)[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 200ll))[0] = reinterpret_cast<int4*>(pk_6 + (4))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 208ll))[0] = reinterpret_cast<int4*>(pk_6 + (8))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 216ll))[0] = reinterpret_cast<int4*>(pk_6 + (12))[0];
            }
            alignas(8) float acc_7[32];
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(acc_7[0]), "=f"(acc_7[1]), "=f"(acc_7[2]), "=f"(acc_7[3]), "=f"(acc_7[4]), "=f"(acc_7[5]), "=f"(acc_7[6]), "=f"(acc_7[7]), "=f"(acc_7[8]), "=f"(acc_7[9]), "=f"(acc_7[10]), "=f"(acc_7[11]), "=f"(acc_7[12]), "=f"(acc_7[13]), "=f"(acc_7[14]), "=f"(acc_7[15]), "=f"(acc_7[16]), "=f"(acc_7[17]), "=f"(acc_7[18]), "=f"(acc_7[19]), "=f"(acc_7[20]), "=f"(acc_7[21]), "=f"(acc_7[22]), "=f"(acc_7[23]), "=f"(acc_7[24]), "=f"(acc_7[25]), "=f"(acc_7[26]), "=f"(acc_7[27]), "=f"(acc_7[28]), "=f"(acc_7[29]), "=f"(acc_7[30]), "=f"(acc_7[31])
                : "r"(tmem_tmem + lane_base + 224));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            alignas(8) unsigned int pk_7[16];
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_7[_lp*2 + 0], acc_7[_lp*2+1 + 0]));
                pk_7[_lp] = *(uint32_t*)&_bf2;
            }
            if (ok != 0) {
                reinterpret_cast<int4*>(dq_latent + (lat_base + 224ll))[0] = reinterpret_cast<int4*>(pk_7)[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 232ll))[0] = reinterpret_cast<int4*>(pk_7 + (4))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 240ll))[0] = reinterpret_cast<int4*>(pk_7 + (8))[0];
                reinterpret_cast<int4*>(dq_latent + (lat_base + 248ll))[0] = reinterpret_cast<int4*>(pk_7 + (12))[0];
            }
            if ((item_1 & 1) == 0) {
                alignas(8) float acc_r_0[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(acc_r_0[0]), "=f"(acc_r_0[1]), "=f"(acc_r_0[2]), "=f"(acc_r_0[3]), "=f"(acc_r_0[4]), "=f"(acc_r_0[5]), "=f"(acc_r_0[6]), "=f"(acc_r_0[7]), "=f"(acc_r_0[8]), "=f"(acc_r_0[9]), "=f"(acc_r_0[10]), "=f"(acc_r_0[11]), "=f"(acc_r_0[12]), "=f"(acc_r_0[13]), "=f"(acc_r_0[14]), "=f"(acc_r_0[15]), "=f"(acc_r_0[16]), "=f"(acc_r_0[17]), "=f"(acc_r_0[18]), "=f"(acc_r_0[19]), "=f"(acc_r_0[20]), "=f"(acc_r_0[21]), "=f"(acc_r_0[22]), "=f"(acc_r_0[23]), "=f"(acc_r_0[24]), "=f"(acc_r_0[25]), "=f"(acc_r_0[26]), "=f"(acc_r_0[27]), "=f"(acc_r_0[28]), "=f"(acc_r_0[29]), "=f"(acc_r_0[30]), "=f"(acc_r_0[31])
                    : "r"(tmem_tmem + lane_base + 256 + 0));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                alignas(8) unsigned int pk_r_0[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_r_0[_lp*2 + 0], acc_r_0[_lp*2+1 + 0]));
                    pk_r_0[_lp] = *(uint32_t*)&_bf2;
                }
                if (ok != 0) {
                    reinterpret_cast<int4*>(dq_rope + (rope_base + 0ll))[0] = reinterpret_cast<int4*>(pk_r_0)[0];
                    reinterpret_cast<int4*>(dq_rope + (rope_base + 8ll))[0] = reinterpret_cast<int4*>(pk_r_0 + (4))[0];
                    reinterpret_cast<int4*>(dq_rope + (rope_base + 16ll))[0] = reinterpret_cast<int4*>(pk_r_0 + (8))[0];
                    reinterpret_cast<int4*>(dq_rope + (rope_base + 24ll))[0] = reinterpret_cast<int4*>(pk_r_0 + (12))[0];
                }
                alignas(8) float acc_r_1[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(acc_r_1[0]), "=f"(acc_r_1[1]), "=f"(acc_r_1[2]), "=f"(acc_r_1[3]), "=f"(acc_r_1[4]), "=f"(acc_r_1[5]), "=f"(acc_r_1[6]), "=f"(acc_r_1[7]), "=f"(acc_r_1[8]), "=f"(acc_r_1[9]), "=f"(acc_r_1[10]), "=f"(acc_r_1[11]), "=f"(acc_r_1[12]), "=f"(acc_r_1[13]), "=f"(acc_r_1[14]), "=f"(acc_r_1[15]), "=f"(acc_r_1[16]), "=f"(acc_r_1[17]), "=f"(acc_r_1[18]), "=f"(acc_r_1[19]), "=f"(acc_r_1[20]), "=f"(acc_r_1[21]), "=f"(acc_r_1[22]), "=f"(acc_r_1[23]), "=f"(acc_r_1[24]), "=f"(acc_r_1[25]), "=f"(acc_r_1[26]), "=f"(acc_r_1[27]), "=f"(acc_r_1[28]), "=f"(acc_r_1[29]), "=f"(acc_r_1[30]), "=f"(acc_r_1[31])
                    : "r"(tmem_tmem + lane_base + 256 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                alignas(8) unsigned int pk_r_1[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_r_1[_lp*2 + 0], acc_r_1[_lp*2+1 + 0]));
                    pk_r_1[_lp] = *(uint32_t*)&_bf2;
                }
                if (ok != 0) {
                    reinterpret_cast<int4*>(dq_rope + (rope_base + 32ll))[0] = reinterpret_cast<int4*>(pk_r_1)[0];
                    reinterpret_cast<int4*>(dq_rope + (rope_base + 40ll))[0] = reinterpret_cast<int4*>(pk_r_1 + (4))[0];
                    reinterpret_cast<int4*>(dq_rope + (rope_base + 48ll))[0] = reinterpret_cast<int4*>(pk_r_1 + (8))[0];
                    reinterpret_cast<int4*>(dq_rope + (rope_base + 56ll))[0] = reinterpret_cast<int4*>(pk_r_1 + (12))[0];
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
        }
    }
    // ---- Role: reduce ----
    if (warp >= 8 && warp <= 15) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 104;");
        { // reduce_main
            int item_2 = blockIdx.x;
            int lane_0_1 = lane;
            int w2 = (warp - 8) % 4;
            int wg = (warp - 8) / 4;
            int lane_base_1 = (tid & 96) << 16;
            mbarrier_wait_hint(blocks_ready_addr, 0, 10000000);
            int blocks_1 = blocks_word[0];
            int rope_col = 16 * w2 + lane_0_1 % 16;
            int rope_hi = lane_0_1 / 16 * 16;
            if (num_kv <= 65536) {
                int np = (blocks_1 + 1) / 2;
                #pragma unroll 1
                for (int p = 0; p < np; p++) {
                    int i_2 = 2 * p;
                    if (i_2 < blocks_1) {
                        int _stage_idx_full_1 = (int)((unsigned int)(2 * p) % 4);
                        int _parity_idx_full_1 = (int)((unsigned int)(2 * p) / 4 % 2);
                        mbarrier_wait_hint(idx_full_addr + (_stage_idx_full_1) * 8, _parity_idx_full_1, 10000000);
                        int key_l_0 = tile_idx[2 * p % 4 * 64 + wg * 32 + lane_0_1];
                        mbarrier_arrive(idx_free_addr + ((int)((unsigned int)(2 * p) % 4)) * 8);
                        if ((item_2 & 1) == 0) {
                            int er_l_0 = 0;
                            int et_l_0 = 0;
                            if (key_l_0 >= 0) {
                                er_l_0 = e_rope[(long long)key_l_0];
                                et_l_0 = e_lat[(long long)key_l_0] >> 16;
                            }
                            float s_rope_l = 0.0f;
                            unsigned int thr_l = 4294967295u;
                            int roff_r = 0;
                            if (key_l_0 >= 0) {
                                s_rope_l = __uint_as_float((unsigned int)(127 - er_l_0) << 23);
                                thr_l = (unsigned int)(127 + et_l_0) << 23;
                                roff_r = key_l_0 * dkr_stride + dkr_col0;
                            }
                            unsigned int vmask = __ballot_sync(0xFFFFFFFF, key_l_0 >= 0);
                            unsigned int thr_w;
                            asm volatile("redux.sync.min.u32 %0, %1, 0xFFFFFFFF;" : "=r"(thr_w) : "r"(thr_l));
                            int _find_first_set_0 = __ffs((int)vmask);
                            int first = _find_first_set_0 - 1 & 31;
                            int roff_rv = __shfl_sync(0xFFFFFFFF, roff_r, first);
                            if (key_l_0 < 0) {
                                roff_r = roff_rv;
                            }
                            int _stage_dkr_full = (int)((unsigned int)p % 2);
                            int _parity_dkr_full = (int)((unsigned int)p / 2 % 2);
                            mbarrier_wait_hint(dkr_full_addr + (_stage_dkr_full) * 8, _parity_dkr_full, 10000000);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            alignas(8) float rk[16];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x32bx2.x16.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16], 16;"
                                : "=r"(*reinterpret_cast<uint32_t*>(&rk[0])), "=r"(*reinterpret_cast<uint32_t*>(&rk[1])), "=r"(*reinterpret_cast<uint32_t*>(&rk[2])), "=r"(*reinterpret_cast<uint32_t*>(&rk[3])), "=r"(*reinterpret_cast<uint32_t*>(&rk[4])), "=r"(*reinterpret_cast<uint32_t*>(&rk[5])), "=r"(*reinterpret_cast<uint32_t*>(&rk[6])), "=r"(*reinterpret_cast<uint32_t*>(&rk[7])), "=r"(*reinterpret_cast<uint32_t*>(&rk[8])), "=r"(*reinterpret_cast<uint32_t*>(&rk[9])), "=r"(*reinterpret_cast<uint32_t*>(&rk[10])), "=r"(*reinterpret_cast<uint32_t*>(&rk[11])), "=r"(*reinterpret_cast<uint32_t*>(&rk[12])), "=r"(*reinterpret_cast<uint32_t*>(&rk[13])), "=r"(*reinterpret_cast<uint32_t*>(&rk[14])), "=r"(*reinterpret_cast<uint32_t*>(&rk[15]))
                                : "r"(tmem_tmem + lane_base_1 + (320 + 64 * (p % 2)) + wg * 32));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            mbarrier_arrive(dkr_drained_addr + ((int)((unsigned int)p % 2)) * 8);
                            if (vmask != 0) {
                                int src_c_0 = rope_hi;
                                int rr_0 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_0);
                                float sc_0 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_0);
                                int kc_0 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_0);
                                float y_0 = rk[0] * sc_0;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_0 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_0))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_1;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_1) : "f"(y_0));
                                rk[0] = ((kc_0 >= 0) ? _abs_1 : 0.0f);
                                int src_c_1 = rope_hi + 1;
                                int rr_1 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_1);
                                float sc_1 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_1);
                                int kc_1 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_1);
                                float y_1 = rk[1] * sc_1;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_1 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_1))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_2;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_2) : "f"(y_1));
                                rk[1] = ((kc_1 >= 0) ? _abs_2 : 0.0f);
                                int src_c_2 = rope_hi + 2;
                                int rr_2 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_2);
                                float sc_2 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_2);
                                int kc_2 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_2);
                                float y_2 = rk[2] * sc_2;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_2 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_2))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_3;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_3) : "f"(y_2));
                                rk[2] = ((kc_2 >= 0) ? _abs_3 : 0.0f);
                                int src_c_3 = rope_hi + 3;
                                int rr_3 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_3);
                                float sc_3 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_3);
                                int kc_3 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_3);
                                float y_3 = rk[3] * sc_3;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_3 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_3))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_4;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_4) : "f"(y_3));
                                rk[3] = ((kc_3 >= 0) ? _abs_4 : 0.0f);
                                int src_c_4 = rope_hi + 4;
                                int rr_4 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_4);
                                float sc_4 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_4);
                                int kc_4 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_4);
                                float y_4 = rk[4] * sc_4;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_4 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_4))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_5;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_5) : "f"(y_4));
                                rk[4] = ((kc_4 >= 0) ? _abs_5 : 0.0f);
                                int src_c_5 = rope_hi + 5;
                                int rr_5 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_5);
                                float sc_5 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_5);
                                int kc_5 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_5);
                                float y_5 = rk[5] * sc_5;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_5 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_5))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_6;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_6) : "f"(y_5));
                                rk[5] = ((kc_5 >= 0) ? _abs_6 : 0.0f);
                                int src_c_6 = rope_hi + 6;
                                int rr_6 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_6);
                                float sc_6 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_6);
                                int kc_6 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_6);
                                float y_6 = rk[6] * sc_6;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_6 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_6))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_7;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_7) : "f"(y_6));
                                rk[6] = ((kc_6 >= 0) ? _abs_7 : 0.0f);
                                int src_c_7 = rope_hi + 7;
                                int rr_7 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_7);
                                float sc_7 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_7);
                                int kc_7 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_7);
                                float y_7 = rk[7] * sc_7;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_7 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_7))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_8;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_8) : "f"(y_7));
                                rk[7] = ((kc_7 >= 0) ? _abs_8 : 0.0f);
                                int src_c_8 = rope_hi + 8;
                                int rr_8 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_8);
                                float sc_8 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_8);
                                int kc_8 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_8);
                                float y_8 = rk[8] * sc_8;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_8 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_8))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_9;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_9) : "f"(y_8));
                                rk[8] = ((kc_8 >= 0) ? _abs_9 : 0.0f);
                                int src_c_9 = rope_hi + 9;
                                int rr_9 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_9);
                                float sc_9 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_9);
                                int kc_9 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_9);
                                float y_9 = rk[9] * sc_9;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_9 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_9))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_10;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_10) : "f"(y_9));
                                rk[9] = ((kc_9 >= 0) ? _abs_10 : 0.0f);
                                int src_c_10 = rope_hi + 10;
                                int rr_10 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_10);
                                float sc_10 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_10);
                                int kc_10 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_10);
                                float y_10 = rk[10] * sc_10;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_10 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_10))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_11;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_11) : "f"(y_10));
                                rk[10] = ((kc_10 >= 0) ? _abs_11 : 0.0f);
                                int src_c_11 = rope_hi + 11;
                                int rr_11 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_11);
                                float sc_11 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_11);
                                int kc_11 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_11);
                                float y_11 = rk[11] * sc_11;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_11 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_11))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_12;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_12) : "f"(y_11));
                                rk[11] = ((kc_11 >= 0) ? _abs_12 : 0.0f);
                                int src_c_12 = rope_hi + 12;
                                int rr_12 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_12);
                                float sc_12 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_12);
                                int kc_12 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_12);
                                float y_12 = rk[12] * sc_12;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_12 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_12))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_13;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_13) : "f"(y_12));
                                rk[12] = ((kc_12 >= 0) ? _abs_13 : 0.0f);
                                int src_c_13 = rope_hi + 13;
                                int rr_13 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_13);
                                float sc_13 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_13);
                                int kc_13 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_13);
                                float y_13 = rk[13] * sc_13;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_13 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_13))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_14;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_14) : "f"(y_13));
                                rk[13] = ((kc_13 >= 0) ? _abs_14 : 0.0f);
                                int src_c_14 = rope_hi + 14;
                                int rr_14 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_14);
                                float sc_14 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_14);
                                int kc_14 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_14);
                                float y_14 = rk[14] * sc_14;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_14 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_14))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_15;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_15) : "f"(y_14));
                                rk[14] = ((kc_14 >= 0) ? _abs_15 : 0.0f);
                                int src_c_15 = rope_hi + 15;
                                int rr_15 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_15);
                                float sc_15 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_15);
                                int kc_15 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_15);
                                float y_15 = rk[15] * sc_15;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_15 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_15))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_16;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_16) : "f"(y_15));
                                rk[15] = ((kc_15 >= 0) ? _abs_16 : 0.0f);
                                float lm = 0.0f;
                                float _max_18;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_18) : "f"(rk[0]), "f"(rk[1]));
                                float _max_17;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_17) : "f"(lm), "f"(_max_18));
                                lm = _max_17;
                                float _max_20;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_20) : "f"(rk[2]), "f"(rk[3]));
                                float _max_19;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_19) : "f"(lm), "f"(_max_20));
                                lm = _max_19;
                                float _max_22;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_22) : "f"(rk[4]), "f"(rk[5]));
                                float _max_21;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_21) : "f"(lm), "f"(_max_22));
                                lm = _max_21;
                                float _max_24;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_24) : "f"(rk[6]), "f"(rk[7]));
                                float _max_23;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_23) : "f"(lm), "f"(_max_24));
                                lm = _max_23;
                                float _max_26;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_26) : "f"(rk[8]), "f"(rk[9]));
                                float _max_25;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_25) : "f"(lm), "f"(_max_26));
                                lm = _max_25;
                                float _max_28;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_28) : "f"(rk[10]), "f"(rk[11]));
                                float _max_27;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_27) : "f"(lm), "f"(_max_28));
                                lm = _max_27;
                                float _max_30;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_30) : "f"(rk[12]), "f"(rk[13]));
                                float _max_29;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_29) : "f"(lm), "f"(_max_30));
                                lm = _max_29;
                                float _max_32;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_32) : "f"(rk[14]), "f"(rk[15]));
                                float _max_31;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_31) : "f"(lm), "f"(_max_32));
                                lm = _max_31;
                                unsigned int _warp_redux_33;
                                asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_33) : "r"(__as_u32(lm)));
                                if (_warp_redux_33 >= thr_w) {
                                    int src_c_16 = rope_hi;
                                    int kc_16 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_16);
                                    unsigned int thr_c_0 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_16);
                                    unsigned int mm_0 = __as_u32(rk[0]);
                                    unsigned int _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, mm_0, 1);
                                    unsigned int _max_34 = ((mm_0) > (_shfl_xor_sync_35) ? (mm_0) : (_shfl_xor_sync_35));
                                    mm_0 = _max_34;
                                    unsigned int _shfl_xor_sync_37 = __shfl_xor_sync(0xFFFFFFFF, mm_0, 2);
                                    unsigned int _max_36 = ((mm_0) > (_shfl_xor_sync_37) ? (mm_0) : (_shfl_xor_sync_37));
                                    mm_0 = _max_36;
                                    unsigned int _shfl_xor_sync_39 = __shfl_xor_sync(0xFFFFFFFF, mm_0, 4);
                                    unsigned int _max_38 = ((mm_0) > (_shfl_xor_sync_39) ? (mm_0) : (_shfl_xor_sync_39));
                                    mm_0 = _max_38;
                                    unsigned int _shfl_xor_sync_41 = __shfl_xor_sync(0xFFFFFFFF, mm_0, 8);
                                    unsigned int _max_40 = ((mm_0) > (_shfl_xor_sync_41) ? (mm_0) : (_shfl_xor_sync_41));
                                    mm_0 = _max_40;
                                    if ((lane_0_1 & 15) == 0 && kc_16 >= 0 && mm_0 >= thr_c_0) {
                                        unsigned long long t_wide_0 = 2147483648ull;
                                        if (mm_0 < 1325400064) {
                                            t_wide_0 = (unsigned long long)(unsigned int)__uint_as_float(mm_0) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_16 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_0)) : "memory");
                                    }
                                    int src_c_17 = rope_hi + 1;
                                    int kc_17 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_17);
                                    unsigned int thr_c_1 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_17);
                                    unsigned int mm_1 = __as_u32(rk[1]);
                                    unsigned int _shfl_xor_sync_43 = __shfl_xor_sync(0xFFFFFFFF, mm_1, 1);
                                    unsigned int _max_42 = ((mm_1) > (_shfl_xor_sync_43) ? (mm_1) : (_shfl_xor_sync_43));
                                    mm_1 = _max_42;
                                    unsigned int _shfl_xor_sync_45 = __shfl_xor_sync(0xFFFFFFFF, mm_1, 2);
                                    unsigned int _max_44 = ((mm_1) > (_shfl_xor_sync_45) ? (mm_1) : (_shfl_xor_sync_45));
                                    mm_1 = _max_44;
                                    unsigned int _shfl_xor_sync_47 = __shfl_xor_sync(0xFFFFFFFF, mm_1, 4);
                                    unsigned int _max_46 = ((mm_1) > (_shfl_xor_sync_47) ? (mm_1) : (_shfl_xor_sync_47));
                                    mm_1 = _max_46;
                                    unsigned int _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, mm_1, 8);
                                    unsigned int _max_48 = ((mm_1) > (_shfl_xor_sync_49) ? (mm_1) : (_shfl_xor_sync_49));
                                    mm_1 = _max_48;
                                    if ((lane_0_1 & 15) == 0 && kc_17 >= 0 && mm_1 >= thr_c_1) {
                                        unsigned long long t_wide_1 = 2147483648ull;
                                        if (mm_1 < 1325400064) {
                                            t_wide_1 = (unsigned long long)(unsigned int)__uint_as_float(mm_1) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_17 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_1)) : "memory");
                                    }
                                    int src_c_18 = rope_hi + 2;
                                    int kc_18 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_18);
                                    unsigned int thr_c_2 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_18);
                                    unsigned int mm_2 = __as_u32(rk[2]);
                                    unsigned int _shfl_xor_sync_51 = __shfl_xor_sync(0xFFFFFFFF, mm_2, 1);
                                    unsigned int _max_50 = ((mm_2) > (_shfl_xor_sync_51) ? (mm_2) : (_shfl_xor_sync_51));
                                    mm_2 = _max_50;
                                    unsigned int _shfl_xor_sync_53 = __shfl_xor_sync(0xFFFFFFFF, mm_2, 2);
                                    unsigned int _max_52 = ((mm_2) > (_shfl_xor_sync_53) ? (mm_2) : (_shfl_xor_sync_53));
                                    mm_2 = _max_52;
                                    unsigned int _shfl_xor_sync_55 = __shfl_xor_sync(0xFFFFFFFF, mm_2, 4);
                                    unsigned int _max_54 = ((mm_2) > (_shfl_xor_sync_55) ? (mm_2) : (_shfl_xor_sync_55));
                                    mm_2 = _max_54;
                                    unsigned int _shfl_xor_sync_57 = __shfl_xor_sync(0xFFFFFFFF, mm_2, 8);
                                    unsigned int _max_56 = ((mm_2) > (_shfl_xor_sync_57) ? (mm_2) : (_shfl_xor_sync_57));
                                    mm_2 = _max_56;
                                    if ((lane_0_1 & 15) == 0 && kc_18 >= 0 && mm_2 >= thr_c_2) {
                                        unsigned long long t_wide_2 = 2147483648ull;
                                        if (mm_2 < 1325400064) {
                                            t_wide_2 = (unsigned long long)(unsigned int)__uint_as_float(mm_2) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_18 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_2)) : "memory");
                                    }
                                    int src_c_19 = rope_hi + 3;
                                    int kc_19 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_19);
                                    unsigned int thr_c_3 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_19);
                                    unsigned int mm_3 = __as_u32(rk[3]);
                                    unsigned int _shfl_xor_sync_59 = __shfl_xor_sync(0xFFFFFFFF, mm_3, 1);
                                    unsigned int _max_58 = ((mm_3) > (_shfl_xor_sync_59) ? (mm_3) : (_shfl_xor_sync_59));
                                    mm_3 = _max_58;
                                    unsigned int _shfl_xor_sync_61 = __shfl_xor_sync(0xFFFFFFFF, mm_3, 2);
                                    unsigned int _max_60 = ((mm_3) > (_shfl_xor_sync_61) ? (mm_3) : (_shfl_xor_sync_61));
                                    mm_3 = _max_60;
                                    unsigned int _shfl_xor_sync_63 = __shfl_xor_sync(0xFFFFFFFF, mm_3, 4);
                                    unsigned int _max_62 = ((mm_3) > (_shfl_xor_sync_63) ? (mm_3) : (_shfl_xor_sync_63));
                                    mm_3 = _max_62;
                                    unsigned int _shfl_xor_sync_65 = __shfl_xor_sync(0xFFFFFFFF, mm_3, 8);
                                    unsigned int _max_64 = ((mm_3) > (_shfl_xor_sync_65) ? (mm_3) : (_shfl_xor_sync_65));
                                    mm_3 = _max_64;
                                    if ((lane_0_1 & 15) == 0 && kc_19 >= 0 && mm_3 >= thr_c_3) {
                                        unsigned long long t_wide_3 = 2147483648ull;
                                        if (mm_3 < 1325400064) {
                                            t_wide_3 = (unsigned long long)(unsigned int)__uint_as_float(mm_3) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_19 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_3)) : "memory");
                                    }
                                    int src_c_20 = rope_hi + 4;
                                    int kc_20 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_20);
                                    unsigned int thr_c_4 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_20);
                                    unsigned int mm_4 = __as_u32(rk[4]);
                                    unsigned int _shfl_xor_sync_67 = __shfl_xor_sync(0xFFFFFFFF, mm_4, 1);
                                    unsigned int _max_66 = ((mm_4) > (_shfl_xor_sync_67) ? (mm_4) : (_shfl_xor_sync_67));
                                    mm_4 = _max_66;
                                    unsigned int _shfl_xor_sync_69 = __shfl_xor_sync(0xFFFFFFFF, mm_4, 2);
                                    unsigned int _max_68 = ((mm_4) > (_shfl_xor_sync_69) ? (mm_4) : (_shfl_xor_sync_69));
                                    mm_4 = _max_68;
                                    unsigned int _shfl_xor_sync_71 = __shfl_xor_sync(0xFFFFFFFF, mm_4, 4);
                                    unsigned int _max_70 = ((mm_4) > (_shfl_xor_sync_71) ? (mm_4) : (_shfl_xor_sync_71));
                                    mm_4 = _max_70;
                                    unsigned int _shfl_xor_sync_73 = __shfl_xor_sync(0xFFFFFFFF, mm_4, 8);
                                    unsigned int _max_72 = ((mm_4) > (_shfl_xor_sync_73) ? (mm_4) : (_shfl_xor_sync_73));
                                    mm_4 = _max_72;
                                    if ((lane_0_1 & 15) == 0 && kc_20 >= 0 && mm_4 >= thr_c_4) {
                                        unsigned long long t_wide_4 = 2147483648ull;
                                        if (mm_4 < 1325400064) {
                                            t_wide_4 = (unsigned long long)(unsigned int)__uint_as_float(mm_4) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_20 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_4)) : "memory");
                                    }
                                    int src_c_21 = rope_hi + 5;
                                    int kc_21 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_21);
                                    unsigned int thr_c_5 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_21);
                                    unsigned int mm_5 = __as_u32(rk[5]);
                                    unsigned int _shfl_xor_sync_75 = __shfl_xor_sync(0xFFFFFFFF, mm_5, 1);
                                    unsigned int _max_74 = ((mm_5) > (_shfl_xor_sync_75) ? (mm_5) : (_shfl_xor_sync_75));
                                    mm_5 = _max_74;
                                    unsigned int _shfl_xor_sync_77 = __shfl_xor_sync(0xFFFFFFFF, mm_5, 2);
                                    unsigned int _max_76 = ((mm_5) > (_shfl_xor_sync_77) ? (mm_5) : (_shfl_xor_sync_77));
                                    mm_5 = _max_76;
                                    unsigned int _shfl_xor_sync_79 = __shfl_xor_sync(0xFFFFFFFF, mm_5, 4);
                                    unsigned int _max_78 = ((mm_5) > (_shfl_xor_sync_79) ? (mm_5) : (_shfl_xor_sync_79));
                                    mm_5 = _max_78;
                                    unsigned int _shfl_xor_sync_81 = __shfl_xor_sync(0xFFFFFFFF, mm_5, 8);
                                    unsigned int _max_80 = ((mm_5) > (_shfl_xor_sync_81) ? (mm_5) : (_shfl_xor_sync_81));
                                    mm_5 = _max_80;
                                    if ((lane_0_1 & 15) == 0 && kc_21 >= 0 && mm_5 >= thr_c_5) {
                                        unsigned long long t_wide_5 = 2147483648ull;
                                        if (mm_5 < 1325400064) {
                                            t_wide_5 = (unsigned long long)(unsigned int)__uint_as_float(mm_5) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_21 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_5)) : "memory");
                                    }
                                    int src_c_22 = rope_hi + 6;
                                    int kc_22 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_22);
                                    unsigned int thr_c_6 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_22);
                                    unsigned int mm_6 = __as_u32(rk[6]);
                                    unsigned int _shfl_xor_sync_83 = __shfl_xor_sync(0xFFFFFFFF, mm_6, 1);
                                    unsigned int _max_82 = ((mm_6) > (_shfl_xor_sync_83) ? (mm_6) : (_shfl_xor_sync_83));
                                    mm_6 = _max_82;
                                    unsigned int _shfl_xor_sync_85 = __shfl_xor_sync(0xFFFFFFFF, mm_6, 2);
                                    unsigned int _max_84 = ((mm_6) > (_shfl_xor_sync_85) ? (mm_6) : (_shfl_xor_sync_85));
                                    mm_6 = _max_84;
                                    unsigned int _shfl_xor_sync_87 = __shfl_xor_sync(0xFFFFFFFF, mm_6, 4);
                                    unsigned int _max_86 = ((mm_6) > (_shfl_xor_sync_87) ? (mm_6) : (_shfl_xor_sync_87));
                                    mm_6 = _max_86;
                                    unsigned int _shfl_xor_sync_89 = __shfl_xor_sync(0xFFFFFFFF, mm_6, 8);
                                    unsigned int _max_88 = ((mm_6) > (_shfl_xor_sync_89) ? (mm_6) : (_shfl_xor_sync_89));
                                    mm_6 = _max_88;
                                    if ((lane_0_1 & 15) == 0 && kc_22 >= 0 && mm_6 >= thr_c_6) {
                                        unsigned long long t_wide_6 = 2147483648ull;
                                        if (mm_6 < 1325400064) {
                                            t_wide_6 = (unsigned long long)(unsigned int)__uint_as_float(mm_6) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_22 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_6)) : "memory");
                                    }
                                    int src_c_23 = rope_hi + 7;
                                    int kc_23 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_23);
                                    unsigned int thr_c_7 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_23);
                                    unsigned int mm_7 = __as_u32(rk[7]);
                                    unsigned int _shfl_xor_sync_91 = __shfl_xor_sync(0xFFFFFFFF, mm_7, 1);
                                    unsigned int _max_90 = ((mm_7) > (_shfl_xor_sync_91) ? (mm_7) : (_shfl_xor_sync_91));
                                    mm_7 = _max_90;
                                    unsigned int _shfl_xor_sync_93 = __shfl_xor_sync(0xFFFFFFFF, mm_7, 2);
                                    unsigned int _max_92 = ((mm_7) > (_shfl_xor_sync_93) ? (mm_7) : (_shfl_xor_sync_93));
                                    mm_7 = _max_92;
                                    unsigned int _shfl_xor_sync_95 = __shfl_xor_sync(0xFFFFFFFF, mm_7, 4);
                                    unsigned int _max_94 = ((mm_7) > (_shfl_xor_sync_95) ? (mm_7) : (_shfl_xor_sync_95));
                                    mm_7 = _max_94;
                                    unsigned int _shfl_xor_sync_97 = __shfl_xor_sync(0xFFFFFFFF, mm_7, 8);
                                    unsigned int _max_96 = ((mm_7) > (_shfl_xor_sync_97) ? (mm_7) : (_shfl_xor_sync_97));
                                    mm_7 = _max_96;
                                    if ((lane_0_1 & 15) == 0 && kc_23 >= 0 && mm_7 >= thr_c_7) {
                                        unsigned long long t_wide_7 = 2147483648ull;
                                        if (mm_7 < 1325400064) {
                                            t_wide_7 = (unsigned long long)(unsigned int)__uint_as_float(mm_7) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_23 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_7)) : "memory");
                                    }
                                    int src_c_24 = rope_hi + 8;
                                    int kc_24 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_24);
                                    unsigned int thr_c_8 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_24);
                                    unsigned int mm_8 = __as_u32(rk[8]);
                                    unsigned int _shfl_xor_sync_99 = __shfl_xor_sync(0xFFFFFFFF, mm_8, 1);
                                    unsigned int _max_98 = ((mm_8) > (_shfl_xor_sync_99) ? (mm_8) : (_shfl_xor_sync_99));
                                    mm_8 = _max_98;
                                    unsigned int _shfl_xor_sync_101 = __shfl_xor_sync(0xFFFFFFFF, mm_8, 2);
                                    unsigned int _max_100 = ((mm_8) > (_shfl_xor_sync_101) ? (mm_8) : (_shfl_xor_sync_101));
                                    mm_8 = _max_100;
                                    unsigned int _shfl_xor_sync_103 = __shfl_xor_sync(0xFFFFFFFF, mm_8, 4);
                                    unsigned int _max_102 = ((mm_8) > (_shfl_xor_sync_103) ? (mm_8) : (_shfl_xor_sync_103));
                                    mm_8 = _max_102;
                                    unsigned int _shfl_xor_sync_105 = __shfl_xor_sync(0xFFFFFFFF, mm_8, 8);
                                    unsigned int _max_104 = ((mm_8) > (_shfl_xor_sync_105) ? (mm_8) : (_shfl_xor_sync_105));
                                    mm_8 = _max_104;
                                    if ((lane_0_1 & 15) == 0 && kc_24 >= 0 && mm_8 >= thr_c_8) {
                                        unsigned long long t_wide_8 = 2147483648ull;
                                        if (mm_8 < 1325400064) {
                                            t_wide_8 = (unsigned long long)(unsigned int)__uint_as_float(mm_8) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_24 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_8)) : "memory");
                                    }
                                    int src_c_25 = rope_hi + 9;
                                    int kc_25 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_25);
                                    unsigned int thr_c_9 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_25);
                                    unsigned int mm_9 = __as_u32(rk[9]);
                                    unsigned int _shfl_xor_sync_107 = __shfl_xor_sync(0xFFFFFFFF, mm_9, 1);
                                    unsigned int _max_106 = ((mm_9) > (_shfl_xor_sync_107) ? (mm_9) : (_shfl_xor_sync_107));
                                    mm_9 = _max_106;
                                    unsigned int _shfl_xor_sync_109 = __shfl_xor_sync(0xFFFFFFFF, mm_9, 2);
                                    unsigned int _max_108 = ((mm_9) > (_shfl_xor_sync_109) ? (mm_9) : (_shfl_xor_sync_109));
                                    mm_9 = _max_108;
                                    unsigned int _shfl_xor_sync_111 = __shfl_xor_sync(0xFFFFFFFF, mm_9, 4);
                                    unsigned int _max_110 = ((mm_9) > (_shfl_xor_sync_111) ? (mm_9) : (_shfl_xor_sync_111));
                                    mm_9 = _max_110;
                                    unsigned int _shfl_xor_sync_113 = __shfl_xor_sync(0xFFFFFFFF, mm_9, 8);
                                    unsigned int _max_112 = ((mm_9) > (_shfl_xor_sync_113) ? (mm_9) : (_shfl_xor_sync_113));
                                    mm_9 = _max_112;
                                    if ((lane_0_1 & 15) == 0 && kc_25 >= 0 && mm_9 >= thr_c_9) {
                                        unsigned long long t_wide_9 = 2147483648ull;
                                        if (mm_9 < 1325400064) {
                                            t_wide_9 = (unsigned long long)(unsigned int)__uint_as_float(mm_9) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_25 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_9)) : "memory");
                                    }
                                    int src_c_26 = rope_hi + 10;
                                    int kc_26 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_26);
                                    unsigned int thr_c_10 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_26);
                                    unsigned int mm_10 = __as_u32(rk[10]);
                                    unsigned int _shfl_xor_sync_115 = __shfl_xor_sync(0xFFFFFFFF, mm_10, 1);
                                    unsigned int _max_114 = ((mm_10) > (_shfl_xor_sync_115) ? (mm_10) : (_shfl_xor_sync_115));
                                    mm_10 = _max_114;
                                    unsigned int _shfl_xor_sync_117 = __shfl_xor_sync(0xFFFFFFFF, mm_10, 2);
                                    unsigned int _max_116 = ((mm_10) > (_shfl_xor_sync_117) ? (mm_10) : (_shfl_xor_sync_117));
                                    mm_10 = _max_116;
                                    unsigned int _shfl_xor_sync_119 = __shfl_xor_sync(0xFFFFFFFF, mm_10, 4);
                                    unsigned int _max_118 = ((mm_10) > (_shfl_xor_sync_119) ? (mm_10) : (_shfl_xor_sync_119));
                                    mm_10 = _max_118;
                                    unsigned int _shfl_xor_sync_121 = __shfl_xor_sync(0xFFFFFFFF, mm_10, 8);
                                    unsigned int _max_120 = ((mm_10) > (_shfl_xor_sync_121) ? (mm_10) : (_shfl_xor_sync_121));
                                    mm_10 = _max_120;
                                    if ((lane_0_1 & 15) == 0 && kc_26 >= 0 && mm_10 >= thr_c_10) {
                                        unsigned long long t_wide_10 = 2147483648ull;
                                        if (mm_10 < 1325400064) {
                                            t_wide_10 = (unsigned long long)(unsigned int)__uint_as_float(mm_10) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_26 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_10)) : "memory");
                                    }
                                    int src_c_27 = rope_hi + 11;
                                    int kc_27 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_27);
                                    unsigned int thr_c_11 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_27);
                                    unsigned int mm_11 = __as_u32(rk[11]);
                                    unsigned int _shfl_xor_sync_123 = __shfl_xor_sync(0xFFFFFFFF, mm_11, 1);
                                    unsigned int _max_122 = ((mm_11) > (_shfl_xor_sync_123) ? (mm_11) : (_shfl_xor_sync_123));
                                    mm_11 = _max_122;
                                    unsigned int _shfl_xor_sync_125 = __shfl_xor_sync(0xFFFFFFFF, mm_11, 2);
                                    unsigned int _max_124 = ((mm_11) > (_shfl_xor_sync_125) ? (mm_11) : (_shfl_xor_sync_125));
                                    mm_11 = _max_124;
                                    unsigned int _shfl_xor_sync_127 = __shfl_xor_sync(0xFFFFFFFF, mm_11, 4);
                                    unsigned int _max_126 = ((mm_11) > (_shfl_xor_sync_127) ? (mm_11) : (_shfl_xor_sync_127));
                                    mm_11 = _max_126;
                                    unsigned int _shfl_xor_sync_129 = __shfl_xor_sync(0xFFFFFFFF, mm_11, 8);
                                    unsigned int _max_128 = ((mm_11) > (_shfl_xor_sync_129) ? (mm_11) : (_shfl_xor_sync_129));
                                    mm_11 = _max_128;
                                    if ((lane_0_1 & 15) == 0 && kc_27 >= 0 && mm_11 >= thr_c_11) {
                                        unsigned long long t_wide_11 = 2147483648ull;
                                        if (mm_11 < 1325400064) {
                                            t_wide_11 = (unsigned long long)(unsigned int)__uint_as_float(mm_11) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_27 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_11)) : "memory");
                                    }
                                    int src_c_28 = rope_hi + 12;
                                    int kc_28 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_28);
                                    unsigned int thr_c_12 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_28);
                                    unsigned int mm_12 = __as_u32(rk[12]);
                                    unsigned int _shfl_xor_sync_131 = __shfl_xor_sync(0xFFFFFFFF, mm_12, 1);
                                    unsigned int _max_130 = ((mm_12) > (_shfl_xor_sync_131) ? (mm_12) : (_shfl_xor_sync_131));
                                    mm_12 = _max_130;
                                    unsigned int _shfl_xor_sync_133 = __shfl_xor_sync(0xFFFFFFFF, mm_12, 2);
                                    unsigned int _max_132 = ((mm_12) > (_shfl_xor_sync_133) ? (mm_12) : (_shfl_xor_sync_133));
                                    mm_12 = _max_132;
                                    unsigned int _shfl_xor_sync_135 = __shfl_xor_sync(0xFFFFFFFF, mm_12, 4);
                                    unsigned int _max_134 = ((mm_12) > (_shfl_xor_sync_135) ? (mm_12) : (_shfl_xor_sync_135));
                                    mm_12 = _max_134;
                                    unsigned int _shfl_xor_sync_137 = __shfl_xor_sync(0xFFFFFFFF, mm_12, 8);
                                    unsigned int _max_136 = ((mm_12) > (_shfl_xor_sync_137) ? (mm_12) : (_shfl_xor_sync_137));
                                    mm_12 = _max_136;
                                    if ((lane_0_1 & 15) == 0 && kc_28 >= 0 && mm_12 >= thr_c_12) {
                                        unsigned long long t_wide_12 = 2147483648ull;
                                        if (mm_12 < 1325400064) {
                                            t_wide_12 = (unsigned long long)(unsigned int)__uint_as_float(mm_12) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_28 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_12)) : "memory");
                                    }
                                    int src_c_29 = rope_hi + 13;
                                    int kc_29 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_29);
                                    unsigned int thr_c_13 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_29);
                                    unsigned int mm_13 = __as_u32(rk[13]);
                                    unsigned int _shfl_xor_sync_139 = __shfl_xor_sync(0xFFFFFFFF, mm_13, 1);
                                    unsigned int _max_138 = ((mm_13) > (_shfl_xor_sync_139) ? (mm_13) : (_shfl_xor_sync_139));
                                    mm_13 = _max_138;
                                    unsigned int _shfl_xor_sync_141 = __shfl_xor_sync(0xFFFFFFFF, mm_13, 2);
                                    unsigned int _max_140 = ((mm_13) > (_shfl_xor_sync_141) ? (mm_13) : (_shfl_xor_sync_141));
                                    mm_13 = _max_140;
                                    unsigned int _shfl_xor_sync_143 = __shfl_xor_sync(0xFFFFFFFF, mm_13, 4);
                                    unsigned int _max_142 = ((mm_13) > (_shfl_xor_sync_143) ? (mm_13) : (_shfl_xor_sync_143));
                                    mm_13 = _max_142;
                                    unsigned int _shfl_xor_sync_145 = __shfl_xor_sync(0xFFFFFFFF, mm_13, 8);
                                    unsigned int _max_144 = ((mm_13) > (_shfl_xor_sync_145) ? (mm_13) : (_shfl_xor_sync_145));
                                    mm_13 = _max_144;
                                    if ((lane_0_1 & 15) == 0 && kc_29 >= 0 && mm_13 >= thr_c_13) {
                                        unsigned long long t_wide_13 = 2147483648ull;
                                        if (mm_13 < 1325400064) {
                                            t_wide_13 = (unsigned long long)(unsigned int)__uint_as_float(mm_13) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_29 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_13)) : "memory");
                                    }
                                    int src_c_30 = rope_hi + 14;
                                    int kc_30 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_30);
                                    unsigned int thr_c_14 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_30);
                                    unsigned int mm_14 = __as_u32(rk[14]);
                                    unsigned int _shfl_xor_sync_147 = __shfl_xor_sync(0xFFFFFFFF, mm_14, 1);
                                    unsigned int _max_146 = ((mm_14) > (_shfl_xor_sync_147) ? (mm_14) : (_shfl_xor_sync_147));
                                    mm_14 = _max_146;
                                    unsigned int _shfl_xor_sync_149 = __shfl_xor_sync(0xFFFFFFFF, mm_14, 2);
                                    unsigned int _max_148 = ((mm_14) > (_shfl_xor_sync_149) ? (mm_14) : (_shfl_xor_sync_149));
                                    mm_14 = _max_148;
                                    unsigned int _shfl_xor_sync_151 = __shfl_xor_sync(0xFFFFFFFF, mm_14, 4);
                                    unsigned int _max_150 = ((mm_14) > (_shfl_xor_sync_151) ? (mm_14) : (_shfl_xor_sync_151));
                                    mm_14 = _max_150;
                                    unsigned int _shfl_xor_sync_153 = __shfl_xor_sync(0xFFFFFFFF, mm_14, 8);
                                    unsigned int _max_152 = ((mm_14) > (_shfl_xor_sync_153) ? (mm_14) : (_shfl_xor_sync_153));
                                    mm_14 = _max_152;
                                    if ((lane_0_1 & 15) == 0 && kc_30 >= 0 && mm_14 >= thr_c_14) {
                                        unsigned long long t_wide_14 = 2147483648ull;
                                        if (mm_14 < 1325400064) {
                                            t_wide_14 = (unsigned long long)(unsigned int)__uint_as_float(mm_14) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_30 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_14)) : "memory");
                                    }
                                    int src_c_31 = rope_hi + 15;
                                    int kc_31 = __shfl_sync(0xFFFFFFFF, key_l_0, src_c_31);
                                    unsigned int thr_c_15 = __shfl_sync(0xFFFFFFFF, thr_l, src_c_31);
                                    unsigned int mm_15 = __as_u32(rk[15]);
                                    unsigned int _shfl_xor_sync_155 = __shfl_xor_sync(0xFFFFFFFF, mm_15, 1);
                                    unsigned int _max_154 = ((mm_15) > (_shfl_xor_sync_155) ? (mm_15) : (_shfl_xor_sync_155));
                                    mm_15 = _max_154;
                                    unsigned int _shfl_xor_sync_157 = __shfl_xor_sync(0xFFFFFFFF, mm_15, 2);
                                    unsigned int _max_156 = ((mm_15) > (_shfl_xor_sync_157) ? (mm_15) : (_shfl_xor_sync_157));
                                    mm_15 = _max_156;
                                    unsigned int _shfl_xor_sync_159 = __shfl_xor_sync(0xFFFFFFFF, mm_15, 4);
                                    unsigned int _max_158 = ((mm_15) > (_shfl_xor_sync_159) ? (mm_15) : (_shfl_xor_sync_159));
                                    mm_15 = _max_158;
                                    unsigned int _shfl_xor_sync_161 = __shfl_xor_sync(0xFFFFFFFF, mm_15, 8);
                                    unsigned int _max_160 = ((mm_15) > (_shfl_xor_sync_161) ? (mm_15) : (_shfl_xor_sync_161));
                                    mm_15 = _max_160;
                                    if ((lane_0_1 & 15) == 0 && kc_31 >= 0 && mm_15 >= thr_c_15) {
                                        unsigned long long t_wide_15 = 2147483648ull;
                                        if (mm_15 < 1325400064) {
                                            t_wide_15 = (unsigned long long)(unsigned int)__uint_as_float(mm_15) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_31 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_15)) : "memory");
                                    }
                                }
                            }
                        }
                    }
                    int i_3 = 2 * p + 1;
                    if (i_3 < blocks_1) {
                        int _stage_idx_full_2 = (int)((unsigned int)(2 * p + 1) % 4);
                        int _parity_idx_full_2 = (int)((unsigned int)(2 * p + 1) / 4 % 2);
                        mbarrier_wait_hint(idx_full_addr + (_stage_idx_full_2) * 8, _parity_idx_full_2, 10000000);
                        int key_l_1 = tile_idx[(2 * p + 1) % 4 * 64 + wg * 32 + lane_0_1];
                        mbarrier_arrive(idx_free_addr + ((int)((unsigned int)(2 * p + 1) % 4)) * 8);
                        if ((item_2 & 1) == 1) {
                            int er_l_1 = 0;
                            int et_l_1 = 0;
                            if (key_l_1 >= 0) {
                                er_l_1 = e_rope[(long long)key_l_1];
                                et_l_1 = e_lat[(long long)key_l_1] >> 16;
                            }
                            float s_rope_l_1 = 0.0f;
                            unsigned int thr_l_1 = 4294967295u;
                            int roff_r_1 = 0;
                            if (key_l_1 >= 0) {
                                s_rope_l_1 = __uint_as_float((unsigned int)(127 - er_l_1) << 23);
                                thr_l_1 = (unsigned int)(127 + et_l_1) << 23;
                                roff_r_1 = key_l_1 * dkr_stride + dkr_col0;
                            }
                            unsigned int vmask_1 = __ballot_sync(0xFFFFFFFF, key_l_1 >= 0);
                            unsigned int thr_w_1;
                            asm volatile("redux.sync.min.u32 %0, %1, 0xFFFFFFFF;" : "=r"(thr_w_1) : "r"(thr_l_1));
                            int _find_first_set_162 = __ffs((int)vmask_1);
                            int first_1 = _find_first_set_162 - 1 & 31;
                            int roff_rv_1 = __shfl_sync(0xFFFFFFFF, roff_r_1, first_1);
                            if (key_l_1 < 0) {
                                roff_r_1 = roff_rv_1;
                            }
                            int _stage_dkr_full_1 = (int)((unsigned int)p % 2);
                            int _parity_dkr_full_1 = (int)((unsigned int)p / 2 % 2);
                            mbarrier_wait_hint(dkr_full_addr + (_stage_dkr_full_1) * 8, _parity_dkr_full_1, 10000000);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            alignas(8) float rk_1[16];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x32bx2.x16.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16], 16;"
                                : "=r"(*reinterpret_cast<uint32_t*>(&rk_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&rk_1[15]))
                                : "r"(tmem_tmem + lane_base_1 + (256 + 64 * (p % 2)) + wg * 32));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            mbarrier_arrive(dkr_drained_addr + ((int)((unsigned int)p % 2)) * 8);
                            if (vmask_1 != 0) {
                                int src_c_32 = rope_hi;
                                int rr_16 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_32);
                                float sc_16 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_32);
                                int kc_32 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_32);
                                float y_16 = rk_1[0] * sc_16;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_16 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_16))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_163;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_163) : "f"(y_16));
                                rk_1[0] = ((kc_32 >= 0) ? _abs_163 : 0.0f);
                                int src_c_33 = rope_hi + 1;
                                int rr_17 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_33);
                                float sc_17 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_33);
                                int kc_33 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_33);
                                float y_17 = rk_1[1] * sc_17;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_17 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_17))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_164;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_164) : "f"(y_17));
                                rk_1[1] = ((kc_33 >= 0) ? _abs_164 : 0.0f);
                                int src_c_34 = rope_hi + 2;
                                int rr_18 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_34);
                                float sc_18 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_34);
                                int kc_34 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_34);
                                float y_18 = rk_1[2] * sc_18;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_18 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_18))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_165;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_165) : "f"(y_18));
                                rk_1[2] = ((kc_34 >= 0) ? _abs_165 : 0.0f);
                                int src_c_35 = rope_hi + 3;
                                int rr_19 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_35);
                                float sc_19 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_35);
                                int kc_35 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_35);
                                float y_19 = rk_1[3] * sc_19;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_19 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_19))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_166;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_166) : "f"(y_19));
                                rk_1[3] = ((kc_35 >= 0) ? _abs_166 : 0.0f);
                                int src_c_36 = rope_hi + 4;
                                int rr_20 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_36);
                                float sc_20 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_36);
                                int kc_36 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_36);
                                float y_20 = rk_1[4] * sc_20;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_20 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_20))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_167;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_167) : "f"(y_20));
                                rk_1[4] = ((kc_36 >= 0) ? _abs_167 : 0.0f);
                                int src_c_37 = rope_hi + 5;
                                int rr_21 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_37);
                                float sc_21 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_37);
                                int kc_37 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_37);
                                float y_21 = rk_1[5] * sc_21;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_21 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_21))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_168;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_168) : "f"(y_21));
                                rk_1[5] = ((kc_37 >= 0) ? _abs_168 : 0.0f);
                                int src_c_38 = rope_hi + 6;
                                int rr_22 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_38);
                                float sc_22 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_38);
                                int kc_38 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_38);
                                float y_22 = rk_1[6] * sc_22;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_22 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_22))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_169;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_169) : "f"(y_22));
                                rk_1[6] = ((kc_38 >= 0) ? _abs_169 : 0.0f);
                                int src_c_39 = rope_hi + 7;
                                int rr_23 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_39);
                                float sc_23 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_39);
                                int kc_39 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_39);
                                float y_23 = rk_1[7] * sc_23;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_23 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_23))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_170;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_170) : "f"(y_23));
                                rk_1[7] = ((kc_39 >= 0) ? _abs_170 : 0.0f);
                                int src_c_40 = rope_hi + 8;
                                int rr_24 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_40);
                                float sc_24 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_40);
                                int kc_40 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_40);
                                float y_24 = rk_1[8] * sc_24;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_24 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_24))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_171;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_171) : "f"(y_24));
                                rk_1[8] = ((kc_40 >= 0) ? _abs_171 : 0.0f);
                                int src_c_41 = rope_hi + 9;
                                int rr_25 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_41);
                                float sc_25 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_41);
                                int kc_41 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_41);
                                float y_25 = rk_1[9] * sc_25;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_25 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_25))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_172;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_172) : "f"(y_25));
                                rk_1[9] = ((kc_41 >= 0) ? _abs_172 : 0.0f);
                                int src_c_42 = rope_hi + 10;
                                int rr_26 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_42);
                                float sc_26 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_42);
                                int kc_42 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_42);
                                float y_26 = rk_1[10] * sc_26;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_26 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_26))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_173;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_173) : "f"(y_26));
                                rk_1[10] = ((kc_42 >= 0) ? _abs_173 : 0.0f);
                                int src_c_43 = rope_hi + 11;
                                int rr_27 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_43);
                                float sc_27 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_43);
                                int kc_43 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_43);
                                float y_27 = rk_1[11] * sc_27;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_27 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_27))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_174;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_174) : "f"(y_27));
                                rk_1[11] = ((kc_43 >= 0) ? _abs_174 : 0.0f);
                                int src_c_44 = rope_hi + 12;
                                int rr_28 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_44);
                                float sc_28 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_44);
                                int kc_44 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_44);
                                float y_28 = rk_1[12] * sc_28;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_28 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_28))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_175;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_175) : "f"(y_28));
                                rk_1[12] = ((kc_44 >= 0) ? _abs_175 : 0.0f);
                                int src_c_45 = rope_hi + 13;
                                int rr_29 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_45);
                                float sc_29 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_45);
                                int kc_45 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_45);
                                float y_29 = rk_1[13] * sc_29;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_29 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_29))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_176;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_176) : "f"(y_29));
                                rk_1[13] = ((kc_45 >= 0) ? _abs_176 : 0.0f);
                                int src_c_46 = rope_hi + 14;
                                int rr_30 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_46);
                                float sc_30 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_46);
                                int kc_46 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_46);
                                float y_30 = rk_1[14] * sc_30;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_30 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_30))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_177;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_177) : "f"(y_30));
                                rk_1[14] = ((kc_46 >= 0) ? _abs_177 : 0.0f);
                                int src_c_47 = rope_hi + 15;
                                int rr_31 = __shfl_sync(0xFFFFFFFF, roff_r_1, src_c_47);
                                float sc_31 = __shfl_sync(0xFFFFFFFF, s_rope_l_1, src_c_47);
                                int kc_47 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_47);
                                float y_31 = rk_1[15] * sc_31;
                                asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_31 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_31))), "l"(0x14F0000000000000ULL) : "memory");
                                float _abs_178;
                                asm("abs.f32 %0, %1;" : "=f"(_abs_178) : "f"(y_31));
                                rk_1[15] = ((kc_47 >= 0) ? _abs_178 : 0.0f);
                                float lm_1 = 0.0f;
                                float _max_180;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_180) : "f"(rk_1[0]), "f"(rk_1[1]));
                                float _max_179;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_179) : "f"(lm_1), "f"(_max_180));
                                lm_1 = _max_179;
                                float _max_182;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_182) : "f"(rk_1[2]), "f"(rk_1[3]));
                                float _max_181;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_181) : "f"(lm_1), "f"(_max_182));
                                lm_1 = _max_181;
                                float _max_184;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_184) : "f"(rk_1[4]), "f"(rk_1[5]));
                                float _max_183;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_183) : "f"(lm_1), "f"(_max_184));
                                lm_1 = _max_183;
                                float _max_186;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_186) : "f"(rk_1[6]), "f"(rk_1[7]));
                                float _max_185;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_185) : "f"(lm_1), "f"(_max_186));
                                lm_1 = _max_185;
                                float _max_188;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_188) : "f"(rk_1[8]), "f"(rk_1[9]));
                                float _max_187;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_187) : "f"(lm_1), "f"(_max_188));
                                lm_1 = _max_187;
                                float _max_190;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_190) : "f"(rk_1[10]), "f"(rk_1[11]));
                                float _max_189;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_189) : "f"(lm_1), "f"(_max_190));
                                lm_1 = _max_189;
                                float _max_192;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_192) : "f"(rk_1[12]), "f"(rk_1[13]));
                                float _max_191;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_191) : "f"(lm_1), "f"(_max_192));
                                lm_1 = _max_191;
                                float _max_194;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_194) : "f"(rk_1[14]), "f"(rk_1[15]));
                                float _max_193;
                                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_193) : "f"(lm_1), "f"(_max_194));
                                lm_1 = _max_193;
                                unsigned int _warp_redux_195;
                                asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_195) : "r"(__as_u32(lm_1)));
                                if (_warp_redux_195 >= thr_w_1) {
                                    int src_c_48 = rope_hi;
                                    int kc_48 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_48);
                                    unsigned int thr_c_16 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_48);
                                    unsigned int mm_16 = __as_u32(rk_1[0]);
                                    unsigned int _shfl_xor_sync_197 = __shfl_xor_sync(0xFFFFFFFF, mm_16, 1);
                                    unsigned int _max_196 = ((mm_16) > (_shfl_xor_sync_197) ? (mm_16) : (_shfl_xor_sync_197));
                                    mm_16 = _max_196;
                                    unsigned int _shfl_xor_sync_199 = __shfl_xor_sync(0xFFFFFFFF, mm_16, 2);
                                    unsigned int _max_198 = ((mm_16) > (_shfl_xor_sync_199) ? (mm_16) : (_shfl_xor_sync_199));
                                    mm_16 = _max_198;
                                    unsigned int _shfl_xor_sync_201 = __shfl_xor_sync(0xFFFFFFFF, mm_16, 4);
                                    unsigned int _max_200 = ((mm_16) > (_shfl_xor_sync_201) ? (mm_16) : (_shfl_xor_sync_201));
                                    mm_16 = _max_200;
                                    unsigned int _shfl_xor_sync_203 = __shfl_xor_sync(0xFFFFFFFF, mm_16, 8);
                                    unsigned int _max_202 = ((mm_16) > (_shfl_xor_sync_203) ? (mm_16) : (_shfl_xor_sync_203));
                                    mm_16 = _max_202;
                                    if ((lane_0_1 & 15) == 0 && kc_48 >= 0 && mm_16 >= thr_c_16) {
                                        unsigned long long t_wide_16 = 2147483648ull;
                                        if (mm_16 < 1325400064) {
                                            t_wide_16 = (unsigned long long)(unsigned int)__uint_as_float(mm_16) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_48 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_16)) : "memory");
                                    }
                                    int src_c_49 = rope_hi + 1;
                                    int kc_49 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_49);
                                    unsigned int thr_c_17 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_49);
                                    unsigned int mm_17 = __as_u32(rk_1[1]);
                                    unsigned int _shfl_xor_sync_205 = __shfl_xor_sync(0xFFFFFFFF, mm_17, 1);
                                    unsigned int _max_204 = ((mm_17) > (_shfl_xor_sync_205) ? (mm_17) : (_shfl_xor_sync_205));
                                    mm_17 = _max_204;
                                    unsigned int _shfl_xor_sync_207 = __shfl_xor_sync(0xFFFFFFFF, mm_17, 2);
                                    unsigned int _max_206 = ((mm_17) > (_shfl_xor_sync_207) ? (mm_17) : (_shfl_xor_sync_207));
                                    mm_17 = _max_206;
                                    unsigned int _shfl_xor_sync_209 = __shfl_xor_sync(0xFFFFFFFF, mm_17, 4);
                                    unsigned int _max_208 = ((mm_17) > (_shfl_xor_sync_209) ? (mm_17) : (_shfl_xor_sync_209));
                                    mm_17 = _max_208;
                                    unsigned int _shfl_xor_sync_211 = __shfl_xor_sync(0xFFFFFFFF, mm_17, 8);
                                    unsigned int _max_210 = ((mm_17) > (_shfl_xor_sync_211) ? (mm_17) : (_shfl_xor_sync_211));
                                    mm_17 = _max_210;
                                    if ((lane_0_1 & 15) == 0 && kc_49 >= 0 && mm_17 >= thr_c_17) {
                                        unsigned long long t_wide_17 = 2147483648ull;
                                        if (mm_17 < 1325400064) {
                                            t_wide_17 = (unsigned long long)(unsigned int)__uint_as_float(mm_17) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_49 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_17)) : "memory");
                                    }
                                    int src_c_50 = rope_hi + 2;
                                    int kc_50 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_50);
                                    unsigned int thr_c_18 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_50);
                                    unsigned int mm_18 = __as_u32(rk_1[2]);
                                    unsigned int _shfl_xor_sync_213 = __shfl_xor_sync(0xFFFFFFFF, mm_18, 1);
                                    unsigned int _max_212 = ((mm_18) > (_shfl_xor_sync_213) ? (mm_18) : (_shfl_xor_sync_213));
                                    mm_18 = _max_212;
                                    unsigned int _shfl_xor_sync_215 = __shfl_xor_sync(0xFFFFFFFF, mm_18, 2);
                                    unsigned int _max_214 = ((mm_18) > (_shfl_xor_sync_215) ? (mm_18) : (_shfl_xor_sync_215));
                                    mm_18 = _max_214;
                                    unsigned int _shfl_xor_sync_217 = __shfl_xor_sync(0xFFFFFFFF, mm_18, 4);
                                    unsigned int _max_216 = ((mm_18) > (_shfl_xor_sync_217) ? (mm_18) : (_shfl_xor_sync_217));
                                    mm_18 = _max_216;
                                    unsigned int _shfl_xor_sync_219 = __shfl_xor_sync(0xFFFFFFFF, mm_18, 8);
                                    unsigned int _max_218 = ((mm_18) > (_shfl_xor_sync_219) ? (mm_18) : (_shfl_xor_sync_219));
                                    mm_18 = _max_218;
                                    if ((lane_0_1 & 15) == 0 && kc_50 >= 0 && mm_18 >= thr_c_18) {
                                        unsigned long long t_wide_18 = 2147483648ull;
                                        if (mm_18 < 1325400064) {
                                            t_wide_18 = (unsigned long long)(unsigned int)__uint_as_float(mm_18) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_50 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_18)) : "memory");
                                    }
                                    int src_c_51 = rope_hi + 3;
                                    int kc_51 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_51);
                                    unsigned int thr_c_19 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_51);
                                    unsigned int mm_19 = __as_u32(rk_1[3]);
                                    unsigned int _shfl_xor_sync_221 = __shfl_xor_sync(0xFFFFFFFF, mm_19, 1);
                                    unsigned int _max_220 = ((mm_19) > (_shfl_xor_sync_221) ? (mm_19) : (_shfl_xor_sync_221));
                                    mm_19 = _max_220;
                                    unsigned int _shfl_xor_sync_223 = __shfl_xor_sync(0xFFFFFFFF, mm_19, 2);
                                    unsigned int _max_222 = ((mm_19) > (_shfl_xor_sync_223) ? (mm_19) : (_shfl_xor_sync_223));
                                    mm_19 = _max_222;
                                    unsigned int _shfl_xor_sync_225 = __shfl_xor_sync(0xFFFFFFFF, mm_19, 4);
                                    unsigned int _max_224 = ((mm_19) > (_shfl_xor_sync_225) ? (mm_19) : (_shfl_xor_sync_225));
                                    mm_19 = _max_224;
                                    unsigned int _shfl_xor_sync_227 = __shfl_xor_sync(0xFFFFFFFF, mm_19, 8);
                                    unsigned int _max_226 = ((mm_19) > (_shfl_xor_sync_227) ? (mm_19) : (_shfl_xor_sync_227));
                                    mm_19 = _max_226;
                                    if ((lane_0_1 & 15) == 0 && kc_51 >= 0 && mm_19 >= thr_c_19) {
                                        unsigned long long t_wide_19 = 2147483648ull;
                                        if (mm_19 < 1325400064) {
                                            t_wide_19 = (unsigned long long)(unsigned int)__uint_as_float(mm_19) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_51 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_19)) : "memory");
                                    }
                                    int src_c_52 = rope_hi + 4;
                                    int kc_52 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_52);
                                    unsigned int thr_c_20 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_52);
                                    unsigned int mm_20 = __as_u32(rk_1[4]);
                                    unsigned int _shfl_xor_sync_229 = __shfl_xor_sync(0xFFFFFFFF, mm_20, 1);
                                    unsigned int _max_228 = ((mm_20) > (_shfl_xor_sync_229) ? (mm_20) : (_shfl_xor_sync_229));
                                    mm_20 = _max_228;
                                    unsigned int _shfl_xor_sync_231 = __shfl_xor_sync(0xFFFFFFFF, mm_20, 2);
                                    unsigned int _max_230 = ((mm_20) > (_shfl_xor_sync_231) ? (mm_20) : (_shfl_xor_sync_231));
                                    mm_20 = _max_230;
                                    unsigned int _shfl_xor_sync_233 = __shfl_xor_sync(0xFFFFFFFF, mm_20, 4);
                                    unsigned int _max_232 = ((mm_20) > (_shfl_xor_sync_233) ? (mm_20) : (_shfl_xor_sync_233));
                                    mm_20 = _max_232;
                                    unsigned int _shfl_xor_sync_235 = __shfl_xor_sync(0xFFFFFFFF, mm_20, 8);
                                    unsigned int _max_234 = ((mm_20) > (_shfl_xor_sync_235) ? (mm_20) : (_shfl_xor_sync_235));
                                    mm_20 = _max_234;
                                    if ((lane_0_1 & 15) == 0 && kc_52 >= 0 && mm_20 >= thr_c_20) {
                                        unsigned long long t_wide_20 = 2147483648ull;
                                        if (mm_20 < 1325400064) {
                                            t_wide_20 = (unsigned long long)(unsigned int)__uint_as_float(mm_20) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_52 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_20)) : "memory");
                                    }
                                    int src_c_53 = rope_hi + 5;
                                    int kc_53 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_53);
                                    unsigned int thr_c_21 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_53);
                                    unsigned int mm_21 = __as_u32(rk_1[5]);
                                    unsigned int _shfl_xor_sync_237 = __shfl_xor_sync(0xFFFFFFFF, mm_21, 1);
                                    unsigned int _max_236 = ((mm_21) > (_shfl_xor_sync_237) ? (mm_21) : (_shfl_xor_sync_237));
                                    mm_21 = _max_236;
                                    unsigned int _shfl_xor_sync_239 = __shfl_xor_sync(0xFFFFFFFF, mm_21, 2);
                                    unsigned int _max_238 = ((mm_21) > (_shfl_xor_sync_239) ? (mm_21) : (_shfl_xor_sync_239));
                                    mm_21 = _max_238;
                                    unsigned int _shfl_xor_sync_241 = __shfl_xor_sync(0xFFFFFFFF, mm_21, 4);
                                    unsigned int _max_240 = ((mm_21) > (_shfl_xor_sync_241) ? (mm_21) : (_shfl_xor_sync_241));
                                    mm_21 = _max_240;
                                    unsigned int _shfl_xor_sync_243 = __shfl_xor_sync(0xFFFFFFFF, mm_21, 8);
                                    unsigned int _max_242 = ((mm_21) > (_shfl_xor_sync_243) ? (mm_21) : (_shfl_xor_sync_243));
                                    mm_21 = _max_242;
                                    if ((lane_0_1 & 15) == 0 && kc_53 >= 0 && mm_21 >= thr_c_21) {
                                        unsigned long long t_wide_21 = 2147483648ull;
                                        if (mm_21 < 1325400064) {
                                            t_wide_21 = (unsigned long long)(unsigned int)__uint_as_float(mm_21) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_53 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_21)) : "memory");
                                    }
                                    int src_c_54 = rope_hi + 6;
                                    int kc_54 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_54);
                                    unsigned int thr_c_22 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_54);
                                    unsigned int mm_22 = __as_u32(rk_1[6]);
                                    unsigned int _shfl_xor_sync_245 = __shfl_xor_sync(0xFFFFFFFF, mm_22, 1);
                                    unsigned int _max_244 = ((mm_22) > (_shfl_xor_sync_245) ? (mm_22) : (_shfl_xor_sync_245));
                                    mm_22 = _max_244;
                                    unsigned int _shfl_xor_sync_247 = __shfl_xor_sync(0xFFFFFFFF, mm_22, 2);
                                    unsigned int _max_246 = ((mm_22) > (_shfl_xor_sync_247) ? (mm_22) : (_shfl_xor_sync_247));
                                    mm_22 = _max_246;
                                    unsigned int _shfl_xor_sync_249 = __shfl_xor_sync(0xFFFFFFFF, mm_22, 4);
                                    unsigned int _max_248 = ((mm_22) > (_shfl_xor_sync_249) ? (mm_22) : (_shfl_xor_sync_249));
                                    mm_22 = _max_248;
                                    unsigned int _shfl_xor_sync_251 = __shfl_xor_sync(0xFFFFFFFF, mm_22, 8);
                                    unsigned int _max_250 = ((mm_22) > (_shfl_xor_sync_251) ? (mm_22) : (_shfl_xor_sync_251));
                                    mm_22 = _max_250;
                                    if ((lane_0_1 & 15) == 0 && kc_54 >= 0 && mm_22 >= thr_c_22) {
                                        unsigned long long t_wide_22 = 2147483648ull;
                                        if (mm_22 < 1325400064) {
                                            t_wide_22 = (unsigned long long)(unsigned int)__uint_as_float(mm_22) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_54 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_22)) : "memory");
                                    }
                                    int src_c_55 = rope_hi + 7;
                                    int kc_55 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_55);
                                    unsigned int thr_c_23 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_55);
                                    unsigned int mm_23 = __as_u32(rk_1[7]);
                                    unsigned int _shfl_xor_sync_253 = __shfl_xor_sync(0xFFFFFFFF, mm_23, 1);
                                    unsigned int _max_252 = ((mm_23) > (_shfl_xor_sync_253) ? (mm_23) : (_shfl_xor_sync_253));
                                    mm_23 = _max_252;
                                    unsigned int _shfl_xor_sync_255 = __shfl_xor_sync(0xFFFFFFFF, mm_23, 2);
                                    unsigned int _max_254 = ((mm_23) > (_shfl_xor_sync_255) ? (mm_23) : (_shfl_xor_sync_255));
                                    mm_23 = _max_254;
                                    unsigned int _shfl_xor_sync_257 = __shfl_xor_sync(0xFFFFFFFF, mm_23, 4);
                                    unsigned int _max_256 = ((mm_23) > (_shfl_xor_sync_257) ? (mm_23) : (_shfl_xor_sync_257));
                                    mm_23 = _max_256;
                                    unsigned int _shfl_xor_sync_259 = __shfl_xor_sync(0xFFFFFFFF, mm_23, 8);
                                    unsigned int _max_258 = ((mm_23) > (_shfl_xor_sync_259) ? (mm_23) : (_shfl_xor_sync_259));
                                    mm_23 = _max_258;
                                    if ((lane_0_1 & 15) == 0 && kc_55 >= 0 && mm_23 >= thr_c_23) {
                                        unsigned long long t_wide_23 = 2147483648ull;
                                        if (mm_23 < 1325400064) {
                                            t_wide_23 = (unsigned long long)(unsigned int)__uint_as_float(mm_23) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_55 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_23)) : "memory");
                                    }
                                    int src_c_56 = rope_hi + 8;
                                    int kc_56 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_56);
                                    unsigned int thr_c_24 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_56);
                                    unsigned int mm_24 = __as_u32(rk_1[8]);
                                    unsigned int _shfl_xor_sync_261 = __shfl_xor_sync(0xFFFFFFFF, mm_24, 1);
                                    unsigned int _max_260 = ((mm_24) > (_shfl_xor_sync_261) ? (mm_24) : (_shfl_xor_sync_261));
                                    mm_24 = _max_260;
                                    unsigned int _shfl_xor_sync_263 = __shfl_xor_sync(0xFFFFFFFF, mm_24, 2);
                                    unsigned int _max_262 = ((mm_24) > (_shfl_xor_sync_263) ? (mm_24) : (_shfl_xor_sync_263));
                                    mm_24 = _max_262;
                                    unsigned int _shfl_xor_sync_265 = __shfl_xor_sync(0xFFFFFFFF, mm_24, 4);
                                    unsigned int _max_264 = ((mm_24) > (_shfl_xor_sync_265) ? (mm_24) : (_shfl_xor_sync_265));
                                    mm_24 = _max_264;
                                    unsigned int _shfl_xor_sync_267 = __shfl_xor_sync(0xFFFFFFFF, mm_24, 8);
                                    unsigned int _max_266 = ((mm_24) > (_shfl_xor_sync_267) ? (mm_24) : (_shfl_xor_sync_267));
                                    mm_24 = _max_266;
                                    if ((lane_0_1 & 15) == 0 && kc_56 >= 0 && mm_24 >= thr_c_24) {
                                        unsigned long long t_wide_24 = 2147483648ull;
                                        if (mm_24 < 1325400064) {
                                            t_wide_24 = (unsigned long long)(unsigned int)__uint_as_float(mm_24) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_56 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_24)) : "memory");
                                    }
                                    int src_c_57 = rope_hi + 9;
                                    int kc_57 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_57);
                                    unsigned int thr_c_25 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_57);
                                    unsigned int mm_25 = __as_u32(rk_1[9]);
                                    unsigned int _shfl_xor_sync_269 = __shfl_xor_sync(0xFFFFFFFF, mm_25, 1);
                                    unsigned int _max_268 = ((mm_25) > (_shfl_xor_sync_269) ? (mm_25) : (_shfl_xor_sync_269));
                                    mm_25 = _max_268;
                                    unsigned int _shfl_xor_sync_271 = __shfl_xor_sync(0xFFFFFFFF, mm_25, 2);
                                    unsigned int _max_270 = ((mm_25) > (_shfl_xor_sync_271) ? (mm_25) : (_shfl_xor_sync_271));
                                    mm_25 = _max_270;
                                    unsigned int _shfl_xor_sync_273 = __shfl_xor_sync(0xFFFFFFFF, mm_25, 4);
                                    unsigned int _max_272 = ((mm_25) > (_shfl_xor_sync_273) ? (mm_25) : (_shfl_xor_sync_273));
                                    mm_25 = _max_272;
                                    unsigned int _shfl_xor_sync_275 = __shfl_xor_sync(0xFFFFFFFF, mm_25, 8);
                                    unsigned int _max_274 = ((mm_25) > (_shfl_xor_sync_275) ? (mm_25) : (_shfl_xor_sync_275));
                                    mm_25 = _max_274;
                                    if ((lane_0_1 & 15) == 0 && kc_57 >= 0 && mm_25 >= thr_c_25) {
                                        unsigned long long t_wide_25 = 2147483648ull;
                                        if (mm_25 < 1325400064) {
                                            t_wide_25 = (unsigned long long)(unsigned int)__uint_as_float(mm_25) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_57 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_25)) : "memory");
                                    }
                                    int src_c_58 = rope_hi + 10;
                                    int kc_58 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_58);
                                    unsigned int thr_c_26 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_58);
                                    unsigned int mm_26 = __as_u32(rk_1[10]);
                                    unsigned int _shfl_xor_sync_277 = __shfl_xor_sync(0xFFFFFFFF, mm_26, 1);
                                    unsigned int _max_276 = ((mm_26) > (_shfl_xor_sync_277) ? (mm_26) : (_shfl_xor_sync_277));
                                    mm_26 = _max_276;
                                    unsigned int _shfl_xor_sync_279 = __shfl_xor_sync(0xFFFFFFFF, mm_26, 2);
                                    unsigned int _max_278 = ((mm_26) > (_shfl_xor_sync_279) ? (mm_26) : (_shfl_xor_sync_279));
                                    mm_26 = _max_278;
                                    unsigned int _shfl_xor_sync_281 = __shfl_xor_sync(0xFFFFFFFF, mm_26, 4);
                                    unsigned int _max_280 = ((mm_26) > (_shfl_xor_sync_281) ? (mm_26) : (_shfl_xor_sync_281));
                                    mm_26 = _max_280;
                                    unsigned int _shfl_xor_sync_283 = __shfl_xor_sync(0xFFFFFFFF, mm_26, 8);
                                    unsigned int _max_282 = ((mm_26) > (_shfl_xor_sync_283) ? (mm_26) : (_shfl_xor_sync_283));
                                    mm_26 = _max_282;
                                    if ((lane_0_1 & 15) == 0 && kc_58 >= 0 && mm_26 >= thr_c_26) {
                                        unsigned long long t_wide_26 = 2147483648ull;
                                        if (mm_26 < 1325400064) {
                                            t_wide_26 = (unsigned long long)(unsigned int)__uint_as_float(mm_26) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_58 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_26)) : "memory");
                                    }
                                    int src_c_59 = rope_hi + 11;
                                    int kc_59 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_59);
                                    unsigned int thr_c_27 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_59);
                                    unsigned int mm_27 = __as_u32(rk_1[11]);
                                    unsigned int _shfl_xor_sync_285 = __shfl_xor_sync(0xFFFFFFFF, mm_27, 1);
                                    unsigned int _max_284 = ((mm_27) > (_shfl_xor_sync_285) ? (mm_27) : (_shfl_xor_sync_285));
                                    mm_27 = _max_284;
                                    unsigned int _shfl_xor_sync_287 = __shfl_xor_sync(0xFFFFFFFF, mm_27, 2);
                                    unsigned int _max_286 = ((mm_27) > (_shfl_xor_sync_287) ? (mm_27) : (_shfl_xor_sync_287));
                                    mm_27 = _max_286;
                                    unsigned int _shfl_xor_sync_289 = __shfl_xor_sync(0xFFFFFFFF, mm_27, 4);
                                    unsigned int _max_288 = ((mm_27) > (_shfl_xor_sync_289) ? (mm_27) : (_shfl_xor_sync_289));
                                    mm_27 = _max_288;
                                    unsigned int _shfl_xor_sync_291 = __shfl_xor_sync(0xFFFFFFFF, mm_27, 8);
                                    unsigned int _max_290 = ((mm_27) > (_shfl_xor_sync_291) ? (mm_27) : (_shfl_xor_sync_291));
                                    mm_27 = _max_290;
                                    if ((lane_0_1 & 15) == 0 && kc_59 >= 0 && mm_27 >= thr_c_27) {
                                        unsigned long long t_wide_27 = 2147483648ull;
                                        if (mm_27 < 1325400064) {
                                            t_wide_27 = (unsigned long long)(unsigned int)__uint_as_float(mm_27) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_59 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_27)) : "memory");
                                    }
                                    int src_c_60 = rope_hi + 12;
                                    int kc_60 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_60);
                                    unsigned int thr_c_28 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_60);
                                    unsigned int mm_28 = __as_u32(rk_1[12]);
                                    unsigned int _shfl_xor_sync_293 = __shfl_xor_sync(0xFFFFFFFF, mm_28, 1);
                                    unsigned int _max_292 = ((mm_28) > (_shfl_xor_sync_293) ? (mm_28) : (_shfl_xor_sync_293));
                                    mm_28 = _max_292;
                                    unsigned int _shfl_xor_sync_295 = __shfl_xor_sync(0xFFFFFFFF, mm_28, 2);
                                    unsigned int _max_294 = ((mm_28) > (_shfl_xor_sync_295) ? (mm_28) : (_shfl_xor_sync_295));
                                    mm_28 = _max_294;
                                    unsigned int _shfl_xor_sync_297 = __shfl_xor_sync(0xFFFFFFFF, mm_28, 4);
                                    unsigned int _max_296 = ((mm_28) > (_shfl_xor_sync_297) ? (mm_28) : (_shfl_xor_sync_297));
                                    mm_28 = _max_296;
                                    unsigned int _shfl_xor_sync_299 = __shfl_xor_sync(0xFFFFFFFF, mm_28, 8);
                                    unsigned int _max_298 = ((mm_28) > (_shfl_xor_sync_299) ? (mm_28) : (_shfl_xor_sync_299));
                                    mm_28 = _max_298;
                                    if ((lane_0_1 & 15) == 0 && kc_60 >= 0 && mm_28 >= thr_c_28) {
                                        unsigned long long t_wide_28 = 2147483648ull;
                                        if (mm_28 < 1325400064) {
                                            t_wide_28 = (unsigned long long)(unsigned int)__uint_as_float(mm_28) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_60 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_28)) : "memory");
                                    }
                                    int src_c_61 = rope_hi + 13;
                                    int kc_61 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_61);
                                    unsigned int thr_c_29 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_61);
                                    unsigned int mm_29 = __as_u32(rk_1[13]);
                                    unsigned int _shfl_xor_sync_301 = __shfl_xor_sync(0xFFFFFFFF, mm_29, 1);
                                    unsigned int _max_300 = ((mm_29) > (_shfl_xor_sync_301) ? (mm_29) : (_shfl_xor_sync_301));
                                    mm_29 = _max_300;
                                    unsigned int _shfl_xor_sync_303 = __shfl_xor_sync(0xFFFFFFFF, mm_29, 2);
                                    unsigned int _max_302 = ((mm_29) > (_shfl_xor_sync_303) ? (mm_29) : (_shfl_xor_sync_303));
                                    mm_29 = _max_302;
                                    unsigned int _shfl_xor_sync_305 = __shfl_xor_sync(0xFFFFFFFF, mm_29, 4);
                                    unsigned int _max_304 = ((mm_29) > (_shfl_xor_sync_305) ? (mm_29) : (_shfl_xor_sync_305));
                                    mm_29 = _max_304;
                                    unsigned int _shfl_xor_sync_307 = __shfl_xor_sync(0xFFFFFFFF, mm_29, 8);
                                    unsigned int _max_306 = ((mm_29) > (_shfl_xor_sync_307) ? (mm_29) : (_shfl_xor_sync_307));
                                    mm_29 = _max_306;
                                    if ((lane_0_1 & 15) == 0 && kc_61 >= 0 && mm_29 >= thr_c_29) {
                                        unsigned long long t_wide_29 = 2147483648ull;
                                        if (mm_29 < 1325400064) {
                                            t_wide_29 = (unsigned long long)(unsigned int)__uint_as_float(mm_29) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_61 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_29)) : "memory");
                                    }
                                    int src_c_62 = rope_hi + 14;
                                    int kc_62 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_62);
                                    unsigned int thr_c_30 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_62);
                                    unsigned int mm_30 = __as_u32(rk_1[14]);
                                    unsigned int _shfl_xor_sync_309 = __shfl_xor_sync(0xFFFFFFFF, mm_30, 1);
                                    unsigned int _max_308 = ((mm_30) > (_shfl_xor_sync_309) ? (mm_30) : (_shfl_xor_sync_309));
                                    mm_30 = _max_308;
                                    unsigned int _shfl_xor_sync_311 = __shfl_xor_sync(0xFFFFFFFF, mm_30, 2);
                                    unsigned int _max_310 = ((mm_30) > (_shfl_xor_sync_311) ? (mm_30) : (_shfl_xor_sync_311));
                                    mm_30 = _max_310;
                                    unsigned int _shfl_xor_sync_313 = __shfl_xor_sync(0xFFFFFFFF, mm_30, 4);
                                    unsigned int _max_312 = ((mm_30) > (_shfl_xor_sync_313) ? (mm_30) : (_shfl_xor_sync_313));
                                    mm_30 = _max_312;
                                    unsigned int _shfl_xor_sync_315 = __shfl_xor_sync(0xFFFFFFFF, mm_30, 8);
                                    unsigned int _max_314 = ((mm_30) > (_shfl_xor_sync_315) ? (mm_30) : (_shfl_xor_sync_315));
                                    mm_30 = _max_314;
                                    if ((lane_0_1 & 15) == 0 && kc_62 >= 0 && mm_30 >= thr_c_30) {
                                        unsigned long long t_wide_30 = 2147483648ull;
                                        if (mm_30 < 1325400064) {
                                            t_wide_30 = (unsigned long long)(unsigned int)__uint_as_float(mm_30) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_62 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_30)) : "memory");
                                    }
                                    int src_c_63 = rope_hi + 15;
                                    int kc_63 = __shfl_sync(0xFFFFFFFF, key_l_1, src_c_63);
                                    unsigned int thr_c_31 = __shfl_sync(0xFFFFFFFF, thr_l_1, src_c_63);
                                    unsigned int mm_31 = __as_u32(rk_1[15]);
                                    unsigned int _shfl_xor_sync_317 = __shfl_xor_sync(0xFFFFFFFF, mm_31, 1);
                                    unsigned int _max_316 = ((mm_31) > (_shfl_xor_sync_317) ? (mm_31) : (_shfl_xor_sync_317));
                                    mm_31 = _max_316;
                                    unsigned int _shfl_xor_sync_319 = __shfl_xor_sync(0xFFFFFFFF, mm_31, 2);
                                    unsigned int _max_318 = ((mm_31) > (_shfl_xor_sync_319) ? (mm_31) : (_shfl_xor_sync_319));
                                    mm_31 = _max_318;
                                    unsigned int _shfl_xor_sync_321 = __shfl_xor_sync(0xFFFFFFFF, mm_31, 4);
                                    unsigned int _max_320 = ((mm_31) > (_shfl_xor_sync_321) ? (mm_31) : (_shfl_xor_sync_321));
                                    mm_31 = _max_320;
                                    unsigned int _shfl_xor_sync_323 = __shfl_xor_sync(0xFFFFFFFF, mm_31, 8);
                                    unsigned int _max_322 = ((mm_31) > (_shfl_xor_sync_323) ? (mm_31) : (_shfl_xor_sync_323));
                                    mm_31 = _max_322;
                                    if ((lane_0_1 & 15) == 0 && kc_63 >= 0 && mm_31 >= thr_c_31) {
                                        unsigned long long t_wide_31 = 2147483648ull;
                                        if (mm_31 < 1325400064) {
                                            t_wide_31 = (unsigned long long)(unsigned int)__uint_as_float(mm_31) + 1ull;
                                        }
                                        asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_63 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_31)) : "memory");
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                int n_key = -1;
                int n_er = 0;
                int n_et = 0;
                if (blocks_1 > 0) {
                    mbarrier_wait_hint(idx_full_addr, 0, 10000000);
                    n_key = tile_idx[wg * 32 + lane_0_1];
                    mbarrier_arrive(idx_free_addr);
                    if ((item_2 & 1) != 0 && n_key >= 0) {
                        n_er = e_rope[(long long)n_key];
                        n_et = e_lat[(long long)n_key] >> 16;
                    }
                }
                #pragma unroll 1
                for (int i_1 = 0; i_1 < blocks_1; i_1++) {
                    int key_l = n_key;
                    int er_l = n_er;
                    int et_l = n_et;
                    if (i_1 + 1 < blocks_1) {
                        int _stage_idx_full_3 = (int)((unsigned int)(i_1 + 1) % 4);
                        int _parity_idx_full_3 = (int)((unsigned int)(i_1 + 1) / 4 % 2);
                        mbarrier_wait_hint(idx_full_addr + (_stage_idx_full_3) * 8, _parity_idx_full_3, 10000000);
                        n_key = tile_idx[(i_1 + 1) % 4 * 64 + wg * 32 + lane_0_1];
                        mbarrier_arrive(idx_free_addr + ((int)((unsigned int)(i_1 + 1) % 4)) * 8);
                        if ((item_2 & 1) != 0 && n_key >= 0) {
                            n_er = e_rope[(long long)n_key];
                            n_et = e_lat[(long long)n_key] >> 16;
                        }
                    }
                    if ((item_2 & 1) != 0) {
                        float s_rope_l_2 = 0.0f;
                        unsigned int thr_l_2 = 4294967295u;
                        int roff_r_2 = 0;
                        if (key_l >= 0) {
                            s_rope_l_2 = __uint_as_float((unsigned int)(127 - er_l) << 23);
                            thr_l_2 = (unsigned int)(127 + et_l) << 23;
                            roff_r_2 = key_l * dkr_stride + dkr_col0;
                        }
                        unsigned int vmask_2 = __ballot_sync(0xFFFFFFFF, key_l >= 0);
                        unsigned int thr_w_2;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xFFFFFFFF;" : "=r"(thr_w_2) : "r"(thr_l_2));
                        int _find_first_set_324 = __ffs((int)vmask_2);
                        int first_2 = _find_first_set_324 - 1 & 31;
                        int roff_rv_2 = __shfl_sync(0xFFFFFFFF, roff_r_2, first_2);
                        if (key_l < 0) {
                            roff_r_2 = roff_rv_2;
                        }
                        int _stage_dkr_full_2 = (int)((unsigned int)i_1 % 4);
                        int _parity_dkr_full_2 = (int)((unsigned int)i_1 / 4 % 2);
                        mbarrier_wait_hint(dkr_full_addr + (_stage_dkr_full_2) * 8, _parity_dkr_full_2, 10000000);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float rk_2[16];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x32bx2.x16.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16], 16;"
                            : "=r"(*reinterpret_cast<uint32_t*>(&rk_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[1])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[3])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[5])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[6])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[7])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[8])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[9])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[10])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[11])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[12])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[13])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[14])), "=r"(*reinterpret_cast<uint32_t*>(&rk_2[15]))
                            : "r"(tmem_tmem + lane_base_1 + (256 + 64 * (i_1 % 4)) + wg * 32));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(dkr_drained_addr + ((int)((unsigned int)i_1 % 4)) * 8);
                        if (vmask_2 != 0) {
                            int src_c_64 = rope_hi;
                            int rr_32 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_64);
                            float sc_32 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_64);
                            int kc_64 = __shfl_sync(0xFFFFFFFF, key_l, src_c_64);
                            float y_32 = rk_2[0] * sc_32;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_32 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_32))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_325;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_325) : "f"(y_32));
                            rk_2[0] = ((kc_64 >= 0) ? _abs_325 : 0.0f);
                            int src_c_65 = rope_hi + 1;
                            int rr_33 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_65);
                            float sc_33 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_65);
                            int kc_65 = __shfl_sync(0xFFFFFFFF, key_l, src_c_65);
                            float y_33 = rk_2[1] * sc_33;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_33 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_33))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_326;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_326) : "f"(y_33));
                            rk_2[1] = ((kc_65 >= 0) ? _abs_326 : 0.0f);
                            int src_c_66 = rope_hi + 2;
                            int rr_34 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_66);
                            float sc_34 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_66);
                            int kc_66 = __shfl_sync(0xFFFFFFFF, key_l, src_c_66);
                            float y_34 = rk_2[2] * sc_34;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_34 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_34))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_327;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_327) : "f"(y_34));
                            rk_2[2] = ((kc_66 >= 0) ? _abs_327 : 0.0f);
                            int src_c_67 = rope_hi + 3;
                            int rr_35 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_67);
                            float sc_35 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_67);
                            int kc_67 = __shfl_sync(0xFFFFFFFF, key_l, src_c_67);
                            float y_35 = rk_2[3] * sc_35;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_35 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_35))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_328;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_328) : "f"(y_35));
                            rk_2[3] = ((kc_67 >= 0) ? _abs_328 : 0.0f);
                            int src_c_68 = rope_hi + 4;
                            int rr_36 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_68);
                            float sc_36 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_68);
                            int kc_68 = __shfl_sync(0xFFFFFFFF, key_l, src_c_68);
                            float y_36 = rk_2[4] * sc_36;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_36 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_36))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_329;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_329) : "f"(y_36));
                            rk_2[4] = ((kc_68 >= 0) ? _abs_329 : 0.0f);
                            int src_c_69 = rope_hi + 5;
                            int rr_37 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_69);
                            float sc_37 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_69);
                            int kc_69 = __shfl_sync(0xFFFFFFFF, key_l, src_c_69);
                            float y_37 = rk_2[5] * sc_37;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_37 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_37))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_330;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_330) : "f"(y_37));
                            rk_2[5] = ((kc_69 >= 0) ? _abs_330 : 0.0f);
                            int src_c_70 = rope_hi + 6;
                            int rr_38 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_70);
                            float sc_38 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_70);
                            int kc_70 = __shfl_sync(0xFFFFFFFF, key_l, src_c_70);
                            float y_38 = rk_2[6] * sc_38;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_38 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_38))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_331;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_331) : "f"(y_38));
                            rk_2[6] = ((kc_70 >= 0) ? _abs_331 : 0.0f);
                            int src_c_71 = rope_hi + 7;
                            int rr_39 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_71);
                            float sc_39 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_71);
                            int kc_71 = __shfl_sync(0xFFFFFFFF, key_l, src_c_71);
                            float y_39 = rk_2[7] * sc_39;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_39 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_39))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_332;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_332) : "f"(y_39));
                            rk_2[7] = ((kc_71 >= 0) ? _abs_332 : 0.0f);
                            int src_c_72 = rope_hi + 8;
                            int rr_40 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_72);
                            float sc_40 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_72);
                            int kc_72 = __shfl_sync(0xFFFFFFFF, key_l, src_c_72);
                            float y_40 = rk_2[8] * sc_40;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_40 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_40))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_333;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_333) : "f"(y_40));
                            rk_2[8] = ((kc_72 >= 0) ? _abs_333 : 0.0f);
                            int src_c_73 = rope_hi + 9;
                            int rr_41 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_73);
                            float sc_41 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_73);
                            int kc_73 = __shfl_sync(0xFFFFFFFF, key_l, src_c_73);
                            float y_41 = rk_2[9] * sc_41;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_41 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_41))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_334;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_334) : "f"(y_41));
                            rk_2[9] = ((kc_73 >= 0) ? _abs_334 : 0.0f);
                            int src_c_74 = rope_hi + 10;
                            int rr_42 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_74);
                            float sc_42 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_74);
                            int kc_74 = __shfl_sync(0xFFFFFFFF, key_l, src_c_74);
                            float y_42 = rk_2[10] * sc_42;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_42 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_42))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_335;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_335) : "f"(y_42));
                            rk_2[10] = ((kc_74 >= 0) ? _abs_335 : 0.0f);
                            int src_c_75 = rope_hi + 11;
                            int rr_43 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_75);
                            float sc_43 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_75);
                            int kc_75 = __shfl_sync(0xFFFFFFFF, key_l, src_c_75);
                            float y_43 = rk_2[11] * sc_43;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_43 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_43))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_336;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_336) : "f"(y_43));
                            rk_2[11] = ((kc_75 >= 0) ? _abs_336 : 0.0f);
                            int src_c_76 = rope_hi + 12;
                            int rr_44 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_76);
                            float sc_44 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_76);
                            int kc_76 = __shfl_sync(0xFFFFFFFF, key_l, src_c_76);
                            float y_44 = rk_2[12] * sc_44;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_44 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_44))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_337;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_337) : "f"(y_44));
                            rk_2[12] = ((kc_76 >= 0) ? _abs_337 : 0.0f);
                            int src_c_77 = rope_hi + 13;
                            int rr_45 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_77);
                            float sc_45 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_77);
                            int kc_77 = __shfl_sync(0xFFFFFFFF, key_l, src_c_77);
                            float y_45 = rk_2[13] * sc_45;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_45 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_45))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_338;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_338) : "f"(y_45));
                            rk_2[13] = ((kc_77 >= 0) ? _abs_338 : 0.0f);
                            int src_c_78 = rope_hi + 14;
                            int rr_46 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_78);
                            float sc_46 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_78);
                            int kc_78 = __shfl_sync(0xFFFFFFFF, key_l, src_c_78);
                            float y_46 = rk_2[14] * sc_46;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_46 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_46))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_339;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_339) : "f"(y_46));
                            rk_2[14] = ((kc_78 >= 0) ? _abs_339 : 0.0f);
                            int src_c_79 = rope_hi + 15;
                            int rr_47 = __shfl_sync(0xFFFFFFFF, roff_r_2, src_c_79);
                            float sc_47 = __shfl_sync(0xFFFFFFFF, s_rope_l_2, src_c_79);
                            int kc_79 = __shfl_sync(0xFFFFFFFF, key_l, src_c_79);
                            float y_47 = rk_2[15] * sc_47;
                            asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_47 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_47))), "l"(0x14F0000000000000ULL) : "memory");
                            float _abs_340;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_340) : "f"(y_47));
                            rk_2[15] = ((kc_79 >= 0) ? _abs_340 : 0.0f);
                            float lm_2 = 0.0f;
                            float _max_342;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_342) : "f"(rk_2[0]), "f"(rk_2[1]));
                            float _max_341;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_341) : "f"(lm_2), "f"(_max_342));
                            lm_2 = _max_341;
                            float _max_344;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_344) : "f"(rk_2[2]), "f"(rk_2[3]));
                            float _max_343;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_343) : "f"(lm_2), "f"(_max_344));
                            lm_2 = _max_343;
                            float _max_346;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_346) : "f"(rk_2[4]), "f"(rk_2[5]));
                            float _max_345;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_345) : "f"(lm_2), "f"(_max_346));
                            lm_2 = _max_345;
                            float _max_348;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_348) : "f"(rk_2[6]), "f"(rk_2[7]));
                            float _max_347;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_347) : "f"(lm_2), "f"(_max_348));
                            lm_2 = _max_347;
                            float _max_350;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_350) : "f"(rk_2[8]), "f"(rk_2[9]));
                            float _max_349;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_349) : "f"(lm_2), "f"(_max_350));
                            lm_2 = _max_349;
                            float _max_352;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_352) : "f"(rk_2[10]), "f"(rk_2[11]));
                            float _max_351;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_351) : "f"(lm_2), "f"(_max_352));
                            lm_2 = _max_351;
                            float _max_354;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_354) : "f"(rk_2[12]), "f"(rk_2[13]));
                            float _max_353;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_353) : "f"(lm_2), "f"(_max_354));
                            lm_2 = _max_353;
                            float _max_356;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_356) : "f"(rk_2[14]), "f"(rk_2[15]));
                            float _max_355;
                            asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_355) : "f"(lm_2), "f"(_max_356));
                            lm_2 = _max_355;
                            unsigned int _warp_redux_357;
                            asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_357) : "r"(__as_u32(lm_2)));
                            if (_warp_redux_357 >= thr_w_2) {
                                int src_c_80 = rope_hi;
                                int kc_80 = __shfl_sync(0xFFFFFFFF, key_l, src_c_80);
                                unsigned int thr_c_32 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_80);
                                unsigned int mm_32 = __as_u32(rk_2[0]);
                                unsigned int _shfl_xor_sync_359 = __shfl_xor_sync(0xFFFFFFFF, mm_32, 1);
                                unsigned int _max_358 = ((mm_32) > (_shfl_xor_sync_359) ? (mm_32) : (_shfl_xor_sync_359));
                                mm_32 = _max_358;
                                unsigned int _shfl_xor_sync_361 = __shfl_xor_sync(0xFFFFFFFF, mm_32, 2);
                                unsigned int _max_360 = ((mm_32) > (_shfl_xor_sync_361) ? (mm_32) : (_shfl_xor_sync_361));
                                mm_32 = _max_360;
                                unsigned int _shfl_xor_sync_363 = __shfl_xor_sync(0xFFFFFFFF, mm_32, 4);
                                unsigned int _max_362 = ((mm_32) > (_shfl_xor_sync_363) ? (mm_32) : (_shfl_xor_sync_363));
                                mm_32 = _max_362;
                                unsigned int _shfl_xor_sync_365 = __shfl_xor_sync(0xFFFFFFFF, mm_32, 8);
                                unsigned int _max_364 = ((mm_32) > (_shfl_xor_sync_365) ? (mm_32) : (_shfl_xor_sync_365));
                                mm_32 = _max_364;
                                if ((lane_0_1 & 15) == 0 && kc_80 >= 0 && mm_32 >= thr_c_32) {
                                    unsigned long long t_wide_32 = 2147483648ull;
                                    if (mm_32 < 1325400064) {
                                        t_wide_32 = (unsigned long long)(unsigned int)__uint_as_float(mm_32) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_80 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_32)) : "memory");
                                }
                                int src_c_81 = rope_hi + 1;
                                int kc_81 = __shfl_sync(0xFFFFFFFF, key_l, src_c_81);
                                unsigned int thr_c_33 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_81);
                                unsigned int mm_33 = __as_u32(rk_2[1]);
                                unsigned int _shfl_xor_sync_367 = __shfl_xor_sync(0xFFFFFFFF, mm_33, 1);
                                unsigned int _max_366 = ((mm_33) > (_shfl_xor_sync_367) ? (mm_33) : (_shfl_xor_sync_367));
                                mm_33 = _max_366;
                                unsigned int _shfl_xor_sync_369 = __shfl_xor_sync(0xFFFFFFFF, mm_33, 2);
                                unsigned int _max_368 = ((mm_33) > (_shfl_xor_sync_369) ? (mm_33) : (_shfl_xor_sync_369));
                                mm_33 = _max_368;
                                unsigned int _shfl_xor_sync_371 = __shfl_xor_sync(0xFFFFFFFF, mm_33, 4);
                                unsigned int _max_370 = ((mm_33) > (_shfl_xor_sync_371) ? (mm_33) : (_shfl_xor_sync_371));
                                mm_33 = _max_370;
                                unsigned int _shfl_xor_sync_373 = __shfl_xor_sync(0xFFFFFFFF, mm_33, 8);
                                unsigned int _max_372 = ((mm_33) > (_shfl_xor_sync_373) ? (mm_33) : (_shfl_xor_sync_373));
                                mm_33 = _max_372;
                                if ((lane_0_1 & 15) == 0 && kc_81 >= 0 && mm_33 >= thr_c_33) {
                                    unsigned long long t_wide_33 = 2147483648ull;
                                    if (mm_33 < 1325400064) {
                                        t_wide_33 = (unsigned long long)(unsigned int)__uint_as_float(mm_33) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_81 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_33)) : "memory");
                                }
                                int src_c_82 = rope_hi + 2;
                                int kc_82 = __shfl_sync(0xFFFFFFFF, key_l, src_c_82);
                                unsigned int thr_c_34 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_82);
                                unsigned int mm_34 = __as_u32(rk_2[2]);
                                unsigned int _shfl_xor_sync_375 = __shfl_xor_sync(0xFFFFFFFF, mm_34, 1);
                                unsigned int _max_374 = ((mm_34) > (_shfl_xor_sync_375) ? (mm_34) : (_shfl_xor_sync_375));
                                mm_34 = _max_374;
                                unsigned int _shfl_xor_sync_377 = __shfl_xor_sync(0xFFFFFFFF, mm_34, 2);
                                unsigned int _max_376 = ((mm_34) > (_shfl_xor_sync_377) ? (mm_34) : (_shfl_xor_sync_377));
                                mm_34 = _max_376;
                                unsigned int _shfl_xor_sync_379 = __shfl_xor_sync(0xFFFFFFFF, mm_34, 4);
                                unsigned int _max_378 = ((mm_34) > (_shfl_xor_sync_379) ? (mm_34) : (_shfl_xor_sync_379));
                                mm_34 = _max_378;
                                unsigned int _shfl_xor_sync_381 = __shfl_xor_sync(0xFFFFFFFF, mm_34, 8);
                                unsigned int _max_380 = ((mm_34) > (_shfl_xor_sync_381) ? (mm_34) : (_shfl_xor_sync_381));
                                mm_34 = _max_380;
                                if ((lane_0_1 & 15) == 0 && kc_82 >= 0 && mm_34 >= thr_c_34) {
                                    unsigned long long t_wide_34 = 2147483648ull;
                                    if (mm_34 < 1325400064) {
                                        t_wide_34 = (unsigned long long)(unsigned int)__uint_as_float(mm_34) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_82 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_34)) : "memory");
                                }
                                int src_c_83 = rope_hi + 3;
                                int kc_83 = __shfl_sync(0xFFFFFFFF, key_l, src_c_83);
                                unsigned int thr_c_35 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_83);
                                unsigned int mm_35 = __as_u32(rk_2[3]);
                                unsigned int _shfl_xor_sync_383 = __shfl_xor_sync(0xFFFFFFFF, mm_35, 1);
                                unsigned int _max_382 = ((mm_35) > (_shfl_xor_sync_383) ? (mm_35) : (_shfl_xor_sync_383));
                                mm_35 = _max_382;
                                unsigned int _shfl_xor_sync_385 = __shfl_xor_sync(0xFFFFFFFF, mm_35, 2);
                                unsigned int _max_384 = ((mm_35) > (_shfl_xor_sync_385) ? (mm_35) : (_shfl_xor_sync_385));
                                mm_35 = _max_384;
                                unsigned int _shfl_xor_sync_387 = __shfl_xor_sync(0xFFFFFFFF, mm_35, 4);
                                unsigned int _max_386 = ((mm_35) > (_shfl_xor_sync_387) ? (mm_35) : (_shfl_xor_sync_387));
                                mm_35 = _max_386;
                                unsigned int _shfl_xor_sync_389 = __shfl_xor_sync(0xFFFFFFFF, mm_35, 8);
                                unsigned int _max_388 = ((mm_35) > (_shfl_xor_sync_389) ? (mm_35) : (_shfl_xor_sync_389));
                                mm_35 = _max_388;
                                if ((lane_0_1 & 15) == 0 && kc_83 >= 0 && mm_35 >= thr_c_35) {
                                    unsigned long long t_wide_35 = 2147483648ull;
                                    if (mm_35 < 1325400064) {
                                        t_wide_35 = (unsigned long long)(unsigned int)__uint_as_float(mm_35) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_83 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_35)) : "memory");
                                }
                                int src_c_84 = rope_hi + 4;
                                int kc_84 = __shfl_sync(0xFFFFFFFF, key_l, src_c_84);
                                unsigned int thr_c_36 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_84);
                                unsigned int mm_36 = __as_u32(rk_2[4]);
                                unsigned int _shfl_xor_sync_391 = __shfl_xor_sync(0xFFFFFFFF, mm_36, 1);
                                unsigned int _max_390 = ((mm_36) > (_shfl_xor_sync_391) ? (mm_36) : (_shfl_xor_sync_391));
                                mm_36 = _max_390;
                                unsigned int _shfl_xor_sync_393 = __shfl_xor_sync(0xFFFFFFFF, mm_36, 2);
                                unsigned int _max_392 = ((mm_36) > (_shfl_xor_sync_393) ? (mm_36) : (_shfl_xor_sync_393));
                                mm_36 = _max_392;
                                unsigned int _shfl_xor_sync_395 = __shfl_xor_sync(0xFFFFFFFF, mm_36, 4);
                                unsigned int _max_394 = ((mm_36) > (_shfl_xor_sync_395) ? (mm_36) : (_shfl_xor_sync_395));
                                mm_36 = _max_394;
                                unsigned int _shfl_xor_sync_397 = __shfl_xor_sync(0xFFFFFFFF, mm_36, 8);
                                unsigned int _max_396 = ((mm_36) > (_shfl_xor_sync_397) ? (mm_36) : (_shfl_xor_sync_397));
                                mm_36 = _max_396;
                                if ((lane_0_1 & 15) == 0 && kc_84 >= 0 && mm_36 >= thr_c_36) {
                                    unsigned long long t_wide_36 = 2147483648ull;
                                    if (mm_36 < 1325400064) {
                                        t_wide_36 = (unsigned long long)(unsigned int)__uint_as_float(mm_36) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_84 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_36)) : "memory");
                                }
                                int src_c_85 = rope_hi + 5;
                                int kc_85 = __shfl_sync(0xFFFFFFFF, key_l, src_c_85);
                                unsigned int thr_c_37 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_85);
                                unsigned int mm_37 = __as_u32(rk_2[5]);
                                unsigned int _shfl_xor_sync_399 = __shfl_xor_sync(0xFFFFFFFF, mm_37, 1);
                                unsigned int _max_398 = ((mm_37) > (_shfl_xor_sync_399) ? (mm_37) : (_shfl_xor_sync_399));
                                mm_37 = _max_398;
                                unsigned int _shfl_xor_sync_401 = __shfl_xor_sync(0xFFFFFFFF, mm_37, 2);
                                unsigned int _max_400 = ((mm_37) > (_shfl_xor_sync_401) ? (mm_37) : (_shfl_xor_sync_401));
                                mm_37 = _max_400;
                                unsigned int _shfl_xor_sync_403 = __shfl_xor_sync(0xFFFFFFFF, mm_37, 4);
                                unsigned int _max_402 = ((mm_37) > (_shfl_xor_sync_403) ? (mm_37) : (_shfl_xor_sync_403));
                                mm_37 = _max_402;
                                unsigned int _shfl_xor_sync_405 = __shfl_xor_sync(0xFFFFFFFF, mm_37, 8);
                                unsigned int _max_404 = ((mm_37) > (_shfl_xor_sync_405) ? (mm_37) : (_shfl_xor_sync_405));
                                mm_37 = _max_404;
                                if ((lane_0_1 & 15) == 0 && kc_85 >= 0 && mm_37 >= thr_c_37) {
                                    unsigned long long t_wide_37 = 2147483648ull;
                                    if (mm_37 < 1325400064) {
                                        t_wide_37 = (unsigned long long)(unsigned int)__uint_as_float(mm_37) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_85 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_37)) : "memory");
                                }
                                int src_c_86 = rope_hi + 6;
                                int kc_86 = __shfl_sync(0xFFFFFFFF, key_l, src_c_86);
                                unsigned int thr_c_38 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_86);
                                unsigned int mm_38 = __as_u32(rk_2[6]);
                                unsigned int _shfl_xor_sync_407 = __shfl_xor_sync(0xFFFFFFFF, mm_38, 1);
                                unsigned int _max_406 = ((mm_38) > (_shfl_xor_sync_407) ? (mm_38) : (_shfl_xor_sync_407));
                                mm_38 = _max_406;
                                unsigned int _shfl_xor_sync_409 = __shfl_xor_sync(0xFFFFFFFF, mm_38, 2);
                                unsigned int _max_408 = ((mm_38) > (_shfl_xor_sync_409) ? (mm_38) : (_shfl_xor_sync_409));
                                mm_38 = _max_408;
                                unsigned int _shfl_xor_sync_411 = __shfl_xor_sync(0xFFFFFFFF, mm_38, 4);
                                unsigned int _max_410 = ((mm_38) > (_shfl_xor_sync_411) ? (mm_38) : (_shfl_xor_sync_411));
                                mm_38 = _max_410;
                                unsigned int _shfl_xor_sync_413 = __shfl_xor_sync(0xFFFFFFFF, mm_38, 8);
                                unsigned int _max_412 = ((mm_38) > (_shfl_xor_sync_413) ? (mm_38) : (_shfl_xor_sync_413));
                                mm_38 = _max_412;
                                if ((lane_0_1 & 15) == 0 && kc_86 >= 0 && mm_38 >= thr_c_38) {
                                    unsigned long long t_wide_38 = 2147483648ull;
                                    if (mm_38 < 1325400064) {
                                        t_wide_38 = (unsigned long long)(unsigned int)__uint_as_float(mm_38) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_86 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_38)) : "memory");
                                }
                                int src_c_87 = rope_hi + 7;
                                int kc_87 = __shfl_sync(0xFFFFFFFF, key_l, src_c_87);
                                unsigned int thr_c_39 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_87);
                                unsigned int mm_39 = __as_u32(rk_2[7]);
                                unsigned int _shfl_xor_sync_415 = __shfl_xor_sync(0xFFFFFFFF, mm_39, 1);
                                unsigned int _max_414 = ((mm_39) > (_shfl_xor_sync_415) ? (mm_39) : (_shfl_xor_sync_415));
                                mm_39 = _max_414;
                                unsigned int _shfl_xor_sync_417 = __shfl_xor_sync(0xFFFFFFFF, mm_39, 2);
                                unsigned int _max_416 = ((mm_39) > (_shfl_xor_sync_417) ? (mm_39) : (_shfl_xor_sync_417));
                                mm_39 = _max_416;
                                unsigned int _shfl_xor_sync_419 = __shfl_xor_sync(0xFFFFFFFF, mm_39, 4);
                                unsigned int _max_418 = ((mm_39) > (_shfl_xor_sync_419) ? (mm_39) : (_shfl_xor_sync_419));
                                mm_39 = _max_418;
                                unsigned int _shfl_xor_sync_421 = __shfl_xor_sync(0xFFFFFFFF, mm_39, 8);
                                unsigned int _max_420 = ((mm_39) > (_shfl_xor_sync_421) ? (mm_39) : (_shfl_xor_sync_421));
                                mm_39 = _max_420;
                                if ((lane_0_1 & 15) == 0 && kc_87 >= 0 && mm_39 >= thr_c_39) {
                                    unsigned long long t_wide_39 = 2147483648ull;
                                    if (mm_39 < 1325400064) {
                                        t_wide_39 = (unsigned long long)(unsigned int)__uint_as_float(mm_39) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_87 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_39)) : "memory");
                                }
                                int src_c_88 = rope_hi + 8;
                                int kc_88 = __shfl_sync(0xFFFFFFFF, key_l, src_c_88);
                                unsigned int thr_c_40 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_88);
                                unsigned int mm_40 = __as_u32(rk_2[8]);
                                unsigned int _shfl_xor_sync_423 = __shfl_xor_sync(0xFFFFFFFF, mm_40, 1);
                                unsigned int _max_422 = ((mm_40) > (_shfl_xor_sync_423) ? (mm_40) : (_shfl_xor_sync_423));
                                mm_40 = _max_422;
                                unsigned int _shfl_xor_sync_425 = __shfl_xor_sync(0xFFFFFFFF, mm_40, 2);
                                unsigned int _max_424 = ((mm_40) > (_shfl_xor_sync_425) ? (mm_40) : (_shfl_xor_sync_425));
                                mm_40 = _max_424;
                                unsigned int _shfl_xor_sync_427 = __shfl_xor_sync(0xFFFFFFFF, mm_40, 4);
                                unsigned int _max_426 = ((mm_40) > (_shfl_xor_sync_427) ? (mm_40) : (_shfl_xor_sync_427));
                                mm_40 = _max_426;
                                unsigned int _shfl_xor_sync_429 = __shfl_xor_sync(0xFFFFFFFF, mm_40, 8);
                                unsigned int _max_428 = ((mm_40) > (_shfl_xor_sync_429) ? (mm_40) : (_shfl_xor_sync_429));
                                mm_40 = _max_428;
                                if ((lane_0_1 & 15) == 0 && kc_88 >= 0 && mm_40 >= thr_c_40) {
                                    unsigned long long t_wide_40 = 2147483648ull;
                                    if (mm_40 < 1325400064) {
                                        t_wide_40 = (unsigned long long)(unsigned int)__uint_as_float(mm_40) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_88 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_40)) : "memory");
                                }
                                int src_c_89 = rope_hi + 9;
                                int kc_89 = __shfl_sync(0xFFFFFFFF, key_l, src_c_89);
                                unsigned int thr_c_41 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_89);
                                unsigned int mm_41 = __as_u32(rk_2[9]);
                                unsigned int _shfl_xor_sync_431 = __shfl_xor_sync(0xFFFFFFFF, mm_41, 1);
                                unsigned int _max_430 = ((mm_41) > (_shfl_xor_sync_431) ? (mm_41) : (_shfl_xor_sync_431));
                                mm_41 = _max_430;
                                unsigned int _shfl_xor_sync_433 = __shfl_xor_sync(0xFFFFFFFF, mm_41, 2);
                                unsigned int _max_432 = ((mm_41) > (_shfl_xor_sync_433) ? (mm_41) : (_shfl_xor_sync_433));
                                mm_41 = _max_432;
                                unsigned int _shfl_xor_sync_435 = __shfl_xor_sync(0xFFFFFFFF, mm_41, 4);
                                unsigned int _max_434 = ((mm_41) > (_shfl_xor_sync_435) ? (mm_41) : (_shfl_xor_sync_435));
                                mm_41 = _max_434;
                                unsigned int _shfl_xor_sync_437 = __shfl_xor_sync(0xFFFFFFFF, mm_41, 8);
                                unsigned int _max_436 = ((mm_41) > (_shfl_xor_sync_437) ? (mm_41) : (_shfl_xor_sync_437));
                                mm_41 = _max_436;
                                if ((lane_0_1 & 15) == 0 && kc_89 >= 0 && mm_41 >= thr_c_41) {
                                    unsigned long long t_wide_41 = 2147483648ull;
                                    if (mm_41 < 1325400064) {
                                        t_wide_41 = (unsigned long long)(unsigned int)__uint_as_float(mm_41) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_89 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_41)) : "memory");
                                }
                                int src_c_90 = rope_hi + 10;
                                int kc_90 = __shfl_sync(0xFFFFFFFF, key_l, src_c_90);
                                unsigned int thr_c_42 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_90);
                                unsigned int mm_42 = __as_u32(rk_2[10]);
                                unsigned int _shfl_xor_sync_439 = __shfl_xor_sync(0xFFFFFFFF, mm_42, 1);
                                unsigned int _max_438 = ((mm_42) > (_shfl_xor_sync_439) ? (mm_42) : (_shfl_xor_sync_439));
                                mm_42 = _max_438;
                                unsigned int _shfl_xor_sync_441 = __shfl_xor_sync(0xFFFFFFFF, mm_42, 2);
                                unsigned int _max_440 = ((mm_42) > (_shfl_xor_sync_441) ? (mm_42) : (_shfl_xor_sync_441));
                                mm_42 = _max_440;
                                unsigned int _shfl_xor_sync_443 = __shfl_xor_sync(0xFFFFFFFF, mm_42, 4);
                                unsigned int _max_442 = ((mm_42) > (_shfl_xor_sync_443) ? (mm_42) : (_shfl_xor_sync_443));
                                mm_42 = _max_442;
                                unsigned int _shfl_xor_sync_445 = __shfl_xor_sync(0xFFFFFFFF, mm_42, 8);
                                unsigned int _max_444 = ((mm_42) > (_shfl_xor_sync_445) ? (mm_42) : (_shfl_xor_sync_445));
                                mm_42 = _max_444;
                                if ((lane_0_1 & 15) == 0 && kc_90 >= 0 && mm_42 >= thr_c_42) {
                                    unsigned long long t_wide_42 = 2147483648ull;
                                    if (mm_42 < 1325400064) {
                                        t_wide_42 = (unsigned long long)(unsigned int)__uint_as_float(mm_42) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_90 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_42)) : "memory");
                                }
                                int src_c_91 = rope_hi + 11;
                                int kc_91 = __shfl_sync(0xFFFFFFFF, key_l, src_c_91);
                                unsigned int thr_c_43 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_91);
                                unsigned int mm_43 = __as_u32(rk_2[11]);
                                unsigned int _shfl_xor_sync_447 = __shfl_xor_sync(0xFFFFFFFF, mm_43, 1);
                                unsigned int _max_446 = ((mm_43) > (_shfl_xor_sync_447) ? (mm_43) : (_shfl_xor_sync_447));
                                mm_43 = _max_446;
                                unsigned int _shfl_xor_sync_449 = __shfl_xor_sync(0xFFFFFFFF, mm_43, 2);
                                unsigned int _max_448 = ((mm_43) > (_shfl_xor_sync_449) ? (mm_43) : (_shfl_xor_sync_449));
                                mm_43 = _max_448;
                                unsigned int _shfl_xor_sync_451 = __shfl_xor_sync(0xFFFFFFFF, mm_43, 4);
                                unsigned int _max_450 = ((mm_43) > (_shfl_xor_sync_451) ? (mm_43) : (_shfl_xor_sync_451));
                                mm_43 = _max_450;
                                unsigned int _shfl_xor_sync_453 = __shfl_xor_sync(0xFFFFFFFF, mm_43, 8);
                                unsigned int _max_452 = ((mm_43) > (_shfl_xor_sync_453) ? (mm_43) : (_shfl_xor_sync_453));
                                mm_43 = _max_452;
                                if ((lane_0_1 & 15) == 0 && kc_91 >= 0 && mm_43 >= thr_c_43) {
                                    unsigned long long t_wide_43 = 2147483648ull;
                                    if (mm_43 < 1325400064) {
                                        t_wide_43 = (unsigned long long)(unsigned int)__uint_as_float(mm_43) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_91 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_43)) : "memory");
                                }
                                int src_c_92 = rope_hi + 12;
                                int kc_92 = __shfl_sync(0xFFFFFFFF, key_l, src_c_92);
                                unsigned int thr_c_44 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_92);
                                unsigned int mm_44 = __as_u32(rk_2[12]);
                                unsigned int _shfl_xor_sync_455 = __shfl_xor_sync(0xFFFFFFFF, mm_44, 1);
                                unsigned int _max_454 = ((mm_44) > (_shfl_xor_sync_455) ? (mm_44) : (_shfl_xor_sync_455));
                                mm_44 = _max_454;
                                unsigned int _shfl_xor_sync_457 = __shfl_xor_sync(0xFFFFFFFF, mm_44, 2);
                                unsigned int _max_456 = ((mm_44) > (_shfl_xor_sync_457) ? (mm_44) : (_shfl_xor_sync_457));
                                mm_44 = _max_456;
                                unsigned int _shfl_xor_sync_459 = __shfl_xor_sync(0xFFFFFFFF, mm_44, 4);
                                unsigned int _max_458 = ((mm_44) > (_shfl_xor_sync_459) ? (mm_44) : (_shfl_xor_sync_459));
                                mm_44 = _max_458;
                                unsigned int _shfl_xor_sync_461 = __shfl_xor_sync(0xFFFFFFFF, mm_44, 8);
                                unsigned int _max_460 = ((mm_44) > (_shfl_xor_sync_461) ? (mm_44) : (_shfl_xor_sync_461));
                                mm_44 = _max_460;
                                if ((lane_0_1 & 15) == 0 && kc_92 >= 0 && mm_44 >= thr_c_44) {
                                    unsigned long long t_wide_44 = 2147483648ull;
                                    if (mm_44 < 1325400064) {
                                        t_wide_44 = (unsigned long long)(unsigned int)__uint_as_float(mm_44) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_92 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_44)) : "memory");
                                }
                                int src_c_93 = rope_hi + 13;
                                int kc_93 = __shfl_sync(0xFFFFFFFF, key_l, src_c_93);
                                unsigned int thr_c_45 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_93);
                                unsigned int mm_45 = __as_u32(rk_2[13]);
                                unsigned int _shfl_xor_sync_463 = __shfl_xor_sync(0xFFFFFFFF, mm_45, 1);
                                unsigned int _max_462 = ((mm_45) > (_shfl_xor_sync_463) ? (mm_45) : (_shfl_xor_sync_463));
                                mm_45 = _max_462;
                                unsigned int _shfl_xor_sync_465 = __shfl_xor_sync(0xFFFFFFFF, mm_45, 2);
                                unsigned int _max_464 = ((mm_45) > (_shfl_xor_sync_465) ? (mm_45) : (_shfl_xor_sync_465));
                                mm_45 = _max_464;
                                unsigned int _shfl_xor_sync_467 = __shfl_xor_sync(0xFFFFFFFF, mm_45, 4);
                                unsigned int _max_466 = ((mm_45) > (_shfl_xor_sync_467) ? (mm_45) : (_shfl_xor_sync_467));
                                mm_45 = _max_466;
                                unsigned int _shfl_xor_sync_469 = __shfl_xor_sync(0xFFFFFFFF, mm_45, 8);
                                unsigned int _max_468 = ((mm_45) > (_shfl_xor_sync_469) ? (mm_45) : (_shfl_xor_sync_469));
                                mm_45 = _max_468;
                                if ((lane_0_1 & 15) == 0 && kc_93 >= 0 && mm_45 >= thr_c_45) {
                                    unsigned long long t_wide_45 = 2147483648ull;
                                    if (mm_45 < 1325400064) {
                                        t_wide_45 = (unsigned long long)(unsigned int)__uint_as_float(mm_45) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_93 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_45)) : "memory");
                                }
                                int src_c_94 = rope_hi + 14;
                                int kc_94 = __shfl_sync(0xFFFFFFFF, key_l, src_c_94);
                                unsigned int thr_c_46 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_94);
                                unsigned int mm_46 = __as_u32(rk_2[14]);
                                unsigned int _shfl_xor_sync_471 = __shfl_xor_sync(0xFFFFFFFF, mm_46, 1);
                                unsigned int _max_470 = ((mm_46) > (_shfl_xor_sync_471) ? (mm_46) : (_shfl_xor_sync_471));
                                mm_46 = _max_470;
                                unsigned int _shfl_xor_sync_473 = __shfl_xor_sync(0xFFFFFFFF, mm_46, 2);
                                unsigned int _max_472 = ((mm_46) > (_shfl_xor_sync_473) ? (mm_46) : (_shfl_xor_sync_473));
                                mm_46 = _max_472;
                                unsigned int _shfl_xor_sync_475 = __shfl_xor_sync(0xFFFFFFFF, mm_46, 4);
                                unsigned int _max_474 = ((mm_46) > (_shfl_xor_sync_475) ? (mm_46) : (_shfl_xor_sync_475));
                                mm_46 = _max_474;
                                unsigned int _shfl_xor_sync_477 = __shfl_xor_sync(0xFFFFFFFF, mm_46, 8);
                                unsigned int _max_476 = ((mm_46) > (_shfl_xor_sync_477) ? (mm_46) : (_shfl_xor_sync_477));
                                mm_46 = _max_476;
                                if ((lane_0_1 & 15) == 0 && kc_94 >= 0 && mm_46 >= thr_c_46) {
                                    unsigned long long t_wide_46 = 2147483648ull;
                                    if (mm_46 < 1325400064) {
                                        t_wide_46 = (unsigned long long)(unsigned int)__uint_as_float(mm_46) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_94 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_46)) : "memory");
                                }
                                int src_c_95 = rope_hi + 15;
                                int kc_95 = __shfl_sync(0xFFFFFFFF, key_l, src_c_95);
                                unsigned int thr_c_47 = __shfl_sync(0xFFFFFFFF, thr_l_2, src_c_95);
                                unsigned int mm_47 = __as_u32(rk_2[15]);
                                unsigned int _shfl_xor_sync_479 = __shfl_xor_sync(0xFFFFFFFF, mm_47, 1);
                                unsigned int _max_478 = ((mm_47) > (_shfl_xor_sync_479) ? (mm_47) : (_shfl_xor_sync_479));
                                mm_47 = _max_478;
                                unsigned int _shfl_xor_sync_481 = __shfl_xor_sync(0xFFFFFFFF, mm_47, 2);
                                unsigned int _max_480 = ((mm_47) > (_shfl_xor_sync_481) ? (mm_47) : (_shfl_xor_sync_481));
                                mm_47 = _max_480;
                                unsigned int _shfl_xor_sync_483 = __shfl_xor_sync(0xFFFFFFFF, mm_47, 4);
                                unsigned int _max_482 = ((mm_47) > (_shfl_xor_sync_483) ? (mm_47) : (_shfl_xor_sync_483));
                                mm_47 = _max_482;
                                unsigned int _shfl_xor_sync_485 = __shfl_xor_sync(0xFFFFFFFF, mm_47, 8);
                                unsigned int _max_484 = ((mm_47) > (_shfl_xor_sync_485) ? (mm_47) : (_shfl_xor_sync_485));
                                mm_47 = _max_484;
                                if ((lane_0_1 & 15) == 0 && kc_95 >= 0 && mm_47 >= thr_c_47) {
                                    unsigned long long t_wide_47 = 2147483648ull;
                                    if (mm_47 < 1325400064) {
                                        t_wide_47 = (unsigned long long)(unsigned int)__uint_as_float(mm_47) + 1ull;
                                    }
                                    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"((reinterpret_cast<unsigned long long*>(cnt64) + ((long long)kc_95 * 4ll + (long long)w2))), "l"(static_cast<unsigned long long>(t_wide_47)) : "memory");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // ---- Warpgroup: 4 ----
    if (warp >= 16 && warp <= 19) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 104;");
        // ---- Role: mma ----
        if (warp == 16) {
            { // mma_main
                int item_3 = blockIdx.x;
                mbarrier_wait_hint(blocks_ready_addr, 0, 10000000);
                int blocks_2 = blocks_word[0];
                if (elect_sync()) {
                    if (num_kv <= 65536) {
                        mbarrier_wait_hint(qr_full_addr, 0, 10000000);
                        int np_1 = (blocks_2 + 1) / 2;
                        #pragma unroll 1
                        for (int p_1 = 0; p_1 < np_1; p_1++) {
                            int i_0 = 2 * p_1;
                            if (i_0 < blocks_2) {
                                int slot_0 = 2 * p_1 % 4;
                                int _stage_k_full = (int)((unsigned int)(2 * p_1) % 4);
                                int _parity_k_full = (int)((unsigned int)(2 * p_1) / 4 % 2);
                                mbarrier_wait_hint(k_full_addr + (_stage_k_full) * 8, _parity_k_full, 10000000);
                                int _stage_ds_full = (int)((unsigned int)(2 * p_1) % 4);
                                int _parity_ds_full = (int)((unsigned int)(2 * p_1) / 4 % 2);
                                mbarrier_wait_hint(ds_full_addr + (_stage_ds_full) * 8, _parity_ds_full, 10000000);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int _smem_desc_lo_0 = (((ds_k_addr) >> 4) & 0x3FFF) + (slot_0) * 1024;
                                int _smem_desc_lo_1 = ((((klat_addr) >> 4) & 0x3FFF) | 0x2000000) + (slot_0) * 2048;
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
                        "mov.b32 id, 138478736;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_0), "r"(_smem_desc_lo_1), "r"(tmem_tmem), "r"(((p_1 == 0) ? 0 : 1)) : "memory");
                                if ((item_3 & 1) == 0) {
                                    int _smem_desc_lo_2 = (((ds_k_addr) >> 4) & 0x3FFF) + (slot_0) * 1024;
                                    int _smem_desc_lo_3 = ((((kr_mn2_addr) >> 4) & 0x3FFF) | 0x2000000) + (2 * p_1 % 2) * 512;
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
                        "mov.b32 id, 135333008;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_2), "r"(_smem_desc_lo_3), "r"((tmem_tmem + (256))), "r"(((p_1 == 0) ? 0 : 1)) : "memory");
                                    tcgen05_commit(kr_free_addr + ((int)((unsigned int)(2 * p_1) % 2)) * 8);
                                }
                                tcgen05_commit(k_free_addr + ((int)((unsigned int)(2 * p_1) % 4)) * 8);
                                if ((item_3 & 1) == 0) {
                                    int _stage_dkr_drained = (int)((unsigned int)p_1 % 2);
                                    int _parity_dkr_drained = (int)((unsigned int)p_1 / 2 % 2) ^ 1;
                                    mbarrier_wait_hint(dkr_drained_addr + (_stage_dkr_drained) * 8, _parity_dkr_drained, 10000000);
                                    asm volatile("tcgen05.fence::after_thread_sync;");
                                    int _smem_desc_lo_4 = (((qr_mn_addr) >> 4) & 0x3FFF) | 0x4000000;
                                    int _smem_desc_lo_5 = ((((ds_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + (slot_0) * 1024;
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
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_4), "r"(_smem_desc_lo_5), "r"((tmem_tmem + (320 + 64 * (p_1 % 2)))), "r"(0) : "memory");
                                    tcgen05_commit(dkr_full_addr + ((int)((unsigned int)p_1 % 2)) * 8);
                                }
                                tcgen05_commit(ds_free_addr + ((int)((unsigned int)(2 * p_1) % 4)) * 8);
                            }
                            int i_1_1 = 2 * p_1 + 1;
                            if (i_1_1 < blocks_2) {
                                int slot_1 = (2 * p_1 + 1) % 4;
                                int _stage_k_full_1 = (int)((unsigned int)(2 * p_1 + 1) % 4);
                                int _parity_k_full_1 = (int)((unsigned int)(2 * p_1 + 1) / 4 % 2);
                                mbarrier_wait_hint(k_full_addr + (_stage_k_full_1) * 8, _parity_k_full_1, 10000000);
                                int _stage_ds_full_1 = (int)((unsigned int)(2 * p_1 + 1) % 4);
                                int _parity_ds_full_1 = (int)((unsigned int)(2 * p_1 + 1) / 4 % 2);
                                mbarrier_wait_hint(ds_full_addr + (_stage_ds_full_1) * 8, _parity_ds_full_1, 10000000);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int _smem_desc_lo_6 = (((ds_k_addr) >> 4) & 0x3FFF) + (slot_1) * 1024;
                                int _smem_desc_lo_7 = ((((klat_addr) >> 4) & 0x3FFF) | 0x2000000) + (slot_1) * 2048;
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
                        "mov.b32 id, 138478736;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_6), "r"(_smem_desc_lo_7), "r"(tmem_tmem), "r"(1) : "memory");
                                if ((item_3 & 1) == 0) {
                                    int _smem_desc_lo_8 = (((ds_k_addr) >> 4) & 0x3FFF) + (slot_1) * 1024;
                                    int _smem_desc_lo_9 = ((((kr_mn2_addr) >> 4) & 0x3FFF) | 0x2000000) + ((2 * p_1 + 1) % 2) * 512;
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
                        "mov.b32 id, 135333008;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_8), "r"(_smem_desc_lo_9), "r"((tmem_tmem + (256))), "r"(1) : "memory");
                                    tcgen05_commit(kr_free_addr + ((int)((unsigned int)(2 * p_1 + 1) % 2)) * 8);
                                }
                                tcgen05_commit(k_free_addr + ((int)((unsigned int)(2 * p_1 + 1) % 4)) * 8);
                                if ((item_3 & 1) == 1) {
                                    int _stage_dkr_drained_1 = (int)((unsigned int)p_1 % 2);
                                    int _parity_dkr_drained_1 = (int)((unsigned int)p_1 / 2 % 2) ^ 1;
                                    mbarrier_wait_hint(dkr_drained_addr + (_stage_dkr_drained_1) * 8, _parity_dkr_drained_1, 10000000);
                                    asm volatile("tcgen05.fence::after_thread_sync;");
                                    int _smem_desc_lo_10 = (((qr_mn_addr) >> 4) & 0x3FFF) | 0x4000000;
                                    int _smem_desc_lo_11 = ((((ds_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + (slot_1) * 1024;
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
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_10), "r"(_smem_desc_lo_11), "r"((tmem_tmem + (256 + 64 * (p_1 % 2)))), "r"(0) : "memory");
                                    tcgen05_commit(dkr_full_addr + ((int)((unsigned int)p_1 % 2)) * 8);
                                }
                                tcgen05_commit(ds_free_addr + ((int)((unsigned int)(2 * p_1 + 1) % 4)) * 8);
                            }
                        }
                    } else {
                        if ((item_3 & 1) != 0) {
                            mbarrier_wait_hint(qr_full_addr, 0, 10000000);
                        }
                        #pragma unroll 1
                        for (int i_4 = 0; i_4 < blocks_2; i_4++) {
                            int slot_2 = i_4 % 4;
                            int _stage_k_full_2 = (int)((unsigned int)i_4 % 4);
                            int _parity_k_full_2 = (int)((unsigned int)i_4 / 4 % 2);
                            mbarrier_wait_hint(k_full_addr + (_stage_k_full_2) * 8, _parity_k_full_2, 10000000);
                            int _stage_ds_full_2 = (int)((unsigned int)i_4 % 4);
                            int _parity_ds_full_2 = (int)((unsigned int)i_4 / 4 % 2);
                            mbarrier_wait_hint(ds_full_addr + (_stage_ds_full_2) * 8, _parity_ds_full_2, 10000000);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _smem_desc_lo_12 = (((ds_k_addr) >> 4) & 0x3FFF) + (slot_2) * 1024;
                            int _smem_desc_lo_13 = ((((klat_addr) >> 4) & 0x3FFF) | 0x2000000) + (slot_2) * 2048;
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
                        "mov.b32 id, 138478736;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_12), "r"(_smem_desc_lo_13), "r"(tmem_tmem), "r"(((i_4 == 0) ? 0 : 1)) : "memory");
                            if ((item_3 & 1) == 0) {
                                int _smem_desc_lo_14 = (((ds_k_addr) >> 4) & 0x3FFF) + (slot_2) * 1024;
                                int _smem_desc_lo_15 = ((((kr_mn4_addr) >> 4) & 0x3FFF) | 0x2000000) + (slot_2) * 512;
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
                        "mov.b32 id, 135333008;\n\t"
                        "mov.b32 alo, %0;\n\t"
                        "mov.b32 blo, %1;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "add.u32 alo, alo, 2;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_14), "r"(_smem_desc_lo_15), "r"((tmem_tmem + (256))), "r"(((i_4 == 0) ? 0 : 1)) : "memory");
                            }
                            tcgen05_commit(k_free_addr + ((int)((unsigned int)i_4 % 4)) * 8);
                            if ((item_3 & 1) != 0) {
                                int _stage_dkr_drained_2 = (int)((unsigned int)i_4 % 4);
                                int _parity_dkr_drained_2 = (int)((unsigned int)i_4 / 4 % 2) ^ 1;
                                mbarrier_wait_hint(dkr_drained_addr + (_stage_dkr_drained_2) * 8, _parity_dkr_drained_2, 10000000);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int _smem_desc_lo_16 = (((qr_mn_addr) >> 4) & 0x3FFF) | 0x4000000;
                                int _smem_desc_lo_17 = ((((ds_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + (slot_2) * 1024;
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
                        "add.u32 alo, alo, 128;\n\t"
                        "add.u32 blo, blo, 128;\n\t"
                        "mov.b64 da, {alo, adhi};\n\t"
                        "mov.b64 db, {blo, bdhi};\n\t"
                        "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                        "}\n"
                        :: "r"(_smem_desc_lo_16), "r"(_smem_desc_lo_17), "r"((tmem_tmem + (256 + 64 * (i_4 % 4)))), "r"(0) : "memory");
                                tcgen05_commit(dkr_full_addr + ((int)((unsigned int)i_4 % 4)) * 8);
                            }
                            tcgen05_commit(ds_free_addr + ((int)((unsigned int)i_4 % 4)) * 8);
                        }
                    }
                    tcgen05_commit(dq_done_addr);
                }
            }
        // ---- Role: load ----
        } else if (warp == 17) {
            { // load_main
                int item_4 = blockIdx.x;
                mbarrier_wait_hint(blocks_ready_addr, 0, 10000000);
                int blocks_3 = blocks_word[0];
                if (elect_sync()) {
                    if ((item_4 & 1) != 0 || num_kv <= 65536) {
                        tma_3d_gmem2smem(qr_mn_addr, (&q_rope), 0, 0, num_queries - 1 - (item_4 >> 1), qr_full_addr);
                        mbarrier_arrive_expect_tx(qr_full_addr, 16384);
                    }
                    #pragma unroll 1
                    for (int i_5 = 0; i_5 < blocks_3; i_5++) {
                        int n = blocks_3 - 1 - i_5;
                        int _stage_ds_free = (int)((unsigned int)i_5 % 4);
                        int _parity_ds_free = (int)((unsigned int)i_5 / 4 % 2) ^ 1;
                        mbarrier_wait_hint(ds_free_addr + (_stage_ds_free) * 8, _parity_ds_free, 10000000);
                        mbarrier_arrive_expect_tx(ds_full_addr + ((int)((unsigned int)i_5 % 4)) * 8, 16384);
                        tma_3d_gmem2smem(ds_k_addr + (unsigned int)(i_5 % 4 * 16384), (&ds_in), n * 64, 0, num_queries - 1 - (item_4 >> 1), ds_full_addr + ((int)((unsigned int)i_5 % 4)) * 8);
                    }
                }
            }
        // ---- Role: metadata ----
        } else if (warp == 18) {
            { // metadata_main
                int item_5 = blockIdx.x;
                int lane_0_2 = lane;
                int active = topk;
                if (has_topk_length != 0) {
                    int _max_1 = ((topk_length[num_queries - 1 - (item_5 >> 1)]) > (0) ? (topk_length[num_queries - 1 - (item_5 >> 1)]) : (0));
                    int _min_0 = ((_max_1) < (topk) ? (_max_1) : (topk));
                    active = _min_0;
                }
                long long row_base = (long long)indices_offset + (long long)(num_queries - 1 - (item_5 >> 1)) * (long long)idx_stride;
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
                    int _max_8 = (((last_valid + 64) / 64) > (1) ? ((last_valid + 64) / 64) : (1));
                    blocks_word[0] = _max_8;
                    mbarrier_arrive(blocks_ready_addr);
                }
                __syncwarp();
                int blocks_4 = blocks_word[0];
                if (lane_0_2 < 8) {
                    #pragma unroll 1
                    for (int i_6 = 0; i_6 < blocks_4; i_6++) {
                        int n_1 = blocks_4 - 1 - i_6;
                        int slot_3 = i_6 % 4;
                        int position = n_1 * 64 + lane_0_2 * 8;
                        alignas(8) int values[8];
                        int whole_tile = (int)(active >= n_1 * 64 + 64 && ((idx_stride | indices_offset) & 7) == 0);
                        if (whole_tile != 0) {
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
                        int _stage_idx_free = (int)((unsigned int)i_6 % 4);
                        int _parity_idx_free = (int)((unsigned int)i_6 / 4 % 2) ^ 1;
                        mbarrier_wait_hint(idx_free_addr + (_stage_idx_free) * 8, _parity_idx_free, 10000000);
                        int ok_7_0 = (int)(values[0] >= 0 && values[0] < num_kv);
                        if (ok_7_0 == 0) {
                            values[0] = -1;
                        }
                        tile_idx[slot_3 * 64 + lane_0_2 * 8] = values[0];
                        int ok_7_1 = (int)(values[1] >= 0 && values[1] < num_kv);
                        if (ok_7_1 == 0) {
                            values[1] = -1;
                        }
                        tile_idx[slot_3 * 64 + lane_0_2 * 8 + 1] = values[1];
                        int ok_7_2 = (int)(values[2] >= 0 && values[2] < num_kv);
                        if (ok_7_2 == 0) {
                            values[2] = -1;
                        }
                        tile_idx[slot_3 * 64 + lane_0_2 * 8 + 2] = values[2];
                        int ok_7_3 = (int)(values[3] >= 0 && values[3] < num_kv);
                        if (ok_7_3 == 0) {
                            values[3] = -1;
                        }
                        tile_idx[slot_3 * 64 + lane_0_2 * 8 + 3] = values[3];
                        int ok_7_4 = (int)(values[4] >= 0 && values[4] < num_kv);
                        if (ok_7_4 == 0) {
                            values[4] = -1;
                        }
                        tile_idx[slot_3 * 64 + lane_0_2 * 8 + 4] = values[4];
                        int ok_7_5 = (int)(values[5] >= 0 && values[5] < num_kv);
                        if (ok_7_5 == 0) {
                            values[5] = -1;
                        }
                        tile_idx[slot_3 * 64 + lane_0_2 * 8 + 5] = values[5];
                        int ok_7_6 = (int)(values[6] >= 0 && values[6] < num_kv);
                        if (ok_7_6 == 0) {
                            values[6] = -1;
                        }
                        tile_idx[slot_3 * 64 + lane_0_2 * 8 + 6] = values[6];
                        int ok_7_7 = (int)(values[7] >= 0 && values[7] < num_kv);
                        if (ok_7_7 == 0) {
                            values[7] = -1;
                        }
                        tile_idx[slot_3 * 64 + lane_0_2 * 8 + 7] = values[7];
                        mbarrier_arrive(idx_full_addr + ((int)((unsigned int)i_6 % 4)) * 8);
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
