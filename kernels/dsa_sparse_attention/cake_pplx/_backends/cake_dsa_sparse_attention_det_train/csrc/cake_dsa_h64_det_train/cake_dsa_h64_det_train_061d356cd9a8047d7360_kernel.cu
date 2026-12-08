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
    #define ds_full_addr (mbar_base + 152)
    #define ds_free_addr (mbar_base + 184)
    #define dkr_full_addr (mbar_base + 216)
    #define dkr_drained_addr (mbar_base + 248)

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
    __nv_bfloat16* kr_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 197632);
    const int kr_mn_addr = smem + 197632;
    __nv_bfloat16* qr_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 197632);
    const int qr_mn_addr = smem + 197632;
    int* tile_idx = reinterpret_cast<int*>(smem_raw + 230400);
    const int tile_idx_addr = smem + 230400;
    int* blocks_word = reinterpret_cast<int*>(smem_raw + 231424);
    const int blocks_word_addr = smem + 231424;

    // Kernel setup ops
    if (warp == 17 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&q_rope))) : "memory"); }
    if (warp == 17 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&ds_in))) : "memory"); }
    if (warp == 0 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&kv_latent))) : "memory"); }
    if (warp == 0 && lane == 0) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&k_rope))) : "memory"); }

    // Mbarrier init (35 barriers at smem_raw[0..280))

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
            // ds_full: 4 barriers, init_count=1
            mbarrier_init(smem + 152, 1);
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            mbarrier_init(smem + 176, 1);
            // ds_free: 4 barriers, init_count=1
            mbarrier_init(smem + 184, 1);
            mbarrier_init(smem + 192, 1);
            mbarrier_init(smem + 200, 1);
            mbarrier_init(smem + 208, 1);
            // dkr_full: 4 barriers, init_count=1
            mbarrier_init(smem + 216, 1);
            mbarrier_init(smem + 224, 1);
            mbarrier_init(smem + 232, 1);
            mbarrier_init(smem + 240, 1);
            // dkr_drained: 4 barriers, init_count=256
            mbarrier_init(smem + 248, 256);
            mbarrier_init(smem + 256, 256);
            mbarrier_init(smem + 264, 256);
            mbarrier_init(smem + 272, 256);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 280);
    if (warp == 4) {
        int _tmem_hold = smem + 280;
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
                        unsigned int raddr = kr_mn_addr + (unsigned int)(slot * 8192);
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
                    int _stage_idx_full_1 = (int)((unsigned int)(i_1 + 1) % 4);
                    int _parity_idx_full_1 = (int)((unsigned int)(i_1 + 1) / 4 % 2);
                    mbarrier_wait_hint(idx_full_addr + (_stage_idx_full_1) * 8, _parity_idx_full_1, 10000000);
                    n_key = tile_idx[(i_1 + 1) % 4 * 64 + wg * 32 + lane_0_1];
                    mbarrier_arrive(idx_free_addr + ((int)((unsigned int)(i_1 + 1) % 4)) * 8);
                    if ((item_2 & 1) != 0 && n_key >= 0) {
                        n_er = e_rope[(long long)n_key];
                        n_et = e_lat[(long long)n_key] >> 16;
                    }
                }
                if ((item_2 & 1) != 0) {
                    float s_rope_l = 0.0f;
                    unsigned int thr_l = 4294967295u;
                    int roff_r = 0;
                    if (key_l >= 0) {
                        s_rope_l = __uint_as_float((unsigned int)(127 - er_l) << 23);
                        thr_l = (unsigned int)(127 + et_l) << 23;
                        roff_r = key_l * dkr_stride + dkr_col0;
                    }
                    unsigned int vmask = __ballot_sync(0xFFFFFFFF, key_l >= 0);
                    unsigned int thr_w;
                    asm volatile("redux.sync.min.u32 %0, %1, 0xFFFFFFFF;" : "=r"(thr_w) : "r"(thr_l));
                    int _find_first_set_0 = __ffs((int)vmask);
                    int first = _find_first_set_0 - 1 & 31;
                    int roff_rv = __shfl_sync(0xFFFFFFFF, roff_r, first);
                    if (key_l < 0) {
                        roff_r = roff_rv;
                    }
                    int _stage_dkr_full = (int)((unsigned int)i_1 % 4);
                    int _parity_dkr_full = (int)((unsigned int)i_1 / 4 % 2);
                    mbarrier_wait_hint(dkr_full_addr + (_stage_dkr_full) * 8, _parity_dkr_full, 10000000);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    alignas(8) float rk[16];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x32bx2.x16.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16], 16;"
                        : "=r"(*reinterpret_cast<uint32_t*>(&rk[0])), "=r"(*reinterpret_cast<uint32_t*>(&rk[1])), "=r"(*reinterpret_cast<uint32_t*>(&rk[2])), "=r"(*reinterpret_cast<uint32_t*>(&rk[3])), "=r"(*reinterpret_cast<uint32_t*>(&rk[4])), "=r"(*reinterpret_cast<uint32_t*>(&rk[5])), "=r"(*reinterpret_cast<uint32_t*>(&rk[6])), "=r"(*reinterpret_cast<uint32_t*>(&rk[7])), "=r"(*reinterpret_cast<uint32_t*>(&rk[8])), "=r"(*reinterpret_cast<uint32_t*>(&rk[9])), "=r"(*reinterpret_cast<uint32_t*>(&rk[10])), "=r"(*reinterpret_cast<uint32_t*>(&rk[11])), "=r"(*reinterpret_cast<uint32_t*>(&rk[12])), "=r"(*reinterpret_cast<uint32_t*>(&rk[13])), "=r"(*reinterpret_cast<uint32_t*>(&rk[14])), "=r"(*reinterpret_cast<uint32_t*>(&rk[15]))
                        : "r"(tmem_tmem + lane_base_1 + 256 + i_1 % 4 * 64 + wg * 32));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(dkr_drained_addr + ((int)((unsigned int)i_1 % 4)) * 8);
                    if (vmask != 0) {
                        float lm = 0.0f;
                        int src_c_0 = rope_hi;
                        int rr_0 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_0);
                        float sc_0 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_0);
                        int kc_0 = __shfl_sync(0xFFFFFFFF, key_l, src_c_0);
                        float y_0 = rk[0] * sc_0;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_0 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_0))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_1;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_1) : "f"(y_0));
                        float m_c_0 = ((kc_0 >= 0) ? _abs_1 : 0.0f);
                        rk[0] = m_c_0;
                        float _max_2;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_2) : "f"(lm), "f"(m_c_0));
                        lm = _max_2;
                        int src_c_1 = rope_hi + 1;
                        int rr_1 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_1);
                        float sc_1 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_1);
                        int kc_1 = __shfl_sync(0xFFFFFFFF, key_l, src_c_1);
                        float y_1 = rk[1] * sc_1;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_1 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_1))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_3;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_3) : "f"(y_1));
                        float m_c_1 = ((kc_1 >= 0) ? _abs_3 : 0.0f);
                        rk[1] = m_c_1;
                        float _max_4;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_4) : "f"(lm), "f"(m_c_1));
                        lm = _max_4;
                        int src_c_2 = rope_hi + 2;
                        int rr_2 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_2);
                        float sc_2 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_2);
                        int kc_2 = __shfl_sync(0xFFFFFFFF, key_l, src_c_2);
                        float y_2 = rk[2] * sc_2;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_2 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_2))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_5;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_5) : "f"(y_2));
                        float m_c_2 = ((kc_2 >= 0) ? _abs_5 : 0.0f);
                        rk[2] = m_c_2;
                        float _max_6;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_6) : "f"(lm), "f"(m_c_2));
                        lm = _max_6;
                        int src_c_3 = rope_hi + 3;
                        int rr_3 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_3);
                        float sc_3 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_3);
                        int kc_3 = __shfl_sync(0xFFFFFFFF, key_l, src_c_3);
                        float y_3 = rk[3] * sc_3;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_3 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_3))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_7;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_7) : "f"(y_3));
                        float m_c_3 = ((kc_3 >= 0) ? _abs_7 : 0.0f);
                        rk[3] = m_c_3;
                        float _max_8;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_8) : "f"(lm), "f"(m_c_3));
                        lm = _max_8;
                        int src_c_4 = rope_hi + 4;
                        int rr_4 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_4);
                        float sc_4 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_4);
                        int kc_4 = __shfl_sync(0xFFFFFFFF, key_l, src_c_4);
                        float y_4 = rk[4] * sc_4;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_4 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_4))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_9;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_9) : "f"(y_4));
                        float m_c_4 = ((kc_4 >= 0) ? _abs_9 : 0.0f);
                        rk[4] = m_c_4;
                        float _max_10;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_10) : "f"(lm), "f"(m_c_4));
                        lm = _max_10;
                        int src_c_5 = rope_hi + 5;
                        int rr_5 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_5);
                        float sc_5 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_5);
                        int kc_5 = __shfl_sync(0xFFFFFFFF, key_l, src_c_5);
                        float y_5 = rk[5] * sc_5;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_5 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_5))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_11;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_11) : "f"(y_5));
                        float m_c_5 = ((kc_5 >= 0) ? _abs_11 : 0.0f);
                        rk[5] = m_c_5;
                        float _max_12;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_12) : "f"(lm), "f"(m_c_5));
                        lm = _max_12;
                        int src_c_6 = rope_hi + 6;
                        int rr_6 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_6);
                        float sc_6 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_6);
                        int kc_6 = __shfl_sync(0xFFFFFFFF, key_l, src_c_6);
                        float y_6 = rk[6] * sc_6;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_6 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_6))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_13;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_13) : "f"(y_6));
                        float m_c_6 = ((kc_6 >= 0) ? _abs_13 : 0.0f);
                        rk[6] = m_c_6;
                        float _max_14;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_14) : "f"(lm), "f"(m_c_6));
                        lm = _max_14;
                        int src_c_7 = rope_hi + 7;
                        int rr_7 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_7);
                        float sc_7 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_7);
                        int kc_7 = __shfl_sync(0xFFFFFFFF, key_l, src_c_7);
                        float y_7 = rk[7] * sc_7;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_7 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_7))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_15;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_15) : "f"(y_7));
                        float m_c_7 = ((kc_7 >= 0) ? _abs_15 : 0.0f);
                        rk[7] = m_c_7;
                        float _max_16;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_16) : "f"(lm), "f"(m_c_7));
                        lm = _max_16;
                        int src_c_8 = rope_hi + 8;
                        int rr_8 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_8);
                        float sc_8 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_8);
                        int kc_8 = __shfl_sync(0xFFFFFFFF, key_l, src_c_8);
                        float y_8 = rk[8] * sc_8;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_8 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_8))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_17;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_17) : "f"(y_8));
                        float m_c_8 = ((kc_8 >= 0) ? _abs_17 : 0.0f);
                        rk[8] = m_c_8;
                        float _max_18;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_18) : "f"(lm), "f"(m_c_8));
                        lm = _max_18;
                        int src_c_9 = rope_hi + 9;
                        int rr_9 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_9);
                        float sc_9 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_9);
                        int kc_9 = __shfl_sync(0xFFFFFFFF, key_l, src_c_9);
                        float y_9 = rk[9] * sc_9;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_9 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_9))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_19;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_19) : "f"(y_9));
                        float m_c_9 = ((kc_9 >= 0) ? _abs_19 : 0.0f);
                        rk[9] = m_c_9;
                        float _max_20;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_20) : "f"(lm), "f"(m_c_9));
                        lm = _max_20;
                        int src_c_10 = rope_hi + 10;
                        int rr_10 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_10);
                        float sc_10 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_10);
                        int kc_10 = __shfl_sync(0xFFFFFFFF, key_l, src_c_10);
                        float y_10 = rk[10] * sc_10;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_10 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_10))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_21;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_21) : "f"(y_10));
                        float m_c_10 = ((kc_10 >= 0) ? _abs_21 : 0.0f);
                        rk[10] = m_c_10;
                        float _max_22;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_22) : "f"(lm), "f"(m_c_10));
                        lm = _max_22;
                        int src_c_11 = rope_hi + 11;
                        int rr_11 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_11);
                        float sc_11 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_11);
                        int kc_11 = __shfl_sync(0xFFFFFFFF, key_l, src_c_11);
                        float y_11 = rk[11] * sc_11;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_11 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_11))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_23;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_23) : "f"(y_11));
                        float m_c_11 = ((kc_11 >= 0) ? _abs_23 : 0.0f);
                        rk[11] = m_c_11;
                        float _max_24;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_24) : "f"(lm), "f"(m_c_11));
                        lm = _max_24;
                        int src_c_12 = rope_hi + 12;
                        int rr_12 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_12);
                        float sc_12 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_12);
                        int kc_12 = __shfl_sync(0xFFFFFFFF, key_l, src_c_12);
                        float y_12 = rk[12] * sc_12;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_12 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_12))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_25;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_25) : "f"(y_12));
                        float m_c_12 = ((kc_12 >= 0) ? _abs_25 : 0.0f);
                        rk[12] = m_c_12;
                        float _max_26;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_26) : "f"(lm), "f"(m_c_12));
                        lm = _max_26;
                        int src_c_13 = rope_hi + 13;
                        int rr_13 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_13);
                        float sc_13 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_13);
                        int kc_13 = __shfl_sync(0xFFFFFFFF, key_l, src_c_13);
                        float y_13 = rk[13] * sc_13;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_13 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_13))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_27;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_27) : "f"(y_13));
                        float m_c_13 = ((kc_13 >= 0) ? _abs_27 : 0.0f);
                        rk[13] = m_c_13;
                        float _max_28;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_28) : "f"(lm), "f"(m_c_13));
                        lm = _max_28;
                        int src_c_14 = rope_hi + 14;
                        int rr_14 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_14);
                        float sc_14 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_14);
                        int kc_14 = __shfl_sync(0xFFFFFFFF, key_l, src_c_14);
                        float y_14 = rk[14] * sc_14;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_14 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_14))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_29;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_29) : "f"(y_14));
                        float m_c_14 = ((kc_14 >= 0) ? _abs_29 : 0.0f);
                        rk[14] = m_c_14;
                        float _max_30;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_30) : "f"(lm), "f"(m_c_14));
                        lm = _max_30;
                        int src_c_15 = rope_hi + 15;
                        int rr_15 = __shfl_sync(0xFFFFFFFF, roff_r, src_c_15);
                        float sc_15 = __shfl_sync(0xFFFFFFFF, s_rope_l, src_c_15);
                        int kc_15 = __shfl_sync(0xFFFFFFFF, key_l, src_c_15);
                        float y_15 = rk[15] * sc_15;
                        asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.s32 [%0], %1, %2;" :: "l"((reinterpret_cast<int*>(dkr_acc) + ((long long)(rr_15 + rope_col)))), "r"(static_cast<int>(__float2int_rn(y_15))), "l"(0x14F0000000000000ULL) : "memory");
                        float _abs_31;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_31) : "f"(y_15));
                        float m_c_15 = ((kc_15 >= 0) ? _abs_31 : 0.0f);
                        rk[15] = m_c_15;
                        float _max_32;
                        asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_32) : "f"(lm), "f"(m_c_15));
                        lm = _max_32;
                        unsigned int _warp_redux_33;
                        asm volatile("redux.sync.max.u32 %0, %1, 0xFFFFFFFF;" : "=r"(_warp_redux_33) : "r"(__as_u32(lm)));
                        if (_warp_redux_33 >= thr_w) {
                            int src_c_16 = rope_hi;
                            int kc_16 = __shfl_sync(0xFFFFFFFF, key_l, src_c_16);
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
                            int kc_17 = __shfl_sync(0xFFFFFFFF, key_l, src_c_17);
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
                            int kc_18 = __shfl_sync(0xFFFFFFFF, key_l, src_c_18);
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
                            int kc_19 = __shfl_sync(0xFFFFFFFF, key_l, src_c_19);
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
                            int kc_20 = __shfl_sync(0xFFFFFFFF, key_l, src_c_20);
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
                            int kc_21 = __shfl_sync(0xFFFFFFFF, key_l, src_c_21);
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
                            int kc_22 = __shfl_sync(0xFFFFFFFF, key_l, src_c_22);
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
                            int kc_23 = __shfl_sync(0xFFFFFFFF, key_l, src_c_23);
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
                            int kc_24 = __shfl_sync(0xFFFFFFFF, key_l, src_c_24);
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
                            int kc_25 = __shfl_sync(0xFFFFFFFF, key_l, src_c_25);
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
                            int kc_26 = __shfl_sync(0xFFFFFFFF, key_l, src_c_26);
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
                            int kc_27 = __shfl_sync(0xFFFFFFFF, key_l, src_c_27);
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
                            int kc_28 = __shfl_sync(0xFFFFFFFF, key_l, src_c_28);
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
                            int kc_29 = __shfl_sync(0xFFFFFFFF, key_l, src_c_29);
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
                            int kc_30 = __shfl_sync(0xFFFFFFFF, key_l, src_c_30);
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
                            int kc_31 = __shfl_sync(0xFFFFFFFF, key_l, src_c_31);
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
                    if ((item_3 & 1) != 0) {
                        mbarrier_wait_hint(qr_full_addr, 0, 10000000);
                    }
                    #pragma unroll 1
                    for (int i_2 = 0; i_2 < blocks_2; i_2++) {
                        int slot_1 = i_2 % 4;
                        int _stage_k_full = (int)((unsigned int)i_2 % 4);
                        int _parity_k_full = (int)((unsigned int)i_2 / 4 % 2);
                        mbarrier_wait_hint(k_full_addr + (_stage_k_full) * 8, _parity_k_full, 10000000);
                        int _stage_ds_full = (int)((unsigned int)i_2 % 4);
                        int _parity_ds_full = (int)((unsigned int)i_2 / 4 % 2);
                        mbarrier_wait_hint(ds_full_addr + (_stage_ds_full) * 8, _parity_ds_full, 10000000);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_0 = (((ds_k_addr) >> 4) & 0x3FFF) + (slot_1) * 1024;
                        int _smem_desc_lo_1 = ((((klat_addr) >> 4) & 0x3FFF) | 0x2000000) + (slot_1) * 2048;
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
                        :: "r"(_smem_desc_lo_0), "r"(_smem_desc_lo_1), "r"(tmem_tmem), "r"(((i_2 == 0) ? 0 : 1)) : "memory");
                        if ((item_3 & 1) == 0) {
                            int _smem_desc_lo_2 = (((ds_k_addr) >> 4) & 0x3FFF) + (slot_1) * 1024;
                            int _smem_desc_lo_3 = ((((kr_mn_addr) >> 4) & 0x3FFF) | 0x2000000) + (slot_1) * 512;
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
                        :: "r"(_smem_desc_lo_2), "r"(_smem_desc_lo_3), "r"((tmem_tmem + (256))), "r"(((i_2 == 0) ? 0 : 1)) : "memory");
                        }
                        tcgen05_commit(k_free_addr + ((int)((unsigned int)i_2 % 4)) * 8);
                        if ((item_3 & 1) != 0) {
                            int _stage_dkr_drained = (int)((unsigned int)i_2 % 4);
                            int _parity_dkr_drained = (int)((unsigned int)i_2 / 4 % 2) ^ 1;
                            mbarrier_wait_hint(dkr_drained_addr + (_stage_dkr_drained) * 8, _parity_dkr_drained, 10000000);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _smem_desc_lo_4 = (((qr_mn_addr) >> 4) & 0x3FFF) | 0x4000000;
                            int _smem_desc_lo_5 = ((((ds_mn_addr) >> 4) & 0x3FFF) | 0x4000000) + (slot_1) * 1024;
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
                        :: "r"(_smem_desc_lo_4), "r"(_smem_desc_lo_5), "r"((tmem_tmem + (256 + 64 * (i_2 % 4)))), "r"(0) : "memory");
                            tcgen05_commit(dkr_full_addr + ((int)((unsigned int)i_2 % 4)) * 8);
                        }
                        tcgen05_commit(ds_free_addr + ((int)((unsigned int)i_2 % 4)) * 8);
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
                    if ((item_4 & 1) != 0) {
                        tma_3d_gmem2smem(qr_mn_addr, (&q_rope), 0, 0, num_queries - 1 - (item_4 >> 1), qr_full_addr);
                        mbarrier_arrive_expect_tx(qr_full_addr, 16384);
                    }
                    #pragma unroll 1
                    for (int i_3 = 0; i_3 < blocks_3; i_3++) {
                        int n = blocks_3 - 1 - i_3;
                        int _stage_ds_free = (int)((unsigned int)i_3 % 4);
                        int _parity_ds_free = (int)((unsigned int)i_3 / 4 % 2) ^ 1;
                        mbarrier_wait_hint(ds_free_addr + (_stage_ds_free) * 8, _parity_ds_free, 10000000);
                        mbarrier_arrive_expect_tx(ds_full_addr + ((int)((unsigned int)i_3 % 4)) * 8, 16384);
                        tma_3d_gmem2smem(ds_k_addr + (unsigned int)(i_3 % 4 * 16384), (&ds_in), n * 64, 0, num_queries - 1 - (item_4 >> 1), ds_full_addr + ((int)((unsigned int)i_3 % 4)) * 8);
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
                    int _max_8_1 = (((last_valid + 64) / 64) > (1) ? ((last_valid + 64) / 64) : (1));
                    blocks_word[0] = _max_8_1;
                    mbarrier_arrive(blocks_ready_addr);
                }
                __syncwarp();
                int blocks_4 = blocks_word[0];
                if (lane_0_2 < 8) {
                    #pragma unroll 1
                    for (int i_4 = 0; i_4 < blocks_4; i_4++) {
                        int n_1 = blocks_4 - 1 - i_4;
                        int slot_2 = i_4 % 4;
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
                        int _stage_idx_free = (int)((unsigned int)i_4 % 4);
                        int _parity_idx_free = (int)((unsigned int)i_4 / 4 % 2) ^ 1;
                        mbarrier_wait_hint(idx_free_addr + (_stage_idx_free) * 8, _parity_idx_free, 10000000);
                        int ok_7_0 = (int)(values[0] >= 0 && values[0] < num_kv);
                        if (ok_7_0 == 0) {
                            values[0] = -1;
                        }
                        tile_idx[slot_2 * 64 + lane_0_2 * 8] = values[0];
                        int ok_7_1 = (int)(values[1] >= 0 && values[1] < num_kv);
                        if (ok_7_1 == 0) {
                            values[1] = -1;
                        }
                        tile_idx[slot_2 * 64 + lane_0_2 * 8 + 1] = values[1];
                        int ok_7_2 = (int)(values[2] >= 0 && values[2] < num_kv);
                        if (ok_7_2 == 0) {
                            values[2] = -1;
                        }
                        tile_idx[slot_2 * 64 + lane_0_2 * 8 + 2] = values[2];
                        int ok_7_3 = (int)(values[3] >= 0 && values[3] < num_kv);
                        if (ok_7_3 == 0) {
                            values[3] = -1;
                        }
                        tile_idx[slot_2 * 64 + lane_0_2 * 8 + 3] = values[3];
                        int ok_7_4 = (int)(values[4] >= 0 && values[4] < num_kv);
                        if (ok_7_4 == 0) {
                            values[4] = -1;
                        }
                        tile_idx[slot_2 * 64 + lane_0_2 * 8 + 4] = values[4];
                        int ok_7_5 = (int)(values[5] >= 0 && values[5] < num_kv);
                        if (ok_7_5 == 0) {
                            values[5] = -1;
                        }
                        tile_idx[slot_2 * 64 + lane_0_2 * 8 + 5] = values[5];
                        int ok_7_6 = (int)(values[6] >= 0 && values[6] < num_kv);
                        if (ok_7_6 == 0) {
                            values[6] = -1;
                        }
                        tile_idx[slot_2 * 64 + lane_0_2 * 8 + 6] = values[6];
                        int ok_7_7 = (int)(values[7] >= 0 && values[7] < num_kv);
                        if (ok_7_7 == 0) {
                            values[7] = -1;
                        }
                        tile_idx[slot_2 * 64 + lane_0_2 * 8 + 7] = values[7];
                        mbarrier_arrive(idx_full_addr + ((int)((unsigned int)i_4 % 4)) * 8);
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
