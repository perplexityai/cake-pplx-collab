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


__device__ __forceinline__ float approx_exp2_noftz(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}


__device__ __forceinline__ float2 add_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 sub_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("sub.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.f32x2 %0, %1, %2;"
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




__device__ __forceinline__ void tma_3d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z),
           "r"(mbar_addr) : "memory");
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

__device__ __forceinline__ __nv_bfloat162 __as_bf16x2(unsigned int v) {
    __nv_bfloat162_raw raw;
    raw.x = static_cast<unsigned short>(v);
    raw.y = static_cast<unsigned short>(v >> 16);
    return __nv_bfloat162(raw);
}

__device__ __forceinline__ float2 cake_bf16x2_to_f32x2(__nv_bfloat162 v) {
    const unsigned int w = *reinterpret_cast<const unsigned int*>(&v);
    return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}

extern "C" {

__global__ __launch_bounds__(320) __cluster_dims__(2,1,1) void
kernel_cake_situ_glu_mlp_det_train_ed2fd9f71345f30af9d8(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, const __grid_constant__ CUtensorMap GATE, const __grid_constant__ CUtensorMap UP, __nv_bfloat16* __restrict__ d_gate, __nv_bfloat16* __restrict__ d_up, __nv_bfloat16* __restrict__ dh_out, int rows, int width, int m_tiles, int n_tiles, int group_m, int promo_code, int k_iters, int num_cluster_tiles, int store_dh, long long d_gate_stride, long long d_up_stride, long long dh_stride, float beta, float lb, float k1, float k2)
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
    #define mma_done_addr (mbar_base + 56)
    #define mainloop_done_addr (mbar_base + 112)
    #define epilogue_done_addr (mbar_base + 128)
    #define work_full_addr (mbar_base + 144)
    #define work_empty_addr (mbar_base + 176)
    #define gu_full_addr (mbar_base + 208)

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
    __nv_bfloat16* smem_b = reinterpret_cast<__nv_bfloat16*>(smem_raw + 17408);
    const int smem_b_addr = smem + 17408;
    unsigned int* work_response = reinterpret_cast<unsigned int*>(smem_raw + 230400);
    const int work_response_addr = smem + 230400;
    __nv_bfloat16* smem_gu = reinterpret_cast<__nv_bfloat16*>(smem_raw + 231424);
    const int smem_gu_addr = smem + 231424;

    // Kernel setup ops
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    // Mbarrier init (28 barriers at smem_raw[0..224))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'tma_pipe' ---
            // tma_full: 7 barriers, init_count=2
            mbarrier_init(smem + 0, 2);
            mbarrier_init(smem + 8, 2);
            mbarrier_init(smem + 16, 2);
            mbarrier_init(smem + 24, 2);
            mbarrier_init(smem + 32, 2);
            mbarrier_init(smem + 40, 2);
            mbarrier_init(smem + 48, 2);
            // mma_done: 7 barriers, init_count=1
            mbarrier_init(smem + 56, 1);
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            // --- pipeline 'mainloop_pipe' ---
            // mainloop_done: 2 barriers, init_count=1
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            // epilogue_done: 2 barriers, init_count=16
            mbarrier_init(smem + 128, 16);
            mbarrier_init(smem + 136, 16);
            // --- pipeline 'work_pipe' ---
            // work_full: 4 barriers, init_count=1
            mbarrier_init(smem + 144, 1);
            mbarrier_init(smem + 152, 1);
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            // work_empty: 4 barriers, init_count=546
            mbarrier_init(smem + 176, 546);
            mbarrier_init(smem + 184, 546);
            mbarrier_init(smem + 192, 546);
            mbarrier_init(smem + 200, 546);
            // --- pipeline 'gu_pipe' ---
            // gu_full: 2 barriers, init_count=1
            mbarrier_init(smem + 208, 1);
            mbarrier_init(smem + 216, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 224);
    if (warp == 1) {
        int _tmem_hold = smem + 224;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_accum = taddr;

    // ---- Role: load ----
    if (warp == 0) {
        { // load_main
            unsigned int load_stage = 0;
            unsigned int work_stage = 0;
            unsigned int _phase_work_empty = 1;
            unsigned int _phase_mma_done = 1;
            unsigned int _phase_work_full = 0;
            if (elect_sync()) {
                unsigned int this_bid = bid;
                #pragma unroll 1
                for (unsigned int _tile_iter = 0; _tile_iter < num_cluster_tiles; _tile_iter++) {
                    if (cta_rank == 0) {
                        mbarrier_wait_cluster_hint(work_empty_addr + (work_stage) * 8, _phase_work_empty, 10000000);
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                            "}"
                            :: "r"(work_full_addr + (work_stage) * 8), "r"(0), "r"((uint32_t)(16)) : "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                            "}"
                            :: "r"(work_full_addr + (work_stage) * 8), "r"(1), "r"((uint32_t)(16)) : "memory");
                        asm volatile(
                            "fence.proxy.async.shared::cta;\n\t"
                            "clusterlaunchcontrol.try_cancel.async.shared::cta"
                                ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                                " [%0], [%1];"
                            :: "r"(work_response_addr + work_stage * 16 + 0 * 16), "r"(work_full_addr + work_stage * 8)
                            : "memory");
                    }
                    int tiles_per_l = m_tiles * n_tiles;
                    int tiles_per_group = group_m * n_tiles;
                    int head = (int)this_bid / tiles_per_l;
                    int rem = (int)this_bid - head * tiles_per_l;
                    int group = rem / tiles_per_group;
                    int first_m = group * group_m;
                    int remaining = ((m_tiles - first_m) > (1) ? (m_tiles - first_m) : (1));
                    int group_size = ((remaining >= group_m) ? group_m : remaining);
                    int local = rem % tiles_per_group;
                    int bid_m = first_m + local % group_size;
                    int bid_n = local / group_size;
                    int off_m = bid_m * 128;
                    int off_n = bid_n * 256;
                    int b_col = off_n + cta_rank * 128;
                    #pragma unroll 1
                    for (int iter_k = 0; iter_k < k_iters; iter_k++) {
                        mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
                        int k0 = iter_k * 64;
                        #pragma unroll
                        for (int r = 0; r < 1; r++) {
                            tma_3d_gmem2smem_cta2(smem_a_addr + load_stage * 32768 + (unsigned int)(r * 16384), (&A), k0, off_m + 128 * r, head, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        }
                        #pragma unroll
                        for (int p = 0; p < 2; p++) {
                            #pragma unroll
                            for (int kh = 0; kh < 1; kh++) {
                                tma_3d_gmem2smem_cta2(smem_b_addr + load_stage * 32768 + (unsigned int)(p * 8192 + kh * 8192), (&B), b_col + 64 * p, k0 + 64 * kh, head, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                            }
                        }
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(32768)) : "memory");
                        load_stage += 1;
                        if (load_stage == 7) { load_stage = 0; _phase_mma_done ^= 1; }
                    }
                    mbarrier_wait(work_full_addr + (work_stage) * 8, _phase_work_full);
                    uint32_t clc_valid = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %0, 1, 0, p1;\n\t"
                        "}\n"
                        : "=r"(clc_valid)
                        : "r"(work_response_addr + work_stage * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_ctaid = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_ctaid)
                        : "r"(work_response_addr + work_stage * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (work_stage) * 8), "r"(0) : "memory");
                    work_stage += 1;
                    if (work_stage == 4) { work_stage = 0; _phase_work_empty ^= 1; _phase_work_full ^= 1; }
                    if (clc_valid == 0) {
                        break;
                    }
                    this_bid = clc_ctaid + (unsigned int)cta_rank;
                }
                #pragma unroll
                for (int _xs = 0; _xs < 7; _xs++) {
                    mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
                    load_stage += 1;
                    if (load_stage == 7) { load_stage = 0; _phase_mma_done ^= 1; }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            unsigned int mma_tma_stage = 0;
            unsigned int mma_epi_stage = 0;
            unsigned int work_stage_1 = 0;
            unsigned int _phase_epilogue_done = 1;
            unsigned int _phase_tma_full = 0;
            unsigned int _phase_work_full_1 = 0;
            if (cta_rank == 0) {
                unsigned int this_bid_1 = bid;
                #pragma unroll 1
                for (unsigned int _tile_iter_1 = 0; _tile_iter_1 < num_cluster_tiles; _tile_iter_1++) {
                    mbarrier_wait(epilogue_done_addr + (mma_epi_stage) * 8, _phase_epilogue_done);
                    #pragma unroll 1
                    for (int iter_k_1 = 0; iter_k_1 < k_iters; iter_k_1++) {
                        mbarrier_wait(tma_full_addr + (mma_tma_stage) * 8, _phase_tma_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int init_flag = ((iter_k_1 == 0) ? 1 : 0);
                        int _mma_a_lo_0 = (((smem_a_addr) >> 4) & 0x7FFF) + (mma_tma_stage) * 2048;
                        int _mma_b_lo_0 = ((((smem_b_addr) >> 4) & 0x7FFF) | 0x2000000) + (mma_tma_stage) * 2048;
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
                    "mov.b32 id, 272696464;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_0), "r"(_mma_b_lo_0), "r"((tmem_accum + (mma_epi_stage * 256))), "r"(((init_flag) ? 0 : 1)) : "memory");
                        elect_commit_cg2_multicast(mma_done_addr + (mma_tma_stage) * 8, (uint16_t)(3));
                        mma_tma_stage += 1;
                        if (mma_tma_stage == 7) { mma_tma_stage = 0; _phase_tma_full ^= 1; }
                    }
                    elect_commit_cg2_multicast(mainloop_done_addr + (mma_epi_stage) * 8, (uint16_t)(3));
                    mma_epi_stage += 1;
                    if (mma_epi_stage == 2) { mma_epi_stage = 0; _phase_epilogue_done ^= 1; }
                    mbarrier_wait(work_full_addr + (work_stage_1) * 8, _phase_work_full_1);
                    uint32_t clc_valid_1 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %0, 1, 0, p1;\n\t"
                        "}\n"
                        : "=r"(clc_valid_1)
                        : "r"(work_response_addr + work_stage_1 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_ctaid_1 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_ctaid_1)
                        : "r"(work_response_addr + work_stage_1 * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (work_stage_1) * 8), "r"(0) : "memory");
                    work_stage_1 += 1;
                    if (work_stage_1 == 4) { work_stage_1 = 0; _phase_work_full_1 ^= 1; }
                    if (clc_valid_1 == 0) {
                        break;
                    }
                    this_bid_1 = clc_ctaid_1 + (unsigned int)cta_rank;
                }
            }
        }
    }
    // ---- Role: epilogue ----
    if (warp >= 2 && warp <= 9) {
        { // epilogue_main
            unsigned int epi_stage = 0;
            unsigned int work_stage_2 = 0;
            unsigned int gu_stage = 0;
            const int epi_warp = warp % 4;
            const int part = (warp - 2) / 4;
            const int row_half = 0;
            const int col_part = part;
            const int warp_row0 = row_half * 128 + epi_warp * 32;
            const int slice_col0 = col_part * 128;
            const int tmem_col0 = col_part * 128;
            const int local_row = warp_row0 + lane;
            float cg = k1 * 0.6931472f;
            float cu = k2 * 0.6931472f;
            float nb = -beta;
            float nl = -lb;
            float sdb = beta * 0.99999905f;
            float sdl = lb * 0.99999905f;
            unsigned int _phase_mainloop_done = 0;
            unsigned int _phase_gu_full = 0;
            unsigned int _phase_work_full_2 = 0;
            if (beta == 4.0f) {
                unsigned int this_bid_2 = bid;
                #pragma unroll 1
                for (unsigned int _tile_iter_2 = 0; _tile_iter_2 < num_cluster_tiles; _tile_iter_2++) {
                    int tiles_per_l_1 = m_tiles * n_tiles;
                    int tiles_per_group_1 = group_m * n_tiles;
                    int head_1 = (int)this_bid_2 / tiles_per_l_1;
                    int rem_1 = (int)this_bid_2 - head_1 * tiles_per_l_1;
                    int group_1 = rem_1 / tiles_per_group_1;
                    int first_m_1 = group_1 * group_m;
                    int remaining_1 = ((m_tiles - first_m_1) > (1) ? (m_tiles - first_m_1) : (1));
                    int group_size_1 = ((remaining_1 >= group_m) ? group_m : remaining_1);
                    int local_1 = rem_1 % tiles_per_group_1;
                    int bid_m_1 = first_m_1 + local_1 % group_size_1;
                    int bid_n_1 = local_1 / group_size_1;
                    int off_m_1 = bid_m_1 * 128;
                    int off_n_1 = bid_n_1 * 256;
                    int global_row = off_m_1 + local_row;
                    int lane_addr = taddr + (unsigned int)(epi_warp * 32 << 16) + epi_stage * 256 + (unsigned int)(row_half * 256) + (unsigned int)tmem_col0;
                    long long col = (long long)(off_n_1 + slice_col0);
                    long long row = (long long)global_row;
                    long long dgoff = row * d_gate_stride + col;
                    long long duoff = row * d_up_stride + col;
                    int mis_dg = (int)((unsigned long long)(d_gate + dgoff) & 31ull);
                    int mis_du = (int)((unsigned long long)(d_up + duoff) & 31ull);
                    alignas(8) unsigned int g0[8];
                    alignas(8) unsigned int u0[8];
                    unsigned int gate_box_addr = smem_gu_addr + (unsigned int)(col_part * 16384);
                    unsigned int up_box_addr = smem_gu_addr + (unsigned int)(32768 + col_part * 16384);
                    if (warp == 2) {
                        if (elect_sync()) {
                            tma_3d_gmem2smem(smem_gu_addr + 0, (&GATE), off_n_1, off_m_1, head_1, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 32768, (&UP), off_n_1, off_m_1, head_1, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 16384, (&GATE), off_n_1 + 128, off_m_1, head_1, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 49152, (&UP), off_n_1 + 128, off_m_1, head_1, gu_full_addr + (gu_stage) * 8);
                            mbarrier_arrive_expect_tx(gu_full_addr + (gu_stage) * 8, 65536);
                        }
                    }
                    mbarrier_wait(mainloop_done_addr + (epi_stage) * 8, _phase_mainloop_done);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    mbarrier_wait(gu_full_addr + (gu_stage) * 8, _phase_gu_full);
                    gu_stage += 1;
                    if (gu_stage == 2) { gu_stage = 0; _phase_gu_full ^= 1; }
                    #pragma unroll 1
                    for (int k_0 = 0; k_0 < 4; k_0++) {
                        int c_off = k_0 * 16;
                        alignas(8) float acc[16];
                        tmem_ld_x16(&acc[0], lane_addr + c_off);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        alignas(8) unsigned int dw[8];
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
                            dw[_lp] = *(uint32_t*)&_bf2;
                        }
                        int col16_0 = 2 * k_0;
                        unsigned int boff_0 = (unsigned int)(local_row * 128 + ((col16_0 ^ local_row & 7) << 4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&g0[0])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(0) + 3]))
                            : "r"(gate_box_addr + boff_0));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&u0[0])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(0) + 3]))
                            : "r"(up_box_addr + boff_0));
                        int col16_1 = 2 * k_0 + 1;
                        unsigned int boff_1 = (unsigned int)(local_row * 128 + ((col16_1 ^ local_row & 7) << 4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&g0[4])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(4) + 3]))
                            : "r"(gate_box_addr + boff_1));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&u0[4])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(4) + 3]))
                            : "r"(up_box_addr + boff_1));
                        if (global_row < rows) {
                            if (store_dh != 0) {
                                long long dhoff = row * dh_stride + col;
                                int mis_dh = (int)((unsigned long long)(dh_out + dhoff) & 31ull);
                                if (mis_dh == 0) {
                                    {
                                        const unsigned* _raw_stv8_0 = reinterpret_cast<const unsigned*>(dw);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(dh_out + (dhoff + (long long)c_off))), "r"(_raw_stv8_0[0]), "r"(_raw_stv8_0[1]), "r"(_raw_stv8_0[2]), "r"(_raw_stv8_0[3]), "r"(_raw_stv8_0[4]), "r"(_raw_stv8_0[5]), "r"(_raw_stv8_0[6]), "r"(_raw_stv8_0[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(dh_out + (dhoff + (long long)c_off))[0] = reinterpret_cast<int4*>(dw)[0];
                                    reinterpret_cast<int4*>(dh_out + (dhoff + (long long)c_off + 8ll))[0] = reinterpret_cast<int4*>(dw + (4))[0];
                                }
                            }
                        }
                        float2 x_0 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[0]));
                        float2 v_0 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[0]));
                        float2 d_0 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[0]));
                        float _abs_1;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_1) : "f"(x_0.x));
                        float _abs_2;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_2) : "f"(x_0.y));
                        float2 ax_0 = make_float2(_abs_1, _abs_2);
                        float _abs_3;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_3) : "f"(v_0.x));
                        float _abs_4;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_4) : "f"(v_0.y));
                        float2 av_0 = make_float2(_abs_3, _abs_4);
                        float2 _f32x2_mul_b_5 = make_float2(k1, k1);
                        float2 te;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te) : "l"(*(const unsigned long long*)&ax_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_5));
                        float2 _f32x2_mul_b_6 = make_float2(k2, k2);
                        float2 tw;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw) : "l"(*(const unsigned long long*)&av_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_6));
                        float _exp2_7 = approx_exp2(te.x);
                        float _exp2_8 = approx_exp2(te.y);
                        float2 e = make_float2(_exp2_7, _exp2_8);
                        float _exp2_9 = approx_exp2(tw.x);
                        float _exp2_10 = approx_exp2(tw.y);
                        float2 w = make_float2(_exp2_9, _exp2_10);
                        float2 p_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_1) : "l"(*(const unsigned long long*)&e), "l"(*(const unsigned long long*)&e));
                        float2 d1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e);
                        float2 d2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_1);
                        float2 dw_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w);
                        float2 ng = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e);
                        float2 nu = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w);
                        float _abs_11;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_11) : "f"(x_0.x));
                        float _abs_12;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_12) : "f"(x_0.y));
                        float2 ax = make_float2(_abs_11, _abs_12);
                        float _abs_13;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_13) : "f"(v_0.x));
                        float _abs_14;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_14) : "f"(v_0.y));
                        float2 av = make_float2(_abs_13, _abs_14);
                        float2 d12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12) : "l"(*(const unsigned long long*)&d1), "l"(*(const unsigned long long*)&d2));
                        float both = approx_rcp(mul_f32x2_noftz(d12, dw_0).x * mul_f32x2_noftz(d12, dw_0).y);
                        float2 _f32x2_mul_a_15 = make_float2(mul_f32x2_noftz(d12, dw_0).y, mul_f32x2_noftz(d12, dw_0).x);
                        float2 _f32x2_mul_b_16 = make_float2(both, both);
                        float2 r_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_16));
                        float2 r_1 = r_0;
                        float2 _f32x2_mul_b_17 = mul_f32x2_noftz(r_1, r_1);
                        float2 m1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1) : "l"(*(const unsigned long long*)&d_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_17));
                        float2 _f32x2_mul_b_18 = fma_f32x2_rn_noftz(ax, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near) : "l"(*(const unsigned long long*)&ax), "l"(*(const unsigned long long*)&_f32x2_mul_b_18));
                        float2 far = fma_f32x2_rn_noftz(e, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo = __as_u32(make_float2(max_noftz(near.x, far.x), max_noftz(near.y, far.y)).x) | __as_u32(x_0.x) & 2147483648u;
                        unsigned int hi = __as_u32(make_float2(max_noftz(near.x, far.x), max_noftz(near.y, far.y)).y) | __as_u32(x_0.y) & 2147483648u;
                        float2 bng = make_float2(__uint_as_float(lo), __uint_as_float(hi));
                        float2 _f32x2_mul_b_19 = fma_f32x2_rn_noftz(av, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_0) : "l"(*(const unsigned long long*)&av), "l"(*(const unsigned long long*)&_f32x2_mul_b_19));
                        float2 far_0 = fma_f32x2_rn_noftz(w, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_0 = __as_u32(make_float2(max_noftz(near_0.x, far_0.x), max_noftz(near_0.y, far_0.y)).x) | __as_u32(v_0.x) & 2147483648u;
                        unsigned int hi_0 = __as_u32(make_float2(max_noftz(near_0.x, far_0.x), max_noftz(near_0.y, far_0.y)).y) | __as_u32(v_0.y) & 2147483648u;
                        float2 lnu = make_float2(__uint_as_float(lo_0), __uint_as_float(hi_0));
                        float2 q = make_float2(((x_0.x < 0.0f) ? 1.0f : p_1.x), ((x_0.y < 0.0f) ? 1.0f : p_1.y));
                        float2 post = make_float2(((x_0.x < 0.0f) ? p_1.x : 1.0f), ((x_0.y < 0.0f) ? p_1.y : 1.0f));
                        float2 inner = fma_f32x2_rn_noftz(bng, mul_f32x2_noftz(d1, q), mul_f32x2_noftz(mul_f32x2_noftz(e, make_float2(4.0f, 4.0f)), d2));
                        float2 _f32x2_mul_a_20 = mul_f32x2_noftz(mul_f32x2_noftz(m1, lnu), mul_f32x2_noftz(dw_0, inner));
                        float2 dg;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg) : "l"(*(const unsigned long long*)&_f32x2_mul_a_20), "l"(*(const unsigned long long*)&post));
                        float2 _f32x2_mul_a_21 = mul_f32x2_noftz(mul_f32x2_noftz(m1, bng), mul_f32x2_noftz(mul_f32x2_noftz(w, make_float2(4.0f, 4.0f)), d12));
                        float2 du;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du) : "l"(*(const unsigned long long*)&_f32x2_mul_a_21), "l"(*(const unsigned long long*)&post));
                        g0[0] = __as_u32(__float22bfloat162_rn(dg));
                        u0[0] = __as_u32(__float22bfloat162_rn(du));
                        float2 x_1 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[1]));
                        float2 v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[1]));
                        float2 d_1 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[1]));
                        float _abs_22;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_22) : "f"(x_1.x));
                        float _abs_23;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_23) : "f"(x_1.y));
                        float2 ax_1 = make_float2(_abs_22, _abs_23);
                        float _abs_24;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_24) : "f"(v_1.x));
                        float _abs_25;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_25) : "f"(v_1.y));
                        float2 av_1 = make_float2(_abs_24, _abs_25);
                        float2 _f32x2_mul_b_26 = make_float2(k1, k1);
                        float2 te_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_0) : "l"(*(const unsigned long long*)&ax_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_26));
                        float2 _f32x2_mul_b_27 = make_float2(k2, k2);
                        float2 tw_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_0) : "l"(*(const unsigned long long*)&av_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_27));
                        float _exp2_28 = approx_exp2(te_0.x);
                        float _exp2_29 = approx_exp2(te_0.y);
                        float2 e_0 = make_float2(_exp2_28, _exp2_29);
                        float _exp2_30 = approx_exp2(tw_0.x);
                        float _exp2_31 = approx_exp2(tw_0.y);
                        float2 w_0 = make_float2(_exp2_30, _exp2_31);
                        float2 p_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_0) : "l"(*(const unsigned long long*)&e_0), "l"(*(const unsigned long long*)&e_0));
                        float2 d1_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_0);
                        float2 d2_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_0);
                        float2 dw_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_0);
                        float2 ng_0 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_0);
                        float2 nu_0 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_0);
                        float _abs_32;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_32) : "f"(x_1.x));
                        float _abs_33;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_33) : "f"(x_1.y));
                        float2 ax_2 = make_float2(_abs_32, _abs_33);
                        float _abs_34;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_34) : "f"(v_1.x));
                        float _abs_35;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_35) : "f"(v_1.y));
                        float2 av_2 = make_float2(_abs_34, _abs_35);
                        float2 d12_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_0) : "l"(*(const unsigned long long*)&d1_0), "l"(*(const unsigned long long*)&d2_0));
                        float both_0 = approx_rcp(mul_f32x2_noftz(d12_0, dw_1).x * mul_f32x2_noftz(d12_0, dw_1).y);
                        float2 _f32x2_mul_a_36 = make_float2(mul_f32x2_noftz(d12_0, dw_1).y, mul_f32x2_noftz(d12_0, dw_1).x);
                        float2 _f32x2_mul_b_37 = make_float2(both_0, both_0);
                        float2 r_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_36), "l"(*(const unsigned long long*)&_f32x2_mul_b_37));
                        float2 r_1_1 = r_2;
                        float2 _f32x2_mul_b_38 = mul_f32x2_noftz(r_1_1, r_1_1);
                        float2 m1_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_0) : "l"(*(const unsigned long long*)&d_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_38));
                        float2 _f32x2_mul_b_39 = fma_f32x2_rn_noftz(ax_2, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_1) : "l"(*(const unsigned long long*)&ax_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_39));
                        float2 far_1 = fma_f32x2_rn_noftz(e_0, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_1 = __as_u32(make_float2(max_noftz(near_1.x, far_1.x), max_noftz(near_1.y, far_1.y)).x) | __as_u32(x_1.x) & 2147483648u;
                        unsigned int hi_1 = __as_u32(make_float2(max_noftz(near_1.x, far_1.x), max_noftz(near_1.y, far_1.y)).y) | __as_u32(x_1.y) & 2147483648u;
                        float2 bng_0 = make_float2(__uint_as_float(lo_1), __uint_as_float(hi_1));
                        float2 _f32x2_mul_b_40 = fma_f32x2_rn_noftz(av_2, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_2) : "l"(*(const unsigned long long*)&av_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_40));
                        float2 far_2 = fma_f32x2_rn_noftz(w_0, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_2 = __as_u32(make_float2(max_noftz(near_2.x, far_2.x), max_noftz(near_2.y, far_2.y)).x) | __as_u32(v_1.x) & 2147483648u;
                        unsigned int hi_2 = __as_u32(make_float2(max_noftz(near_2.x, far_2.x), max_noftz(near_2.y, far_2.y)).y) | __as_u32(v_1.y) & 2147483648u;
                        float2 lnu_0 = make_float2(__uint_as_float(lo_2), __uint_as_float(hi_2));
                        float2 q_0 = make_float2(((x_1.x < 0.0f) ? 1.0f : p_0.x), ((x_1.y < 0.0f) ? 1.0f : p_0.y));
                        float2 post_0 = make_float2(((x_1.x < 0.0f) ? p_0.x : 1.0f), ((x_1.y < 0.0f) ? p_0.y : 1.0f));
                        float2 inner_0 = fma_f32x2_rn_noftz(bng_0, mul_f32x2_noftz(d1_0, q_0), mul_f32x2_noftz(mul_f32x2_noftz(e_0, make_float2(4.0f, 4.0f)), d2_0));
                        float2 _f32x2_mul_a_41 = mul_f32x2_noftz(mul_f32x2_noftz(m1_0, lnu_0), mul_f32x2_noftz(dw_1, inner_0));
                        float2 dg_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_41), "l"(*(const unsigned long long*)&post_0));
                        float2 _f32x2_mul_a_42 = mul_f32x2_noftz(mul_f32x2_noftz(m1_0, bng_0), mul_f32x2_noftz(mul_f32x2_noftz(w_0, make_float2(4.0f, 4.0f)), d12_0));
                        float2 du_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_42), "l"(*(const unsigned long long*)&post_0));
                        g0[1] = __as_u32(__float22bfloat162_rn(dg_0));
                        u0[1] = __as_u32(__float22bfloat162_rn(du_0));
                        float2 x_2 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[2]));
                        float2 v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[2]));
                        float2 d_2 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[2]));
                        float _abs_43;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_43) : "f"(x_2.x));
                        float _abs_44;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_44) : "f"(x_2.y));
                        float2 ax_3 = make_float2(_abs_43, _abs_44);
                        float _abs_45;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_45) : "f"(v_2.x));
                        float _abs_46;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_46) : "f"(v_2.y));
                        float2 av_3 = make_float2(_abs_45, _abs_46);
                        float2 _f32x2_mul_b_47 = make_float2(k1, k1);
                        float2 te_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_1) : "l"(*(const unsigned long long*)&ax_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_47));
                        float2 _f32x2_mul_b_48 = make_float2(k2, k2);
                        float2 tw_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_1) : "l"(*(const unsigned long long*)&av_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_48));
                        float _exp2_49 = approx_exp2(te_1.x);
                        float _exp2_50 = approx_exp2(te_1.y);
                        float2 e_1 = make_float2(_exp2_49, _exp2_50);
                        float _exp2_51 = approx_exp2(tw_1.x);
                        float _exp2_52 = approx_exp2(tw_1.y);
                        float2 w_1 = make_float2(_exp2_51, _exp2_52);
                        float2 p_1_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_1_1) : "l"(*(const unsigned long long*)&e_1), "l"(*(const unsigned long long*)&e_1));
                        float2 d1_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_1);
                        float2 d2_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_1_1);
                        float2 dw_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_1);
                        float2 ng_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_1);
                        float2 nu_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_1);
                        float _abs_53;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_53) : "f"(x_2.x));
                        float _abs_54;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_54) : "f"(x_2.y));
                        float2 ax_4 = make_float2(_abs_53, _abs_54);
                        float _abs_55;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_55) : "f"(v_2.x));
                        float _abs_56;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_56) : "f"(v_2.y));
                        float2 av_4 = make_float2(_abs_55, _abs_56);
                        float2 d12_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_1) : "l"(*(const unsigned long long*)&d1_1), "l"(*(const unsigned long long*)&d2_1));
                        float both_1 = approx_rcp(mul_f32x2_noftz(d12_1, dw_2).x * mul_f32x2_noftz(d12_1, dw_2).y);
                        float2 _f32x2_mul_a_57 = make_float2(mul_f32x2_noftz(d12_1, dw_2).y, mul_f32x2_noftz(d12_1, dw_2).x);
                        float2 _f32x2_mul_b_58 = make_float2(both_1, both_1);
                        float2 r_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_57), "l"(*(const unsigned long long*)&_f32x2_mul_b_58));
                        float2 r_3 = r_4;
                        float2 _f32x2_mul_b_59 = mul_f32x2_noftz(r_3, r_3);
                        float2 m1_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_1) : "l"(*(const unsigned long long*)&d_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_59));
                        float2 _f32x2_mul_b_60 = fma_f32x2_rn_noftz(ax_4, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_3) : "l"(*(const unsigned long long*)&ax_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_60));
                        float2 far_3 = fma_f32x2_rn_noftz(e_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_3 = __as_u32(make_float2(max_noftz(near_3.x, far_3.x), max_noftz(near_3.y, far_3.y)).x) | __as_u32(x_2.x) & 2147483648u;
                        unsigned int hi_3 = __as_u32(make_float2(max_noftz(near_3.x, far_3.x), max_noftz(near_3.y, far_3.y)).y) | __as_u32(x_2.y) & 2147483648u;
                        float2 bng_1 = make_float2(__uint_as_float(lo_3), __uint_as_float(hi_3));
                        float2 _f32x2_mul_b_61 = fma_f32x2_rn_noftz(av_4, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_4) : "l"(*(const unsigned long long*)&av_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_61));
                        float2 far_4 = fma_f32x2_rn_noftz(w_1, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_4 = __as_u32(make_float2(max_noftz(near_4.x, far_4.x), max_noftz(near_4.y, far_4.y)).x) | __as_u32(v_2.x) & 2147483648u;
                        unsigned int hi_4 = __as_u32(make_float2(max_noftz(near_4.x, far_4.x), max_noftz(near_4.y, far_4.y)).y) | __as_u32(v_2.y) & 2147483648u;
                        float2 lnu_1 = make_float2(__uint_as_float(lo_4), __uint_as_float(hi_4));
                        float2 q_1 = make_float2(((x_2.x < 0.0f) ? 1.0f : p_1_1.x), ((x_2.y < 0.0f) ? 1.0f : p_1_1.y));
                        float2 post_1 = make_float2(((x_2.x < 0.0f) ? p_1_1.x : 1.0f), ((x_2.y < 0.0f) ? p_1_1.y : 1.0f));
                        float2 inner_1 = fma_f32x2_rn_noftz(bng_1, mul_f32x2_noftz(d1_1, q_1), mul_f32x2_noftz(mul_f32x2_noftz(e_1, make_float2(4.0f, 4.0f)), d2_1));
                        float2 _f32x2_mul_a_62 = mul_f32x2_noftz(mul_f32x2_noftz(m1_1, lnu_1), mul_f32x2_noftz(dw_2, inner_1));
                        float2 dg_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_62), "l"(*(const unsigned long long*)&post_1));
                        float2 _f32x2_mul_a_63 = mul_f32x2_noftz(mul_f32x2_noftz(m1_1, bng_1), mul_f32x2_noftz(mul_f32x2_noftz(w_1, make_float2(4.0f, 4.0f)), d12_1));
                        float2 du_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_63), "l"(*(const unsigned long long*)&post_1));
                        g0[2] = __as_u32(__float22bfloat162_rn(dg_1));
                        u0[2] = __as_u32(__float22bfloat162_rn(du_1));
                        float2 x_3 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[3]));
                        float2 v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[3]));
                        float2 d_3 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[3]));
                        float _abs_64;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_64) : "f"(x_3.x));
                        float _abs_65;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_65) : "f"(x_3.y));
                        float2 ax_5 = make_float2(_abs_64, _abs_65);
                        float _abs_66;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_66) : "f"(v_3.x));
                        float _abs_67;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_67) : "f"(v_3.y));
                        float2 av_5 = make_float2(_abs_66, _abs_67);
                        float2 _f32x2_mul_b_68 = make_float2(k1, k1);
                        float2 te_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_2) : "l"(*(const unsigned long long*)&ax_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_68));
                        float2 _f32x2_mul_b_69 = make_float2(k2, k2);
                        float2 tw_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_2) : "l"(*(const unsigned long long*)&av_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_69));
                        float _exp2_70 = approx_exp2(te_2.x);
                        float _exp2_71 = approx_exp2(te_2.y);
                        float2 e_2 = make_float2(_exp2_70, _exp2_71);
                        float _exp2_72 = approx_exp2(tw_2.x);
                        float _exp2_73 = approx_exp2(tw_2.y);
                        float2 w_2 = make_float2(_exp2_72, _exp2_73);
                        float2 p_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_2) : "l"(*(const unsigned long long*)&e_2), "l"(*(const unsigned long long*)&e_2));
                        float2 d1_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_2);
                        float2 d2_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_2);
                        float2 dw_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_2);
                        float2 ng_2 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_2);
                        float2 nu_2 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_2);
                        float _abs_74;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_74) : "f"(x_3.x));
                        float _abs_75;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_75) : "f"(x_3.y));
                        float2 ax_6 = make_float2(_abs_74, _abs_75);
                        float _abs_76;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_76) : "f"(v_3.x));
                        float _abs_77;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_77) : "f"(v_3.y));
                        float2 av_6 = make_float2(_abs_76, _abs_77);
                        float2 d12_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_2) : "l"(*(const unsigned long long*)&d1_2), "l"(*(const unsigned long long*)&d2_2));
                        float both_2 = approx_rcp(mul_f32x2_noftz(d12_2, dw_3).x * mul_f32x2_noftz(d12_2, dw_3).y);
                        float2 _f32x2_mul_a_78 = make_float2(mul_f32x2_noftz(d12_2, dw_3).y, mul_f32x2_noftz(d12_2, dw_3).x);
                        float2 _f32x2_mul_b_79 = make_float2(both_2, both_2);
                        float2 r_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_78), "l"(*(const unsigned long long*)&_f32x2_mul_b_79));
                        float2 r_5 = r_6;
                        float2 _f32x2_mul_b_80 = mul_f32x2_noftz(r_5, r_5);
                        float2 m1_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_2) : "l"(*(const unsigned long long*)&d_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_80));
                        float2 _f32x2_mul_b_81 = fma_f32x2_rn_noftz(ax_6, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_5) : "l"(*(const unsigned long long*)&ax_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_81));
                        float2 far_5 = fma_f32x2_rn_noftz(e_2, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_5 = __as_u32(make_float2(max_noftz(near_5.x, far_5.x), max_noftz(near_5.y, far_5.y)).x) | __as_u32(x_3.x) & 2147483648u;
                        unsigned int hi_5 = __as_u32(make_float2(max_noftz(near_5.x, far_5.x), max_noftz(near_5.y, far_5.y)).y) | __as_u32(x_3.y) & 2147483648u;
                        float2 bng_2 = make_float2(__uint_as_float(lo_5), __uint_as_float(hi_5));
                        float2 _f32x2_mul_b_82 = fma_f32x2_rn_noftz(av_6, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_6) : "l"(*(const unsigned long long*)&av_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_82));
                        float2 far_6 = fma_f32x2_rn_noftz(w_2, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_6 = __as_u32(make_float2(max_noftz(near_6.x, far_6.x), max_noftz(near_6.y, far_6.y)).x) | __as_u32(v_3.x) & 2147483648u;
                        unsigned int hi_6 = __as_u32(make_float2(max_noftz(near_6.x, far_6.x), max_noftz(near_6.y, far_6.y)).y) | __as_u32(v_3.y) & 2147483648u;
                        float2 lnu_2 = make_float2(__uint_as_float(lo_6), __uint_as_float(hi_6));
                        float2 q_2 = make_float2(((x_3.x < 0.0f) ? 1.0f : p_2.x), ((x_3.y < 0.0f) ? 1.0f : p_2.y));
                        float2 post_2 = make_float2(((x_3.x < 0.0f) ? p_2.x : 1.0f), ((x_3.y < 0.0f) ? p_2.y : 1.0f));
                        float2 inner_2 = fma_f32x2_rn_noftz(bng_2, mul_f32x2_noftz(d1_2, q_2), mul_f32x2_noftz(mul_f32x2_noftz(e_2, make_float2(4.0f, 4.0f)), d2_2));
                        float2 _f32x2_mul_a_83 = mul_f32x2_noftz(mul_f32x2_noftz(m1_2, lnu_2), mul_f32x2_noftz(dw_3, inner_2));
                        float2 dg_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_83), "l"(*(const unsigned long long*)&post_2));
                        float2 _f32x2_mul_a_84 = mul_f32x2_noftz(mul_f32x2_noftz(m1_2, bng_2), mul_f32x2_noftz(mul_f32x2_noftz(w_2, make_float2(4.0f, 4.0f)), d12_2));
                        float2 du_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_84), "l"(*(const unsigned long long*)&post_2));
                        g0[3] = __as_u32(__float22bfloat162_rn(dg_2));
                        u0[3] = __as_u32(__float22bfloat162_rn(du_2));
                        float2 x_4 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[4]));
                        float2 v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[4]));
                        float2 d_4 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[4]));
                        float _abs_85;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_85) : "f"(x_4.x));
                        float _abs_86;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_86) : "f"(x_4.y));
                        float2 ax_7 = make_float2(_abs_85, _abs_86);
                        float _abs_87;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_87) : "f"(v_4.x));
                        float _abs_88;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_88) : "f"(v_4.y));
                        float2 av_7 = make_float2(_abs_87, _abs_88);
                        float2 _f32x2_mul_b_89 = make_float2(k1, k1);
                        float2 te_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_3) : "l"(*(const unsigned long long*)&ax_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_89));
                        float2 _f32x2_mul_b_90 = make_float2(k2, k2);
                        float2 tw_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_3) : "l"(*(const unsigned long long*)&av_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_90));
                        float _exp2_91 = approx_exp2(te_3.x);
                        float _exp2_92 = approx_exp2(te_3.y);
                        float2 e_3 = make_float2(_exp2_91, _exp2_92);
                        float _exp2_93 = approx_exp2(tw_3.x);
                        float _exp2_94 = approx_exp2(tw_3.y);
                        float2 w_3 = make_float2(_exp2_93, _exp2_94);
                        float2 p_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_3) : "l"(*(const unsigned long long*)&e_3), "l"(*(const unsigned long long*)&e_3));
                        float2 d1_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_3);
                        float2 d2_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_3);
                        float2 dw_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_3);
                        float2 ng_3 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_3);
                        float2 nu_3 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_3);
                        float _abs_95;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_95) : "f"(x_4.x));
                        float _abs_96;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_96) : "f"(x_4.y));
                        float2 ax_8 = make_float2(_abs_95, _abs_96);
                        float _abs_97;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_97) : "f"(v_4.x));
                        float _abs_98;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_98) : "f"(v_4.y));
                        float2 av_8 = make_float2(_abs_97, _abs_98);
                        float2 d12_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_3) : "l"(*(const unsigned long long*)&d1_3), "l"(*(const unsigned long long*)&d2_3));
                        float both_3 = approx_rcp(mul_f32x2_noftz(d12_3, dw_4).x * mul_f32x2_noftz(d12_3, dw_4).y);
                        float2 _f32x2_mul_a_99 = make_float2(mul_f32x2_noftz(d12_3, dw_4).y, mul_f32x2_noftz(d12_3, dw_4).x);
                        float2 _f32x2_mul_b_100 = make_float2(both_3, both_3);
                        float2 r_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_99), "l"(*(const unsigned long long*)&_f32x2_mul_b_100));
                        float2 r_7 = r_8;
                        float2 _f32x2_mul_b_101 = mul_f32x2_noftz(r_7, r_7);
                        float2 m1_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_3) : "l"(*(const unsigned long long*)&d_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_101));
                        float2 _f32x2_mul_b_102 = fma_f32x2_rn_noftz(ax_8, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_7) : "l"(*(const unsigned long long*)&ax_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_102));
                        float2 far_7 = fma_f32x2_rn_noftz(e_3, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_7 = __as_u32(make_float2(max_noftz(near_7.x, far_7.x), max_noftz(near_7.y, far_7.y)).x) | __as_u32(x_4.x) & 2147483648u;
                        unsigned int hi_7 = __as_u32(make_float2(max_noftz(near_7.x, far_7.x), max_noftz(near_7.y, far_7.y)).y) | __as_u32(x_4.y) & 2147483648u;
                        float2 bng_3 = make_float2(__uint_as_float(lo_7), __uint_as_float(hi_7));
                        float2 _f32x2_mul_b_103 = fma_f32x2_rn_noftz(av_8, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_8) : "l"(*(const unsigned long long*)&av_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_103));
                        float2 far_8 = fma_f32x2_rn_noftz(w_3, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_8 = __as_u32(make_float2(max_noftz(near_8.x, far_8.x), max_noftz(near_8.y, far_8.y)).x) | __as_u32(v_4.x) & 2147483648u;
                        unsigned int hi_8 = __as_u32(make_float2(max_noftz(near_8.x, far_8.x), max_noftz(near_8.y, far_8.y)).y) | __as_u32(v_4.y) & 2147483648u;
                        float2 lnu_3 = make_float2(__uint_as_float(lo_8), __uint_as_float(hi_8));
                        float2 q_3 = make_float2(((x_4.x < 0.0f) ? 1.0f : p_3.x), ((x_4.y < 0.0f) ? 1.0f : p_3.y));
                        float2 post_3 = make_float2(((x_4.x < 0.0f) ? p_3.x : 1.0f), ((x_4.y < 0.0f) ? p_3.y : 1.0f));
                        float2 inner_3 = fma_f32x2_rn_noftz(bng_3, mul_f32x2_noftz(d1_3, q_3), mul_f32x2_noftz(mul_f32x2_noftz(e_3, make_float2(4.0f, 4.0f)), d2_3));
                        float2 _f32x2_mul_a_104 = mul_f32x2_noftz(mul_f32x2_noftz(m1_3, lnu_3), mul_f32x2_noftz(dw_4, inner_3));
                        float2 dg_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_104), "l"(*(const unsigned long long*)&post_3));
                        float2 _f32x2_mul_a_105 = mul_f32x2_noftz(mul_f32x2_noftz(m1_3, bng_3), mul_f32x2_noftz(mul_f32x2_noftz(w_3, make_float2(4.0f, 4.0f)), d12_3));
                        float2 du_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_105), "l"(*(const unsigned long long*)&post_3));
                        g0[4] = __as_u32(__float22bfloat162_rn(dg_3));
                        u0[4] = __as_u32(__float22bfloat162_rn(du_3));
                        float2 x_5 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[5]));
                        float2 v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[5]));
                        float2 d_5 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[5]));
                        float _abs_106;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_106) : "f"(x_5.x));
                        float _abs_107;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_107) : "f"(x_5.y));
                        float2 ax_9 = make_float2(_abs_106, _abs_107);
                        float _abs_108;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_108) : "f"(v_5.x));
                        float _abs_109;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_109) : "f"(v_5.y));
                        float2 av_9 = make_float2(_abs_108, _abs_109);
                        float2 _f32x2_mul_b_110 = make_float2(k1, k1);
                        float2 te_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_4) : "l"(*(const unsigned long long*)&ax_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_110));
                        float2 _f32x2_mul_b_111 = make_float2(k2, k2);
                        float2 tw_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_4) : "l"(*(const unsigned long long*)&av_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_111));
                        float _exp2_112 = approx_exp2(te_4.x);
                        float _exp2_113 = approx_exp2(te_4.y);
                        float2 e_4 = make_float2(_exp2_112, _exp2_113);
                        float _exp2_114 = approx_exp2(tw_4.x);
                        float _exp2_115 = approx_exp2(tw_4.y);
                        float2 w_4 = make_float2(_exp2_114, _exp2_115);
                        float2 p_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_4) : "l"(*(const unsigned long long*)&e_4), "l"(*(const unsigned long long*)&e_4));
                        float2 d1_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_4);
                        float2 d2_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_4);
                        float2 dw_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_4);
                        float2 ng_4 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_4);
                        float2 nu_4 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_4);
                        float _abs_116;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_116) : "f"(x_5.x));
                        float _abs_117;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_117) : "f"(x_5.y));
                        float2 ax_10 = make_float2(_abs_116, _abs_117);
                        float _abs_118;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_118) : "f"(v_5.x));
                        float _abs_119;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_119) : "f"(v_5.y));
                        float2 av_10 = make_float2(_abs_118, _abs_119);
                        float2 d12_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_4) : "l"(*(const unsigned long long*)&d1_4), "l"(*(const unsigned long long*)&d2_4));
                        float both_4 = approx_rcp(mul_f32x2_noftz(d12_4, dw_5).x * mul_f32x2_noftz(d12_4, dw_5).y);
                        float2 _f32x2_mul_a_120 = make_float2(mul_f32x2_noftz(d12_4, dw_5).y, mul_f32x2_noftz(d12_4, dw_5).x);
                        float2 _f32x2_mul_b_121 = make_float2(both_4, both_4);
                        float2 r_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_120), "l"(*(const unsigned long long*)&_f32x2_mul_b_121));
                        float2 r_9 = r_10;
                        float2 _f32x2_mul_b_122 = mul_f32x2_noftz(r_9, r_9);
                        float2 m1_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_4) : "l"(*(const unsigned long long*)&d_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_122));
                        float2 _f32x2_mul_b_123 = fma_f32x2_rn_noftz(ax_10, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_9) : "l"(*(const unsigned long long*)&ax_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_123));
                        float2 far_9 = fma_f32x2_rn_noftz(e_4, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_9 = __as_u32(make_float2(max_noftz(near_9.x, far_9.x), max_noftz(near_9.y, far_9.y)).x) | __as_u32(x_5.x) & 2147483648u;
                        unsigned int hi_9 = __as_u32(make_float2(max_noftz(near_9.x, far_9.x), max_noftz(near_9.y, far_9.y)).y) | __as_u32(x_5.y) & 2147483648u;
                        float2 bng_4 = make_float2(__uint_as_float(lo_9), __uint_as_float(hi_9));
                        float2 _f32x2_mul_b_124 = fma_f32x2_rn_noftz(av_10, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_10) : "l"(*(const unsigned long long*)&av_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_124));
                        float2 far_10 = fma_f32x2_rn_noftz(w_4, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_10 = __as_u32(make_float2(max_noftz(near_10.x, far_10.x), max_noftz(near_10.y, far_10.y)).x) | __as_u32(v_5.x) & 2147483648u;
                        unsigned int hi_10 = __as_u32(make_float2(max_noftz(near_10.x, far_10.x), max_noftz(near_10.y, far_10.y)).y) | __as_u32(v_5.y) & 2147483648u;
                        float2 lnu_4 = make_float2(__uint_as_float(lo_10), __uint_as_float(hi_10));
                        float2 q_4 = make_float2(((x_5.x < 0.0f) ? 1.0f : p_4.x), ((x_5.y < 0.0f) ? 1.0f : p_4.y));
                        float2 post_4 = make_float2(((x_5.x < 0.0f) ? p_4.x : 1.0f), ((x_5.y < 0.0f) ? p_4.y : 1.0f));
                        float2 inner_4 = fma_f32x2_rn_noftz(bng_4, mul_f32x2_noftz(d1_4, q_4), mul_f32x2_noftz(mul_f32x2_noftz(e_4, make_float2(4.0f, 4.0f)), d2_4));
                        float2 _f32x2_mul_a_125 = mul_f32x2_noftz(mul_f32x2_noftz(m1_4, lnu_4), mul_f32x2_noftz(dw_5, inner_4));
                        float2 dg_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_125), "l"(*(const unsigned long long*)&post_4));
                        float2 _f32x2_mul_a_126 = mul_f32x2_noftz(mul_f32x2_noftz(m1_4, bng_4), mul_f32x2_noftz(mul_f32x2_noftz(w_4, make_float2(4.0f, 4.0f)), d12_4));
                        float2 du_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_126), "l"(*(const unsigned long long*)&post_4));
                        g0[5] = __as_u32(__float22bfloat162_rn(dg_4));
                        u0[5] = __as_u32(__float22bfloat162_rn(du_4));
                        float2 x_6 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[6]));
                        float2 v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[6]));
                        float2 d_6 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[6]));
                        float _abs_127;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_127) : "f"(x_6.x));
                        float _abs_128;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_128) : "f"(x_6.y));
                        float2 ax_11 = make_float2(_abs_127, _abs_128);
                        float _abs_129;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_129) : "f"(v_6.x));
                        float _abs_130;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_130) : "f"(v_6.y));
                        float2 av_11 = make_float2(_abs_129, _abs_130);
                        float2 _f32x2_mul_b_131 = make_float2(k1, k1);
                        float2 te_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_5) : "l"(*(const unsigned long long*)&ax_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_131));
                        float2 _f32x2_mul_b_132 = make_float2(k2, k2);
                        float2 tw_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_5) : "l"(*(const unsigned long long*)&av_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_132));
                        float _exp2_133 = approx_exp2(te_5.x);
                        float _exp2_134 = approx_exp2(te_5.y);
                        float2 e_5 = make_float2(_exp2_133, _exp2_134);
                        float _exp2_135 = approx_exp2(tw_5.x);
                        float _exp2_136 = approx_exp2(tw_5.y);
                        float2 w_5 = make_float2(_exp2_135, _exp2_136);
                        float2 p_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_5) : "l"(*(const unsigned long long*)&e_5), "l"(*(const unsigned long long*)&e_5));
                        float2 d1_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_5);
                        float2 d2_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_5);
                        float2 dw_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_5);
                        float2 ng_5 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_5);
                        float2 nu_5 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_5);
                        float _abs_137;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_137) : "f"(x_6.x));
                        float _abs_138;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_138) : "f"(x_6.y));
                        float2 ax_12 = make_float2(_abs_137, _abs_138);
                        float _abs_139;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_139) : "f"(v_6.x));
                        float _abs_140;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_140) : "f"(v_6.y));
                        float2 av_12 = make_float2(_abs_139, _abs_140);
                        float2 d12_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_5) : "l"(*(const unsigned long long*)&d1_5), "l"(*(const unsigned long long*)&d2_5));
                        float both_5 = approx_rcp(mul_f32x2_noftz(d12_5, dw_6).x * mul_f32x2_noftz(d12_5, dw_6).y);
                        float2 _f32x2_mul_a_141 = make_float2(mul_f32x2_noftz(d12_5, dw_6).y, mul_f32x2_noftz(d12_5, dw_6).x);
                        float2 _f32x2_mul_b_142 = make_float2(both_5, both_5);
                        float2 r_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_141), "l"(*(const unsigned long long*)&_f32x2_mul_b_142));
                        float2 r_11 = r_12;
                        float2 _f32x2_mul_b_143 = mul_f32x2_noftz(r_11, r_11);
                        float2 m1_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_5) : "l"(*(const unsigned long long*)&d_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_143));
                        float2 _f32x2_mul_b_144 = fma_f32x2_rn_noftz(ax_12, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_11) : "l"(*(const unsigned long long*)&ax_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_144));
                        float2 far_11 = fma_f32x2_rn_noftz(e_5, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_11 = __as_u32(make_float2(max_noftz(near_11.x, far_11.x), max_noftz(near_11.y, far_11.y)).x) | __as_u32(x_6.x) & 2147483648u;
                        unsigned int hi_11 = __as_u32(make_float2(max_noftz(near_11.x, far_11.x), max_noftz(near_11.y, far_11.y)).y) | __as_u32(x_6.y) & 2147483648u;
                        float2 bng_5 = make_float2(__uint_as_float(lo_11), __uint_as_float(hi_11));
                        float2 _f32x2_mul_b_145 = fma_f32x2_rn_noftz(av_12, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_12) : "l"(*(const unsigned long long*)&av_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_145));
                        float2 far_12 = fma_f32x2_rn_noftz(w_5, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_12 = __as_u32(make_float2(max_noftz(near_12.x, far_12.x), max_noftz(near_12.y, far_12.y)).x) | __as_u32(v_6.x) & 2147483648u;
                        unsigned int hi_12 = __as_u32(make_float2(max_noftz(near_12.x, far_12.x), max_noftz(near_12.y, far_12.y)).y) | __as_u32(v_6.y) & 2147483648u;
                        float2 lnu_5 = make_float2(__uint_as_float(lo_12), __uint_as_float(hi_12));
                        float2 q_5 = make_float2(((x_6.x < 0.0f) ? 1.0f : p_5.x), ((x_6.y < 0.0f) ? 1.0f : p_5.y));
                        float2 post_5 = make_float2(((x_6.x < 0.0f) ? p_5.x : 1.0f), ((x_6.y < 0.0f) ? p_5.y : 1.0f));
                        float2 inner_5 = fma_f32x2_rn_noftz(bng_5, mul_f32x2_noftz(d1_5, q_5), mul_f32x2_noftz(mul_f32x2_noftz(e_5, make_float2(4.0f, 4.0f)), d2_5));
                        float2 _f32x2_mul_a_146 = mul_f32x2_noftz(mul_f32x2_noftz(m1_5, lnu_5), mul_f32x2_noftz(dw_6, inner_5));
                        float2 dg_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_146), "l"(*(const unsigned long long*)&post_5));
                        float2 _f32x2_mul_a_147 = mul_f32x2_noftz(mul_f32x2_noftz(m1_5, bng_5), mul_f32x2_noftz(mul_f32x2_noftz(w_5, make_float2(4.0f, 4.0f)), d12_5));
                        float2 du_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_147), "l"(*(const unsigned long long*)&post_5));
                        g0[6] = __as_u32(__float22bfloat162_rn(dg_5));
                        u0[6] = __as_u32(__float22bfloat162_rn(du_5));
                        float2 x_7 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[7]));
                        float2 v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[7]));
                        float2 d_7 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[7]));
                        float _abs_148;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_148) : "f"(x_7.x));
                        float _abs_149;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_149) : "f"(x_7.y));
                        float2 ax_13 = make_float2(_abs_148, _abs_149);
                        float _abs_150;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_150) : "f"(v_7.x));
                        float _abs_151;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_151) : "f"(v_7.y));
                        float2 av_13 = make_float2(_abs_150, _abs_151);
                        float2 _f32x2_mul_b_152 = make_float2(k1, k1);
                        float2 te_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_6) : "l"(*(const unsigned long long*)&ax_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_152));
                        float2 _f32x2_mul_b_153 = make_float2(k2, k2);
                        float2 tw_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_6) : "l"(*(const unsigned long long*)&av_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_153));
                        float _exp2_154 = approx_exp2(te_6.x);
                        float _exp2_155 = approx_exp2(te_6.y);
                        float2 e_6 = make_float2(_exp2_154, _exp2_155);
                        float _exp2_156 = approx_exp2(tw_6.x);
                        float _exp2_157 = approx_exp2(tw_6.y);
                        float2 w_6 = make_float2(_exp2_156, _exp2_157);
                        float2 p_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_6) : "l"(*(const unsigned long long*)&e_6), "l"(*(const unsigned long long*)&e_6));
                        float2 d1_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_6);
                        float2 d2_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_6);
                        float2 dw_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_6);
                        float2 ng_6 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_6);
                        float2 nu_6 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_6);
                        float _abs_158;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_158) : "f"(x_7.x));
                        float _abs_159;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_159) : "f"(x_7.y));
                        float2 ax_14 = make_float2(_abs_158, _abs_159);
                        float _abs_160;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_160) : "f"(v_7.x));
                        float _abs_161;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_161) : "f"(v_7.y));
                        float2 av_14 = make_float2(_abs_160, _abs_161);
                        float2 d12_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_6) : "l"(*(const unsigned long long*)&d1_6), "l"(*(const unsigned long long*)&d2_6));
                        float both_6 = approx_rcp(mul_f32x2_noftz(d12_6, dw_7).x * mul_f32x2_noftz(d12_6, dw_7).y);
                        float2 _f32x2_mul_a_162 = make_float2(mul_f32x2_noftz(d12_6, dw_7).y, mul_f32x2_noftz(d12_6, dw_7).x);
                        float2 _f32x2_mul_b_163 = make_float2(both_6, both_6);
                        float2 r_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_162), "l"(*(const unsigned long long*)&_f32x2_mul_b_163));
                        float2 r_13 = r_14;
                        float2 _f32x2_mul_b_164 = mul_f32x2_noftz(r_13, r_13);
                        float2 m1_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_6) : "l"(*(const unsigned long long*)&d_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_164));
                        float2 _f32x2_mul_b_165 = fma_f32x2_rn_noftz(ax_14, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_13) : "l"(*(const unsigned long long*)&ax_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_165));
                        float2 far_13 = fma_f32x2_rn_noftz(e_6, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_13 = __as_u32(make_float2(max_noftz(near_13.x, far_13.x), max_noftz(near_13.y, far_13.y)).x) | __as_u32(x_7.x) & 2147483648u;
                        unsigned int hi_13 = __as_u32(make_float2(max_noftz(near_13.x, far_13.x), max_noftz(near_13.y, far_13.y)).y) | __as_u32(x_7.y) & 2147483648u;
                        float2 bng_6 = make_float2(__uint_as_float(lo_13), __uint_as_float(hi_13));
                        float2 _f32x2_mul_b_166 = fma_f32x2_rn_noftz(av_14, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_14) : "l"(*(const unsigned long long*)&av_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_166));
                        float2 far_14 = fma_f32x2_rn_noftz(w_6, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_14 = __as_u32(make_float2(max_noftz(near_14.x, far_14.x), max_noftz(near_14.y, far_14.y)).x) | __as_u32(v_7.x) & 2147483648u;
                        unsigned int hi_14 = __as_u32(make_float2(max_noftz(near_14.x, far_14.x), max_noftz(near_14.y, far_14.y)).y) | __as_u32(v_7.y) & 2147483648u;
                        float2 lnu_6 = make_float2(__uint_as_float(lo_14), __uint_as_float(hi_14));
                        float2 q_6 = make_float2(((x_7.x < 0.0f) ? 1.0f : p_6.x), ((x_7.y < 0.0f) ? 1.0f : p_6.y));
                        float2 post_6 = make_float2(((x_7.x < 0.0f) ? p_6.x : 1.0f), ((x_7.y < 0.0f) ? p_6.y : 1.0f));
                        float2 inner_6 = fma_f32x2_rn_noftz(bng_6, mul_f32x2_noftz(d1_6, q_6), mul_f32x2_noftz(mul_f32x2_noftz(e_6, make_float2(4.0f, 4.0f)), d2_6));
                        float2 _f32x2_mul_a_167 = mul_f32x2_noftz(mul_f32x2_noftz(m1_6, lnu_6), mul_f32x2_noftz(dw_7, inner_6));
                        float2 dg_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_167), "l"(*(const unsigned long long*)&post_6));
                        float2 _f32x2_mul_a_168 = mul_f32x2_noftz(mul_f32x2_noftz(m1_6, bng_6), mul_f32x2_noftz(mul_f32x2_noftz(w_6, make_float2(4.0f, 4.0f)), d12_6));
                        float2 du_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_168), "l"(*(const unsigned long long*)&post_6));
                        g0[7] = __as_u32(__float22bfloat162_rn(dg_6));
                        u0[7] = __as_u32(__float22bfloat162_rn(du_6));
                        if (global_row < rows) {
                            if (mis_dg == 0) {
                                {
                                    const unsigned* _raw_stv8_169 = reinterpret_cast<const unsigned*>(g0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff + (long long)c_off))), "r"(_raw_stv8_169[0]), "r"(_raw_stv8_169[1]), "r"(_raw_stv8_169[2]), "r"(_raw_stv8_169[3]), "r"(_raw_stv8_169[4]), "r"(_raw_stv8_169[5]), "r"(_raw_stv8_169[6]), "r"(_raw_stv8_169[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)c_off))[0] = reinterpret_cast<int4*>(g0)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)c_off + 8ll))[0] = reinterpret_cast<int4*>(g0 + (4))[0];
                            }
                            if (mis_du == 0) {
                                {
                                    const unsigned* _raw_stv8_170 = reinterpret_cast<const unsigned*>(u0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff + (long long)c_off))), "r"(_raw_stv8_170[0]), "r"(_raw_stv8_170[1]), "r"(_raw_stv8_170[2]), "r"(_raw_stv8_170[3]), "r"(_raw_stv8_170[4]), "r"(_raw_stv8_170[5]), "r"(_raw_stv8_170[6]), "r"(_raw_stv8_170[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)c_off))[0] = reinterpret_cast<int4*>(u0)[0];
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)c_off + 8ll))[0] = reinterpret_cast<int4*>(u0 + (4))[0];
                            }
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("bar.sync 1, 256;" ::: "memory");
                    if (warp == 2) {
                        if (elect_sync()) {
                            tma_3d_gmem2smem(smem_gu_addr + 0, (&GATE), off_n_1 + 64, off_m_1, head_1, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 32768, (&UP), off_n_1 + 64, off_m_1, head_1, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 16384, (&GATE), off_n_1 + 128 + 64, off_m_1, head_1, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 49152, (&UP), off_n_1 + 128 + 64, off_m_1, head_1, gu_full_addr + (gu_stage) * 8);
                            mbarrier_arrive_expect_tx(gu_full_addr + (gu_stage) * 8, 65536);
                        }
                    }
                    mbarrier_wait(gu_full_addr + (gu_stage) * 8, _phase_gu_full);
                    gu_stage += 1;
                    if (gu_stage == 2) { gu_stage = 0; _phase_gu_full ^= 1; }
                    #pragma unroll 1
                    for (int k_1 = 0; k_1 < 4; k_1++) {
                        int c_off_1 = 64 + k_1 * 16;
                        alignas(8) float acc_1[16];
                        tmem_ld_x16(&acc_1[0], lane_addr + c_off_1);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        alignas(8) unsigned int dw_8[8];
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_1[_lp*2 + 0], acc_1[_lp*2+1 + 0]));
                            dw_8[_lp] = *(uint32_t*)&_bf2;
                        }
                        int col16_2 = 2 * k_1;
                        unsigned int boff_2 = (unsigned int)(local_row * 128 + ((col16_2 ^ local_row & 7) << 4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&g0[0])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(0) + 3]))
                            : "r"(gate_box_addr + boff_2));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&u0[0])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(0) + 3]))
                            : "r"(up_box_addr + boff_2));
                        int col16_3 = 2 * k_1 + 1;
                        unsigned int boff_3 = (unsigned int)(local_row * 128 + ((col16_3 ^ local_row & 7) << 4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&g0[4])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(4) + 3]))
                            : "r"(gate_box_addr + boff_3));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&u0[4])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(4) + 3]))
                            : "r"(up_box_addr + boff_3));
                        if (global_row < rows) {
                            if (store_dh != 0) {
                                long long dhoff_1 = row * dh_stride + col;
                                int mis_dh_1 = (int)((unsigned long long)(dh_out + dhoff_1) & 31ull);
                                if (mis_dh_1 == 0) {
                                    {
                                        const unsigned* _raw_stv8_171 = reinterpret_cast<const unsigned*>(dw_8);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(dh_out + (dhoff_1 + (long long)c_off_1))), "r"(_raw_stv8_171[0]), "r"(_raw_stv8_171[1]), "r"(_raw_stv8_171[2]), "r"(_raw_stv8_171[3]), "r"(_raw_stv8_171[4]), "r"(_raw_stv8_171[5]), "r"(_raw_stv8_171[6]), "r"(_raw_stv8_171[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(dh_out + (dhoff_1 + (long long)c_off_1))[0] = reinterpret_cast<int4*>(dw_8)[0];
                                    reinterpret_cast<int4*>(dh_out + (dhoff_1 + (long long)c_off_1 + 8ll))[0] = reinterpret_cast<int4*>(dw_8 + (4))[0];
                                }
                            }
                        }
                        float2 x_8 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[0]));
                        float2 v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[0]));
                        float2 d_8 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[0]));
                        float _abs_172;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_172) : "f"(x_8.x));
                        float _abs_173;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_173) : "f"(x_8.y));
                        float2 ax_15 = make_float2(_abs_172, _abs_173);
                        float _abs_174;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_174) : "f"(v_8.x));
                        float _abs_175;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_175) : "f"(v_8.y));
                        float2 av_15 = make_float2(_abs_174, _abs_175);
                        float2 _f32x2_mul_b_176 = make_float2(k1, k1);
                        float2 te_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_7) : "l"(*(const unsigned long long*)&ax_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_176));
                        float2 _f32x2_mul_b_177 = make_float2(k2, k2);
                        float2 tw_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_7) : "l"(*(const unsigned long long*)&av_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_177));
                        float _exp2_178 = approx_exp2(te_7.x);
                        float _exp2_179 = approx_exp2(te_7.y);
                        float2 e_7 = make_float2(_exp2_178, _exp2_179);
                        float _exp2_180 = approx_exp2(tw_7.x);
                        float _exp2_181 = approx_exp2(tw_7.y);
                        float2 w_7 = make_float2(_exp2_180, _exp2_181);
                        float2 p_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_7) : "l"(*(const unsigned long long*)&e_7), "l"(*(const unsigned long long*)&e_7));
                        float2 d1_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_7);
                        float2 d2_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_7);
                        float2 dw_8_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_7);
                        float2 ng_7 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_7);
                        float2 nu_7 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_7);
                        float _abs_182;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_182) : "f"(x_8.x));
                        float _abs_183;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_183) : "f"(x_8.y));
                        float2 ax_16 = make_float2(_abs_182, _abs_183);
                        float _abs_184;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_184) : "f"(v_8.x));
                        float _abs_185;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_185) : "f"(v_8.y));
                        float2 av_16 = make_float2(_abs_184, _abs_185);
                        float2 d12_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_7) : "l"(*(const unsigned long long*)&d1_7), "l"(*(const unsigned long long*)&d2_7));
                        float both_7 = approx_rcp(mul_f32x2_noftz(d12_7, dw_8_1).x * mul_f32x2_noftz(d12_7, dw_8_1).y);
                        float2 _f32x2_mul_a_186 = make_float2(mul_f32x2_noftz(d12_7, dw_8_1).y, mul_f32x2_noftz(d12_7, dw_8_1).x);
                        float2 _f32x2_mul_b_187 = make_float2(both_7, both_7);
                        float2 r_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_186), "l"(*(const unsigned long long*)&_f32x2_mul_b_187));
                        float2 r_16 = r_15;
                        float2 _f32x2_mul_b_188 = mul_f32x2_noftz(r_16, r_16);
                        float2 m1_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_7) : "l"(*(const unsigned long long*)&d_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_188));
                        float2 _f32x2_mul_b_189 = fma_f32x2_rn_noftz(ax_16, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_15) : "l"(*(const unsigned long long*)&ax_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_189));
                        float2 far_15 = fma_f32x2_rn_noftz(e_7, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_15 = __as_u32(make_float2(max_noftz(near_15.x, far_15.x), max_noftz(near_15.y, far_15.y)).x) | __as_u32(x_8.x) & 2147483648u;
                        unsigned int hi_15 = __as_u32(make_float2(max_noftz(near_15.x, far_15.x), max_noftz(near_15.y, far_15.y)).y) | __as_u32(x_8.y) & 2147483648u;
                        float2 bng_7 = make_float2(__uint_as_float(lo_15), __uint_as_float(hi_15));
                        float2 _f32x2_mul_b_190 = fma_f32x2_rn_noftz(av_16, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_15_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_15_1) : "l"(*(const unsigned long long*)&av_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_190));
                        float2 far_15_1 = fma_f32x2_rn_noftz(w_7, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_15_1 = __as_u32(make_float2(max_noftz(near_15_1.x, far_15_1.x), max_noftz(near_15_1.y, far_15_1.y)).x) | __as_u32(v_8.x) & 2147483648u;
                        unsigned int hi_15_1 = __as_u32(make_float2(max_noftz(near_15_1.x, far_15_1.x), max_noftz(near_15_1.y, far_15_1.y)).y) | __as_u32(v_8.y) & 2147483648u;
                        float2 lnu_7 = make_float2(__uint_as_float(lo_15_1), __uint_as_float(hi_15_1));
                        float2 q_7 = make_float2(((x_8.x < 0.0f) ? 1.0f : p_7.x), ((x_8.y < 0.0f) ? 1.0f : p_7.y));
                        float2 post_7 = make_float2(((x_8.x < 0.0f) ? p_7.x : 1.0f), ((x_8.y < 0.0f) ? p_7.y : 1.0f));
                        float2 inner_7 = fma_f32x2_rn_noftz(bng_7, mul_f32x2_noftz(d1_7, q_7), mul_f32x2_noftz(mul_f32x2_noftz(e_7, make_float2(4.0f, 4.0f)), d2_7));
                        float2 _f32x2_mul_a_191 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7, lnu_7), mul_f32x2_noftz(dw_8_1, inner_7));
                        float2 dg_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_191), "l"(*(const unsigned long long*)&post_7));
                        float2 _f32x2_mul_a_192 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7, bng_7), mul_f32x2_noftz(mul_f32x2_noftz(w_7, make_float2(4.0f, 4.0f)), d12_7));
                        float2 du_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_192), "l"(*(const unsigned long long*)&post_7));
                        g0[0] = __as_u32(__float22bfloat162_rn(dg_7));
                        u0[0] = __as_u32(__float22bfloat162_rn(du_7));
                        float2 x_9 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[1]));
                        float2 v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[1]));
                        float2 d_9 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[1]));
                        float _abs_193;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_193) : "f"(x_9.x));
                        float _abs_194;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_194) : "f"(x_9.y));
                        float2 ax_16_1 = make_float2(_abs_193, _abs_194);
                        float _abs_195;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_195) : "f"(v_9.x));
                        float _abs_196;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_196) : "f"(v_9.y));
                        float2 av_16_1 = make_float2(_abs_195, _abs_196);
                        float2 _f32x2_mul_b_197 = make_float2(k1, k1);
                        float2 te_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_7_1) : "l"(*(const unsigned long long*)&ax_16_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_197));
                        float2 _f32x2_mul_b_198 = make_float2(k2, k2);
                        float2 tw_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_7_1) : "l"(*(const unsigned long long*)&av_16_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_198));
                        float _exp2_199 = approx_exp2(te_7_1.x);
                        float _exp2_200 = approx_exp2(te_7_1.y);
                        float2 e_7_1 = make_float2(_exp2_199, _exp2_200);
                        float _exp2_201 = approx_exp2(tw_7_1.x);
                        float _exp2_202 = approx_exp2(tw_7_1.y);
                        float2 w_7_1 = make_float2(_exp2_201, _exp2_202);
                        float2 p_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_7_1) : "l"(*(const unsigned long long*)&e_7_1), "l"(*(const unsigned long long*)&e_7_1));
                        float2 d1_7_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_7_1);
                        float2 d2_7_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_7_1);
                        float2 dw_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_7_1);
                        float2 ng_7_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_7_1);
                        float2 nu_7_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_7_1);
                        float _abs_203;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_203) : "f"(x_9.x));
                        float _abs_204;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_204) : "f"(x_9.y));
                        float2 ax_17 = make_float2(_abs_203, _abs_204);
                        float _abs_205;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_205) : "f"(v_9.x));
                        float _abs_206;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_206) : "f"(v_9.y));
                        float2 av_17 = make_float2(_abs_205, _abs_206);
                        float2 d12_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_7_1) : "l"(*(const unsigned long long*)&d1_7_1), "l"(*(const unsigned long long*)&d2_7_1));
                        float both_7_1 = approx_rcp(mul_f32x2_noftz(d12_7_1, dw_9).x * mul_f32x2_noftz(d12_7_1, dw_9).y);
                        float2 _f32x2_mul_a_207 = make_float2(mul_f32x2_noftz(d12_7_1, dw_9).y, mul_f32x2_noftz(d12_7_1, dw_9).x);
                        float2 _f32x2_mul_b_208 = make_float2(both_7_1, both_7_1);
                        float2 r_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_207), "l"(*(const unsigned long long*)&_f32x2_mul_b_208));
                        float2 r_16_1 = r_17;
                        float2 _f32x2_mul_b_209 = mul_f32x2_noftz(r_16_1, r_16_1);
                        float2 m1_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_7_1) : "l"(*(const unsigned long long*)&d_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_209));
                        float2 _f32x2_mul_b_210 = fma_f32x2_rn_noftz(ax_17, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_16) : "l"(*(const unsigned long long*)&ax_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_210));
                        float2 far_16 = fma_f32x2_rn_noftz(e_7_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_16 = __as_u32(make_float2(max_noftz(near_16.x, far_16.x), max_noftz(near_16.y, far_16.y)).x) | __as_u32(x_9.x) & 2147483648u;
                        unsigned int hi_16 = __as_u32(make_float2(max_noftz(near_16.x, far_16.x), max_noftz(near_16.y, far_16.y)).y) | __as_u32(x_9.y) & 2147483648u;
                        float2 bng_7_1 = make_float2(__uint_as_float(lo_16), __uint_as_float(hi_16));
                        float2 _f32x2_mul_b_211 = fma_f32x2_rn_noftz(av_17, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_17) : "l"(*(const unsigned long long*)&av_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_211));
                        float2 far_17 = fma_f32x2_rn_noftz(w_7_1, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_17 = __as_u32(make_float2(max_noftz(near_17.x, far_17.x), max_noftz(near_17.y, far_17.y)).x) | __as_u32(v_9.x) & 2147483648u;
                        unsigned int hi_17 = __as_u32(make_float2(max_noftz(near_17.x, far_17.x), max_noftz(near_17.y, far_17.y)).y) | __as_u32(v_9.y) & 2147483648u;
                        float2 lnu_7_1 = make_float2(__uint_as_float(lo_17), __uint_as_float(hi_17));
                        float2 q_7_1 = make_float2(((x_9.x < 0.0f) ? 1.0f : p_7_1.x), ((x_9.y < 0.0f) ? 1.0f : p_7_1.y));
                        float2 post_7_1 = make_float2(((x_9.x < 0.0f) ? p_7_1.x : 1.0f), ((x_9.y < 0.0f) ? p_7_1.y : 1.0f));
                        float2 inner_7_1 = fma_f32x2_rn_noftz(bng_7_1, mul_f32x2_noftz(d1_7_1, q_7_1), mul_f32x2_noftz(mul_f32x2_noftz(e_7_1, make_float2(4.0f, 4.0f)), d2_7_1));
                        float2 _f32x2_mul_a_212 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7_1, lnu_7_1), mul_f32x2_noftz(dw_9, inner_7_1));
                        float2 dg_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_212), "l"(*(const unsigned long long*)&post_7_1));
                        float2 _f32x2_mul_a_213 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7_1, bng_7_1), mul_f32x2_noftz(mul_f32x2_noftz(w_7_1, make_float2(4.0f, 4.0f)), d12_7_1));
                        float2 du_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_213), "l"(*(const unsigned long long*)&post_7_1));
                        g0[1] = __as_u32(__float22bfloat162_rn(dg_7_1));
                        u0[1] = __as_u32(__float22bfloat162_rn(du_7_1));
                        float2 x_10 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[2]));
                        float2 v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[2]));
                        float2 d_10 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[2]));
                        float _abs_214;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_214) : "f"(x_10.x));
                        float _abs_215;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_215) : "f"(x_10.y));
                        float2 ax_18 = make_float2(_abs_214, _abs_215);
                        float _abs_216;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_216) : "f"(v_10.x));
                        float _abs_217;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_217) : "f"(v_10.y));
                        float2 av_18 = make_float2(_abs_216, _abs_217);
                        float2 _f32x2_mul_b_218 = make_float2(k1, k1);
                        float2 te_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_8) : "l"(*(const unsigned long long*)&ax_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_218));
                        float2 _f32x2_mul_b_219 = make_float2(k2, k2);
                        float2 tw_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_8) : "l"(*(const unsigned long long*)&av_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_219));
                        float _exp2_220 = approx_exp2(te_8.x);
                        float _exp2_221 = approx_exp2(te_8.y);
                        float2 e_8 = make_float2(_exp2_220, _exp2_221);
                        float _exp2_222 = approx_exp2(tw_8.x);
                        float _exp2_223 = approx_exp2(tw_8.y);
                        float2 w_8 = make_float2(_exp2_222, _exp2_223);
                        float2 p_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_8) : "l"(*(const unsigned long long*)&e_8), "l"(*(const unsigned long long*)&e_8));
                        float2 d1_8 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_8);
                        float2 d2_8 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_8);
                        float2 dw_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_8);
                        float2 ng_8 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_8);
                        float2 nu_8 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_8);
                        float _abs_224;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_224) : "f"(x_10.x));
                        float _abs_225;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_225) : "f"(x_10.y));
                        float2 ax_19 = make_float2(_abs_224, _abs_225);
                        float _abs_226;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_226) : "f"(v_10.x));
                        float _abs_227;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_227) : "f"(v_10.y));
                        float2 av_19 = make_float2(_abs_226, _abs_227);
                        float2 d12_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_8) : "l"(*(const unsigned long long*)&d1_8), "l"(*(const unsigned long long*)&d2_8));
                        float both_8 = approx_rcp(mul_f32x2_noftz(d12_8, dw_10).x * mul_f32x2_noftz(d12_8, dw_10).y);
                        float2 _f32x2_mul_a_228 = make_float2(mul_f32x2_noftz(d12_8, dw_10).y, mul_f32x2_noftz(d12_8, dw_10).x);
                        float2 _f32x2_mul_b_229 = make_float2(both_8, both_8);
                        float2 r_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_228), "l"(*(const unsigned long long*)&_f32x2_mul_b_229));
                        float2 r_18 = r_19;
                        float2 _f32x2_mul_b_230 = mul_f32x2_noftz(r_18, r_18);
                        float2 m1_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_8) : "l"(*(const unsigned long long*)&d_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_230));
                        float2 _f32x2_mul_b_231 = fma_f32x2_rn_noftz(ax_19, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_18) : "l"(*(const unsigned long long*)&ax_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_231));
                        float2 far_18 = fma_f32x2_rn_noftz(e_8, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_18 = __as_u32(make_float2(max_noftz(near_18.x, far_18.x), max_noftz(near_18.y, far_18.y)).x) | __as_u32(x_10.x) & 2147483648u;
                        unsigned int hi_18 = __as_u32(make_float2(max_noftz(near_18.x, far_18.x), max_noftz(near_18.y, far_18.y)).y) | __as_u32(x_10.y) & 2147483648u;
                        float2 bng_8 = make_float2(__uint_as_float(lo_18), __uint_as_float(hi_18));
                        float2 _f32x2_mul_b_232 = fma_f32x2_rn_noftz(av_19, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_19) : "l"(*(const unsigned long long*)&av_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_232));
                        float2 far_19 = fma_f32x2_rn_noftz(w_8, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_19 = __as_u32(make_float2(max_noftz(near_19.x, far_19.x), max_noftz(near_19.y, far_19.y)).x) | __as_u32(v_10.x) & 2147483648u;
                        unsigned int hi_19 = __as_u32(make_float2(max_noftz(near_19.x, far_19.x), max_noftz(near_19.y, far_19.y)).y) | __as_u32(v_10.y) & 2147483648u;
                        float2 lnu_8 = make_float2(__uint_as_float(lo_19), __uint_as_float(hi_19));
                        float2 q_8 = make_float2(((x_10.x < 0.0f) ? 1.0f : p_8.x), ((x_10.y < 0.0f) ? 1.0f : p_8.y));
                        float2 post_8 = make_float2(((x_10.x < 0.0f) ? p_8.x : 1.0f), ((x_10.y < 0.0f) ? p_8.y : 1.0f));
                        float2 inner_8 = fma_f32x2_rn_noftz(bng_8, mul_f32x2_noftz(d1_8, q_8), mul_f32x2_noftz(mul_f32x2_noftz(e_8, make_float2(4.0f, 4.0f)), d2_8));
                        float2 _f32x2_mul_a_233 = mul_f32x2_noftz(mul_f32x2_noftz(m1_8, lnu_8), mul_f32x2_noftz(dw_10, inner_8));
                        float2 dg_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_233), "l"(*(const unsigned long long*)&post_8));
                        float2 _f32x2_mul_a_234 = mul_f32x2_noftz(mul_f32x2_noftz(m1_8, bng_8), mul_f32x2_noftz(mul_f32x2_noftz(w_8, make_float2(4.0f, 4.0f)), d12_8));
                        float2 du_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_234), "l"(*(const unsigned long long*)&post_8));
                        g0[2] = __as_u32(__float22bfloat162_rn(dg_8));
                        u0[2] = __as_u32(__float22bfloat162_rn(du_8));
                        float2 x_11 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[3]));
                        float2 v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[3]));
                        float2 d_11 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[3]));
                        float _abs_235;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_235) : "f"(x_11.x));
                        float _abs_236;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_236) : "f"(x_11.y));
                        float2 ax_20 = make_float2(_abs_235, _abs_236);
                        float _abs_237;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_237) : "f"(v_11.x));
                        float _abs_238;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_238) : "f"(v_11.y));
                        float2 av_20 = make_float2(_abs_237, _abs_238);
                        float2 _f32x2_mul_b_239 = make_float2(k1, k1);
                        float2 te_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_9) : "l"(*(const unsigned long long*)&ax_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_239));
                        float2 _f32x2_mul_b_240 = make_float2(k2, k2);
                        float2 tw_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_9) : "l"(*(const unsigned long long*)&av_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_240));
                        float _exp2_241 = approx_exp2(te_9.x);
                        float _exp2_242 = approx_exp2(te_9.y);
                        float2 e_9 = make_float2(_exp2_241, _exp2_242);
                        float _exp2_243 = approx_exp2(tw_9.x);
                        float _exp2_244 = approx_exp2(tw_9.y);
                        float2 w_9 = make_float2(_exp2_243, _exp2_244);
                        float2 p_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_9) : "l"(*(const unsigned long long*)&e_9), "l"(*(const unsigned long long*)&e_9));
                        float2 d1_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_9);
                        float2 d2_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_9);
                        float2 dw_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_9);
                        float2 ng_9 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_9);
                        float2 nu_9 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_9);
                        float _abs_245;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_245) : "f"(x_11.x));
                        float _abs_246;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_246) : "f"(x_11.y));
                        float2 ax_21 = make_float2(_abs_245, _abs_246);
                        float _abs_247;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_247) : "f"(v_11.x));
                        float _abs_248;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_248) : "f"(v_11.y));
                        float2 av_21 = make_float2(_abs_247, _abs_248);
                        float2 d12_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_9) : "l"(*(const unsigned long long*)&d1_9), "l"(*(const unsigned long long*)&d2_9));
                        float both_9 = approx_rcp(mul_f32x2_noftz(d12_9, dw_11).x * mul_f32x2_noftz(d12_9, dw_11).y);
                        float2 _f32x2_mul_a_249 = make_float2(mul_f32x2_noftz(d12_9, dw_11).y, mul_f32x2_noftz(d12_9, dw_11).x);
                        float2 _f32x2_mul_b_250 = make_float2(both_9, both_9);
                        float2 r_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_249), "l"(*(const unsigned long long*)&_f32x2_mul_b_250));
                        float2 r_20 = r_21;
                        float2 _f32x2_mul_b_251 = mul_f32x2_noftz(r_20, r_20);
                        float2 m1_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_9) : "l"(*(const unsigned long long*)&d_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_251));
                        float2 _f32x2_mul_b_252 = fma_f32x2_rn_noftz(ax_21, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_20) : "l"(*(const unsigned long long*)&ax_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_252));
                        float2 far_20 = fma_f32x2_rn_noftz(e_9, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_20 = __as_u32(make_float2(max_noftz(near_20.x, far_20.x), max_noftz(near_20.y, far_20.y)).x) | __as_u32(x_11.x) & 2147483648u;
                        unsigned int hi_20 = __as_u32(make_float2(max_noftz(near_20.x, far_20.x), max_noftz(near_20.y, far_20.y)).y) | __as_u32(x_11.y) & 2147483648u;
                        float2 bng_9 = make_float2(__uint_as_float(lo_20), __uint_as_float(hi_20));
                        float2 _f32x2_mul_b_253 = fma_f32x2_rn_noftz(av_21, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_21) : "l"(*(const unsigned long long*)&av_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_253));
                        float2 far_21 = fma_f32x2_rn_noftz(w_9, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_21 = __as_u32(make_float2(max_noftz(near_21.x, far_21.x), max_noftz(near_21.y, far_21.y)).x) | __as_u32(v_11.x) & 2147483648u;
                        unsigned int hi_21 = __as_u32(make_float2(max_noftz(near_21.x, far_21.x), max_noftz(near_21.y, far_21.y)).y) | __as_u32(v_11.y) & 2147483648u;
                        float2 lnu_9 = make_float2(__uint_as_float(lo_21), __uint_as_float(hi_21));
                        float2 q_9 = make_float2(((x_11.x < 0.0f) ? 1.0f : p_9.x), ((x_11.y < 0.0f) ? 1.0f : p_9.y));
                        float2 post_9 = make_float2(((x_11.x < 0.0f) ? p_9.x : 1.0f), ((x_11.y < 0.0f) ? p_9.y : 1.0f));
                        float2 inner_9 = fma_f32x2_rn_noftz(bng_9, mul_f32x2_noftz(d1_9, q_9), mul_f32x2_noftz(mul_f32x2_noftz(e_9, make_float2(4.0f, 4.0f)), d2_9));
                        float2 _f32x2_mul_a_254 = mul_f32x2_noftz(mul_f32x2_noftz(m1_9, lnu_9), mul_f32x2_noftz(dw_11, inner_9));
                        float2 dg_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_254), "l"(*(const unsigned long long*)&post_9));
                        float2 _f32x2_mul_a_255 = mul_f32x2_noftz(mul_f32x2_noftz(m1_9, bng_9), mul_f32x2_noftz(mul_f32x2_noftz(w_9, make_float2(4.0f, 4.0f)), d12_9));
                        float2 du_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_255), "l"(*(const unsigned long long*)&post_9));
                        g0[3] = __as_u32(__float22bfloat162_rn(dg_9));
                        u0[3] = __as_u32(__float22bfloat162_rn(du_9));
                        float2 x_12 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[4]));
                        float2 v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[4]));
                        float2 d_12 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[4]));
                        float _abs_256;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_256) : "f"(x_12.x));
                        float _abs_257;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_257) : "f"(x_12.y));
                        float2 ax_22 = make_float2(_abs_256, _abs_257);
                        float _abs_258;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_258) : "f"(v_12.x));
                        float _abs_259;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_259) : "f"(v_12.y));
                        float2 av_22 = make_float2(_abs_258, _abs_259);
                        float2 _f32x2_mul_b_260 = make_float2(k1, k1);
                        float2 te_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_10) : "l"(*(const unsigned long long*)&ax_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_260));
                        float2 _f32x2_mul_b_261 = make_float2(k2, k2);
                        float2 tw_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_10) : "l"(*(const unsigned long long*)&av_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_261));
                        float _exp2_262 = approx_exp2(te_10.x);
                        float _exp2_263 = approx_exp2(te_10.y);
                        float2 e_10 = make_float2(_exp2_262, _exp2_263);
                        float _exp2_264 = approx_exp2(tw_10.x);
                        float _exp2_265 = approx_exp2(tw_10.y);
                        float2 w_10 = make_float2(_exp2_264, _exp2_265);
                        float2 p_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_10) : "l"(*(const unsigned long long*)&e_10), "l"(*(const unsigned long long*)&e_10));
                        float2 d1_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_10);
                        float2 d2_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_10);
                        float2 dw_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_10);
                        float2 ng_10 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_10);
                        float2 nu_10 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_10);
                        float _abs_266;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_266) : "f"(x_12.x));
                        float _abs_267;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_267) : "f"(x_12.y));
                        float2 ax_23 = make_float2(_abs_266, _abs_267);
                        float _abs_268;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_268) : "f"(v_12.x));
                        float _abs_269;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_269) : "f"(v_12.y));
                        float2 av_23 = make_float2(_abs_268, _abs_269);
                        float2 d12_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_10) : "l"(*(const unsigned long long*)&d1_10), "l"(*(const unsigned long long*)&d2_10));
                        float both_10 = approx_rcp(mul_f32x2_noftz(d12_10, dw_12).x * mul_f32x2_noftz(d12_10, dw_12).y);
                        float2 _f32x2_mul_a_270 = make_float2(mul_f32x2_noftz(d12_10, dw_12).y, mul_f32x2_noftz(d12_10, dw_12).x);
                        float2 _f32x2_mul_b_271 = make_float2(both_10, both_10);
                        float2 r_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_270), "l"(*(const unsigned long long*)&_f32x2_mul_b_271));
                        float2 r_22 = r_23;
                        float2 _f32x2_mul_b_272 = mul_f32x2_noftz(r_22, r_22);
                        float2 m1_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_10) : "l"(*(const unsigned long long*)&d_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_272));
                        float2 _f32x2_mul_b_273 = fma_f32x2_rn_noftz(ax_23, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_22) : "l"(*(const unsigned long long*)&ax_23), "l"(*(const unsigned long long*)&_f32x2_mul_b_273));
                        float2 far_22 = fma_f32x2_rn_noftz(e_10, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_22 = __as_u32(make_float2(max_noftz(near_22.x, far_22.x), max_noftz(near_22.y, far_22.y)).x) | __as_u32(x_12.x) & 2147483648u;
                        unsigned int hi_22 = __as_u32(make_float2(max_noftz(near_22.x, far_22.x), max_noftz(near_22.y, far_22.y)).y) | __as_u32(x_12.y) & 2147483648u;
                        float2 bng_10 = make_float2(__uint_as_float(lo_22), __uint_as_float(hi_22));
                        float2 _f32x2_mul_b_274 = fma_f32x2_rn_noftz(av_23, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_23) : "l"(*(const unsigned long long*)&av_23), "l"(*(const unsigned long long*)&_f32x2_mul_b_274));
                        float2 far_23 = fma_f32x2_rn_noftz(w_10, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_23 = __as_u32(make_float2(max_noftz(near_23.x, far_23.x), max_noftz(near_23.y, far_23.y)).x) | __as_u32(v_12.x) & 2147483648u;
                        unsigned int hi_23 = __as_u32(make_float2(max_noftz(near_23.x, far_23.x), max_noftz(near_23.y, far_23.y)).y) | __as_u32(v_12.y) & 2147483648u;
                        float2 lnu_10 = make_float2(__uint_as_float(lo_23), __uint_as_float(hi_23));
                        float2 q_10 = make_float2(((x_12.x < 0.0f) ? 1.0f : p_10.x), ((x_12.y < 0.0f) ? 1.0f : p_10.y));
                        float2 post_10 = make_float2(((x_12.x < 0.0f) ? p_10.x : 1.0f), ((x_12.y < 0.0f) ? p_10.y : 1.0f));
                        float2 inner_10 = fma_f32x2_rn_noftz(bng_10, mul_f32x2_noftz(d1_10, q_10), mul_f32x2_noftz(mul_f32x2_noftz(e_10, make_float2(4.0f, 4.0f)), d2_10));
                        float2 _f32x2_mul_a_275 = mul_f32x2_noftz(mul_f32x2_noftz(m1_10, lnu_10), mul_f32x2_noftz(dw_12, inner_10));
                        float2 dg_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_275), "l"(*(const unsigned long long*)&post_10));
                        float2 _f32x2_mul_a_276 = mul_f32x2_noftz(mul_f32x2_noftz(m1_10, bng_10), mul_f32x2_noftz(mul_f32x2_noftz(w_10, make_float2(4.0f, 4.0f)), d12_10));
                        float2 du_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_276), "l"(*(const unsigned long long*)&post_10));
                        g0[4] = __as_u32(__float22bfloat162_rn(dg_10));
                        u0[4] = __as_u32(__float22bfloat162_rn(du_10));
                        float2 x_13 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[5]));
                        float2 v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[5]));
                        float2 d_13 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[5]));
                        float _abs_277;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_277) : "f"(x_13.x));
                        float _abs_278;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_278) : "f"(x_13.y));
                        float2 ax_24 = make_float2(_abs_277, _abs_278);
                        float _abs_279;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_279) : "f"(v_13.x));
                        float _abs_280;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_280) : "f"(v_13.y));
                        float2 av_24 = make_float2(_abs_279, _abs_280);
                        float2 _f32x2_mul_b_281 = make_float2(k1, k1);
                        float2 te_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_11) : "l"(*(const unsigned long long*)&ax_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_281));
                        float2 _f32x2_mul_b_282 = make_float2(k2, k2);
                        float2 tw_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_11) : "l"(*(const unsigned long long*)&av_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_282));
                        float _exp2_283 = approx_exp2(te_11.x);
                        float _exp2_284 = approx_exp2(te_11.y);
                        float2 e_11 = make_float2(_exp2_283, _exp2_284);
                        float _exp2_285 = approx_exp2(tw_11.x);
                        float _exp2_286 = approx_exp2(tw_11.y);
                        float2 w_11 = make_float2(_exp2_285, _exp2_286);
                        float2 p_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_11) : "l"(*(const unsigned long long*)&e_11), "l"(*(const unsigned long long*)&e_11));
                        float2 d1_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_11);
                        float2 d2_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_11);
                        float2 dw_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_11);
                        float2 ng_11 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_11);
                        float2 nu_11 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_11);
                        float _abs_287;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_287) : "f"(x_13.x));
                        float _abs_288;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_288) : "f"(x_13.y));
                        float2 ax_25 = make_float2(_abs_287, _abs_288);
                        float _abs_289;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_289) : "f"(v_13.x));
                        float _abs_290;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_290) : "f"(v_13.y));
                        float2 av_25 = make_float2(_abs_289, _abs_290);
                        float2 d12_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_11) : "l"(*(const unsigned long long*)&d1_11), "l"(*(const unsigned long long*)&d2_11));
                        float both_11 = approx_rcp(mul_f32x2_noftz(d12_11, dw_13).x * mul_f32x2_noftz(d12_11, dw_13).y);
                        float2 _f32x2_mul_a_291 = make_float2(mul_f32x2_noftz(d12_11, dw_13).y, mul_f32x2_noftz(d12_11, dw_13).x);
                        float2 _f32x2_mul_b_292 = make_float2(both_11, both_11);
                        float2 r_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_25) : "l"(*(const unsigned long long*)&_f32x2_mul_a_291), "l"(*(const unsigned long long*)&_f32x2_mul_b_292));
                        float2 r_24 = r_25;
                        float2 _f32x2_mul_b_293 = mul_f32x2_noftz(r_24, r_24);
                        float2 m1_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_11) : "l"(*(const unsigned long long*)&d_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_293));
                        float2 _f32x2_mul_b_294 = fma_f32x2_rn_noftz(ax_25, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_24) : "l"(*(const unsigned long long*)&ax_25), "l"(*(const unsigned long long*)&_f32x2_mul_b_294));
                        float2 far_24 = fma_f32x2_rn_noftz(e_11, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_24 = __as_u32(make_float2(max_noftz(near_24.x, far_24.x), max_noftz(near_24.y, far_24.y)).x) | __as_u32(x_13.x) & 2147483648u;
                        unsigned int hi_24 = __as_u32(make_float2(max_noftz(near_24.x, far_24.x), max_noftz(near_24.y, far_24.y)).y) | __as_u32(x_13.y) & 2147483648u;
                        float2 bng_11 = make_float2(__uint_as_float(lo_24), __uint_as_float(hi_24));
                        float2 _f32x2_mul_b_295 = fma_f32x2_rn_noftz(av_25, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_25) : "l"(*(const unsigned long long*)&av_25), "l"(*(const unsigned long long*)&_f32x2_mul_b_295));
                        float2 far_25 = fma_f32x2_rn_noftz(w_11, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_25 = __as_u32(make_float2(max_noftz(near_25.x, far_25.x), max_noftz(near_25.y, far_25.y)).x) | __as_u32(v_13.x) & 2147483648u;
                        unsigned int hi_25 = __as_u32(make_float2(max_noftz(near_25.x, far_25.x), max_noftz(near_25.y, far_25.y)).y) | __as_u32(v_13.y) & 2147483648u;
                        float2 lnu_11 = make_float2(__uint_as_float(lo_25), __uint_as_float(hi_25));
                        float2 q_11 = make_float2(((x_13.x < 0.0f) ? 1.0f : p_11.x), ((x_13.y < 0.0f) ? 1.0f : p_11.y));
                        float2 post_11 = make_float2(((x_13.x < 0.0f) ? p_11.x : 1.0f), ((x_13.y < 0.0f) ? p_11.y : 1.0f));
                        float2 inner_11 = fma_f32x2_rn_noftz(bng_11, mul_f32x2_noftz(d1_11, q_11), mul_f32x2_noftz(mul_f32x2_noftz(e_11, make_float2(4.0f, 4.0f)), d2_11));
                        float2 _f32x2_mul_a_296 = mul_f32x2_noftz(mul_f32x2_noftz(m1_11, lnu_11), mul_f32x2_noftz(dw_13, inner_11));
                        float2 dg_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_296), "l"(*(const unsigned long long*)&post_11));
                        float2 _f32x2_mul_a_297 = mul_f32x2_noftz(mul_f32x2_noftz(m1_11, bng_11), mul_f32x2_noftz(mul_f32x2_noftz(w_11, make_float2(4.0f, 4.0f)), d12_11));
                        float2 du_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_297), "l"(*(const unsigned long long*)&post_11));
                        g0[5] = __as_u32(__float22bfloat162_rn(dg_11));
                        u0[5] = __as_u32(__float22bfloat162_rn(du_11));
                        float2 x_14 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[6]));
                        float2 v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[6]));
                        float2 d_14 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[6]));
                        float _abs_298;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_298) : "f"(x_14.x));
                        float _abs_299;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_299) : "f"(x_14.y));
                        float2 ax_26 = make_float2(_abs_298, _abs_299);
                        float _abs_300;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_300) : "f"(v_14.x));
                        float _abs_301;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_301) : "f"(v_14.y));
                        float2 av_26 = make_float2(_abs_300, _abs_301);
                        float2 _f32x2_mul_b_302 = make_float2(k1, k1);
                        float2 te_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_12) : "l"(*(const unsigned long long*)&ax_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_302));
                        float2 _f32x2_mul_b_303 = make_float2(k2, k2);
                        float2 tw_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_12) : "l"(*(const unsigned long long*)&av_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_303));
                        float _exp2_304 = approx_exp2(te_12.x);
                        float _exp2_305 = approx_exp2(te_12.y);
                        float2 e_12 = make_float2(_exp2_304, _exp2_305);
                        float _exp2_306 = approx_exp2(tw_12.x);
                        float _exp2_307 = approx_exp2(tw_12.y);
                        float2 w_12 = make_float2(_exp2_306, _exp2_307);
                        float2 p_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_12) : "l"(*(const unsigned long long*)&e_12), "l"(*(const unsigned long long*)&e_12));
                        float2 d1_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_12);
                        float2 d2_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_12);
                        float2 dw_14 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_12);
                        float2 ng_12 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_12);
                        float2 nu_12 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_12);
                        float _abs_308;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_308) : "f"(x_14.x));
                        float _abs_309;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_309) : "f"(x_14.y));
                        float2 ax_27 = make_float2(_abs_308, _abs_309);
                        float _abs_310;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_310) : "f"(v_14.x));
                        float _abs_311;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_311) : "f"(v_14.y));
                        float2 av_27 = make_float2(_abs_310, _abs_311);
                        float2 d12_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_12) : "l"(*(const unsigned long long*)&d1_12), "l"(*(const unsigned long long*)&d2_12));
                        float both_12 = approx_rcp(mul_f32x2_noftz(d12_12, dw_14).x * mul_f32x2_noftz(d12_12, dw_14).y);
                        float2 _f32x2_mul_a_312 = make_float2(mul_f32x2_noftz(d12_12, dw_14).y, mul_f32x2_noftz(d12_12, dw_14).x);
                        float2 _f32x2_mul_b_313 = make_float2(both_12, both_12);
                        float2 r_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_27) : "l"(*(const unsigned long long*)&_f32x2_mul_a_312), "l"(*(const unsigned long long*)&_f32x2_mul_b_313));
                        float2 r_26 = r_27;
                        float2 _f32x2_mul_b_314 = mul_f32x2_noftz(r_26, r_26);
                        float2 m1_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_12) : "l"(*(const unsigned long long*)&d_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_314));
                        float2 _f32x2_mul_b_315 = fma_f32x2_rn_noftz(ax_27, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_26) : "l"(*(const unsigned long long*)&ax_27), "l"(*(const unsigned long long*)&_f32x2_mul_b_315));
                        float2 far_26 = fma_f32x2_rn_noftz(e_12, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_26 = __as_u32(make_float2(max_noftz(near_26.x, far_26.x), max_noftz(near_26.y, far_26.y)).x) | __as_u32(x_14.x) & 2147483648u;
                        unsigned int hi_26 = __as_u32(make_float2(max_noftz(near_26.x, far_26.x), max_noftz(near_26.y, far_26.y)).y) | __as_u32(x_14.y) & 2147483648u;
                        float2 bng_12 = make_float2(__uint_as_float(lo_26), __uint_as_float(hi_26));
                        float2 _f32x2_mul_b_316 = fma_f32x2_rn_noftz(av_27, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_27) : "l"(*(const unsigned long long*)&av_27), "l"(*(const unsigned long long*)&_f32x2_mul_b_316));
                        float2 far_27 = fma_f32x2_rn_noftz(w_12, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_27 = __as_u32(make_float2(max_noftz(near_27.x, far_27.x), max_noftz(near_27.y, far_27.y)).x) | __as_u32(v_14.x) & 2147483648u;
                        unsigned int hi_27 = __as_u32(make_float2(max_noftz(near_27.x, far_27.x), max_noftz(near_27.y, far_27.y)).y) | __as_u32(v_14.y) & 2147483648u;
                        float2 lnu_12 = make_float2(__uint_as_float(lo_27), __uint_as_float(hi_27));
                        float2 q_12 = make_float2(((x_14.x < 0.0f) ? 1.0f : p_12.x), ((x_14.y < 0.0f) ? 1.0f : p_12.y));
                        float2 post_12 = make_float2(((x_14.x < 0.0f) ? p_12.x : 1.0f), ((x_14.y < 0.0f) ? p_12.y : 1.0f));
                        float2 inner_12 = fma_f32x2_rn_noftz(bng_12, mul_f32x2_noftz(d1_12, q_12), mul_f32x2_noftz(mul_f32x2_noftz(e_12, make_float2(4.0f, 4.0f)), d2_12));
                        float2 _f32x2_mul_a_317 = mul_f32x2_noftz(mul_f32x2_noftz(m1_12, lnu_12), mul_f32x2_noftz(dw_14, inner_12));
                        float2 dg_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_317), "l"(*(const unsigned long long*)&post_12));
                        float2 _f32x2_mul_a_318 = mul_f32x2_noftz(mul_f32x2_noftz(m1_12, bng_12), mul_f32x2_noftz(mul_f32x2_noftz(w_12, make_float2(4.0f, 4.0f)), d12_12));
                        float2 du_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_318), "l"(*(const unsigned long long*)&post_12));
                        g0[6] = __as_u32(__float22bfloat162_rn(dg_12));
                        u0[6] = __as_u32(__float22bfloat162_rn(du_12));
                        float2 x_15 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[7]));
                        float2 v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[7]));
                        float2 d_15 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[7]));
                        float _abs_319;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_319) : "f"(x_15.x));
                        float _abs_320;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_320) : "f"(x_15.y));
                        float2 ax_28 = make_float2(_abs_319, _abs_320);
                        float _abs_321;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_321) : "f"(v_15.x));
                        float _abs_322;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_322) : "f"(v_15.y));
                        float2 av_28 = make_float2(_abs_321, _abs_322);
                        float2 _f32x2_mul_b_323 = make_float2(k1, k1);
                        float2 te_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_13) : "l"(*(const unsigned long long*)&ax_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_323));
                        float2 _f32x2_mul_b_324 = make_float2(k2, k2);
                        float2 tw_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_13) : "l"(*(const unsigned long long*)&av_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_324));
                        float _exp2_325 = approx_exp2(te_13.x);
                        float _exp2_326 = approx_exp2(te_13.y);
                        float2 e_13 = make_float2(_exp2_325, _exp2_326);
                        float _exp2_327 = approx_exp2(tw_13.x);
                        float _exp2_328 = approx_exp2(tw_13.y);
                        float2 w_13 = make_float2(_exp2_327, _exp2_328);
                        float2 p_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_13) : "l"(*(const unsigned long long*)&e_13), "l"(*(const unsigned long long*)&e_13));
                        float2 d1_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_13);
                        float2 d2_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_13);
                        float2 dw_15 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_13);
                        float2 ng_13 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_13);
                        float2 nu_13 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_13);
                        float _abs_329;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_329) : "f"(x_15.x));
                        float _abs_330;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_330) : "f"(x_15.y));
                        float2 ax_29 = make_float2(_abs_329, _abs_330);
                        float _abs_331;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_331) : "f"(v_15.x));
                        float _abs_332;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_332) : "f"(v_15.y));
                        float2 av_29 = make_float2(_abs_331, _abs_332);
                        float2 d12_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_13) : "l"(*(const unsigned long long*)&d1_13), "l"(*(const unsigned long long*)&d2_13));
                        float both_13 = approx_rcp(mul_f32x2_noftz(d12_13, dw_15).x * mul_f32x2_noftz(d12_13, dw_15).y);
                        float2 _f32x2_mul_a_333 = make_float2(mul_f32x2_noftz(d12_13, dw_15).y, mul_f32x2_noftz(d12_13, dw_15).x);
                        float2 _f32x2_mul_b_334 = make_float2(both_13, both_13);
                        float2 r_29;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_29) : "l"(*(const unsigned long long*)&_f32x2_mul_a_333), "l"(*(const unsigned long long*)&_f32x2_mul_b_334));
                        float2 r_28 = r_29;
                        float2 _f32x2_mul_b_335 = mul_f32x2_noftz(r_28, r_28);
                        float2 m1_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_13) : "l"(*(const unsigned long long*)&d_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_335));
                        float2 _f32x2_mul_b_336 = fma_f32x2_rn_noftz(ax_29, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_28;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_28) : "l"(*(const unsigned long long*)&ax_29), "l"(*(const unsigned long long*)&_f32x2_mul_b_336));
                        float2 far_28 = fma_f32x2_rn_noftz(e_13, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_28 = __as_u32(make_float2(max_noftz(near_28.x, far_28.x), max_noftz(near_28.y, far_28.y)).x) | __as_u32(x_15.x) & 2147483648u;
                        unsigned int hi_28 = __as_u32(make_float2(max_noftz(near_28.x, far_28.x), max_noftz(near_28.y, far_28.y)).y) | __as_u32(x_15.y) & 2147483648u;
                        float2 bng_13 = make_float2(__uint_as_float(lo_28), __uint_as_float(hi_28));
                        float2 _f32x2_mul_b_337 = fma_f32x2_rn_noftz(av_29, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_29;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_29) : "l"(*(const unsigned long long*)&av_29), "l"(*(const unsigned long long*)&_f32x2_mul_b_337));
                        float2 far_29 = fma_f32x2_rn_noftz(w_13, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_29 = __as_u32(make_float2(max_noftz(near_29.x, far_29.x), max_noftz(near_29.y, far_29.y)).x) | __as_u32(v_15.x) & 2147483648u;
                        unsigned int hi_29 = __as_u32(make_float2(max_noftz(near_29.x, far_29.x), max_noftz(near_29.y, far_29.y)).y) | __as_u32(v_15.y) & 2147483648u;
                        float2 lnu_13 = make_float2(__uint_as_float(lo_29), __uint_as_float(hi_29));
                        float2 q_13 = make_float2(((x_15.x < 0.0f) ? 1.0f : p_13.x), ((x_15.y < 0.0f) ? 1.0f : p_13.y));
                        float2 post_13 = make_float2(((x_15.x < 0.0f) ? p_13.x : 1.0f), ((x_15.y < 0.0f) ? p_13.y : 1.0f));
                        float2 inner_13 = fma_f32x2_rn_noftz(bng_13, mul_f32x2_noftz(d1_13, q_13), mul_f32x2_noftz(mul_f32x2_noftz(e_13, make_float2(4.0f, 4.0f)), d2_13));
                        float2 _f32x2_mul_a_338 = mul_f32x2_noftz(mul_f32x2_noftz(m1_13, lnu_13), mul_f32x2_noftz(dw_15, inner_13));
                        float2 dg_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_338), "l"(*(const unsigned long long*)&post_13));
                        float2 _f32x2_mul_a_339 = mul_f32x2_noftz(mul_f32x2_noftz(m1_13, bng_13), mul_f32x2_noftz(mul_f32x2_noftz(w_13, make_float2(4.0f, 4.0f)), d12_13));
                        float2 du_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_339), "l"(*(const unsigned long long*)&post_13));
                        g0[7] = __as_u32(__float22bfloat162_rn(dg_13));
                        u0[7] = __as_u32(__float22bfloat162_rn(du_13));
                        if (global_row < rows) {
                            if (mis_dg == 0) {
                                {
                                    const unsigned* _raw_stv8_340 = reinterpret_cast<const unsigned*>(g0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff + (long long)c_off_1))), "r"(_raw_stv8_340[0]), "r"(_raw_stv8_340[1]), "r"(_raw_stv8_340[2]), "r"(_raw_stv8_340[3]), "r"(_raw_stv8_340[4]), "r"(_raw_stv8_340[5]), "r"(_raw_stv8_340[6]), "r"(_raw_stv8_340[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)c_off_1))[0] = reinterpret_cast<int4*>(g0)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)c_off_1 + 8ll))[0] = reinterpret_cast<int4*>(g0 + (4))[0];
                            }
                            if (mis_du == 0) {
                                {
                                    const unsigned* _raw_stv8_341 = reinterpret_cast<const unsigned*>(u0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff + (long long)c_off_1))), "r"(_raw_stv8_341[0]), "r"(_raw_stv8_341[1]), "r"(_raw_stv8_341[2]), "r"(_raw_stv8_341[3]), "r"(_raw_stv8_341[4]), "r"(_raw_stv8_341[5]), "r"(_raw_stv8_341[6]), "r"(_raw_stv8_341[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)c_off_1))[0] = reinterpret_cast<int4*>(u0)[0];
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)c_off_1 + 8ll))[0] = reinterpret_cast<int4*>(u0 + (4))[0];
                            }
                        }
                    }
                    if (elect_sync()) {
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((epilogue_done_addr + (epi_stage) * 8) & 0xFEFFFFFF) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("bar.sync 1, 256;" ::: "memory");
                    epi_stage += 1;
                    if (epi_stage == 2) { epi_stage = 0; _phase_mainloop_done ^= 1; }
                    mbarrier_wait(work_full_addr + (work_stage_2) * 8, _phase_work_full_2);
                    uint32_t clc_valid_2 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %0, 1, 0, p1;\n\t"
                        "}\n"
                        : "=r"(clc_valid_2)
                        : "r"(work_response_addr + work_stage_2 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_ctaid_2 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_ctaid_2)
                        : "r"(work_response_addr + work_stage_2 * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (work_stage_2) * 8), "r"(0) : "memory");
                    work_stage_2 += 1;
                    if (work_stage_2 == 4) { work_stage_2 = 0; _phase_work_full_2 ^= 1; }
                    if (clc_valid_2 == 0) {
                        break;
                    }
                    this_bid_2 = clc_ctaid_2 + (unsigned int)cta_rank;
                }
            } else {
                unsigned int this_bid_3 = bid;
                #pragma unroll 1
                for (unsigned int _tile_iter_3 = 0; _tile_iter_3 < num_cluster_tiles; _tile_iter_3++) {
                    int tiles_per_l_2 = m_tiles * n_tiles;
                    int tiles_per_group_2 = group_m * n_tiles;
                    int head_2 = (int)this_bid_3 / tiles_per_l_2;
                    int rem_2 = (int)this_bid_3 - head_2 * tiles_per_l_2;
                    int group_2 = rem_2 / tiles_per_group_2;
                    int first_m_2 = group_2 * group_m;
                    int remaining_2 = ((m_tiles - first_m_2) > (1) ? (m_tiles - first_m_2) : (1));
                    int group_size_2 = ((remaining_2 >= group_m) ? group_m : remaining_2);
                    int local_2 = rem_2 % tiles_per_group_2;
                    int bid_m_2 = first_m_2 + local_2 % group_size_2;
                    int bid_n_2 = local_2 / group_size_2;
                    int off_m_2 = bid_m_2 * 128;
                    int off_n_2 = bid_n_2 * 256;
                    int global_row_1 = off_m_2 + local_row;
                    int lane_addr_1 = taddr + (unsigned int)(epi_warp * 32 << 16) + epi_stage * 256 + (unsigned int)(row_half * 256) + (unsigned int)tmem_col0;
                    long long col_1 = (long long)(off_n_2 + slice_col0);
                    long long row_1 = (long long)global_row_1;
                    long long dgoff_1 = row_1 * d_gate_stride + col_1;
                    long long duoff_1 = row_1 * d_up_stride + col_1;
                    int mis_dg_1 = (int)((unsigned long long)(d_gate + dgoff_1) & 31ull);
                    int mis_du_1 = (int)((unsigned long long)(d_up + duoff_1) & 31ull);
                    alignas(8) unsigned int g0_1[8];
                    alignas(8) unsigned int u0_1[8];
                    unsigned int gate_box_addr_1 = smem_gu_addr + (unsigned int)(col_part * 16384);
                    unsigned int up_box_addr_1 = smem_gu_addr + (unsigned int)(32768 + col_part * 16384);
                    if (warp == 2) {
                        if (elect_sync()) {
                            tma_3d_gmem2smem(smem_gu_addr + 0, (&GATE), off_n_2, off_m_2, head_2, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 32768, (&UP), off_n_2, off_m_2, head_2, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 16384, (&GATE), off_n_2 + 128, off_m_2, head_2, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 49152, (&UP), off_n_2 + 128, off_m_2, head_2, gu_full_addr + (gu_stage) * 8);
                            mbarrier_arrive_expect_tx(gu_full_addr + (gu_stage) * 8, 65536);
                        }
                    }
                    mbarrier_wait(mainloop_done_addr + (epi_stage) * 8, _phase_mainloop_done);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    mbarrier_wait(gu_full_addr + (gu_stage) * 8, _phase_gu_full);
                    gu_stage += 1;
                    if (gu_stage == 2) { gu_stage = 0; _phase_gu_full ^= 1; }
                    #pragma unroll 1
                    for (int k_2 = 0; k_2 < 4; k_2++) {
                        int c_off_2 = k_2 * 16;
                        alignas(8) float acc_2[16];
                        tmem_ld_x16(&acc_2[0], lane_addr_1 + c_off_2);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        alignas(8) unsigned int dw_16[8];
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_2[_lp*2 + 0], acc_2[_lp*2+1 + 0]));
                            dw_16[_lp] = *(uint32_t*)&_bf2;
                        }
                        int col16_4 = 2 * k_2;
                        unsigned int boff_4 = (unsigned int)(local_row * 128 + ((col16_4 ^ local_row & 7) << 4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&g0_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(0) + 3]))
                            : "r"(gate_box_addr_1 + boff_4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&u0_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(0) + 3]))
                            : "r"(up_box_addr_1 + boff_4));
                        int col16_5 = 2 * k_2 + 1;
                        unsigned int boff_5 = (unsigned int)(local_row * 128 + ((col16_5 ^ local_row & 7) << 4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&g0_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(4) + 3]))
                            : "r"(gate_box_addr_1 + boff_5));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&u0_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(4) + 3]))
                            : "r"(up_box_addr_1 + boff_5));
                        if (global_row_1 < rows) {
                            if (store_dh != 0) {
                                long long dhoff_2 = row_1 * dh_stride + col_1;
                                int mis_dh_2 = (int)((unsigned long long)(dh_out + dhoff_2) & 31ull);
                                if (mis_dh_2 == 0) {
                                    {
                                        const unsigned* _raw_stv8_342 = reinterpret_cast<const unsigned*>(dw_16);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(dh_out + (dhoff_2 + (long long)c_off_2))), "r"(_raw_stv8_342[0]), "r"(_raw_stv8_342[1]), "r"(_raw_stv8_342[2]), "r"(_raw_stv8_342[3]), "r"(_raw_stv8_342[4]), "r"(_raw_stv8_342[5]), "r"(_raw_stv8_342[6]), "r"(_raw_stv8_342[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(dh_out + (dhoff_2 + (long long)c_off_2))[0] = reinterpret_cast<int4*>(dw_16)[0];
                                    reinterpret_cast<int4*>(dh_out + (dhoff_2 + (long long)c_off_2 + 8ll))[0] = reinterpret_cast<int4*>(dw_16 + (4))[0];
                                }
                            }
                        }
                        float2 x_16 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[0]));
                        float2 v_16 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[0]));
                        float2 d_16 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[0]));
                        float _abs_343;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_343) : "f"(x_16.x));
                        float _abs_344;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_344) : "f"(x_16.y));
                        float2 ax_30 = make_float2(_abs_343, _abs_344);
                        float _abs_345;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_345) : "f"(v_16.x));
                        float _abs_346;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_346) : "f"(v_16.y));
                        float2 av_30 = make_float2(_abs_345, _abs_346);
                        float2 _f32x2_mul_b_347 = make_float2(k1, k1);
                        float2 te_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_14) : "l"(*(const unsigned long long*)&ax_30), "l"(*(const unsigned long long*)&_f32x2_mul_b_347));
                        float2 _f32x2_mul_b_348 = make_float2(k2, k2);
                        float2 tw_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_14) : "l"(*(const unsigned long long*)&av_30), "l"(*(const unsigned long long*)&_f32x2_mul_b_348));
                        float _exp2_349 = approx_exp2(te_14.x);
                        float _exp2_350 = approx_exp2(te_14.y);
                        float2 e_14 = make_float2(_exp2_349, _exp2_350);
                        float _exp2_351 = approx_exp2(tw_14.x);
                        float _exp2_352 = approx_exp2(tw_14.y);
                        float2 w_14 = make_float2(_exp2_351, _exp2_352);
                        float2 _f32x2_mul_b_353 = make_float2(-1.442695f, -1.442695f);
                        float2 tp;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp) : "l"(*(const unsigned long long*)&ax_30), "l"(*(const unsigned long long*)&_f32x2_mul_b_353));
                        float _exp2_354 = approx_exp2_noftz(tp.x);
                        float _exp2_355 = approx_exp2_noftz(tp.y);
                        float2 p_14 = make_float2(_exp2_354, _exp2_355);
                        float2 d1_14 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_14);
                        float2 d2_14 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_14);
                        float2 dw_16_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_14);
                        float2 ng_14 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_14);
                        float2 nu_14 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_14);
                        float _abs_356;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_356) : "f"(x_16.x));
                        float _abs_357;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_357) : "f"(x_16.y));
                        float2 ax_31 = make_float2(_abs_356, _abs_357);
                        float _abs_358;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_358) : "f"(v_16.x));
                        float _abs_359;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_359) : "f"(v_16.y));
                        float2 av_31 = make_float2(_abs_358, _abs_359);
                        float2 d12_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_14) : "l"(*(const unsigned long long*)&d1_14), "l"(*(const unsigned long long*)&d2_14));
                        float both_14 = approx_rcp(mul_f32x2_noftz(d12_14, dw_16_1).x * mul_f32x2_noftz(d12_14, dw_16_1).y);
                        float2 _f32x2_mul_a_360 = make_float2(mul_f32x2_noftz(d12_14, dw_16_1).y, mul_f32x2_noftz(d12_14, dw_16_1).x);
                        float2 _f32x2_mul_b_361 = make_float2(both_14, both_14);
                        float2 r_30;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_30) : "l"(*(const unsigned long long*)&_f32x2_mul_a_360), "l"(*(const unsigned long long*)&_f32x2_mul_b_361));
                        float2 r_31 = r_30;
                        float2 _f32x2_mul_b_362 = mul_f32x2_noftz(r_31, r_31);
                        float2 m1_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_14) : "l"(*(const unsigned long long*)&d_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_362));
                        float2 _f32x2_mul_b_363 = fma_f32x2_rn_noftz(ax_31, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_30;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_30) : "l"(*(const unsigned long long*)&ax_31), "l"(*(const unsigned long long*)&_f32x2_mul_b_363));
                        float2 far_30 = fma_f32x2_rn_noftz(e_14, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_30 = __as_u32(make_float2(max_noftz(near_30.x, far_30.x), max_noftz(near_30.y, far_30.y)).x) | __as_u32(x_16.x) & 2147483648u;
                        unsigned int hi_30 = __as_u32(make_float2(max_noftz(near_30.x, far_30.x), max_noftz(near_30.y, far_30.y)).y) | __as_u32(x_16.y) & 2147483648u;
                        float2 bng_14 = make_float2(__uint_as_float(lo_30), __uint_as_float(hi_30));
                        float2 _f32x2_mul_b_364 = fma_f32x2_rn_noftz(av_31, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_30_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_30_1) : "l"(*(const unsigned long long*)&av_31), "l"(*(const unsigned long long*)&_f32x2_mul_b_364));
                        float2 far_30_1 = fma_f32x2_rn_noftz(w_14, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_30_1 = __as_u32(make_float2(max_noftz(near_30_1.x, far_30_1.x), max_noftz(near_30_1.y, far_30_1.y)).x) | __as_u32(v_16.x) & 2147483648u;
                        unsigned int hi_30_1 = __as_u32(make_float2(max_noftz(near_30_1.x, far_30_1.x), max_noftz(near_30_1.y, far_30_1.y)).y) | __as_u32(v_16.y) & 2147483648u;
                        float2 lnu_14 = make_float2(__uint_as_float(lo_30_1), __uint_as_float(hi_30_1));
                        float2 q_14 = make_float2(((x_16.x < 0.0f) ? 1.0f : p_14.x), ((x_16.y < 0.0f) ? 1.0f : p_14.y));
                        float2 post_14 = make_float2(((x_16.x < 0.0f) ? p_14.x : 1.0f), ((x_16.y < 0.0f) ? p_14.y : 1.0f));
                        float2 inner_14 = fma_f32x2_rn_noftz(bng_14, mul_f32x2_noftz(d1_14, q_14), mul_f32x2_noftz(mul_f32x2_noftz(e_14, make_float2(4.0f, 4.0f)), d2_14));
                        float2 _f32x2_mul_a_365 = mul_f32x2_noftz(mul_f32x2_noftz(m1_14, lnu_14), mul_f32x2_noftz(dw_16_1, inner_14));
                        float2 dg_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_365), "l"(*(const unsigned long long*)&post_14));
                        float2 _f32x2_mul_a_366 = mul_f32x2_noftz(mul_f32x2_noftz(m1_14, bng_14), mul_f32x2_noftz(mul_f32x2_noftz(w_14, make_float2(4.0f, 4.0f)), d12_14));
                        float2 du_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_366), "l"(*(const unsigned long long*)&post_14));
                        g0_1[0] = __as_u32(__float22bfloat162_rn(dg_14));
                        u0_1[0] = __as_u32(__float22bfloat162_rn(du_14));
                        float2 x_17 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[1]));
                        float2 v_17 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[1]));
                        float2 d_17 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[1]));
                        float _abs_367;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_367) : "f"(x_17.x));
                        float _abs_368;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_368) : "f"(x_17.y));
                        float2 ax_31_1 = make_float2(_abs_367, _abs_368);
                        float _abs_369;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_369) : "f"(v_17.x));
                        float _abs_370;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_370) : "f"(v_17.y));
                        float2 av_31_1 = make_float2(_abs_369, _abs_370);
                        float2 _f32x2_mul_b_371 = make_float2(k1, k1);
                        float2 te_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_14_1) : "l"(*(const unsigned long long*)&ax_31_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_371));
                        float2 _f32x2_mul_b_372 = make_float2(k2, k2);
                        float2 tw_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_14_1) : "l"(*(const unsigned long long*)&av_31_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_372));
                        float _exp2_373 = approx_exp2(te_14_1.x);
                        float _exp2_374 = approx_exp2(te_14_1.y);
                        float2 e_14_1 = make_float2(_exp2_373, _exp2_374);
                        float _exp2_375 = approx_exp2(tw_14_1.x);
                        float _exp2_376 = approx_exp2(tw_14_1.y);
                        float2 w_14_1 = make_float2(_exp2_375, _exp2_376);
                        float2 _f32x2_mul_b_377 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_0) : "l"(*(const unsigned long long*)&ax_31_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_377));
                        float _exp2_378 = approx_exp2_noftz(tp_0.x);
                        float _exp2_379 = approx_exp2_noftz(tp_0.y);
                        float2 p_14_1 = make_float2(_exp2_378, _exp2_379);
                        float2 d1_14_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_14_1);
                        float2 d2_14_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_14_1);
                        float2 dw_17 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_14_1);
                        float2 ng_14_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_14_1);
                        float2 nu_14_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_14_1);
                        float _abs_380;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_380) : "f"(x_17.x));
                        float _abs_381;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_381) : "f"(x_17.y));
                        float2 ax_32 = make_float2(_abs_380, _abs_381);
                        float _abs_382;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_382) : "f"(v_17.x));
                        float _abs_383;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_383) : "f"(v_17.y));
                        float2 av_32 = make_float2(_abs_382, _abs_383);
                        float2 d12_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_14_1) : "l"(*(const unsigned long long*)&d1_14_1), "l"(*(const unsigned long long*)&d2_14_1));
                        float both_14_1 = approx_rcp(mul_f32x2_noftz(d12_14_1, dw_17).x * mul_f32x2_noftz(d12_14_1, dw_17).y);
                        float2 _f32x2_mul_a_384 = make_float2(mul_f32x2_noftz(d12_14_1, dw_17).y, mul_f32x2_noftz(d12_14_1, dw_17).x);
                        float2 _f32x2_mul_b_385 = make_float2(both_14_1, both_14_1);
                        float2 r_32;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_32) : "l"(*(const unsigned long long*)&_f32x2_mul_a_384), "l"(*(const unsigned long long*)&_f32x2_mul_b_385));
                        float2 r_31_1 = r_32;
                        float2 _f32x2_mul_b_386 = mul_f32x2_noftz(r_31_1, r_31_1);
                        float2 m1_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_14_1) : "l"(*(const unsigned long long*)&d_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_386));
                        float2 _f32x2_mul_b_387 = fma_f32x2_rn_noftz(ax_32, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_31;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_31) : "l"(*(const unsigned long long*)&ax_32), "l"(*(const unsigned long long*)&_f32x2_mul_b_387));
                        float2 far_31 = fma_f32x2_rn_noftz(e_14_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_31 = __as_u32(make_float2(max_noftz(near_31.x, far_31.x), max_noftz(near_31.y, far_31.y)).x) | __as_u32(x_17.x) & 2147483648u;
                        unsigned int hi_31 = __as_u32(make_float2(max_noftz(near_31.x, far_31.x), max_noftz(near_31.y, far_31.y)).y) | __as_u32(x_17.y) & 2147483648u;
                        float2 bng_14_1 = make_float2(__uint_as_float(lo_31), __uint_as_float(hi_31));
                        float2 _f32x2_mul_b_388 = fma_f32x2_rn_noftz(av_32, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_32;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_32) : "l"(*(const unsigned long long*)&av_32), "l"(*(const unsigned long long*)&_f32x2_mul_b_388));
                        float2 far_32 = fma_f32x2_rn_noftz(w_14_1, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_32 = __as_u32(make_float2(max_noftz(near_32.x, far_32.x), max_noftz(near_32.y, far_32.y)).x) | __as_u32(v_17.x) & 2147483648u;
                        unsigned int hi_32 = __as_u32(make_float2(max_noftz(near_32.x, far_32.x), max_noftz(near_32.y, far_32.y)).y) | __as_u32(v_17.y) & 2147483648u;
                        float2 lnu_14_1 = make_float2(__uint_as_float(lo_32), __uint_as_float(hi_32));
                        float2 q_14_1 = make_float2(((x_17.x < 0.0f) ? 1.0f : p_14_1.x), ((x_17.y < 0.0f) ? 1.0f : p_14_1.y));
                        float2 post_14_1 = make_float2(((x_17.x < 0.0f) ? p_14_1.x : 1.0f), ((x_17.y < 0.0f) ? p_14_1.y : 1.0f));
                        float2 inner_14_1 = fma_f32x2_rn_noftz(bng_14_1, mul_f32x2_noftz(d1_14_1, q_14_1), mul_f32x2_noftz(mul_f32x2_noftz(e_14_1, make_float2(4.0f, 4.0f)), d2_14_1));
                        float2 _f32x2_mul_a_389 = mul_f32x2_noftz(mul_f32x2_noftz(m1_14_1, lnu_14_1), mul_f32x2_noftz(dw_17, inner_14_1));
                        float2 dg_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_14_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_389), "l"(*(const unsigned long long*)&post_14_1));
                        float2 _f32x2_mul_a_390 = mul_f32x2_noftz(mul_f32x2_noftz(m1_14_1, bng_14_1), mul_f32x2_noftz(mul_f32x2_noftz(w_14_1, make_float2(4.0f, 4.0f)), d12_14_1));
                        float2 du_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_14_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_390), "l"(*(const unsigned long long*)&post_14_1));
                        g0_1[1] = __as_u32(__float22bfloat162_rn(dg_14_1));
                        u0_1[1] = __as_u32(__float22bfloat162_rn(du_14_1));
                        float2 x_18 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[2]));
                        float2 v_18 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[2]));
                        float2 d_18 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[2]));
                        float _abs_391;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_391) : "f"(x_18.x));
                        float _abs_392;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_392) : "f"(x_18.y));
                        float2 ax_33 = make_float2(_abs_391, _abs_392);
                        float _abs_393;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_393) : "f"(v_18.x));
                        float _abs_394;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_394) : "f"(v_18.y));
                        float2 av_33 = make_float2(_abs_393, _abs_394);
                        float2 _f32x2_mul_b_395 = make_float2(k1, k1);
                        float2 te_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_15) : "l"(*(const unsigned long long*)&ax_33), "l"(*(const unsigned long long*)&_f32x2_mul_b_395));
                        float2 _f32x2_mul_b_396 = make_float2(k2, k2);
                        float2 tw_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_15) : "l"(*(const unsigned long long*)&av_33), "l"(*(const unsigned long long*)&_f32x2_mul_b_396));
                        float _exp2_397 = approx_exp2(te_15.x);
                        float _exp2_398 = approx_exp2(te_15.y);
                        float2 e_15 = make_float2(_exp2_397, _exp2_398);
                        float _exp2_399 = approx_exp2(tw_15.x);
                        float _exp2_400 = approx_exp2(tw_15.y);
                        float2 w_15 = make_float2(_exp2_399, _exp2_400);
                        float2 _f32x2_mul_b_401 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_1) : "l"(*(const unsigned long long*)&ax_33), "l"(*(const unsigned long long*)&_f32x2_mul_b_401));
                        float _exp2_402 = approx_exp2_noftz(tp_1.x);
                        float _exp2_403 = approx_exp2_noftz(tp_1.y);
                        float2 p_15 = make_float2(_exp2_402, _exp2_403);
                        float2 d1_15 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_15);
                        float2 d2_15 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_15);
                        float2 dw_18 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_15);
                        float2 ng_15 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_15);
                        float2 nu_15 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_15);
                        float _abs_404;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_404) : "f"(x_18.x));
                        float _abs_405;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_405) : "f"(x_18.y));
                        float2 ax_34 = make_float2(_abs_404, _abs_405);
                        float _abs_406;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_406) : "f"(v_18.x));
                        float _abs_407;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_407) : "f"(v_18.y));
                        float2 av_34 = make_float2(_abs_406, _abs_407);
                        float2 d12_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_15) : "l"(*(const unsigned long long*)&d1_15), "l"(*(const unsigned long long*)&d2_15));
                        float both_15 = approx_rcp(mul_f32x2_noftz(d12_15, dw_18).x * mul_f32x2_noftz(d12_15, dw_18).y);
                        float2 _f32x2_mul_a_408 = make_float2(mul_f32x2_noftz(d12_15, dw_18).y, mul_f32x2_noftz(d12_15, dw_18).x);
                        float2 _f32x2_mul_b_409 = make_float2(both_15, both_15);
                        float2 r_34;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_34) : "l"(*(const unsigned long long*)&_f32x2_mul_a_408), "l"(*(const unsigned long long*)&_f32x2_mul_b_409));
                        float2 r_33 = r_34;
                        float2 _f32x2_mul_b_410 = mul_f32x2_noftz(r_33, r_33);
                        float2 m1_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_15) : "l"(*(const unsigned long long*)&d_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_410));
                        float2 _f32x2_mul_b_411 = fma_f32x2_rn_noftz(ax_34, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_33;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_33) : "l"(*(const unsigned long long*)&ax_34), "l"(*(const unsigned long long*)&_f32x2_mul_b_411));
                        float2 far_33 = fma_f32x2_rn_noftz(e_15, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_33 = __as_u32(make_float2(max_noftz(near_33.x, far_33.x), max_noftz(near_33.y, far_33.y)).x) | __as_u32(x_18.x) & 2147483648u;
                        unsigned int hi_33 = __as_u32(make_float2(max_noftz(near_33.x, far_33.x), max_noftz(near_33.y, far_33.y)).y) | __as_u32(x_18.y) & 2147483648u;
                        float2 bng_15 = make_float2(__uint_as_float(lo_33), __uint_as_float(hi_33));
                        float2 _f32x2_mul_b_412 = fma_f32x2_rn_noftz(av_34, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_34;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_34) : "l"(*(const unsigned long long*)&av_34), "l"(*(const unsigned long long*)&_f32x2_mul_b_412));
                        float2 far_34 = fma_f32x2_rn_noftz(w_15, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_34 = __as_u32(make_float2(max_noftz(near_34.x, far_34.x), max_noftz(near_34.y, far_34.y)).x) | __as_u32(v_18.x) & 2147483648u;
                        unsigned int hi_34 = __as_u32(make_float2(max_noftz(near_34.x, far_34.x), max_noftz(near_34.y, far_34.y)).y) | __as_u32(v_18.y) & 2147483648u;
                        float2 lnu_15 = make_float2(__uint_as_float(lo_34), __uint_as_float(hi_34));
                        float2 q_15 = make_float2(((x_18.x < 0.0f) ? 1.0f : p_15.x), ((x_18.y < 0.0f) ? 1.0f : p_15.y));
                        float2 post_15 = make_float2(((x_18.x < 0.0f) ? p_15.x : 1.0f), ((x_18.y < 0.0f) ? p_15.y : 1.0f));
                        float2 inner_15 = fma_f32x2_rn_noftz(bng_15, mul_f32x2_noftz(d1_15, q_15), mul_f32x2_noftz(mul_f32x2_noftz(e_15, make_float2(4.0f, 4.0f)), d2_15));
                        float2 _f32x2_mul_a_413 = mul_f32x2_noftz(mul_f32x2_noftz(m1_15, lnu_15), mul_f32x2_noftz(dw_18, inner_15));
                        float2 dg_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_413), "l"(*(const unsigned long long*)&post_15));
                        float2 _f32x2_mul_a_414 = mul_f32x2_noftz(mul_f32x2_noftz(m1_15, bng_15), mul_f32x2_noftz(mul_f32x2_noftz(w_15, make_float2(4.0f, 4.0f)), d12_15));
                        float2 du_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_414), "l"(*(const unsigned long long*)&post_15));
                        g0_1[2] = __as_u32(__float22bfloat162_rn(dg_15));
                        u0_1[2] = __as_u32(__float22bfloat162_rn(du_15));
                        float2 x_19 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[3]));
                        float2 v_19 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[3]));
                        float2 d_19 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[3]));
                        float _abs_415;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_415) : "f"(x_19.x));
                        float _abs_416;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_416) : "f"(x_19.y));
                        float2 ax_35 = make_float2(_abs_415, _abs_416);
                        float _abs_417;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_417) : "f"(v_19.x));
                        float _abs_418;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_418) : "f"(v_19.y));
                        float2 av_35 = make_float2(_abs_417, _abs_418);
                        float2 _f32x2_mul_b_419 = make_float2(k1, k1);
                        float2 te_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_16) : "l"(*(const unsigned long long*)&ax_35), "l"(*(const unsigned long long*)&_f32x2_mul_b_419));
                        float2 _f32x2_mul_b_420 = make_float2(k2, k2);
                        float2 tw_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_16) : "l"(*(const unsigned long long*)&av_35), "l"(*(const unsigned long long*)&_f32x2_mul_b_420));
                        float _exp2_421 = approx_exp2(te_16.x);
                        float _exp2_422 = approx_exp2(te_16.y);
                        float2 e_16 = make_float2(_exp2_421, _exp2_422);
                        float _exp2_423 = approx_exp2(tw_16.x);
                        float _exp2_424 = approx_exp2(tw_16.y);
                        float2 w_16 = make_float2(_exp2_423, _exp2_424);
                        float2 _f32x2_mul_b_425 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_2) : "l"(*(const unsigned long long*)&ax_35), "l"(*(const unsigned long long*)&_f32x2_mul_b_425));
                        float _exp2_426 = approx_exp2_noftz(tp_2.x);
                        float _exp2_427 = approx_exp2_noftz(tp_2.y);
                        float2 p_16 = make_float2(_exp2_426, _exp2_427);
                        float2 d1_16 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_16);
                        float2 d2_16 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_16);
                        float2 dw_19 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_16);
                        float2 ng_16 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_16);
                        float2 nu_16 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_16);
                        float _abs_428;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_428) : "f"(x_19.x));
                        float _abs_429;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_429) : "f"(x_19.y));
                        float2 ax_36 = make_float2(_abs_428, _abs_429);
                        float _abs_430;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_430) : "f"(v_19.x));
                        float _abs_431;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_431) : "f"(v_19.y));
                        float2 av_36 = make_float2(_abs_430, _abs_431);
                        float2 d12_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_16) : "l"(*(const unsigned long long*)&d1_16), "l"(*(const unsigned long long*)&d2_16));
                        float both_16 = approx_rcp(mul_f32x2_noftz(d12_16, dw_19).x * mul_f32x2_noftz(d12_16, dw_19).y);
                        float2 _f32x2_mul_a_432 = make_float2(mul_f32x2_noftz(d12_16, dw_19).y, mul_f32x2_noftz(d12_16, dw_19).x);
                        float2 _f32x2_mul_b_433 = make_float2(both_16, both_16);
                        float2 r_36;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_36) : "l"(*(const unsigned long long*)&_f32x2_mul_a_432), "l"(*(const unsigned long long*)&_f32x2_mul_b_433));
                        float2 r_35 = r_36;
                        float2 _f32x2_mul_b_434 = mul_f32x2_noftz(r_35, r_35);
                        float2 m1_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_16) : "l"(*(const unsigned long long*)&d_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_434));
                        float2 _f32x2_mul_b_435 = fma_f32x2_rn_noftz(ax_36, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_35;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_35) : "l"(*(const unsigned long long*)&ax_36), "l"(*(const unsigned long long*)&_f32x2_mul_b_435));
                        float2 far_35 = fma_f32x2_rn_noftz(e_16, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_35 = __as_u32(make_float2(max_noftz(near_35.x, far_35.x), max_noftz(near_35.y, far_35.y)).x) | __as_u32(x_19.x) & 2147483648u;
                        unsigned int hi_35 = __as_u32(make_float2(max_noftz(near_35.x, far_35.x), max_noftz(near_35.y, far_35.y)).y) | __as_u32(x_19.y) & 2147483648u;
                        float2 bng_16 = make_float2(__uint_as_float(lo_35), __uint_as_float(hi_35));
                        float2 _f32x2_mul_b_436 = fma_f32x2_rn_noftz(av_36, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_36;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_36) : "l"(*(const unsigned long long*)&av_36), "l"(*(const unsigned long long*)&_f32x2_mul_b_436));
                        float2 far_36 = fma_f32x2_rn_noftz(w_16, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_36 = __as_u32(make_float2(max_noftz(near_36.x, far_36.x), max_noftz(near_36.y, far_36.y)).x) | __as_u32(v_19.x) & 2147483648u;
                        unsigned int hi_36 = __as_u32(make_float2(max_noftz(near_36.x, far_36.x), max_noftz(near_36.y, far_36.y)).y) | __as_u32(v_19.y) & 2147483648u;
                        float2 lnu_16 = make_float2(__uint_as_float(lo_36), __uint_as_float(hi_36));
                        float2 q_16 = make_float2(((x_19.x < 0.0f) ? 1.0f : p_16.x), ((x_19.y < 0.0f) ? 1.0f : p_16.y));
                        float2 post_16 = make_float2(((x_19.x < 0.0f) ? p_16.x : 1.0f), ((x_19.y < 0.0f) ? p_16.y : 1.0f));
                        float2 inner_16 = fma_f32x2_rn_noftz(bng_16, mul_f32x2_noftz(d1_16, q_16), mul_f32x2_noftz(mul_f32x2_noftz(e_16, make_float2(4.0f, 4.0f)), d2_16));
                        float2 _f32x2_mul_a_437 = mul_f32x2_noftz(mul_f32x2_noftz(m1_16, lnu_16), mul_f32x2_noftz(dw_19, inner_16));
                        float2 dg_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_16) : "l"(*(const unsigned long long*)&_f32x2_mul_a_437), "l"(*(const unsigned long long*)&post_16));
                        float2 _f32x2_mul_a_438 = mul_f32x2_noftz(mul_f32x2_noftz(m1_16, bng_16), mul_f32x2_noftz(mul_f32x2_noftz(w_16, make_float2(4.0f, 4.0f)), d12_16));
                        float2 du_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_16) : "l"(*(const unsigned long long*)&_f32x2_mul_a_438), "l"(*(const unsigned long long*)&post_16));
                        g0_1[3] = __as_u32(__float22bfloat162_rn(dg_16));
                        u0_1[3] = __as_u32(__float22bfloat162_rn(du_16));
                        float2 x_20 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[4]));
                        float2 v_20 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[4]));
                        float2 d_20 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[4]));
                        float _abs_439;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_439) : "f"(x_20.x));
                        float _abs_440;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_440) : "f"(x_20.y));
                        float2 ax_37 = make_float2(_abs_439, _abs_440);
                        float _abs_441;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_441) : "f"(v_20.x));
                        float _abs_442;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_442) : "f"(v_20.y));
                        float2 av_37 = make_float2(_abs_441, _abs_442);
                        float2 _f32x2_mul_b_443 = make_float2(k1, k1);
                        float2 te_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_17) : "l"(*(const unsigned long long*)&ax_37), "l"(*(const unsigned long long*)&_f32x2_mul_b_443));
                        float2 _f32x2_mul_b_444 = make_float2(k2, k2);
                        float2 tw_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_17) : "l"(*(const unsigned long long*)&av_37), "l"(*(const unsigned long long*)&_f32x2_mul_b_444));
                        float _exp2_445 = approx_exp2(te_17.x);
                        float _exp2_446 = approx_exp2(te_17.y);
                        float2 e_17 = make_float2(_exp2_445, _exp2_446);
                        float _exp2_447 = approx_exp2(tw_17.x);
                        float _exp2_448 = approx_exp2(tw_17.y);
                        float2 w_17 = make_float2(_exp2_447, _exp2_448);
                        float2 _f32x2_mul_b_449 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_3) : "l"(*(const unsigned long long*)&ax_37), "l"(*(const unsigned long long*)&_f32x2_mul_b_449));
                        float _exp2_450 = approx_exp2_noftz(tp_3.x);
                        float _exp2_451 = approx_exp2_noftz(tp_3.y);
                        float2 p_17 = make_float2(_exp2_450, _exp2_451);
                        float2 d1_17 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_17);
                        float2 d2_17 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_17);
                        float2 dw_20 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_17);
                        float2 ng_17 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_17);
                        float2 nu_17 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_17);
                        float _abs_452;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_452) : "f"(x_20.x));
                        float _abs_453;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_453) : "f"(x_20.y));
                        float2 ax_38 = make_float2(_abs_452, _abs_453);
                        float _abs_454;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_454) : "f"(v_20.x));
                        float _abs_455;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_455) : "f"(v_20.y));
                        float2 av_38 = make_float2(_abs_454, _abs_455);
                        float2 d12_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_17) : "l"(*(const unsigned long long*)&d1_17), "l"(*(const unsigned long long*)&d2_17));
                        float both_17 = approx_rcp(mul_f32x2_noftz(d12_17, dw_20).x * mul_f32x2_noftz(d12_17, dw_20).y);
                        float2 _f32x2_mul_a_456 = make_float2(mul_f32x2_noftz(d12_17, dw_20).y, mul_f32x2_noftz(d12_17, dw_20).x);
                        float2 _f32x2_mul_b_457 = make_float2(both_17, both_17);
                        float2 r_38;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_38) : "l"(*(const unsigned long long*)&_f32x2_mul_a_456), "l"(*(const unsigned long long*)&_f32x2_mul_b_457));
                        float2 r_37 = r_38;
                        float2 _f32x2_mul_b_458 = mul_f32x2_noftz(r_37, r_37);
                        float2 m1_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_17) : "l"(*(const unsigned long long*)&d_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_458));
                        float2 _f32x2_mul_b_459 = fma_f32x2_rn_noftz(ax_38, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_37;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_37) : "l"(*(const unsigned long long*)&ax_38), "l"(*(const unsigned long long*)&_f32x2_mul_b_459));
                        float2 far_37 = fma_f32x2_rn_noftz(e_17, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_37 = __as_u32(make_float2(max_noftz(near_37.x, far_37.x), max_noftz(near_37.y, far_37.y)).x) | __as_u32(x_20.x) & 2147483648u;
                        unsigned int hi_37 = __as_u32(make_float2(max_noftz(near_37.x, far_37.x), max_noftz(near_37.y, far_37.y)).y) | __as_u32(x_20.y) & 2147483648u;
                        float2 bng_17 = make_float2(__uint_as_float(lo_37), __uint_as_float(hi_37));
                        float2 _f32x2_mul_b_460 = fma_f32x2_rn_noftz(av_38, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_38;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_38) : "l"(*(const unsigned long long*)&av_38), "l"(*(const unsigned long long*)&_f32x2_mul_b_460));
                        float2 far_38 = fma_f32x2_rn_noftz(w_17, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_38 = __as_u32(make_float2(max_noftz(near_38.x, far_38.x), max_noftz(near_38.y, far_38.y)).x) | __as_u32(v_20.x) & 2147483648u;
                        unsigned int hi_38 = __as_u32(make_float2(max_noftz(near_38.x, far_38.x), max_noftz(near_38.y, far_38.y)).y) | __as_u32(v_20.y) & 2147483648u;
                        float2 lnu_17 = make_float2(__uint_as_float(lo_38), __uint_as_float(hi_38));
                        float2 q_17 = make_float2(((x_20.x < 0.0f) ? 1.0f : p_17.x), ((x_20.y < 0.0f) ? 1.0f : p_17.y));
                        float2 post_17 = make_float2(((x_20.x < 0.0f) ? p_17.x : 1.0f), ((x_20.y < 0.0f) ? p_17.y : 1.0f));
                        float2 inner_17 = fma_f32x2_rn_noftz(bng_17, mul_f32x2_noftz(d1_17, q_17), mul_f32x2_noftz(mul_f32x2_noftz(e_17, make_float2(4.0f, 4.0f)), d2_17));
                        float2 _f32x2_mul_a_461 = mul_f32x2_noftz(mul_f32x2_noftz(m1_17, lnu_17), mul_f32x2_noftz(dw_20, inner_17));
                        float2 dg_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_461), "l"(*(const unsigned long long*)&post_17));
                        float2 _f32x2_mul_a_462 = mul_f32x2_noftz(mul_f32x2_noftz(m1_17, bng_17), mul_f32x2_noftz(mul_f32x2_noftz(w_17, make_float2(4.0f, 4.0f)), d12_17));
                        float2 du_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_462), "l"(*(const unsigned long long*)&post_17));
                        g0_1[4] = __as_u32(__float22bfloat162_rn(dg_17));
                        u0_1[4] = __as_u32(__float22bfloat162_rn(du_17));
                        float2 x_21 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[5]));
                        float2 v_21 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[5]));
                        float2 d_21 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[5]));
                        float _abs_463;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_463) : "f"(x_21.x));
                        float _abs_464;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_464) : "f"(x_21.y));
                        float2 ax_39 = make_float2(_abs_463, _abs_464);
                        float _abs_465;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_465) : "f"(v_21.x));
                        float _abs_466;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_466) : "f"(v_21.y));
                        float2 av_39 = make_float2(_abs_465, _abs_466);
                        float2 _f32x2_mul_b_467 = make_float2(k1, k1);
                        float2 te_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_18) : "l"(*(const unsigned long long*)&ax_39), "l"(*(const unsigned long long*)&_f32x2_mul_b_467));
                        float2 _f32x2_mul_b_468 = make_float2(k2, k2);
                        float2 tw_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_18) : "l"(*(const unsigned long long*)&av_39), "l"(*(const unsigned long long*)&_f32x2_mul_b_468));
                        float _exp2_469 = approx_exp2(te_18.x);
                        float _exp2_470 = approx_exp2(te_18.y);
                        float2 e_18 = make_float2(_exp2_469, _exp2_470);
                        float _exp2_471 = approx_exp2(tw_18.x);
                        float _exp2_472 = approx_exp2(tw_18.y);
                        float2 w_18 = make_float2(_exp2_471, _exp2_472);
                        float2 _f32x2_mul_b_473 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_4) : "l"(*(const unsigned long long*)&ax_39), "l"(*(const unsigned long long*)&_f32x2_mul_b_473));
                        float _exp2_474 = approx_exp2_noftz(tp_4.x);
                        float _exp2_475 = approx_exp2_noftz(tp_4.y);
                        float2 p_18 = make_float2(_exp2_474, _exp2_475);
                        float2 d1_18 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_18);
                        float2 d2_18 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_18);
                        float2 dw_21 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_18);
                        float2 ng_18 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_18);
                        float2 nu_18 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_18);
                        float _abs_476;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_476) : "f"(x_21.x));
                        float _abs_477;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_477) : "f"(x_21.y));
                        float2 ax_40 = make_float2(_abs_476, _abs_477);
                        float _abs_478;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_478) : "f"(v_21.x));
                        float _abs_479;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_479) : "f"(v_21.y));
                        float2 av_40 = make_float2(_abs_478, _abs_479);
                        float2 d12_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_18) : "l"(*(const unsigned long long*)&d1_18), "l"(*(const unsigned long long*)&d2_18));
                        float both_18 = approx_rcp(mul_f32x2_noftz(d12_18, dw_21).x * mul_f32x2_noftz(d12_18, dw_21).y);
                        float2 _f32x2_mul_a_480 = make_float2(mul_f32x2_noftz(d12_18, dw_21).y, mul_f32x2_noftz(d12_18, dw_21).x);
                        float2 _f32x2_mul_b_481 = make_float2(both_18, both_18);
                        float2 r_40;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_40) : "l"(*(const unsigned long long*)&_f32x2_mul_a_480), "l"(*(const unsigned long long*)&_f32x2_mul_b_481));
                        float2 r_39 = r_40;
                        float2 _f32x2_mul_b_482 = mul_f32x2_noftz(r_39, r_39);
                        float2 m1_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_18) : "l"(*(const unsigned long long*)&d_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_482));
                        float2 _f32x2_mul_b_483 = fma_f32x2_rn_noftz(ax_40, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_39;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_39) : "l"(*(const unsigned long long*)&ax_40), "l"(*(const unsigned long long*)&_f32x2_mul_b_483));
                        float2 far_39 = fma_f32x2_rn_noftz(e_18, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_39 = __as_u32(make_float2(max_noftz(near_39.x, far_39.x), max_noftz(near_39.y, far_39.y)).x) | __as_u32(x_21.x) & 2147483648u;
                        unsigned int hi_39 = __as_u32(make_float2(max_noftz(near_39.x, far_39.x), max_noftz(near_39.y, far_39.y)).y) | __as_u32(x_21.y) & 2147483648u;
                        float2 bng_18 = make_float2(__uint_as_float(lo_39), __uint_as_float(hi_39));
                        float2 _f32x2_mul_b_484 = fma_f32x2_rn_noftz(av_40, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_40;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_40) : "l"(*(const unsigned long long*)&av_40), "l"(*(const unsigned long long*)&_f32x2_mul_b_484));
                        float2 far_40 = fma_f32x2_rn_noftz(w_18, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_40 = __as_u32(make_float2(max_noftz(near_40.x, far_40.x), max_noftz(near_40.y, far_40.y)).x) | __as_u32(v_21.x) & 2147483648u;
                        unsigned int hi_40 = __as_u32(make_float2(max_noftz(near_40.x, far_40.x), max_noftz(near_40.y, far_40.y)).y) | __as_u32(v_21.y) & 2147483648u;
                        float2 lnu_18 = make_float2(__uint_as_float(lo_40), __uint_as_float(hi_40));
                        float2 q_18 = make_float2(((x_21.x < 0.0f) ? 1.0f : p_18.x), ((x_21.y < 0.0f) ? 1.0f : p_18.y));
                        float2 post_18 = make_float2(((x_21.x < 0.0f) ? p_18.x : 1.0f), ((x_21.y < 0.0f) ? p_18.y : 1.0f));
                        float2 inner_18 = fma_f32x2_rn_noftz(bng_18, mul_f32x2_noftz(d1_18, q_18), mul_f32x2_noftz(mul_f32x2_noftz(e_18, make_float2(4.0f, 4.0f)), d2_18));
                        float2 _f32x2_mul_a_485 = mul_f32x2_noftz(mul_f32x2_noftz(m1_18, lnu_18), mul_f32x2_noftz(dw_21, inner_18));
                        float2 dg_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_485), "l"(*(const unsigned long long*)&post_18));
                        float2 _f32x2_mul_a_486 = mul_f32x2_noftz(mul_f32x2_noftz(m1_18, bng_18), mul_f32x2_noftz(mul_f32x2_noftz(w_18, make_float2(4.0f, 4.0f)), d12_18));
                        float2 du_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_486), "l"(*(const unsigned long long*)&post_18));
                        g0_1[5] = __as_u32(__float22bfloat162_rn(dg_18));
                        u0_1[5] = __as_u32(__float22bfloat162_rn(du_18));
                        float2 x_22 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[6]));
                        float2 v_22 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[6]));
                        float2 d_22 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[6]));
                        float _abs_487;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_487) : "f"(x_22.x));
                        float _abs_488;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_488) : "f"(x_22.y));
                        float2 ax_41 = make_float2(_abs_487, _abs_488);
                        float _abs_489;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_489) : "f"(v_22.x));
                        float _abs_490;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_490) : "f"(v_22.y));
                        float2 av_41 = make_float2(_abs_489, _abs_490);
                        float2 _f32x2_mul_b_491 = make_float2(k1, k1);
                        float2 te_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_19) : "l"(*(const unsigned long long*)&ax_41), "l"(*(const unsigned long long*)&_f32x2_mul_b_491));
                        float2 _f32x2_mul_b_492 = make_float2(k2, k2);
                        float2 tw_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_19) : "l"(*(const unsigned long long*)&av_41), "l"(*(const unsigned long long*)&_f32x2_mul_b_492));
                        float _exp2_493 = approx_exp2(te_19.x);
                        float _exp2_494 = approx_exp2(te_19.y);
                        float2 e_19 = make_float2(_exp2_493, _exp2_494);
                        float _exp2_495 = approx_exp2(tw_19.x);
                        float _exp2_496 = approx_exp2(tw_19.y);
                        float2 w_19 = make_float2(_exp2_495, _exp2_496);
                        float2 _f32x2_mul_b_497 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_5) : "l"(*(const unsigned long long*)&ax_41), "l"(*(const unsigned long long*)&_f32x2_mul_b_497));
                        float _exp2_498 = approx_exp2_noftz(tp_5.x);
                        float _exp2_499 = approx_exp2_noftz(tp_5.y);
                        float2 p_19 = make_float2(_exp2_498, _exp2_499);
                        float2 d1_19 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_19);
                        float2 d2_19 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_19);
                        float2 dw_22 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_19);
                        float2 ng_19 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_19);
                        float2 nu_19 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_19);
                        float _abs_500;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_500) : "f"(x_22.x));
                        float _abs_501;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_501) : "f"(x_22.y));
                        float2 ax_42 = make_float2(_abs_500, _abs_501);
                        float _abs_502;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_502) : "f"(v_22.x));
                        float _abs_503;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_503) : "f"(v_22.y));
                        float2 av_42 = make_float2(_abs_502, _abs_503);
                        float2 d12_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_19) : "l"(*(const unsigned long long*)&d1_19), "l"(*(const unsigned long long*)&d2_19));
                        float both_19 = approx_rcp(mul_f32x2_noftz(d12_19, dw_22).x * mul_f32x2_noftz(d12_19, dw_22).y);
                        float2 _f32x2_mul_a_504 = make_float2(mul_f32x2_noftz(d12_19, dw_22).y, mul_f32x2_noftz(d12_19, dw_22).x);
                        float2 _f32x2_mul_b_505 = make_float2(both_19, both_19);
                        float2 r_42;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_42) : "l"(*(const unsigned long long*)&_f32x2_mul_a_504), "l"(*(const unsigned long long*)&_f32x2_mul_b_505));
                        float2 r_41 = r_42;
                        float2 _f32x2_mul_b_506 = mul_f32x2_noftz(r_41, r_41);
                        float2 m1_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_19) : "l"(*(const unsigned long long*)&d_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_506));
                        float2 _f32x2_mul_b_507 = fma_f32x2_rn_noftz(ax_42, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_41;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_41) : "l"(*(const unsigned long long*)&ax_42), "l"(*(const unsigned long long*)&_f32x2_mul_b_507));
                        float2 far_41 = fma_f32x2_rn_noftz(e_19, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_41 = __as_u32(make_float2(max_noftz(near_41.x, far_41.x), max_noftz(near_41.y, far_41.y)).x) | __as_u32(x_22.x) & 2147483648u;
                        unsigned int hi_41 = __as_u32(make_float2(max_noftz(near_41.x, far_41.x), max_noftz(near_41.y, far_41.y)).y) | __as_u32(x_22.y) & 2147483648u;
                        float2 bng_19 = make_float2(__uint_as_float(lo_41), __uint_as_float(hi_41));
                        float2 _f32x2_mul_b_508 = fma_f32x2_rn_noftz(av_42, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_42;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_42) : "l"(*(const unsigned long long*)&av_42), "l"(*(const unsigned long long*)&_f32x2_mul_b_508));
                        float2 far_42 = fma_f32x2_rn_noftz(w_19, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_42 = __as_u32(make_float2(max_noftz(near_42.x, far_42.x), max_noftz(near_42.y, far_42.y)).x) | __as_u32(v_22.x) & 2147483648u;
                        unsigned int hi_42 = __as_u32(make_float2(max_noftz(near_42.x, far_42.x), max_noftz(near_42.y, far_42.y)).y) | __as_u32(v_22.y) & 2147483648u;
                        float2 lnu_19 = make_float2(__uint_as_float(lo_42), __uint_as_float(hi_42));
                        float2 q_19 = make_float2(((x_22.x < 0.0f) ? 1.0f : p_19.x), ((x_22.y < 0.0f) ? 1.0f : p_19.y));
                        float2 post_19 = make_float2(((x_22.x < 0.0f) ? p_19.x : 1.0f), ((x_22.y < 0.0f) ? p_19.y : 1.0f));
                        float2 inner_19 = fma_f32x2_rn_noftz(bng_19, mul_f32x2_noftz(d1_19, q_19), mul_f32x2_noftz(mul_f32x2_noftz(e_19, make_float2(4.0f, 4.0f)), d2_19));
                        float2 _f32x2_mul_a_509 = mul_f32x2_noftz(mul_f32x2_noftz(m1_19, lnu_19), mul_f32x2_noftz(dw_22, inner_19));
                        float2 dg_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_509), "l"(*(const unsigned long long*)&post_19));
                        float2 _f32x2_mul_a_510 = mul_f32x2_noftz(mul_f32x2_noftz(m1_19, bng_19), mul_f32x2_noftz(mul_f32x2_noftz(w_19, make_float2(4.0f, 4.0f)), d12_19));
                        float2 du_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_510), "l"(*(const unsigned long long*)&post_19));
                        g0_1[6] = __as_u32(__float22bfloat162_rn(dg_19));
                        u0_1[6] = __as_u32(__float22bfloat162_rn(du_19));
                        float2 x_23 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[7]));
                        float2 v_23 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[7]));
                        float2 d_23 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[7]));
                        float _abs_511;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_511) : "f"(x_23.x));
                        float _abs_512;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_512) : "f"(x_23.y));
                        float2 ax_43 = make_float2(_abs_511, _abs_512);
                        float _abs_513;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_513) : "f"(v_23.x));
                        float _abs_514;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_514) : "f"(v_23.y));
                        float2 av_43 = make_float2(_abs_513, _abs_514);
                        float2 _f32x2_mul_b_515 = make_float2(k1, k1);
                        float2 te_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_20) : "l"(*(const unsigned long long*)&ax_43), "l"(*(const unsigned long long*)&_f32x2_mul_b_515));
                        float2 _f32x2_mul_b_516 = make_float2(k2, k2);
                        float2 tw_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_20) : "l"(*(const unsigned long long*)&av_43), "l"(*(const unsigned long long*)&_f32x2_mul_b_516));
                        float _exp2_517 = approx_exp2(te_20.x);
                        float _exp2_518 = approx_exp2(te_20.y);
                        float2 e_20 = make_float2(_exp2_517, _exp2_518);
                        float _exp2_519 = approx_exp2(tw_20.x);
                        float _exp2_520 = approx_exp2(tw_20.y);
                        float2 w_20 = make_float2(_exp2_519, _exp2_520);
                        float2 _f32x2_mul_b_521 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_6) : "l"(*(const unsigned long long*)&ax_43), "l"(*(const unsigned long long*)&_f32x2_mul_b_521));
                        float _exp2_522 = approx_exp2_noftz(tp_6.x);
                        float _exp2_523 = approx_exp2_noftz(tp_6.y);
                        float2 p_20 = make_float2(_exp2_522, _exp2_523);
                        float2 d1_20 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_20);
                        float2 d2_20 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_20);
                        float2 dw_23 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_20);
                        float2 ng_20 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_20);
                        float2 nu_20 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_20);
                        float _abs_524;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_524) : "f"(x_23.x));
                        float _abs_525;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_525) : "f"(x_23.y));
                        float2 ax_44 = make_float2(_abs_524, _abs_525);
                        float _abs_526;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_526) : "f"(v_23.x));
                        float _abs_527;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_527) : "f"(v_23.y));
                        float2 av_44 = make_float2(_abs_526, _abs_527);
                        float2 d12_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_20) : "l"(*(const unsigned long long*)&d1_20), "l"(*(const unsigned long long*)&d2_20));
                        float both_20 = approx_rcp(mul_f32x2_noftz(d12_20, dw_23).x * mul_f32x2_noftz(d12_20, dw_23).y);
                        float2 _f32x2_mul_a_528 = make_float2(mul_f32x2_noftz(d12_20, dw_23).y, mul_f32x2_noftz(d12_20, dw_23).x);
                        float2 _f32x2_mul_b_529 = make_float2(both_20, both_20);
                        float2 r_44;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_44) : "l"(*(const unsigned long long*)&_f32x2_mul_a_528), "l"(*(const unsigned long long*)&_f32x2_mul_b_529));
                        float2 r_43 = r_44;
                        float2 _f32x2_mul_b_530 = mul_f32x2_noftz(r_43, r_43);
                        float2 m1_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_20) : "l"(*(const unsigned long long*)&d_23), "l"(*(const unsigned long long*)&_f32x2_mul_b_530));
                        float2 _f32x2_mul_b_531 = fma_f32x2_rn_noftz(ax_44, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_43;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_43) : "l"(*(const unsigned long long*)&ax_44), "l"(*(const unsigned long long*)&_f32x2_mul_b_531));
                        float2 far_43 = fma_f32x2_rn_noftz(e_20, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_43 = __as_u32(make_float2(max_noftz(near_43.x, far_43.x), max_noftz(near_43.y, far_43.y)).x) | __as_u32(x_23.x) & 2147483648u;
                        unsigned int hi_43 = __as_u32(make_float2(max_noftz(near_43.x, far_43.x), max_noftz(near_43.y, far_43.y)).y) | __as_u32(x_23.y) & 2147483648u;
                        float2 bng_20 = make_float2(__uint_as_float(lo_43), __uint_as_float(hi_43));
                        float2 _f32x2_mul_b_532 = fma_f32x2_rn_noftz(av_44, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_44;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_44) : "l"(*(const unsigned long long*)&av_44), "l"(*(const unsigned long long*)&_f32x2_mul_b_532));
                        float2 far_44 = fma_f32x2_rn_noftz(w_20, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_44 = __as_u32(make_float2(max_noftz(near_44.x, far_44.x), max_noftz(near_44.y, far_44.y)).x) | __as_u32(v_23.x) & 2147483648u;
                        unsigned int hi_44 = __as_u32(make_float2(max_noftz(near_44.x, far_44.x), max_noftz(near_44.y, far_44.y)).y) | __as_u32(v_23.y) & 2147483648u;
                        float2 lnu_20 = make_float2(__uint_as_float(lo_44), __uint_as_float(hi_44));
                        float2 q_20 = make_float2(((x_23.x < 0.0f) ? 1.0f : p_20.x), ((x_23.y < 0.0f) ? 1.0f : p_20.y));
                        float2 post_20 = make_float2(((x_23.x < 0.0f) ? p_20.x : 1.0f), ((x_23.y < 0.0f) ? p_20.y : 1.0f));
                        float2 inner_20 = fma_f32x2_rn_noftz(bng_20, mul_f32x2_noftz(d1_20, q_20), mul_f32x2_noftz(mul_f32x2_noftz(e_20, make_float2(4.0f, 4.0f)), d2_20));
                        float2 _f32x2_mul_a_533 = mul_f32x2_noftz(mul_f32x2_noftz(m1_20, lnu_20), mul_f32x2_noftz(dw_23, inner_20));
                        float2 dg_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_20) : "l"(*(const unsigned long long*)&_f32x2_mul_a_533), "l"(*(const unsigned long long*)&post_20));
                        float2 _f32x2_mul_a_534 = mul_f32x2_noftz(mul_f32x2_noftz(m1_20, bng_20), mul_f32x2_noftz(mul_f32x2_noftz(w_20, make_float2(4.0f, 4.0f)), d12_20));
                        float2 du_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_20) : "l"(*(const unsigned long long*)&_f32x2_mul_a_534), "l"(*(const unsigned long long*)&post_20));
                        g0_1[7] = __as_u32(__float22bfloat162_rn(dg_20));
                        u0_1[7] = __as_u32(__float22bfloat162_rn(du_20));
                        if (global_row_1 < rows) {
                            if (mis_dg_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_535 = reinterpret_cast<const unsigned*>(g0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff_1 + (long long)c_off_2))), "r"(_raw_stv8_535[0]), "r"(_raw_stv8_535[1]), "r"(_raw_stv8_535[2]), "r"(_raw_stv8_535[3]), "r"(_raw_stv8_535[4]), "r"(_raw_stv8_535[5]), "r"(_raw_stv8_535[6]), "r"(_raw_stv8_535[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)c_off_2))[0] = reinterpret_cast<int4*>(g0_1)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)c_off_2 + 8ll))[0] = reinterpret_cast<int4*>(g0_1 + (4))[0];
                            }
                            if (mis_du_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_536 = reinterpret_cast<const unsigned*>(u0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff_1 + (long long)c_off_2))), "r"(_raw_stv8_536[0]), "r"(_raw_stv8_536[1]), "r"(_raw_stv8_536[2]), "r"(_raw_stv8_536[3]), "r"(_raw_stv8_536[4]), "r"(_raw_stv8_536[5]), "r"(_raw_stv8_536[6]), "r"(_raw_stv8_536[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)c_off_2))[0] = reinterpret_cast<int4*>(u0_1)[0];
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)c_off_2 + 8ll))[0] = reinterpret_cast<int4*>(u0_1 + (4))[0];
                            }
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("bar.sync 1, 256;" ::: "memory");
                    if (warp == 2) {
                        if (elect_sync()) {
                            tma_3d_gmem2smem(smem_gu_addr + 0, (&GATE), off_n_2 + 64, off_m_2, head_2, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 32768, (&UP), off_n_2 + 64, off_m_2, head_2, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 16384, (&GATE), off_n_2 + 128 + 64, off_m_2, head_2, gu_full_addr + (gu_stage) * 8);
                            tma_3d_gmem2smem(smem_gu_addr + 49152, (&UP), off_n_2 + 128 + 64, off_m_2, head_2, gu_full_addr + (gu_stage) * 8);
                            mbarrier_arrive_expect_tx(gu_full_addr + (gu_stage) * 8, 65536);
                        }
                    }
                    mbarrier_wait(gu_full_addr + (gu_stage) * 8, _phase_gu_full);
                    gu_stage += 1;
                    if (gu_stage == 2) { gu_stage = 0; _phase_gu_full ^= 1; }
                    #pragma unroll 1
                    for (int k_3 = 0; k_3 < 4; k_3++) {
                        int c_off_3 = 64 + k_3 * 16;
                        alignas(8) float acc_3[16];
                        tmem_ld_x16(&acc_3[0], lane_addr_1 + c_off_3);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        alignas(8) unsigned int dw_24[8];
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_3[_lp*2 + 0], acc_3[_lp*2+1 + 0]));
                            dw_24[_lp] = *(uint32_t*)&_bf2;
                        }
                        int col16_6 = 2 * k_3;
                        unsigned int boff_6 = (unsigned int)(local_row * 128 + ((col16_6 ^ local_row & 7) << 4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&g0_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(0) + 3]))
                            : "r"(gate_box_addr_1 + boff_6));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&u0_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(0) + 3]))
                            : "r"(up_box_addr_1 + boff_6));
                        int col16_7 = 2 * k_3 + 1;
                        unsigned int boff_7 = (unsigned int)(local_row * 128 + ((col16_7 ^ local_row & 7) << 4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&g0_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g0_1[(4) + 3]))
                            : "r"(gate_box_addr_1 + boff_7));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&u0_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&u0_1[(4) + 3]))
                            : "r"(up_box_addr_1 + boff_7));
                        if (global_row_1 < rows) {
                            if (store_dh != 0) {
                                long long dhoff_3 = row_1 * dh_stride + col_1;
                                int mis_dh_3 = (int)((unsigned long long)(dh_out + dhoff_3) & 31ull);
                                if (mis_dh_3 == 0) {
                                    {
                                        const unsigned* _raw_stv8_537 = reinterpret_cast<const unsigned*>(dw_24);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(dh_out + (dhoff_3 + (long long)c_off_3))), "r"(_raw_stv8_537[0]), "r"(_raw_stv8_537[1]), "r"(_raw_stv8_537[2]), "r"(_raw_stv8_537[3]), "r"(_raw_stv8_537[4]), "r"(_raw_stv8_537[5]), "r"(_raw_stv8_537[6]), "r"(_raw_stv8_537[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(dh_out + (dhoff_3 + (long long)c_off_3))[0] = reinterpret_cast<int4*>(dw_24)[0];
                                    reinterpret_cast<int4*>(dh_out + (dhoff_3 + (long long)c_off_3 + 8ll))[0] = reinterpret_cast<int4*>(dw_24 + (4))[0];
                                }
                            }
                        }
                        float2 x_24 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[0]));
                        float2 v_24 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[0]));
                        float2 d_24 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[0]));
                        float _abs_538;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_538) : "f"(x_24.x));
                        float _abs_539;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_539) : "f"(x_24.y));
                        float2 ax_45 = make_float2(_abs_538, _abs_539);
                        float _abs_540;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_540) : "f"(v_24.x));
                        float _abs_541;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_541) : "f"(v_24.y));
                        float2 av_45 = make_float2(_abs_540, _abs_541);
                        float2 _f32x2_mul_b_542 = make_float2(k1, k1);
                        float2 te_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_21) : "l"(*(const unsigned long long*)&ax_45), "l"(*(const unsigned long long*)&_f32x2_mul_b_542));
                        float2 _f32x2_mul_b_543 = make_float2(k2, k2);
                        float2 tw_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_21) : "l"(*(const unsigned long long*)&av_45), "l"(*(const unsigned long long*)&_f32x2_mul_b_543));
                        float _exp2_544 = approx_exp2(te_21.x);
                        float _exp2_545 = approx_exp2(te_21.y);
                        float2 e_21 = make_float2(_exp2_544, _exp2_545);
                        float _exp2_546 = approx_exp2(tw_21.x);
                        float _exp2_547 = approx_exp2(tw_21.y);
                        float2 w_21 = make_float2(_exp2_546, _exp2_547);
                        float2 _f32x2_mul_b_548 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_7) : "l"(*(const unsigned long long*)&ax_45), "l"(*(const unsigned long long*)&_f32x2_mul_b_548));
                        float _exp2_549 = approx_exp2_noftz(tp_7.x);
                        float _exp2_550 = approx_exp2_noftz(tp_7.y);
                        float2 p_21 = make_float2(_exp2_549, _exp2_550);
                        float2 d1_21 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_21);
                        float2 d2_21 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_21);
                        float2 dw_24_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_21);
                        float2 ng_21 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_21);
                        float2 nu_21 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_21);
                        float _abs_551;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_551) : "f"(x_24.x));
                        float _abs_552;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_552) : "f"(x_24.y));
                        float2 ax_46 = make_float2(_abs_551, _abs_552);
                        float _abs_553;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_553) : "f"(v_24.x));
                        float _abs_554;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_554) : "f"(v_24.y));
                        float2 av_46 = make_float2(_abs_553, _abs_554);
                        float2 d12_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_21) : "l"(*(const unsigned long long*)&d1_21), "l"(*(const unsigned long long*)&d2_21));
                        float both_21 = approx_rcp(mul_f32x2_noftz(d12_21, dw_24_1).x * mul_f32x2_noftz(d12_21, dw_24_1).y);
                        float2 _f32x2_mul_a_555 = make_float2(mul_f32x2_noftz(d12_21, dw_24_1).y, mul_f32x2_noftz(d12_21, dw_24_1).x);
                        float2 _f32x2_mul_b_556 = make_float2(both_21, both_21);
                        float2 r_45;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_45) : "l"(*(const unsigned long long*)&_f32x2_mul_a_555), "l"(*(const unsigned long long*)&_f32x2_mul_b_556));
                        float2 r_46 = r_45;
                        float2 _f32x2_mul_b_557 = mul_f32x2_noftz(r_46, r_46);
                        float2 m1_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_21) : "l"(*(const unsigned long long*)&d_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_557));
                        float2 _f32x2_mul_b_558 = fma_f32x2_rn_noftz(ax_46, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_45;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_45) : "l"(*(const unsigned long long*)&ax_46), "l"(*(const unsigned long long*)&_f32x2_mul_b_558));
                        float2 far_45 = fma_f32x2_rn_noftz(e_21, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_45 = __as_u32(make_float2(max_noftz(near_45.x, far_45.x), max_noftz(near_45.y, far_45.y)).x) | __as_u32(x_24.x) & 2147483648u;
                        unsigned int hi_45 = __as_u32(make_float2(max_noftz(near_45.x, far_45.x), max_noftz(near_45.y, far_45.y)).y) | __as_u32(x_24.y) & 2147483648u;
                        float2 bng_21 = make_float2(__uint_as_float(lo_45), __uint_as_float(hi_45));
                        float2 _f32x2_mul_b_559 = fma_f32x2_rn_noftz(av_46, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_45_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_45_1) : "l"(*(const unsigned long long*)&av_46), "l"(*(const unsigned long long*)&_f32x2_mul_b_559));
                        float2 far_45_1 = fma_f32x2_rn_noftz(w_21, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_45_1 = __as_u32(make_float2(max_noftz(near_45_1.x, far_45_1.x), max_noftz(near_45_1.y, far_45_1.y)).x) | __as_u32(v_24.x) & 2147483648u;
                        unsigned int hi_45_1 = __as_u32(make_float2(max_noftz(near_45_1.x, far_45_1.x), max_noftz(near_45_1.y, far_45_1.y)).y) | __as_u32(v_24.y) & 2147483648u;
                        float2 lnu_21 = make_float2(__uint_as_float(lo_45_1), __uint_as_float(hi_45_1));
                        float2 q_21 = make_float2(((x_24.x < 0.0f) ? 1.0f : p_21.x), ((x_24.y < 0.0f) ? 1.0f : p_21.y));
                        float2 post_21 = make_float2(((x_24.x < 0.0f) ? p_21.x : 1.0f), ((x_24.y < 0.0f) ? p_21.y : 1.0f));
                        float2 inner_21 = fma_f32x2_rn_noftz(bng_21, mul_f32x2_noftz(d1_21, q_21), mul_f32x2_noftz(mul_f32x2_noftz(e_21, make_float2(4.0f, 4.0f)), d2_21));
                        float2 _f32x2_mul_a_560 = mul_f32x2_noftz(mul_f32x2_noftz(m1_21, lnu_21), mul_f32x2_noftz(dw_24_1, inner_21));
                        float2 dg_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_560), "l"(*(const unsigned long long*)&post_21));
                        float2 _f32x2_mul_a_561 = mul_f32x2_noftz(mul_f32x2_noftz(m1_21, bng_21), mul_f32x2_noftz(mul_f32x2_noftz(w_21, make_float2(4.0f, 4.0f)), d12_21));
                        float2 du_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_561), "l"(*(const unsigned long long*)&post_21));
                        g0_1[0] = __as_u32(__float22bfloat162_rn(dg_21));
                        u0_1[0] = __as_u32(__float22bfloat162_rn(du_21));
                        float2 x_25 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[1]));
                        float2 v_25 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[1]));
                        float2 d_25 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[1]));
                        float _abs_562;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_562) : "f"(x_25.x));
                        float _abs_563;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_563) : "f"(x_25.y));
                        float2 ax_46_1 = make_float2(_abs_562, _abs_563);
                        float _abs_564;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_564) : "f"(v_25.x));
                        float _abs_565;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_565) : "f"(v_25.y));
                        float2 av_46_1 = make_float2(_abs_564, _abs_565);
                        float2 _f32x2_mul_b_566 = make_float2(k1, k1);
                        float2 te_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_21_1) : "l"(*(const unsigned long long*)&ax_46_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_566));
                        float2 _f32x2_mul_b_567 = make_float2(k2, k2);
                        float2 tw_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_21_1) : "l"(*(const unsigned long long*)&av_46_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_567));
                        float _exp2_568 = approx_exp2(te_21_1.x);
                        float _exp2_569 = approx_exp2(te_21_1.y);
                        float2 e_21_1 = make_float2(_exp2_568, _exp2_569);
                        float _exp2_570 = approx_exp2(tw_21_1.x);
                        float _exp2_571 = approx_exp2(tw_21_1.y);
                        float2 w_21_1 = make_float2(_exp2_570, _exp2_571);
                        float2 _f32x2_mul_b_572 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_7_1) : "l"(*(const unsigned long long*)&ax_46_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_572));
                        float _exp2_573 = approx_exp2_noftz(tp_7_1.x);
                        float _exp2_574 = approx_exp2_noftz(tp_7_1.y);
                        float2 p_21_1 = make_float2(_exp2_573, _exp2_574);
                        float2 d1_21_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_21_1);
                        float2 d2_21_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_21_1);
                        float2 dw_25 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_21_1);
                        float2 ng_21_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_21_1);
                        float2 nu_21_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_21_1);
                        float _abs_575;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_575) : "f"(x_25.x));
                        float _abs_576;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_576) : "f"(x_25.y));
                        float2 ax_47 = make_float2(_abs_575, _abs_576);
                        float _abs_577;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_577) : "f"(v_25.x));
                        float _abs_578;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_578) : "f"(v_25.y));
                        float2 av_47 = make_float2(_abs_577, _abs_578);
                        float2 d12_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_21_1) : "l"(*(const unsigned long long*)&d1_21_1), "l"(*(const unsigned long long*)&d2_21_1));
                        float both_21_1 = approx_rcp(mul_f32x2_noftz(d12_21_1, dw_25).x * mul_f32x2_noftz(d12_21_1, dw_25).y);
                        float2 _f32x2_mul_a_579 = make_float2(mul_f32x2_noftz(d12_21_1, dw_25).y, mul_f32x2_noftz(d12_21_1, dw_25).x);
                        float2 _f32x2_mul_b_580 = make_float2(both_21_1, both_21_1);
                        float2 r_47;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_47) : "l"(*(const unsigned long long*)&_f32x2_mul_a_579), "l"(*(const unsigned long long*)&_f32x2_mul_b_580));
                        float2 r_46_1 = r_47;
                        float2 _f32x2_mul_b_581 = mul_f32x2_noftz(r_46_1, r_46_1);
                        float2 m1_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_21_1) : "l"(*(const unsigned long long*)&d_25), "l"(*(const unsigned long long*)&_f32x2_mul_b_581));
                        float2 _f32x2_mul_b_582 = fma_f32x2_rn_noftz(ax_47, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_46;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_46) : "l"(*(const unsigned long long*)&ax_47), "l"(*(const unsigned long long*)&_f32x2_mul_b_582));
                        float2 far_46 = fma_f32x2_rn_noftz(e_21_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_46 = __as_u32(make_float2(max_noftz(near_46.x, far_46.x), max_noftz(near_46.y, far_46.y)).x) | __as_u32(x_25.x) & 2147483648u;
                        unsigned int hi_46 = __as_u32(make_float2(max_noftz(near_46.x, far_46.x), max_noftz(near_46.y, far_46.y)).y) | __as_u32(x_25.y) & 2147483648u;
                        float2 bng_21_1 = make_float2(__uint_as_float(lo_46), __uint_as_float(hi_46));
                        float2 _f32x2_mul_b_583 = fma_f32x2_rn_noftz(av_47, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_47;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_47) : "l"(*(const unsigned long long*)&av_47), "l"(*(const unsigned long long*)&_f32x2_mul_b_583));
                        float2 far_47 = fma_f32x2_rn_noftz(w_21_1, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_47 = __as_u32(make_float2(max_noftz(near_47.x, far_47.x), max_noftz(near_47.y, far_47.y)).x) | __as_u32(v_25.x) & 2147483648u;
                        unsigned int hi_47 = __as_u32(make_float2(max_noftz(near_47.x, far_47.x), max_noftz(near_47.y, far_47.y)).y) | __as_u32(v_25.y) & 2147483648u;
                        float2 lnu_21_1 = make_float2(__uint_as_float(lo_47), __uint_as_float(hi_47));
                        float2 q_21_1 = make_float2(((x_25.x < 0.0f) ? 1.0f : p_21_1.x), ((x_25.y < 0.0f) ? 1.0f : p_21_1.y));
                        float2 post_21_1 = make_float2(((x_25.x < 0.0f) ? p_21_1.x : 1.0f), ((x_25.y < 0.0f) ? p_21_1.y : 1.0f));
                        float2 inner_21_1 = fma_f32x2_rn_noftz(bng_21_1, mul_f32x2_noftz(d1_21_1, q_21_1), mul_f32x2_noftz(mul_f32x2_noftz(e_21_1, make_float2(4.0f, 4.0f)), d2_21_1));
                        float2 _f32x2_mul_a_584 = mul_f32x2_noftz(mul_f32x2_noftz(m1_21_1, lnu_21_1), mul_f32x2_noftz(dw_25, inner_21_1));
                        float2 dg_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_21_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_584), "l"(*(const unsigned long long*)&post_21_1));
                        float2 _f32x2_mul_a_585 = mul_f32x2_noftz(mul_f32x2_noftz(m1_21_1, bng_21_1), mul_f32x2_noftz(mul_f32x2_noftz(w_21_1, make_float2(4.0f, 4.0f)), d12_21_1));
                        float2 du_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_21_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_585), "l"(*(const unsigned long long*)&post_21_1));
                        g0_1[1] = __as_u32(__float22bfloat162_rn(dg_21_1));
                        u0_1[1] = __as_u32(__float22bfloat162_rn(du_21_1));
                        float2 x_26 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[2]));
                        float2 v_26 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[2]));
                        float2 d_26 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[2]));
                        float _abs_586;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_586) : "f"(x_26.x));
                        float _abs_587;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_587) : "f"(x_26.y));
                        float2 ax_48 = make_float2(_abs_586, _abs_587);
                        float _abs_588;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_588) : "f"(v_26.x));
                        float _abs_589;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_589) : "f"(v_26.y));
                        float2 av_48 = make_float2(_abs_588, _abs_589);
                        float2 _f32x2_mul_b_590 = make_float2(k1, k1);
                        float2 te_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_22) : "l"(*(const unsigned long long*)&ax_48), "l"(*(const unsigned long long*)&_f32x2_mul_b_590));
                        float2 _f32x2_mul_b_591 = make_float2(k2, k2);
                        float2 tw_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_22) : "l"(*(const unsigned long long*)&av_48), "l"(*(const unsigned long long*)&_f32x2_mul_b_591));
                        float _exp2_592 = approx_exp2(te_22.x);
                        float _exp2_593 = approx_exp2(te_22.y);
                        float2 e_22 = make_float2(_exp2_592, _exp2_593);
                        float _exp2_594 = approx_exp2(tw_22.x);
                        float _exp2_595 = approx_exp2(tw_22.y);
                        float2 w_22 = make_float2(_exp2_594, _exp2_595);
                        float2 _f32x2_mul_b_596 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_8) : "l"(*(const unsigned long long*)&ax_48), "l"(*(const unsigned long long*)&_f32x2_mul_b_596));
                        float _exp2_597 = approx_exp2_noftz(tp_8.x);
                        float _exp2_598 = approx_exp2_noftz(tp_8.y);
                        float2 p_22 = make_float2(_exp2_597, _exp2_598);
                        float2 d1_22 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_22);
                        float2 d2_22 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_22);
                        float2 dw_26 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_22);
                        float2 ng_22 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_22);
                        float2 nu_22 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_22);
                        float _abs_599;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_599) : "f"(x_26.x));
                        float _abs_600;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_600) : "f"(x_26.y));
                        float2 ax_49 = make_float2(_abs_599, _abs_600);
                        float _abs_601;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_601) : "f"(v_26.x));
                        float _abs_602;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_602) : "f"(v_26.y));
                        float2 av_49 = make_float2(_abs_601, _abs_602);
                        float2 d12_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_22) : "l"(*(const unsigned long long*)&d1_22), "l"(*(const unsigned long long*)&d2_22));
                        float both_22 = approx_rcp(mul_f32x2_noftz(d12_22, dw_26).x * mul_f32x2_noftz(d12_22, dw_26).y);
                        float2 _f32x2_mul_a_603 = make_float2(mul_f32x2_noftz(d12_22, dw_26).y, mul_f32x2_noftz(d12_22, dw_26).x);
                        float2 _f32x2_mul_b_604 = make_float2(both_22, both_22);
                        float2 r_49;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_49) : "l"(*(const unsigned long long*)&_f32x2_mul_a_603), "l"(*(const unsigned long long*)&_f32x2_mul_b_604));
                        float2 r_48 = r_49;
                        float2 _f32x2_mul_b_605 = mul_f32x2_noftz(r_48, r_48);
                        float2 m1_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_22) : "l"(*(const unsigned long long*)&d_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_605));
                        float2 _f32x2_mul_b_606 = fma_f32x2_rn_noftz(ax_49, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_48;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_48) : "l"(*(const unsigned long long*)&ax_49), "l"(*(const unsigned long long*)&_f32x2_mul_b_606));
                        float2 far_48 = fma_f32x2_rn_noftz(e_22, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_48 = __as_u32(make_float2(max_noftz(near_48.x, far_48.x), max_noftz(near_48.y, far_48.y)).x) | __as_u32(x_26.x) & 2147483648u;
                        unsigned int hi_48 = __as_u32(make_float2(max_noftz(near_48.x, far_48.x), max_noftz(near_48.y, far_48.y)).y) | __as_u32(x_26.y) & 2147483648u;
                        float2 bng_22 = make_float2(__uint_as_float(lo_48), __uint_as_float(hi_48));
                        float2 _f32x2_mul_b_607 = fma_f32x2_rn_noftz(av_49, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_49;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_49) : "l"(*(const unsigned long long*)&av_49), "l"(*(const unsigned long long*)&_f32x2_mul_b_607));
                        float2 far_49 = fma_f32x2_rn_noftz(w_22, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_49 = __as_u32(make_float2(max_noftz(near_49.x, far_49.x), max_noftz(near_49.y, far_49.y)).x) | __as_u32(v_26.x) & 2147483648u;
                        unsigned int hi_49 = __as_u32(make_float2(max_noftz(near_49.x, far_49.x), max_noftz(near_49.y, far_49.y)).y) | __as_u32(v_26.y) & 2147483648u;
                        float2 lnu_22 = make_float2(__uint_as_float(lo_49), __uint_as_float(hi_49));
                        float2 q_22 = make_float2(((x_26.x < 0.0f) ? 1.0f : p_22.x), ((x_26.y < 0.0f) ? 1.0f : p_22.y));
                        float2 post_22 = make_float2(((x_26.x < 0.0f) ? p_22.x : 1.0f), ((x_26.y < 0.0f) ? p_22.y : 1.0f));
                        float2 inner_22 = fma_f32x2_rn_noftz(bng_22, mul_f32x2_noftz(d1_22, q_22), mul_f32x2_noftz(mul_f32x2_noftz(e_22, make_float2(4.0f, 4.0f)), d2_22));
                        float2 _f32x2_mul_a_608 = mul_f32x2_noftz(mul_f32x2_noftz(m1_22, lnu_22), mul_f32x2_noftz(dw_26, inner_22));
                        float2 dg_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_22) : "l"(*(const unsigned long long*)&_f32x2_mul_a_608), "l"(*(const unsigned long long*)&post_22));
                        float2 _f32x2_mul_a_609 = mul_f32x2_noftz(mul_f32x2_noftz(m1_22, bng_22), mul_f32x2_noftz(mul_f32x2_noftz(w_22, make_float2(4.0f, 4.0f)), d12_22));
                        float2 du_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_22) : "l"(*(const unsigned long long*)&_f32x2_mul_a_609), "l"(*(const unsigned long long*)&post_22));
                        g0_1[2] = __as_u32(__float22bfloat162_rn(dg_22));
                        u0_1[2] = __as_u32(__float22bfloat162_rn(du_22));
                        float2 x_27 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[3]));
                        float2 v_27 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[3]));
                        float2 d_27 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[3]));
                        float _abs_610;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_610) : "f"(x_27.x));
                        float _abs_611;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_611) : "f"(x_27.y));
                        float2 ax_50 = make_float2(_abs_610, _abs_611);
                        float _abs_612;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_612) : "f"(v_27.x));
                        float _abs_613;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_613) : "f"(v_27.y));
                        float2 av_50 = make_float2(_abs_612, _abs_613);
                        float2 _f32x2_mul_b_614 = make_float2(k1, k1);
                        float2 te_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_23) : "l"(*(const unsigned long long*)&ax_50), "l"(*(const unsigned long long*)&_f32x2_mul_b_614));
                        float2 _f32x2_mul_b_615 = make_float2(k2, k2);
                        float2 tw_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_23) : "l"(*(const unsigned long long*)&av_50), "l"(*(const unsigned long long*)&_f32x2_mul_b_615));
                        float _exp2_616 = approx_exp2(te_23.x);
                        float _exp2_617 = approx_exp2(te_23.y);
                        float2 e_23 = make_float2(_exp2_616, _exp2_617);
                        float _exp2_618 = approx_exp2(tw_23.x);
                        float _exp2_619 = approx_exp2(tw_23.y);
                        float2 w_23 = make_float2(_exp2_618, _exp2_619);
                        float2 _f32x2_mul_b_620 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_9) : "l"(*(const unsigned long long*)&ax_50), "l"(*(const unsigned long long*)&_f32x2_mul_b_620));
                        float _exp2_621 = approx_exp2_noftz(tp_9.x);
                        float _exp2_622 = approx_exp2_noftz(tp_9.y);
                        float2 p_23 = make_float2(_exp2_621, _exp2_622);
                        float2 d1_23 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_23);
                        float2 d2_23 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_23);
                        float2 dw_27 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_23);
                        float2 ng_23 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_23);
                        float2 nu_23 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_23);
                        float _abs_623;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_623) : "f"(x_27.x));
                        float _abs_624;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_624) : "f"(x_27.y));
                        float2 ax_51 = make_float2(_abs_623, _abs_624);
                        float _abs_625;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_625) : "f"(v_27.x));
                        float _abs_626;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_626) : "f"(v_27.y));
                        float2 av_51 = make_float2(_abs_625, _abs_626);
                        float2 d12_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_23) : "l"(*(const unsigned long long*)&d1_23), "l"(*(const unsigned long long*)&d2_23));
                        float both_23 = approx_rcp(mul_f32x2_noftz(d12_23, dw_27).x * mul_f32x2_noftz(d12_23, dw_27).y);
                        float2 _f32x2_mul_a_627 = make_float2(mul_f32x2_noftz(d12_23, dw_27).y, mul_f32x2_noftz(d12_23, dw_27).x);
                        float2 _f32x2_mul_b_628 = make_float2(both_23, both_23);
                        float2 r_51;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_51) : "l"(*(const unsigned long long*)&_f32x2_mul_a_627), "l"(*(const unsigned long long*)&_f32x2_mul_b_628));
                        float2 r_50 = r_51;
                        float2 _f32x2_mul_b_629 = mul_f32x2_noftz(r_50, r_50);
                        float2 m1_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_23) : "l"(*(const unsigned long long*)&d_27), "l"(*(const unsigned long long*)&_f32x2_mul_b_629));
                        float2 _f32x2_mul_b_630 = fma_f32x2_rn_noftz(ax_51, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_50;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_50) : "l"(*(const unsigned long long*)&ax_51), "l"(*(const unsigned long long*)&_f32x2_mul_b_630));
                        float2 far_50 = fma_f32x2_rn_noftz(e_23, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_50 = __as_u32(make_float2(max_noftz(near_50.x, far_50.x), max_noftz(near_50.y, far_50.y)).x) | __as_u32(x_27.x) & 2147483648u;
                        unsigned int hi_50 = __as_u32(make_float2(max_noftz(near_50.x, far_50.x), max_noftz(near_50.y, far_50.y)).y) | __as_u32(x_27.y) & 2147483648u;
                        float2 bng_23 = make_float2(__uint_as_float(lo_50), __uint_as_float(hi_50));
                        float2 _f32x2_mul_b_631 = fma_f32x2_rn_noftz(av_51, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_51;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_51) : "l"(*(const unsigned long long*)&av_51), "l"(*(const unsigned long long*)&_f32x2_mul_b_631));
                        float2 far_51 = fma_f32x2_rn_noftz(w_23, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_51 = __as_u32(make_float2(max_noftz(near_51.x, far_51.x), max_noftz(near_51.y, far_51.y)).x) | __as_u32(v_27.x) & 2147483648u;
                        unsigned int hi_51 = __as_u32(make_float2(max_noftz(near_51.x, far_51.x), max_noftz(near_51.y, far_51.y)).y) | __as_u32(v_27.y) & 2147483648u;
                        float2 lnu_23 = make_float2(__uint_as_float(lo_51), __uint_as_float(hi_51));
                        float2 q_23 = make_float2(((x_27.x < 0.0f) ? 1.0f : p_23.x), ((x_27.y < 0.0f) ? 1.0f : p_23.y));
                        float2 post_23 = make_float2(((x_27.x < 0.0f) ? p_23.x : 1.0f), ((x_27.y < 0.0f) ? p_23.y : 1.0f));
                        float2 inner_23 = fma_f32x2_rn_noftz(bng_23, mul_f32x2_noftz(d1_23, q_23), mul_f32x2_noftz(mul_f32x2_noftz(e_23, make_float2(4.0f, 4.0f)), d2_23));
                        float2 _f32x2_mul_a_632 = mul_f32x2_noftz(mul_f32x2_noftz(m1_23, lnu_23), mul_f32x2_noftz(dw_27, inner_23));
                        float2 dg_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_632), "l"(*(const unsigned long long*)&post_23));
                        float2 _f32x2_mul_a_633 = mul_f32x2_noftz(mul_f32x2_noftz(m1_23, bng_23), mul_f32x2_noftz(mul_f32x2_noftz(w_23, make_float2(4.0f, 4.0f)), d12_23));
                        float2 du_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_633), "l"(*(const unsigned long long*)&post_23));
                        g0_1[3] = __as_u32(__float22bfloat162_rn(dg_23));
                        u0_1[3] = __as_u32(__float22bfloat162_rn(du_23));
                        float2 x_28 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[4]));
                        float2 v_28 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[4]));
                        float2 d_28 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[4]));
                        float _abs_634;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_634) : "f"(x_28.x));
                        float _abs_635;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_635) : "f"(x_28.y));
                        float2 ax_52 = make_float2(_abs_634, _abs_635);
                        float _abs_636;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_636) : "f"(v_28.x));
                        float _abs_637;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_637) : "f"(v_28.y));
                        float2 av_52 = make_float2(_abs_636, _abs_637);
                        float2 _f32x2_mul_b_638 = make_float2(k1, k1);
                        float2 te_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_24) : "l"(*(const unsigned long long*)&ax_52), "l"(*(const unsigned long long*)&_f32x2_mul_b_638));
                        float2 _f32x2_mul_b_639 = make_float2(k2, k2);
                        float2 tw_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_24) : "l"(*(const unsigned long long*)&av_52), "l"(*(const unsigned long long*)&_f32x2_mul_b_639));
                        float _exp2_640 = approx_exp2(te_24.x);
                        float _exp2_641 = approx_exp2(te_24.y);
                        float2 e_24 = make_float2(_exp2_640, _exp2_641);
                        float _exp2_642 = approx_exp2(tw_24.x);
                        float _exp2_643 = approx_exp2(tw_24.y);
                        float2 w_24 = make_float2(_exp2_642, _exp2_643);
                        float2 _f32x2_mul_b_644 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_10) : "l"(*(const unsigned long long*)&ax_52), "l"(*(const unsigned long long*)&_f32x2_mul_b_644));
                        float _exp2_645 = approx_exp2_noftz(tp_10.x);
                        float _exp2_646 = approx_exp2_noftz(tp_10.y);
                        float2 p_24 = make_float2(_exp2_645, _exp2_646);
                        float2 d1_24 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_24);
                        float2 d2_24 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_24);
                        float2 dw_28 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_24);
                        float2 ng_24 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_24);
                        float2 nu_24 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_24);
                        float _abs_647;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_647) : "f"(x_28.x));
                        float _abs_648;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_648) : "f"(x_28.y));
                        float2 ax_53 = make_float2(_abs_647, _abs_648);
                        float _abs_649;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_649) : "f"(v_28.x));
                        float _abs_650;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_650) : "f"(v_28.y));
                        float2 av_53 = make_float2(_abs_649, _abs_650);
                        float2 d12_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_24) : "l"(*(const unsigned long long*)&d1_24), "l"(*(const unsigned long long*)&d2_24));
                        float both_24 = approx_rcp(mul_f32x2_noftz(d12_24, dw_28).x * mul_f32x2_noftz(d12_24, dw_28).y);
                        float2 _f32x2_mul_a_651 = make_float2(mul_f32x2_noftz(d12_24, dw_28).y, mul_f32x2_noftz(d12_24, dw_28).x);
                        float2 _f32x2_mul_b_652 = make_float2(both_24, both_24);
                        float2 r_53;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_53) : "l"(*(const unsigned long long*)&_f32x2_mul_a_651), "l"(*(const unsigned long long*)&_f32x2_mul_b_652));
                        float2 r_52 = r_53;
                        float2 _f32x2_mul_b_653 = mul_f32x2_noftz(r_52, r_52);
                        float2 m1_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_24) : "l"(*(const unsigned long long*)&d_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_653));
                        float2 _f32x2_mul_b_654 = fma_f32x2_rn_noftz(ax_53, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_52;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_52) : "l"(*(const unsigned long long*)&ax_53), "l"(*(const unsigned long long*)&_f32x2_mul_b_654));
                        float2 far_52 = fma_f32x2_rn_noftz(e_24, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_52 = __as_u32(make_float2(max_noftz(near_52.x, far_52.x), max_noftz(near_52.y, far_52.y)).x) | __as_u32(x_28.x) & 2147483648u;
                        unsigned int hi_52 = __as_u32(make_float2(max_noftz(near_52.x, far_52.x), max_noftz(near_52.y, far_52.y)).y) | __as_u32(x_28.y) & 2147483648u;
                        float2 bng_24 = make_float2(__uint_as_float(lo_52), __uint_as_float(hi_52));
                        float2 _f32x2_mul_b_655 = fma_f32x2_rn_noftz(av_53, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_53;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_53) : "l"(*(const unsigned long long*)&av_53), "l"(*(const unsigned long long*)&_f32x2_mul_b_655));
                        float2 far_53 = fma_f32x2_rn_noftz(w_24, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_53 = __as_u32(make_float2(max_noftz(near_53.x, far_53.x), max_noftz(near_53.y, far_53.y)).x) | __as_u32(v_28.x) & 2147483648u;
                        unsigned int hi_53 = __as_u32(make_float2(max_noftz(near_53.x, far_53.x), max_noftz(near_53.y, far_53.y)).y) | __as_u32(v_28.y) & 2147483648u;
                        float2 lnu_24 = make_float2(__uint_as_float(lo_53), __uint_as_float(hi_53));
                        float2 q_24 = make_float2(((x_28.x < 0.0f) ? 1.0f : p_24.x), ((x_28.y < 0.0f) ? 1.0f : p_24.y));
                        float2 post_24 = make_float2(((x_28.x < 0.0f) ? p_24.x : 1.0f), ((x_28.y < 0.0f) ? p_24.y : 1.0f));
                        float2 inner_24 = fma_f32x2_rn_noftz(bng_24, mul_f32x2_noftz(d1_24, q_24), mul_f32x2_noftz(mul_f32x2_noftz(e_24, make_float2(4.0f, 4.0f)), d2_24));
                        float2 _f32x2_mul_a_656 = mul_f32x2_noftz(mul_f32x2_noftz(m1_24, lnu_24), mul_f32x2_noftz(dw_28, inner_24));
                        float2 dg_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_24) : "l"(*(const unsigned long long*)&_f32x2_mul_a_656), "l"(*(const unsigned long long*)&post_24));
                        float2 _f32x2_mul_a_657 = mul_f32x2_noftz(mul_f32x2_noftz(m1_24, bng_24), mul_f32x2_noftz(mul_f32x2_noftz(w_24, make_float2(4.0f, 4.0f)), d12_24));
                        float2 du_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_24) : "l"(*(const unsigned long long*)&_f32x2_mul_a_657), "l"(*(const unsigned long long*)&post_24));
                        g0_1[4] = __as_u32(__float22bfloat162_rn(dg_24));
                        u0_1[4] = __as_u32(__float22bfloat162_rn(du_24));
                        float2 x_29 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[5]));
                        float2 v_29 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[5]));
                        float2 d_29 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[5]));
                        float _abs_658;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_658) : "f"(x_29.x));
                        float _abs_659;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_659) : "f"(x_29.y));
                        float2 ax_54 = make_float2(_abs_658, _abs_659);
                        float _abs_660;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_660) : "f"(v_29.x));
                        float _abs_661;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_661) : "f"(v_29.y));
                        float2 av_54 = make_float2(_abs_660, _abs_661);
                        float2 _f32x2_mul_b_662 = make_float2(k1, k1);
                        float2 te_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_25) : "l"(*(const unsigned long long*)&ax_54), "l"(*(const unsigned long long*)&_f32x2_mul_b_662));
                        float2 _f32x2_mul_b_663 = make_float2(k2, k2);
                        float2 tw_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_25) : "l"(*(const unsigned long long*)&av_54), "l"(*(const unsigned long long*)&_f32x2_mul_b_663));
                        float _exp2_664 = approx_exp2(te_25.x);
                        float _exp2_665 = approx_exp2(te_25.y);
                        float2 e_25 = make_float2(_exp2_664, _exp2_665);
                        float _exp2_666 = approx_exp2(tw_25.x);
                        float _exp2_667 = approx_exp2(tw_25.y);
                        float2 w_25 = make_float2(_exp2_666, _exp2_667);
                        float2 _f32x2_mul_b_668 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_11) : "l"(*(const unsigned long long*)&ax_54), "l"(*(const unsigned long long*)&_f32x2_mul_b_668));
                        float _exp2_669 = approx_exp2_noftz(tp_11.x);
                        float _exp2_670 = approx_exp2_noftz(tp_11.y);
                        float2 p_25 = make_float2(_exp2_669, _exp2_670);
                        float2 d1_25 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_25);
                        float2 d2_25 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_25);
                        float2 dw_29 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_25);
                        float2 ng_25 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_25);
                        float2 nu_25 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_25);
                        float _abs_671;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_671) : "f"(x_29.x));
                        float _abs_672;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_672) : "f"(x_29.y));
                        float2 ax_55 = make_float2(_abs_671, _abs_672);
                        float _abs_673;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_673) : "f"(v_29.x));
                        float _abs_674;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_674) : "f"(v_29.y));
                        float2 av_55 = make_float2(_abs_673, _abs_674);
                        float2 d12_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_25) : "l"(*(const unsigned long long*)&d1_25), "l"(*(const unsigned long long*)&d2_25));
                        float both_25 = approx_rcp(mul_f32x2_noftz(d12_25, dw_29).x * mul_f32x2_noftz(d12_25, dw_29).y);
                        float2 _f32x2_mul_a_675 = make_float2(mul_f32x2_noftz(d12_25, dw_29).y, mul_f32x2_noftz(d12_25, dw_29).x);
                        float2 _f32x2_mul_b_676 = make_float2(both_25, both_25);
                        float2 r_55;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_55) : "l"(*(const unsigned long long*)&_f32x2_mul_a_675), "l"(*(const unsigned long long*)&_f32x2_mul_b_676));
                        float2 r_54 = r_55;
                        float2 _f32x2_mul_b_677 = mul_f32x2_noftz(r_54, r_54);
                        float2 m1_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_25) : "l"(*(const unsigned long long*)&d_29), "l"(*(const unsigned long long*)&_f32x2_mul_b_677));
                        float2 _f32x2_mul_b_678 = fma_f32x2_rn_noftz(ax_55, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_54;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_54) : "l"(*(const unsigned long long*)&ax_55), "l"(*(const unsigned long long*)&_f32x2_mul_b_678));
                        float2 far_54 = fma_f32x2_rn_noftz(e_25, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_54 = __as_u32(make_float2(max_noftz(near_54.x, far_54.x), max_noftz(near_54.y, far_54.y)).x) | __as_u32(x_29.x) & 2147483648u;
                        unsigned int hi_54 = __as_u32(make_float2(max_noftz(near_54.x, far_54.x), max_noftz(near_54.y, far_54.y)).y) | __as_u32(x_29.y) & 2147483648u;
                        float2 bng_25 = make_float2(__uint_as_float(lo_54), __uint_as_float(hi_54));
                        float2 _f32x2_mul_b_679 = fma_f32x2_rn_noftz(av_55, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_55;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_55) : "l"(*(const unsigned long long*)&av_55), "l"(*(const unsigned long long*)&_f32x2_mul_b_679));
                        float2 far_55 = fma_f32x2_rn_noftz(w_25, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_55 = __as_u32(make_float2(max_noftz(near_55.x, far_55.x), max_noftz(near_55.y, far_55.y)).x) | __as_u32(v_29.x) & 2147483648u;
                        unsigned int hi_55 = __as_u32(make_float2(max_noftz(near_55.x, far_55.x), max_noftz(near_55.y, far_55.y)).y) | __as_u32(v_29.y) & 2147483648u;
                        float2 lnu_25 = make_float2(__uint_as_float(lo_55), __uint_as_float(hi_55));
                        float2 q_25 = make_float2(((x_29.x < 0.0f) ? 1.0f : p_25.x), ((x_29.y < 0.0f) ? 1.0f : p_25.y));
                        float2 post_25 = make_float2(((x_29.x < 0.0f) ? p_25.x : 1.0f), ((x_29.y < 0.0f) ? p_25.y : 1.0f));
                        float2 inner_25 = fma_f32x2_rn_noftz(bng_25, mul_f32x2_noftz(d1_25, q_25), mul_f32x2_noftz(mul_f32x2_noftz(e_25, make_float2(4.0f, 4.0f)), d2_25));
                        float2 _f32x2_mul_a_680 = mul_f32x2_noftz(mul_f32x2_noftz(m1_25, lnu_25), mul_f32x2_noftz(dw_29, inner_25));
                        float2 dg_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_25) : "l"(*(const unsigned long long*)&_f32x2_mul_a_680), "l"(*(const unsigned long long*)&post_25));
                        float2 _f32x2_mul_a_681 = mul_f32x2_noftz(mul_f32x2_noftz(m1_25, bng_25), mul_f32x2_noftz(mul_f32x2_noftz(w_25, make_float2(4.0f, 4.0f)), d12_25));
                        float2 du_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_25) : "l"(*(const unsigned long long*)&_f32x2_mul_a_681), "l"(*(const unsigned long long*)&post_25));
                        g0_1[5] = __as_u32(__float22bfloat162_rn(dg_25));
                        u0_1[5] = __as_u32(__float22bfloat162_rn(du_25));
                        float2 x_30 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[6]));
                        float2 v_30 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[6]));
                        float2 d_30 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[6]));
                        float _abs_682;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_682) : "f"(x_30.x));
                        float _abs_683;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_683) : "f"(x_30.y));
                        float2 ax_56 = make_float2(_abs_682, _abs_683);
                        float _abs_684;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_684) : "f"(v_30.x));
                        float _abs_685;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_685) : "f"(v_30.y));
                        float2 av_56 = make_float2(_abs_684, _abs_685);
                        float2 _f32x2_mul_b_686 = make_float2(k1, k1);
                        float2 te_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_26) : "l"(*(const unsigned long long*)&ax_56), "l"(*(const unsigned long long*)&_f32x2_mul_b_686));
                        float2 _f32x2_mul_b_687 = make_float2(k2, k2);
                        float2 tw_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_26) : "l"(*(const unsigned long long*)&av_56), "l"(*(const unsigned long long*)&_f32x2_mul_b_687));
                        float _exp2_688 = approx_exp2(te_26.x);
                        float _exp2_689 = approx_exp2(te_26.y);
                        float2 e_26 = make_float2(_exp2_688, _exp2_689);
                        float _exp2_690 = approx_exp2(tw_26.x);
                        float _exp2_691 = approx_exp2(tw_26.y);
                        float2 w_26 = make_float2(_exp2_690, _exp2_691);
                        float2 _f32x2_mul_b_692 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_12) : "l"(*(const unsigned long long*)&ax_56), "l"(*(const unsigned long long*)&_f32x2_mul_b_692));
                        float _exp2_693 = approx_exp2_noftz(tp_12.x);
                        float _exp2_694 = approx_exp2_noftz(tp_12.y);
                        float2 p_26 = make_float2(_exp2_693, _exp2_694);
                        float2 d1_26 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_26);
                        float2 d2_26 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_26);
                        float2 dw_30 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_26);
                        float2 ng_26 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_26);
                        float2 nu_26 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_26);
                        float _abs_695;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_695) : "f"(x_30.x));
                        float _abs_696;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_696) : "f"(x_30.y));
                        float2 ax_57 = make_float2(_abs_695, _abs_696);
                        float _abs_697;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_697) : "f"(v_30.x));
                        float _abs_698;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_698) : "f"(v_30.y));
                        float2 av_57 = make_float2(_abs_697, _abs_698);
                        float2 d12_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_26) : "l"(*(const unsigned long long*)&d1_26), "l"(*(const unsigned long long*)&d2_26));
                        float both_26 = approx_rcp(mul_f32x2_noftz(d12_26, dw_30).x * mul_f32x2_noftz(d12_26, dw_30).y);
                        float2 _f32x2_mul_a_699 = make_float2(mul_f32x2_noftz(d12_26, dw_30).y, mul_f32x2_noftz(d12_26, dw_30).x);
                        float2 _f32x2_mul_b_700 = make_float2(both_26, both_26);
                        float2 r_57;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_57) : "l"(*(const unsigned long long*)&_f32x2_mul_a_699), "l"(*(const unsigned long long*)&_f32x2_mul_b_700));
                        float2 r_56 = r_57;
                        float2 _f32x2_mul_b_701 = mul_f32x2_noftz(r_56, r_56);
                        float2 m1_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_26) : "l"(*(const unsigned long long*)&d_30), "l"(*(const unsigned long long*)&_f32x2_mul_b_701));
                        float2 _f32x2_mul_b_702 = fma_f32x2_rn_noftz(ax_57, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_56;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_56) : "l"(*(const unsigned long long*)&ax_57), "l"(*(const unsigned long long*)&_f32x2_mul_b_702));
                        float2 far_56 = fma_f32x2_rn_noftz(e_26, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_56 = __as_u32(make_float2(max_noftz(near_56.x, far_56.x), max_noftz(near_56.y, far_56.y)).x) | __as_u32(x_30.x) & 2147483648u;
                        unsigned int hi_56 = __as_u32(make_float2(max_noftz(near_56.x, far_56.x), max_noftz(near_56.y, far_56.y)).y) | __as_u32(x_30.y) & 2147483648u;
                        float2 bng_26 = make_float2(__uint_as_float(lo_56), __uint_as_float(hi_56));
                        float2 _f32x2_mul_b_703 = fma_f32x2_rn_noftz(av_57, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_57;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_57) : "l"(*(const unsigned long long*)&av_57), "l"(*(const unsigned long long*)&_f32x2_mul_b_703));
                        float2 far_57 = fma_f32x2_rn_noftz(w_26, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_57 = __as_u32(make_float2(max_noftz(near_57.x, far_57.x), max_noftz(near_57.y, far_57.y)).x) | __as_u32(v_30.x) & 2147483648u;
                        unsigned int hi_57 = __as_u32(make_float2(max_noftz(near_57.x, far_57.x), max_noftz(near_57.y, far_57.y)).y) | __as_u32(v_30.y) & 2147483648u;
                        float2 lnu_26 = make_float2(__uint_as_float(lo_57), __uint_as_float(hi_57));
                        float2 q_26 = make_float2(((x_30.x < 0.0f) ? 1.0f : p_26.x), ((x_30.y < 0.0f) ? 1.0f : p_26.y));
                        float2 post_26 = make_float2(((x_30.x < 0.0f) ? p_26.x : 1.0f), ((x_30.y < 0.0f) ? p_26.y : 1.0f));
                        float2 inner_26 = fma_f32x2_rn_noftz(bng_26, mul_f32x2_noftz(d1_26, q_26), mul_f32x2_noftz(mul_f32x2_noftz(e_26, make_float2(4.0f, 4.0f)), d2_26));
                        float2 _f32x2_mul_a_704 = mul_f32x2_noftz(mul_f32x2_noftz(m1_26, lnu_26), mul_f32x2_noftz(dw_30, inner_26));
                        float2 dg_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_26) : "l"(*(const unsigned long long*)&_f32x2_mul_a_704), "l"(*(const unsigned long long*)&post_26));
                        float2 _f32x2_mul_a_705 = mul_f32x2_noftz(mul_f32x2_noftz(m1_26, bng_26), mul_f32x2_noftz(mul_f32x2_noftz(w_26, make_float2(4.0f, 4.0f)), d12_26));
                        float2 du_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_26) : "l"(*(const unsigned long long*)&_f32x2_mul_a_705), "l"(*(const unsigned long long*)&post_26));
                        g0_1[6] = __as_u32(__float22bfloat162_rn(dg_26));
                        u0_1[6] = __as_u32(__float22bfloat162_rn(du_26));
                        float2 x_31 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[7]));
                        float2 v_31 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[7]));
                        float2 d_31 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[7]));
                        float _abs_706;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_706) : "f"(x_31.x));
                        float _abs_707;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_707) : "f"(x_31.y));
                        float2 ax_58 = make_float2(_abs_706, _abs_707);
                        float _abs_708;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_708) : "f"(v_31.x));
                        float _abs_709;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_709) : "f"(v_31.y));
                        float2 av_58 = make_float2(_abs_708, _abs_709);
                        float2 _f32x2_mul_b_710 = make_float2(k1, k1);
                        float2 te_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_27) : "l"(*(const unsigned long long*)&ax_58), "l"(*(const unsigned long long*)&_f32x2_mul_b_710));
                        float2 _f32x2_mul_b_711 = make_float2(k2, k2);
                        float2 tw_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_27) : "l"(*(const unsigned long long*)&av_58), "l"(*(const unsigned long long*)&_f32x2_mul_b_711));
                        float _exp2_712 = approx_exp2(te_27.x);
                        float _exp2_713 = approx_exp2(te_27.y);
                        float2 e_27 = make_float2(_exp2_712, _exp2_713);
                        float _exp2_714 = approx_exp2(tw_27.x);
                        float _exp2_715 = approx_exp2(tw_27.y);
                        float2 w_27 = make_float2(_exp2_714, _exp2_715);
                        float2 _f32x2_mul_b_716 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_13) : "l"(*(const unsigned long long*)&ax_58), "l"(*(const unsigned long long*)&_f32x2_mul_b_716));
                        float _exp2_717 = approx_exp2_noftz(tp_13.x);
                        float _exp2_718 = approx_exp2_noftz(tp_13.y);
                        float2 p_27 = make_float2(_exp2_717, _exp2_718);
                        float2 d1_27 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_27);
                        float2 d2_27 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_27);
                        float2 dw_31 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_27);
                        float2 ng_27 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_27);
                        float2 nu_27 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_27);
                        float _abs_719;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_719) : "f"(x_31.x));
                        float _abs_720;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_720) : "f"(x_31.y));
                        float2 ax_59 = make_float2(_abs_719, _abs_720);
                        float _abs_721;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_721) : "f"(v_31.x));
                        float _abs_722;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_722) : "f"(v_31.y));
                        float2 av_59 = make_float2(_abs_721, _abs_722);
                        float2 d12_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_27) : "l"(*(const unsigned long long*)&d1_27), "l"(*(const unsigned long long*)&d2_27));
                        float both_27 = approx_rcp(mul_f32x2_noftz(d12_27, dw_31).x * mul_f32x2_noftz(d12_27, dw_31).y);
                        float2 _f32x2_mul_a_723 = make_float2(mul_f32x2_noftz(d12_27, dw_31).y, mul_f32x2_noftz(d12_27, dw_31).x);
                        float2 _f32x2_mul_b_724 = make_float2(both_27, both_27);
                        float2 r_59;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_59) : "l"(*(const unsigned long long*)&_f32x2_mul_a_723), "l"(*(const unsigned long long*)&_f32x2_mul_b_724));
                        float2 r_58 = r_59;
                        float2 _f32x2_mul_b_725 = mul_f32x2_noftz(r_58, r_58);
                        float2 m1_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_27) : "l"(*(const unsigned long long*)&d_31), "l"(*(const unsigned long long*)&_f32x2_mul_b_725));
                        float2 _f32x2_mul_b_726 = fma_f32x2_rn_noftz(ax_59, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_58;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_58) : "l"(*(const unsigned long long*)&ax_59), "l"(*(const unsigned long long*)&_f32x2_mul_b_726));
                        float2 far_58 = fma_f32x2_rn_noftz(e_27, make_float2(nb, nb), make_float2(sdb, sdb));
                        unsigned int lo_58 = __as_u32(make_float2(max_noftz(near_58.x, far_58.x), max_noftz(near_58.y, far_58.y)).x) | __as_u32(x_31.x) & 2147483648u;
                        unsigned int hi_58 = __as_u32(make_float2(max_noftz(near_58.x, far_58.x), max_noftz(near_58.y, far_58.y)).y) | __as_u32(x_31.y) & 2147483648u;
                        float2 bng_27 = make_float2(__uint_as_float(lo_58), __uint_as_float(hi_58));
                        float2 _f32x2_mul_b_727 = fma_f32x2_rn_noftz(av_59, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_59;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_59) : "l"(*(const unsigned long long*)&av_59), "l"(*(const unsigned long long*)&_f32x2_mul_b_727));
                        float2 far_59 = fma_f32x2_rn_noftz(w_27, make_float2(nl, nl), make_float2(sdl, sdl));
                        unsigned int lo_59 = __as_u32(make_float2(max_noftz(near_59.x, far_59.x), max_noftz(near_59.y, far_59.y)).x) | __as_u32(v_31.x) & 2147483648u;
                        unsigned int hi_59 = __as_u32(make_float2(max_noftz(near_59.x, far_59.x), max_noftz(near_59.y, far_59.y)).y) | __as_u32(v_31.y) & 2147483648u;
                        float2 lnu_27 = make_float2(__uint_as_float(lo_59), __uint_as_float(hi_59));
                        float2 q_27 = make_float2(((x_31.x < 0.0f) ? 1.0f : p_27.x), ((x_31.y < 0.0f) ? 1.0f : p_27.y));
                        float2 post_27 = make_float2(((x_31.x < 0.0f) ? p_27.x : 1.0f), ((x_31.y < 0.0f) ? p_27.y : 1.0f));
                        float2 inner_27 = fma_f32x2_rn_noftz(bng_27, mul_f32x2_noftz(d1_27, q_27), mul_f32x2_noftz(mul_f32x2_noftz(e_27, make_float2(4.0f, 4.0f)), d2_27));
                        float2 _f32x2_mul_a_728 = mul_f32x2_noftz(mul_f32x2_noftz(m1_27, lnu_27), mul_f32x2_noftz(dw_31, inner_27));
                        float2 dg_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_27) : "l"(*(const unsigned long long*)&_f32x2_mul_a_728), "l"(*(const unsigned long long*)&post_27));
                        float2 _f32x2_mul_a_729 = mul_f32x2_noftz(mul_f32x2_noftz(m1_27, bng_27), mul_f32x2_noftz(mul_f32x2_noftz(w_27, make_float2(4.0f, 4.0f)), d12_27));
                        float2 du_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_27) : "l"(*(const unsigned long long*)&_f32x2_mul_a_729), "l"(*(const unsigned long long*)&post_27));
                        g0_1[7] = __as_u32(__float22bfloat162_rn(dg_27));
                        u0_1[7] = __as_u32(__float22bfloat162_rn(du_27));
                        if (global_row_1 < rows) {
                            if (mis_dg_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_730 = reinterpret_cast<const unsigned*>(g0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff_1 + (long long)c_off_3))), "r"(_raw_stv8_730[0]), "r"(_raw_stv8_730[1]), "r"(_raw_stv8_730[2]), "r"(_raw_stv8_730[3]), "r"(_raw_stv8_730[4]), "r"(_raw_stv8_730[5]), "r"(_raw_stv8_730[6]), "r"(_raw_stv8_730[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)c_off_3))[0] = reinterpret_cast<int4*>(g0_1)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)c_off_3 + 8ll))[0] = reinterpret_cast<int4*>(g0_1 + (4))[0];
                            }
                            if (mis_du_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_731 = reinterpret_cast<const unsigned*>(u0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff_1 + (long long)c_off_3))), "r"(_raw_stv8_731[0]), "r"(_raw_stv8_731[1]), "r"(_raw_stv8_731[2]), "r"(_raw_stv8_731[3]), "r"(_raw_stv8_731[4]), "r"(_raw_stv8_731[5]), "r"(_raw_stv8_731[6]), "r"(_raw_stv8_731[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)c_off_3))[0] = reinterpret_cast<int4*>(u0_1)[0];
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)c_off_3 + 8ll))[0] = reinterpret_cast<int4*>(u0_1 + (4))[0];
                            }
                        }
                    }
                    if (elect_sync()) {
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((epilogue_done_addr + (epi_stage) * 8) & 0xFEFFFFFF) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("bar.sync 1, 256;" ::: "memory");
                    epi_stage += 1;
                    if (epi_stage == 2) { epi_stage = 0; _phase_mainloop_done ^= 1; }
                    mbarrier_wait(work_full_addr + (work_stage_2) * 8, _phase_work_full_2);
                    uint32_t clc_valid_3 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %0, 1, 0, p1;\n\t"
                        "}\n"
                        : "=r"(clc_valid_3)
                        : "r"(work_response_addr + work_stage_2 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_ctaid_3 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_ctaid_3)
                        : "r"(work_response_addr + work_stage_2 * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (work_stage_2) * 8), "r"(0) : "memory");
                    work_stage_2 += 1;
                    if (work_stage_2 == 4) { work_stage_2 = 0; _phase_work_full_2 ^= 1; }
                    if (clc_valid_3 == 0) {
                        break;
                    }
                    this_bid_3 = clc_ctaid_3 + (unsigned int)cta_rank;
                }
            }
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("barrier.cluster.arrive.release.aligned;");
    asm volatile("barrier.cluster.wait.acquire.aligned;");

    if (warp == 1) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"
