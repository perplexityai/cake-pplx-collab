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
kernel_cake_situ_glu_mlp_det_train_1b29d476f40ea9a5817f(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, const __grid_constant__ CUtensorMap GATE, const __grid_constant__ CUtensorMap UP, __nv_bfloat16* __restrict__ d_gate, __nv_bfloat16* __restrict__ d_up, __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ dh_out, int rows, int width, int m_tiles, int n_tiles, int group_m, int promo_code, int k_iters, int num_cluster_tiles, int store_dh, long long d_gate_stride, long long d_up_stride, long long h_stride, long long dh_stride, float beta, float lb, float k1, float k2)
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
            float nb_0 = -beta;
            float nl_0 = -lb;
            float ub = beta * 1.0000005f;
            float ul = lb * 1.0000005f;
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
                    long long hoff = row * h_stride + col;
                    int mis_h = (int)((unsigned long long)(h + hoff) & 31ull);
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
                    for (int k = 0; k < 4; k++) {
                        int c_off = k * 16;
                        alignas(8) float acc[16];
                        tmem_ld_x16(&acc[0], lane_addr + c_off);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        alignas(8) unsigned int dw[8];
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
                            dw[_lp] = *(uint32_t*)&_bf2;
                        }
                        int col16_0 = 2 * k;
                        unsigned int boff_0 = (unsigned int)(local_row * 128 + ((col16_0 ^ local_row & 7) << 4));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&g0[0])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&g0[(0) + 3]))
                            : "r"(gate_box_addr + boff_0));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&u0[0])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&u0[(0) + 3]))
                            : "r"(up_box_addr + boff_0));
                        int col16_1 = 2 * k + 1;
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
                        unsigned int sign_0 = (g0[0] ^ u0[0]) & 2147516416u;
                        float _abs_1;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_1) : "f"(x_0.x));
                        float _abs_2;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_2) : "f"(x_0.y));
                        float2 ax = make_float2(_abs_1, _abs_2);
                        float _abs_3;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_3) : "f"(v_0.x));
                        float _abs_4;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_4) : "f"(v_0.y));
                        float2 av = make_float2(_abs_3, _abs_4);
                        float2 _f32x2_mul_b_5 = make_float2(k1, k1);
                        float2 te;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te) : "l"(*(const unsigned long long*)&ax), "l"(*(const unsigned long long*)&_f32x2_mul_b_5));
                        float2 _f32x2_mul_b_6 = make_float2(k2, k2);
                        float2 tw;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw) : "l"(*(const unsigned long long*)&av), "l"(*(const unsigned long long*)&_f32x2_mul_b_6));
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
                        float2 ax_0 = make_float2(_abs_11, _abs_12);
                        float _abs_13;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_13) : "f"(v_0.x));
                        float _abs_14;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_14) : "f"(v_0.y));
                        float2 av_0 = make_float2(_abs_13, _abs_14);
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
                        float2 _f32x2_mul_b_18 = fma_f32x2_rn_noftz(ax_0, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near) : "l"(*(const unsigned long long*)&ax_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_18));
                        float2 far = fma_f32x2_rn_noftz(e, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng = make_float2(max_noftz(near.x, far.x), max_noftz(near.y, far.y));
                        float2 _f32x2_mul_b_19 = fma_f32x2_rn_noftz(av_0, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_0) : "l"(*(const unsigned long long*)&av_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_19));
                        float2 far_0 = fma_f32x2_rn_noftz(w, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu = make_float2(max_noftz(near_0.x, far_0.x), max_noftz(near_0.y, far_0.y));
                        unsigned int lo = __as_u32(sbng.x) | __as_u32(x_0.x) & 2147483648u;
                        unsigned int hi = __as_u32(sbng.y) | __as_u32(x_0.y) & 2147483648u;
                        float2 bng = make_float2(__uint_as_float(lo), __uint_as_float(hi));
                        unsigned int lo_0 = __as_u32(slnu.x) | __as_u32(v_0.x) & 2147483648u;
                        unsigned int hi_0 = __as_u32(slnu.y) | __as_u32(v_0.y) & 2147483648u;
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
                        float _rcp_22 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1, d1, d1), dw_0).x);
                        float _rcp_23 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1, d1, d1), dw_0).y);
                        float2 r_1_1 = make_float2(_rcp_22, _rcp_23);
                        float2 rh = r_1_1;
                        float2 near_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_1) : "l"(*(const unsigned long long*)&ax_0), "l"(*(const unsigned long long*)&d1));
                        float2 far_1 = fma_f32x2_rn_noftz(e, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_24;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_24) : "f"(near_1.x), "f"(far_1.x));
                        float _min_25;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_25) : "f"(near_1.y), "f"(far_1.y));
                        float2 hb = make_float2(_min_24, _min_25);
                        float2 near_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_2) : "l"(*(const unsigned long long*)&av_0), "l"(*(const unsigned long long*)&dw_0));
                        float2 far_2 = fma_f32x2_rn_noftz(w, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_26;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_26) : "f"(near_2.x), "f"(far_2.x));
                        float _min_27;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_27) : "f"(near_2.y), "f"(far_2.y));
                        float2 hl = make_float2(_min_26, _min_27);
                        float2 _f32x2_mul_a_28 = mul_f32x2_noftz(mul_f32x2_noftz(hb, hl), rh);
                        float2 habs;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs) : "l"(*(const unsigned long long*)&_f32x2_mul_a_28), "l"(*(const unsigned long long*)&post));
                        g0[0] = __as_u32(__float22bfloat162_rn(dg));
                        u0[0] = __as_u32(__float22bfloat162_rn(du));
                        dw[0] = __as_u32(__float22bfloat162_rn(habs)) | sign_0;
                        float2 x_1 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[1]));
                        float2 v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[1]));
                        float2 d_1 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[1]));
                        unsigned int sign_1 = (g0[1] ^ u0[1]) & 2147516416u;
                        float _abs_29;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_29) : "f"(x_1.x));
                        float _abs_30;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_30) : "f"(x_1.y));
                        float2 ax_1 = make_float2(_abs_29, _abs_30);
                        float _abs_31;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_31) : "f"(v_1.x));
                        float _abs_32;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_32) : "f"(v_1.y));
                        float2 av_1 = make_float2(_abs_31, _abs_32);
                        float2 _f32x2_mul_b_33 = make_float2(k1, k1);
                        float2 te_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_0) : "l"(*(const unsigned long long*)&ax_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_33));
                        float2 _f32x2_mul_b_34 = make_float2(k2, k2);
                        float2 tw_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_0) : "l"(*(const unsigned long long*)&av_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_34));
                        float _exp2_35 = approx_exp2(te_0.x);
                        float _exp2_36 = approx_exp2(te_0.y);
                        float2 e_0 = make_float2(_exp2_35, _exp2_36);
                        float _exp2_37 = approx_exp2(tw_0.x);
                        float _exp2_38 = approx_exp2(tw_0.y);
                        float2 w_0 = make_float2(_exp2_37, _exp2_38);
                        float2 p_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_0) : "l"(*(const unsigned long long*)&e_0), "l"(*(const unsigned long long*)&e_0));
                        float2 d1_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_0);
                        float2 d2_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_0);
                        float2 dw_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_0);
                        float2 ng_0 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_0);
                        float2 nu_0 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_0);
                        float _abs_39;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_39) : "f"(x_1.x));
                        float _abs_40;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_40) : "f"(x_1.y));
                        float2 ax_2 = make_float2(_abs_39, _abs_40);
                        float _abs_41;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_41) : "f"(v_1.x));
                        float _abs_42;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_42) : "f"(v_1.y));
                        float2 av_2 = make_float2(_abs_41, _abs_42);
                        float2 d12_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_0) : "l"(*(const unsigned long long*)&d1_0), "l"(*(const unsigned long long*)&d2_0));
                        float both_0 = approx_rcp(mul_f32x2_noftz(d12_0, dw_1).x * mul_f32x2_noftz(d12_0, dw_1).y);
                        float2 _f32x2_mul_a_43 = make_float2(mul_f32x2_noftz(d12_0, dw_1).y, mul_f32x2_noftz(d12_0, dw_1).x);
                        float2 _f32x2_mul_b_44 = make_float2(both_0, both_0);
                        float2 r_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_43), "l"(*(const unsigned long long*)&_f32x2_mul_b_44));
                        float2 r_2 = r_3;
                        float2 _f32x2_mul_b_45 = mul_f32x2_noftz(r_2, r_2);
                        float2 m1_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_0) : "l"(*(const unsigned long long*)&d_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_45));
                        float2 _f32x2_mul_b_46 = fma_f32x2_rn_noftz(ax_2, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_3) : "l"(*(const unsigned long long*)&ax_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_46));
                        float2 far_3 = fma_f32x2_rn_noftz(e_0, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_0 = make_float2(max_noftz(near_3.x, far_3.x), max_noftz(near_3.y, far_3.y));
                        float2 _f32x2_mul_b_47 = fma_f32x2_rn_noftz(av_2, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_4) : "l"(*(const unsigned long long*)&av_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_47));
                        float2 far_4 = fma_f32x2_rn_noftz(w_0, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_0 = make_float2(max_noftz(near_4.x, far_4.x), max_noftz(near_4.y, far_4.y));
                        unsigned int lo_1 = __as_u32(sbng_0.x) | __as_u32(x_1.x) & 2147483648u;
                        unsigned int hi_1 = __as_u32(sbng_0.y) | __as_u32(x_1.y) & 2147483648u;
                        float2 bng_0 = make_float2(__uint_as_float(lo_1), __uint_as_float(hi_1));
                        unsigned int lo_2 = __as_u32(slnu_0.x) | __as_u32(v_1.x) & 2147483648u;
                        unsigned int hi_2 = __as_u32(slnu_0.y) | __as_u32(v_1.y) & 2147483648u;
                        float2 lnu_0 = make_float2(__uint_as_float(lo_2), __uint_as_float(hi_2));
                        float2 q_0 = make_float2(((x_1.x < 0.0f) ? 1.0f : p_0.x), ((x_1.y < 0.0f) ? 1.0f : p_0.y));
                        float2 post_0 = make_float2(((x_1.x < 0.0f) ? p_0.x : 1.0f), ((x_1.y < 0.0f) ? p_0.y : 1.0f));
                        float2 inner_0 = fma_f32x2_rn_noftz(bng_0, mul_f32x2_noftz(d1_0, q_0), mul_f32x2_noftz(mul_f32x2_noftz(e_0, make_float2(4.0f, 4.0f)), d2_0));
                        float2 _f32x2_mul_a_48 = mul_f32x2_noftz(mul_f32x2_noftz(m1_0, lnu_0), mul_f32x2_noftz(dw_1, inner_0));
                        float2 dg_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_48), "l"(*(const unsigned long long*)&post_0));
                        float2 _f32x2_mul_a_49 = mul_f32x2_noftz(mul_f32x2_noftz(m1_0, bng_0), mul_f32x2_noftz(mul_f32x2_noftz(w_0, make_float2(4.0f, 4.0f)), d12_0));
                        float2 du_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_49), "l"(*(const unsigned long long*)&post_0));
                        float _rcp_50 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_0, d1_0, d1_0), dw_1).x);
                        float _rcp_51 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_0, d1_0, d1_0), dw_1).y);
                        float2 r_4 = make_float2(_rcp_50, _rcp_51);
                        float2 rh_0 = r_4;
                        float2 near_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_5) : "l"(*(const unsigned long long*)&ax_2), "l"(*(const unsigned long long*)&d1_0));
                        float2 far_5 = fma_f32x2_rn_noftz(e_0, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_52;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_52) : "f"(near_5.x), "f"(far_5.x));
                        float _min_53;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_53) : "f"(near_5.y), "f"(far_5.y));
                        float2 hb_0 = make_float2(_min_52, _min_53);
                        float2 near_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_6) : "l"(*(const unsigned long long*)&av_2), "l"(*(const unsigned long long*)&dw_1));
                        float2 far_6 = fma_f32x2_rn_noftz(w_0, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_54;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_54) : "f"(near_6.x), "f"(far_6.x));
                        float _min_55;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_55) : "f"(near_6.y), "f"(far_6.y));
                        float2 hl_0 = make_float2(_min_54, _min_55);
                        float2 _f32x2_mul_a_56 = mul_f32x2_noftz(mul_f32x2_noftz(hb_0, hl_0), rh_0);
                        float2 habs_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_56), "l"(*(const unsigned long long*)&post_0));
                        g0[1] = __as_u32(__float22bfloat162_rn(dg_0));
                        u0[1] = __as_u32(__float22bfloat162_rn(du_0));
                        dw[1] = __as_u32(__float22bfloat162_rn(habs_0)) | sign_1;
                        float2 x_2 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[2]));
                        float2 v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[2]));
                        float2 d_2 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[2]));
                        unsigned int sign_2 = (g0[2] ^ u0[2]) & 2147516416u;
                        float _abs_57;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_57) : "f"(x_2.x));
                        float _abs_58;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_58) : "f"(x_2.y));
                        float2 ax_3 = make_float2(_abs_57, _abs_58);
                        float _abs_59;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_59) : "f"(v_2.x));
                        float _abs_60;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_60) : "f"(v_2.y));
                        float2 av_3 = make_float2(_abs_59, _abs_60);
                        float2 _f32x2_mul_b_61 = make_float2(k1, k1);
                        float2 te_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_1) : "l"(*(const unsigned long long*)&ax_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_61));
                        float2 _f32x2_mul_b_62 = make_float2(k2, k2);
                        float2 tw_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_1) : "l"(*(const unsigned long long*)&av_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_62));
                        float _exp2_63 = approx_exp2(te_1.x);
                        float _exp2_64 = approx_exp2(te_1.y);
                        float2 e_1 = make_float2(_exp2_63, _exp2_64);
                        float _exp2_65 = approx_exp2(tw_1.x);
                        float _exp2_66 = approx_exp2(tw_1.y);
                        float2 w_1 = make_float2(_exp2_65, _exp2_66);
                        float2 p_1_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_1_1) : "l"(*(const unsigned long long*)&e_1), "l"(*(const unsigned long long*)&e_1));
                        float2 d1_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_1);
                        float2 d2_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_1_1);
                        float2 dw_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_1);
                        float2 ng_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_1);
                        float2 nu_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_1);
                        float _abs_67;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_67) : "f"(x_2.x));
                        float _abs_68;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_68) : "f"(x_2.y));
                        float2 ax_4 = make_float2(_abs_67, _abs_68);
                        float _abs_69;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_69) : "f"(v_2.x));
                        float _abs_70;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_70) : "f"(v_2.y));
                        float2 av_4 = make_float2(_abs_69, _abs_70);
                        float2 d12_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_1) : "l"(*(const unsigned long long*)&d1_1), "l"(*(const unsigned long long*)&d2_1));
                        float both_1 = approx_rcp(mul_f32x2_noftz(d12_1, dw_2).x * mul_f32x2_noftz(d12_1, dw_2).y);
                        float2 _f32x2_mul_a_71 = make_float2(mul_f32x2_noftz(d12_1, dw_2).y, mul_f32x2_noftz(d12_1, dw_2).x);
                        float2 _f32x2_mul_b_72 = make_float2(both_1, both_1);
                        float2 r_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_71), "l"(*(const unsigned long long*)&_f32x2_mul_b_72));
                        float2 r_5 = r_6;
                        float2 _f32x2_mul_b_73 = mul_f32x2_noftz(r_5, r_5);
                        float2 m1_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_1) : "l"(*(const unsigned long long*)&d_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_73));
                        float2 _f32x2_mul_b_74 = fma_f32x2_rn_noftz(ax_4, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_7) : "l"(*(const unsigned long long*)&ax_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_74));
                        float2 far_7 = fma_f32x2_rn_noftz(e_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_1 = make_float2(max_noftz(near_7.x, far_7.x), max_noftz(near_7.y, far_7.y));
                        float2 _f32x2_mul_b_75 = fma_f32x2_rn_noftz(av_4, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_8) : "l"(*(const unsigned long long*)&av_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_75));
                        float2 far_8 = fma_f32x2_rn_noftz(w_1, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_1 = make_float2(max_noftz(near_8.x, far_8.x), max_noftz(near_8.y, far_8.y));
                        unsigned int lo_3 = __as_u32(sbng_1.x) | __as_u32(x_2.x) & 2147483648u;
                        unsigned int hi_3 = __as_u32(sbng_1.y) | __as_u32(x_2.y) & 2147483648u;
                        float2 bng_1 = make_float2(__uint_as_float(lo_3), __uint_as_float(hi_3));
                        unsigned int lo_4 = __as_u32(slnu_1.x) | __as_u32(v_2.x) & 2147483648u;
                        unsigned int hi_4 = __as_u32(slnu_1.y) | __as_u32(v_2.y) & 2147483648u;
                        float2 lnu_1 = make_float2(__uint_as_float(lo_4), __uint_as_float(hi_4));
                        float2 q_1 = make_float2(((x_2.x < 0.0f) ? 1.0f : p_1_1.x), ((x_2.y < 0.0f) ? 1.0f : p_1_1.y));
                        float2 post_1 = make_float2(((x_2.x < 0.0f) ? p_1_1.x : 1.0f), ((x_2.y < 0.0f) ? p_1_1.y : 1.0f));
                        float2 inner_1 = fma_f32x2_rn_noftz(bng_1, mul_f32x2_noftz(d1_1, q_1), mul_f32x2_noftz(mul_f32x2_noftz(e_1, make_float2(4.0f, 4.0f)), d2_1));
                        float2 _f32x2_mul_a_76 = mul_f32x2_noftz(mul_f32x2_noftz(m1_1, lnu_1), mul_f32x2_noftz(dw_2, inner_1));
                        float2 dg_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_76), "l"(*(const unsigned long long*)&post_1));
                        float2 _f32x2_mul_a_77 = mul_f32x2_noftz(mul_f32x2_noftz(m1_1, bng_1), mul_f32x2_noftz(mul_f32x2_noftz(w_1, make_float2(4.0f, 4.0f)), d12_1));
                        float2 du_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_77), "l"(*(const unsigned long long*)&post_1));
                        float _rcp_78 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1_1, d1_1, d1_1), dw_2).x);
                        float _rcp_79 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1_1, d1_1, d1_1), dw_2).y);
                        float2 r_7 = make_float2(_rcp_78, _rcp_79);
                        float2 rh_1 = r_7;
                        float2 near_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_9) : "l"(*(const unsigned long long*)&ax_4), "l"(*(const unsigned long long*)&d1_1));
                        float2 far_9 = fma_f32x2_rn_noftz(e_1, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_80;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_80) : "f"(near_9.x), "f"(far_9.x));
                        float _min_81;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_81) : "f"(near_9.y), "f"(far_9.y));
                        float2 hb_1 = make_float2(_min_80, _min_81);
                        float2 near_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_10) : "l"(*(const unsigned long long*)&av_4), "l"(*(const unsigned long long*)&dw_2));
                        float2 far_10 = fma_f32x2_rn_noftz(w_1, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_82;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_82) : "f"(near_10.x), "f"(far_10.x));
                        float _min_83;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_83) : "f"(near_10.y), "f"(far_10.y));
                        float2 hl_1 = make_float2(_min_82, _min_83);
                        float2 _f32x2_mul_a_84 = mul_f32x2_noftz(mul_f32x2_noftz(hb_1, hl_1), rh_1);
                        float2 habs_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_84), "l"(*(const unsigned long long*)&post_1));
                        g0[2] = __as_u32(__float22bfloat162_rn(dg_1));
                        u0[2] = __as_u32(__float22bfloat162_rn(du_1));
                        dw[2] = __as_u32(__float22bfloat162_rn(habs_1)) | sign_2;
                        float2 x_3 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[3]));
                        float2 v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[3]));
                        float2 d_3 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[3]));
                        unsigned int sign_3 = (g0[3] ^ u0[3]) & 2147516416u;
                        float _abs_85;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_85) : "f"(x_3.x));
                        float _abs_86;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_86) : "f"(x_3.y));
                        float2 ax_5 = make_float2(_abs_85, _abs_86);
                        float _abs_87;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_87) : "f"(v_3.x));
                        float _abs_88;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_88) : "f"(v_3.y));
                        float2 av_5 = make_float2(_abs_87, _abs_88);
                        float2 _f32x2_mul_b_89 = make_float2(k1, k1);
                        float2 te_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_2) : "l"(*(const unsigned long long*)&ax_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_89));
                        float2 _f32x2_mul_b_90 = make_float2(k2, k2);
                        float2 tw_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_2) : "l"(*(const unsigned long long*)&av_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_90));
                        float _exp2_91 = approx_exp2(te_2.x);
                        float _exp2_92 = approx_exp2(te_2.y);
                        float2 e_2 = make_float2(_exp2_91, _exp2_92);
                        float _exp2_93 = approx_exp2(tw_2.x);
                        float _exp2_94 = approx_exp2(tw_2.y);
                        float2 w_2 = make_float2(_exp2_93, _exp2_94);
                        float2 p_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_2) : "l"(*(const unsigned long long*)&e_2), "l"(*(const unsigned long long*)&e_2));
                        float2 d1_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_2);
                        float2 d2_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_2);
                        float2 dw_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_2);
                        float2 ng_2 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_2);
                        float2 nu_2 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_2);
                        float _abs_95;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_95) : "f"(x_3.x));
                        float _abs_96;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_96) : "f"(x_3.y));
                        float2 ax_6 = make_float2(_abs_95, _abs_96);
                        float _abs_97;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_97) : "f"(v_3.x));
                        float _abs_98;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_98) : "f"(v_3.y));
                        float2 av_6 = make_float2(_abs_97, _abs_98);
                        float2 d12_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_2) : "l"(*(const unsigned long long*)&d1_2), "l"(*(const unsigned long long*)&d2_2));
                        float both_2 = approx_rcp(mul_f32x2_noftz(d12_2, dw_3).x * mul_f32x2_noftz(d12_2, dw_3).y);
                        float2 _f32x2_mul_a_99 = make_float2(mul_f32x2_noftz(d12_2, dw_3).y, mul_f32x2_noftz(d12_2, dw_3).x);
                        float2 _f32x2_mul_b_100 = make_float2(both_2, both_2);
                        float2 r_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_99), "l"(*(const unsigned long long*)&_f32x2_mul_b_100));
                        float2 r_8 = r_9;
                        float2 _f32x2_mul_b_101 = mul_f32x2_noftz(r_8, r_8);
                        float2 m1_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_2) : "l"(*(const unsigned long long*)&d_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_101));
                        float2 _f32x2_mul_b_102 = fma_f32x2_rn_noftz(ax_6, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_11) : "l"(*(const unsigned long long*)&ax_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_102));
                        float2 far_11 = fma_f32x2_rn_noftz(e_2, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_2 = make_float2(max_noftz(near_11.x, far_11.x), max_noftz(near_11.y, far_11.y));
                        float2 _f32x2_mul_b_103 = fma_f32x2_rn_noftz(av_6, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_12) : "l"(*(const unsigned long long*)&av_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_103));
                        float2 far_12 = fma_f32x2_rn_noftz(w_2, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_2 = make_float2(max_noftz(near_12.x, far_12.x), max_noftz(near_12.y, far_12.y));
                        unsigned int lo_5 = __as_u32(sbng_2.x) | __as_u32(x_3.x) & 2147483648u;
                        unsigned int hi_5 = __as_u32(sbng_2.y) | __as_u32(x_3.y) & 2147483648u;
                        float2 bng_2 = make_float2(__uint_as_float(lo_5), __uint_as_float(hi_5));
                        unsigned int lo_6 = __as_u32(slnu_2.x) | __as_u32(v_3.x) & 2147483648u;
                        unsigned int hi_6 = __as_u32(slnu_2.y) | __as_u32(v_3.y) & 2147483648u;
                        float2 lnu_2 = make_float2(__uint_as_float(lo_6), __uint_as_float(hi_6));
                        float2 q_2 = make_float2(((x_3.x < 0.0f) ? 1.0f : p_2.x), ((x_3.y < 0.0f) ? 1.0f : p_2.y));
                        float2 post_2 = make_float2(((x_3.x < 0.0f) ? p_2.x : 1.0f), ((x_3.y < 0.0f) ? p_2.y : 1.0f));
                        float2 inner_2 = fma_f32x2_rn_noftz(bng_2, mul_f32x2_noftz(d1_2, q_2), mul_f32x2_noftz(mul_f32x2_noftz(e_2, make_float2(4.0f, 4.0f)), d2_2));
                        float2 _f32x2_mul_a_104 = mul_f32x2_noftz(mul_f32x2_noftz(m1_2, lnu_2), mul_f32x2_noftz(dw_3, inner_2));
                        float2 dg_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_104), "l"(*(const unsigned long long*)&post_2));
                        float2 _f32x2_mul_a_105 = mul_f32x2_noftz(mul_f32x2_noftz(m1_2, bng_2), mul_f32x2_noftz(mul_f32x2_noftz(w_2, make_float2(4.0f, 4.0f)), d12_2));
                        float2 du_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_105), "l"(*(const unsigned long long*)&post_2));
                        float _rcp_106 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_2, d1_2, d1_2), dw_3).x);
                        float _rcp_107 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_2, d1_2, d1_2), dw_3).y);
                        float2 r_10 = make_float2(_rcp_106, _rcp_107);
                        float2 rh_2 = r_10;
                        float2 near_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_13) : "l"(*(const unsigned long long*)&ax_6), "l"(*(const unsigned long long*)&d1_2));
                        float2 far_13 = fma_f32x2_rn_noftz(e_2, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_108;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_108) : "f"(near_13.x), "f"(far_13.x));
                        float _min_109;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_109) : "f"(near_13.y), "f"(far_13.y));
                        float2 hb_2 = make_float2(_min_108, _min_109);
                        float2 near_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_14) : "l"(*(const unsigned long long*)&av_6), "l"(*(const unsigned long long*)&dw_3));
                        float2 far_14 = fma_f32x2_rn_noftz(w_2, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_110;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_110) : "f"(near_14.x), "f"(far_14.x));
                        float _min_111;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_111) : "f"(near_14.y), "f"(far_14.y));
                        float2 hl_2 = make_float2(_min_110, _min_111);
                        float2 _f32x2_mul_a_112 = mul_f32x2_noftz(mul_f32x2_noftz(hb_2, hl_2), rh_2);
                        float2 habs_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_112), "l"(*(const unsigned long long*)&post_2));
                        g0[3] = __as_u32(__float22bfloat162_rn(dg_2));
                        u0[3] = __as_u32(__float22bfloat162_rn(du_2));
                        dw[3] = __as_u32(__float22bfloat162_rn(habs_2)) | sign_3;
                        float2 x_4 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[4]));
                        float2 v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[4]));
                        float2 d_4 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[4]));
                        unsigned int sign_4 = (g0[4] ^ u0[4]) & 2147516416u;
                        float _abs_113;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_113) : "f"(x_4.x));
                        float _abs_114;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_114) : "f"(x_4.y));
                        float2 ax_7 = make_float2(_abs_113, _abs_114);
                        float _abs_115;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_115) : "f"(v_4.x));
                        float _abs_116;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_116) : "f"(v_4.y));
                        float2 av_7 = make_float2(_abs_115, _abs_116);
                        float2 _f32x2_mul_b_117 = make_float2(k1, k1);
                        float2 te_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_3) : "l"(*(const unsigned long long*)&ax_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_117));
                        float2 _f32x2_mul_b_118 = make_float2(k2, k2);
                        float2 tw_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_3) : "l"(*(const unsigned long long*)&av_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_118));
                        float _exp2_119 = approx_exp2(te_3.x);
                        float _exp2_120 = approx_exp2(te_3.y);
                        float2 e_3 = make_float2(_exp2_119, _exp2_120);
                        float _exp2_121 = approx_exp2(tw_3.x);
                        float _exp2_122 = approx_exp2(tw_3.y);
                        float2 w_3 = make_float2(_exp2_121, _exp2_122);
                        float2 p_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_3) : "l"(*(const unsigned long long*)&e_3), "l"(*(const unsigned long long*)&e_3));
                        float2 d1_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_3);
                        float2 d2_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_3);
                        float2 dw_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_3);
                        float2 ng_3 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_3);
                        float2 nu_3 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_3);
                        float _abs_123;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_123) : "f"(x_4.x));
                        float _abs_124;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_124) : "f"(x_4.y));
                        float2 ax_8 = make_float2(_abs_123, _abs_124);
                        float _abs_125;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_125) : "f"(v_4.x));
                        float _abs_126;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_126) : "f"(v_4.y));
                        float2 av_8 = make_float2(_abs_125, _abs_126);
                        float2 d12_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_3) : "l"(*(const unsigned long long*)&d1_3), "l"(*(const unsigned long long*)&d2_3));
                        float both_3 = approx_rcp(mul_f32x2_noftz(d12_3, dw_4).x * mul_f32x2_noftz(d12_3, dw_4).y);
                        float2 _f32x2_mul_a_127 = make_float2(mul_f32x2_noftz(d12_3, dw_4).y, mul_f32x2_noftz(d12_3, dw_4).x);
                        float2 _f32x2_mul_b_128 = make_float2(both_3, both_3);
                        float2 r_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_127), "l"(*(const unsigned long long*)&_f32x2_mul_b_128));
                        float2 r_11 = r_12;
                        float2 _f32x2_mul_b_129 = mul_f32x2_noftz(r_11, r_11);
                        float2 m1_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_3) : "l"(*(const unsigned long long*)&d_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_129));
                        float2 _f32x2_mul_b_130 = fma_f32x2_rn_noftz(ax_8, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_15) : "l"(*(const unsigned long long*)&ax_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_130));
                        float2 far_15 = fma_f32x2_rn_noftz(e_3, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_3 = make_float2(max_noftz(near_15.x, far_15.x), max_noftz(near_15.y, far_15.y));
                        float2 _f32x2_mul_b_131 = fma_f32x2_rn_noftz(av_8, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_16) : "l"(*(const unsigned long long*)&av_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_131));
                        float2 far_16 = fma_f32x2_rn_noftz(w_3, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_3 = make_float2(max_noftz(near_16.x, far_16.x), max_noftz(near_16.y, far_16.y));
                        unsigned int lo_7 = __as_u32(sbng_3.x) | __as_u32(x_4.x) & 2147483648u;
                        unsigned int hi_7 = __as_u32(sbng_3.y) | __as_u32(x_4.y) & 2147483648u;
                        float2 bng_3 = make_float2(__uint_as_float(lo_7), __uint_as_float(hi_7));
                        unsigned int lo_8 = __as_u32(slnu_3.x) | __as_u32(v_4.x) & 2147483648u;
                        unsigned int hi_8 = __as_u32(slnu_3.y) | __as_u32(v_4.y) & 2147483648u;
                        float2 lnu_3 = make_float2(__uint_as_float(lo_8), __uint_as_float(hi_8));
                        float2 q_3 = make_float2(((x_4.x < 0.0f) ? 1.0f : p_3.x), ((x_4.y < 0.0f) ? 1.0f : p_3.y));
                        float2 post_3 = make_float2(((x_4.x < 0.0f) ? p_3.x : 1.0f), ((x_4.y < 0.0f) ? p_3.y : 1.0f));
                        float2 inner_3 = fma_f32x2_rn_noftz(bng_3, mul_f32x2_noftz(d1_3, q_3), mul_f32x2_noftz(mul_f32x2_noftz(e_3, make_float2(4.0f, 4.0f)), d2_3));
                        float2 _f32x2_mul_a_132 = mul_f32x2_noftz(mul_f32x2_noftz(m1_3, lnu_3), mul_f32x2_noftz(dw_4, inner_3));
                        float2 dg_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_132), "l"(*(const unsigned long long*)&post_3));
                        float2 _f32x2_mul_a_133 = mul_f32x2_noftz(mul_f32x2_noftz(m1_3, bng_3), mul_f32x2_noftz(mul_f32x2_noftz(w_3, make_float2(4.0f, 4.0f)), d12_3));
                        float2 du_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_133), "l"(*(const unsigned long long*)&post_3));
                        float _rcp_134 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_3, d1_3, d1_3), dw_4).x);
                        float _rcp_135 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_3, d1_3, d1_3), dw_4).y);
                        float2 r_13 = make_float2(_rcp_134, _rcp_135);
                        float2 rh_3 = r_13;
                        float2 near_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_17) : "l"(*(const unsigned long long*)&ax_8), "l"(*(const unsigned long long*)&d1_3));
                        float2 far_17 = fma_f32x2_rn_noftz(e_3, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_136;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_136) : "f"(near_17.x), "f"(far_17.x));
                        float _min_137;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_137) : "f"(near_17.y), "f"(far_17.y));
                        float2 hb_3 = make_float2(_min_136, _min_137);
                        float2 near_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_18) : "l"(*(const unsigned long long*)&av_8), "l"(*(const unsigned long long*)&dw_4));
                        float2 far_18 = fma_f32x2_rn_noftz(w_3, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_138;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_138) : "f"(near_18.x), "f"(far_18.x));
                        float _min_139;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_139) : "f"(near_18.y), "f"(far_18.y));
                        float2 hl_3 = make_float2(_min_138, _min_139);
                        float2 _f32x2_mul_a_140 = mul_f32x2_noftz(mul_f32x2_noftz(hb_3, hl_3), rh_3);
                        float2 habs_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_140), "l"(*(const unsigned long long*)&post_3));
                        g0[4] = __as_u32(__float22bfloat162_rn(dg_3));
                        u0[4] = __as_u32(__float22bfloat162_rn(du_3));
                        dw[4] = __as_u32(__float22bfloat162_rn(habs_3)) | sign_4;
                        float2 x_5 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[5]));
                        float2 v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[5]));
                        float2 d_5 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[5]));
                        unsigned int sign_5 = (g0[5] ^ u0[5]) & 2147516416u;
                        float _abs_141;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_141) : "f"(x_5.x));
                        float _abs_142;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_142) : "f"(x_5.y));
                        float2 ax_9 = make_float2(_abs_141, _abs_142);
                        float _abs_143;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_143) : "f"(v_5.x));
                        float _abs_144;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_144) : "f"(v_5.y));
                        float2 av_9 = make_float2(_abs_143, _abs_144);
                        float2 _f32x2_mul_b_145 = make_float2(k1, k1);
                        float2 te_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_4) : "l"(*(const unsigned long long*)&ax_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_145));
                        float2 _f32x2_mul_b_146 = make_float2(k2, k2);
                        float2 tw_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_4) : "l"(*(const unsigned long long*)&av_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_146));
                        float _exp2_147 = approx_exp2(te_4.x);
                        float _exp2_148 = approx_exp2(te_4.y);
                        float2 e_4 = make_float2(_exp2_147, _exp2_148);
                        float _exp2_149 = approx_exp2(tw_4.x);
                        float _exp2_150 = approx_exp2(tw_4.y);
                        float2 w_4 = make_float2(_exp2_149, _exp2_150);
                        float2 p_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_4) : "l"(*(const unsigned long long*)&e_4), "l"(*(const unsigned long long*)&e_4));
                        float2 d1_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_4);
                        float2 d2_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_4);
                        float2 dw_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_4);
                        float2 ng_4 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_4);
                        float2 nu_4 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_4);
                        float _abs_151;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_151) : "f"(x_5.x));
                        float _abs_152;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_152) : "f"(x_5.y));
                        float2 ax_10 = make_float2(_abs_151, _abs_152);
                        float _abs_153;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_153) : "f"(v_5.x));
                        float _abs_154;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_154) : "f"(v_5.y));
                        float2 av_10 = make_float2(_abs_153, _abs_154);
                        float2 d12_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_4) : "l"(*(const unsigned long long*)&d1_4), "l"(*(const unsigned long long*)&d2_4));
                        float both_4 = approx_rcp(mul_f32x2_noftz(d12_4, dw_5).x * mul_f32x2_noftz(d12_4, dw_5).y);
                        float2 _f32x2_mul_a_155 = make_float2(mul_f32x2_noftz(d12_4, dw_5).y, mul_f32x2_noftz(d12_4, dw_5).x);
                        float2 _f32x2_mul_b_156 = make_float2(both_4, both_4);
                        float2 r_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_155), "l"(*(const unsigned long long*)&_f32x2_mul_b_156));
                        float2 r_14 = r_15;
                        float2 _f32x2_mul_b_157 = mul_f32x2_noftz(r_14, r_14);
                        float2 m1_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_4) : "l"(*(const unsigned long long*)&d_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_157));
                        float2 _f32x2_mul_b_158 = fma_f32x2_rn_noftz(ax_10, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_19) : "l"(*(const unsigned long long*)&ax_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_158));
                        float2 far_19 = fma_f32x2_rn_noftz(e_4, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_4 = make_float2(max_noftz(near_19.x, far_19.x), max_noftz(near_19.y, far_19.y));
                        float2 _f32x2_mul_b_159 = fma_f32x2_rn_noftz(av_10, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_20) : "l"(*(const unsigned long long*)&av_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_159));
                        float2 far_20 = fma_f32x2_rn_noftz(w_4, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_4 = make_float2(max_noftz(near_20.x, far_20.x), max_noftz(near_20.y, far_20.y));
                        unsigned int lo_9 = __as_u32(sbng_4.x) | __as_u32(x_5.x) & 2147483648u;
                        unsigned int hi_9 = __as_u32(sbng_4.y) | __as_u32(x_5.y) & 2147483648u;
                        float2 bng_4 = make_float2(__uint_as_float(lo_9), __uint_as_float(hi_9));
                        unsigned int lo_10 = __as_u32(slnu_4.x) | __as_u32(v_5.x) & 2147483648u;
                        unsigned int hi_10 = __as_u32(slnu_4.y) | __as_u32(v_5.y) & 2147483648u;
                        float2 lnu_4 = make_float2(__uint_as_float(lo_10), __uint_as_float(hi_10));
                        float2 q_4 = make_float2(((x_5.x < 0.0f) ? 1.0f : p_4.x), ((x_5.y < 0.0f) ? 1.0f : p_4.y));
                        float2 post_4 = make_float2(((x_5.x < 0.0f) ? p_4.x : 1.0f), ((x_5.y < 0.0f) ? p_4.y : 1.0f));
                        float2 inner_4 = fma_f32x2_rn_noftz(bng_4, mul_f32x2_noftz(d1_4, q_4), mul_f32x2_noftz(mul_f32x2_noftz(e_4, make_float2(4.0f, 4.0f)), d2_4));
                        float2 _f32x2_mul_a_160 = mul_f32x2_noftz(mul_f32x2_noftz(m1_4, lnu_4), mul_f32x2_noftz(dw_5, inner_4));
                        float2 dg_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_160), "l"(*(const unsigned long long*)&post_4));
                        float2 _f32x2_mul_a_161 = mul_f32x2_noftz(mul_f32x2_noftz(m1_4, bng_4), mul_f32x2_noftz(mul_f32x2_noftz(w_4, make_float2(4.0f, 4.0f)), d12_4));
                        float2 du_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_161), "l"(*(const unsigned long long*)&post_4));
                        float _rcp_162 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_4, d1_4, d1_4), dw_5).x);
                        float _rcp_163 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_4, d1_4, d1_4), dw_5).y);
                        float2 r_16 = make_float2(_rcp_162, _rcp_163);
                        float2 rh_4 = r_16;
                        float2 near_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_21) : "l"(*(const unsigned long long*)&ax_10), "l"(*(const unsigned long long*)&d1_4));
                        float2 far_21 = fma_f32x2_rn_noftz(e_4, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_164;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_164) : "f"(near_21.x), "f"(far_21.x));
                        float _min_165;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_165) : "f"(near_21.y), "f"(far_21.y));
                        float2 hb_4 = make_float2(_min_164, _min_165);
                        float2 near_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_22) : "l"(*(const unsigned long long*)&av_10), "l"(*(const unsigned long long*)&dw_5));
                        float2 far_22 = fma_f32x2_rn_noftz(w_4, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_166;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_166) : "f"(near_22.x), "f"(far_22.x));
                        float _min_167;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_167) : "f"(near_22.y), "f"(far_22.y));
                        float2 hl_4 = make_float2(_min_166, _min_167);
                        float2 _f32x2_mul_a_168 = mul_f32x2_noftz(mul_f32x2_noftz(hb_4, hl_4), rh_4);
                        float2 habs_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_168), "l"(*(const unsigned long long*)&post_4));
                        g0[5] = __as_u32(__float22bfloat162_rn(dg_4));
                        u0[5] = __as_u32(__float22bfloat162_rn(du_4));
                        dw[5] = __as_u32(__float22bfloat162_rn(habs_4)) | sign_5;
                        float2 x_6 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[6]));
                        float2 v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[6]));
                        float2 d_6 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[6]));
                        unsigned int sign_6 = (g0[6] ^ u0[6]) & 2147516416u;
                        float _abs_169;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_169) : "f"(x_6.x));
                        float _abs_170;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_170) : "f"(x_6.y));
                        float2 ax_11 = make_float2(_abs_169, _abs_170);
                        float _abs_171;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_171) : "f"(v_6.x));
                        float _abs_172;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_172) : "f"(v_6.y));
                        float2 av_11 = make_float2(_abs_171, _abs_172);
                        float2 _f32x2_mul_b_173 = make_float2(k1, k1);
                        float2 te_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_5) : "l"(*(const unsigned long long*)&ax_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_173));
                        float2 _f32x2_mul_b_174 = make_float2(k2, k2);
                        float2 tw_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_5) : "l"(*(const unsigned long long*)&av_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_174));
                        float _exp2_175 = approx_exp2(te_5.x);
                        float _exp2_176 = approx_exp2(te_5.y);
                        float2 e_5 = make_float2(_exp2_175, _exp2_176);
                        float _exp2_177 = approx_exp2(tw_5.x);
                        float _exp2_178 = approx_exp2(tw_5.y);
                        float2 w_5 = make_float2(_exp2_177, _exp2_178);
                        float2 p_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_5) : "l"(*(const unsigned long long*)&e_5), "l"(*(const unsigned long long*)&e_5));
                        float2 d1_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_5);
                        float2 d2_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_5);
                        float2 dw_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_5);
                        float2 ng_5 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_5);
                        float2 nu_5 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_5);
                        float _abs_179;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_179) : "f"(x_6.x));
                        float _abs_180;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_180) : "f"(x_6.y));
                        float2 ax_12 = make_float2(_abs_179, _abs_180);
                        float _abs_181;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_181) : "f"(v_6.x));
                        float _abs_182;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_182) : "f"(v_6.y));
                        float2 av_12 = make_float2(_abs_181, _abs_182);
                        float2 d12_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_5) : "l"(*(const unsigned long long*)&d1_5), "l"(*(const unsigned long long*)&d2_5));
                        float both_5 = approx_rcp(mul_f32x2_noftz(d12_5, dw_6).x * mul_f32x2_noftz(d12_5, dw_6).y);
                        float2 _f32x2_mul_a_183 = make_float2(mul_f32x2_noftz(d12_5, dw_6).y, mul_f32x2_noftz(d12_5, dw_6).x);
                        float2 _f32x2_mul_b_184 = make_float2(both_5, both_5);
                        float2 r_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_183), "l"(*(const unsigned long long*)&_f32x2_mul_b_184));
                        float2 r_17 = r_18;
                        float2 _f32x2_mul_b_185 = mul_f32x2_noftz(r_17, r_17);
                        float2 m1_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_5) : "l"(*(const unsigned long long*)&d_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_185));
                        float2 _f32x2_mul_b_186 = fma_f32x2_rn_noftz(ax_12, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_23) : "l"(*(const unsigned long long*)&ax_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_186));
                        float2 far_23 = fma_f32x2_rn_noftz(e_5, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_5 = make_float2(max_noftz(near_23.x, far_23.x), max_noftz(near_23.y, far_23.y));
                        float2 _f32x2_mul_b_187 = fma_f32x2_rn_noftz(av_12, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_24) : "l"(*(const unsigned long long*)&av_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_187));
                        float2 far_24 = fma_f32x2_rn_noftz(w_5, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_5 = make_float2(max_noftz(near_24.x, far_24.x), max_noftz(near_24.y, far_24.y));
                        unsigned int lo_11 = __as_u32(sbng_5.x) | __as_u32(x_6.x) & 2147483648u;
                        unsigned int hi_11 = __as_u32(sbng_5.y) | __as_u32(x_6.y) & 2147483648u;
                        float2 bng_5 = make_float2(__uint_as_float(lo_11), __uint_as_float(hi_11));
                        unsigned int lo_12 = __as_u32(slnu_5.x) | __as_u32(v_6.x) & 2147483648u;
                        unsigned int hi_12 = __as_u32(slnu_5.y) | __as_u32(v_6.y) & 2147483648u;
                        float2 lnu_5 = make_float2(__uint_as_float(lo_12), __uint_as_float(hi_12));
                        float2 q_5 = make_float2(((x_6.x < 0.0f) ? 1.0f : p_5.x), ((x_6.y < 0.0f) ? 1.0f : p_5.y));
                        float2 post_5 = make_float2(((x_6.x < 0.0f) ? p_5.x : 1.0f), ((x_6.y < 0.0f) ? p_5.y : 1.0f));
                        float2 inner_5 = fma_f32x2_rn_noftz(bng_5, mul_f32x2_noftz(d1_5, q_5), mul_f32x2_noftz(mul_f32x2_noftz(e_5, make_float2(4.0f, 4.0f)), d2_5));
                        float2 _f32x2_mul_a_188 = mul_f32x2_noftz(mul_f32x2_noftz(m1_5, lnu_5), mul_f32x2_noftz(dw_6, inner_5));
                        float2 dg_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_188), "l"(*(const unsigned long long*)&post_5));
                        float2 _f32x2_mul_a_189 = mul_f32x2_noftz(mul_f32x2_noftz(m1_5, bng_5), mul_f32x2_noftz(mul_f32x2_noftz(w_5, make_float2(4.0f, 4.0f)), d12_5));
                        float2 du_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_189), "l"(*(const unsigned long long*)&post_5));
                        float _rcp_190 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_5, d1_5, d1_5), dw_6).x);
                        float _rcp_191 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_5, d1_5, d1_5), dw_6).y);
                        float2 r_19 = make_float2(_rcp_190, _rcp_191);
                        float2 rh_5 = r_19;
                        float2 near_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_25) : "l"(*(const unsigned long long*)&ax_12), "l"(*(const unsigned long long*)&d1_5));
                        float2 far_25 = fma_f32x2_rn_noftz(e_5, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_192;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_192) : "f"(near_25.x), "f"(far_25.x));
                        float _min_193;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_193) : "f"(near_25.y), "f"(far_25.y));
                        float2 hb_5 = make_float2(_min_192, _min_193);
                        float2 near_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_26) : "l"(*(const unsigned long long*)&av_12), "l"(*(const unsigned long long*)&dw_6));
                        float2 far_26 = fma_f32x2_rn_noftz(w_5, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_194;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_194) : "f"(near_26.x), "f"(far_26.x));
                        float _min_195;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_195) : "f"(near_26.y), "f"(far_26.y));
                        float2 hl_5 = make_float2(_min_194, _min_195);
                        float2 _f32x2_mul_a_196 = mul_f32x2_noftz(mul_f32x2_noftz(hb_5, hl_5), rh_5);
                        float2 habs_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_196), "l"(*(const unsigned long long*)&post_5));
                        g0[6] = __as_u32(__float22bfloat162_rn(dg_5));
                        u0[6] = __as_u32(__float22bfloat162_rn(du_5));
                        dw[6] = __as_u32(__float22bfloat162_rn(habs_5)) | sign_6;
                        float2 x_7 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[7]));
                        float2 v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[7]));
                        float2 d_7 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[7]));
                        unsigned int sign_7 = (g0[7] ^ u0[7]) & 2147516416u;
                        float _abs_197;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_197) : "f"(x_7.x));
                        float _abs_198;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_198) : "f"(x_7.y));
                        float2 ax_13 = make_float2(_abs_197, _abs_198);
                        float _abs_199;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_199) : "f"(v_7.x));
                        float _abs_200;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_200) : "f"(v_7.y));
                        float2 av_13 = make_float2(_abs_199, _abs_200);
                        float2 _f32x2_mul_b_201 = make_float2(k1, k1);
                        float2 te_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_6) : "l"(*(const unsigned long long*)&ax_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_201));
                        float2 _f32x2_mul_b_202 = make_float2(k2, k2);
                        float2 tw_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_6) : "l"(*(const unsigned long long*)&av_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_202));
                        float _exp2_203 = approx_exp2(te_6.x);
                        float _exp2_204 = approx_exp2(te_6.y);
                        float2 e_6 = make_float2(_exp2_203, _exp2_204);
                        float _exp2_205 = approx_exp2(tw_6.x);
                        float _exp2_206 = approx_exp2(tw_6.y);
                        float2 w_6 = make_float2(_exp2_205, _exp2_206);
                        float2 p_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_6) : "l"(*(const unsigned long long*)&e_6), "l"(*(const unsigned long long*)&e_6));
                        float2 d1_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_6);
                        float2 d2_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_6);
                        float2 dw_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_6);
                        float2 ng_6 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_6);
                        float2 nu_6 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_6);
                        float _abs_207;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_207) : "f"(x_7.x));
                        float _abs_208;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_208) : "f"(x_7.y));
                        float2 ax_14 = make_float2(_abs_207, _abs_208);
                        float _abs_209;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_209) : "f"(v_7.x));
                        float _abs_210;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_210) : "f"(v_7.y));
                        float2 av_14 = make_float2(_abs_209, _abs_210);
                        float2 d12_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_6) : "l"(*(const unsigned long long*)&d1_6), "l"(*(const unsigned long long*)&d2_6));
                        float both_6 = approx_rcp(mul_f32x2_noftz(d12_6, dw_7).x * mul_f32x2_noftz(d12_6, dw_7).y);
                        float2 _f32x2_mul_a_211 = make_float2(mul_f32x2_noftz(d12_6, dw_7).y, mul_f32x2_noftz(d12_6, dw_7).x);
                        float2 _f32x2_mul_b_212 = make_float2(both_6, both_6);
                        float2 r_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_211), "l"(*(const unsigned long long*)&_f32x2_mul_b_212));
                        float2 r_20 = r_21;
                        float2 _f32x2_mul_b_213 = mul_f32x2_noftz(r_20, r_20);
                        float2 m1_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_6) : "l"(*(const unsigned long long*)&d_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_213));
                        float2 _f32x2_mul_b_214 = fma_f32x2_rn_noftz(ax_14, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_27) : "l"(*(const unsigned long long*)&ax_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_214));
                        float2 far_27 = fma_f32x2_rn_noftz(e_6, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_6 = make_float2(max_noftz(near_27.x, far_27.x), max_noftz(near_27.y, far_27.y));
                        float2 _f32x2_mul_b_215 = fma_f32x2_rn_noftz(av_14, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_28;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_28) : "l"(*(const unsigned long long*)&av_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_215));
                        float2 far_28 = fma_f32x2_rn_noftz(w_6, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_6 = make_float2(max_noftz(near_28.x, far_28.x), max_noftz(near_28.y, far_28.y));
                        unsigned int lo_13 = __as_u32(sbng_6.x) | __as_u32(x_7.x) & 2147483648u;
                        unsigned int hi_13 = __as_u32(sbng_6.y) | __as_u32(x_7.y) & 2147483648u;
                        float2 bng_6 = make_float2(__uint_as_float(lo_13), __uint_as_float(hi_13));
                        unsigned int lo_14 = __as_u32(slnu_6.x) | __as_u32(v_7.x) & 2147483648u;
                        unsigned int hi_14 = __as_u32(slnu_6.y) | __as_u32(v_7.y) & 2147483648u;
                        float2 lnu_6 = make_float2(__uint_as_float(lo_14), __uint_as_float(hi_14));
                        float2 q_6 = make_float2(((x_7.x < 0.0f) ? 1.0f : p_6.x), ((x_7.y < 0.0f) ? 1.0f : p_6.y));
                        float2 post_6 = make_float2(((x_7.x < 0.0f) ? p_6.x : 1.0f), ((x_7.y < 0.0f) ? p_6.y : 1.0f));
                        float2 inner_6 = fma_f32x2_rn_noftz(bng_6, mul_f32x2_noftz(d1_6, q_6), mul_f32x2_noftz(mul_f32x2_noftz(e_6, make_float2(4.0f, 4.0f)), d2_6));
                        float2 _f32x2_mul_a_216 = mul_f32x2_noftz(mul_f32x2_noftz(m1_6, lnu_6), mul_f32x2_noftz(dw_7, inner_6));
                        float2 dg_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_216), "l"(*(const unsigned long long*)&post_6));
                        float2 _f32x2_mul_a_217 = mul_f32x2_noftz(mul_f32x2_noftz(m1_6, bng_6), mul_f32x2_noftz(mul_f32x2_noftz(w_6, make_float2(4.0f, 4.0f)), d12_6));
                        float2 du_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_217), "l"(*(const unsigned long long*)&post_6));
                        float _rcp_218 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_6, d1_6, d1_6), dw_7).x);
                        float _rcp_219 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_6, d1_6, d1_6), dw_7).y);
                        float2 r_22 = make_float2(_rcp_218, _rcp_219);
                        float2 rh_6 = r_22;
                        float2 near_29;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_29) : "l"(*(const unsigned long long*)&ax_14), "l"(*(const unsigned long long*)&d1_6));
                        float2 far_29 = fma_f32x2_rn_noftz(e_6, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_220;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_220) : "f"(near_29.x), "f"(far_29.x));
                        float _min_221;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_221) : "f"(near_29.y), "f"(far_29.y));
                        float2 hb_6 = make_float2(_min_220, _min_221);
                        float2 near_30;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_30) : "l"(*(const unsigned long long*)&av_14), "l"(*(const unsigned long long*)&dw_7));
                        float2 far_30 = fma_f32x2_rn_noftz(w_6, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_222;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_222) : "f"(near_30.x), "f"(far_30.x));
                        float _min_223;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_223) : "f"(near_30.y), "f"(far_30.y));
                        float2 hl_6 = make_float2(_min_222, _min_223);
                        float2 _f32x2_mul_a_224 = mul_f32x2_noftz(mul_f32x2_noftz(hb_6, hl_6), rh_6);
                        float2 habs_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_224), "l"(*(const unsigned long long*)&post_6));
                        g0[7] = __as_u32(__float22bfloat162_rn(dg_6));
                        u0[7] = __as_u32(__float22bfloat162_rn(du_6));
                        dw[7] = __as_u32(__float22bfloat162_rn(habs_6)) | sign_7;
                        if (global_row < rows) {
                            if (mis_dg == 0) {
                                {
                                    const unsigned* _raw_stv8_225 = reinterpret_cast<const unsigned*>(g0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff + (long long)c_off))), "r"(_raw_stv8_225[0]), "r"(_raw_stv8_225[1]), "r"(_raw_stv8_225[2]), "r"(_raw_stv8_225[3]), "r"(_raw_stv8_225[4]), "r"(_raw_stv8_225[5]), "r"(_raw_stv8_225[6]), "r"(_raw_stv8_225[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)c_off))[0] = reinterpret_cast<int4*>(g0)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)c_off + 8ll))[0] = reinterpret_cast<int4*>(g0 + (4))[0];
                            }
                            if (mis_du == 0) {
                                {
                                    const unsigned* _raw_stv8_226 = reinterpret_cast<const unsigned*>(u0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff + (long long)c_off))), "r"(_raw_stv8_226[0]), "r"(_raw_stv8_226[1]), "r"(_raw_stv8_226[2]), "r"(_raw_stv8_226[3]), "r"(_raw_stv8_226[4]), "r"(_raw_stv8_226[5]), "r"(_raw_stv8_226[6]), "r"(_raw_stv8_226[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)c_off))[0] = reinterpret_cast<int4*>(u0)[0];
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)c_off + 8ll))[0] = reinterpret_cast<int4*>(u0 + (4))[0];
                            }
                            if (mis_h == 0) {
                                {
                                    const unsigned* _raw_stv8_227 = reinterpret_cast<const unsigned*>(dw);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(h + (hoff + (long long)c_off))), "r"(_raw_stv8_227[0]), "r"(_raw_stv8_227[1]), "r"(_raw_stv8_227[2]), "r"(_raw_stv8_227[3]), "r"(_raw_stv8_227[4]), "r"(_raw_stv8_227[5]), "r"(_raw_stv8_227[6]), "r"(_raw_stv8_227[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(h + (hoff + (long long)c_off))[0] = reinterpret_cast<int4*>(dw)[0];
                                reinterpret_cast<int4*>(h + (hoff + (long long)c_off + 8ll))[0] = reinterpret_cast<int4*>(dw + (4))[0];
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
                                        const unsigned* _raw_stv8_228 = reinterpret_cast<const unsigned*>(dw_8);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(dh_out + (dhoff_1 + (long long)c_off_1))), "r"(_raw_stv8_228[0]), "r"(_raw_stv8_228[1]), "r"(_raw_stv8_228[2]), "r"(_raw_stv8_228[3]), "r"(_raw_stv8_228[4]), "r"(_raw_stv8_228[5]), "r"(_raw_stv8_228[6]), "r"(_raw_stv8_228[7]) : "memory");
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
                        unsigned int sign_8 = (g0[0] ^ u0[0]) & 2147516416u;
                        float _abs_229;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_229) : "f"(x_8.x));
                        float _abs_230;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_230) : "f"(x_8.y));
                        float2 ax_15 = make_float2(_abs_229, _abs_230);
                        float _abs_231;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_231) : "f"(v_8.x));
                        float _abs_232;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_232) : "f"(v_8.y));
                        float2 av_15 = make_float2(_abs_231, _abs_232);
                        float2 _f32x2_mul_b_233 = make_float2(k1, k1);
                        float2 te_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_7) : "l"(*(const unsigned long long*)&ax_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_233));
                        float2 _f32x2_mul_b_234 = make_float2(k2, k2);
                        float2 tw_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_7) : "l"(*(const unsigned long long*)&av_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_234));
                        float _exp2_235 = approx_exp2(te_7.x);
                        float _exp2_236 = approx_exp2(te_7.y);
                        float2 e_7 = make_float2(_exp2_235, _exp2_236);
                        float _exp2_237 = approx_exp2(tw_7.x);
                        float _exp2_238 = approx_exp2(tw_7.y);
                        float2 w_7 = make_float2(_exp2_237, _exp2_238);
                        float2 p_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_7) : "l"(*(const unsigned long long*)&e_7), "l"(*(const unsigned long long*)&e_7));
                        float2 d1_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_7);
                        float2 d2_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_7);
                        float2 dw_8_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_7);
                        float2 ng_7 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_7);
                        float2 nu_7 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_7);
                        float _abs_239;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_239) : "f"(x_8.x));
                        float _abs_240;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_240) : "f"(x_8.y));
                        float2 ax_15_1 = make_float2(_abs_239, _abs_240);
                        float _abs_241;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_241) : "f"(v_8.x));
                        float _abs_242;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_242) : "f"(v_8.y));
                        float2 av_15_1 = make_float2(_abs_241, _abs_242);
                        float2 d12_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_7) : "l"(*(const unsigned long long*)&d1_7), "l"(*(const unsigned long long*)&d2_7));
                        float both_7 = approx_rcp(mul_f32x2_noftz(d12_7, dw_8_1).x * mul_f32x2_noftz(d12_7, dw_8_1).y);
                        float2 _f32x2_mul_a_243 = make_float2(mul_f32x2_noftz(d12_7, dw_8_1).y, mul_f32x2_noftz(d12_7, dw_8_1).x);
                        float2 _f32x2_mul_b_244 = make_float2(both_7, both_7);
                        float2 r_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_243), "l"(*(const unsigned long long*)&_f32x2_mul_b_244));
                        float2 r_24 = r_23;
                        float2 _f32x2_mul_b_245 = mul_f32x2_noftz(r_24, r_24);
                        float2 m1_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_7) : "l"(*(const unsigned long long*)&d_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_245));
                        float2 _f32x2_mul_b_246 = fma_f32x2_rn_noftz(ax_15_1, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_31;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_31) : "l"(*(const unsigned long long*)&ax_15_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_246));
                        float2 far_31 = fma_f32x2_rn_noftz(e_7, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_7 = make_float2(max_noftz(near_31.x, far_31.x), max_noftz(near_31.y, far_31.y));
                        float2 _f32x2_mul_b_247 = fma_f32x2_rn_noftz(av_15_1, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_31_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_31_1) : "l"(*(const unsigned long long*)&av_15_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_247));
                        float2 far_31_1 = fma_f32x2_rn_noftz(w_7, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_7 = make_float2(max_noftz(near_31_1.x, far_31_1.x), max_noftz(near_31_1.y, far_31_1.y));
                        unsigned int lo_15 = __as_u32(sbng_7.x) | __as_u32(x_8.x) & 2147483648u;
                        unsigned int hi_15 = __as_u32(sbng_7.y) | __as_u32(x_8.y) & 2147483648u;
                        float2 bng_7 = make_float2(__uint_as_float(lo_15), __uint_as_float(hi_15));
                        unsigned int lo_15_1 = __as_u32(slnu_7.x) | __as_u32(v_8.x) & 2147483648u;
                        unsigned int hi_15_1 = __as_u32(slnu_7.y) | __as_u32(v_8.y) & 2147483648u;
                        float2 lnu_7 = make_float2(__uint_as_float(lo_15_1), __uint_as_float(hi_15_1));
                        float2 q_7 = make_float2(((x_8.x < 0.0f) ? 1.0f : p_7.x), ((x_8.y < 0.0f) ? 1.0f : p_7.y));
                        float2 post_7 = make_float2(((x_8.x < 0.0f) ? p_7.x : 1.0f), ((x_8.y < 0.0f) ? p_7.y : 1.0f));
                        float2 inner_7 = fma_f32x2_rn_noftz(bng_7, mul_f32x2_noftz(d1_7, q_7), mul_f32x2_noftz(mul_f32x2_noftz(e_7, make_float2(4.0f, 4.0f)), d2_7));
                        float2 _f32x2_mul_a_248 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7, lnu_7), mul_f32x2_noftz(dw_8_1, inner_7));
                        float2 dg_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_248), "l"(*(const unsigned long long*)&post_7));
                        float2 _f32x2_mul_a_249 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7, bng_7), mul_f32x2_noftz(mul_f32x2_noftz(w_7, make_float2(4.0f, 4.0f)), d12_7));
                        float2 du_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_249), "l"(*(const unsigned long long*)&post_7));
                        float _rcp_250 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7, d1_7, d1_7), dw_8_1).x);
                        float _rcp_251 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7, d1_7, d1_7), dw_8_1).y);
                        float2 r_24_1 = make_float2(_rcp_250, _rcp_251);
                        float2 rh_7 = r_24_1;
                        float2 near_32;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_32) : "l"(*(const unsigned long long*)&ax_15_1), "l"(*(const unsigned long long*)&d1_7));
                        float2 far_32 = fma_f32x2_rn_noftz(e_7, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_252;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_252) : "f"(near_32.x), "f"(far_32.x));
                        float _min_253;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_253) : "f"(near_32.y), "f"(far_32.y));
                        float2 hb_7 = make_float2(_min_252, _min_253);
                        float2 near_33;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_33) : "l"(*(const unsigned long long*)&av_15_1), "l"(*(const unsigned long long*)&dw_8_1));
                        float2 far_33 = fma_f32x2_rn_noftz(w_7, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_254;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_254) : "f"(near_33.x), "f"(far_33.x));
                        float _min_255;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_255) : "f"(near_33.y), "f"(far_33.y));
                        float2 hl_7 = make_float2(_min_254, _min_255);
                        float2 _f32x2_mul_a_256 = mul_f32x2_noftz(mul_f32x2_noftz(hb_7, hl_7), rh_7);
                        float2 habs_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_256), "l"(*(const unsigned long long*)&post_7));
                        g0[0] = __as_u32(__float22bfloat162_rn(dg_7));
                        u0[0] = __as_u32(__float22bfloat162_rn(du_7));
                        dw_8[0] = __as_u32(__float22bfloat162_rn(habs_7)) | sign_8;
                        float2 x_9 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[1]));
                        float2 v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[1]));
                        float2 d_9 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[1]));
                        unsigned int sign_9 = (g0[1] ^ u0[1]) & 2147516416u;
                        float _abs_257;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_257) : "f"(x_9.x));
                        float _abs_258;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_258) : "f"(x_9.y));
                        float2 ax_16 = make_float2(_abs_257, _abs_258);
                        float _abs_259;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_259) : "f"(v_9.x));
                        float _abs_260;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_260) : "f"(v_9.y));
                        float2 av_16 = make_float2(_abs_259, _abs_260);
                        float2 _f32x2_mul_b_261 = make_float2(k1, k1);
                        float2 te_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_7_1) : "l"(*(const unsigned long long*)&ax_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_261));
                        float2 _f32x2_mul_b_262 = make_float2(k2, k2);
                        float2 tw_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_7_1) : "l"(*(const unsigned long long*)&av_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_262));
                        float _exp2_263 = approx_exp2(te_7_1.x);
                        float _exp2_264 = approx_exp2(te_7_1.y);
                        float2 e_7_1 = make_float2(_exp2_263, _exp2_264);
                        float _exp2_265 = approx_exp2(tw_7_1.x);
                        float _exp2_266 = approx_exp2(tw_7_1.y);
                        float2 w_7_1 = make_float2(_exp2_265, _exp2_266);
                        float2 p_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_7_1) : "l"(*(const unsigned long long*)&e_7_1), "l"(*(const unsigned long long*)&e_7_1));
                        float2 d1_7_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_7_1);
                        float2 d2_7_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_7_1);
                        float2 dw_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_7_1);
                        float2 ng_7_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_7_1);
                        float2 nu_7_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_7_1);
                        float _abs_267;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_267) : "f"(x_9.x));
                        float _abs_268;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_268) : "f"(x_9.y));
                        float2 ax_17 = make_float2(_abs_267, _abs_268);
                        float _abs_269;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_269) : "f"(v_9.x));
                        float _abs_270;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_270) : "f"(v_9.y));
                        float2 av_17 = make_float2(_abs_269, _abs_270);
                        float2 d12_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_7_1) : "l"(*(const unsigned long long*)&d1_7_1), "l"(*(const unsigned long long*)&d2_7_1));
                        float both_7_1 = approx_rcp(mul_f32x2_noftz(d12_7_1, dw_9).x * mul_f32x2_noftz(d12_7_1, dw_9).y);
                        float2 _f32x2_mul_a_271 = make_float2(mul_f32x2_noftz(d12_7_1, dw_9).y, mul_f32x2_noftz(d12_7_1, dw_9).x);
                        float2 _f32x2_mul_b_272 = make_float2(both_7_1, both_7_1);
                        float2 r_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_26) : "l"(*(const unsigned long long*)&_f32x2_mul_a_271), "l"(*(const unsigned long long*)&_f32x2_mul_b_272));
                        float2 r_25 = r_26;
                        float2 _f32x2_mul_b_273 = mul_f32x2_noftz(r_25, r_25);
                        float2 m1_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_7_1) : "l"(*(const unsigned long long*)&d_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_273));
                        float2 _f32x2_mul_b_274 = fma_f32x2_rn_noftz(ax_17, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_34;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_34) : "l"(*(const unsigned long long*)&ax_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_274));
                        float2 far_34 = fma_f32x2_rn_noftz(e_7_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_7_1 = make_float2(max_noftz(near_34.x, far_34.x), max_noftz(near_34.y, far_34.y));
                        float2 _f32x2_mul_b_275 = fma_f32x2_rn_noftz(av_17, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_35;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_35) : "l"(*(const unsigned long long*)&av_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_275));
                        float2 far_35 = fma_f32x2_rn_noftz(w_7_1, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_7_1 = make_float2(max_noftz(near_35.x, far_35.x), max_noftz(near_35.y, far_35.y));
                        unsigned int lo_16 = __as_u32(sbng_7_1.x) | __as_u32(x_9.x) & 2147483648u;
                        unsigned int hi_16 = __as_u32(sbng_7_1.y) | __as_u32(x_9.y) & 2147483648u;
                        float2 bng_7_1 = make_float2(__uint_as_float(lo_16), __uint_as_float(hi_16));
                        unsigned int lo_17 = __as_u32(slnu_7_1.x) | __as_u32(v_9.x) & 2147483648u;
                        unsigned int hi_17 = __as_u32(slnu_7_1.y) | __as_u32(v_9.y) & 2147483648u;
                        float2 lnu_7_1 = make_float2(__uint_as_float(lo_17), __uint_as_float(hi_17));
                        float2 q_7_1 = make_float2(((x_9.x < 0.0f) ? 1.0f : p_7_1.x), ((x_9.y < 0.0f) ? 1.0f : p_7_1.y));
                        float2 post_7_1 = make_float2(((x_9.x < 0.0f) ? p_7_1.x : 1.0f), ((x_9.y < 0.0f) ? p_7_1.y : 1.0f));
                        float2 inner_7_1 = fma_f32x2_rn_noftz(bng_7_1, mul_f32x2_noftz(d1_7_1, q_7_1), mul_f32x2_noftz(mul_f32x2_noftz(e_7_1, make_float2(4.0f, 4.0f)), d2_7_1));
                        float2 _f32x2_mul_a_276 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7_1, lnu_7_1), mul_f32x2_noftz(dw_9, inner_7_1));
                        float2 dg_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_276), "l"(*(const unsigned long long*)&post_7_1));
                        float2 _f32x2_mul_a_277 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7_1, bng_7_1), mul_f32x2_noftz(mul_f32x2_noftz(w_7_1, make_float2(4.0f, 4.0f)), d12_7_1));
                        float2 du_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_277), "l"(*(const unsigned long long*)&post_7_1));
                        float _rcp_278 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7_1, d1_7_1, d1_7_1), dw_9).x);
                        float _rcp_279 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7_1, d1_7_1, d1_7_1), dw_9).y);
                        float2 r_27 = make_float2(_rcp_278, _rcp_279);
                        float2 rh_7_1 = r_27;
                        float2 near_36;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_36) : "l"(*(const unsigned long long*)&ax_17), "l"(*(const unsigned long long*)&d1_7_1));
                        float2 far_36 = fma_f32x2_rn_noftz(e_7_1, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_280;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_280) : "f"(near_36.x), "f"(far_36.x));
                        float _min_281;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_281) : "f"(near_36.y), "f"(far_36.y));
                        float2 hb_7_1 = make_float2(_min_280, _min_281);
                        float2 near_37;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_37) : "l"(*(const unsigned long long*)&av_17), "l"(*(const unsigned long long*)&dw_9));
                        float2 far_37 = fma_f32x2_rn_noftz(w_7_1, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_282;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_282) : "f"(near_37.x), "f"(far_37.x));
                        float _min_283;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_283) : "f"(near_37.y), "f"(far_37.y));
                        float2 hl_7_1 = make_float2(_min_282, _min_283);
                        float2 _f32x2_mul_a_284 = mul_f32x2_noftz(mul_f32x2_noftz(hb_7_1, hl_7_1), rh_7_1);
                        float2 habs_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_284), "l"(*(const unsigned long long*)&post_7_1));
                        g0[1] = __as_u32(__float22bfloat162_rn(dg_7_1));
                        u0[1] = __as_u32(__float22bfloat162_rn(du_7_1));
                        dw_8[1] = __as_u32(__float22bfloat162_rn(habs_7_1)) | sign_9;
                        float2 x_10 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[2]));
                        float2 v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[2]));
                        float2 d_10 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[2]));
                        unsigned int sign_10 = (g0[2] ^ u0[2]) & 2147516416u;
                        float _abs_285;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_285) : "f"(x_10.x));
                        float _abs_286;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_286) : "f"(x_10.y));
                        float2 ax_18 = make_float2(_abs_285, _abs_286);
                        float _abs_287;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_287) : "f"(v_10.x));
                        float _abs_288;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_288) : "f"(v_10.y));
                        float2 av_18 = make_float2(_abs_287, _abs_288);
                        float2 _f32x2_mul_b_289 = make_float2(k1, k1);
                        float2 te_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_8) : "l"(*(const unsigned long long*)&ax_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_289));
                        float2 _f32x2_mul_b_290 = make_float2(k2, k2);
                        float2 tw_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_8) : "l"(*(const unsigned long long*)&av_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_290));
                        float _exp2_291 = approx_exp2(te_8.x);
                        float _exp2_292 = approx_exp2(te_8.y);
                        float2 e_8 = make_float2(_exp2_291, _exp2_292);
                        float _exp2_293 = approx_exp2(tw_8.x);
                        float _exp2_294 = approx_exp2(tw_8.y);
                        float2 w_8 = make_float2(_exp2_293, _exp2_294);
                        float2 p_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_8) : "l"(*(const unsigned long long*)&e_8), "l"(*(const unsigned long long*)&e_8));
                        float2 d1_8 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_8);
                        float2 d2_8 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_8);
                        float2 dw_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_8);
                        float2 ng_8 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_8);
                        float2 nu_8 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_8);
                        float _abs_295;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_295) : "f"(x_10.x));
                        float _abs_296;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_296) : "f"(x_10.y));
                        float2 ax_19 = make_float2(_abs_295, _abs_296);
                        float _abs_297;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_297) : "f"(v_10.x));
                        float _abs_298;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_298) : "f"(v_10.y));
                        float2 av_19 = make_float2(_abs_297, _abs_298);
                        float2 d12_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_8) : "l"(*(const unsigned long long*)&d1_8), "l"(*(const unsigned long long*)&d2_8));
                        float both_8 = approx_rcp(mul_f32x2_noftz(d12_8, dw_10).x * mul_f32x2_noftz(d12_8, dw_10).y);
                        float2 _f32x2_mul_a_299 = make_float2(mul_f32x2_noftz(d12_8, dw_10).y, mul_f32x2_noftz(d12_8, dw_10).x);
                        float2 _f32x2_mul_b_300 = make_float2(both_8, both_8);
                        float2 r_29;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_29) : "l"(*(const unsigned long long*)&_f32x2_mul_a_299), "l"(*(const unsigned long long*)&_f32x2_mul_b_300));
                        float2 r_28 = r_29;
                        float2 _f32x2_mul_b_301 = mul_f32x2_noftz(r_28, r_28);
                        float2 m1_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_8) : "l"(*(const unsigned long long*)&d_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_301));
                        float2 _f32x2_mul_b_302 = fma_f32x2_rn_noftz(ax_19, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_38;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_38) : "l"(*(const unsigned long long*)&ax_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_302));
                        float2 far_38 = fma_f32x2_rn_noftz(e_8, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_8 = make_float2(max_noftz(near_38.x, far_38.x), max_noftz(near_38.y, far_38.y));
                        float2 _f32x2_mul_b_303 = fma_f32x2_rn_noftz(av_19, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_39;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_39) : "l"(*(const unsigned long long*)&av_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_303));
                        float2 far_39 = fma_f32x2_rn_noftz(w_8, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_8 = make_float2(max_noftz(near_39.x, far_39.x), max_noftz(near_39.y, far_39.y));
                        unsigned int lo_18 = __as_u32(sbng_8.x) | __as_u32(x_10.x) & 2147483648u;
                        unsigned int hi_18 = __as_u32(sbng_8.y) | __as_u32(x_10.y) & 2147483648u;
                        float2 bng_8 = make_float2(__uint_as_float(lo_18), __uint_as_float(hi_18));
                        unsigned int lo_19 = __as_u32(slnu_8.x) | __as_u32(v_10.x) & 2147483648u;
                        unsigned int hi_19 = __as_u32(slnu_8.y) | __as_u32(v_10.y) & 2147483648u;
                        float2 lnu_8 = make_float2(__uint_as_float(lo_19), __uint_as_float(hi_19));
                        float2 q_8 = make_float2(((x_10.x < 0.0f) ? 1.0f : p_8.x), ((x_10.y < 0.0f) ? 1.0f : p_8.y));
                        float2 post_8 = make_float2(((x_10.x < 0.0f) ? p_8.x : 1.0f), ((x_10.y < 0.0f) ? p_8.y : 1.0f));
                        float2 inner_8 = fma_f32x2_rn_noftz(bng_8, mul_f32x2_noftz(d1_8, q_8), mul_f32x2_noftz(mul_f32x2_noftz(e_8, make_float2(4.0f, 4.0f)), d2_8));
                        float2 _f32x2_mul_a_304 = mul_f32x2_noftz(mul_f32x2_noftz(m1_8, lnu_8), mul_f32x2_noftz(dw_10, inner_8));
                        float2 dg_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_304), "l"(*(const unsigned long long*)&post_8));
                        float2 _f32x2_mul_a_305 = mul_f32x2_noftz(mul_f32x2_noftz(m1_8, bng_8), mul_f32x2_noftz(mul_f32x2_noftz(w_8, make_float2(4.0f, 4.0f)), d12_8));
                        float2 du_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_305), "l"(*(const unsigned long long*)&post_8));
                        float _rcp_306 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_8, d1_8, d1_8), dw_10).x);
                        float _rcp_307 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_8, d1_8, d1_8), dw_10).y);
                        float2 r_30 = make_float2(_rcp_306, _rcp_307);
                        float2 rh_8 = r_30;
                        float2 near_40;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_40) : "l"(*(const unsigned long long*)&ax_19), "l"(*(const unsigned long long*)&d1_8));
                        float2 far_40 = fma_f32x2_rn_noftz(e_8, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_308;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_308) : "f"(near_40.x), "f"(far_40.x));
                        float _min_309;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_309) : "f"(near_40.y), "f"(far_40.y));
                        float2 hb_8 = make_float2(_min_308, _min_309);
                        float2 near_41;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_41) : "l"(*(const unsigned long long*)&av_19), "l"(*(const unsigned long long*)&dw_10));
                        float2 far_41 = fma_f32x2_rn_noftz(w_8, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_310;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_310) : "f"(near_41.x), "f"(far_41.x));
                        float _min_311;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_311) : "f"(near_41.y), "f"(far_41.y));
                        float2 hl_8 = make_float2(_min_310, _min_311);
                        float2 _f32x2_mul_a_312 = mul_f32x2_noftz(mul_f32x2_noftz(hb_8, hl_8), rh_8);
                        float2 habs_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_312), "l"(*(const unsigned long long*)&post_8));
                        g0[2] = __as_u32(__float22bfloat162_rn(dg_8));
                        u0[2] = __as_u32(__float22bfloat162_rn(du_8));
                        dw_8[2] = __as_u32(__float22bfloat162_rn(habs_8)) | sign_10;
                        float2 x_11 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[3]));
                        float2 v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[3]));
                        float2 d_11 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[3]));
                        unsigned int sign_11 = (g0[3] ^ u0[3]) & 2147516416u;
                        float _abs_313;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_313) : "f"(x_11.x));
                        float _abs_314;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_314) : "f"(x_11.y));
                        float2 ax_20 = make_float2(_abs_313, _abs_314);
                        float _abs_315;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_315) : "f"(v_11.x));
                        float _abs_316;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_316) : "f"(v_11.y));
                        float2 av_20 = make_float2(_abs_315, _abs_316);
                        float2 _f32x2_mul_b_317 = make_float2(k1, k1);
                        float2 te_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_9) : "l"(*(const unsigned long long*)&ax_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_317));
                        float2 _f32x2_mul_b_318 = make_float2(k2, k2);
                        float2 tw_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_9) : "l"(*(const unsigned long long*)&av_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_318));
                        float _exp2_319 = approx_exp2(te_9.x);
                        float _exp2_320 = approx_exp2(te_9.y);
                        float2 e_9 = make_float2(_exp2_319, _exp2_320);
                        float _exp2_321 = approx_exp2(tw_9.x);
                        float _exp2_322 = approx_exp2(tw_9.y);
                        float2 w_9 = make_float2(_exp2_321, _exp2_322);
                        float2 p_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_9) : "l"(*(const unsigned long long*)&e_9), "l"(*(const unsigned long long*)&e_9));
                        float2 d1_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_9);
                        float2 d2_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_9);
                        float2 dw_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_9);
                        float2 ng_9 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_9);
                        float2 nu_9 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_9);
                        float _abs_323;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_323) : "f"(x_11.x));
                        float _abs_324;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_324) : "f"(x_11.y));
                        float2 ax_21 = make_float2(_abs_323, _abs_324);
                        float _abs_325;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_325) : "f"(v_11.x));
                        float _abs_326;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_326) : "f"(v_11.y));
                        float2 av_21 = make_float2(_abs_325, _abs_326);
                        float2 d12_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_9) : "l"(*(const unsigned long long*)&d1_9), "l"(*(const unsigned long long*)&d2_9));
                        float both_9 = approx_rcp(mul_f32x2_noftz(d12_9, dw_11).x * mul_f32x2_noftz(d12_9, dw_11).y);
                        float2 _f32x2_mul_a_327 = make_float2(mul_f32x2_noftz(d12_9, dw_11).y, mul_f32x2_noftz(d12_9, dw_11).x);
                        float2 _f32x2_mul_b_328 = make_float2(both_9, both_9);
                        float2 r_32;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_32) : "l"(*(const unsigned long long*)&_f32x2_mul_a_327), "l"(*(const unsigned long long*)&_f32x2_mul_b_328));
                        float2 r_31 = r_32;
                        float2 _f32x2_mul_b_329 = mul_f32x2_noftz(r_31, r_31);
                        float2 m1_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_9) : "l"(*(const unsigned long long*)&d_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_329));
                        float2 _f32x2_mul_b_330 = fma_f32x2_rn_noftz(ax_21, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_42;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_42) : "l"(*(const unsigned long long*)&ax_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_330));
                        float2 far_42 = fma_f32x2_rn_noftz(e_9, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_9 = make_float2(max_noftz(near_42.x, far_42.x), max_noftz(near_42.y, far_42.y));
                        float2 _f32x2_mul_b_331 = fma_f32x2_rn_noftz(av_21, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_43;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_43) : "l"(*(const unsigned long long*)&av_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_331));
                        float2 far_43 = fma_f32x2_rn_noftz(w_9, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_9 = make_float2(max_noftz(near_43.x, far_43.x), max_noftz(near_43.y, far_43.y));
                        unsigned int lo_20 = __as_u32(sbng_9.x) | __as_u32(x_11.x) & 2147483648u;
                        unsigned int hi_20 = __as_u32(sbng_9.y) | __as_u32(x_11.y) & 2147483648u;
                        float2 bng_9 = make_float2(__uint_as_float(lo_20), __uint_as_float(hi_20));
                        unsigned int lo_21 = __as_u32(slnu_9.x) | __as_u32(v_11.x) & 2147483648u;
                        unsigned int hi_21 = __as_u32(slnu_9.y) | __as_u32(v_11.y) & 2147483648u;
                        float2 lnu_9 = make_float2(__uint_as_float(lo_21), __uint_as_float(hi_21));
                        float2 q_9 = make_float2(((x_11.x < 0.0f) ? 1.0f : p_9.x), ((x_11.y < 0.0f) ? 1.0f : p_9.y));
                        float2 post_9 = make_float2(((x_11.x < 0.0f) ? p_9.x : 1.0f), ((x_11.y < 0.0f) ? p_9.y : 1.0f));
                        float2 inner_9 = fma_f32x2_rn_noftz(bng_9, mul_f32x2_noftz(d1_9, q_9), mul_f32x2_noftz(mul_f32x2_noftz(e_9, make_float2(4.0f, 4.0f)), d2_9));
                        float2 _f32x2_mul_a_332 = mul_f32x2_noftz(mul_f32x2_noftz(m1_9, lnu_9), mul_f32x2_noftz(dw_11, inner_9));
                        float2 dg_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_332), "l"(*(const unsigned long long*)&post_9));
                        float2 _f32x2_mul_a_333 = mul_f32x2_noftz(mul_f32x2_noftz(m1_9, bng_9), mul_f32x2_noftz(mul_f32x2_noftz(w_9, make_float2(4.0f, 4.0f)), d12_9));
                        float2 du_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_333), "l"(*(const unsigned long long*)&post_9));
                        float _rcp_334 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_9, d1_9, d1_9), dw_11).x);
                        float _rcp_335 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_9, d1_9, d1_9), dw_11).y);
                        float2 r_33 = make_float2(_rcp_334, _rcp_335);
                        float2 rh_9 = r_33;
                        float2 near_44;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_44) : "l"(*(const unsigned long long*)&ax_21), "l"(*(const unsigned long long*)&d1_9));
                        float2 far_44 = fma_f32x2_rn_noftz(e_9, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_336;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_336) : "f"(near_44.x), "f"(far_44.x));
                        float _min_337;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_337) : "f"(near_44.y), "f"(far_44.y));
                        float2 hb_9 = make_float2(_min_336, _min_337);
                        float2 near_45;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_45) : "l"(*(const unsigned long long*)&av_21), "l"(*(const unsigned long long*)&dw_11));
                        float2 far_45 = fma_f32x2_rn_noftz(w_9, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_338;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_338) : "f"(near_45.x), "f"(far_45.x));
                        float _min_339;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_339) : "f"(near_45.y), "f"(far_45.y));
                        float2 hl_9 = make_float2(_min_338, _min_339);
                        float2 _f32x2_mul_a_340 = mul_f32x2_noftz(mul_f32x2_noftz(hb_9, hl_9), rh_9);
                        float2 habs_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_340), "l"(*(const unsigned long long*)&post_9));
                        g0[3] = __as_u32(__float22bfloat162_rn(dg_9));
                        u0[3] = __as_u32(__float22bfloat162_rn(du_9));
                        dw_8[3] = __as_u32(__float22bfloat162_rn(habs_9)) | sign_11;
                        float2 x_12 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[4]));
                        float2 v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[4]));
                        float2 d_12 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[4]));
                        unsigned int sign_12 = (g0[4] ^ u0[4]) & 2147516416u;
                        float _abs_341;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_341) : "f"(x_12.x));
                        float _abs_342;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_342) : "f"(x_12.y));
                        float2 ax_22 = make_float2(_abs_341, _abs_342);
                        float _abs_343;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_343) : "f"(v_12.x));
                        float _abs_344;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_344) : "f"(v_12.y));
                        float2 av_22 = make_float2(_abs_343, _abs_344);
                        float2 _f32x2_mul_b_345 = make_float2(k1, k1);
                        float2 te_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_10) : "l"(*(const unsigned long long*)&ax_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_345));
                        float2 _f32x2_mul_b_346 = make_float2(k2, k2);
                        float2 tw_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_10) : "l"(*(const unsigned long long*)&av_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_346));
                        float _exp2_347 = approx_exp2(te_10.x);
                        float _exp2_348 = approx_exp2(te_10.y);
                        float2 e_10 = make_float2(_exp2_347, _exp2_348);
                        float _exp2_349 = approx_exp2(tw_10.x);
                        float _exp2_350 = approx_exp2(tw_10.y);
                        float2 w_10 = make_float2(_exp2_349, _exp2_350);
                        float2 p_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_10) : "l"(*(const unsigned long long*)&e_10), "l"(*(const unsigned long long*)&e_10));
                        float2 d1_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_10);
                        float2 d2_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_10);
                        float2 dw_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_10);
                        float2 ng_10 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_10);
                        float2 nu_10 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_10);
                        float _abs_351;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_351) : "f"(x_12.x));
                        float _abs_352;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_352) : "f"(x_12.y));
                        float2 ax_23 = make_float2(_abs_351, _abs_352);
                        float _abs_353;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_353) : "f"(v_12.x));
                        float _abs_354;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_354) : "f"(v_12.y));
                        float2 av_23 = make_float2(_abs_353, _abs_354);
                        float2 d12_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_10) : "l"(*(const unsigned long long*)&d1_10), "l"(*(const unsigned long long*)&d2_10));
                        float both_10 = approx_rcp(mul_f32x2_noftz(d12_10, dw_12).x * mul_f32x2_noftz(d12_10, dw_12).y);
                        float2 _f32x2_mul_a_355 = make_float2(mul_f32x2_noftz(d12_10, dw_12).y, mul_f32x2_noftz(d12_10, dw_12).x);
                        float2 _f32x2_mul_b_356 = make_float2(both_10, both_10);
                        float2 r_35;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_35) : "l"(*(const unsigned long long*)&_f32x2_mul_a_355), "l"(*(const unsigned long long*)&_f32x2_mul_b_356));
                        float2 r_34 = r_35;
                        float2 _f32x2_mul_b_357 = mul_f32x2_noftz(r_34, r_34);
                        float2 m1_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_10) : "l"(*(const unsigned long long*)&d_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_357));
                        float2 _f32x2_mul_b_358 = fma_f32x2_rn_noftz(ax_23, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_46;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_46) : "l"(*(const unsigned long long*)&ax_23), "l"(*(const unsigned long long*)&_f32x2_mul_b_358));
                        float2 far_46 = fma_f32x2_rn_noftz(e_10, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_10 = make_float2(max_noftz(near_46.x, far_46.x), max_noftz(near_46.y, far_46.y));
                        float2 _f32x2_mul_b_359 = fma_f32x2_rn_noftz(av_23, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_47;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_47) : "l"(*(const unsigned long long*)&av_23), "l"(*(const unsigned long long*)&_f32x2_mul_b_359));
                        float2 far_47 = fma_f32x2_rn_noftz(w_10, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_10 = make_float2(max_noftz(near_47.x, far_47.x), max_noftz(near_47.y, far_47.y));
                        unsigned int lo_22 = __as_u32(sbng_10.x) | __as_u32(x_12.x) & 2147483648u;
                        unsigned int hi_22 = __as_u32(sbng_10.y) | __as_u32(x_12.y) & 2147483648u;
                        float2 bng_10 = make_float2(__uint_as_float(lo_22), __uint_as_float(hi_22));
                        unsigned int lo_23 = __as_u32(slnu_10.x) | __as_u32(v_12.x) & 2147483648u;
                        unsigned int hi_23 = __as_u32(slnu_10.y) | __as_u32(v_12.y) & 2147483648u;
                        float2 lnu_10 = make_float2(__uint_as_float(lo_23), __uint_as_float(hi_23));
                        float2 q_10 = make_float2(((x_12.x < 0.0f) ? 1.0f : p_10.x), ((x_12.y < 0.0f) ? 1.0f : p_10.y));
                        float2 post_10 = make_float2(((x_12.x < 0.0f) ? p_10.x : 1.0f), ((x_12.y < 0.0f) ? p_10.y : 1.0f));
                        float2 inner_10 = fma_f32x2_rn_noftz(bng_10, mul_f32x2_noftz(d1_10, q_10), mul_f32x2_noftz(mul_f32x2_noftz(e_10, make_float2(4.0f, 4.0f)), d2_10));
                        float2 _f32x2_mul_a_360 = mul_f32x2_noftz(mul_f32x2_noftz(m1_10, lnu_10), mul_f32x2_noftz(dw_12, inner_10));
                        float2 dg_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_360), "l"(*(const unsigned long long*)&post_10));
                        float2 _f32x2_mul_a_361 = mul_f32x2_noftz(mul_f32x2_noftz(m1_10, bng_10), mul_f32x2_noftz(mul_f32x2_noftz(w_10, make_float2(4.0f, 4.0f)), d12_10));
                        float2 du_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_361), "l"(*(const unsigned long long*)&post_10));
                        float _rcp_362 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_10, d1_10, d1_10), dw_12).x);
                        float _rcp_363 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_10, d1_10, d1_10), dw_12).y);
                        float2 r_36 = make_float2(_rcp_362, _rcp_363);
                        float2 rh_10 = r_36;
                        float2 near_48;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_48) : "l"(*(const unsigned long long*)&ax_23), "l"(*(const unsigned long long*)&d1_10));
                        float2 far_48 = fma_f32x2_rn_noftz(e_10, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_364;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_364) : "f"(near_48.x), "f"(far_48.x));
                        float _min_365;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_365) : "f"(near_48.y), "f"(far_48.y));
                        float2 hb_10 = make_float2(_min_364, _min_365);
                        float2 near_49;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_49) : "l"(*(const unsigned long long*)&av_23), "l"(*(const unsigned long long*)&dw_12));
                        float2 far_49 = fma_f32x2_rn_noftz(w_10, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_366;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_366) : "f"(near_49.x), "f"(far_49.x));
                        float _min_367;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_367) : "f"(near_49.y), "f"(far_49.y));
                        float2 hl_10 = make_float2(_min_366, _min_367);
                        float2 _f32x2_mul_a_368 = mul_f32x2_noftz(mul_f32x2_noftz(hb_10, hl_10), rh_10);
                        float2 habs_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_368), "l"(*(const unsigned long long*)&post_10));
                        g0[4] = __as_u32(__float22bfloat162_rn(dg_10));
                        u0[4] = __as_u32(__float22bfloat162_rn(du_10));
                        dw_8[4] = __as_u32(__float22bfloat162_rn(habs_10)) | sign_12;
                        float2 x_13 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[5]));
                        float2 v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[5]));
                        float2 d_13 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[5]));
                        unsigned int sign_13 = (g0[5] ^ u0[5]) & 2147516416u;
                        float _abs_369;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_369) : "f"(x_13.x));
                        float _abs_370;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_370) : "f"(x_13.y));
                        float2 ax_24 = make_float2(_abs_369, _abs_370);
                        float _abs_371;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_371) : "f"(v_13.x));
                        float _abs_372;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_372) : "f"(v_13.y));
                        float2 av_24 = make_float2(_abs_371, _abs_372);
                        float2 _f32x2_mul_b_373 = make_float2(k1, k1);
                        float2 te_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_11) : "l"(*(const unsigned long long*)&ax_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_373));
                        float2 _f32x2_mul_b_374 = make_float2(k2, k2);
                        float2 tw_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_11) : "l"(*(const unsigned long long*)&av_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_374));
                        float _exp2_375 = approx_exp2(te_11.x);
                        float _exp2_376 = approx_exp2(te_11.y);
                        float2 e_11 = make_float2(_exp2_375, _exp2_376);
                        float _exp2_377 = approx_exp2(tw_11.x);
                        float _exp2_378 = approx_exp2(tw_11.y);
                        float2 w_11 = make_float2(_exp2_377, _exp2_378);
                        float2 p_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_11) : "l"(*(const unsigned long long*)&e_11), "l"(*(const unsigned long long*)&e_11));
                        float2 d1_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_11);
                        float2 d2_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_11);
                        float2 dw_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_11);
                        float2 ng_11 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_11);
                        float2 nu_11 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_11);
                        float _abs_379;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_379) : "f"(x_13.x));
                        float _abs_380;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_380) : "f"(x_13.y));
                        float2 ax_25 = make_float2(_abs_379, _abs_380);
                        float _abs_381;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_381) : "f"(v_13.x));
                        float _abs_382;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_382) : "f"(v_13.y));
                        float2 av_25 = make_float2(_abs_381, _abs_382);
                        float2 d12_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_11) : "l"(*(const unsigned long long*)&d1_11), "l"(*(const unsigned long long*)&d2_11));
                        float both_11 = approx_rcp(mul_f32x2_noftz(d12_11, dw_13).x * mul_f32x2_noftz(d12_11, dw_13).y);
                        float2 _f32x2_mul_a_383 = make_float2(mul_f32x2_noftz(d12_11, dw_13).y, mul_f32x2_noftz(d12_11, dw_13).x);
                        float2 _f32x2_mul_b_384 = make_float2(both_11, both_11);
                        float2 r_38;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_38) : "l"(*(const unsigned long long*)&_f32x2_mul_a_383), "l"(*(const unsigned long long*)&_f32x2_mul_b_384));
                        float2 r_37 = r_38;
                        float2 _f32x2_mul_b_385 = mul_f32x2_noftz(r_37, r_37);
                        float2 m1_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_11) : "l"(*(const unsigned long long*)&d_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_385));
                        float2 _f32x2_mul_b_386 = fma_f32x2_rn_noftz(ax_25, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_50;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_50) : "l"(*(const unsigned long long*)&ax_25), "l"(*(const unsigned long long*)&_f32x2_mul_b_386));
                        float2 far_50 = fma_f32x2_rn_noftz(e_11, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_11 = make_float2(max_noftz(near_50.x, far_50.x), max_noftz(near_50.y, far_50.y));
                        float2 _f32x2_mul_b_387 = fma_f32x2_rn_noftz(av_25, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_51;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_51) : "l"(*(const unsigned long long*)&av_25), "l"(*(const unsigned long long*)&_f32x2_mul_b_387));
                        float2 far_51 = fma_f32x2_rn_noftz(w_11, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_11 = make_float2(max_noftz(near_51.x, far_51.x), max_noftz(near_51.y, far_51.y));
                        unsigned int lo_24 = __as_u32(sbng_11.x) | __as_u32(x_13.x) & 2147483648u;
                        unsigned int hi_24 = __as_u32(sbng_11.y) | __as_u32(x_13.y) & 2147483648u;
                        float2 bng_11 = make_float2(__uint_as_float(lo_24), __uint_as_float(hi_24));
                        unsigned int lo_25 = __as_u32(slnu_11.x) | __as_u32(v_13.x) & 2147483648u;
                        unsigned int hi_25 = __as_u32(slnu_11.y) | __as_u32(v_13.y) & 2147483648u;
                        float2 lnu_11 = make_float2(__uint_as_float(lo_25), __uint_as_float(hi_25));
                        float2 q_11 = make_float2(((x_13.x < 0.0f) ? 1.0f : p_11.x), ((x_13.y < 0.0f) ? 1.0f : p_11.y));
                        float2 post_11 = make_float2(((x_13.x < 0.0f) ? p_11.x : 1.0f), ((x_13.y < 0.0f) ? p_11.y : 1.0f));
                        float2 inner_11 = fma_f32x2_rn_noftz(bng_11, mul_f32x2_noftz(d1_11, q_11), mul_f32x2_noftz(mul_f32x2_noftz(e_11, make_float2(4.0f, 4.0f)), d2_11));
                        float2 _f32x2_mul_a_388 = mul_f32x2_noftz(mul_f32x2_noftz(m1_11, lnu_11), mul_f32x2_noftz(dw_13, inner_11));
                        float2 dg_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_388), "l"(*(const unsigned long long*)&post_11));
                        float2 _f32x2_mul_a_389 = mul_f32x2_noftz(mul_f32x2_noftz(m1_11, bng_11), mul_f32x2_noftz(mul_f32x2_noftz(w_11, make_float2(4.0f, 4.0f)), d12_11));
                        float2 du_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_389), "l"(*(const unsigned long long*)&post_11));
                        float _rcp_390 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_11, d1_11, d1_11), dw_13).x);
                        float _rcp_391 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_11, d1_11, d1_11), dw_13).y);
                        float2 r_39 = make_float2(_rcp_390, _rcp_391);
                        float2 rh_11 = r_39;
                        float2 near_52;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_52) : "l"(*(const unsigned long long*)&ax_25), "l"(*(const unsigned long long*)&d1_11));
                        float2 far_52 = fma_f32x2_rn_noftz(e_11, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_392;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_392) : "f"(near_52.x), "f"(far_52.x));
                        float _min_393;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_393) : "f"(near_52.y), "f"(far_52.y));
                        float2 hb_11 = make_float2(_min_392, _min_393);
                        float2 near_53;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_53) : "l"(*(const unsigned long long*)&av_25), "l"(*(const unsigned long long*)&dw_13));
                        float2 far_53 = fma_f32x2_rn_noftz(w_11, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_394;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_394) : "f"(near_53.x), "f"(far_53.x));
                        float _min_395;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_395) : "f"(near_53.y), "f"(far_53.y));
                        float2 hl_11 = make_float2(_min_394, _min_395);
                        float2 _f32x2_mul_a_396 = mul_f32x2_noftz(mul_f32x2_noftz(hb_11, hl_11), rh_11);
                        float2 habs_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_396), "l"(*(const unsigned long long*)&post_11));
                        g0[5] = __as_u32(__float22bfloat162_rn(dg_11));
                        u0[5] = __as_u32(__float22bfloat162_rn(du_11));
                        dw_8[5] = __as_u32(__float22bfloat162_rn(habs_11)) | sign_13;
                        float2 x_14 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[6]));
                        float2 v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[6]));
                        float2 d_14 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[6]));
                        unsigned int sign_14 = (g0[6] ^ u0[6]) & 2147516416u;
                        float _abs_397;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_397) : "f"(x_14.x));
                        float _abs_398;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_398) : "f"(x_14.y));
                        float2 ax_26 = make_float2(_abs_397, _abs_398);
                        float _abs_399;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_399) : "f"(v_14.x));
                        float _abs_400;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_400) : "f"(v_14.y));
                        float2 av_26 = make_float2(_abs_399, _abs_400);
                        float2 _f32x2_mul_b_401 = make_float2(k1, k1);
                        float2 te_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_12) : "l"(*(const unsigned long long*)&ax_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_401));
                        float2 _f32x2_mul_b_402 = make_float2(k2, k2);
                        float2 tw_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_12) : "l"(*(const unsigned long long*)&av_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_402));
                        float _exp2_403 = approx_exp2(te_12.x);
                        float _exp2_404 = approx_exp2(te_12.y);
                        float2 e_12 = make_float2(_exp2_403, _exp2_404);
                        float _exp2_405 = approx_exp2(tw_12.x);
                        float _exp2_406 = approx_exp2(tw_12.y);
                        float2 w_12 = make_float2(_exp2_405, _exp2_406);
                        float2 p_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_12) : "l"(*(const unsigned long long*)&e_12), "l"(*(const unsigned long long*)&e_12));
                        float2 d1_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_12);
                        float2 d2_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_12);
                        float2 dw_14 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_12);
                        float2 ng_12 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_12);
                        float2 nu_12 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_12);
                        float _abs_407;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_407) : "f"(x_14.x));
                        float _abs_408;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_408) : "f"(x_14.y));
                        float2 ax_27 = make_float2(_abs_407, _abs_408);
                        float _abs_409;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_409) : "f"(v_14.x));
                        float _abs_410;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_410) : "f"(v_14.y));
                        float2 av_27 = make_float2(_abs_409, _abs_410);
                        float2 d12_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_12) : "l"(*(const unsigned long long*)&d1_12), "l"(*(const unsigned long long*)&d2_12));
                        float both_12 = approx_rcp(mul_f32x2_noftz(d12_12, dw_14).x * mul_f32x2_noftz(d12_12, dw_14).y);
                        float2 _f32x2_mul_a_411 = make_float2(mul_f32x2_noftz(d12_12, dw_14).y, mul_f32x2_noftz(d12_12, dw_14).x);
                        float2 _f32x2_mul_b_412 = make_float2(both_12, both_12);
                        float2 r_41;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_41) : "l"(*(const unsigned long long*)&_f32x2_mul_a_411), "l"(*(const unsigned long long*)&_f32x2_mul_b_412));
                        float2 r_40 = r_41;
                        float2 _f32x2_mul_b_413 = mul_f32x2_noftz(r_40, r_40);
                        float2 m1_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_12) : "l"(*(const unsigned long long*)&d_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_413));
                        float2 _f32x2_mul_b_414 = fma_f32x2_rn_noftz(ax_27, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_54;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_54) : "l"(*(const unsigned long long*)&ax_27), "l"(*(const unsigned long long*)&_f32x2_mul_b_414));
                        float2 far_54 = fma_f32x2_rn_noftz(e_12, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_12 = make_float2(max_noftz(near_54.x, far_54.x), max_noftz(near_54.y, far_54.y));
                        float2 _f32x2_mul_b_415 = fma_f32x2_rn_noftz(av_27, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_55;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_55) : "l"(*(const unsigned long long*)&av_27), "l"(*(const unsigned long long*)&_f32x2_mul_b_415));
                        float2 far_55 = fma_f32x2_rn_noftz(w_12, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_12 = make_float2(max_noftz(near_55.x, far_55.x), max_noftz(near_55.y, far_55.y));
                        unsigned int lo_26 = __as_u32(sbng_12.x) | __as_u32(x_14.x) & 2147483648u;
                        unsigned int hi_26 = __as_u32(sbng_12.y) | __as_u32(x_14.y) & 2147483648u;
                        float2 bng_12 = make_float2(__uint_as_float(lo_26), __uint_as_float(hi_26));
                        unsigned int lo_27 = __as_u32(slnu_12.x) | __as_u32(v_14.x) & 2147483648u;
                        unsigned int hi_27 = __as_u32(slnu_12.y) | __as_u32(v_14.y) & 2147483648u;
                        float2 lnu_12 = make_float2(__uint_as_float(lo_27), __uint_as_float(hi_27));
                        float2 q_12 = make_float2(((x_14.x < 0.0f) ? 1.0f : p_12.x), ((x_14.y < 0.0f) ? 1.0f : p_12.y));
                        float2 post_12 = make_float2(((x_14.x < 0.0f) ? p_12.x : 1.0f), ((x_14.y < 0.0f) ? p_12.y : 1.0f));
                        float2 inner_12 = fma_f32x2_rn_noftz(bng_12, mul_f32x2_noftz(d1_12, q_12), mul_f32x2_noftz(mul_f32x2_noftz(e_12, make_float2(4.0f, 4.0f)), d2_12));
                        float2 _f32x2_mul_a_416 = mul_f32x2_noftz(mul_f32x2_noftz(m1_12, lnu_12), mul_f32x2_noftz(dw_14, inner_12));
                        float2 dg_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_416), "l"(*(const unsigned long long*)&post_12));
                        float2 _f32x2_mul_a_417 = mul_f32x2_noftz(mul_f32x2_noftz(m1_12, bng_12), mul_f32x2_noftz(mul_f32x2_noftz(w_12, make_float2(4.0f, 4.0f)), d12_12));
                        float2 du_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_417), "l"(*(const unsigned long long*)&post_12));
                        float _rcp_418 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_12, d1_12, d1_12), dw_14).x);
                        float _rcp_419 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_12, d1_12, d1_12), dw_14).y);
                        float2 r_42 = make_float2(_rcp_418, _rcp_419);
                        float2 rh_12 = r_42;
                        float2 near_56;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_56) : "l"(*(const unsigned long long*)&ax_27), "l"(*(const unsigned long long*)&d1_12));
                        float2 far_56 = fma_f32x2_rn_noftz(e_12, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_420;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_420) : "f"(near_56.x), "f"(far_56.x));
                        float _min_421;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_421) : "f"(near_56.y), "f"(far_56.y));
                        float2 hb_12 = make_float2(_min_420, _min_421);
                        float2 near_57;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_57) : "l"(*(const unsigned long long*)&av_27), "l"(*(const unsigned long long*)&dw_14));
                        float2 far_57 = fma_f32x2_rn_noftz(w_12, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_422;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_422) : "f"(near_57.x), "f"(far_57.x));
                        float _min_423;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_423) : "f"(near_57.y), "f"(far_57.y));
                        float2 hl_12 = make_float2(_min_422, _min_423);
                        float2 _f32x2_mul_a_424 = mul_f32x2_noftz(mul_f32x2_noftz(hb_12, hl_12), rh_12);
                        float2 habs_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_424), "l"(*(const unsigned long long*)&post_12));
                        g0[6] = __as_u32(__float22bfloat162_rn(dg_12));
                        u0[6] = __as_u32(__float22bfloat162_rn(du_12));
                        dw_8[6] = __as_u32(__float22bfloat162_rn(habs_12)) | sign_14;
                        float2 x_15 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[7]));
                        float2 v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[7]));
                        float2 d_15 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[7]));
                        unsigned int sign_15 = (g0[7] ^ u0[7]) & 2147516416u;
                        float _abs_425;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_425) : "f"(x_15.x));
                        float _abs_426;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_426) : "f"(x_15.y));
                        float2 ax_28 = make_float2(_abs_425, _abs_426);
                        float _abs_427;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_427) : "f"(v_15.x));
                        float _abs_428;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_428) : "f"(v_15.y));
                        float2 av_28 = make_float2(_abs_427, _abs_428);
                        float2 _f32x2_mul_b_429 = make_float2(k1, k1);
                        float2 te_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_13) : "l"(*(const unsigned long long*)&ax_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_429));
                        float2 _f32x2_mul_b_430 = make_float2(k2, k2);
                        float2 tw_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_13) : "l"(*(const unsigned long long*)&av_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_430));
                        float _exp2_431 = approx_exp2(te_13.x);
                        float _exp2_432 = approx_exp2(te_13.y);
                        float2 e_13 = make_float2(_exp2_431, _exp2_432);
                        float _exp2_433 = approx_exp2(tw_13.x);
                        float _exp2_434 = approx_exp2(tw_13.y);
                        float2 w_13 = make_float2(_exp2_433, _exp2_434);
                        float2 p_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_13) : "l"(*(const unsigned long long*)&e_13), "l"(*(const unsigned long long*)&e_13));
                        float2 d1_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_13);
                        float2 d2_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_13);
                        float2 dw_15 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_13);
                        float2 ng_13 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_13);
                        float2 nu_13 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_13);
                        float _abs_435;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_435) : "f"(x_15.x));
                        float _abs_436;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_436) : "f"(x_15.y));
                        float2 ax_29 = make_float2(_abs_435, _abs_436);
                        float _abs_437;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_437) : "f"(v_15.x));
                        float _abs_438;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_438) : "f"(v_15.y));
                        float2 av_29 = make_float2(_abs_437, _abs_438);
                        float2 d12_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_13) : "l"(*(const unsigned long long*)&d1_13), "l"(*(const unsigned long long*)&d2_13));
                        float both_13 = approx_rcp(mul_f32x2_noftz(d12_13, dw_15).x * mul_f32x2_noftz(d12_13, dw_15).y);
                        float2 _f32x2_mul_a_439 = make_float2(mul_f32x2_noftz(d12_13, dw_15).y, mul_f32x2_noftz(d12_13, dw_15).x);
                        float2 _f32x2_mul_b_440 = make_float2(both_13, both_13);
                        float2 r_44;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_44) : "l"(*(const unsigned long long*)&_f32x2_mul_a_439), "l"(*(const unsigned long long*)&_f32x2_mul_b_440));
                        float2 r_43 = r_44;
                        float2 _f32x2_mul_b_441 = mul_f32x2_noftz(r_43, r_43);
                        float2 m1_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_13) : "l"(*(const unsigned long long*)&d_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_441));
                        float2 _f32x2_mul_b_442 = fma_f32x2_rn_noftz(ax_29, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_58;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_58) : "l"(*(const unsigned long long*)&ax_29), "l"(*(const unsigned long long*)&_f32x2_mul_b_442));
                        float2 far_58 = fma_f32x2_rn_noftz(e_13, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_13 = make_float2(max_noftz(near_58.x, far_58.x), max_noftz(near_58.y, far_58.y));
                        float2 _f32x2_mul_b_443 = fma_f32x2_rn_noftz(av_29, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_59;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_59) : "l"(*(const unsigned long long*)&av_29), "l"(*(const unsigned long long*)&_f32x2_mul_b_443));
                        float2 far_59 = fma_f32x2_rn_noftz(w_13, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_13 = make_float2(max_noftz(near_59.x, far_59.x), max_noftz(near_59.y, far_59.y));
                        unsigned int lo_28 = __as_u32(sbng_13.x) | __as_u32(x_15.x) & 2147483648u;
                        unsigned int hi_28 = __as_u32(sbng_13.y) | __as_u32(x_15.y) & 2147483648u;
                        float2 bng_13 = make_float2(__uint_as_float(lo_28), __uint_as_float(hi_28));
                        unsigned int lo_29 = __as_u32(slnu_13.x) | __as_u32(v_15.x) & 2147483648u;
                        unsigned int hi_29 = __as_u32(slnu_13.y) | __as_u32(v_15.y) & 2147483648u;
                        float2 lnu_13 = make_float2(__uint_as_float(lo_29), __uint_as_float(hi_29));
                        float2 q_13 = make_float2(((x_15.x < 0.0f) ? 1.0f : p_13.x), ((x_15.y < 0.0f) ? 1.0f : p_13.y));
                        float2 post_13 = make_float2(((x_15.x < 0.0f) ? p_13.x : 1.0f), ((x_15.y < 0.0f) ? p_13.y : 1.0f));
                        float2 inner_13 = fma_f32x2_rn_noftz(bng_13, mul_f32x2_noftz(d1_13, q_13), mul_f32x2_noftz(mul_f32x2_noftz(e_13, make_float2(4.0f, 4.0f)), d2_13));
                        float2 _f32x2_mul_a_444 = mul_f32x2_noftz(mul_f32x2_noftz(m1_13, lnu_13), mul_f32x2_noftz(dw_15, inner_13));
                        float2 dg_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_444), "l"(*(const unsigned long long*)&post_13));
                        float2 _f32x2_mul_a_445 = mul_f32x2_noftz(mul_f32x2_noftz(m1_13, bng_13), mul_f32x2_noftz(mul_f32x2_noftz(w_13, make_float2(4.0f, 4.0f)), d12_13));
                        float2 du_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_445), "l"(*(const unsigned long long*)&post_13));
                        float _rcp_446 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_13, d1_13, d1_13), dw_15).x);
                        float _rcp_447 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_13, d1_13, d1_13), dw_15).y);
                        float2 r_45 = make_float2(_rcp_446, _rcp_447);
                        float2 rh_13 = r_45;
                        float2 near_60;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_60) : "l"(*(const unsigned long long*)&ax_29), "l"(*(const unsigned long long*)&d1_13));
                        float2 far_60 = fma_f32x2_rn_noftz(e_13, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_448;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_448) : "f"(near_60.x), "f"(far_60.x));
                        float _min_449;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_449) : "f"(near_60.y), "f"(far_60.y));
                        float2 hb_13 = make_float2(_min_448, _min_449);
                        float2 near_61;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_61) : "l"(*(const unsigned long long*)&av_29), "l"(*(const unsigned long long*)&dw_15));
                        float2 far_61 = fma_f32x2_rn_noftz(w_13, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_450;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_450) : "f"(near_61.x), "f"(far_61.x));
                        float _min_451;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_451) : "f"(near_61.y), "f"(far_61.y));
                        float2 hl_13 = make_float2(_min_450, _min_451);
                        float2 _f32x2_mul_a_452 = mul_f32x2_noftz(mul_f32x2_noftz(hb_13, hl_13), rh_13);
                        float2 habs_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_452), "l"(*(const unsigned long long*)&post_13));
                        g0[7] = __as_u32(__float22bfloat162_rn(dg_13));
                        u0[7] = __as_u32(__float22bfloat162_rn(du_13));
                        dw_8[7] = __as_u32(__float22bfloat162_rn(habs_13)) | sign_15;
                        if (global_row < rows) {
                            if (mis_dg == 0) {
                                {
                                    const unsigned* _raw_stv8_453 = reinterpret_cast<const unsigned*>(g0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff + (long long)c_off_1))), "r"(_raw_stv8_453[0]), "r"(_raw_stv8_453[1]), "r"(_raw_stv8_453[2]), "r"(_raw_stv8_453[3]), "r"(_raw_stv8_453[4]), "r"(_raw_stv8_453[5]), "r"(_raw_stv8_453[6]), "r"(_raw_stv8_453[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)c_off_1))[0] = reinterpret_cast<int4*>(g0)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)c_off_1 + 8ll))[0] = reinterpret_cast<int4*>(g0 + (4))[0];
                            }
                            if (mis_du == 0) {
                                {
                                    const unsigned* _raw_stv8_454 = reinterpret_cast<const unsigned*>(u0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff + (long long)c_off_1))), "r"(_raw_stv8_454[0]), "r"(_raw_stv8_454[1]), "r"(_raw_stv8_454[2]), "r"(_raw_stv8_454[3]), "r"(_raw_stv8_454[4]), "r"(_raw_stv8_454[5]), "r"(_raw_stv8_454[6]), "r"(_raw_stv8_454[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)c_off_1))[0] = reinterpret_cast<int4*>(u0)[0];
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)c_off_1 + 8ll))[0] = reinterpret_cast<int4*>(u0 + (4))[0];
                            }
                            if (mis_h == 0) {
                                {
                                    const unsigned* _raw_stv8_455 = reinterpret_cast<const unsigned*>(dw_8);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(h + (hoff + (long long)c_off_1))), "r"(_raw_stv8_455[0]), "r"(_raw_stv8_455[1]), "r"(_raw_stv8_455[2]), "r"(_raw_stv8_455[3]), "r"(_raw_stv8_455[4]), "r"(_raw_stv8_455[5]), "r"(_raw_stv8_455[6]), "r"(_raw_stv8_455[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(h + (hoff + (long long)c_off_1))[0] = reinterpret_cast<int4*>(dw_8)[0];
                                reinterpret_cast<int4*>(h + (hoff + (long long)c_off_1 + 8ll))[0] = reinterpret_cast<int4*>(dw_8 + (4))[0];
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
                    long long hoff_1 = row_1 * h_stride + col_1;
                    int mis_h_1 = (int)((unsigned long long)(h + hoff_1) & 31ull);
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
                                        const unsigned* _raw_stv8_456 = reinterpret_cast<const unsigned*>(dw_16);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(dh_out + (dhoff_2 + (long long)c_off_2))), "r"(_raw_stv8_456[0]), "r"(_raw_stv8_456[1]), "r"(_raw_stv8_456[2]), "r"(_raw_stv8_456[3]), "r"(_raw_stv8_456[4]), "r"(_raw_stv8_456[5]), "r"(_raw_stv8_456[6]), "r"(_raw_stv8_456[7]) : "memory");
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
                        unsigned int sign_16 = (g0_1[0] ^ u0_1[0]) & 2147516416u;
                        float _abs_457;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_457) : "f"(x_16.x));
                        float _abs_458;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_458) : "f"(x_16.y));
                        float2 ax_30 = make_float2(_abs_457, _abs_458);
                        float _abs_459;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_459) : "f"(v_16.x));
                        float _abs_460;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_460) : "f"(v_16.y));
                        float2 av_30 = make_float2(_abs_459, _abs_460);
                        float2 _f32x2_mul_b_461 = make_float2(k1, k1);
                        float2 te_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_14) : "l"(*(const unsigned long long*)&ax_30), "l"(*(const unsigned long long*)&_f32x2_mul_b_461));
                        float2 _f32x2_mul_b_462 = make_float2(k2, k2);
                        float2 tw_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_14) : "l"(*(const unsigned long long*)&av_30), "l"(*(const unsigned long long*)&_f32x2_mul_b_462));
                        float _exp2_463 = approx_exp2(te_14.x);
                        float _exp2_464 = approx_exp2(te_14.y);
                        float2 e_14 = make_float2(_exp2_463, _exp2_464);
                        float _exp2_465 = approx_exp2(tw_14.x);
                        float _exp2_466 = approx_exp2(tw_14.y);
                        float2 w_14 = make_float2(_exp2_465, _exp2_466);
                        float2 _f32x2_mul_b_467 = make_float2(-1.442695f, -1.442695f);
                        float2 tp;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp) : "l"(*(const unsigned long long*)&ax_30), "l"(*(const unsigned long long*)&_f32x2_mul_b_467));
                        float _exp2_468 = approx_exp2_noftz(tp.x);
                        float _exp2_469 = approx_exp2_noftz(tp.y);
                        float2 p_14 = make_float2(_exp2_468, _exp2_469);
                        float2 d1_14 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_14);
                        float2 d2_14 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_14);
                        float2 dw_16_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_14);
                        float2 ng_14 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_14);
                        float2 nu_14 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_14);
                        float _abs_470;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_470) : "f"(x_16.x));
                        float _abs_471;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_471) : "f"(x_16.y));
                        float2 ax_30_1 = make_float2(_abs_470, _abs_471);
                        float _abs_472;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_472) : "f"(v_16.x));
                        float _abs_473;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_473) : "f"(v_16.y));
                        float2 av_30_1 = make_float2(_abs_472, _abs_473);
                        float2 d12_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_14) : "l"(*(const unsigned long long*)&d1_14), "l"(*(const unsigned long long*)&d2_14));
                        float both_14 = approx_rcp(mul_f32x2_noftz(d12_14, dw_16_1).x * mul_f32x2_noftz(d12_14, dw_16_1).y);
                        float2 _f32x2_mul_a_474 = make_float2(mul_f32x2_noftz(d12_14, dw_16_1).y, mul_f32x2_noftz(d12_14, dw_16_1).x);
                        float2 _f32x2_mul_b_475 = make_float2(both_14, both_14);
                        float2 r_46;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_46) : "l"(*(const unsigned long long*)&_f32x2_mul_a_474), "l"(*(const unsigned long long*)&_f32x2_mul_b_475));
                        float2 r_47 = r_46;
                        float2 _f32x2_mul_b_476 = mul_f32x2_noftz(r_47, r_47);
                        float2 m1_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_14) : "l"(*(const unsigned long long*)&d_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_476));
                        float2 _f32x2_mul_b_477 = fma_f32x2_rn_noftz(ax_30_1, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_62;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_62) : "l"(*(const unsigned long long*)&ax_30_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_477));
                        float2 far_62 = fma_f32x2_rn_noftz(e_14, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_14 = make_float2(max_noftz(near_62.x, far_62.x), max_noftz(near_62.y, far_62.y));
                        float2 _f32x2_mul_b_478 = fma_f32x2_rn_noftz(av_30_1, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_62_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_62_1) : "l"(*(const unsigned long long*)&av_30_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_478));
                        float2 far_62_1 = fma_f32x2_rn_noftz(w_14, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_14 = make_float2(max_noftz(near_62_1.x, far_62_1.x), max_noftz(near_62_1.y, far_62_1.y));
                        unsigned int lo_30 = __as_u32(sbng_14.x) | __as_u32(x_16.x) & 2147483648u;
                        unsigned int hi_30 = __as_u32(sbng_14.y) | __as_u32(x_16.y) & 2147483648u;
                        float2 bng_14 = make_float2(__uint_as_float(lo_30), __uint_as_float(hi_30));
                        unsigned int lo_30_1 = __as_u32(slnu_14.x) | __as_u32(v_16.x) & 2147483648u;
                        unsigned int hi_30_1 = __as_u32(slnu_14.y) | __as_u32(v_16.y) & 2147483648u;
                        float2 lnu_14 = make_float2(__uint_as_float(lo_30_1), __uint_as_float(hi_30_1));
                        float2 q_14 = make_float2(((x_16.x < 0.0f) ? 1.0f : p_14.x), ((x_16.y < 0.0f) ? 1.0f : p_14.y));
                        float2 post_14 = make_float2(((x_16.x < 0.0f) ? p_14.x : 1.0f), ((x_16.y < 0.0f) ? p_14.y : 1.0f));
                        float2 inner_14 = fma_f32x2_rn_noftz(bng_14, mul_f32x2_noftz(d1_14, q_14), mul_f32x2_noftz(mul_f32x2_noftz(e_14, make_float2(4.0f, 4.0f)), d2_14));
                        float2 _f32x2_mul_a_479 = mul_f32x2_noftz(mul_f32x2_noftz(m1_14, lnu_14), mul_f32x2_noftz(dw_16_1, inner_14));
                        float2 dg_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_479), "l"(*(const unsigned long long*)&post_14));
                        float2 _f32x2_mul_a_480 = mul_f32x2_noftz(mul_f32x2_noftz(m1_14, bng_14), mul_f32x2_noftz(mul_f32x2_noftz(w_14, make_float2(4.0f, 4.0f)), d12_14));
                        float2 du_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_480), "l"(*(const unsigned long long*)&post_14));
                        float _rcp_481 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_14, d1_14, d1_14), dw_16_1).x);
                        float _rcp_482 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_14, d1_14, d1_14), dw_16_1).y);
                        float2 r_47_1 = make_float2(_rcp_481, _rcp_482);
                        float2 rh_14 = r_47_1;
                        float2 near_63;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_63) : "l"(*(const unsigned long long*)&ax_30_1), "l"(*(const unsigned long long*)&d1_14));
                        float2 far_63 = fma_f32x2_rn_noftz(e_14, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_483;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_483) : "f"(near_63.x), "f"(far_63.x));
                        float _min_484;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_484) : "f"(near_63.y), "f"(far_63.y));
                        float2 hb_14 = make_float2(_min_483, _min_484);
                        float2 near_64;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_64) : "l"(*(const unsigned long long*)&av_30_1), "l"(*(const unsigned long long*)&dw_16_1));
                        float2 far_64 = fma_f32x2_rn_noftz(w_14, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_485;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_485) : "f"(near_64.x), "f"(far_64.x));
                        float _min_486;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_486) : "f"(near_64.y), "f"(far_64.y));
                        float2 hl_14 = make_float2(_min_485, _min_486);
                        float2 _f32x2_mul_a_487 = mul_f32x2_noftz(mul_f32x2_noftz(hb_14, hl_14), rh_14);
                        float2 habs_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_487), "l"(*(const unsigned long long*)&post_14));
                        g0_1[0] = __as_u32(__float22bfloat162_rn(dg_14));
                        u0_1[0] = __as_u32(__float22bfloat162_rn(du_14));
                        dw_16[0] = __as_u32(__float22bfloat162_rn(habs_14)) | sign_16;
                        float2 x_17 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[1]));
                        float2 v_17 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[1]));
                        float2 d_17 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[1]));
                        unsigned int sign_17 = (g0_1[1] ^ u0_1[1]) & 2147516416u;
                        float _abs_488;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_488) : "f"(x_17.x));
                        float _abs_489;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_489) : "f"(x_17.y));
                        float2 ax_31 = make_float2(_abs_488, _abs_489);
                        float _abs_490;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_490) : "f"(v_17.x));
                        float _abs_491;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_491) : "f"(v_17.y));
                        float2 av_31 = make_float2(_abs_490, _abs_491);
                        float2 _f32x2_mul_b_492 = make_float2(k1, k1);
                        float2 te_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_14_1) : "l"(*(const unsigned long long*)&ax_31), "l"(*(const unsigned long long*)&_f32x2_mul_b_492));
                        float2 _f32x2_mul_b_493 = make_float2(k2, k2);
                        float2 tw_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_14_1) : "l"(*(const unsigned long long*)&av_31), "l"(*(const unsigned long long*)&_f32x2_mul_b_493));
                        float _exp2_494 = approx_exp2(te_14_1.x);
                        float _exp2_495 = approx_exp2(te_14_1.y);
                        float2 e_14_1 = make_float2(_exp2_494, _exp2_495);
                        float _exp2_496 = approx_exp2(tw_14_1.x);
                        float _exp2_497 = approx_exp2(tw_14_1.y);
                        float2 w_14_1 = make_float2(_exp2_496, _exp2_497);
                        float2 _f32x2_mul_b_498 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_0) : "l"(*(const unsigned long long*)&ax_31), "l"(*(const unsigned long long*)&_f32x2_mul_b_498));
                        float _exp2_499 = approx_exp2_noftz(tp_0.x);
                        float _exp2_500 = approx_exp2_noftz(tp_0.y);
                        float2 p_14_1 = make_float2(_exp2_499, _exp2_500);
                        float2 d1_14_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_14_1);
                        float2 d2_14_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_14_1);
                        float2 dw_17 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_14_1);
                        float2 ng_14_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_14_1);
                        float2 nu_14_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_14_1);
                        float _abs_501;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_501) : "f"(x_17.x));
                        float _abs_502;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_502) : "f"(x_17.y));
                        float2 ax_32 = make_float2(_abs_501, _abs_502);
                        float _abs_503;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_503) : "f"(v_17.x));
                        float _abs_504;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_504) : "f"(v_17.y));
                        float2 av_32 = make_float2(_abs_503, _abs_504);
                        float2 d12_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_14_1) : "l"(*(const unsigned long long*)&d1_14_1), "l"(*(const unsigned long long*)&d2_14_1));
                        float both_14_1 = approx_rcp(mul_f32x2_noftz(d12_14_1, dw_17).x * mul_f32x2_noftz(d12_14_1, dw_17).y);
                        float2 _f32x2_mul_a_505 = make_float2(mul_f32x2_noftz(d12_14_1, dw_17).y, mul_f32x2_noftz(d12_14_1, dw_17).x);
                        float2 _f32x2_mul_b_506 = make_float2(both_14_1, both_14_1);
                        float2 r_49;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_49) : "l"(*(const unsigned long long*)&_f32x2_mul_a_505), "l"(*(const unsigned long long*)&_f32x2_mul_b_506));
                        float2 r_48 = r_49;
                        float2 _f32x2_mul_b_507 = mul_f32x2_noftz(r_48, r_48);
                        float2 m1_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_14_1) : "l"(*(const unsigned long long*)&d_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_507));
                        float2 _f32x2_mul_b_508 = fma_f32x2_rn_noftz(ax_32, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_65;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_65) : "l"(*(const unsigned long long*)&ax_32), "l"(*(const unsigned long long*)&_f32x2_mul_b_508));
                        float2 far_65 = fma_f32x2_rn_noftz(e_14_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_14_1 = make_float2(max_noftz(near_65.x, far_65.x), max_noftz(near_65.y, far_65.y));
                        float2 _f32x2_mul_b_509 = fma_f32x2_rn_noftz(av_32, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_66;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_66) : "l"(*(const unsigned long long*)&av_32), "l"(*(const unsigned long long*)&_f32x2_mul_b_509));
                        float2 far_66 = fma_f32x2_rn_noftz(w_14_1, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_14_1 = make_float2(max_noftz(near_66.x, far_66.x), max_noftz(near_66.y, far_66.y));
                        unsigned int lo_31 = __as_u32(sbng_14_1.x) | __as_u32(x_17.x) & 2147483648u;
                        unsigned int hi_31 = __as_u32(sbng_14_1.y) | __as_u32(x_17.y) & 2147483648u;
                        float2 bng_14_1 = make_float2(__uint_as_float(lo_31), __uint_as_float(hi_31));
                        unsigned int lo_32 = __as_u32(slnu_14_1.x) | __as_u32(v_17.x) & 2147483648u;
                        unsigned int hi_32 = __as_u32(slnu_14_1.y) | __as_u32(v_17.y) & 2147483648u;
                        float2 lnu_14_1 = make_float2(__uint_as_float(lo_32), __uint_as_float(hi_32));
                        float2 q_14_1 = make_float2(((x_17.x < 0.0f) ? 1.0f : p_14_1.x), ((x_17.y < 0.0f) ? 1.0f : p_14_1.y));
                        float2 post_14_1 = make_float2(((x_17.x < 0.0f) ? p_14_1.x : 1.0f), ((x_17.y < 0.0f) ? p_14_1.y : 1.0f));
                        float2 inner_14_1 = fma_f32x2_rn_noftz(bng_14_1, mul_f32x2_noftz(d1_14_1, q_14_1), mul_f32x2_noftz(mul_f32x2_noftz(e_14_1, make_float2(4.0f, 4.0f)), d2_14_1));
                        float2 _f32x2_mul_a_510 = mul_f32x2_noftz(mul_f32x2_noftz(m1_14_1, lnu_14_1), mul_f32x2_noftz(dw_17, inner_14_1));
                        float2 dg_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_14_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_510), "l"(*(const unsigned long long*)&post_14_1));
                        float2 _f32x2_mul_a_511 = mul_f32x2_noftz(mul_f32x2_noftz(m1_14_1, bng_14_1), mul_f32x2_noftz(mul_f32x2_noftz(w_14_1, make_float2(4.0f, 4.0f)), d12_14_1));
                        float2 du_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_14_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_511), "l"(*(const unsigned long long*)&post_14_1));
                        float _rcp_512 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_14_1, d1_14_1, d1_14_1), dw_17).x);
                        float _rcp_513 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_14_1, d1_14_1, d1_14_1), dw_17).y);
                        float2 r_50 = make_float2(_rcp_512, _rcp_513);
                        float2 rh_14_1 = r_50;
                        float2 near_67;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_67) : "l"(*(const unsigned long long*)&ax_32), "l"(*(const unsigned long long*)&d1_14_1));
                        float2 far_67 = fma_f32x2_rn_noftz(e_14_1, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_514;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_514) : "f"(near_67.x), "f"(far_67.x));
                        float _min_515;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_515) : "f"(near_67.y), "f"(far_67.y));
                        float2 hb_14_1 = make_float2(_min_514, _min_515);
                        float2 near_68;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_68) : "l"(*(const unsigned long long*)&av_32), "l"(*(const unsigned long long*)&dw_17));
                        float2 far_68 = fma_f32x2_rn_noftz(w_14_1, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_516;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_516) : "f"(near_68.x), "f"(far_68.x));
                        float _min_517;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_517) : "f"(near_68.y), "f"(far_68.y));
                        float2 hl_14_1 = make_float2(_min_516, _min_517);
                        float2 _f32x2_mul_a_518 = mul_f32x2_noftz(mul_f32x2_noftz(hb_14_1, hl_14_1), rh_14_1);
                        float2 habs_14_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_14_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_518), "l"(*(const unsigned long long*)&post_14_1));
                        g0_1[1] = __as_u32(__float22bfloat162_rn(dg_14_1));
                        u0_1[1] = __as_u32(__float22bfloat162_rn(du_14_1));
                        dw_16[1] = __as_u32(__float22bfloat162_rn(habs_14_1)) | sign_17;
                        float2 x_18 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[2]));
                        float2 v_18 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[2]));
                        float2 d_18 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[2]));
                        unsigned int sign_18 = (g0_1[2] ^ u0_1[2]) & 2147516416u;
                        float _abs_519;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_519) : "f"(x_18.x));
                        float _abs_520;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_520) : "f"(x_18.y));
                        float2 ax_33 = make_float2(_abs_519, _abs_520);
                        float _abs_521;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_521) : "f"(v_18.x));
                        float _abs_522;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_522) : "f"(v_18.y));
                        float2 av_33 = make_float2(_abs_521, _abs_522);
                        float2 _f32x2_mul_b_523 = make_float2(k1, k1);
                        float2 te_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_15) : "l"(*(const unsigned long long*)&ax_33), "l"(*(const unsigned long long*)&_f32x2_mul_b_523));
                        float2 _f32x2_mul_b_524 = make_float2(k2, k2);
                        float2 tw_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_15) : "l"(*(const unsigned long long*)&av_33), "l"(*(const unsigned long long*)&_f32x2_mul_b_524));
                        float _exp2_525 = approx_exp2(te_15.x);
                        float _exp2_526 = approx_exp2(te_15.y);
                        float2 e_15 = make_float2(_exp2_525, _exp2_526);
                        float _exp2_527 = approx_exp2(tw_15.x);
                        float _exp2_528 = approx_exp2(tw_15.y);
                        float2 w_15 = make_float2(_exp2_527, _exp2_528);
                        float2 _f32x2_mul_b_529 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_1) : "l"(*(const unsigned long long*)&ax_33), "l"(*(const unsigned long long*)&_f32x2_mul_b_529));
                        float _exp2_530 = approx_exp2_noftz(tp_1.x);
                        float _exp2_531 = approx_exp2_noftz(tp_1.y);
                        float2 p_15 = make_float2(_exp2_530, _exp2_531);
                        float2 d1_15 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_15);
                        float2 d2_15 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_15);
                        float2 dw_18 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_15);
                        float2 ng_15 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_15);
                        float2 nu_15 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_15);
                        float _abs_532;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_532) : "f"(x_18.x));
                        float _abs_533;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_533) : "f"(x_18.y));
                        float2 ax_34 = make_float2(_abs_532, _abs_533);
                        float _abs_534;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_534) : "f"(v_18.x));
                        float _abs_535;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_535) : "f"(v_18.y));
                        float2 av_34 = make_float2(_abs_534, _abs_535);
                        float2 d12_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_15) : "l"(*(const unsigned long long*)&d1_15), "l"(*(const unsigned long long*)&d2_15));
                        float both_15 = approx_rcp(mul_f32x2_noftz(d12_15, dw_18).x * mul_f32x2_noftz(d12_15, dw_18).y);
                        float2 _f32x2_mul_a_536 = make_float2(mul_f32x2_noftz(d12_15, dw_18).y, mul_f32x2_noftz(d12_15, dw_18).x);
                        float2 _f32x2_mul_b_537 = make_float2(both_15, both_15);
                        float2 r_52;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_52) : "l"(*(const unsigned long long*)&_f32x2_mul_a_536), "l"(*(const unsigned long long*)&_f32x2_mul_b_537));
                        float2 r_51 = r_52;
                        float2 _f32x2_mul_b_538 = mul_f32x2_noftz(r_51, r_51);
                        float2 m1_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_15) : "l"(*(const unsigned long long*)&d_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_538));
                        float2 _f32x2_mul_b_539 = fma_f32x2_rn_noftz(ax_34, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_69;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_69) : "l"(*(const unsigned long long*)&ax_34), "l"(*(const unsigned long long*)&_f32x2_mul_b_539));
                        float2 far_69 = fma_f32x2_rn_noftz(e_15, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_15 = make_float2(max_noftz(near_69.x, far_69.x), max_noftz(near_69.y, far_69.y));
                        float2 _f32x2_mul_b_540 = fma_f32x2_rn_noftz(av_34, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_70;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_70) : "l"(*(const unsigned long long*)&av_34), "l"(*(const unsigned long long*)&_f32x2_mul_b_540));
                        float2 far_70 = fma_f32x2_rn_noftz(w_15, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_15 = make_float2(max_noftz(near_70.x, far_70.x), max_noftz(near_70.y, far_70.y));
                        unsigned int lo_33 = __as_u32(sbng_15.x) | __as_u32(x_18.x) & 2147483648u;
                        unsigned int hi_33 = __as_u32(sbng_15.y) | __as_u32(x_18.y) & 2147483648u;
                        float2 bng_15 = make_float2(__uint_as_float(lo_33), __uint_as_float(hi_33));
                        unsigned int lo_34 = __as_u32(slnu_15.x) | __as_u32(v_18.x) & 2147483648u;
                        unsigned int hi_34 = __as_u32(slnu_15.y) | __as_u32(v_18.y) & 2147483648u;
                        float2 lnu_15 = make_float2(__uint_as_float(lo_34), __uint_as_float(hi_34));
                        float2 q_15 = make_float2(((x_18.x < 0.0f) ? 1.0f : p_15.x), ((x_18.y < 0.0f) ? 1.0f : p_15.y));
                        float2 post_15 = make_float2(((x_18.x < 0.0f) ? p_15.x : 1.0f), ((x_18.y < 0.0f) ? p_15.y : 1.0f));
                        float2 inner_15 = fma_f32x2_rn_noftz(bng_15, mul_f32x2_noftz(d1_15, q_15), mul_f32x2_noftz(mul_f32x2_noftz(e_15, make_float2(4.0f, 4.0f)), d2_15));
                        float2 _f32x2_mul_a_541 = mul_f32x2_noftz(mul_f32x2_noftz(m1_15, lnu_15), mul_f32x2_noftz(dw_18, inner_15));
                        float2 dg_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_541), "l"(*(const unsigned long long*)&post_15));
                        float2 _f32x2_mul_a_542 = mul_f32x2_noftz(mul_f32x2_noftz(m1_15, bng_15), mul_f32x2_noftz(mul_f32x2_noftz(w_15, make_float2(4.0f, 4.0f)), d12_15));
                        float2 du_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_542), "l"(*(const unsigned long long*)&post_15));
                        float _rcp_543 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_15, d1_15, d1_15), dw_18).x);
                        float _rcp_544 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_15, d1_15, d1_15), dw_18).y);
                        float2 r_53 = make_float2(_rcp_543, _rcp_544);
                        float2 rh_15 = r_53;
                        float2 near_71;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_71) : "l"(*(const unsigned long long*)&ax_34), "l"(*(const unsigned long long*)&d1_15));
                        float2 far_71 = fma_f32x2_rn_noftz(e_15, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_545;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_545) : "f"(near_71.x), "f"(far_71.x));
                        float _min_546;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_546) : "f"(near_71.y), "f"(far_71.y));
                        float2 hb_15 = make_float2(_min_545, _min_546);
                        float2 near_72;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_72) : "l"(*(const unsigned long long*)&av_34), "l"(*(const unsigned long long*)&dw_18));
                        float2 far_72 = fma_f32x2_rn_noftz(w_15, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_547;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_547) : "f"(near_72.x), "f"(far_72.x));
                        float _min_548;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_548) : "f"(near_72.y), "f"(far_72.y));
                        float2 hl_15 = make_float2(_min_547, _min_548);
                        float2 _f32x2_mul_a_549 = mul_f32x2_noftz(mul_f32x2_noftz(hb_15, hl_15), rh_15);
                        float2 habs_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_549), "l"(*(const unsigned long long*)&post_15));
                        g0_1[2] = __as_u32(__float22bfloat162_rn(dg_15));
                        u0_1[2] = __as_u32(__float22bfloat162_rn(du_15));
                        dw_16[2] = __as_u32(__float22bfloat162_rn(habs_15)) | sign_18;
                        float2 x_19 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[3]));
                        float2 v_19 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[3]));
                        float2 d_19 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[3]));
                        unsigned int sign_19 = (g0_1[3] ^ u0_1[3]) & 2147516416u;
                        float _abs_550;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_550) : "f"(x_19.x));
                        float _abs_551;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_551) : "f"(x_19.y));
                        float2 ax_35 = make_float2(_abs_550, _abs_551);
                        float _abs_552;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_552) : "f"(v_19.x));
                        float _abs_553;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_553) : "f"(v_19.y));
                        float2 av_35 = make_float2(_abs_552, _abs_553);
                        float2 _f32x2_mul_b_554 = make_float2(k1, k1);
                        float2 te_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_16) : "l"(*(const unsigned long long*)&ax_35), "l"(*(const unsigned long long*)&_f32x2_mul_b_554));
                        float2 _f32x2_mul_b_555 = make_float2(k2, k2);
                        float2 tw_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_16) : "l"(*(const unsigned long long*)&av_35), "l"(*(const unsigned long long*)&_f32x2_mul_b_555));
                        float _exp2_556 = approx_exp2(te_16.x);
                        float _exp2_557 = approx_exp2(te_16.y);
                        float2 e_16 = make_float2(_exp2_556, _exp2_557);
                        float _exp2_558 = approx_exp2(tw_16.x);
                        float _exp2_559 = approx_exp2(tw_16.y);
                        float2 w_16 = make_float2(_exp2_558, _exp2_559);
                        float2 _f32x2_mul_b_560 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_2) : "l"(*(const unsigned long long*)&ax_35), "l"(*(const unsigned long long*)&_f32x2_mul_b_560));
                        float _exp2_561 = approx_exp2_noftz(tp_2.x);
                        float _exp2_562 = approx_exp2_noftz(tp_2.y);
                        float2 p_16 = make_float2(_exp2_561, _exp2_562);
                        float2 d1_16 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_16);
                        float2 d2_16 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_16);
                        float2 dw_19 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_16);
                        float2 ng_16 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_16);
                        float2 nu_16 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_16);
                        float _abs_563;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_563) : "f"(x_19.x));
                        float _abs_564;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_564) : "f"(x_19.y));
                        float2 ax_36 = make_float2(_abs_563, _abs_564);
                        float _abs_565;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_565) : "f"(v_19.x));
                        float _abs_566;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_566) : "f"(v_19.y));
                        float2 av_36 = make_float2(_abs_565, _abs_566);
                        float2 d12_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_16) : "l"(*(const unsigned long long*)&d1_16), "l"(*(const unsigned long long*)&d2_16));
                        float both_16 = approx_rcp(mul_f32x2_noftz(d12_16, dw_19).x * mul_f32x2_noftz(d12_16, dw_19).y);
                        float2 _f32x2_mul_a_567 = make_float2(mul_f32x2_noftz(d12_16, dw_19).y, mul_f32x2_noftz(d12_16, dw_19).x);
                        float2 _f32x2_mul_b_568 = make_float2(both_16, both_16);
                        float2 r_55;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_55) : "l"(*(const unsigned long long*)&_f32x2_mul_a_567), "l"(*(const unsigned long long*)&_f32x2_mul_b_568));
                        float2 r_54 = r_55;
                        float2 _f32x2_mul_b_569 = mul_f32x2_noftz(r_54, r_54);
                        float2 m1_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_16) : "l"(*(const unsigned long long*)&d_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_569));
                        float2 _f32x2_mul_b_570 = fma_f32x2_rn_noftz(ax_36, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_73;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_73) : "l"(*(const unsigned long long*)&ax_36), "l"(*(const unsigned long long*)&_f32x2_mul_b_570));
                        float2 far_73 = fma_f32x2_rn_noftz(e_16, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_16 = make_float2(max_noftz(near_73.x, far_73.x), max_noftz(near_73.y, far_73.y));
                        float2 _f32x2_mul_b_571 = fma_f32x2_rn_noftz(av_36, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_74;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_74) : "l"(*(const unsigned long long*)&av_36), "l"(*(const unsigned long long*)&_f32x2_mul_b_571));
                        float2 far_74 = fma_f32x2_rn_noftz(w_16, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_16 = make_float2(max_noftz(near_74.x, far_74.x), max_noftz(near_74.y, far_74.y));
                        unsigned int lo_35 = __as_u32(sbng_16.x) | __as_u32(x_19.x) & 2147483648u;
                        unsigned int hi_35 = __as_u32(sbng_16.y) | __as_u32(x_19.y) & 2147483648u;
                        float2 bng_16 = make_float2(__uint_as_float(lo_35), __uint_as_float(hi_35));
                        unsigned int lo_36 = __as_u32(slnu_16.x) | __as_u32(v_19.x) & 2147483648u;
                        unsigned int hi_36 = __as_u32(slnu_16.y) | __as_u32(v_19.y) & 2147483648u;
                        float2 lnu_16 = make_float2(__uint_as_float(lo_36), __uint_as_float(hi_36));
                        float2 q_16 = make_float2(((x_19.x < 0.0f) ? 1.0f : p_16.x), ((x_19.y < 0.0f) ? 1.0f : p_16.y));
                        float2 post_16 = make_float2(((x_19.x < 0.0f) ? p_16.x : 1.0f), ((x_19.y < 0.0f) ? p_16.y : 1.0f));
                        float2 inner_16 = fma_f32x2_rn_noftz(bng_16, mul_f32x2_noftz(d1_16, q_16), mul_f32x2_noftz(mul_f32x2_noftz(e_16, make_float2(4.0f, 4.0f)), d2_16));
                        float2 _f32x2_mul_a_572 = mul_f32x2_noftz(mul_f32x2_noftz(m1_16, lnu_16), mul_f32x2_noftz(dw_19, inner_16));
                        float2 dg_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_16) : "l"(*(const unsigned long long*)&_f32x2_mul_a_572), "l"(*(const unsigned long long*)&post_16));
                        float2 _f32x2_mul_a_573 = mul_f32x2_noftz(mul_f32x2_noftz(m1_16, bng_16), mul_f32x2_noftz(mul_f32x2_noftz(w_16, make_float2(4.0f, 4.0f)), d12_16));
                        float2 du_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_16) : "l"(*(const unsigned long long*)&_f32x2_mul_a_573), "l"(*(const unsigned long long*)&post_16));
                        float _rcp_574 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_16, d1_16, d1_16), dw_19).x);
                        float _rcp_575 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_16, d1_16, d1_16), dw_19).y);
                        float2 r_56 = make_float2(_rcp_574, _rcp_575);
                        float2 rh_16 = r_56;
                        float2 near_75;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_75) : "l"(*(const unsigned long long*)&ax_36), "l"(*(const unsigned long long*)&d1_16));
                        float2 far_75 = fma_f32x2_rn_noftz(e_16, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_576;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_576) : "f"(near_75.x), "f"(far_75.x));
                        float _min_577;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_577) : "f"(near_75.y), "f"(far_75.y));
                        float2 hb_16 = make_float2(_min_576, _min_577);
                        float2 near_76;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_76) : "l"(*(const unsigned long long*)&av_36), "l"(*(const unsigned long long*)&dw_19));
                        float2 far_76 = fma_f32x2_rn_noftz(w_16, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_578;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_578) : "f"(near_76.x), "f"(far_76.x));
                        float _min_579;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_579) : "f"(near_76.y), "f"(far_76.y));
                        float2 hl_16 = make_float2(_min_578, _min_579);
                        float2 _f32x2_mul_a_580 = mul_f32x2_noftz(mul_f32x2_noftz(hb_16, hl_16), rh_16);
                        float2 habs_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_16) : "l"(*(const unsigned long long*)&_f32x2_mul_a_580), "l"(*(const unsigned long long*)&post_16));
                        g0_1[3] = __as_u32(__float22bfloat162_rn(dg_16));
                        u0_1[3] = __as_u32(__float22bfloat162_rn(du_16));
                        dw_16[3] = __as_u32(__float22bfloat162_rn(habs_16)) | sign_19;
                        float2 x_20 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[4]));
                        float2 v_20 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[4]));
                        float2 d_20 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[4]));
                        unsigned int sign_20 = (g0_1[4] ^ u0_1[4]) & 2147516416u;
                        float _abs_581;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_581) : "f"(x_20.x));
                        float _abs_582;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_582) : "f"(x_20.y));
                        float2 ax_37 = make_float2(_abs_581, _abs_582);
                        float _abs_583;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_583) : "f"(v_20.x));
                        float _abs_584;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_584) : "f"(v_20.y));
                        float2 av_37 = make_float2(_abs_583, _abs_584);
                        float2 _f32x2_mul_b_585 = make_float2(k1, k1);
                        float2 te_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_17) : "l"(*(const unsigned long long*)&ax_37), "l"(*(const unsigned long long*)&_f32x2_mul_b_585));
                        float2 _f32x2_mul_b_586 = make_float2(k2, k2);
                        float2 tw_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_17) : "l"(*(const unsigned long long*)&av_37), "l"(*(const unsigned long long*)&_f32x2_mul_b_586));
                        float _exp2_587 = approx_exp2(te_17.x);
                        float _exp2_588 = approx_exp2(te_17.y);
                        float2 e_17 = make_float2(_exp2_587, _exp2_588);
                        float _exp2_589 = approx_exp2(tw_17.x);
                        float _exp2_590 = approx_exp2(tw_17.y);
                        float2 w_17 = make_float2(_exp2_589, _exp2_590);
                        float2 _f32x2_mul_b_591 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_3) : "l"(*(const unsigned long long*)&ax_37), "l"(*(const unsigned long long*)&_f32x2_mul_b_591));
                        float _exp2_592 = approx_exp2_noftz(tp_3.x);
                        float _exp2_593 = approx_exp2_noftz(tp_3.y);
                        float2 p_17 = make_float2(_exp2_592, _exp2_593);
                        float2 d1_17 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_17);
                        float2 d2_17 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_17);
                        float2 dw_20 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_17);
                        float2 ng_17 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_17);
                        float2 nu_17 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_17);
                        float _abs_594;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_594) : "f"(x_20.x));
                        float _abs_595;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_595) : "f"(x_20.y));
                        float2 ax_38 = make_float2(_abs_594, _abs_595);
                        float _abs_596;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_596) : "f"(v_20.x));
                        float _abs_597;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_597) : "f"(v_20.y));
                        float2 av_38 = make_float2(_abs_596, _abs_597);
                        float2 d12_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_17) : "l"(*(const unsigned long long*)&d1_17), "l"(*(const unsigned long long*)&d2_17));
                        float both_17 = approx_rcp(mul_f32x2_noftz(d12_17, dw_20).x * mul_f32x2_noftz(d12_17, dw_20).y);
                        float2 _f32x2_mul_a_598 = make_float2(mul_f32x2_noftz(d12_17, dw_20).y, mul_f32x2_noftz(d12_17, dw_20).x);
                        float2 _f32x2_mul_b_599 = make_float2(both_17, both_17);
                        float2 r_58;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_58) : "l"(*(const unsigned long long*)&_f32x2_mul_a_598), "l"(*(const unsigned long long*)&_f32x2_mul_b_599));
                        float2 r_57 = r_58;
                        float2 _f32x2_mul_b_600 = mul_f32x2_noftz(r_57, r_57);
                        float2 m1_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_17) : "l"(*(const unsigned long long*)&d_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_600));
                        float2 _f32x2_mul_b_601 = fma_f32x2_rn_noftz(ax_38, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_77;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_77) : "l"(*(const unsigned long long*)&ax_38), "l"(*(const unsigned long long*)&_f32x2_mul_b_601));
                        float2 far_77 = fma_f32x2_rn_noftz(e_17, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_17 = make_float2(max_noftz(near_77.x, far_77.x), max_noftz(near_77.y, far_77.y));
                        float2 _f32x2_mul_b_602 = fma_f32x2_rn_noftz(av_38, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_78;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_78) : "l"(*(const unsigned long long*)&av_38), "l"(*(const unsigned long long*)&_f32x2_mul_b_602));
                        float2 far_78 = fma_f32x2_rn_noftz(w_17, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_17 = make_float2(max_noftz(near_78.x, far_78.x), max_noftz(near_78.y, far_78.y));
                        unsigned int lo_37 = __as_u32(sbng_17.x) | __as_u32(x_20.x) & 2147483648u;
                        unsigned int hi_37 = __as_u32(sbng_17.y) | __as_u32(x_20.y) & 2147483648u;
                        float2 bng_17 = make_float2(__uint_as_float(lo_37), __uint_as_float(hi_37));
                        unsigned int lo_38 = __as_u32(slnu_17.x) | __as_u32(v_20.x) & 2147483648u;
                        unsigned int hi_38 = __as_u32(slnu_17.y) | __as_u32(v_20.y) & 2147483648u;
                        float2 lnu_17 = make_float2(__uint_as_float(lo_38), __uint_as_float(hi_38));
                        float2 q_17 = make_float2(((x_20.x < 0.0f) ? 1.0f : p_17.x), ((x_20.y < 0.0f) ? 1.0f : p_17.y));
                        float2 post_17 = make_float2(((x_20.x < 0.0f) ? p_17.x : 1.0f), ((x_20.y < 0.0f) ? p_17.y : 1.0f));
                        float2 inner_17 = fma_f32x2_rn_noftz(bng_17, mul_f32x2_noftz(d1_17, q_17), mul_f32x2_noftz(mul_f32x2_noftz(e_17, make_float2(4.0f, 4.0f)), d2_17));
                        float2 _f32x2_mul_a_603 = mul_f32x2_noftz(mul_f32x2_noftz(m1_17, lnu_17), mul_f32x2_noftz(dw_20, inner_17));
                        float2 dg_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_603), "l"(*(const unsigned long long*)&post_17));
                        float2 _f32x2_mul_a_604 = mul_f32x2_noftz(mul_f32x2_noftz(m1_17, bng_17), mul_f32x2_noftz(mul_f32x2_noftz(w_17, make_float2(4.0f, 4.0f)), d12_17));
                        float2 du_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_604), "l"(*(const unsigned long long*)&post_17));
                        float _rcp_605 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_17, d1_17, d1_17), dw_20).x);
                        float _rcp_606 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_17, d1_17, d1_17), dw_20).y);
                        float2 r_59 = make_float2(_rcp_605, _rcp_606);
                        float2 rh_17 = r_59;
                        float2 near_79;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_79) : "l"(*(const unsigned long long*)&ax_38), "l"(*(const unsigned long long*)&d1_17));
                        float2 far_79 = fma_f32x2_rn_noftz(e_17, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_607;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_607) : "f"(near_79.x), "f"(far_79.x));
                        float _min_608;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_608) : "f"(near_79.y), "f"(far_79.y));
                        float2 hb_17 = make_float2(_min_607, _min_608);
                        float2 near_80;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_80) : "l"(*(const unsigned long long*)&av_38), "l"(*(const unsigned long long*)&dw_20));
                        float2 far_80 = fma_f32x2_rn_noftz(w_17, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_609;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_609) : "f"(near_80.x), "f"(far_80.x));
                        float _min_610;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_610) : "f"(near_80.y), "f"(far_80.y));
                        float2 hl_17 = make_float2(_min_609, _min_610);
                        float2 _f32x2_mul_a_611 = mul_f32x2_noftz(mul_f32x2_noftz(hb_17, hl_17), rh_17);
                        float2 habs_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_611), "l"(*(const unsigned long long*)&post_17));
                        g0_1[4] = __as_u32(__float22bfloat162_rn(dg_17));
                        u0_1[4] = __as_u32(__float22bfloat162_rn(du_17));
                        dw_16[4] = __as_u32(__float22bfloat162_rn(habs_17)) | sign_20;
                        float2 x_21 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[5]));
                        float2 v_21 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[5]));
                        float2 d_21 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[5]));
                        unsigned int sign_21 = (g0_1[5] ^ u0_1[5]) & 2147516416u;
                        float _abs_612;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_612) : "f"(x_21.x));
                        float _abs_613;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_613) : "f"(x_21.y));
                        float2 ax_39 = make_float2(_abs_612, _abs_613);
                        float _abs_614;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_614) : "f"(v_21.x));
                        float _abs_615;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_615) : "f"(v_21.y));
                        float2 av_39 = make_float2(_abs_614, _abs_615);
                        float2 _f32x2_mul_b_616 = make_float2(k1, k1);
                        float2 te_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_18) : "l"(*(const unsigned long long*)&ax_39), "l"(*(const unsigned long long*)&_f32x2_mul_b_616));
                        float2 _f32x2_mul_b_617 = make_float2(k2, k2);
                        float2 tw_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_18) : "l"(*(const unsigned long long*)&av_39), "l"(*(const unsigned long long*)&_f32x2_mul_b_617));
                        float _exp2_618 = approx_exp2(te_18.x);
                        float _exp2_619 = approx_exp2(te_18.y);
                        float2 e_18 = make_float2(_exp2_618, _exp2_619);
                        float _exp2_620 = approx_exp2(tw_18.x);
                        float _exp2_621 = approx_exp2(tw_18.y);
                        float2 w_18 = make_float2(_exp2_620, _exp2_621);
                        float2 _f32x2_mul_b_622 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_4) : "l"(*(const unsigned long long*)&ax_39), "l"(*(const unsigned long long*)&_f32x2_mul_b_622));
                        float _exp2_623 = approx_exp2_noftz(tp_4.x);
                        float _exp2_624 = approx_exp2_noftz(tp_4.y);
                        float2 p_18 = make_float2(_exp2_623, _exp2_624);
                        float2 d1_18 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_18);
                        float2 d2_18 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_18);
                        float2 dw_21 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_18);
                        float2 ng_18 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_18);
                        float2 nu_18 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_18);
                        float _abs_625;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_625) : "f"(x_21.x));
                        float _abs_626;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_626) : "f"(x_21.y));
                        float2 ax_40 = make_float2(_abs_625, _abs_626);
                        float _abs_627;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_627) : "f"(v_21.x));
                        float _abs_628;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_628) : "f"(v_21.y));
                        float2 av_40 = make_float2(_abs_627, _abs_628);
                        float2 d12_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_18) : "l"(*(const unsigned long long*)&d1_18), "l"(*(const unsigned long long*)&d2_18));
                        float both_18 = approx_rcp(mul_f32x2_noftz(d12_18, dw_21).x * mul_f32x2_noftz(d12_18, dw_21).y);
                        float2 _f32x2_mul_a_629 = make_float2(mul_f32x2_noftz(d12_18, dw_21).y, mul_f32x2_noftz(d12_18, dw_21).x);
                        float2 _f32x2_mul_b_630 = make_float2(both_18, both_18);
                        float2 r_61;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_61) : "l"(*(const unsigned long long*)&_f32x2_mul_a_629), "l"(*(const unsigned long long*)&_f32x2_mul_b_630));
                        float2 r_60 = r_61;
                        float2 _f32x2_mul_b_631 = mul_f32x2_noftz(r_60, r_60);
                        float2 m1_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_18) : "l"(*(const unsigned long long*)&d_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_631));
                        float2 _f32x2_mul_b_632 = fma_f32x2_rn_noftz(ax_40, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_81;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_81) : "l"(*(const unsigned long long*)&ax_40), "l"(*(const unsigned long long*)&_f32x2_mul_b_632));
                        float2 far_81 = fma_f32x2_rn_noftz(e_18, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_18 = make_float2(max_noftz(near_81.x, far_81.x), max_noftz(near_81.y, far_81.y));
                        float2 _f32x2_mul_b_633 = fma_f32x2_rn_noftz(av_40, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_82;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_82) : "l"(*(const unsigned long long*)&av_40), "l"(*(const unsigned long long*)&_f32x2_mul_b_633));
                        float2 far_82 = fma_f32x2_rn_noftz(w_18, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_18 = make_float2(max_noftz(near_82.x, far_82.x), max_noftz(near_82.y, far_82.y));
                        unsigned int lo_39 = __as_u32(sbng_18.x) | __as_u32(x_21.x) & 2147483648u;
                        unsigned int hi_39 = __as_u32(sbng_18.y) | __as_u32(x_21.y) & 2147483648u;
                        float2 bng_18 = make_float2(__uint_as_float(lo_39), __uint_as_float(hi_39));
                        unsigned int lo_40 = __as_u32(slnu_18.x) | __as_u32(v_21.x) & 2147483648u;
                        unsigned int hi_40 = __as_u32(slnu_18.y) | __as_u32(v_21.y) & 2147483648u;
                        float2 lnu_18 = make_float2(__uint_as_float(lo_40), __uint_as_float(hi_40));
                        float2 q_18 = make_float2(((x_21.x < 0.0f) ? 1.0f : p_18.x), ((x_21.y < 0.0f) ? 1.0f : p_18.y));
                        float2 post_18 = make_float2(((x_21.x < 0.0f) ? p_18.x : 1.0f), ((x_21.y < 0.0f) ? p_18.y : 1.0f));
                        float2 inner_18 = fma_f32x2_rn_noftz(bng_18, mul_f32x2_noftz(d1_18, q_18), mul_f32x2_noftz(mul_f32x2_noftz(e_18, make_float2(4.0f, 4.0f)), d2_18));
                        float2 _f32x2_mul_a_634 = mul_f32x2_noftz(mul_f32x2_noftz(m1_18, lnu_18), mul_f32x2_noftz(dw_21, inner_18));
                        float2 dg_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_634), "l"(*(const unsigned long long*)&post_18));
                        float2 _f32x2_mul_a_635 = mul_f32x2_noftz(mul_f32x2_noftz(m1_18, bng_18), mul_f32x2_noftz(mul_f32x2_noftz(w_18, make_float2(4.0f, 4.0f)), d12_18));
                        float2 du_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_635), "l"(*(const unsigned long long*)&post_18));
                        float _rcp_636 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_18, d1_18, d1_18), dw_21).x);
                        float _rcp_637 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_18, d1_18, d1_18), dw_21).y);
                        float2 r_62 = make_float2(_rcp_636, _rcp_637);
                        float2 rh_18 = r_62;
                        float2 near_83;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_83) : "l"(*(const unsigned long long*)&ax_40), "l"(*(const unsigned long long*)&d1_18));
                        float2 far_83 = fma_f32x2_rn_noftz(e_18, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_638;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_638) : "f"(near_83.x), "f"(far_83.x));
                        float _min_639;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_639) : "f"(near_83.y), "f"(far_83.y));
                        float2 hb_18 = make_float2(_min_638, _min_639);
                        float2 near_84;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_84) : "l"(*(const unsigned long long*)&av_40), "l"(*(const unsigned long long*)&dw_21));
                        float2 far_84 = fma_f32x2_rn_noftz(w_18, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_640;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_640) : "f"(near_84.x), "f"(far_84.x));
                        float _min_641;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_641) : "f"(near_84.y), "f"(far_84.y));
                        float2 hl_18 = make_float2(_min_640, _min_641);
                        float2 _f32x2_mul_a_642 = mul_f32x2_noftz(mul_f32x2_noftz(hb_18, hl_18), rh_18);
                        float2 habs_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_642), "l"(*(const unsigned long long*)&post_18));
                        g0_1[5] = __as_u32(__float22bfloat162_rn(dg_18));
                        u0_1[5] = __as_u32(__float22bfloat162_rn(du_18));
                        dw_16[5] = __as_u32(__float22bfloat162_rn(habs_18)) | sign_21;
                        float2 x_22 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[6]));
                        float2 v_22 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[6]));
                        float2 d_22 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[6]));
                        unsigned int sign_22 = (g0_1[6] ^ u0_1[6]) & 2147516416u;
                        float _abs_643;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_643) : "f"(x_22.x));
                        float _abs_644;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_644) : "f"(x_22.y));
                        float2 ax_41 = make_float2(_abs_643, _abs_644);
                        float _abs_645;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_645) : "f"(v_22.x));
                        float _abs_646;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_646) : "f"(v_22.y));
                        float2 av_41 = make_float2(_abs_645, _abs_646);
                        float2 _f32x2_mul_b_647 = make_float2(k1, k1);
                        float2 te_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_19) : "l"(*(const unsigned long long*)&ax_41), "l"(*(const unsigned long long*)&_f32x2_mul_b_647));
                        float2 _f32x2_mul_b_648 = make_float2(k2, k2);
                        float2 tw_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_19) : "l"(*(const unsigned long long*)&av_41), "l"(*(const unsigned long long*)&_f32x2_mul_b_648));
                        float _exp2_649 = approx_exp2(te_19.x);
                        float _exp2_650 = approx_exp2(te_19.y);
                        float2 e_19 = make_float2(_exp2_649, _exp2_650);
                        float _exp2_651 = approx_exp2(tw_19.x);
                        float _exp2_652 = approx_exp2(tw_19.y);
                        float2 w_19 = make_float2(_exp2_651, _exp2_652);
                        float2 _f32x2_mul_b_653 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_5) : "l"(*(const unsigned long long*)&ax_41), "l"(*(const unsigned long long*)&_f32x2_mul_b_653));
                        float _exp2_654 = approx_exp2_noftz(tp_5.x);
                        float _exp2_655 = approx_exp2_noftz(tp_5.y);
                        float2 p_19 = make_float2(_exp2_654, _exp2_655);
                        float2 d1_19 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_19);
                        float2 d2_19 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_19);
                        float2 dw_22 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_19);
                        float2 ng_19 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_19);
                        float2 nu_19 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_19);
                        float _abs_656;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_656) : "f"(x_22.x));
                        float _abs_657;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_657) : "f"(x_22.y));
                        float2 ax_42 = make_float2(_abs_656, _abs_657);
                        float _abs_658;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_658) : "f"(v_22.x));
                        float _abs_659;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_659) : "f"(v_22.y));
                        float2 av_42 = make_float2(_abs_658, _abs_659);
                        float2 d12_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_19) : "l"(*(const unsigned long long*)&d1_19), "l"(*(const unsigned long long*)&d2_19));
                        float both_19 = approx_rcp(mul_f32x2_noftz(d12_19, dw_22).x * mul_f32x2_noftz(d12_19, dw_22).y);
                        float2 _f32x2_mul_a_660 = make_float2(mul_f32x2_noftz(d12_19, dw_22).y, mul_f32x2_noftz(d12_19, dw_22).x);
                        float2 _f32x2_mul_b_661 = make_float2(both_19, both_19);
                        float2 r_64;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_64) : "l"(*(const unsigned long long*)&_f32x2_mul_a_660), "l"(*(const unsigned long long*)&_f32x2_mul_b_661));
                        float2 r_63 = r_64;
                        float2 _f32x2_mul_b_662 = mul_f32x2_noftz(r_63, r_63);
                        float2 m1_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_19) : "l"(*(const unsigned long long*)&d_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_662));
                        float2 _f32x2_mul_b_663 = fma_f32x2_rn_noftz(ax_42, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_85;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_85) : "l"(*(const unsigned long long*)&ax_42), "l"(*(const unsigned long long*)&_f32x2_mul_b_663));
                        float2 far_85 = fma_f32x2_rn_noftz(e_19, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_19 = make_float2(max_noftz(near_85.x, far_85.x), max_noftz(near_85.y, far_85.y));
                        float2 _f32x2_mul_b_664 = fma_f32x2_rn_noftz(av_42, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_86;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_86) : "l"(*(const unsigned long long*)&av_42), "l"(*(const unsigned long long*)&_f32x2_mul_b_664));
                        float2 far_86 = fma_f32x2_rn_noftz(w_19, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_19 = make_float2(max_noftz(near_86.x, far_86.x), max_noftz(near_86.y, far_86.y));
                        unsigned int lo_41 = __as_u32(sbng_19.x) | __as_u32(x_22.x) & 2147483648u;
                        unsigned int hi_41 = __as_u32(sbng_19.y) | __as_u32(x_22.y) & 2147483648u;
                        float2 bng_19 = make_float2(__uint_as_float(lo_41), __uint_as_float(hi_41));
                        unsigned int lo_42 = __as_u32(slnu_19.x) | __as_u32(v_22.x) & 2147483648u;
                        unsigned int hi_42 = __as_u32(slnu_19.y) | __as_u32(v_22.y) & 2147483648u;
                        float2 lnu_19 = make_float2(__uint_as_float(lo_42), __uint_as_float(hi_42));
                        float2 q_19 = make_float2(((x_22.x < 0.0f) ? 1.0f : p_19.x), ((x_22.y < 0.0f) ? 1.0f : p_19.y));
                        float2 post_19 = make_float2(((x_22.x < 0.0f) ? p_19.x : 1.0f), ((x_22.y < 0.0f) ? p_19.y : 1.0f));
                        float2 inner_19 = fma_f32x2_rn_noftz(bng_19, mul_f32x2_noftz(d1_19, q_19), mul_f32x2_noftz(mul_f32x2_noftz(e_19, make_float2(4.0f, 4.0f)), d2_19));
                        float2 _f32x2_mul_a_665 = mul_f32x2_noftz(mul_f32x2_noftz(m1_19, lnu_19), mul_f32x2_noftz(dw_22, inner_19));
                        float2 dg_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_665), "l"(*(const unsigned long long*)&post_19));
                        float2 _f32x2_mul_a_666 = mul_f32x2_noftz(mul_f32x2_noftz(m1_19, bng_19), mul_f32x2_noftz(mul_f32x2_noftz(w_19, make_float2(4.0f, 4.0f)), d12_19));
                        float2 du_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_666), "l"(*(const unsigned long long*)&post_19));
                        float _rcp_667 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_19, d1_19, d1_19), dw_22).x);
                        float _rcp_668 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_19, d1_19, d1_19), dw_22).y);
                        float2 r_65 = make_float2(_rcp_667, _rcp_668);
                        float2 rh_19 = r_65;
                        float2 near_87;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_87) : "l"(*(const unsigned long long*)&ax_42), "l"(*(const unsigned long long*)&d1_19));
                        float2 far_87 = fma_f32x2_rn_noftz(e_19, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_669;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_669) : "f"(near_87.x), "f"(far_87.x));
                        float _min_670;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_670) : "f"(near_87.y), "f"(far_87.y));
                        float2 hb_19 = make_float2(_min_669, _min_670);
                        float2 near_88;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_88) : "l"(*(const unsigned long long*)&av_42), "l"(*(const unsigned long long*)&dw_22));
                        float2 far_88 = fma_f32x2_rn_noftz(w_19, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_671;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_671) : "f"(near_88.x), "f"(far_88.x));
                        float _min_672;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_672) : "f"(near_88.y), "f"(far_88.y));
                        float2 hl_19 = make_float2(_min_671, _min_672);
                        float2 _f32x2_mul_a_673 = mul_f32x2_noftz(mul_f32x2_noftz(hb_19, hl_19), rh_19);
                        float2 habs_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_673), "l"(*(const unsigned long long*)&post_19));
                        g0_1[6] = __as_u32(__float22bfloat162_rn(dg_19));
                        u0_1[6] = __as_u32(__float22bfloat162_rn(du_19));
                        dw_16[6] = __as_u32(__float22bfloat162_rn(habs_19)) | sign_22;
                        float2 x_23 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[7]));
                        float2 v_23 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[7]));
                        float2 d_23 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_16[7]));
                        unsigned int sign_23 = (g0_1[7] ^ u0_1[7]) & 2147516416u;
                        float _abs_674;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_674) : "f"(x_23.x));
                        float _abs_675;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_675) : "f"(x_23.y));
                        float2 ax_43 = make_float2(_abs_674, _abs_675);
                        float _abs_676;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_676) : "f"(v_23.x));
                        float _abs_677;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_677) : "f"(v_23.y));
                        float2 av_43 = make_float2(_abs_676, _abs_677);
                        float2 _f32x2_mul_b_678 = make_float2(k1, k1);
                        float2 te_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_20) : "l"(*(const unsigned long long*)&ax_43), "l"(*(const unsigned long long*)&_f32x2_mul_b_678));
                        float2 _f32x2_mul_b_679 = make_float2(k2, k2);
                        float2 tw_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_20) : "l"(*(const unsigned long long*)&av_43), "l"(*(const unsigned long long*)&_f32x2_mul_b_679));
                        float _exp2_680 = approx_exp2(te_20.x);
                        float _exp2_681 = approx_exp2(te_20.y);
                        float2 e_20 = make_float2(_exp2_680, _exp2_681);
                        float _exp2_682 = approx_exp2(tw_20.x);
                        float _exp2_683 = approx_exp2(tw_20.y);
                        float2 w_20 = make_float2(_exp2_682, _exp2_683);
                        float2 _f32x2_mul_b_684 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_6) : "l"(*(const unsigned long long*)&ax_43), "l"(*(const unsigned long long*)&_f32x2_mul_b_684));
                        float _exp2_685 = approx_exp2_noftz(tp_6.x);
                        float _exp2_686 = approx_exp2_noftz(tp_6.y);
                        float2 p_20 = make_float2(_exp2_685, _exp2_686);
                        float2 d1_20 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_20);
                        float2 d2_20 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_20);
                        float2 dw_23 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_20);
                        float2 ng_20 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_20);
                        float2 nu_20 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_20);
                        float _abs_687;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_687) : "f"(x_23.x));
                        float _abs_688;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_688) : "f"(x_23.y));
                        float2 ax_44 = make_float2(_abs_687, _abs_688);
                        float _abs_689;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_689) : "f"(v_23.x));
                        float _abs_690;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_690) : "f"(v_23.y));
                        float2 av_44 = make_float2(_abs_689, _abs_690);
                        float2 d12_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_20) : "l"(*(const unsigned long long*)&d1_20), "l"(*(const unsigned long long*)&d2_20));
                        float both_20 = approx_rcp(mul_f32x2_noftz(d12_20, dw_23).x * mul_f32x2_noftz(d12_20, dw_23).y);
                        float2 _f32x2_mul_a_691 = make_float2(mul_f32x2_noftz(d12_20, dw_23).y, mul_f32x2_noftz(d12_20, dw_23).x);
                        float2 _f32x2_mul_b_692 = make_float2(both_20, both_20);
                        float2 r_67;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_67) : "l"(*(const unsigned long long*)&_f32x2_mul_a_691), "l"(*(const unsigned long long*)&_f32x2_mul_b_692));
                        float2 r_66 = r_67;
                        float2 _f32x2_mul_b_693 = mul_f32x2_noftz(r_66, r_66);
                        float2 m1_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_20) : "l"(*(const unsigned long long*)&d_23), "l"(*(const unsigned long long*)&_f32x2_mul_b_693));
                        float2 _f32x2_mul_b_694 = fma_f32x2_rn_noftz(ax_44, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_89;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_89) : "l"(*(const unsigned long long*)&ax_44), "l"(*(const unsigned long long*)&_f32x2_mul_b_694));
                        float2 far_89 = fma_f32x2_rn_noftz(e_20, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_20 = make_float2(max_noftz(near_89.x, far_89.x), max_noftz(near_89.y, far_89.y));
                        float2 _f32x2_mul_b_695 = fma_f32x2_rn_noftz(av_44, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_90;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_90) : "l"(*(const unsigned long long*)&av_44), "l"(*(const unsigned long long*)&_f32x2_mul_b_695));
                        float2 far_90 = fma_f32x2_rn_noftz(w_20, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_20 = make_float2(max_noftz(near_90.x, far_90.x), max_noftz(near_90.y, far_90.y));
                        unsigned int lo_43 = __as_u32(sbng_20.x) | __as_u32(x_23.x) & 2147483648u;
                        unsigned int hi_43 = __as_u32(sbng_20.y) | __as_u32(x_23.y) & 2147483648u;
                        float2 bng_20 = make_float2(__uint_as_float(lo_43), __uint_as_float(hi_43));
                        unsigned int lo_44 = __as_u32(slnu_20.x) | __as_u32(v_23.x) & 2147483648u;
                        unsigned int hi_44 = __as_u32(slnu_20.y) | __as_u32(v_23.y) & 2147483648u;
                        float2 lnu_20 = make_float2(__uint_as_float(lo_44), __uint_as_float(hi_44));
                        float2 q_20 = make_float2(((x_23.x < 0.0f) ? 1.0f : p_20.x), ((x_23.y < 0.0f) ? 1.0f : p_20.y));
                        float2 post_20 = make_float2(((x_23.x < 0.0f) ? p_20.x : 1.0f), ((x_23.y < 0.0f) ? p_20.y : 1.0f));
                        float2 inner_20 = fma_f32x2_rn_noftz(bng_20, mul_f32x2_noftz(d1_20, q_20), mul_f32x2_noftz(mul_f32x2_noftz(e_20, make_float2(4.0f, 4.0f)), d2_20));
                        float2 _f32x2_mul_a_696 = mul_f32x2_noftz(mul_f32x2_noftz(m1_20, lnu_20), mul_f32x2_noftz(dw_23, inner_20));
                        float2 dg_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_20) : "l"(*(const unsigned long long*)&_f32x2_mul_a_696), "l"(*(const unsigned long long*)&post_20));
                        float2 _f32x2_mul_a_697 = mul_f32x2_noftz(mul_f32x2_noftz(m1_20, bng_20), mul_f32x2_noftz(mul_f32x2_noftz(w_20, make_float2(4.0f, 4.0f)), d12_20));
                        float2 du_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_20) : "l"(*(const unsigned long long*)&_f32x2_mul_a_697), "l"(*(const unsigned long long*)&post_20));
                        float _rcp_698 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_20, d1_20, d1_20), dw_23).x);
                        float _rcp_699 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_20, d1_20, d1_20), dw_23).y);
                        float2 r_68 = make_float2(_rcp_698, _rcp_699);
                        float2 rh_20 = r_68;
                        float2 near_91;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_91) : "l"(*(const unsigned long long*)&ax_44), "l"(*(const unsigned long long*)&d1_20));
                        float2 far_91 = fma_f32x2_rn_noftz(e_20, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_700;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_700) : "f"(near_91.x), "f"(far_91.x));
                        float _min_701;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_701) : "f"(near_91.y), "f"(far_91.y));
                        float2 hb_20 = make_float2(_min_700, _min_701);
                        float2 near_92;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_92) : "l"(*(const unsigned long long*)&av_44), "l"(*(const unsigned long long*)&dw_23));
                        float2 far_92 = fma_f32x2_rn_noftz(w_20, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_702;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_702) : "f"(near_92.x), "f"(far_92.x));
                        float _min_703;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_703) : "f"(near_92.y), "f"(far_92.y));
                        float2 hl_20 = make_float2(_min_702, _min_703);
                        float2 _f32x2_mul_a_704 = mul_f32x2_noftz(mul_f32x2_noftz(hb_20, hl_20), rh_20);
                        float2 habs_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_20) : "l"(*(const unsigned long long*)&_f32x2_mul_a_704), "l"(*(const unsigned long long*)&post_20));
                        g0_1[7] = __as_u32(__float22bfloat162_rn(dg_20));
                        u0_1[7] = __as_u32(__float22bfloat162_rn(du_20));
                        dw_16[7] = __as_u32(__float22bfloat162_rn(habs_20)) | sign_23;
                        if (global_row_1 < rows) {
                            if (mis_dg_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_705 = reinterpret_cast<const unsigned*>(g0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff_1 + (long long)c_off_2))), "r"(_raw_stv8_705[0]), "r"(_raw_stv8_705[1]), "r"(_raw_stv8_705[2]), "r"(_raw_stv8_705[3]), "r"(_raw_stv8_705[4]), "r"(_raw_stv8_705[5]), "r"(_raw_stv8_705[6]), "r"(_raw_stv8_705[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)c_off_2))[0] = reinterpret_cast<int4*>(g0_1)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)c_off_2 + 8ll))[0] = reinterpret_cast<int4*>(g0_1 + (4))[0];
                            }
                            if (mis_du_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_706 = reinterpret_cast<const unsigned*>(u0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff_1 + (long long)c_off_2))), "r"(_raw_stv8_706[0]), "r"(_raw_stv8_706[1]), "r"(_raw_stv8_706[2]), "r"(_raw_stv8_706[3]), "r"(_raw_stv8_706[4]), "r"(_raw_stv8_706[5]), "r"(_raw_stv8_706[6]), "r"(_raw_stv8_706[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)c_off_2))[0] = reinterpret_cast<int4*>(u0_1)[0];
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)c_off_2 + 8ll))[0] = reinterpret_cast<int4*>(u0_1 + (4))[0];
                            }
                            if (mis_h_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_707 = reinterpret_cast<const unsigned*>(dw_16);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(h + (hoff_1 + (long long)c_off_2))), "r"(_raw_stv8_707[0]), "r"(_raw_stv8_707[1]), "r"(_raw_stv8_707[2]), "r"(_raw_stv8_707[3]), "r"(_raw_stv8_707[4]), "r"(_raw_stv8_707[5]), "r"(_raw_stv8_707[6]), "r"(_raw_stv8_707[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(h + (hoff_1 + (long long)c_off_2))[0] = reinterpret_cast<int4*>(dw_16)[0];
                                reinterpret_cast<int4*>(h + (hoff_1 + (long long)c_off_2 + 8ll))[0] = reinterpret_cast<int4*>(dw_16 + (4))[0];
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
                                        const unsigned* _raw_stv8_708 = reinterpret_cast<const unsigned*>(dw_24);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(dh_out + (dhoff_3 + (long long)c_off_3))), "r"(_raw_stv8_708[0]), "r"(_raw_stv8_708[1]), "r"(_raw_stv8_708[2]), "r"(_raw_stv8_708[3]), "r"(_raw_stv8_708[4]), "r"(_raw_stv8_708[5]), "r"(_raw_stv8_708[6]), "r"(_raw_stv8_708[7]) : "memory");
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
                        unsigned int sign_24 = (g0_1[0] ^ u0_1[0]) & 2147516416u;
                        float _abs_709;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_709) : "f"(x_24.x));
                        float _abs_710;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_710) : "f"(x_24.y));
                        float2 ax_45 = make_float2(_abs_709, _abs_710);
                        float _abs_711;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_711) : "f"(v_24.x));
                        float _abs_712;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_712) : "f"(v_24.y));
                        float2 av_45 = make_float2(_abs_711, _abs_712);
                        float2 _f32x2_mul_b_713 = make_float2(k1, k1);
                        float2 te_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_21) : "l"(*(const unsigned long long*)&ax_45), "l"(*(const unsigned long long*)&_f32x2_mul_b_713));
                        float2 _f32x2_mul_b_714 = make_float2(k2, k2);
                        float2 tw_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_21) : "l"(*(const unsigned long long*)&av_45), "l"(*(const unsigned long long*)&_f32x2_mul_b_714));
                        float _exp2_715 = approx_exp2(te_21.x);
                        float _exp2_716 = approx_exp2(te_21.y);
                        float2 e_21 = make_float2(_exp2_715, _exp2_716);
                        float _exp2_717 = approx_exp2(tw_21.x);
                        float _exp2_718 = approx_exp2(tw_21.y);
                        float2 w_21 = make_float2(_exp2_717, _exp2_718);
                        float2 _f32x2_mul_b_719 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_7) : "l"(*(const unsigned long long*)&ax_45), "l"(*(const unsigned long long*)&_f32x2_mul_b_719));
                        float _exp2_720 = approx_exp2_noftz(tp_7.x);
                        float _exp2_721 = approx_exp2_noftz(tp_7.y);
                        float2 p_21 = make_float2(_exp2_720, _exp2_721);
                        float2 d1_21 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_21);
                        float2 d2_21 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_21);
                        float2 dw_24_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_21);
                        float2 ng_21 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_21);
                        float2 nu_21 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_21);
                        float _abs_722;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_722) : "f"(x_24.x));
                        float _abs_723;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_723) : "f"(x_24.y));
                        float2 ax_45_1 = make_float2(_abs_722, _abs_723);
                        float _abs_724;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_724) : "f"(v_24.x));
                        float _abs_725;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_725) : "f"(v_24.y));
                        float2 av_45_1 = make_float2(_abs_724, _abs_725);
                        float2 d12_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_21) : "l"(*(const unsigned long long*)&d1_21), "l"(*(const unsigned long long*)&d2_21));
                        float both_21 = approx_rcp(mul_f32x2_noftz(d12_21, dw_24_1).x * mul_f32x2_noftz(d12_21, dw_24_1).y);
                        float2 _f32x2_mul_a_726 = make_float2(mul_f32x2_noftz(d12_21, dw_24_1).y, mul_f32x2_noftz(d12_21, dw_24_1).x);
                        float2 _f32x2_mul_b_727 = make_float2(both_21, both_21);
                        float2 r_69;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_69) : "l"(*(const unsigned long long*)&_f32x2_mul_a_726), "l"(*(const unsigned long long*)&_f32x2_mul_b_727));
                        float2 r_70 = r_69;
                        float2 _f32x2_mul_b_728 = mul_f32x2_noftz(r_70, r_70);
                        float2 m1_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_21) : "l"(*(const unsigned long long*)&d_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_728));
                        float2 _f32x2_mul_b_729 = fma_f32x2_rn_noftz(ax_45_1, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_93;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_93) : "l"(*(const unsigned long long*)&ax_45_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_729));
                        float2 far_93 = fma_f32x2_rn_noftz(e_21, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_21 = make_float2(max_noftz(near_93.x, far_93.x), max_noftz(near_93.y, far_93.y));
                        float2 _f32x2_mul_b_730 = fma_f32x2_rn_noftz(av_45_1, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_93_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_93_1) : "l"(*(const unsigned long long*)&av_45_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_730));
                        float2 far_93_1 = fma_f32x2_rn_noftz(w_21, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_21 = make_float2(max_noftz(near_93_1.x, far_93_1.x), max_noftz(near_93_1.y, far_93_1.y));
                        unsigned int lo_45 = __as_u32(sbng_21.x) | __as_u32(x_24.x) & 2147483648u;
                        unsigned int hi_45 = __as_u32(sbng_21.y) | __as_u32(x_24.y) & 2147483648u;
                        float2 bng_21 = make_float2(__uint_as_float(lo_45), __uint_as_float(hi_45));
                        unsigned int lo_45_1 = __as_u32(slnu_21.x) | __as_u32(v_24.x) & 2147483648u;
                        unsigned int hi_45_1 = __as_u32(slnu_21.y) | __as_u32(v_24.y) & 2147483648u;
                        float2 lnu_21 = make_float2(__uint_as_float(lo_45_1), __uint_as_float(hi_45_1));
                        float2 q_21 = make_float2(((x_24.x < 0.0f) ? 1.0f : p_21.x), ((x_24.y < 0.0f) ? 1.0f : p_21.y));
                        float2 post_21 = make_float2(((x_24.x < 0.0f) ? p_21.x : 1.0f), ((x_24.y < 0.0f) ? p_21.y : 1.0f));
                        float2 inner_21 = fma_f32x2_rn_noftz(bng_21, mul_f32x2_noftz(d1_21, q_21), mul_f32x2_noftz(mul_f32x2_noftz(e_21, make_float2(4.0f, 4.0f)), d2_21));
                        float2 _f32x2_mul_a_731 = mul_f32x2_noftz(mul_f32x2_noftz(m1_21, lnu_21), mul_f32x2_noftz(dw_24_1, inner_21));
                        float2 dg_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_731), "l"(*(const unsigned long long*)&post_21));
                        float2 _f32x2_mul_a_732 = mul_f32x2_noftz(mul_f32x2_noftz(m1_21, bng_21), mul_f32x2_noftz(mul_f32x2_noftz(w_21, make_float2(4.0f, 4.0f)), d12_21));
                        float2 du_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_732), "l"(*(const unsigned long long*)&post_21));
                        float _rcp_733 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_21, d1_21, d1_21), dw_24_1).x);
                        float _rcp_734 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_21, d1_21, d1_21), dw_24_1).y);
                        float2 r_70_1 = make_float2(_rcp_733, _rcp_734);
                        float2 rh_21 = r_70_1;
                        float2 near_94;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_94) : "l"(*(const unsigned long long*)&ax_45_1), "l"(*(const unsigned long long*)&d1_21));
                        float2 far_94 = fma_f32x2_rn_noftz(e_21, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_735;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_735) : "f"(near_94.x), "f"(far_94.x));
                        float _min_736;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_736) : "f"(near_94.y), "f"(far_94.y));
                        float2 hb_21 = make_float2(_min_735, _min_736);
                        float2 near_95;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_95) : "l"(*(const unsigned long long*)&av_45_1), "l"(*(const unsigned long long*)&dw_24_1));
                        float2 far_95 = fma_f32x2_rn_noftz(w_21, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_737;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_737) : "f"(near_95.x), "f"(far_95.x));
                        float _min_738;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_738) : "f"(near_95.y), "f"(far_95.y));
                        float2 hl_21 = make_float2(_min_737, _min_738);
                        float2 _f32x2_mul_a_739 = mul_f32x2_noftz(mul_f32x2_noftz(hb_21, hl_21), rh_21);
                        float2 habs_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_739), "l"(*(const unsigned long long*)&post_21));
                        g0_1[0] = __as_u32(__float22bfloat162_rn(dg_21));
                        u0_1[0] = __as_u32(__float22bfloat162_rn(du_21));
                        dw_24[0] = __as_u32(__float22bfloat162_rn(habs_21)) | sign_24;
                        float2 x_25 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[1]));
                        float2 v_25 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[1]));
                        float2 d_25 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[1]));
                        unsigned int sign_25 = (g0_1[1] ^ u0_1[1]) & 2147516416u;
                        float _abs_740;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_740) : "f"(x_25.x));
                        float _abs_741;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_741) : "f"(x_25.y));
                        float2 ax_46 = make_float2(_abs_740, _abs_741);
                        float _abs_742;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_742) : "f"(v_25.x));
                        float _abs_743;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_743) : "f"(v_25.y));
                        float2 av_46 = make_float2(_abs_742, _abs_743);
                        float2 _f32x2_mul_b_744 = make_float2(k1, k1);
                        float2 te_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_21_1) : "l"(*(const unsigned long long*)&ax_46), "l"(*(const unsigned long long*)&_f32x2_mul_b_744));
                        float2 _f32x2_mul_b_745 = make_float2(k2, k2);
                        float2 tw_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_21_1) : "l"(*(const unsigned long long*)&av_46), "l"(*(const unsigned long long*)&_f32x2_mul_b_745));
                        float _exp2_746 = approx_exp2(te_21_1.x);
                        float _exp2_747 = approx_exp2(te_21_1.y);
                        float2 e_21_1 = make_float2(_exp2_746, _exp2_747);
                        float _exp2_748 = approx_exp2(tw_21_1.x);
                        float _exp2_749 = approx_exp2(tw_21_1.y);
                        float2 w_21_1 = make_float2(_exp2_748, _exp2_749);
                        float2 _f32x2_mul_b_750 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_7_1) : "l"(*(const unsigned long long*)&ax_46), "l"(*(const unsigned long long*)&_f32x2_mul_b_750));
                        float _exp2_751 = approx_exp2_noftz(tp_7_1.x);
                        float _exp2_752 = approx_exp2_noftz(tp_7_1.y);
                        float2 p_21_1 = make_float2(_exp2_751, _exp2_752);
                        float2 d1_21_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_21_1);
                        float2 d2_21_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_21_1);
                        float2 dw_25 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_21_1);
                        float2 ng_21_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_21_1);
                        float2 nu_21_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_21_1);
                        float _abs_753;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_753) : "f"(x_25.x));
                        float _abs_754;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_754) : "f"(x_25.y));
                        float2 ax_47 = make_float2(_abs_753, _abs_754);
                        float _abs_755;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_755) : "f"(v_25.x));
                        float _abs_756;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_756) : "f"(v_25.y));
                        float2 av_47 = make_float2(_abs_755, _abs_756);
                        float2 d12_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_21_1) : "l"(*(const unsigned long long*)&d1_21_1), "l"(*(const unsigned long long*)&d2_21_1));
                        float both_21_1 = approx_rcp(mul_f32x2_noftz(d12_21_1, dw_25).x * mul_f32x2_noftz(d12_21_1, dw_25).y);
                        float2 _f32x2_mul_a_757 = make_float2(mul_f32x2_noftz(d12_21_1, dw_25).y, mul_f32x2_noftz(d12_21_1, dw_25).x);
                        float2 _f32x2_mul_b_758 = make_float2(both_21_1, both_21_1);
                        float2 r_72;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_72) : "l"(*(const unsigned long long*)&_f32x2_mul_a_757), "l"(*(const unsigned long long*)&_f32x2_mul_b_758));
                        float2 r_71 = r_72;
                        float2 _f32x2_mul_b_759 = mul_f32x2_noftz(r_71, r_71);
                        float2 m1_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_21_1) : "l"(*(const unsigned long long*)&d_25), "l"(*(const unsigned long long*)&_f32x2_mul_b_759));
                        float2 _f32x2_mul_b_760 = fma_f32x2_rn_noftz(ax_47, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_96;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_96) : "l"(*(const unsigned long long*)&ax_47), "l"(*(const unsigned long long*)&_f32x2_mul_b_760));
                        float2 far_96 = fma_f32x2_rn_noftz(e_21_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_21_1 = make_float2(max_noftz(near_96.x, far_96.x), max_noftz(near_96.y, far_96.y));
                        float2 _f32x2_mul_b_761 = fma_f32x2_rn_noftz(av_47, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_97;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_97) : "l"(*(const unsigned long long*)&av_47), "l"(*(const unsigned long long*)&_f32x2_mul_b_761));
                        float2 far_97 = fma_f32x2_rn_noftz(w_21_1, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_21_1 = make_float2(max_noftz(near_97.x, far_97.x), max_noftz(near_97.y, far_97.y));
                        unsigned int lo_46 = __as_u32(sbng_21_1.x) | __as_u32(x_25.x) & 2147483648u;
                        unsigned int hi_46 = __as_u32(sbng_21_1.y) | __as_u32(x_25.y) & 2147483648u;
                        float2 bng_21_1 = make_float2(__uint_as_float(lo_46), __uint_as_float(hi_46));
                        unsigned int lo_47 = __as_u32(slnu_21_1.x) | __as_u32(v_25.x) & 2147483648u;
                        unsigned int hi_47 = __as_u32(slnu_21_1.y) | __as_u32(v_25.y) & 2147483648u;
                        float2 lnu_21_1 = make_float2(__uint_as_float(lo_47), __uint_as_float(hi_47));
                        float2 q_21_1 = make_float2(((x_25.x < 0.0f) ? 1.0f : p_21_1.x), ((x_25.y < 0.0f) ? 1.0f : p_21_1.y));
                        float2 post_21_1 = make_float2(((x_25.x < 0.0f) ? p_21_1.x : 1.0f), ((x_25.y < 0.0f) ? p_21_1.y : 1.0f));
                        float2 inner_21_1 = fma_f32x2_rn_noftz(bng_21_1, mul_f32x2_noftz(d1_21_1, q_21_1), mul_f32x2_noftz(mul_f32x2_noftz(e_21_1, make_float2(4.0f, 4.0f)), d2_21_1));
                        float2 _f32x2_mul_a_762 = mul_f32x2_noftz(mul_f32x2_noftz(m1_21_1, lnu_21_1), mul_f32x2_noftz(dw_25, inner_21_1));
                        float2 dg_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_21_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_762), "l"(*(const unsigned long long*)&post_21_1));
                        float2 _f32x2_mul_a_763 = mul_f32x2_noftz(mul_f32x2_noftz(m1_21_1, bng_21_1), mul_f32x2_noftz(mul_f32x2_noftz(w_21_1, make_float2(4.0f, 4.0f)), d12_21_1));
                        float2 du_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_21_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_763), "l"(*(const unsigned long long*)&post_21_1));
                        float _rcp_764 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_21_1, d1_21_1, d1_21_1), dw_25).x);
                        float _rcp_765 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_21_1, d1_21_1, d1_21_1), dw_25).y);
                        float2 r_73 = make_float2(_rcp_764, _rcp_765);
                        float2 rh_21_1 = r_73;
                        float2 near_98;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_98) : "l"(*(const unsigned long long*)&ax_47), "l"(*(const unsigned long long*)&d1_21_1));
                        float2 far_98 = fma_f32x2_rn_noftz(e_21_1, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_766;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_766) : "f"(near_98.x), "f"(far_98.x));
                        float _min_767;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_767) : "f"(near_98.y), "f"(far_98.y));
                        float2 hb_21_1 = make_float2(_min_766, _min_767);
                        float2 near_99;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_99) : "l"(*(const unsigned long long*)&av_47), "l"(*(const unsigned long long*)&dw_25));
                        float2 far_99 = fma_f32x2_rn_noftz(w_21_1, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_768;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_768) : "f"(near_99.x), "f"(far_99.x));
                        float _min_769;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_769) : "f"(near_99.y), "f"(far_99.y));
                        float2 hl_21_1 = make_float2(_min_768, _min_769);
                        float2 _f32x2_mul_a_770 = mul_f32x2_noftz(mul_f32x2_noftz(hb_21_1, hl_21_1), rh_21_1);
                        float2 habs_21_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_21_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_770), "l"(*(const unsigned long long*)&post_21_1));
                        g0_1[1] = __as_u32(__float22bfloat162_rn(dg_21_1));
                        u0_1[1] = __as_u32(__float22bfloat162_rn(du_21_1));
                        dw_24[1] = __as_u32(__float22bfloat162_rn(habs_21_1)) | sign_25;
                        float2 x_26 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[2]));
                        float2 v_26 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[2]));
                        float2 d_26 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[2]));
                        unsigned int sign_26 = (g0_1[2] ^ u0_1[2]) & 2147516416u;
                        float _abs_771;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_771) : "f"(x_26.x));
                        float _abs_772;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_772) : "f"(x_26.y));
                        float2 ax_48 = make_float2(_abs_771, _abs_772);
                        float _abs_773;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_773) : "f"(v_26.x));
                        float _abs_774;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_774) : "f"(v_26.y));
                        float2 av_48 = make_float2(_abs_773, _abs_774);
                        float2 _f32x2_mul_b_775 = make_float2(k1, k1);
                        float2 te_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_22) : "l"(*(const unsigned long long*)&ax_48), "l"(*(const unsigned long long*)&_f32x2_mul_b_775));
                        float2 _f32x2_mul_b_776 = make_float2(k2, k2);
                        float2 tw_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_22) : "l"(*(const unsigned long long*)&av_48), "l"(*(const unsigned long long*)&_f32x2_mul_b_776));
                        float _exp2_777 = approx_exp2(te_22.x);
                        float _exp2_778 = approx_exp2(te_22.y);
                        float2 e_22 = make_float2(_exp2_777, _exp2_778);
                        float _exp2_779 = approx_exp2(tw_22.x);
                        float _exp2_780 = approx_exp2(tw_22.y);
                        float2 w_22 = make_float2(_exp2_779, _exp2_780);
                        float2 _f32x2_mul_b_781 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_8) : "l"(*(const unsigned long long*)&ax_48), "l"(*(const unsigned long long*)&_f32x2_mul_b_781));
                        float _exp2_782 = approx_exp2_noftz(tp_8.x);
                        float _exp2_783 = approx_exp2_noftz(tp_8.y);
                        float2 p_22 = make_float2(_exp2_782, _exp2_783);
                        float2 d1_22 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_22);
                        float2 d2_22 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_22);
                        float2 dw_26 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_22);
                        float2 ng_22 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_22);
                        float2 nu_22 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_22);
                        float _abs_784;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_784) : "f"(x_26.x));
                        float _abs_785;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_785) : "f"(x_26.y));
                        float2 ax_49 = make_float2(_abs_784, _abs_785);
                        float _abs_786;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_786) : "f"(v_26.x));
                        float _abs_787;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_787) : "f"(v_26.y));
                        float2 av_49 = make_float2(_abs_786, _abs_787);
                        float2 d12_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_22) : "l"(*(const unsigned long long*)&d1_22), "l"(*(const unsigned long long*)&d2_22));
                        float both_22 = approx_rcp(mul_f32x2_noftz(d12_22, dw_26).x * mul_f32x2_noftz(d12_22, dw_26).y);
                        float2 _f32x2_mul_a_788 = make_float2(mul_f32x2_noftz(d12_22, dw_26).y, mul_f32x2_noftz(d12_22, dw_26).x);
                        float2 _f32x2_mul_b_789 = make_float2(both_22, both_22);
                        float2 r_75;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_75) : "l"(*(const unsigned long long*)&_f32x2_mul_a_788), "l"(*(const unsigned long long*)&_f32x2_mul_b_789));
                        float2 r_74 = r_75;
                        float2 _f32x2_mul_b_790 = mul_f32x2_noftz(r_74, r_74);
                        float2 m1_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_22) : "l"(*(const unsigned long long*)&d_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_790));
                        float2 _f32x2_mul_b_791 = fma_f32x2_rn_noftz(ax_49, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_100;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_100) : "l"(*(const unsigned long long*)&ax_49), "l"(*(const unsigned long long*)&_f32x2_mul_b_791));
                        float2 far_100 = fma_f32x2_rn_noftz(e_22, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_22 = make_float2(max_noftz(near_100.x, far_100.x), max_noftz(near_100.y, far_100.y));
                        float2 _f32x2_mul_b_792 = fma_f32x2_rn_noftz(av_49, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_101;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_101) : "l"(*(const unsigned long long*)&av_49), "l"(*(const unsigned long long*)&_f32x2_mul_b_792));
                        float2 far_101 = fma_f32x2_rn_noftz(w_22, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_22 = make_float2(max_noftz(near_101.x, far_101.x), max_noftz(near_101.y, far_101.y));
                        unsigned int lo_48 = __as_u32(sbng_22.x) | __as_u32(x_26.x) & 2147483648u;
                        unsigned int hi_48 = __as_u32(sbng_22.y) | __as_u32(x_26.y) & 2147483648u;
                        float2 bng_22 = make_float2(__uint_as_float(lo_48), __uint_as_float(hi_48));
                        unsigned int lo_49 = __as_u32(slnu_22.x) | __as_u32(v_26.x) & 2147483648u;
                        unsigned int hi_49 = __as_u32(slnu_22.y) | __as_u32(v_26.y) & 2147483648u;
                        float2 lnu_22 = make_float2(__uint_as_float(lo_49), __uint_as_float(hi_49));
                        float2 q_22 = make_float2(((x_26.x < 0.0f) ? 1.0f : p_22.x), ((x_26.y < 0.0f) ? 1.0f : p_22.y));
                        float2 post_22 = make_float2(((x_26.x < 0.0f) ? p_22.x : 1.0f), ((x_26.y < 0.0f) ? p_22.y : 1.0f));
                        float2 inner_22 = fma_f32x2_rn_noftz(bng_22, mul_f32x2_noftz(d1_22, q_22), mul_f32x2_noftz(mul_f32x2_noftz(e_22, make_float2(4.0f, 4.0f)), d2_22));
                        float2 _f32x2_mul_a_793 = mul_f32x2_noftz(mul_f32x2_noftz(m1_22, lnu_22), mul_f32x2_noftz(dw_26, inner_22));
                        float2 dg_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_22) : "l"(*(const unsigned long long*)&_f32x2_mul_a_793), "l"(*(const unsigned long long*)&post_22));
                        float2 _f32x2_mul_a_794 = mul_f32x2_noftz(mul_f32x2_noftz(m1_22, bng_22), mul_f32x2_noftz(mul_f32x2_noftz(w_22, make_float2(4.0f, 4.0f)), d12_22));
                        float2 du_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_22) : "l"(*(const unsigned long long*)&_f32x2_mul_a_794), "l"(*(const unsigned long long*)&post_22));
                        float _rcp_795 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_22, d1_22, d1_22), dw_26).x);
                        float _rcp_796 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_22, d1_22, d1_22), dw_26).y);
                        float2 r_76 = make_float2(_rcp_795, _rcp_796);
                        float2 rh_22 = r_76;
                        float2 near_102;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_102) : "l"(*(const unsigned long long*)&ax_49), "l"(*(const unsigned long long*)&d1_22));
                        float2 far_102 = fma_f32x2_rn_noftz(e_22, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_797;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_797) : "f"(near_102.x), "f"(far_102.x));
                        float _min_798;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_798) : "f"(near_102.y), "f"(far_102.y));
                        float2 hb_22 = make_float2(_min_797, _min_798);
                        float2 near_103;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_103) : "l"(*(const unsigned long long*)&av_49), "l"(*(const unsigned long long*)&dw_26));
                        float2 far_103 = fma_f32x2_rn_noftz(w_22, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_799;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_799) : "f"(near_103.x), "f"(far_103.x));
                        float _min_800;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_800) : "f"(near_103.y), "f"(far_103.y));
                        float2 hl_22 = make_float2(_min_799, _min_800);
                        float2 _f32x2_mul_a_801 = mul_f32x2_noftz(mul_f32x2_noftz(hb_22, hl_22), rh_22);
                        float2 habs_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_22) : "l"(*(const unsigned long long*)&_f32x2_mul_a_801), "l"(*(const unsigned long long*)&post_22));
                        g0_1[2] = __as_u32(__float22bfloat162_rn(dg_22));
                        u0_1[2] = __as_u32(__float22bfloat162_rn(du_22));
                        dw_24[2] = __as_u32(__float22bfloat162_rn(habs_22)) | sign_26;
                        float2 x_27 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[3]));
                        float2 v_27 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[3]));
                        float2 d_27 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[3]));
                        unsigned int sign_27 = (g0_1[3] ^ u0_1[3]) & 2147516416u;
                        float _abs_802;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_802) : "f"(x_27.x));
                        float _abs_803;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_803) : "f"(x_27.y));
                        float2 ax_50 = make_float2(_abs_802, _abs_803);
                        float _abs_804;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_804) : "f"(v_27.x));
                        float _abs_805;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_805) : "f"(v_27.y));
                        float2 av_50 = make_float2(_abs_804, _abs_805);
                        float2 _f32x2_mul_b_806 = make_float2(k1, k1);
                        float2 te_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_23) : "l"(*(const unsigned long long*)&ax_50), "l"(*(const unsigned long long*)&_f32x2_mul_b_806));
                        float2 _f32x2_mul_b_807 = make_float2(k2, k2);
                        float2 tw_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_23) : "l"(*(const unsigned long long*)&av_50), "l"(*(const unsigned long long*)&_f32x2_mul_b_807));
                        float _exp2_808 = approx_exp2(te_23.x);
                        float _exp2_809 = approx_exp2(te_23.y);
                        float2 e_23 = make_float2(_exp2_808, _exp2_809);
                        float _exp2_810 = approx_exp2(tw_23.x);
                        float _exp2_811 = approx_exp2(tw_23.y);
                        float2 w_23 = make_float2(_exp2_810, _exp2_811);
                        float2 _f32x2_mul_b_812 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_9) : "l"(*(const unsigned long long*)&ax_50), "l"(*(const unsigned long long*)&_f32x2_mul_b_812));
                        float _exp2_813 = approx_exp2_noftz(tp_9.x);
                        float _exp2_814 = approx_exp2_noftz(tp_9.y);
                        float2 p_23 = make_float2(_exp2_813, _exp2_814);
                        float2 d1_23 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_23);
                        float2 d2_23 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_23);
                        float2 dw_27 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_23);
                        float2 ng_23 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_23);
                        float2 nu_23 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_23);
                        float _abs_815;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_815) : "f"(x_27.x));
                        float _abs_816;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_816) : "f"(x_27.y));
                        float2 ax_51 = make_float2(_abs_815, _abs_816);
                        float _abs_817;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_817) : "f"(v_27.x));
                        float _abs_818;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_818) : "f"(v_27.y));
                        float2 av_51 = make_float2(_abs_817, _abs_818);
                        float2 d12_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_23) : "l"(*(const unsigned long long*)&d1_23), "l"(*(const unsigned long long*)&d2_23));
                        float both_23 = approx_rcp(mul_f32x2_noftz(d12_23, dw_27).x * mul_f32x2_noftz(d12_23, dw_27).y);
                        float2 _f32x2_mul_a_819 = make_float2(mul_f32x2_noftz(d12_23, dw_27).y, mul_f32x2_noftz(d12_23, dw_27).x);
                        float2 _f32x2_mul_b_820 = make_float2(both_23, both_23);
                        float2 r_78;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_78) : "l"(*(const unsigned long long*)&_f32x2_mul_a_819), "l"(*(const unsigned long long*)&_f32x2_mul_b_820));
                        float2 r_77 = r_78;
                        float2 _f32x2_mul_b_821 = mul_f32x2_noftz(r_77, r_77);
                        float2 m1_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_23) : "l"(*(const unsigned long long*)&d_27), "l"(*(const unsigned long long*)&_f32x2_mul_b_821));
                        float2 _f32x2_mul_b_822 = fma_f32x2_rn_noftz(ax_51, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_104;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_104) : "l"(*(const unsigned long long*)&ax_51), "l"(*(const unsigned long long*)&_f32x2_mul_b_822));
                        float2 far_104 = fma_f32x2_rn_noftz(e_23, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_23 = make_float2(max_noftz(near_104.x, far_104.x), max_noftz(near_104.y, far_104.y));
                        float2 _f32x2_mul_b_823 = fma_f32x2_rn_noftz(av_51, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_105;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_105) : "l"(*(const unsigned long long*)&av_51), "l"(*(const unsigned long long*)&_f32x2_mul_b_823));
                        float2 far_105 = fma_f32x2_rn_noftz(w_23, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_23 = make_float2(max_noftz(near_105.x, far_105.x), max_noftz(near_105.y, far_105.y));
                        unsigned int lo_50 = __as_u32(sbng_23.x) | __as_u32(x_27.x) & 2147483648u;
                        unsigned int hi_50 = __as_u32(sbng_23.y) | __as_u32(x_27.y) & 2147483648u;
                        float2 bng_23 = make_float2(__uint_as_float(lo_50), __uint_as_float(hi_50));
                        unsigned int lo_51 = __as_u32(slnu_23.x) | __as_u32(v_27.x) & 2147483648u;
                        unsigned int hi_51 = __as_u32(slnu_23.y) | __as_u32(v_27.y) & 2147483648u;
                        float2 lnu_23 = make_float2(__uint_as_float(lo_51), __uint_as_float(hi_51));
                        float2 q_23 = make_float2(((x_27.x < 0.0f) ? 1.0f : p_23.x), ((x_27.y < 0.0f) ? 1.0f : p_23.y));
                        float2 post_23 = make_float2(((x_27.x < 0.0f) ? p_23.x : 1.0f), ((x_27.y < 0.0f) ? p_23.y : 1.0f));
                        float2 inner_23 = fma_f32x2_rn_noftz(bng_23, mul_f32x2_noftz(d1_23, q_23), mul_f32x2_noftz(mul_f32x2_noftz(e_23, make_float2(4.0f, 4.0f)), d2_23));
                        float2 _f32x2_mul_a_824 = mul_f32x2_noftz(mul_f32x2_noftz(m1_23, lnu_23), mul_f32x2_noftz(dw_27, inner_23));
                        float2 dg_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_824), "l"(*(const unsigned long long*)&post_23));
                        float2 _f32x2_mul_a_825 = mul_f32x2_noftz(mul_f32x2_noftz(m1_23, bng_23), mul_f32x2_noftz(mul_f32x2_noftz(w_23, make_float2(4.0f, 4.0f)), d12_23));
                        float2 du_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_825), "l"(*(const unsigned long long*)&post_23));
                        float _rcp_826 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_23, d1_23, d1_23), dw_27).x);
                        float _rcp_827 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_23, d1_23, d1_23), dw_27).y);
                        float2 r_79 = make_float2(_rcp_826, _rcp_827);
                        float2 rh_23 = r_79;
                        float2 near_106;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_106) : "l"(*(const unsigned long long*)&ax_51), "l"(*(const unsigned long long*)&d1_23));
                        float2 far_106 = fma_f32x2_rn_noftz(e_23, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_828;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_828) : "f"(near_106.x), "f"(far_106.x));
                        float _min_829;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_829) : "f"(near_106.y), "f"(far_106.y));
                        float2 hb_23 = make_float2(_min_828, _min_829);
                        float2 near_107;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_107) : "l"(*(const unsigned long long*)&av_51), "l"(*(const unsigned long long*)&dw_27));
                        float2 far_107 = fma_f32x2_rn_noftz(w_23, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_830;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_830) : "f"(near_107.x), "f"(far_107.x));
                        float _min_831;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_831) : "f"(near_107.y), "f"(far_107.y));
                        float2 hl_23 = make_float2(_min_830, _min_831);
                        float2 _f32x2_mul_a_832 = mul_f32x2_noftz(mul_f32x2_noftz(hb_23, hl_23), rh_23);
                        float2 habs_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_832), "l"(*(const unsigned long long*)&post_23));
                        g0_1[3] = __as_u32(__float22bfloat162_rn(dg_23));
                        u0_1[3] = __as_u32(__float22bfloat162_rn(du_23));
                        dw_24[3] = __as_u32(__float22bfloat162_rn(habs_23)) | sign_27;
                        float2 x_28 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[4]));
                        float2 v_28 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[4]));
                        float2 d_28 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[4]));
                        unsigned int sign_28 = (g0_1[4] ^ u0_1[4]) & 2147516416u;
                        float _abs_833;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_833) : "f"(x_28.x));
                        float _abs_834;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_834) : "f"(x_28.y));
                        float2 ax_52 = make_float2(_abs_833, _abs_834);
                        float _abs_835;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_835) : "f"(v_28.x));
                        float _abs_836;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_836) : "f"(v_28.y));
                        float2 av_52 = make_float2(_abs_835, _abs_836);
                        float2 _f32x2_mul_b_837 = make_float2(k1, k1);
                        float2 te_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_24) : "l"(*(const unsigned long long*)&ax_52), "l"(*(const unsigned long long*)&_f32x2_mul_b_837));
                        float2 _f32x2_mul_b_838 = make_float2(k2, k2);
                        float2 tw_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_24) : "l"(*(const unsigned long long*)&av_52), "l"(*(const unsigned long long*)&_f32x2_mul_b_838));
                        float _exp2_839 = approx_exp2(te_24.x);
                        float _exp2_840 = approx_exp2(te_24.y);
                        float2 e_24 = make_float2(_exp2_839, _exp2_840);
                        float _exp2_841 = approx_exp2(tw_24.x);
                        float _exp2_842 = approx_exp2(tw_24.y);
                        float2 w_24 = make_float2(_exp2_841, _exp2_842);
                        float2 _f32x2_mul_b_843 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_10) : "l"(*(const unsigned long long*)&ax_52), "l"(*(const unsigned long long*)&_f32x2_mul_b_843));
                        float _exp2_844 = approx_exp2_noftz(tp_10.x);
                        float _exp2_845 = approx_exp2_noftz(tp_10.y);
                        float2 p_24 = make_float2(_exp2_844, _exp2_845);
                        float2 d1_24 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_24);
                        float2 d2_24 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_24);
                        float2 dw_28 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_24);
                        float2 ng_24 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_24);
                        float2 nu_24 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_24);
                        float _abs_846;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_846) : "f"(x_28.x));
                        float _abs_847;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_847) : "f"(x_28.y));
                        float2 ax_53 = make_float2(_abs_846, _abs_847);
                        float _abs_848;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_848) : "f"(v_28.x));
                        float _abs_849;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_849) : "f"(v_28.y));
                        float2 av_53 = make_float2(_abs_848, _abs_849);
                        float2 d12_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_24) : "l"(*(const unsigned long long*)&d1_24), "l"(*(const unsigned long long*)&d2_24));
                        float both_24 = approx_rcp(mul_f32x2_noftz(d12_24, dw_28).x * mul_f32x2_noftz(d12_24, dw_28).y);
                        float2 _f32x2_mul_a_850 = make_float2(mul_f32x2_noftz(d12_24, dw_28).y, mul_f32x2_noftz(d12_24, dw_28).x);
                        float2 _f32x2_mul_b_851 = make_float2(both_24, both_24);
                        float2 r_81;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_81) : "l"(*(const unsigned long long*)&_f32x2_mul_a_850), "l"(*(const unsigned long long*)&_f32x2_mul_b_851));
                        float2 r_80 = r_81;
                        float2 _f32x2_mul_b_852 = mul_f32x2_noftz(r_80, r_80);
                        float2 m1_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_24) : "l"(*(const unsigned long long*)&d_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_852));
                        float2 _f32x2_mul_b_853 = fma_f32x2_rn_noftz(ax_53, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_108;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_108) : "l"(*(const unsigned long long*)&ax_53), "l"(*(const unsigned long long*)&_f32x2_mul_b_853));
                        float2 far_108 = fma_f32x2_rn_noftz(e_24, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_24 = make_float2(max_noftz(near_108.x, far_108.x), max_noftz(near_108.y, far_108.y));
                        float2 _f32x2_mul_b_854 = fma_f32x2_rn_noftz(av_53, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_109;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_109) : "l"(*(const unsigned long long*)&av_53), "l"(*(const unsigned long long*)&_f32x2_mul_b_854));
                        float2 far_109 = fma_f32x2_rn_noftz(w_24, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_24 = make_float2(max_noftz(near_109.x, far_109.x), max_noftz(near_109.y, far_109.y));
                        unsigned int lo_52 = __as_u32(sbng_24.x) | __as_u32(x_28.x) & 2147483648u;
                        unsigned int hi_52 = __as_u32(sbng_24.y) | __as_u32(x_28.y) & 2147483648u;
                        float2 bng_24 = make_float2(__uint_as_float(lo_52), __uint_as_float(hi_52));
                        unsigned int lo_53 = __as_u32(slnu_24.x) | __as_u32(v_28.x) & 2147483648u;
                        unsigned int hi_53 = __as_u32(slnu_24.y) | __as_u32(v_28.y) & 2147483648u;
                        float2 lnu_24 = make_float2(__uint_as_float(lo_53), __uint_as_float(hi_53));
                        float2 q_24 = make_float2(((x_28.x < 0.0f) ? 1.0f : p_24.x), ((x_28.y < 0.0f) ? 1.0f : p_24.y));
                        float2 post_24 = make_float2(((x_28.x < 0.0f) ? p_24.x : 1.0f), ((x_28.y < 0.0f) ? p_24.y : 1.0f));
                        float2 inner_24 = fma_f32x2_rn_noftz(bng_24, mul_f32x2_noftz(d1_24, q_24), mul_f32x2_noftz(mul_f32x2_noftz(e_24, make_float2(4.0f, 4.0f)), d2_24));
                        float2 _f32x2_mul_a_855 = mul_f32x2_noftz(mul_f32x2_noftz(m1_24, lnu_24), mul_f32x2_noftz(dw_28, inner_24));
                        float2 dg_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_24) : "l"(*(const unsigned long long*)&_f32x2_mul_a_855), "l"(*(const unsigned long long*)&post_24));
                        float2 _f32x2_mul_a_856 = mul_f32x2_noftz(mul_f32x2_noftz(m1_24, bng_24), mul_f32x2_noftz(mul_f32x2_noftz(w_24, make_float2(4.0f, 4.0f)), d12_24));
                        float2 du_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_24) : "l"(*(const unsigned long long*)&_f32x2_mul_a_856), "l"(*(const unsigned long long*)&post_24));
                        float _rcp_857 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_24, d1_24, d1_24), dw_28).x);
                        float _rcp_858 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_24, d1_24, d1_24), dw_28).y);
                        float2 r_82 = make_float2(_rcp_857, _rcp_858);
                        float2 rh_24 = r_82;
                        float2 near_110;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_110) : "l"(*(const unsigned long long*)&ax_53), "l"(*(const unsigned long long*)&d1_24));
                        float2 far_110 = fma_f32x2_rn_noftz(e_24, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_859;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_859) : "f"(near_110.x), "f"(far_110.x));
                        float _min_860;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_860) : "f"(near_110.y), "f"(far_110.y));
                        float2 hb_24 = make_float2(_min_859, _min_860);
                        float2 near_111;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_111) : "l"(*(const unsigned long long*)&av_53), "l"(*(const unsigned long long*)&dw_28));
                        float2 far_111 = fma_f32x2_rn_noftz(w_24, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_861;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_861) : "f"(near_111.x), "f"(far_111.x));
                        float _min_862;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_862) : "f"(near_111.y), "f"(far_111.y));
                        float2 hl_24 = make_float2(_min_861, _min_862);
                        float2 _f32x2_mul_a_863 = mul_f32x2_noftz(mul_f32x2_noftz(hb_24, hl_24), rh_24);
                        float2 habs_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_24) : "l"(*(const unsigned long long*)&_f32x2_mul_a_863), "l"(*(const unsigned long long*)&post_24));
                        g0_1[4] = __as_u32(__float22bfloat162_rn(dg_24));
                        u0_1[4] = __as_u32(__float22bfloat162_rn(du_24));
                        dw_24[4] = __as_u32(__float22bfloat162_rn(habs_24)) | sign_28;
                        float2 x_29 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[5]));
                        float2 v_29 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[5]));
                        float2 d_29 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[5]));
                        unsigned int sign_29 = (g0_1[5] ^ u0_1[5]) & 2147516416u;
                        float _abs_864;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_864) : "f"(x_29.x));
                        float _abs_865;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_865) : "f"(x_29.y));
                        float2 ax_54 = make_float2(_abs_864, _abs_865);
                        float _abs_866;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_866) : "f"(v_29.x));
                        float _abs_867;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_867) : "f"(v_29.y));
                        float2 av_54 = make_float2(_abs_866, _abs_867);
                        float2 _f32x2_mul_b_868 = make_float2(k1, k1);
                        float2 te_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_25) : "l"(*(const unsigned long long*)&ax_54), "l"(*(const unsigned long long*)&_f32x2_mul_b_868));
                        float2 _f32x2_mul_b_869 = make_float2(k2, k2);
                        float2 tw_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_25) : "l"(*(const unsigned long long*)&av_54), "l"(*(const unsigned long long*)&_f32x2_mul_b_869));
                        float _exp2_870 = approx_exp2(te_25.x);
                        float _exp2_871 = approx_exp2(te_25.y);
                        float2 e_25 = make_float2(_exp2_870, _exp2_871);
                        float _exp2_872 = approx_exp2(tw_25.x);
                        float _exp2_873 = approx_exp2(tw_25.y);
                        float2 w_25 = make_float2(_exp2_872, _exp2_873);
                        float2 _f32x2_mul_b_874 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_11) : "l"(*(const unsigned long long*)&ax_54), "l"(*(const unsigned long long*)&_f32x2_mul_b_874));
                        float _exp2_875 = approx_exp2_noftz(tp_11.x);
                        float _exp2_876 = approx_exp2_noftz(tp_11.y);
                        float2 p_25 = make_float2(_exp2_875, _exp2_876);
                        float2 d1_25 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_25);
                        float2 d2_25 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_25);
                        float2 dw_29 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_25);
                        float2 ng_25 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_25);
                        float2 nu_25 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_25);
                        float _abs_877;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_877) : "f"(x_29.x));
                        float _abs_878;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_878) : "f"(x_29.y));
                        float2 ax_55 = make_float2(_abs_877, _abs_878);
                        float _abs_879;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_879) : "f"(v_29.x));
                        float _abs_880;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_880) : "f"(v_29.y));
                        float2 av_55 = make_float2(_abs_879, _abs_880);
                        float2 d12_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_25) : "l"(*(const unsigned long long*)&d1_25), "l"(*(const unsigned long long*)&d2_25));
                        float both_25 = approx_rcp(mul_f32x2_noftz(d12_25, dw_29).x * mul_f32x2_noftz(d12_25, dw_29).y);
                        float2 _f32x2_mul_a_881 = make_float2(mul_f32x2_noftz(d12_25, dw_29).y, mul_f32x2_noftz(d12_25, dw_29).x);
                        float2 _f32x2_mul_b_882 = make_float2(both_25, both_25);
                        float2 r_84;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_84) : "l"(*(const unsigned long long*)&_f32x2_mul_a_881), "l"(*(const unsigned long long*)&_f32x2_mul_b_882));
                        float2 r_83 = r_84;
                        float2 _f32x2_mul_b_883 = mul_f32x2_noftz(r_83, r_83);
                        float2 m1_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_25) : "l"(*(const unsigned long long*)&d_29), "l"(*(const unsigned long long*)&_f32x2_mul_b_883));
                        float2 _f32x2_mul_b_884 = fma_f32x2_rn_noftz(ax_55, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_112;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_112) : "l"(*(const unsigned long long*)&ax_55), "l"(*(const unsigned long long*)&_f32x2_mul_b_884));
                        float2 far_112 = fma_f32x2_rn_noftz(e_25, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_25 = make_float2(max_noftz(near_112.x, far_112.x), max_noftz(near_112.y, far_112.y));
                        float2 _f32x2_mul_b_885 = fma_f32x2_rn_noftz(av_55, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_113;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_113) : "l"(*(const unsigned long long*)&av_55), "l"(*(const unsigned long long*)&_f32x2_mul_b_885));
                        float2 far_113 = fma_f32x2_rn_noftz(w_25, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_25 = make_float2(max_noftz(near_113.x, far_113.x), max_noftz(near_113.y, far_113.y));
                        unsigned int lo_54 = __as_u32(sbng_25.x) | __as_u32(x_29.x) & 2147483648u;
                        unsigned int hi_54 = __as_u32(sbng_25.y) | __as_u32(x_29.y) & 2147483648u;
                        float2 bng_25 = make_float2(__uint_as_float(lo_54), __uint_as_float(hi_54));
                        unsigned int lo_55 = __as_u32(slnu_25.x) | __as_u32(v_29.x) & 2147483648u;
                        unsigned int hi_55 = __as_u32(slnu_25.y) | __as_u32(v_29.y) & 2147483648u;
                        float2 lnu_25 = make_float2(__uint_as_float(lo_55), __uint_as_float(hi_55));
                        float2 q_25 = make_float2(((x_29.x < 0.0f) ? 1.0f : p_25.x), ((x_29.y < 0.0f) ? 1.0f : p_25.y));
                        float2 post_25 = make_float2(((x_29.x < 0.0f) ? p_25.x : 1.0f), ((x_29.y < 0.0f) ? p_25.y : 1.0f));
                        float2 inner_25 = fma_f32x2_rn_noftz(bng_25, mul_f32x2_noftz(d1_25, q_25), mul_f32x2_noftz(mul_f32x2_noftz(e_25, make_float2(4.0f, 4.0f)), d2_25));
                        float2 _f32x2_mul_a_886 = mul_f32x2_noftz(mul_f32x2_noftz(m1_25, lnu_25), mul_f32x2_noftz(dw_29, inner_25));
                        float2 dg_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_25) : "l"(*(const unsigned long long*)&_f32x2_mul_a_886), "l"(*(const unsigned long long*)&post_25));
                        float2 _f32x2_mul_a_887 = mul_f32x2_noftz(mul_f32x2_noftz(m1_25, bng_25), mul_f32x2_noftz(mul_f32x2_noftz(w_25, make_float2(4.0f, 4.0f)), d12_25));
                        float2 du_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_25) : "l"(*(const unsigned long long*)&_f32x2_mul_a_887), "l"(*(const unsigned long long*)&post_25));
                        float _rcp_888 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_25, d1_25, d1_25), dw_29).x);
                        float _rcp_889 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_25, d1_25, d1_25), dw_29).y);
                        float2 r_85 = make_float2(_rcp_888, _rcp_889);
                        float2 rh_25 = r_85;
                        float2 near_114;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_114) : "l"(*(const unsigned long long*)&ax_55), "l"(*(const unsigned long long*)&d1_25));
                        float2 far_114 = fma_f32x2_rn_noftz(e_25, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_890;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_890) : "f"(near_114.x), "f"(far_114.x));
                        float _min_891;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_891) : "f"(near_114.y), "f"(far_114.y));
                        float2 hb_25 = make_float2(_min_890, _min_891);
                        float2 near_115;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_115) : "l"(*(const unsigned long long*)&av_55), "l"(*(const unsigned long long*)&dw_29));
                        float2 far_115 = fma_f32x2_rn_noftz(w_25, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_892;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_892) : "f"(near_115.x), "f"(far_115.x));
                        float _min_893;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_893) : "f"(near_115.y), "f"(far_115.y));
                        float2 hl_25 = make_float2(_min_892, _min_893);
                        float2 _f32x2_mul_a_894 = mul_f32x2_noftz(mul_f32x2_noftz(hb_25, hl_25), rh_25);
                        float2 habs_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_25) : "l"(*(const unsigned long long*)&_f32x2_mul_a_894), "l"(*(const unsigned long long*)&post_25));
                        g0_1[5] = __as_u32(__float22bfloat162_rn(dg_25));
                        u0_1[5] = __as_u32(__float22bfloat162_rn(du_25));
                        dw_24[5] = __as_u32(__float22bfloat162_rn(habs_25)) | sign_29;
                        float2 x_30 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[6]));
                        float2 v_30 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[6]));
                        float2 d_30 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[6]));
                        unsigned int sign_30 = (g0_1[6] ^ u0_1[6]) & 2147516416u;
                        float _abs_895;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_895) : "f"(x_30.x));
                        float _abs_896;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_896) : "f"(x_30.y));
                        float2 ax_56 = make_float2(_abs_895, _abs_896);
                        float _abs_897;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_897) : "f"(v_30.x));
                        float _abs_898;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_898) : "f"(v_30.y));
                        float2 av_56 = make_float2(_abs_897, _abs_898);
                        float2 _f32x2_mul_b_899 = make_float2(k1, k1);
                        float2 te_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_26) : "l"(*(const unsigned long long*)&ax_56), "l"(*(const unsigned long long*)&_f32x2_mul_b_899));
                        float2 _f32x2_mul_b_900 = make_float2(k2, k2);
                        float2 tw_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_26) : "l"(*(const unsigned long long*)&av_56), "l"(*(const unsigned long long*)&_f32x2_mul_b_900));
                        float _exp2_901 = approx_exp2(te_26.x);
                        float _exp2_902 = approx_exp2(te_26.y);
                        float2 e_26 = make_float2(_exp2_901, _exp2_902);
                        float _exp2_903 = approx_exp2(tw_26.x);
                        float _exp2_904 = approx_exp2(tw_26.y);
                        float2 w_26 = make_float2(_exp2_903, _exp2_904);
                        float2 _f32x2_mul_b_905 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_12) : "l"(*(const unsigned long long*)&ax_56), "l"(*(const unsigned long long*)&_f32x2_mul_b_905));
                        float _exp2_906 = approx_exp2_noftz(tp_12.x);
                        float _exp2_907 = approx_exp2_noftz(tp_12.y);
                        float2 p_26 = make_float2(_exp2_906, _exp2_907);
                        float2 d1_26 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_26);
                        float2 d2_26 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_26);
                        float2 dw_30 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_26);
                        float2 ng_26 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_26);
                        float2 nu_26 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_26);
                        float _abs_908;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_908) : "f"(x_30.x));
                        float _abs_909;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_909) : "f"(x_30.y));
                        float2 ax_57 = make_float2(_abs_908, _abs_909);
                        float _abs_910;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_910) : "f"(v_30.x));
                        float _abs_911;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_911) : "f"(v_30.y));
                        float2 av_57 = make_float2(_abs_910, _abs_911);
                        float2 d12_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_26) : "l"(*(const unsigned long long*)&d1_26), "l"(*(const unsigned long long*)&d2_26));
                        float both_26 = approx_rcp(mul_f32x2_noftz(d12_26, dw_30).x * mul_f32x2_noftz(d12_26, dw_30).y);
                        float2 _f32x2_mul_a_912 = make_float2(mul_f32x2_noftz(d12_26, dw_30).y, mul_f32x2_noftz(d12_26, dw_30).x);
                        float2 _f32x2_mul_b_913 = make_float2(both_26, both_26);
                        float2 r_87;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_87) : "l"(*(const unsigned long long*)&_f32x2_mul_a_912), "l"(*(const unsigned long long*)&_f32x2_mul_b_913));
                        float2 r_86 = r_87;
                        float2 _f32x2_mul_b_914 = mul_f32x2_noftz(r_86, r_86);
                        float2 m1_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_26) : "l"(*(const unsigned long long*)&d_30), "l"(*(const unsigned long long*)&_f32x2_mul_b_914));
                        float2 _f32x2_mul_b_915 = fma_f32x2_rn_noftz(ax_57, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_116;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_116) : "l"(*(const unsigned long long*)&ax_57), "l"(*(const unsigned long long*)&_f32x2_mul_b_915));
                        float2 far_116 = fma_f32x2_rn_noftz(e_26, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_26 = make_float2(max_noftz(near_116.x, far_116.x), max_noftz(near_116.y, far_116.y));
                        float2 _f32x2_mul_b_916 = fma_f32x2_rn_noftz(av_57, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_117;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_117) : "l"(*(const unsigned long long*)&av_57), "l"(*(const unsigned long long*)&_f32x2_mul_b_916));
                        float2 far_117 = fma_f32x2_rn_noftz(w_26, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_26 = make_float2(max_noftz(near_117.x, far_117.x), max_noftz(near_117.y, far_117.y));
                        unsigned int lo_56 = __as_u32(sbng_26.x) | __as_u32(x_30.x) & 2147483648u;
                        unsigned int hi_56 = __as_u32(sbng_26.y) | __as_u32(x_30.y) & 2147483648u;
                        float2 bng_26 = make_float2(__uint_as_float(lo_56), __uint_as_float(hi_56));
                        unsigned int lo_57 = __as_u32(slnu_26.x) | __as_u32(v_30.x) & 2147483648u;
                        unsigned int hi_57 = __as_u32(slnu_26.y) | __as_u32(v_30.y) & 2147483648u;
                        float2 lnu_26 = make_float2(__uint_as_float(lo_57), __uint_as_float(hi_57));
                        float2 q_26 = make_float2(((x_30.x < 0.0f) ? 1.0f : p_26.x), ((x_30.y < 0.0f) ? 1.0f : p_26.y));
                        float2 post_26 = make_float2(((x_30.x < 0.0f) ? p_26.x : 1.0f), ((x_30.y < 0.0f) ? p_26.y : 1.0f));
                        float2 inner_26 = fma_f32x2_rn_noftz(bng_26, mul_f32x2_noftz(d1_26, q_26), mul_f32x2_noftz(mul_f32x2_noftz(e_26, make_float2(4.0f, 4.0f)), d2_26));
                        float2 _f32x2_mul_a_917 = mul_f32x2_noftz(mul_f32x2_noftz(m1_26, lnu_26), mul_f32x2_noftz(dw_30, inner_26));
                        float2 dg_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_26) : "l"(*(const unsigned long long*)&_f32x2_mul_a_917), "l"(*(const unsigned long long*)&post_26));
                        float2 _f32x2_mul_a_918 = mul_f32x2_noftz(mul_f32x2_noftz(m1_26, bng_26), mul_f32x2_noftz(mul_f32x2_noftz(w_26, make_float2(4.0f, 4.0f)), d12_26));
                        float2 du_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_26) : "l"(*(const unsigned long long*)&_f32x2_mul_a_918), "l"(*(const unsigned long long*)&post_26));
                        float _rcp_919 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_26, d1_26, d1_26), dw_30).x);
                        float _rcp_920 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_26, d1_26, d1_26), dw_30).y);
                        float2 r_88 = make_float2(_rcp_919, _rcp_920);
                        float2 rh_26 = r_88;
                        float2 near_118;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_118) : "l"(*(const unsigned long long*)&ax_57), "l"(*(const unsigned long long*)&d1_26));
                        float2 far_118 = fma_f32x2_rn_noftz(e_26, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_921;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_921) : "f"(near_118.x), "f"(far_118.x));
                        float _min_922;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_922) : "f"(near_118.y), "f"(far_118.y));
                        float2 hb_26 = make_float2(_min_921, _min_922);
                        float2 near_119;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_119) : "l"(*(const unsigned long long*)&av_57), "l"(*(const unsigned long long*)&dw_30));
                        float2 far_119 = fma_f32x2_rn_noftz(w_26, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_923;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_923) : "f"(near_119.x), "f"(far_119.x));
                        float _min_924;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_924) : "f"(near_119.y), "f"(far_119.y));
                        float2 hl_26 = make_float2(_min_923, _min_924);
                        float2 _f32x2_mul_a_925 = mul_f32x2_noftz(mul_f32x2_noftz(hb_26, hl_26), rh_26);
                        float2 habs_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_26) : "l"(*(const unsigned long long*)&_f32x2_mul_a_925), "l"(*(const unsigned long long*)&post_26));
                        g0_1[6] = __as_u32(__float22bfloat162_rn(dg_26));
                        u0_1[6] = __as_u32(__float22bfloat162_rn(du_26));
                        dw_24[6] = __as_u32(__float22bfloat162_rn(habs_26)) | sign_30;
                        float2 x_31 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[7]));
                        float2 v_31 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[7]));
                        float2 d_31 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_24[7]));
                        unsigned int sign_31 = (g0_1[7] ^ u0_1[7]) & 2147516416u;
                        float _abs_926;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_926) : "f"(x_31.x));
                        float _abs_927;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_927) : "f"(x_31.y));
                        float2 ax_58 = make_float2(_abs_926, _abs_927);
                        float _abs_928;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_928) : "f"(v_31.x));
                        float _abs_929;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_929) : "f"(v_31.y));
                        float2 av_58 = make_float2(_abs_928, _abs_929);
                        float2 _f32x2_mul_b_930 = make_float2(k1, k1);
                        float2 te_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_27) : "l"(*(const unsigned long long*)&ax_58), "l"(*(const unsigned long long*)&_f32x2_mul_b_930));
                        float2 _f32x2_mul_b_931 = make_float2(k2, k2);
                        float2 tw_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_27) : "l"(*(const unsigned long long*)&av_58), "l"(*(const unsigned long long*)&_f32x2_mul_b_931));
                        float _exp2_932 = approx_exp2(te_27.x);
                        float _exp2_933 = approx_exp2(te_27.y);
                        float2 e_27 = make_float2(_exp2_932, _exp2_933);
                        float _exp2_934 = approx_exp2(tw_27.x);
                        float _exp2_935 = approx_exp2(tw_27.y);
                        float2 w_27 = make_float2(_exp2_934, _exp2_935);
                        float2 _f32x2_mul_b_936 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_13) : "l"(*(const unsigned long long*)&ax_58), "l"(*(const unsigned long long*)&_f32x2_mul_b_936));
                        float _exp2_937 = approx_exp2_noftz(tp_13.x);
                        float _exp2_938 = approx_exp2_noftz(tp_13.y);
                        float2 p_27 = make_float2(_exp2_937, _exp2_938);
                        float2 d1_27 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_27);
                        float2 d2_27 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_27);
                        float2 dw_31 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_27);
                        float2 ng_27 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_27);
                        float2 nu_27 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_27);
                        float _abs_939;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_939) : "f"(x_31.x));
                        float _abs_940;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_940) : "f"(x_31.y));
                        float2 ax_59 = make_float2(_abs_939, _abs_940);
                        float _abs_941;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_941) : "f"(v_31.x));
                        float _abs_942;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_942) : "f"(v_31.y));
                        float2 av_59 = make_float2(_abs_941, _abs_942);
                        float2 d12_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_27) : "l"(*(const unsigned long long*)&d1_27), "l"(*(const unsigned long long*)&d2_27));
                        float both_27 = approx_rcp(mul_f32x2_noftz(d12_27, dw_31).x * mul_f32x2_noftz(d12_27, dw_31).y);
                        float2 _f32x2_mul_a_943 = make_float2(mul_f32x2_noftz(d12_27, dw_31).y, mul_f32x2_noftz(d12_27, dw_31).x);
                        float2 _f32x2_mul_b_944 = make_float2(both_27, both_27);
                        float2 r_90;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_90) : "l"(*(const unsigned long long*)&_f32x2_mul_a_943), "l"(*(const unsigned long long*)&_f32x2_mul_b_944));
                        float2 r_89 = r_90;
                        float2 _f32x2_mul_b_945 = mul_f32x2_noftz(r_89, r_89);
                        float2 m1_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_27) : "l"(*(const unsigned long long*)&d_31), "l"(*(const unsigned long long*)&_f32x2_mul_b_945));
                        float2 _f32x2_mul_b_946 = fma_f32x2_rn_noftz(ax_59, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_120;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_120) : "l"(*(const unsigned long long*)&ax_59), "l"(*(const unsigned long long*)&_f32x2_mul_b_946));
                        float2 far_120 = fma_f32x2_rn_noftz(e_27, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_27 = make_float2(max_noftz(near_120.x, far_120.x), max_noftz(near_120.y, far_120.y));
                        float2 _f32x2_mul_b_947 = fma_f32x2_rn_noftz(av_59, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_121;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_121) : "l"(*(const unsigned long long*)&av_59), "l"(*(const unsigned long long*)&_f32x2_mul_b_947));
                        float2 far_121 = fma_f32x2_rn_noftz(w_27, make_float2(nl, nl), make_float2(sdl, sdl));
                        float2 slnu_27 = make_float2(max_noftz(near_121.x, far_121.x), max_noftz(near_121.y, far_121.y));
                        unsigned int lo_58 = __as_u32(sbng_27.x) | __as_u32(x_31.x) & 2147483648u;
                        unsigned int hi_58 = __as_u32(sbng_27.y) | __as_u32(x_31.y) & 2147483648u;
                        float2 bng_27 = make_float2(__uint_as_float(lo_58), __uint_as_float(hi_58));
                        unsigned int lo_59 = __as_u32(slnu_27.x) | __as_u32(v_31.x) & 2147483648u;
                        unsigned int hi_59 = __as_u32(slnu_27.y) | __as_u32(v_31.y) & 2147483648u;
                        float2 lnu_27 = make_float2(__uint_as_float(lo_59), __uint_as_float(hi_59));
                        float2 q_27 = make_float2(((x_31.x < 0.0f) ? 1.0f : p_27.x), ((x_31.y < 0.0f) ? 1.0f : p_27.y));
                        float2 post_27 = make_float2(((x_31.x < 0.0f) ? p_27.x : 1.0f), ((x_31.y < 0.0f) ? p_27.y : 1.0f));
                        float2 inner_27 = fma_f32x2_rn_noftz(bng_27, mul_f32x2_noftz(d1_27, q_27), mul_f32x2_noftz(mul_f32x2_noftz(e_27, make_float2(4.0f, 4.0f)), d2_27));
                        float2 _f32x2_mul_a_948 = mul_f32x2_noftz(mul_f32x2_noftz(m1_27, lnu_27), mul_f32x2_noftz(dw_31, inner_27));
                        float2 dg_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_27) : "l"(*(const unsigned long long*)&_f32x2_mul_a_948), "l"(*(const unsigned long long*)&post_27));
                        float2 _f32x2_mul_a_949 = mul_f32x2_noftz(mul_f32x2_noftz(m1_27, bng_27), mul_f32x2_noftz(mul_f32x2_noftz(w_27, make_float2(4.0f, 4.0f)), d12_27));
                        float2 du_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_27) : "l"(*(const unsigned long long*)&_f32x2_mul_a_949), "l"(*(const unsigned long long*)&post_27));
                        float _rcp_950 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_27, d1_27, d1_27), dw_31).x);
                        float _rcp_951 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_27, d1_27, d1_27), dw_31).y);
                        float2 r_91 = make_float2(_rcp_950, _rcp_951);
                        float2 rh_27 = r_91;
                        float2 near_122;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_122) : "l"(*(const unsigned long long*)&ax_59), "l"(*(const unsigned long long*)&d1_27));
                        float2 far_122 = fma_f32x2_rn_noftz(e_27, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_952;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_952) : "f"(near_122.x), "f"(far_122.x));
                        float _min_953;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_953) : "f"(near_122.y), "f"(far_122.y));
                        float2 hb_27 = make_float2(_min_952, _min_953);
                        float2 near_123;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_123) : "l"(*(const unsigned long long*)&av_59), "l"(*(const unsigned long long*)&dw_31));
                        float2 far_123 = fma_f32x2_rn_noftz(w_27, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_954;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_954) : "f"(near_123.x), "f"(far_123.x));
                        float _min_955;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_955) : "f"(near_123.y), "f"(far_123.y));
                        float2 hl_27 = make_float2(_min_954, _min_955);
                        float2 _f32x2_mul_a_956 = mul_f32x2_noftz(mul_f32x2_noftz(hb_27, hl_27), rh_27);
                        float2 habs_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_27) : "l"(*(const unsigned long long*)&_f32x2_mul_a_956), "l"(*(const unsigned long long*)&post_27));
                        g0_1[7] = __as_u32(__float22bfloat162_rn(dg_27));
                        u0_1[7] = __as_u32(__float22bfloat162_rn(du_27));
                        dw_24[7] = __as_u32(__float22bfloat162_rn(habs_27)) | sign_31;
                        if (global_row_1 < rows) {
                            if (mis_dg_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_957 = reinterpret_cast<const unsigned*>(g0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff_1 + (long long)c_off_3))), "r"(_raw_stv8_957[0]), "r"(_raw_stv8_957[1]), "r"(_raw_stv8_957[2]), "r"(_raw_stv8_957[3]), "r"(_raw_stv8_957[4]), "r"(_raw_stv8_957[5]), "r"(_raw_stv8_957[6]), "r"(_raw_stv8_957[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)c_off_3))[0] = reinterpret_cast<int4*>(g0_1)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)c_off_3 + 8ll))[0] = reinterpret_cast<int4*>(g0_1 + (4))[0];
                            }
                            if (mis_du_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_958 = reinterpret_cast<const unsigned*>(u0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff_1 + (long long)c_off_3))), "r"(_raw_stv8_958[0]), "r"(_raw_stv8_958[1]), "r"(_raw_stv8_958[2]), "r"(_raw_stv8_958[3]), "r"(_raw_stv8_958[4]), "r"(_raw_stv8_958[5]), "r"(_raw_stv8_958[6]), "r"(_raw_stv8_958[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)c_off_3))[0] = reinterpret_cast<int4*>(u0_1)[0];
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)c_off_3 + 8ll))[0] = reinterpret_cast<int4*>(u0_1 + (4))[0];
                            }
                            if (mis_h_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_959 = reinterpret_cast<const unsigned*>(dw_24);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(h + (hoff_1 + (long long)c_off_3))), "r"(_raw_stv8_959[0]), "r"(_raw_stv8_959[1]), "r"(_raw_stv8_959[2]), "r"(_raw_stv8_959[3]), "r"(_raw_stv8_959[4]), "r"(_raw_stv8_959[5]), "r"(_raw_stv8_959[6]), "r"(_raw_stv8_959[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(h + (hoff_1 + (long long)c_off_3))[0] = reinterpret_cast<int4*>(dw_24)[0];
                                reinterpret_cast<int4*>(h + (hoff_1 + (long long)c_off_3 + 8ll))[0] = reinterpret_cast<int4*>(dw_24 + (4))[0];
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
