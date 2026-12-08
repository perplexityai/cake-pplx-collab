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
kernel_cake_situ_glu_mlp_det_train_b6cc53017743100a0cf7(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ up, __nv_bfloat16* __restrict__ d_gate, __nv_bfloat16* __restrict__ d_up, __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ dh_out, int rows, int width, int m_tiles, int n_tiles, int group_m, int promo_code, int k_iters, int num_cluster_tiles, int store_dh, long long gate_stride, long long up_stride, long long d_gate_stride, long long d_up_stride, long long h_stride, long long dh_stride, float beta, float lb, float k1, float k2)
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

    // Kernel setup ops
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    // Mbarrier init (26 barriers at smem_raw[0..208))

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
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 208);
    if (warp == 1) {
        int _tmem_hold = smem + 208;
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
                        int _mma_a_lo_0 = (((smem_a_addr) >> 4) & 0x3FFF) + (mma_tma_stage) * 2048;
                        int _mma_b_lo_0 = ((((smem_b_addr) >> 4) & 0x3FFF) | 0x2000000) + (mma_tma_stage) * 2048;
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
                    int _min_0 = ((global_row) < (rows - 1) ? (global_row) : (rows - 1));
                    long long at = (long long)_min_0;
                    long long goff = at * gate_stride + col;
                    long long uoff = at * up_stride + col;
                    alignas(8) unsigned int g1[8];
                    alignas(8) unsigned int u1[8];
                    {
                        uint32_t _uv4_1_0;
                        uint32_t _uv4_1_1;
                        uint32_t _uv4_1_2;
                        uint32_t _uv4_1_3;
                        asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_uv4_1_0), "=r"(_uv4_1_1), "=r"(_uv4_1_2), "=r"(_uv4_1_3) : "l"((const void*)(gate + (goff + 0ll) + (0))));
                        g0[0 + 0] = _uv4_1_0;
                        g0[0 + 1] = _uv4_1_1;
                        g0[0 + 2] = _uv4_1_2;
                        g0[0 + 3] = _uv4_1_3;
                    }
                    {
                        uint32_t _uv4_2_0;
                        uint32_t _uv4_2_1;
                        uint32_t _uv4_2_2;
                        uint32_t _uv4_2_3;
                        asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_uv4_2_0), "=r"(_uv4_2_1), "=r"(_uv4_2_2), "=r"(_uv4_2_3) : "l"((const void*)(gate + (goff + 8ll) + (0))));
                        g0[4 + 0] = _uv4_2_0;
                        g0[4 + 1] = _uv4_2_1;
                        g0[4 + 2] = _uv4_2_2;
                        g0[4 + 3] = _uv4_2_3;
                    }
                    {
                        uint32_t _uv4_3_0;
                        uint32_t _uv4_3_1;
                        uint32_t _uv4_3_2;
                        uint32_t _uv4_3_3;
                        asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_uv4_3_0), "=r"(_uv4_3_1), "=r"(_uv4_3_2), "=r"(_uv4_3_3) : "l"((const void*)(up + (uoff + 0ll) + (0))));
                        u0[0 + 0] = _uv4_3_0;
                        u0[0 + 1] = _uv4_3_1;
                        u0[0 + 2] = _uv4_3_2;
                        u0[0 + 3] = _uv4_3_3;
                    }
                    {
                        uint32_t _uv4_4_0;
                        uint32_t _uv4_4_1;
                        uint32_t _uv4_4_2;
                        uint32_t _uv4_4_3;
                        asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_uv4_4_0), "=r"(_uv4_4_1), "=r"(_uv4_4_2), "=r"(_uv4_4_3) : "l"((const void*)(up + (uoff + 8ll) + (0))));
                        u0[4 + 0] = _uv4_4_0;
                        u0[4 + 1] = _uv4_4_1;
                        u0[4 + 2] = _uv4_4_2;
                        u0[4 + 3] = _uv4_4_3;
                    }
                    mbarrier_wait(mainloop_done_addr + (epi_stage) * 8, _phase_mainloop_done);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll 1
                    for (int k = 0; k < 8; k++) {
                        alignas(8) float acc[16];
                        tmem_ld_x16(&acc[0], lane_addr + k * 16);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        alignas(8) unsigned int dw[8];
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
                            dw[_lp] = *(uint32_t*)&_bf2;
                        }
                        if (k < 7) {
                            {
                                uint32_t _uv4_5_0;
                                uint32_t _uv4_5_1;
                                uint32_t _uv4_5_2;
                                uint32_t _uv4_5_3;
                                asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_uv4_5_0), "=r"(_uv4_5_1), "=r"(_uv4_5_2), "=r"(_uv4_5_3) : "l"((const void*)(gate + (goff + (long long)((k + 1) * 16)) + (0))));
                                g1[0 + 0] = _uv4_5_0;
                                g1[0 + 1] = _uv4_5_1;
                                g1[0 + 2] = _uv4_5_2;
                                g1[0 + 3] = _uv4_5_3;
                            }
                            {
                                uint32_t _uv4_6_0;
                                uint32_t _uv4_6_1;
                                uint32_t _uv4_6_2;
                                uint32_t _uv4_6_3;
                                asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_uv4_6_0), "=r"(_uv4_6_1), "=r"(_uv4_6_2), "=r"(_uv4_6_3) : "l"((const void*)(gate + (goff + (long long)((k + 1) * 16 + 8)) + (0))));
                                g1[4 + 0] = _uv4_6_0;
                                g1[4 + 1] = _uv4_6_1;
                                g1[4 + 2] = _uv4_6_2;
                                g1[4 + 3] = _uv4_6_3;
                            }
                            {
                                uint32_t _uv4_7_0;
                                uint32_t _uv4_7_1;
                                uint32_t _uv4_7_2;
                                uint32_t _uv4_7_3;
                                asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_uv4_7_0), "=r"(_uv4_7_1), "=r"(_uv4_7_2), "=r"(_uv4_7_3) : "l"((const void*)(up + (uoff + (long long)((k + 1) * 16)) + (0))));
                                u1[0 + 0] = _uv4_7_0;
                                u1[0 + 1] = _uv4_7_1;
                                u1[0 + 2] = _uv4_7_2;
                                u1[0 + 3] = _uv4_7_3;
                            }
                            {
                                uint32_t _uv4_8_0;
                                uint32_t _uv4_8_1;
                                uint32_t _uv4_8_2;
                                uint32_t _uv4_8_3;
                                asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_uv4_8_0), "=r"(_uv4_8_1), "=r"(_uv4_8_2), "=r"(_uv4_8_3) : "l"((const void*)(up + (uoff + (long long)((k + 1) * 16 + 8)) + (0))));
                                u1[4 + 0] = _uv4_8_0;
                                u1[4 + 1] = _uv4_8_1;
                                u1[4 + 2] = _uv4_8_2;
                                u1[4 + 3] = _uv4_8_3;
                            }
                        }
                        if (global_row < rows) {
                            if (store_dh != 0) {
                                long long dhoff = row * dh_stride + col;
                                int mis_dh = (int)((unsigned long long)(dh_out + dhoff) & 31ull);
                                if (mis_dh == 0) {
                                    {
                                        const unsigned* _raw_stv8_9 = reinterpret_cast<const unsigned*>(dw);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(dh_out + (dhoff + (long long)(k * 16)))), "r"(_raw_stv8_9[0]), "r"(_raw_stv8_9[1]), "r"(_raw_stv8_9[2]), "r"(_raw_stv8_9[3]), "r"(_raw_stv8_9[4]), "r"(_raw_stv8_9[5]), "r"(_raw_stv8_9[6]), "r"(_raw_stv8_9[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(dh_out + (dhoff + (long long)(k * 16)))[0] = reinterpret_cast<int4*>(dw)[0];
                                    reinterpret_cast<int4*>(dh_out + (dhoff + (long long)(k * 16) + 8ll))[0] = reinterpret_cast<int4*>(dw + (4))[0];
                                }
                            }
                        }
                        float2 x_0 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[0]));
                        float2 v_0 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[0]));
                        float2 d_0 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[0]));
                        unsigned int sign_0 = (g0[0] ^ u0[0]) & 2147516416u;
                        float _abs_10;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_10) : "f"(x_0.x));
                        float _abs_11;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_11) : "f"(x_0.y));
                        float2 ax = make_float2(_abs_10, _abs_11);
                        float _abs_12;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_12) : "f"(v_0.x));
                        float _abs_13;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_13) : "f"(v_0.y));
                        float2 av = make_float2(_abs_12, _abs_13);
                        float2 _f32x2_mul_b_14 = make_float2(k1, k1);
                        float2 te;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te) : "l"(*(const unsigned long long*)&ax), "l"(*(const unsigned long long*)&_f32x2_mul_b_14));
                        float2 _f32x2_mul_b_15 = make_float2(k2, k2);
                        float2 tw;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw) : "l"(*(const unsigned long long*)&av), "l"(*(const unsigned long long*)&_f32x2_mul_b_15));
                        float _exp2_16 = approx_exp2(te.x);
                        float _exp2_17 = approx_exp2(te.y);
                        float2 e = make_float2(_exp2_16, _exp2_17);
                        float _exp2_18 = approx_exp2(tw.x);
                        float _exp2_19 = approx_exp2(tw.y);
                        float2 w = make_float2(_exp2_18, _exp2_19);
                        float2 p_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_1) : "l"(*(const unsigned long long*)&e), "l"(*(const unsigned long long*)&e));
                        float2 d1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e);
                        float2 d2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_1);
                        float2 dw_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w);
                        float2 ng = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e);
                        float2 nu = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w);
                        float _abs_20;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_20) : "f"(x_0.x));
                        float _abs_21;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_21) : "f"(x_0.y));
                        float2 ax_0 = make_float2(_abs_20, _abs_21);
                        float _abs_22;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_22) : "f"(v_0.x));
                        float _abs_23;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_23) : "f"(v_0.y));
                        float2 av_0 = make_float2(_abs_22, _abs_23);
                        float2 d12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12) : "l"(*(const unsigned long long*)&d1), "l"(*(const unsigned long long*)&d2));
                        float both = approx_rcp(mul_f32x2_noftz(d12, dw_0).x * mul_f32x2_noftz(d12, dw_0).y);
                        float2 _f32x2_mul_a_24 = make_float2(mul_f32x2_noftz(d12, dw_0).y, mul_f32x2_noftz(d12, dw_0).x);
                        float2 _f32x2_mul_b_25 = make_float2(both, both);
                        float2 r_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_25));
                        float2 r_1 = r_0;
                        float2 _f32x2_mul_b_26 = mul_f32x2_noftz(r_1, r_1);
                        float2 m1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1) : "l"(*(const unsigned long long*)&d_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_26));
                        float2 _f32x2_mul_b_27 = fma_f32x2_rn_noftz(ax_0, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near) : "l"(*(const unsigned long long*)&ax_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_27));
                        float2 far = fma_f32x2_rn_noftz(e, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng = make_float2(max_noftz(near.x, far.x), max_noftz(near.y, far.y));
                        float2 _f32x2_mul_b_28 = fma_f32x2_rn_noftz(av_0, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_0) : "l"(*(const unsigned long long*)&av_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_28));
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
                        float2 _f32x2_mul_a_29 = mul_f32x2_noftz(mul_f32x2_noftz(m1, lnu), mul_f32x2_noftz(dw_0, inner));
                        float2 dg;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg) : "l"(*(const unsigned long long*)&_f32x2_mul_a_29), "l"(*(const unsigned long long*)&post));
                        float2 _f32x2_mul_a_30 = mul_f32x2_noftz(mul_f32x2_noftz(m1, bng), mul_f32x2_noftz(mul_f32x2_noftz(w, make_float2(4.0f, 4.0f)), d12));
                        float2 du;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du) : "l"(*(const unsigned long long*)&_f32x2_mul_a_30), "l"(*(const unsigned long long*)&post));
                        float _rcp_31 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1, d1, d1), dw_0).x);
                        float _rcp_32 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1, d1, d1), dw_0).y);
                        float2 r_1_1 = make_float2(_rcp_31, _rcp_32);
                        float2 rh = r_1_1;
                        float2 near_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_1) : "l"(*(const unsigned long long*)&ax_0), "l"(*(const unsigned long long*)&d1));
                        float2 far_1 = fma_f32x2_rn_noftz(e, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_33;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_33) : "f"(near_1.x), "f"(far_1.x));
                        float _min_34;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_34) : "f"(near_1.y), "f"(far_1.y));
                        float2 hb = make_float2(_min_33, _min_34);
                        float2 near_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_2) : "l"(*(const unsigned long long*)&av_0), "l"(*(const unsigned long long*)&dw_0));
                        float2 far_2 = fma_f32x2_rn_noftz(w, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_35;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_35) : "f"(near_2.x), "f"(far_2.x));
                        float _min_36;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_36) : "f"(near_2.y), "f"(far_2.y));
                        float2 hl = make_float2(_min_35, _min_36);
                        float2 _f32x2_mul_a_37 = mul_f32x2_noftz(mul_f32x2_noftz(hb, hl), rh);
                        float2 habs;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs) : "l"(*(const unsigned long long*)&_f32x2_mul_a_37), "l"(*(const unsigned long long*)&post));
                        g0[0] = __as_u32(__float22bfloat162_rn(dg));
                        u0[0] = __as_u32(__float22bfloat162_rn(du));
                        dw[0] = __as_u32(__float22bfloat162_rn(habs)) | sign_0;
                        float2 x_1 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[1]));
                        float2 v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[1]));
                        float2 d_1 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[1]));
                        unsigned int sign_1 = (g0[1] ^ u0[1]) & 2147516416u;
                        float _abs_38;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_38) : "f"(x_1.x));
                        float _abs_39;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_39) : "f"(x_1.y));
                        float2 ax_1 = make_float2(_abs_38, _abs_39);
                        float _abs_40;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_40) : "f"(v_1.x));
                        float _abs_41;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_41) : "f"(v_1.y));
                        float2 av_1 = make_float2(_abs_40, _abs_41);
                        float2 _f32x2_mul_b_42 = make_float2(k1, k1);
                        float2 te_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_0) : "l"(*(const unsigned long long*)&ax_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_42));
                        float2 _f32x2_mul_b_43 = make_float2(k2, k2);
                        float2 tw_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_0) : "l"(*(const unsigned long long*)&av_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_43));
                        float _exp2_44 = approx_exp2(te_0.x);
                        float _exp2_45 = approx_exp2(te_0.y);
                        float2 e_0 = make_float2(_exp2_44, _exp2_45);
                        float _exp2_46 = approx_exp2(tw_0.x);
                        float _exp2_47 = approx_exp2(tw_0.y);
                        float2 w_0 = make_float2(_exp2_46, _exp2_47);
                        float2 p_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_0) : "l"(*(const unsigned long long*)&e_0), "l"(*(const unsigned long long*)&e_0));
                        float2 d1_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_0);
                        float2 d2_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_0);
                        float2 dw_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_0);
                        float2 ng_0 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_0);
                        float2 nu_0 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_0);
                        float _abs_48;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_48) : "f"(x_1.x));
                        float _abs_49;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_49) : "f"(x_1.y));
                        float2 ax_2 = make_float2(_abs_48, _abs_49);
                        float _abs_50;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_50) : "f"(v_1.x));
                        float _abs_51;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_51) : "f"(v_1.y));
                        float2 av_2 = make_float2(_abs_50, _abs_51);
                        float2 d12_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_0) : "l"(*(const unsigned long long*)&d1_0), "l"(*(const unsigned long long*)&d2_0));
                        float both_0 = approx_rcp(mul_f32x2_noftz(d12_0, dw_1).x * mul_f32x2_noftz(d12_0, dw_1).y);
                        float2 _f32x2_mul_a_52 = make_float2(mul_f32x2_noftz(d12_0, dw_1).y, mul_f32x2_noftz(d12_0, dw_1).x);
                        float2 _f32x2_mul_b_53 = make_float2(both_0, both_0);
                        float2 r_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_52), "l"(*(const unsigned long long*)&_f32x2_mul_b_53));
                        float2 r_2 = r_3;
                        float2 _f32x2_mul_b_54 = mul_f32x2_noftz(r_2, r_2);
                        float2 m1_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_0) : "l"(*(const unsigned long long*)&d_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_54));
                        float2 _f32x2_mul_b_55 = fma_f32x2_rn_noftz(ax_2, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_3) : "l"(*(const unsigned long long*)&ax_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_55));
                        float2 far_3 = fma_f32x2_rn_noftz(e_0, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_0 = make_float2(max_noftz(near_3.x, far_3.x), max_noftz(near_3.y, far_3.y));
                        float2 _f32x2_mul_b_56 = fma_f32x2_rn_noftz(av_2, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_4) : "l"(*(const unsigned long long*)&av_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_56));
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
                        float2 _f32x2_mul_a_57 = mul_f32x2_noftz(mul_f32x2_noftz(m1_0, lnu_0), mul_f32x2_noftz(dw_1, inner_0));
                        float2 dg_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_57), "l"(*(const unsigned long long*)&post_0));
                        float2 _f32x2_mul_a_58 = mul_f32x2_noftz(mul_f32x2_noftz(m1_0, bng_0), mul_f32x2_noftz(mul_f32x2_noftz(w_0, make_float2(4.0f, 4.0f)), d12_0));
                        float2 du_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_58), "l"(*(const unsigned long long*)&post_0));
                        float _rcp_59 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_0, d1_0, d1_0), dw_1).x);
                        float _rcp_60 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_0, d1_0, d1_0), dw_1).y);
                        float2 r_4 = make_float2(_rcp_59, _rcp_60);
                        float2 rh_0 = r_4;
                        float2 near_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_5) : "l"(*(const unsigned long long*)&ax_2), "l"(*(const unsigned long long*)&d1_0));
                        float2 far_5 = fma_f32x2_rn_noftz(e_0, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_61;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_61) : "f"(near_5.x), "f"(far_5.x));
                        float _min_62;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_62) : "f"(near_5.y), "f"(far_5.y));
                        float2 hb_0 = make_float2(_min_61, _min_62);
                        float2 near_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_6) : "l"(*(const unsigned long long*)&av_2), "l"(*(const unsigned long long*)&dw_1));
                        float2 far_6 = fma_f32x2_rn_noftz(w_0, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_63;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_63) : "f"(near_6.x), "f"(far_6.x));
                        float _min_64;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_64) : "f"(near_6.y), "f"(far_6.y));
                        float2 hl_0 = make_float2(_min_63, _min_64);
                        float2 _f32x2_mul_a_65 = mul_f32x2_noftz(mul_f32x2_noftz(hb_0, hl_0), rh_0);
                        float2 habs_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_65), "l"(*(const unsigned long long*)&post_0));
                        g0[1] = __as_u32(__float22bfloat162_rn(dg_0));
                        u0[1] = __as_u32(__float22bfloat162_rn(du_0));
                        dw[1] = __as_u32(__float22bfloat162_rn(habs_0)) | sign_1;
                        float2 x_2 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[2]));
                        float2 v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[2]));
                        float2 d_2 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[2]));
                        unsigned int sign_2 = (g0[2] ^ u0[2]) & 2147516416u;
                        float _abs_66;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_66) : "f"(x_2.x));
                        float _abs_67;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_67) : "f"(x_2.y));
                        float2 ax_3 = make_float2(_abs_66, _abs_67);
                        float _abs_68;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_68) : "f"(v_2.x));
                        float _abs_69;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_69) : "f"(v_2.y));
                        float2 av_3 = make_float2(_abs_68, _abs_69);
                        float2 _f32x2_mul_b_70 = make_float2(k1, k1);
                        float2 te_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_1) : "l"(*(const unsigned long long*)&ax_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_70));
                        float2 _f32x2_mul_b_71 = make_float2(k2, k2);
                        float2 tw_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_1) : "l"(*(const unsigned long long*)&av_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_71));
                        float _exp2_72 = approx_exp2(te_1.x);
                        float _exp2_73 = approx_exp2(te_1.y);
                        float2 e_1 = make_float2(_exp2_72, _exp2_73);
                        float _exp2_74 = approx_exp2(tw_1.x);
                        float _exp2_75 = approx_exp2(tw_1.y);
                        float2 w_1 = make_float2(_exp2_74, _exp2_75);
                        float2 p_1_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_1_1) : "l"(*(const unsigned long long*)&e_1), "l"(*(const unsigned long long*)&e_1));
                        float2 d1_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_1);
                        float2 d2_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_1_1);
                        float2 dw_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_1);
                        float2 ng_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_1);
                        float2 nu_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_1);
                        float _abs_76;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_76) : "f"(x_2.x));
                        float _abs_77;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_77) : "f"(x_2.y));
                        float2 ax_4 = make_float2(_abs_76, _abs_77);
                        float _abs_78;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_78) : "f"(v_2.x));
                        float _abs_79;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_79) : "f"(v_2.y));
                        float2 av_4 = make_float2(_abs_78, _abs_79);
                        float2 d12_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_1) : "l"(*(const unsigned long long*)&d1_1), "l"(*(const unsigned long long*)&d2_1));
                        float both_1 = approx_rcp(mul_f32x2_noftz(d12_1, dw_2).x * mul_f32x2_noftz(d12_1, dw_2).y);
                        float2 _f32x2_mul_a_80 = make_float2(mul_f32x2_noftz(d12_1, dw_2).y, mul_f32x2_noftz(d12_1, dw_2).x);
                        float2 _f32x2_mul_b_81 = make_float2(both_1, both_1);
                        float2 r_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_80), "l"(*(const unsigned long long*)&_f32x2_mul_b_81));
                        float2 r_5 = r_6;
                        float2 _f32x2_mul_b_82 = mul_f32x2_noftz(r_5, r_5);
                        float2 m1_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_1) : "l"(*(const unsigned long long*)&d_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_82));
                        float2 _f32x2_mul_b_83 = fma_f32x2_rn_noftz(ax_4, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_7) : "l"(*(const unsigned long long*)&ax_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_83));
                        float2 far_7 = fma_f32x2_rn_noftz(e_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_1 = make_float2(max_noftz(near_7.x, far_7.x), max_noftz(near_7.y, far_7.y));
                        float2 _f32x2_mul_b_84 = fma_f32x2_rn_noftz(av_4, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_8) : "l"(*(const unsigned long long*)&av_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_84));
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
                        float2 _f32x2_mul_a_85 = mul_f32x2_noftz(mul_f32x2_noftz(m1_1, lnu_1), mul_f32x2_noftz(dw_2, inner_1));
                        float2 dg_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_85), "l"(*(const unsigned long long*)&post_1));
                        float2 _f32x2_mul_a_86 = mul_f32x2_noftz(mul_f32x2_noftz(m1_1, bng_1), mul_f32x2_noftz(mul_f32x2_noftz(w_1, make_float2(4.0f, 4.0f)), d12_1));
                        float2 du_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_86), "l"(*(const unsigned long long*)&post_1));
                        float _rcp_87 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1_1, d1_1, d1_1), dw_2).x);
                        float _rcp_88 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1_1, d1_1, d1_1), dw_2).y);
                        float2 r_7 = make_float2(_rcp_87, _rcp_88);
                        float2 rh_1 = r_7;
                        float2 near_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_9) : "l"(*(const unsigned long long*)&ax_4), "l"(*(const unsigned long long*)&d1_1));
                        float2 far_9 = fma_f32x2_rn_noftz(e_1, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_89;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_89) : "f"(near_9.x), "f"(far_9.x));
                        float _min_90;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_90) : "f"(near_9.y), "f"(far_9.y));
                        float2 hb_1 = make_float2(_min_89, _min_90);
                        float2 near_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_10) : "l"(*(const unsigned long long*)&av_4), "l"(*(const unsigned long long*)&dw_2));
                        float2 far_10 = fma_f32x2_rn_noftz(w_1, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_91;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_91) : "f"(near_10.x), "f"(far_10.x));
                        float _min_92;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_92) : "f"(near_10.y), "f"(far_10.y));
                        float2 hl_1 = make_float2(_min_91, _min_92);
                        float2 _f32x2_mul_a_93 = mul_f32x2_noftz(mul_f32x2_noftz(hb_1, hl_1), rh_1);
                        float2 habs_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_93), "l"(*(const unsigned long long*)&post_1));
                        g0[2] = __as_u32(__float22bfloat162_rn(dg_1));
                        u0[2] = __as_u32(__float22bfloat162_rn(du_1));
                        dw[2] = __as_u32(__float22bfloat162_rn(habs_1)) | sign_2;
                        float2 x_3 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[3]));
                        float2 v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[3]));
                        float2 d_3 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[3]));
                        unsigned int sign_3 = (g0[3] ^ u0[3]) & 2147516416u;
                        float _abs_94;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_94) : "f"(x_3.x));
                        float _abs_95;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_95) : "f"(x_3.y));
                        float2 ax_5 = make_float2(_abs_94, _abs_95);
                        float _abs_96;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_96) : "f"(v_3.x));
                        float _abs_97;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_97) : "f"(v_3.y));
                        float2 av_5 = make_float2(_abs_96, _abs_97);
                        float2 _f32x2_mul_b_98 = make_float2(k1, k1);
                        float2 te_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_2) : "l"(*(const unsigned long long*)&ax_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_98));
                        float2 _f32x2_mul_b_99 = make_float2(k2, k2);
                        float2 tw_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_2) : "l"(*(const unsigned long long*)&av_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_99));
                        float _exp2_100 = approx_exp2(te_2.x);
                        float _exp2_101 = approx_exp2(te_2.y);
                        float2 e_2 = make_float2(_exp2_100, _exp2_101);
                        float _exp2_102 = approx_exp2(tw_2.x);
                        float _exp2_103 = approx_exp2(tw_2.y);
                        float2 w_2 = make_float2(_exp2_102, _exp2_103);
                        float2 p_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_2) : "l"(*(const unsigned long long*)&e_2), "l"(*(const unsigned long long*)&e_2));
                        float2 d1_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_2);
                        float2 d2_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_2);
                        float2 dw_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_2);
                        float2 ng_2 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_2);
                        float2 nu_2 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_2);
                        float _abs_104;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_104) : "f"(x_3.x));
                        float _abs_105;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_105) : "f"(x_3.y));
                        float2 ax_6 = make_float2(_abs_104, _abs_105);
                        float _abs_106;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_106) : "f"(v_3.x));
                        float _abs_107;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_107) : "f"(v_3.y));
                        float2 av_6 = make_float2(_abs_106, _abs_107);
                        float2 d12_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_2) : "l"(*(const unsigned long long*)&d1_2), "l"(*(const unsigned long long*)&d2_2));
                        float both_2 = approx_rcp(mul_f32x2_noftz(d12_2, dw_3).x * mul_f32x2_noftz(d12_2, dw_3).y);
                        float2 _f32x2_mul_a_108 = make_float2(mul_f32x2_noftz(d12_2, dw_3).y, mul_f32x2_noftz(d12_2, dw_3).x);
                        float2 _f32x2_mul_b_109 = make_float2(both_2, both_2);
                        float2 r_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_108), "l"(*(const unsigned long long*)&_f32x2_mul_b_109));
                        float2 r_8 = r_9;
                        float2 _f32x2_mul_b_110 = mul_f32x2_noftz(r_8, r_8);
                        float2 m1_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_2) : "l"(*(const unsigned long long*)&d_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_110));
                        float2 _f32x2_mul_b_111 = fma_f32x2_rn_noftz(ax_6, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_11) : "l"(*(const unsigned long long*)&ax_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_111));
                        float2 far_11 = fma_f32x2_rn_noftz(e_2, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_2 = make_float2(max_noftz(near_11.x, far_11.x), max_noftz(near_11.y, far_11.y));
                        float2 _f32x2_mul_b_112 = fma_f32x2_rn_noftz(av_6, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_12) : "l"(*(const unsigned long long*)&av_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_112));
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
                        float2 _f32x2_mul_a_113 = mul_f32x2_noftz(mul_f32x2_noftz(m1_2, lnu_2), mul_f32x2_noftz(dw_3, inner_2));
                        float2 dg_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_113), "l"(*(const unsigned long long*)&post_2));
                        float2 _f32x2_mul_a_114 = mul_f32x2_noftz(mul_f32x2_noftz(m1_2, bng_2), mul_f32x2_noftz(mul_f32x2_noftz(w_2, make_float2(4.0f, 4.0f)), d12_2));
                        float2 du_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_114), "l"(*(const unsigned long long*)&post_2));
                        float _rcp_115 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_2, d1_2, d1_2), dw_3).x);
                        float _rcp_116 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_2, d1_2, d1_2), dw_3).y);
                        float2 r_10 = make_float2(_rcp_115, _rcp_116);
                        float2 rh_2 = r_10;
                        float2 near_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_13) : "l"(*(const unsigned long long*)&ax_6), "l"(*(const unsigned long long*)&d1_2));
                        float2 far_13 = fma_f32x2_rn_noftz(e_2, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_117;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_117) : "f"(near_13.x), "f"(far_13.x));
                        float _min_118;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_118) : "f"(near_13.y), "f"(far_13.y));
                        float2 hb_2 = make_float2(_min_117, _min_118);
                        float2 near_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_14) : "l"(*(const unsigned long long*)&av_6), "l"(*(const unsigned long long*)&dw_3));
                        float2 far_14 = fma_f32x2_rn_noftz(w_2, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_119;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_119) : "f"(near_14.x), "f"(far_14.x));
                        float _min_120;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_120) : "f"(near_14.y), "f"(far_14.y));
                        float2 hl_2 = make_float2(_min_119, _min_120);
                        float2 _f32x2_mul_a_121 = mul_f32x2_noftz(mul_f32x2_noftz(hb_2, hl_2), rh_2);
                        float2 habs_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_121), "l"(*(const unsigned long long*)&post_2));
                        g0[3] = __as_u32(__float22bfloat162_rn(dg_2));
                        u0[3] = __as_u32(__float22bfloat162_rn(du_2));
                        dw[3] = __as_u32(__float22bfloat162_rn(habs_2)) | sign_3;
                        float2 x_4 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[4]));
                        float2 v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[4]));
                        float2 d_4 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[4]));
                        unsigned int sign_4 = (g0[4] ^ u0[4]) & 2147516416u;
                        float _abs_122;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_122) : "f"(x_4.x));
                        float _abs_123;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_123) : "f"(x_4.y));
                        float2 ax_7 = make_float2(_abs_122, _abs_123);
                        float _abs_124;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_124) : "f"(v_4.x));
                        float _abs_125;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_125) : "f"(v_4.y));
                        float2 av_7 = make_float2(_abs_124, _abs_125);
                        float2 _f32x2_mul_b_126 = make_float2(k1, k1);
                        float2 te_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_3) : "l"(*(const unsigned long long*)&ax_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_126));
                        float2 _f32x2_mul_b_127 = make_float2(k2, k2);
                        float2 tw_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_3) : "l"(*(const unsigned long long*)&av_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_127));
                        float _exp2_128 = approx_exp2(te_3.x);
                        float _exp2_129 = approx_exp2(te_3.y);
                        float2 e_3 = make_float2(_exp2_128, _exp2_129);
                        float _exp2_130 = approx_exp2(tw_3.x);
                        float _exp2_131 = approx_exp2(tw_3.y);
                        float2 w_3 = make_float2(_exp2_130, _exp2_131);
                        float2 p_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_3) : "l"(*(const unsigned long long*)&e_3), "l"(*(const unsigned long long*)&e_3));
                        float2 d1_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_3);
                        float2 d2_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_3);
                        float2 dw_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_3);
                        float2 ng_3 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_3);
                        float2 nu_3 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_3);
                        float _abs_132;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_132) : "f"(x_4.x));
                        float _abs_133;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_133) : "f"(x_4.y));
                        float2 ax_8 = make_float2(_abs_132, _abs_133);
                        float _abs_134;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_134) : "f"(v_4.x));
                        float _abs_135;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_135) : "f"(v_4.y));
                        float2 av_8 = make_float2(_abs_134, _abs_135);
                        float2 d12_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_3) : "l"(*(const unsigned long long*)&d1_3), "l"(*(const unsigned long long*)&d2_3));
                        float both_3 = approx_rcp(mul_f32x2_noftz(d12_3, dw_4).x * mul_f32x2_noftz(d12_3, dw_4).y);
                        float2 _f32x2_mul_a_136 = make_float2(mul_f32x2_noftz(d12_3, dw_4).y, mul_f32x2_noftz(d12_3, dw_4).x);
                        float2 _f32x2_mul_b_137 = make_float2(both_3, both_3);
                        float2 r_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_136), "l"(*(const unsigned long long*)&_f32x2_mul_b_137));
                        float2 r_11 = r_12;
                        float2 _f32x2_mul_b_138 = mul_f32x2_noftz(r_11, r_11);
                        float2 m1_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_3) : "l"(*(const unsigned long long*)&d_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_138));
                        float2 _f32x2_mul_b_139 = fma_f32x2_rn_noftz(ax_8, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_15) : "l"(*(const unsigned long long*)&ax_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_139));
                        float2 far_15 = fma_f32x2_rn_noftz(e_3, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_3 = make_float2(max_noftz(near_15.x, far_15.x), max_noftz(near_15.y, far_15.y));
                        float2 _f32x2_mul_b_140 = fma_f32x2_rn_noftz(av_8, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_16) : "l"(*(const unsigned long long*)&av_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_140));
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
                        float2 _f32x2_mul_a_141 = mul_f32x2_noftz(mul_f32x2_noftz(m1_3, lnu_3), mul_f32x2_noftz(dw_4, inner_3));
                        float2 dg_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_141), "l"(*(const unsigned long long*)&post_3));
                        float2 _f32x2_mul_a_142 = mul_f32x2_noftz(mul_f32x2_noftz(m1_3, bng_3), mul_f32x2_noftz(mul_f32x2_noftz(w_3, make_float2(4.0f, 4.0f)), d12_3));
                        float2 du_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_142), "l"(*(const unsigned long long*)&post_3));
                        float _rcp_143 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_3, d1_3, d1_3), dw_4).x);
                        float _rcp_144 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_3, d1_3, d1_3), dw_4).y);
                        float2 r_13 = make_float2(_rcp_143, _rcp_144);
                        float2 rh_3 = r_13;
                        float2 near_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_17) : "l"(*(const unsigned long long*)&ax_8), "l"(*(const unsigned long long*)&d1_3));
                        float2 far_17 = fma_f32x2_rn_noftz(e_3, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_145;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_145) : "f"(near_17.x), "f"(far_17.x));
                        float _min_146;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_146) : "f"(near_17.y), "f"(far_17.y));
                        float2 hb_3 = make_float2(_min_145, _min_146);
                        float2 near_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_18) : "l"(*(const unsigned long long*)&av_8), "l"(*(const unsigned long long*)&dw_4));
                        float2 far_18 = fma_f32x2_rn_noftz(w_3, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_147;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_147) : "f"(near_18.x), "f"(far_18.x));
                        float _min_148;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_148) : "f"(near_18.y), "f"(far_18.y));
                        float2 hl_3 = make_float2(_min_147, _min_148);
                        float2 _f32x2_mul_a_149 = mul_f32x2_noftz(mul_f32x2_noftz(hb_3, hl_3), rh_3);
                        float2 habs_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_149), "l"(*(const unsigned long long*)&post_3));
                        g0[4] = __as_u32(__float22bfloat162_rn(dg_3));
                        u0[4] = __as_u32(__float22bfloat162_rn(du_3));
                        dw[4] = __as_u32(__float22bfloat162_rn(habs_3)) | sign_4;
                        float2 x_5 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[5]));
                        float2 v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[5]));
                        float2 d_5 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[5]));
                        unsigned int sign_5 = (g0[5] ^ u0[5]) & 2147516416u;
                        float _abs_150;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_150) : "f"(x_5.x));
                        float _abs_151;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_151) : "f"(x_5.y));
                        float2 ax_9 = make_float2(_abs_150, _abs_151);
                        float _abs_152;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_152) : "f"(v_5.x));
                        float _abs_153;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_153) : "f"(v_5.y));
                        float2 av_9 = make_float2(_abs_152, _abs_153);
                        float2 _f32x2_mul_b_154 = make_float2(k1, k1);
                        float2 te_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_4) : "l"(*(const unsigned long long*)&ax_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_154));
                        float2 _f32x2_mul_b_155 = make_float2(k2, k2);
                        float2 tw_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_4) : "l"(*(const unsigned long long*)&av_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_155));
                        float _exp2_156 = approx_exp2(te_4.x);
                        float _exp2_157 = approx_exp2(te_4.y);
                        float2 e_4 = make_float2(_exp2_156, _exp2_157);
                        float _exp2_158 = approx_exp2(tw_4.x);
                        float _exp2_159 = approx_exp2(tw_4.y);
                        float2 w_4 = make_float2(_exp2_158, _exp2_159);
                        float2 p_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_4) : "l"(*(const unsigned long long*)&e_4), "l"(*(const unsigned long long*)&e_4));
                        float2 d1_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_4);
                        float2 d2_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_4);
                        float2 dw_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_4);
                        float2 ng_4 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_4);
                        float2 nu_4 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_4);
                        float _abs_160;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_160) : "f"(x_5.x));
                        float _abs_161;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_161) : "f"(x_5.y));
                        float2 ax_10 = make_float2(_abs_160, _abs_161);
                        float _abs_162;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_162) : "f"(v_5.x));
                        float _abs_163;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_163) : "f"(v_5.y));
                        float2 av_10 = make_float2(_abs_162, _abs_163);
                        float2 d12_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_4) : "l"(*(const unsigned long long*)&d1_4), "l"(*(const unsigned long long*)&d2_4));
                        float both_4 = approx_rcp(mul_f32x2_noftz(d12_4, dw_5).x * mul_f32x2_noftz(d12_4, dw_5).y);
                        float2 _f32x2_mul_a_164 = make_float2(mul_f32x2_noftz(d12_4, dw_5).y, mul_f32x2_noftz(d12_4, dw_5).x);
                        float2 _f32x2_mul_b_165 = make_float2(both_4, both_4);
                        float2 r_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_164), "l"(*(const unsigned long long*)&_f32x2_mul_b_165));
                        float2 r_14 = r_15;
                        float2 _f32x2_mul_b_166 = mul_f32x2_noftz(r_14, r_14);
                        float2 m1_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_4) : "l"(*(const unsigned long long*)&d_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_166));
                        float2 _f32x2_mul_b_167 = fma_f32x2_rn_noftz(ax_10, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_19) : "l"(*(const unsigned long long*)&ax_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_167));
                        float2 far_19 = fma_f32x2_rn_noftz(e_4, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_4 = make_float2(max_noftz(near_19.x, far_19.x), max_noftz(near_19.y, far_19.y));
                        float2 _f32x2_mul_b_168 = fma_f32x2_rn_noftz(av_10, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_20) : "l"(*(const unsigned long long*)&av_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_168));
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
                        float2 _f32x2_mul_a_169 = mul_f32x2_noftz(mul_f32x2_noftz(m1_4, lnu_4), mul_f32x2_noftz(dw_5, inner_4));
                        float2 dg_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_169), "l"(*(const unsigned long long*)&post_4));
                        float2 _f32x2_mul_a_170 = mul_f32x2_noftz(mul_f32x2_noftz(m1_4, bng_4), mul_f32x2_noftz(mul_f32x2_noftz(w_4, make_float2(4.0f, 4.0f)), d12_4));
                        float2 du_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_170), "l"(*(const unsigned long long*)&post_4));
                        float _rcp_171 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_4, d1_4, d1_4), dw_5).x);
                        float _rcp_172 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_4, d1_4, d1_4), dw_5).y);
                        float2 r_16 = make_float2(_rcp_171, _rcp_172);
                        float2 rh_4 = r_16;
                        float2 near_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_21) : "l"(*(const unsigned long long*)&ax_10), "l"(*(const unsigned long long*)&d1_4));
                        float2 far_21 = fma_f32x2_rn_noftz(e_4, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_173;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_173) : "f"(near_21.x), "f"(far_21.x));
                        float _min_174;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_174) : "f"(near_21.y), "f"(far_21.y));
                        float2 hb_4 = make_float2(_min_173, _min_174);
                        float2 near_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_22) : "l"(*(const unsigned long long*)&av_10), "l"(*(const unsigned long long*)&dw_5));
                        float2 far_22 = fma_f32x2_rn_noftz(w_4, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_175;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_175) : "f"(near_22.x), "f"(far_22.x));
                        float _min_176;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_176) : "f"(near_22.y), "f"(far_22.y));
                        float2 hl_4 = make_float2(_min_175, _min_176);
                        float2 _f32x2_mul_a_177 = mul_f32x2_noftz(mul_f32x2_noftz(hb_4, hl_4), rh_4);
                        float2 habs_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_177), "l"(*(const unsigned long long*)&post_4));
                        g0[5] = __as_u32(__float22bfloat162_rn(dg_4));
                        u0[5] = __as_u32(__float22bfloat162_rn(du_4));
                        dw[5] = __as_u32(__float22bfloat162_rn(habs_4)) | sign_5;
                        float2 x_6 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[6]));
                        float2 v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[6]));
                        float2 d_6 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[6]));
                        unsigned int sign_6 = (g0[6] ^ u0[6]) & 2147516416u;
                        float _abs_178;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_178) : "f"(x_6.x));
                        float _abs_179;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_179) : "f"(x_6.y));
                        float2 ax_11 = make_float2(_abs_178, _abs_179);
                        float _abs_180;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_180) : "f"(v_6.x));
                        float _abs_181;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_181) : "f"(v_6.y));
                        float2 av_11 = make_float2(_abs_180, _abs_181);
                        float2 _f32x2_mul_b_182 = make_float2(k1, k1);
                        float2 te_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_5) : "l"(*(const unsigned long long*)&ax_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_182));
                        float2 _f32x2_mul_b_183 = make_float2(k2, k2);
                        float2 tw_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_5) : "l"(*(const unsigned long long*)&av_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_183));
                        float _exp2_184 = approx_exp2(te_5.x);
                        float _exp2_185 = approx_exp2(te_5.y);
                        float2 e_5 = make_float2(_exp2_184, _exp2_185);
                        float _exp2_186 = approx_exp2(tw_5.x);
                        float _exp2_187 = approx_exp2(tw_5.y);
                        float2 w_5 = make_float2(_exp2_186, _exp2_187);
                        float2 p_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_5) : "l"(*(const unsigned long long*)&e_5), "l"(*(const unsigned long long*)&e_5));
                        float2 d1_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_5);
                        float2 d2_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_5);
                        float2 dw_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_5);
                        float2 ng_5 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_5);
                        float2 nu_5 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_5);
                        float _abs_188;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_188) : "f"(x_6.x));
                        float _abs_189;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_189) : "f"(x_6.y));
                        float2 ax_12 = make_float2(_abs_188, _abs_189);
                        float _abs_190;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_190) : "f"(v_6.x));
                        float _abs_191;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_191) : "f"(v_6.y));
                        float2 av_12 = make_float2(_abs_190, _abs_191);
                        float2 d12_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_5) : "l"(*(const unsigned long long*)&d1_5), "l"(*(const unsigned long long*)&d2_5));
                        float both_5 = approx_rcp(mul_f32x2_noftz(d12_5, dw_6).x * mul_f32x2_noftz(d12_5, dw_6).y);
                        float2 _f32x2_mul_a_192 = make_float2(mul_f32x2_noftz(d12_5, dw_6).y, mul_f32x2_noftz(d12_5, dw_6).x);
                        float2 _f32x2_mul_b_193 = make_float2(both_5, both_5);
                        float2 r_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_192), "l"(*(const unsigned long long*)&_f32x2_mul_b_193));
                        float2 r_17 = r_18;
                        float2 _f32x2_mul_b_194 = mul_f32x2_noftz(r_17, r_17);
                        float2 m1_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_5) : "l"(*(const unsigned long long*)&d_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_194));
                        float2 _f32x2_mul_b_195 = fma_f32x2_rn_noftz(ax_12, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_23) : "l"(*(const unsigned long long*)&ax_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_195));
                        float2 far_23 = fma_f32x2_rn_noftz(e_5, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_5 = make_float2(max_noftz(near_23.x, far_23.x), max_noftz(near_23.y, far_23.y));
                        float2 _f32x2_mul_b_196 = fma_f32x2_rn_noftz(av_12, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_24) : "l"(*(const unsigned long long*)&av_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_196));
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
                        float2 _f32x2_mul_a_197 = mul_f32x2_noftz(mul_f32x2_noftz(m1_5, lnu_5), mul_f32x2_noftz(dw_6, inner_5));
                        float2 dg_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_197), "l"(*(const unsigned long long*)&post_5));
                        float2 _f32x2_mul_a_198 = mul_f32x2_noftz(mul_f32x2_noftz(m1_5, bng_5), mul_f32x2_noftz(mul_f32x2_noftz(w_5, make_float2(4.0f, 4.0f)), d12_5));
                        float2 du_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_198), "l"(*(const unsigned long long*)&post_5));
                        float _rcp_199 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_5, d1_5, d1_5), dw_6).x);
                        float _rcp_200 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_5, d1_5, d1_5), dw_6).y);
                        float2 r_19 = make_float2(_rcp_199, _rcp_200);
                        float2 rh_5 = r_19;
                        float2 near_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_25) : "l"(*(const unsigned long long*)&ax_12), "l"(*(const unsigned long long*)&d1_5));
                        float2 far_25 = fma_f32x2_rn_noftz(e_5, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_201;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_201) : "f"(near_25.x), "f"(far_25.x));
                        float _min_202;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_202) : "f"(near_25.y), "f"(far_25.y));
                        float2 hb_5 = make_float2(_min_201, _min_202);
                        float2 near_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_26) : "l"(*(const unsigned long long*)&av_12), "l"(*(const unsigned long long*)&dw_6));
                        float2 far_26 = fma_f32x2_rn_noftz(w_5, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_203;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_203) : "f"(near_26.x), "f"(far_26.x));
                        float _min_204;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_204) : "f"(near_26.y), "f"(far_26.y));
                        float2 hl_5 = make_float2(_min_203, _min_204);
                        float2 _f32x2_mul_a_205 = mul_f32x2_noftz(mul_f32x2_noftz(hb_5, hl_5), rh_5);
                        float2 habs_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_205), "l"(*(const unsigned long long*)&post_5));
                        g0[6] = __as_u32(__float22bfloat162_rn(dg_5));
                        u0[6] = __as_u32(__float22bfloat162_rn(du_5));
                        dw[6] = __as_u32(__float22bfloat162_rn(habs_5)) | sign_6;
                        float2 x_7 = cake_bf16x2_to_f32x2(__as_bf16x2(g0[7]));
                        float2 v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(u0[7]));
                        float2 d_7 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[7]));
                        unsigned int sign_7 = (g0[7] ^ u0[7]) & 2147516416u;
                        float _abs_206;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_206) : "f"(x_7.x));
                        float _abs_207;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_207) : "f"(x_7.y));
                        float2 ax_13 = make_float2(_abs_206, _abs_207);
                        float _abs_208;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_208) : "f"(v_7.x));
                        float _abs_209;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_209) : "f"(v_7.y));
                        float2 av_13 = make_float2(_abs_208, _abs_209);
                        float2 _f32x2_mul_b_210 = make_float2(k1, k1);
                        float2 te_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_6) : "l"(*(const unsigned long long*)&ax_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_210));
                        float2 _f32x2_mul_b_211 = make_float2(k2, k2);
                        float2 tw_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_6) : "l"(*(const unsigned long long*)&av_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_211));
                        float _exp2_212 = approx_exp2(te_6.x);
                        float _exp2_213 = approx_exp2(te_6.y);
                        float2 e_6 = make_float2(_exp2_212, _exp2_213);
                        float _exp2_214 = approx_exp2(tw_6.x);
                        float _exp2_215 = approx_exp2(tw_6.y);
                        float2 w_6 = make_float2(_exp2_214, _exp2_215);
                        float2 p_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_6) : "l"(*(const unsigned long long*)&e_6), "l"(*(const unsigned long long*)&e_6));
                        float2 d1_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_6);
                        float2 d2_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_6);
                        float2 dw_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_6);
                        float2 ng_6 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_6);
                        float2 nu_6 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_6);
                        float _abs_216;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_216) : "f"(x_7.x));
                        float _abs_217;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_217) : "f"(x_7.y));
                        float2 ax_14 = make_float2(_abs_216, _abs_217);
                        float _abs_218;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_218) : "f"(v_7.x));
                        float _abs_219;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_219) : "f"(v_7.y));
                        float2 av_14 = make_float2(_abs_218, _abs_219);
                        float2 d12_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_6) : "l"(*(const unsigned long long*)&d1_6), "l"(*(const unsigned long long*)&d2_6));
                        float both_6 = approx_rcp(mul_f32x2_noftz(d12_6, dw_7).x * mul_f32x2_noftz(d12_6, dw_7).y);
                        float2 _f32x2_mul_a_220 = make_float2(mul_f32x2_noftz(d12_6, dw_7).y, mul_f32x2_noftz(d12_6, dw_7).x);
                        float2 _f32x2_mul_b_221 = make_float2(both_6, both_6);
                        float2 r_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_220), "l"(*(const unsigned long long*)&_f32x2_mul_b_221));
                        float2 r_20 = r_21;
                        float2 _f32x2_mul_b_222 = mul_f32x2_noftz(r_20, r_20);
                        float2 m1_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_6) : "l"(*(const unsigned long long*)&d_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_222));
                        float2 _f32x2_mul_b_223 = fma_f32x2_rn_noftz(ax_14, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_27) : "l"(*(const unsigned long long*)&ax_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_223));
                        float2 far_27 = fma_f32x2_rn_noftz(e_6, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_6 = make_float2(max_noftz(near_27.x, far_27.x), max_noftz(near_27.y, far_27.y));
                        float2 _f32x2_mul_b_224 = fma_f32x2_rn_noftz(av_14, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_28;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_28) : "l"(*(const unsigned long long*)&av_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_224));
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
                        float2 _f32x2_mul_a_225 = mul_f32x2_noftz(mul_f32x2_noftz(m1_6, lnu_6), mul_f32x2_noftz(dw_7, inner_6));
                        float2 dg_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_225), "l"(*(const unsigned long long*)&post_6));
                        float2 _f32x2_mul_a_226 = mul_f32x2_noftz(mul_f32x2_noftz(m1_6, bng_6), mul_f32x2_noftz(mul_f32x2_noftz(w_6, make_float2(4.0f, 4.0f)), d12_6));
                        float2 du_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_226), "l"(*(const unsigned long long*)&post_6));
                        float _rcp_227 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_6, d1_6, d1_6), dw_7).x);
                        float _rcp_228 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_6, d1_6, d1_6), dw_7).y);
                        float2 r_22 = make_float2(_rcp_227, _rcp_228);
                        float2 rh_6 = r_22;
                        float2 near_29;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_29) : "l"(*(const unsigned long long*)&ax_14), "l"(*(const unsigned long long*)&d1_6));
                        float2 far_29 = fma_f32x2_rn_noftz(e_6, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_229;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_229) : "f"(near_29.x), "f"(far_29.x));
                        float _min_230;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_230) : "f"(near_29.y), "f"(far_29.y));
                        float2 hb_6 = make_float2(_min_229, _min_230);
                        float2 near_30;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_30) : "l"(*(const unsigned long long*)&av_14), "l"(*(const unsigned long long*)&dw_7));
                        float2 far_30 = fma_f32x2_rn_noftz(w_6, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_231;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_231) : "f"(near_30.x), "f"(far_30.x));
                        float _min_232;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_232) : "f"(near_30.y), "f"(far_30.y));
                        float2 hl_6 = make_float2(_min_231, _min_232);
                        float2 _f32x2_mul_a_233 = mul_f32x2_noftz(mul_f32x2_noftz(hb_6, hl_6), rh_6);
                        float2 habs_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_233), "l"(*(const unsigned long long*)&post_6));
                        g0[7] = __as_u32(__float22bfloat162_rn(dg_6));
                        u0[7] = __as_u32(__float22bfloat162_rn(du_6));
                        dw[7] = __as_u32(__float22bfloat162_rn(habs_6)) | sign_7;
                        if (global_row < rows) {
                            if (mis_dg == 0) {
                                {
                                    const unsigned* _raw_stv8_234 = reinterpret_cast<const unsigned*>(g0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff + (long long)(k * 16)))), "r"(_raw_stv8_234[0]), "r"(_raw_stv8_234[1]), "r"(_raw_stv8_234[2]), "r"(_raw_stv8_234[3]), "r"(_raw_stv8_234[4]), "r"(_raw_stv8_234[5]), "r"(_raw_stv8_234[6]), "r"(_raw_stv8_234[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)(k * 16)))[0] = reinterpret_cast<int4*>(g0)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff + (long long)(k * 16) + 8ll))[0] = reinterpret_cast<int4*>(g0 + (4))[0];
                            }
                            if (mis_du == 0) {
                                {
                                    const unsigned* _raw_stv8_235 = reinterpret_cast<const unsigned*>(u0);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff + (long long)(k * 16)))), "r"(_raw_stv8_235[0]), "r"(_raw_stv8_235[1]), "r"(_raw_stv8_235[2]), "r"(_raw_stv8_235[3]), "r"(_raw_stv8_235[4]), "r"(_raw_stv8_235[5]), "r"(_raw_stv8_235[6]), "r"(_raw_stv8_235[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)(k * 16)))[0] = reinterpret_cast<int4*>(u0)[0];
                                reinterpret_cast<int4*>(d_up + (duoff + (long long)(k * 16) + 8ll))[0] = reinterpret_cast<int4*>(u0 + (4))[0];
                            }
                            if (mis_h == 0) {
                                {
                                    const unsigned* _raw_stv8_236 = reinterpret_cast<const unsigned*>(dw);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(h + (hoff + (long long)(k * 16)))), "r"(_raw_stv8_236[0]), "r"(_raw_stv8_236[1]), "r"(_raw_stv8_236[2]), "r"(_raw_stv8_236[3]), "r"(_raw_stv8_236[4]), "r"(_raw_stv8_236[5]), "r"(_raw_stv8_236[6]), "r"(_raw_stv8_236[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(h + (hoff + (long long)(k * 16)))[0] = reinterpret_cast<int4*>(dw)[0];
                                reinterpret_cast<int4*>(h + (hoff + (long long)(k * 16) + 8ll))[0] = reinterpret_cast<int4*>(dw + (4))[0];
                            }
                        }
                        if (k < 7) {
                            g0[0] = g1[0];
                            u0[0] = u1[0];
                            g0[1] = g1[1];
                            u0[1] = u1[1];
                            g0[2] = g1[2];
                            u0[2] = u1[2];
                            g0[3] = g1[3];
                            u0[3] = u1[3];
                            g0[4] = g1[4];
                            u0[4] = u1[4];
                            g0[5] = g1[5];
                            u0[5] = u1[5];
                            g0[6] = g1[6];
                            u0[6] = u1[6];
                            g0[7] = g1[7];
                            u0[7] = u1[7];
                        }
                    }
                    if (elect_sync()) {
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((epilogue_done_addr + (epi_stage) * 8) & 0xFEFFFFFF) : "memory");
                    }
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
                    int _min_237 = ((global_row_1) < (rows - 1) ? (global_row_1) : (rows - 1));
                    long long at_1 = (long long)_min_237;
                    long long goff_1 = at_1 * gate_stride + col_1;
                    long long uoff_1 = at_1 * up_stride + col_1;
                    alignas(8) unsigned int g1_1[8];
                    alignas(8) unsigned int u1_1[8];
                    {
                        uint32_t _uv4_238_0;
                        uint32_t _uv4_238_1;
                        uint32_t _uv4_238_2;
                        uint32_t _uv4_238_3;
                        asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_uv4_238_0), "=r"(_uv4_238_1), "=r"(_uv4_238_2), "=r"(_uv4_238_3) : "l"((const void*)(gate + (goff_1 + 0ll) + (0))));
                        g0_1[0 + 0] = _uv4_238_0;
                        g0_1[0 + 1] = _uv4_238_1;
                        g0_1[0 + 2] = _uv4_238_2;
                        g0_1[0 + 3] = _uv4_238_3;
                    }
                    {
                        uint32_t _uv4_239_0;
                        uint32_t _uv4_239_1;
                        uint32_t _uv4_239_2;
                        uint32_t _uv4_239_3;
                        asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_uv4_239_0), "=r"(_uv4_239_1), "=r"(_uv4_239_2), "=r"(_uv4_239_3) : "l"((const void*)(gate + (goff_1 + 8ll) + (0))));
                        g0_1[4 + 0] = _uv4_239_0;
                        g0_1[4 + 1] = _uv4_239_1;
                        g0_1[4 + 2] = _uv4_239_2;
                        g0_1[4 + 3] = _uv4_239_3;
                    }
                    {
                        uint32_t _uv4_240_0;
                        uint32_t _uv4_240_1;
                        uint32_t _uv4_240_2;
                        uint32_t _uv4_240_3;
                        asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_uv4_240_0), "=r"(_uv4_240_1), "=r"(_uv4_240_2), "=r"(_uv4_240_3) : "l"((const void*)(up + (uoff_1 + 0ll) + (0))));
                        u0_1[0 + 0] = _uv4_240_0;
                        u0_1[0 + 1] = _uv4_240_1;
                        u0_1[0 + 2] = _uv4_240_2;
                        u0_1[0 + 3] = _uv4_240_3;
                    }
                    {
                        uint32_t _uv4_241_0;
                        uint32_t _uv4_241_1;
                        uint32_t _uv4_241_2;
                        uint32_t _uv4_241_3;
                        asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_uv4_241_0), "=r"(_uv4_241_1), "=r"(_uv4_241_2), "=r"(_uv4_241_3) : "l"((const void*)(up + (uoff_1 + 8ll) + (0))));
                        u0_1[4 + 0] = _uv4_241_0;
                        u0_1[4 + 1] = _uv4_241_1;
                        u0_1[4 + 2] = _uv4_241_2;
                        u0_1[4 + 3] = _uv4_241_3;
                    }
                    mbarrier_wait(mainloop_done_addr + (epi_stage) * 8, _phase_mainloop_done);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll 1
                    for (int k_1 = 0; k_1 < 8; k_1++) {
                        alignas(8) float acc_1[16];
                        tmem_ld_x16(&acc_1[0], lane_addr_1 + k_1 * 16);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        alignas(8) unsigned int dw_8[8];
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_1[_lp*2 + 0], acc_1[_lp*2+1 + 0]));
                            dw_8[_lp] = *(uint32_t*)&_bf2;
                        }
                        if (k_1 < 7) {
                            {
                                uint32_t _uv4_242_0;
                                uint32_t _uv4_242_1;
                                uint32_t _uv4_242_2;
                                uint32_t _uv4_242_3;
                                asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_uv4_242_0), "=r"(_uv4_242_1), "=r"(_uv4_242_2), "=r"(_uv4_242_3) : "l"((const void*)(gate + (goff_1 + (long long)((k_1 + 1) * 16)) + (0))));
                                g1_1[0 + 0] = _uv4_242_0;
                                g1_1[0 + 1] = _uv4_242_1;
                                g1_1[0 + 2] = _uv4_242_2;
                                g1_1[0 + 3] = _uv4_242_3;
                            }
                            {
                                uint32_t _uv4_243_0;
                                uint32_t _uv4_243_1;
                                uint32_t _uv4_243_2;
                                uint32_t _uv4_243_3;
                                asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_uv4_243_0), "=r"(_uv4_243_1), "=r"(_uv4_243_2), "=r"(_uv4_243_3) : "l"((const void*)(gate + (goff_1 + (long long)((k_1 + 1) * 16 + 8)) + (0))));
                                g1_1[4 + 0] = _uv4_243_0;
                                g1_1[4 + 1] = _uv4_243_1;
                                g1_1[4 + 2] = _uv4_243_2;
                                g1_1[4 + 3] = _uv4_243_3;
                            }
                            {
                                uint32_t _uv4_244_0;
                                uint32_t _uv4_244_1;
                                uint32_t _uv4_244_2;
                                uint32_t _uv4_244_3;
                                asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_uv4_244_0), "=r"(_uv4_244_1), "=r"(_uv4_244_2), "=r"(_uv4_244_3) : "l"((const void*)(up + (uoff_1 + (long long)((k_1 + 1) * 16)) + (0))));
                                u1_1[0 + 0] = _uv4_244_0;
                                u1_1[0 + 1] = _uv4_244_1;
                                u1_1[0 + 2] = _uv4_244_2;
                                u1_1[0 + 3] = _uv4_244_3;
                            }
                            {
                                uint32_t _uv4_245_0;
                                uint32_t _uv4_245_1;
                                uint32_t _uv4_245_2;
                                uint32_t _uv4_245_3;
                                asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_uv4_245_0), "=r"(_uv4_245_1), "=r"(_uv4_245_2), "=r"(_uv4_245_3) : "l"((const void*)(up + (uoff_1 + (long long)((k_1 + 1) * 16 + 8)) + (0))));
                                u1_1[4 + 0] = _uv4_245_0;
                                u1_1[4 + 1] = _uv4_245_1;
                                u1_1[4 + 2] = _uv4_245_2;
                                u1_1[4 + 3] = _uv4_245_3;
                            }
                        }
                        if (global_row_1 < rows) {
                            if (store_dh != 0) {
                                long long dhoff_1 = row_1 * dh_stride + col_1;
                                int mis_dh_1 = (int)((unsigned long long)(dh_out + dhoff_1) & 31ull);
                                if (mis_dh_1 == 0) {
                                    {
                                        const unsigned* _raw_stv8_246 = reinterpret_cast<const unsigned*>(dw_8);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(dh_out + (dhoff_1 + (long long)(k_1 * 16)))), "r"(_raw_stv8_246[0]), "r"(_raw_stv8_246[1]), "r"(_raw_stv8_246[2]), "r"(_raw_stv8_246[3]), "r"(_raw_stv8_246[4]), "r"(_raw_stv8_246[5]), "r"(_raw_stv8_246[6]), "r"(_raw_stv8_246[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(dh_out + (dhoff_1 + (long long)(k_1 * 16)))[0] = reinterpret_cast<int4*>(dw_8)[0];
                                    reinterpret_cast<int4*>(dh_out + (dhoff_1 + (long long)(k_1 * 16) + 8ll))[0] = reinterpret_cast<int4*>(dw_8 + (4))[0];
                                }
                            }
                        }
                        float2 x_8 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[0]));
                        float2 v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[0]));
                        float2 d_8 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[0]));
                        unsigned int sign_8 = (g0_1[0] ^ u0_1[0]) & 2147516416u;
                        float _abs_247;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_247) : "f"(x_8.x));
                        float _abs_248;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_248) : "f"(x_8.y));
                        float2 ax_15 = make_float2(_abs_247, _abs_248);
                        float _abs_249;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_249) : "f"(v_8.x));
                        float _abs_250;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_250) : "f"(v_8.y));
                        float2 av_15 = make_float2(_abs_249, _abs_250);
                        float2 _f32x2_mul_b_251 = make_float2(k1, k1);
                        float2 te_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_7) : "l"(*(const unsigned long long*)&ax_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_251));
                        float2 _f32x2_mul_b_252 = make_float2(k2, k2);
                        float2 tw_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_7) : "l"(*(const unsigned long long*)&av_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_252));
                        float _exp2_253 = approx_exp2(te_7.x);
                        float _exp2_254 = approx_exp2(te_7.y);
                        float2 e_7 = make_float2(_exp2_253, _exp2_254);
                        float _exp2_255 = approx_exp2(tw_7.x);
                        float _exp2_256 = approx_exp2(tw_7.y);
                        float2 w_7 = make_float2(_exp2_255, _exp2_256);
                        float2 _f32x2_mul_b_257 = make_float2(-1.442695f, -1.442695f);
                        float2 tp;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp) : "l"(*(const unsigned long long*)&ax_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_257));
                        float _exp2_258 = approx_exp2_noftz(tp.x);
                        float _exp2_259 = approx_exp2_noftz(tp.y);
                        float2 p_7 = make_float2(_exp2_258, _exp2_259);
                        float2 d1_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_7);
                        float2 d2_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_7);
                        float2 dw_8_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_7);
                        float2 ng_7 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_7);
                        float2 nu_7 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_7);
                        float _abs_260;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_260) : "f"(x_8.x));
                        float _abs_261;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_261) : "f"(x_8.y));
                        float2 ax_15_1 = make_float2(_abs_260, _abs_261);
                        float _abs_262;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_262) : "f"(v_8.x));
                        float _abs_263;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_263) : "f"(v_8.y));
                        float2 av_15_1 = make_float2(_abs_262, _abs_263);
                        float2 d12_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_7) : "l"(*(const unsigned long long*)&d1_7), "l"(*(const unsigned long long*)&d2_7));
                        float both_7 = approx_rcp(mul_f32x2_noftz(d12_7, dw_8_1).x * mul_f32x2_noftz(d12_7, dw_8_1).y);
                        float2 _f32x2_mul_a_264 = make_float2(mul_f32x2_noftz(d12_7, dw_8_1).y, mul_f32x2_noftz(d12_7, dw_8_1).x);
                        float2 _f32x2_mul_b_265 = make_float2(both_7, both_7);
                        float2 r_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_264), "l"(*(const unsigned long long*)&_f32x2_mul_b_265));
                        float2 r_24 = r_23;
                        float2 _f32x2_mul_b_266 = mul_f32x2_noftz(r_24, r_24);
                        float2 m1_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_7) : "l"(*(const unsigned long long*)&d_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_266));
                        float2 _f32x2_mul_b_267 = fma_f32x2_rn_noftz(ax_15_1, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_31;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_31) : "l"(*(const unsigned long long*)&ax_15_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_267));
                        float2 far_31 = fma_f32x2_rn_noftz(e_7, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_7 = make_float2(max_noftz(near_31.x, far_31.x), max_noftz(near_31.y, far_31.y));
                        float2 _f32x2_mul_b_268 = fma_f32x2_rn_noftz(av_15_1, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_31_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_31_1) : "l"(*(const unsigned long long*)&av_15_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_268));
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
                        float2 _f32x2_mul_a_269 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7, lnu_7), mul_f32x2_noftz(dw_8_1, inner_7));
                        float2 dg_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_269), "l"(*(const unsigned long long*)&post_7));
                        float2 _f32x2_mul_a_270 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7, bng_7), mul_f32x2_noftz(mul_f32x2_noftz(w_7, make_float2(4.0f, 4.0f)), d12_7));
                        float2 du_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_270), "l"(*(const unsigned long long*)&post_7));
                        float _rcp_271 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7, d1_7, d1_7), dw_8_1).x);
                        float _rcp_272 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7, d1_7, d1_7), dw_8_1).y);
                        float2 r_24_1 = make_float2(_rcp_271, _rcp_272);
                        float2 rh_7 = r_24_1;
                        float2 near_32;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_32) : "l"(*(const unsigned long long*)&ax_15_1), "l"(*(const unsigned long long*)&d1_7));
                        float2 far_32 = fma_f32x2_rn_noftz(e_7, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_273;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_273) : "f"(near_32.x), "f"(far_32.x));
                        float _min_274;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_274) : "f"(near_32.y), "f"(far_32.y));
                        float2 hb_7 = make_float2(_min_273, _min_274);
                        float2 near_33;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_33) : "l"(*(const unsigned long long*)&av_15_1), "l"(*(const unsigned long long*)&dw_8_1));
                        float2 far_33 = fma_f32x2_rn_noftz(w_7, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_275;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_275) : "f"(near_33.x), "f"(far_33.x));
                        float _min_276;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_276) : "f"(near_33.y), "f"(far_33.y));
                        float2 hl_7 = make_float2(_min_275, _min_276);
                        float2 _f32x2_mul_a_277 = mul_f32x2_noftz(mul_f32x2_noftz(hb_7, hl_7), rh_7);
                        float2 habs_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_277), "l"(*(const unsigned long long*)&post_7));
                        g0_1[0] = __as_u32(__float22bfloat162_rn(dg_7));
                        u0_1[0] = __as_u32(__float22bfloat162_rn(du_7));
                        dw_8[0] = __as_u32(__float22bfloat162_rn(habs_7)) | sign_8;
                        float2 x_9 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[1]));
                        float2 v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[1]));
                        float2 d_9 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[1]));
                        unsigned int sign_9 = (g0_1[1] ^ u0_1[1]) & 2147516416u;
                        float _abs_278;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_278) : "f"(x_9.x));
                        float _abs_279;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_279) : "f"(x_9.y));
                        float2 ax_16 = make_float2(_abs_278, _abs_279);
                        float _abs_280;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_280) : "f"(v_9.x));
                        float _abs_281;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_281) : "f"(v_9.y));
                        float2 av_16 = make_float2(_abs_280, _abs_281);
                        float2 _f32x2_mul_b_282 = make_float2(k1, k1);
                        float2 te_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_7_1) : "l"(*(const unsigned long long*)&ax_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_282));
                        float2 _f32x2_mul_b_283 = make_float2(k2, k2);
                        float2 tw_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_7_1) : "l"(*(const unsigned long long*)&av_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_283));
                        float _exp2_284 = approx_exp2(te_7_1.x);
                        float _exp2_285 = approx_exp2(te_7_1.y);
                        float2 e_7_1 = make_float2(_exp2_284, _exp2_285);
                        float _exp2_286 = approx_exp2(tw_7_1.x);
                        float _exp2_287 = approx_exp2(tw_7_1.y);
                        float2 w_7_1 = make_float2(_exp2_286, _exp2_287);
                        float2 _f32x2_mul_b_288 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_0) : "l"(*(const unsigned long long*)&ax_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_288));
                        float _exp2_289 = approx_exp2_noftz(tp_0.x);
                        float _exp2_290 = approx_exp2_noftz(tp_0.y);
                        float2 p_7_1 = make_float2(_exp2_289, _exp2_290);
                        float2 d1_7_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_7_1);
                        float2 d2_7_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_7_1);
                        float2 dw_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_7_1);
                        float2 ng_7_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_7_1);
                        float2 nu_7_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_7_1);
                        float _abs_291;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_291) : "f"(x_9.x));
                        float _abs_292;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_292) : "f"(x_9.y));
                        float2 ax_17 = make_float2(_abs_291, _abs_292);
                        float _abs_293;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_293) : "f"(v_9.x));
                        float _abs_294;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_294) : "f"(v_9.y));
                        float2 av_17 = make_float2(_abs_293, _abs_294);
                        float2 d12_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_7_1) : "l"(*(const unsigned long long*)&d1_7_1), "l"(*(const unsigned long long*)&d2_7_1));
                        float both_7_1 = approx_rcp(mul_f32x2_noftz(d12_7_1, dw_9).x * mul_f32x2_noftz(d12_7_1, dw_9).y);
                        float2 _f32x2_mul_a_295 = make_float2(mul_f32x2_noftz(d12_7_1, dw_9).y, mul_f32x2_noftz(d12_7_1, dw_9).x);
                        float2 _f32x2_mul_b_296 = make_float2(both_7_1, both_7_1);
                        float2 r_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_26) : "l"(*(const unsigned long long*)&_f32x2_mul_a_295), "l"(*(const unsigned long long*)&_f32x2_mul_b_296));
                        float2 r_25 = r_26;
                        float2 _f32x2_mul_b_297 = mul_f32x2_noftz(r_25, r_25);
                        float2 m1_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_7_1) : "l"(*(const unsigned long long*)&d_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_297));
                        float2 _f32x2_mul_b_298 = fma_f32x2_rn_noftz(ax_17, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_34;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_34) : "l"(*(const unsigned long long*)&ax_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_298));
                        float2 far_34 = fma_f32x2_rn_noftz(e_7_1, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_7_1 = make_float2(max_noftz(near_34.x, far_34.x), max_noftz(near_34.y, far_34.y));
                        float2 _f32x2_mul_b_299 = fma_f32x2_rn_noftz(av_17, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_35;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_35) : "l"(*(const unsigned long long*)&av_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_299));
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
                        float2 _f32x2_mul_a_300 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7_1, lnu_7_1), mul_f32x2_noftz(dw_9, inner_7_1));
                        float2 dg_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_300), "l"(*(const unsigned long long*)&post_7_1));
                        float2 _f32x2_mul_a_301 = mul_f32x2_noftz(mul_f32x2_noftz(m1_7_1, bng_7_1), mul_f32x2_noftz(mul_f32x2_noftz(w_7_1, make_float2(4.0f, 4.0f)), d12_7_1));
                        float2 du_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_301), "l"(*(const unsigned long long*)&post_7_1));
                        float _rcp_302 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7_1, d1_7_1, d1_7_1), dw_9).x);
                        float _rcp_303 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7_1, d1_7_1, d1_7_1), dw_9).y);
                        float2 r_27 = make_float2(_rcp_302, _rcp_303);
                        float2 rh_7_1 = r_27;
                        float2 near_36;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_36) : "l"(*(const unsigned long long*)&ax_17), "l"(*(const unsigned long long*)&d1_7_1));
                        float2 far_36 = fma_f32x2_rn_noftz(e_7_1, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_304;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_304) : "f"(near_36.x), "f"(far_36.x));
                        float _min_305;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_305) : "f"(near_36.y), "f"(far_36.y));
                        float2 hb_7_1 = make_float2(_min_304, _min_305);
                        float2 near_37;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_37) : "l"(*(const unsigned long long*)&av_17), "l"(*(const unsigned long long*)&dw_9));
                        float2 far_37 = fma_f32x2_rn_noftz(w_7_1, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_306;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_306) : "f"(near_37.x), "f"(far_37.x));
                        float _min_307;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_307) : "f"(near_37.y), "f"(far_37.y));
                        float2 hl_7_1 = make_float2(_min_306, _min_307);
                        float2 _f32x2_mul_a_308 = mul_f32x2_noftz(mul_f32x2_noftz(hb_7_1, hl_7_1), rh_7_1);
                        float2 habs_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_308), "l"(*(const unsigned long long*)&post_7_1));
                        g0_1[1] = __as_u32(__float22bfloat162_rn(dg_7_1));
                        u0_1[1] = __as_u32(__float22bfloat162_rn(du_7_1));
                        dw_8[1] = __as_u32(__float22bfloat162_rn(habs_7_1)) | sign_9;
                        float2 x_10 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[2]));
                        float2 v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[2]));
                        float2 d_10 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[2]));
                        unsigned int sign_10 = (g0_1[2] ^ u0_1[2]) & 2147516416u;
                        float _abs_309;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_309) : "f"(x_10.x));
                        float _abs_310;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_310) : "f"(x_10.y));
                        float2 ax_18 = make_float2(_abs_309, _abs_310);
                        float _abs_311;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_311) : "f"(v_10.x));
                        float _abs_312;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_312) : "f"(v_10.y));
                        float2 av_18 = make_float2(_abs_311, _abs_312);
                        float2 _f32x2_mul_b_313 = make_float2(k1, k1);
                        float2 te_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_8) : "l"(*(const unsigned long long*)&ax_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_313));
                        float2 _f32x2_mul_b_314 = make_float2(k2, k2);
                        float2 tw_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_8) : "l"(*(const unsigned long long*)&av_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_314));
                        float _exp2_315 = approx_exp2(te_8.x);
                        float _exp2_316 = approx_exp2(te_8.y);
                        float2 e_8 = make_float2(_exp2_315, _exp2_316);
                        float _exp2_317 = approx_exp2(tw_8.x);
                        float _exp2_318 = approx_exp2(tw_8.y);
                        float2 w_8 = make_float2(_exp2_317, _exp2_318);
                        float2 _f32x2_mul_b_319 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_1) : "l"(*(const unsigned long long*)&ax_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_319));
                        float _exp2_320 = approx_exp2_noftz(tp_1.x);
                        float _exp2_321 = approx_exp2_noftz(tp_1.y);
                        float2 p_8 = make_float2(_exp2_320, _exp2_321);
                        float2 d1_8 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_8);
                        float2 d2_8 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_8);
                        float2 dw_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_8);
                        float2 ng_8 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_8);
                        float2 nu_8 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_8);
                        float _abs_322;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_322) : "f"(x_10.x));
                        float _abs_323;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_323) : "f"(x_10.y));
                        float2 ax_19 = make_float2(_abs_322, _abs_323);
                        float _abs_324;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_324) : "f"(v_10.x));
                        float _abs_325;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_325) : "f"(v_10.y));
                        float2 av_19 = make_float2(_abs_324, _abs_325);
                        float2 d12_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_8) : "l"(*(const unsigned long long*)&d1_8), "l"(*(const unsigned long long*)&d2_8));
                        float both_8 = approx_rcp(mul_f32x2_noftz(d12_8, dw_10).x * mul_f32x2_noftz(d12_8, dw_10).y);
                        float2 _f32x2_mul_a_326 = make_float2(mul_f32x2_noftz(d12_8, dw_10).y, mul_f32x2_noftz(d12_8, dw_10).x);
                        float2 _f32x2_mul_b_327 = make_float2(both_8, both_8);
                        float2 r_29;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_29) : "l"(*(const unsigned long long*)&_f32x2_mul_a_326), "l"(*(const unsigned long long*)&_f32x2_mul_b_327));
                        float2 r_28 = r_29;
                        float2 _f32x2_mul_b_328 = mul_f32x2_noftz(r_28, r_28);
                        float2 m1_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_8) : "l"(*(const unsigned long long*)&d_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_328));
                        float2 _f32x2_mul_b_329 = fma_f32x2_rn_noftz(ax_19, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_38;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_38) : "l"(*(const unsigned long long*)&ax_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_329));
                        float2 far_38 = fma_f32x2_rn_noftz(e_8, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_8 = make_float2(max_noftz(near_38.x, far_38.x), max_noftz(near_38.y, far_38.y));
                        float2 _f32x2_mul_b_330 = fma_f32x2_rn_noftz(av_19, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_39;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_39) : "l"(*(const unsigned long long*)&av_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_330));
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
                        float2 _f32x2_mul_a_331 = mul_f32x2_noftz(mul_f32x2_noftz(m1_8, lnu_8), mul_f32x2_noftz(dw_10, inner_8));
                        float2 dg_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_331), "l"(*(const unsigned long long*)&post_8));
                        float2 _f32x2_mul_a_332 = mul_f32x2_noftz(mul_f32x2_noftz(m1_8, bng_8), mul_f32x2_noftz(mul_f32x2_noftz(w_8, make_float2(4.0f, 4.0f)), d12_8));
                        float2 du_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_332), "l"(*(const unsigned long long*)&post_8));
                        float _rcp_333 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_8, d1_8, d1_8), dw_10).x);
                        float _rcp_334 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_8, d1_8, d1_8), dw_10).y);
                        float2 r_30 = make_float2(_rcp_333, _rcp_334);
                        float2 rh_8 = r_30;
                        float2 near_40;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_40) : "l"(*(const unsigned long long*)&ax_19), "l"(*(const unsigned long long*)&d1_8));
                        float2 far_40 = fma_f32x2_rn_noftz(e_8, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_335;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_335) : "f"(near_40.x), "f"(far_40.x));
                        float _min_336;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_336) : "f"(near_40.y), "f"(far_40.y));
                        float2 hb_8 = make_float2(_min_335, _min_336);
                        float2 near_41;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_41) : "l"(*(const unsigned long long*)&av_19), "l"(*(const unsigned long long*)&dw_10));
                        float2 far_41 = fma_f32x2_rn_noftz(w_8, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_337;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_337) : "f"(near_41.x), "f"(far_41.x));
                        float _min_338;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_338) : "f"(near_41.y), "f"(far_41.y));
                        float2 hl_8 = make_float2(_min_337, _min_338);
                        float2 _f32x2_mul_a_339 = mul_f32x2_noftz(mul_f32x2_noftz(hb_8, hl_8), rh_8);
                        float2 habs_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_339), "l"(*(const unsigned long long*)&post_8));
                        g0_1[2] = __as_u32(__float22bfloat162_rn(dg_8));
                        u0_1[2] = __as_u32(__float22bfloat162_rn(du_8));
                        dw_8[2] = __as_u32(__float22bfloat162_rn(habs_8)) | sign_10;
                        float2 x_11 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[3]));
                        float2 v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[3]));
                        float2 d_11 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[3]));
                        unsigned int sign_11 = (g0_1[3] ^ u0_1[3]) & 2147516416u;
                        float _abs_340;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_340) : "f"(x_11.x));
                        float _abs_341;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_341) : "f"(x_11.y));
                        float2 ax_20 = make_float2(_abs_340, _abs_341);
                        float _abs_342;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_342) : "f"(v_11.x));
                        float _abs_343;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_343) : "f"(v_11.y));
                        float2 av_20 = make_float2(_abs_342, _abs_343);
                        float2 _f32x2_mul_b_344 = make_float2(k1, k1);
                        float2 te_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_9) : "l"(*(const unsigned long long*)&ax_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_344));
                        float2 _f32x2_mul_b_345 = make_float2(k2, k2);
                        float2 tw_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_9) : "l"(*(const unsigned long long*)&av_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_345));
                        float _exp2_346 = approx_exp2(te_9.x);
                        float _exp2_347 = approx_exp2(te_9.y);
                        float2 e_9 = make_float2(_exp2_346, _exp2_347);
                        float _exp2_348 = approx_exp2(tw_9.x);
                        float _exp2_349 = approx_exp2(tw_9.y);
                        float2 w_9 = make_float2(_exp2_348, _exp2_349);
                        float2 _f32x2_mul_b_350 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_2) : "l"(*(const unsigned long long*)&ax_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_350));
                        float _exp2_351 = approx_exp2_noftz(tp_2.x);
                        float _exp2_352 = approx_exp2_noftz(tp_2.y);
                        float2 p_9 = make_float2(_exp2_351, _exp2_352);
                        float2 d1_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_9);
                        float2 d2_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_9);
                        float2 dw_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_9);
                        float2 ng_9 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_9);
                        float2 nu_9 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_9);
                        float _abs_353;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_353) : "f"(x_11.x));
                        float _abs_354;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_354) : "f"(x_11.y));
                        float2 ax_21 = make_float2(_abs_353, _abs_354);
                        float _abs_355;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_355) : "f"(v_11.x));
                        float _abs_356;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_356) : "f"(v_11.y));
                        float2 av_21 = make_float2(_abs_355, _abs_356);
                        float2 d12_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_9) : "l"(*(const unsigned long long*)&d1_9), "l"(*(const unsigned long long*)&d2_9));
                        float both_9 = approx_rcp(mul_f32x2_noftz(d12_9, dw_11).x * mul_f32x2_noftz(d12_9, dw_11).y);
                        float2 _f32x2_mul_a_357 = make_float2(mul_f32x2_noftz(d12_9, dw_11).y, mul_f32x2_noftz(d12_9, dw_11).x);
                        float2 _f32x2_mul_b_358 = make_float2(both_9, both_9);
                        float2 r_32;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_32) : "l"(*(const unsigned long long*)&_f32x2_mul_a_357), "l"(*(const unsigned long long*)&_f32x2_mul_b_358));
                        float2 r_31 = r_32;
                        float2 _f32x2_mul_b_359 = mul_f32x2_noftz(r_31, r_31);
                        float2 m1_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_9) : "l"(*(const unsigned long long*)&d_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_359));
                        float2 _f32x2_mul_b_360 = fma_f32x2_rn_noftz(ax_21, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_42;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_42) : "l"(*(const unsigned long long*)&ax_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_360));
                        float2 far_42 = fma_f32x2_rn_noftz(e_9, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_9 = make_float2(max_noftz(near_42.x, far_42.x), max_noftz(near_42.y, far_42.y));
                        float2 _f32x2_mul_b_361 = fma_f32x2_rn_noftz(av_21, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_43;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_43) : "l"(*(const unsigned long long*)&av_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_361));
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
                        float2 _f32x2_mul_a_362 = mul_f32x2_noftz(mul_f32x2_noftz(m1_9, lnu_9), mul_f32x2_noftz(dw_11, inner_9));
                        float2 dg_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_362), "l"(*(const unsigned long long*)&post_9));
                        float2 _f32x2_mul_a_363 = mul_f32x2_noftz(mul_f32x2_noftz(m1_9, bng_9), mul_f32x2_noftz(mul_f32x2_noftz(w_9, make_float2(4.0f, 4.0f)), d12_9));
                        float2 du_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_363), "l"(*(const unsigned long long*)&post_9));
                        float _rcp_364 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_9, d1_9, d1_9), dw_11).x);
                        float _rcp_365 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_9, d1_9, d1_9), dw_11).y);
                        float2 r_33 = make_float2(_rcp_364, _rcp_365);
                        float2 rh_9 = r_33;
                        float2 near_44;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_44) : "l"(*(const unsigned long long*)&ax_21), "l"(*(const unsigned long long*)&d1_9));
                        float2 far_44 = fma_f32x2_rn_noftz(e_9, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_366;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_366) : "f"(near_44.x), "f"(far_44.x));
                        float _min_367;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_367) : "f"(near_44.y), "f"(far_44.y));
                        float2 hb_9 = make_float2(_min_366, _min_367);
                        float2 near_45;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_45) : "l"(*(const unsigned long long*)&av_21), "l"(*(const unsigned long long*)&dw_11));
                        float2 far_45 = fma_f32x2_rn_noftz(w_9, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_368;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_368) : "f"(near_45.x), "f"(far_45.x));
                        float _min_369;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_369) : "f"(near_45.y), "f"(far_45.y));
                        float2 hl_9 = make_float2(_min_368, _min_369);
                        float2 _f32x2_mul_a_370 = mul_f32x2_noftz(mul_f32x2_noftz(hb_9, hl_9), rh_9);
                        float2 habs_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_370), "l"(*(const unsigned long long*)&post_9));
                        g0_1[3] = __as_u32(__float22bfloat162_rn(dg_9));
                        u0_1[3] = __as_u32(__float22bfloat162_rn(du_9));
                        dw_8[3] = __as_u32(__float22bfloat162_rn(habs_9)) | sign_11;
                        float2 x_12 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[4]));
                        float2 v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[4]));
                        float2 d_12 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[4]));
                        unsigned int sign_12 = (g0_1[4] ^ u0_1[4]) & 2147516416u;
                        float _abs_371;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_371) : "f"(x_12.x));
                        float _abs_372;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_372) : "f"(x_12.y));
                        float2 ax_22 = make_float2(_abs_371, _abs_372);
                        float _abs_373;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_373) : "f"(v_12.x));
                        float _abs_374;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_374) : "f"(v_12.y));
                        float2 av_22 = make_float2(_abs_373, _abs_374);
                        float2 _f32x2_mul_b_375 = make_float2(k1, k1);
                        float2 te_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_10) : "l"(*(const unsigned long long*)&ax_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_375));
                        float2 _f32x2_mul_b_376 = make_float2(k2, k2);
                        float2 tw_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_10) : "l"(*(const unsigned long long*)&av_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_376));
                        float _exp2_377 = approx_exp2(te_10.x);
                        float _exp2_378 = approx_exp2(te_10.y);
                        float2 e_10 = make_float2(_exp2_377, _exp2_378);
                        float _exp2_379 = approx_exp2(tw_10.x);
                        float _exp2_380 = approx_exp2(tw_10.y);
                        float2 w_10 = make_float2(_exp2_379, _exp2_380);
                        float2 _f32x2_mul_b_381 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_3) : "l"(*(const unsigned long long*)&ax_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_381));
                        float _exp2_382 = approx_exp2_noftz(tp_3.x);
                        float _exp2_383 = approx_exp2_noftz(tp_3.y);
                        float2 p_10 = make_float2(_exp2_382, _exp2_383);
                        float2 d1_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_10);
                        float2 d2_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_10);
                        float2 dw_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_10);
                        float2 ng_10 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_10);
                        float2 nu_10 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_10);
                        float _abs_384;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_384) : "f"(x_12.x));
                        float _abs_385;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_385) : "f"(x_12.y));
                        float2 ax_23 = make_float2(_abs_384, _abs_385);
                        float _abs_386;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_386) : "f"(v_12.x));
                        float _abs_387;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_387) : "f"(v_12.y));
                        float2 av_23 = make_float2(_abs_386, _abs_387);
                        float2 d12_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_10) : "l"(*(const unsigned long long*)&d1_10), "l"(*(const unsigned long long*)&d2_10));
                        float both_10 = approx_rcp(mul_f32x2_noftz(d12_10, dw_12).x * mul_f32x2_noftz(d12_10, dw_12).y);
                        float2 _f32x2_mul_a_388 = make_float2(mul_f32x2_noftz(d12_10, dw_12).y, mul_f32x2_noftz(d12_10, dw_12).x);
                        float2 _f32x2_mul_b_389 = make_float2(both_10, both_10);
                        float2 r_35;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_35) : "l"(*(const unsigned long long*)&_f32x2_mul_a_388), "l"(*(const unsigned long long*)&_f32x2_mul_b_389));
                        float2 r_34 = r_35;
                        float2 _f32x2_mul_b_390 = mul_f32x2_noftz(r_34, r_34);
                        float2 m1_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_10) : "l"(*(const unsigned long long*)&d_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_390));
                        float2 _f32x2_mul_b_391 = fma_f32x2_rn_noftz(ax_23, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_46;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_46) : "l"(*(const unsigned long long*)&ax_23), "l"(*(const unsigned long long*)&_f32x2_mul_b_391));
                        float2 far_46 = fma_f32x2_rn_noftz(e_10, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_10 = make_float2(max_noftz(near_46.x, far_46.x), max_noftz(near_46.y, far_46.y));
                        float2 _f32x2_mul_b_392 = fma_f32x2_rn_noftz(av_23, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_47;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_47) : "l"(*(const unsigned long long*)&av_23), "l"(*(const unsigned long long*)&_f32x2_mul_b_392));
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
                        float2 _f32x2_mul_a_393 = mul_f32x2_noftz(mul_f32x2_noftz(m1_10, lnu_10), mul_f32x2_noftz(dw_12, inner_10));
                        float2 dg_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_393), "l"(*(const unsigned long long*)&post_10));
                        float2 _f32x2_mul_a_394 = mul_f32x2_noftz(mul_f32x2_noftz(m1_10, bng_10), mul_f32x2_noftz(mul_f32x2_noftz(w_10, make_float2(4.0f, 4.0f)), d12_10));
                        float2 du_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_394), "l"(*(const unsigned long long*)&post_10));
                        float _rcp_395 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_10, d1_10, d1_10), dw_12).x);
                        float _rcp_396 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_10, d1_10, d1_10), dw_12).y);
                        float2 r_36 = make_float2(_rcp_395, _rcp_396);
                        float2 rh_10 = r_36;
                        float2 near_48;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_48) : "l"(*(const unsigned long long*)&ax_23), "l"(*(const unsigned long long*)&d1_10));
                        float2 far_48 = fma_f32x2_rn_noftz(e_10, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_397;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_397) : "f"(near_48.x), "f"(far_48.x));
                        float _min_398;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_398) : "f"(near_48.y), "f"(far_48.y));
                        float2 hb_10 = make_float2(_min_397, _min_398);
                        float2 near_49;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_49) : "l"(*(const unsigned long long*)&av_23), "l"(*(const unsigned long long*)&dw_12));
                        float2 far_49 = fma_f32x2_rn_noftz(w_10, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_399;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_399) : "f"(near_49.x), "f"(far_49.x));
                        float _min_400;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_400) : "f"(near_49.y), "f"(far_49.y));
                        float2 hl_10 = make_float2(_min_399, _min_400);
                        float2 _f32x2_mul_a_401 = mul_f32x2_noftz(mul_f32x2_noftz(hb_10, hl_10), rh_10);
                        float2 habs_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_401), "l"(*(const unsigned long long*)&post_10));
                        g0_1[4] = __as_u32(__float22bfloat162_rn(dg_10));
                        u0_1[4] = __as_u32(__float22bfloat162_rn(du_10));
                        dw_8[4] = __as_u32(__float22bfloat162_rn(habs_10)) | sign_12;
                        float2 x_13 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[5]));
                        float2 v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[5]));
                        float2 d_13 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[5]));
                        unsigned int sign_13 = (g0_1[5] ^ u0_1[5]) & 2147516416u;
                        float _abs_402;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_402) : "f"(x_13.x));
                        float _abs_403;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_403) : "f"(x_13.y));
                        float2 ax_24 = make_float2(_abs_402, _abs_403);
                        float _abs_404;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_404) : "f"(v_13.x));
                        float _abs_405;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_405) : "f"(v_13.y));
                        float2 av_24 = make_float2(_abs_404, _abs_405);
                        float2 _f32x2_mul_b_406 = make_float2(k1, k1);
                        float2 te_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_11) : "l"(*(const unsigned long long*)&ax_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_406));
                        float2 _f32x2_mul_b_407 = make_float2(k2, k2);
                        float2 tw_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_11) : "l"(*(const unsigned long long*)&av_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_407));
                        float _exp2_408 = approx_exp2(te_11.x);
                        float _exp2_409 = approx_exp2(te_11.y);
                        float2 e_11 = make_float2(_exp2_408, _exp2_409);
                        float _exp2_410 = approx_exp2(tw_11.x);
                        float _exp2_411 = approx_exp2(tw_11.y);
                        float2 w_11 = make_float2(_exp2_410, _exp2_411);
                        float2 _f32x2_mul_b_412 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_4) : "l"(*(const unsigned long long*)&ax_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_412));
                        float _exp2_413 = approx_exp2_noftz(tp_4.x);
                        float _exp2_414 = approx_exp2_noftz(tp_4.y);
                        float2 p_11 = make_float2(_exp2_413, _exp2_414);
                        float2 d1_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_11);
                        float2 d2_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_11);
                        float2 dw_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_11);
                        float2 ng_11 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_11);
                        float2 nu_11 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_11);
                        float _abs_415;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_415) : "f"(x_13.x));
                        float _abs_416;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_416) : "f"(x_13.y));
                        float2 ax_25 = make_float2(_abs_415, _abs_416);
                        float _abs_417;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_417) : "f"(v_13.x));
                        float _abs_418;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_418) : "f"(v_13.y));
                        float2 av_25 = make_float2(_abs_417, _abs_418);
                        float2 d12_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_11) : "l"(*(const unsigned long long*)&d1_11), "l"(*(const unsigned long long*)&d2_11));
                        float both_11 = approx_rcp(mul_f32x2_noftz(d12_11, dw_13).x * mul_f32x2_noftz(d12_11, dw_13).y);
                        float2 _f32x2_mul_a_419 = make_float2(mul_f32x2_noftz(d12_11, dw_13).y, mul_f32x2_noftz(d12_11, dw_13).x);
                        float2 _f32x2_mul_b_420 = make_float2(both_11, both_11);
                        float2 r_38;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_38) : "l"(*(const unsigned long long*)&_f32x2_mul_a_419), "l"(*(const unsigned long long*)&_f32x2_mul_b_420));
                        float2 r_37 = r_38;
                        float2 _f32x2_mul_b_421 = mul_f32x2_noftz(r_37, r_37);
                        float2 m1_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_11) : "l"(*(const unsigned long long*)&d_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_421));
                        float2 _f32x2_mul_b_422 = fma_f32x2_rn_noftz(ax_25, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_50;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_50) : "l"(*(const unsigned long long*)&ax_25), "l"(*(const unsigned long long*)&_f32x2_mul_b_422));
                        float2 far_50 = fma_f32x2_rn_noftz(e_11, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_11 = make_float2(max_noftz(near_50.x, far_50.x), max_noftz(near_50.y, far_50.y));
                        float2 _f32x2_mul_b_423 = fma_f32x2_rn_noftz(av_25, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_51;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_51) : "l"(*(const unsigned long long*)&av_25), "l"(*(const unsigned long long*)&_f32x2_mul_b_423));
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
                        float2 _f32x2_mul_a_424 = mul_f32x2_noftz(mul_f32x2_noftz(m1_11, lnu_11), mul_f32x2_noftz(dw_13, inner_11));
                        float2 dg_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_424), "l"(*(const unsigned long long*)&post_11));
                        float2 _f32x2_mul_a_425 = mul_f32x2_noftz(mul_f32x2_noftz(m1_11, bng_11), mul_f32x2_noftz(mul_f32x2_noftz(w_11, make_float2(4.0f, 4.0f)), d12_11));
                        float2 du_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_425), "l"(*(const unsigned long long*)&post_11));
                        float _rcp_426 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_11, d1_11, d1_11), dw_13).x);
                        float _rcp_427 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_11, d1_11, d1_11), dw_13).y);
                        float2 r_39 = make_float2(_rcp_426, _rcp_427);
                        float2 rh_11 = r_39;
                        float2 near_52;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_52) : "l"(*(const unsigned long long*)&ax_25), "l"(*(const unsigned long long*)&d1_11));
                        float2 far_52 = fma_f32x2_rn_noftz(e_11, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_428;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_428) : "f"(near_52.x), "f"(far_52.x));
                        float _min_429;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_429) : "f"(near_52.y), "f"(far_52.y));
                        float2 hb_11 = make_float2(_min_428, _min_429);
                        float2 near_53;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_53) : "l"(*(const unsigned long long*)&av_25), "l"(*(const unsigned long long*)&dw_13));
                        float2 far_53 = fma_f32x2_rn_noftz(w_11, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_430;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_430) : "f"(near_53.x), "f"(far_53.x));
                        float _min_431;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_431) : "f"(near_53.y), "f"(far_53.y));
                        float2 hl_11 = make_float2(_min_430, _min_431);
                        float2 _f32x2_mul_a_432 = mul_f32x2_noftz(mul_f32x2_noftz(hb_11, hl_11), rh_11);
                        float2 habs_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_432), "l"(*(const unsigned long long*)&post_11));
                        g0_1[5] = __as_u32(__float22bfloat162_rn(dg_11));
                        u0_1[5] = __as_u32(__float22bfloat162_rn(du_11));
                        dw_8[5] = __as_u32(__float22bfloat162_rn(habs_11)) | sign_13;
                        float2 x_14 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[6]));
                        float2 v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[6]));
                        float2 d_14 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[6]));
                        unsigned int sign_14 = (g0_1[6] ^ u0_1[6]) & 2147516416u;
                        float _abs_433;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_433) : "f"(x_14.x));
                        float _abs_434;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_434) : "f"(x_14.y));
                        float2 ax_26 = make_float2(_abs_433, _abs_434);
                        float _abs_435;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_435) : "f"(v_14.x));
                        float _abs_436;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_436) : "f"(v_14.y));
                        float2 av_26 = make_float2(_abs_435, _abs_436);
                        float2 _f32x2_mul_b_437 = make_float2(k1, k1);
                        float2 te_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_12) : "l"(*(const unsigned long long*)&ax_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_437));
                        float2 _f32x2_mul_b_438 = make_float2(k2, k2);
                        float2 tw_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_12) : "l"(*(const unsigned long long*)&av_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_438));
                        float _exp2_439 = approx_exp2(te_12.x);
                        float _exp2_440 = approx_exp2(te_12.y);
                        float2 e_12 = make_float2(_exp2_439, _exp2_440);
                        float _exp2_441 = approx_exp2(tw_12.x);
                        float _exp2_442 = approx_exp2(tw_12.y);
                        float2 w_12 = make_float2(_exp2_441, _exp2_442);
                        float2 _f32x2_mul_b_443 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_5) : "l"(*(const unsigned long long*)&ax_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_443));
                        float _exp2_444 = approx_exp2_noftz(tp_5.x);
                        float _exp2_445 = approx_exp2_noftz(tp_5.y);
                        float2 p_12 = make_float2(_exp2_444, _exp2_445);
                        float2 d1_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_12);
                        float2 d2_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_12);
                        float2 dw_14 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_12);
                        float2 ng_12 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_12);
                        float2 nu_12 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_12);
                        float _abs_446;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_446) : "f"(x_14.x));
                        float _abs_447;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_447) : "f"(x_14.y));
                        float2 ax_27 = make_float2(_abs_446, _abs_447);
                        float _abs_448;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_448) : "f"(v_14.x));
                        float _abs_449;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_449) : "f"(v_14.y));
                        float2 av_27 = make_float2(_abs_448, _abs_449);
                        float2 d12_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_12) : "l"(*(const unsigned long long*)&d1_12), "l"(*(const unsigned long long*)&d2_12));
                        float both_12 = approx_rcp(mul_f32x2_noftz(d12_12, dw_14).x * mul_f32x2_noftz(d12_12, dw_14).y);
                        float2 _f32x2_mul_a_450 = make_float2(mul_f32x2_noftz(d12_12, dw_14).y, mul_f32x2_noftz(d12_12, dw_14).x);
                        float2 _f32x2_mul_b_451 = make_float2(both_12, both_12);
                        float2 r_41;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_41) : "l"(*(const unsigned long long*)&_f32x2_mul_a_450), "l"(*(const unsigned long long*)&_f32x2_mul_b_451));
                        float2 r_40 = r_41;
                        float2 _f32x2_mul_b_452 = mul_f32x2_noftz(r_40, r_40);
                        float2 m1_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_12) : "l"(*(const unsigned long long*)&d_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_452));
                        float2 _f32x2_mul_b_453 = fma_f32x2_rn_noftz(ax_27, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_54;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_54) : "l"(*(const unsigned long long*)&ax_27), "l"(*(const unsigned long long*)&_f32x2_mul_b_453));
                        float2 far_54 = fma_f32x2_rn_noftz(e_12, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_12 = make_float2(max_noftz(near_54.x, far_54.x), max_noftz(near_54.y, far_54.y));
                        float2 _f32x2_mul_b_454 = fma_f32x2_rn_noftz(av_27, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_55;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_55) : "l"(*(const unsigned long long*)&av_27), "l"(*(const unsigned long long*)&_f32x2_mul_b_454));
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
                        float2 _f32x2_mul_a_455 = mul_f32x2_noftz(mul_f32x2_noftz(m1_12, lnu_12), mul_f32x2_noftz(dw_14, inner_12));
                        float2 dg_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_455), "l"(*(const unsigned long long*)&post_12));
                        float2 _f32x2_mul_a_456 = mul_f32x2_noftz(mul_f32x2_noftz(m1_12, bng_12), mul_f32x2_noftz(mul_f32x2_noftz(w_12, make_float2(4.0f, 4.0f)), d12_12));
                        float2 du_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_456), "l"(*(const unsigned long long*)&post_12));
                        float _rcp_457 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_12, d1_12, d1_12), dw_14).x);
                        float _rcp_458 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_12, d1_12, d1_12), dw_14).y);
                        float2 r_42 = make_float2(_rcp_457, _rcp_458);
                        float2 rh_12 = r_42;
                        float2 near_56;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_56) : "l"(*(const unsigned long long*)&ax_27), "l"(*(const unsigned long long*)&d1_12));
                        float2 far_56 = fma_f32x2_rn_noftz(e_12, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_459;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_459) : "f"(near_56.x), "f"(far_56.x));
                        float _min_460;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_460) : "f"(near_56.y), "f"(far_56.y));
                        float2 hb_12 = make_float2(_min_459, _min_460);
                        float2 near_57;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_57) : "l"(*(const unsigned long long*)&av_27), "l"(*(const unsigned long long*)&dw_14));
                        float2 far_57 = fma_f32x2_rn_noftz(w_12, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_461;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_461) : "f"(near_57.x), "f"(far_57.x));
                        float _min_462;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_462) : "f"(near_57.y), "f"(far_57.y));
                        float2 hl_12 = make_float2(_min_461, _min_462);
                        float2 _f32x2_mul_a_463 = mul_f32x2_noftz(mul_f32x2_noftz(hb_12, hl_12), rh_12);
                        float2 habs_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_463), "l"(*(const unsigned long long*)&post_12));
                        g0_1[6] = __as_u32(__float22bfloat162_rn(dg_12));
                        u0_1[6] = __as_u32(__float22bfloat162_rn(du_12));
                        dw_8[6] = __as_u32(__float22bfloat162_rn(habs_12)) | sign_14;
                        float2 x_15 = cake_bf16x2_to_f32x2(__as_bf16x2(g0_1[7]));
                        float2 v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(u0_1[7]));
                        float2 d_15 = cake_bf16x2_to_f32x2(__as_bf16x2(dw_8[7]));
                        unsigned int sign_15 = (g0_1[7] ^ u0_1[7]) & 2147516416u;
                        float _abs_464;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_464) : "f"(x_15.x));
                        float _abs_465;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_465) : "f"(x_15.y));
                        float2 ax_28 = make_float2(_abs_464, _abs_465);
                        float _abs_466;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_466) : "f"(v_15.x));
                        float _abs_467;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_467) : "f"(v_15.y));
                        float2 av_28 = make_float2(_abs_466, _abs_467);
                        float2 _f32x2_mul_b_468 = make_float2(k1, k1);
                        float2 te_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_13) : "l"(*(const unsigned long long*)&ax_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_468));
                        float2 _f32x2_mul_b_469 = make_float2(k2, k2);
                        float2 tw_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_13) : "l"(*(const unsigned long long*)&av_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_469));
                        float _exp2_470 = approx_exp2(te_13.x);
                        float _exp2_471 = approx_exp2(te_13.y);
                        float2 e_13 = make_float2(_exp2_470, _exp2_471);
                        float _exp2_472 = approx_exp2(tw_13.x);
                        float _exp2_473 = approx_exp2(tw_13.y);
                        float2 w_13 = make_float2(_exp2_472, _exp2_473);
                        float2 _f32x2_mul_b_474 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_6) : "l"(*(const unsigned long long*)&ax_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_474));
                        float _exp2_475 = approx_exp2_noftz(tp_6.x);
                        float _exp2_476 = approx_exp2_noftz(tp_6.y);
                        float2 p_13 = make_float2(_exp2_475, _exp2_476);
                        float2 d1_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_13);
                        float2 d2_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_13);
                        float2 dw_15 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_13);
                        float2 ng_13 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_13);
                        float2 nu_13 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_13);
                        float _abs_477;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_477) : "f"(x_15.x));
                        float _abs_478;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_478) : "f"(x_15.y));
                        float2 ax_29 = make_float2(_abs_477, _abs_478);
                        float _abs_479;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_479) : "f"(v_15.x));
                        float _abs_480;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_480) : "f"(v_15.y));
                        float2 av_29 = make_float2(_abs_479, _abs_480);
                        float2 d12_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&d12_13) : "l"(*(const unsigned long long*)&d1_13), "l"(*(const unsigned long long*)&d2_13));
                        float both_13 = approx_rcp(mul_f32x2_noftz(d12_13, dw_15).x * mul_f32x2_noftz(d12_13, dw_15).y);
                        float2 _f32x2_mul_a_481 = make_float2(mul_f32x2_noftz(d12_13, dw_15).y, mul_f32x2_noftz(d12_13, dw_15).x);
                        float2 _f32x2_mul_b_482 = make_float2(both_13, both_13);
                        float2 r_44;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&r_44) : "l"(*(const unsigned long long*)&_f32x2_mul_a_481), "l"(*(const unsigned long long*)&_f32x2_mul_b_482));
                        float2 r_43 = r_44;
                        float2 _f32x2_mul_b_483 = mul_f32x2_noftz(r_43, r_43);
                        float2 m1_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m1_13) : "l"(*(const unsigned long long*)&d_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_483));
                        float2 _f32x2_mul_b_484 = fma_f32x2_rn_noftz(ax_29, make_float2(cg, cg), make_float2(2.0f, 2.0f));
                        float2 near_58;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_58) : "l"(*(const unsigned long long*)&ax_29), "l"(*(const unsigned long long*)&_f32x2_mul_b_484));
                        float2 far_58 = fma_f32x2_rn_noftz(e_13, make_float2(nb, nb), make_float2(sdb, sdb));
                        float2 sbng_13 = make_float2(max_noftz(near_58.x, far_58.x), max_noftz(near_58.y, far_58.y));
                        float2 _f32x2_mul_b_485 = fma_f32x2_rn_noftz(av_29, make_float2(cu, cu), make_float2(2.0f, 2.0f));
                        float2 near_59;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_59) : "l"(*(const unsigned long long*)&av_29), "l"(*(const unsigned long long*)&_f32x2_mul_b_485));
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
                        float2 _f32x2_mul_a_486 = mul_f32x2_noftz(mul_f32x2_noftz(m1_13, lnu_13), mul_f32x2_noftz(dw_15, inner_13));
                        float2 dg_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dg_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_486), "l"(*(const unsigned long long*)&post_13));
                        float2 _f32x2_mul_a_487 = mul_f32x2_noftz(mul_f32x2_noftz(m1_13, bng_13), mul_f32x2_noftz(mul_f32x2_noftz(w_13, make_float2(4.0f, 4.0f)), d12_13));
                        float2 du_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_487), "l"(*(const unsigned long long*)&post_13));
                        float _rcp_488 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_13, d1_13, d1_13), dw_15).x);
                        float _rcp_489 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_13, d1_13, d1_13), dw_15).y);
                        float2 r_45 = make_float2(_rcp_488, _rcp_489);
                        float2 rh_13 = r_45;
                        float2 near_60;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_60) : "l"(*(const unsigned long long*)&ax_29), "l"(*(const unsigned long long*)&d1_13));
                        float2 far_60 = fma_f32x2_rn_noftz(e_13, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_490;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_490) : "f"(near_60.x), "f"(far_60.x));
                        float _min_491;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_491) : "f"(near_60.y), "f"(far_60.y));
                        float2 hb_13 = make_float2(_min_490, _min_491);
                        float2 near_61;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_61) : "l"(*(const unsigned long long*)&av_29), "l"(*(const unsigned long long*)&dw_15));
                        float2 far_61 = fma_f32x2_rn_noftz(w_13, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_492;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_492) : "f"(near_61.x), "f"(far_61.x));
                        float _min_493;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_493) : "f"(near_61.y), "f"(far_61.y));
                        float2 hl_13 = make_float2(_min_492, _min_493);
                        float2 _f32x2_mul_a_494 = mul_f32x2_noftz(mul_f32x2_noftz(hb_13, hl_13), rh_13);
                        float2 habs_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&habs_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_494), "l"(*(const unsigned long long*)&post_13));
                        g0_1[7] = __as_u32(__float22bfloat162_rn(dg_13));
                        u0_1[7] = __as_u32(__float22bfloat162_rn(du_13));
                        dw_8[7] = __as_u32(__float22bfloat162_rn(habs_13)) | sign_15;
                        if (global_row_1 < rows) {
                            if (mis_dg_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_495 = reinterpret_cast<const unsigned*>(g0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_gate + (dgoff_1 + (long long)(k_1 * 16)))), "r"(_raw_stv8_495[0]), "r"(_raw_stv8_495[1]), "r"(_raw_stv8_495[2]), "r"(_raw_stv8_495[3]), "r"(_raw_stv8_495[4]), "r"(_raw_stv8_495[5]), "r"(_raw_stv8_495[6]), "r"(_raw_stv8_495[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)(k_1 * 16)))[0] = reinterpret_cast<int4*>(g0_1)[0];
                                reinterpret_cast<int4*>(d_gate + (dgoff_1 + (long long)(k_1 * 16) + 8ll))[0] = reinterpret_cast<int4*>(g0_1 + (4))[0];
                            }
                            if (mis_du_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_496 = reinterpret_cast<const unsigned*>(u0_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(d_up + (duoff_1 + (long long)(k_1 * 16)))), "r"(_raw_stv8_496[0]), "r"(_raw_stv8_496[1]), "r"(_raw_stv8_496[2]), "r"(_raw_stv8_496[3]), "r"(_raw_stv8_496[4]), "r"(_raw_stv8_496[5]), "r"(_raw_stv8_496[6]), "r"(_raw_stv8_496[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)(k_1 * 16)))[0] = reinterpret_cast<int4*>(u0_1)[0];
                                reinterpret_cast<int4*>(d_up + (duoff_1 + (long long)(k_1 * 16) + 8ll))[0] = reinterpret_cast<int4*>(u0_1 + (4))[0];
                            }
                            if (mis_h_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_497 = reinterpret_cast<const unsigned*>(dw_8);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(h + (hoff_1 + (long long)(k_1 * 16)))), "r"(_raw_stv8_497[0]), "r"(_raw_stv8_497[1]), "r"(_raw_stv8_497[2]), "r"(_raw_stv8_497[3]), "r"(_raw_stv8_497[4]), "r"(_raw_stv8_497[5]), "r"(_raw_stv8_497[6]), "r"(_raw_stv8_497[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(h + (hoff_1 + (long long)(k_1 * 16)))[0] = reinterpret_cast<int4*>(dw_8)[0];
                                reinterpret_cast<int4*>(h + (hoff_1 + (long long)(k_1 * 16) + 8ll))[0] = reinterpret_cast<int4*>(dw_8 + (4))[0];
                            }
                        }
                        if (k_1 < 7) {
                            g0_1[0] = g1_1[0];
                            u0_1[0] = u1_1[0];
                            g0_1[1] = g1_1[1];
                            u0_1[1] = u1_1[1];
                            g0_1[2] = g1_1[2];
                            u0_1[2] = u1_1[2];
                            g0_1[3] = g1_1[3];
                            u0_1[3] = u1_1[3];
                            g0_1[4] = g1_1[4];
                            u0_1[4] = u1_1[4];
                            g0_1[5] = g1_1[5];
                            u0_1[5] = u1_1[5];
                            g0_1[6] = g1_1[6];
                            u0_1[6] = u1_1[6];
                            g0_1[7] = g1_1[7];
                            u0_1[7] = u1_1[7];
                        }
                    }
                    if (elect_sync()) {
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((epilogue_done_addr + (epi_stage) * 8) & 0xFEFFFFFF) : "memory");
                    }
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
