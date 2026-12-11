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
kernel_cake_situ_glu_mlp_det_train_8e286731d1d9ea3fc54d(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap W_GATE, const __grid_constant__ CUtensorMap W_UP, __nv_bfloat16* __restrict__ h_out, __nv_bfloat16* __restrict__ gate_out, __nv_bfloat16* __restrict__ up_out, int rows, int width, int m_tiles, int n_tiles, int group_m, int promo_code, int k_iters, int num_cluster_tiles, int store_gu, long long h_stride, long long gate_stride, long long up_stride, float beta, float lb, float k1, float k2)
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
                    int off_n = bid_n * 128;
                    #pragma unroll 1
                    for (int iter_k = 0; iter_k < k_iters; iter_k++) {
                        mbarrier_wait(mma_done_addr + (load_stage) * 8, _phase_mma_done);
                        int k0 = iter_k * 64;
                        tma_3d_gmem2smem_cta2(smem_a_addr + load_stage * 32768, (&A), k0, off_m, head, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        if (cta_rank == 0) {
                            tma_3d_gmem2smem_cta2(smem_b_addr + load_stage * 32768, (&W_GATE), k0, off_n, head, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                        } else {
                            tma_3d_gmem2smem_cta2(smem_b_addr + load_stage * 32768, (&W_UP), k0, off_n, head, ((tma_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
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
#if __CUDA_ARCH__ == 1070
                        int _mma_a_lo_0 = (((smem_a_addr) >> 4) & 0x7FFF) + (mma_tma_stage) * 2048;
                        int _mma_b_lo_0 = (((smem_b_addr) >> 4) & 0x7FFF) + (mma_tma_stage) * 2048;
#else
                        int _mma_a_lo_0 = (((smem_a_addr) >> 4) & 0x3FFF) + (mma_tma_stage) * 2048;
                        int _mma_b_lo_0 = (((smem_b_addr) >> 4) & 0x3FFF) + (mma_tma_stage) * 2048;
#endif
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
                    "mov.b32 id, 272630928;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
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
            const int warp_row0 = epi_warp * 32;
            const int local_row = warp_row0 + lane;
            float nb = -beta;
            float nl = -lb;
            float ub = beta * 1.0000005f;
            float ul = lb * 1.0000005f;
            const int slice_col0 = part * 64;
            const int gate_tmem_col0 = part * 64;
            const int up_tmem_col0 = 128 + part * 64;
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
                    int off_n_1 = bid_n_1 * 128;
                    int global_row = off_m_1 + local_row;
                    int gate_addr = taddr + (unsigned int)(epi_warp * 32 << 16) + epi_stage * 256 + 0 + (unsigned int)gate_tmem_col0;
                    int up_addr = taddr + (unsigned int)(epi_warp * 32 << 16) + epi_stage * 256 + 0 + (unsigned int)up_tmem_col0;
                    long long col = (long long)(off_n_1 + slice_col0);
                    long long row = (long long)global_row;
                    long long hoff = row * h_stride + col;
                    int mis_h = (int)((unsigned long long)(h_out + hoff) & 31ull);
                    long long goff = row * gate_stride + col;
                    long long uoff = row * up_stride + col;
                    int mis_g = (int)((unsigned long long)(gate_out + goff) & 31ull);
                    int mis_u = (int)((unsigned long long)(up_out + uoff) & 31ull);
                    mbarrier_wait(mainloop_done_addr + (epi_stage) * 8, _phase_mainloop_done);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    alignas(8) unsigned int gw[8];
                    alignas(8) unsigned int uw[8];
                    #pragma unroll 1
                    for (int k = 0; k < 4; k++) {
                        alignas(8) float acc[16];
                        tmem_ld_x16(&acc[0], gate_addr + k * 16);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
                            gw[_lp] = *(uint32_t*)&_bf2;
                        }
                        alignas(8) float acc_0[16];
                        tmem_ld_x16(&acc_0[0], up_addr + k * 16);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_0[_lp*2 + 0], acc_0[_lp*2+1 + 0]));
                            uw[_lp] = *(uint32_t*)&_bf2;
                        }
                        if (global_row < rows) {
                            if (store_gu != 0) {
                                if (mis_g == 0) {
                                    {
                                        const unsigned* _raw_stv8_0 = reinterpret_cast<const unsigned*>(gw);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(gate_out + (goff + (long long)(k * 16)))), "r"(_raw_stv8_0[0]), "r"(_raw_stv8_0[1]), "r"(_raw_stv8_0[2]), "r"(_raw_stv8_0[3]), "r"(_raw_stv8_0[4]), "r"(_raw_stv8_0[5]), "r"(_raw_stv8_0[6]), "r"(_raw_stv8_0[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(gate_out + (goff + (long long)(k * 16)))[0] = reinterpret_cast<int4*>(gw)[0];
                                    reinterpret_cast<int4*>(gate_out + (goff + (long long)(k * 16) + 8ll))[0] = reinterpret_cast<int4*>(gw + (4))[0];
                                }
                                if (mis_u == 0) {
                                    {
                                        const unsigned* _raw_stv8_1 = reinterpret_cast<const unsigned*>(uw);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(up_out + (uoff + (long long)(k * 16)))), "r"(_raw_stv8_1[0]), "r"(_raw_stv8_1[1]), "r"(_raw_stv8_1[2]), "r"(_raw_stv8_1[3]), "r"(_raw_stv8_1[4]), "r"(_raw_stv8_1[5]), "r"(_raw_stv8_1[6]), "r"(_raw_stv8_1[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(up_out + (uoff + (long long)(k * 16)))[0] = reinterpret_cast<int4*>(uw)[0];
                                    reinterpret_cast<int4*>(up_out + (uoff + (long long)(k * 16) + 8ll))[0] = reinterpret_cast<int4*>(uw + (4))[0];
                                }
                            }
                        }
                        float2 x_0 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[0]));
                        float2 v_0 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[0]));
                        unsigned int sign_0 = (gw[0] ^ uw[0]) & 2147516416u;
                        float _abs_2;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_2) : "f"(x_0.x));
                        float _abs_3;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_3) : "f"(x_0.y));
                        float2 ax_0 = make_float2(_abs_2, _abs_3);
                        float _abs_4;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_4) : "f"(v_0.x));
                        float _abs_5;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_5) : "f"(v_0.y));
                        float2 av_0 = make_float2(_abs_4, _abs_5);
                        float2 _f32x2_mul_b_6 = make_float2(k1, k1);
                        float2 te;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te) : "l"(*(const unsigned long long*)&ax_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_6));
                        float2 _f32x2_mul_b_7 = make_float2(k2, k2);
                        float2 tw;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw) : "l"(*(const unsigned long long*)&av_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_7));
                        float _exp2_8 = approx_exp2(te.x);
                        float _exp2_9 = approx_exp2(te.y);
                        float2 e = make_float2(_exp2_8, _exp2_9);
                        float _exp2_10 = approx_exp2(tw.x);
                        float _exp2_11 = approx_exp2(tw.y);
                        float2 w = make_float2(_exp2_10, _exp2_11);
                        float2 p;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p) : "l"(*(const unsigned long long*)&e), "l"(*(const unsigned long long*)&e));
                        float2 d1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e);
                        float2 d2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p);
                        float2 dw = add_f32x2_noftz(make_float2(1.0f, 1.0f), w);
                        float2 ng = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e);
                        float2 nu = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w);
                        float _abs_12;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_12) : "f"(x_0.x));
                        float _abs_13;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_13) : "f"(x_0.y));
                        float2 ax = make_float2(_abs_12, _abs_13);
                        float _abs_14;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_14) : "f"(v_0.x));
                        float _abs_15;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_15) : "f"(v_0.y));
                        float2 av = make_float2(_abs_14, _abs_15);
                        float _rcp_16 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p, d1, d1), dw).x);
                        float _rcp_17 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p, d1, d1), dw).y);
                        float2 r_0 = make_float2(_rcp_16, _rcp_17);
                        float2 r = r_0;
                        float2 near;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near) : "l"(*(const unsigned long long*)&ax), "l"(*(const unsigned long long*)&d1));
                        float2 far = fma_f32x2_rn_noftz(e, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_18;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_18) : "f"(near.x), "f"(far.x));
                        float _min_19;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_19) : "f"(near.y), "f"(far.y));
                        float2 bng = make_float2(_min_18, _min_19);
                        float2 near_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_0) : "l"(*(const unsigned long long*)&av), "l"(*(const unsigned long long*)&dw));
                        float2 far_0 = fma_f32x2_rn_noftz(w, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_20;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_20) : "f"(near_0.x), "f"(far_0.x));
                        float _min_21;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_21) : "f"(near_0.y), "f"(far_0.y));
                        float2 lnu = make_float2(_min_20, _min_21);
                        float2 _f32x2_mul_a_22 = mul_f32x2_noftz(bng, lnu);
                        float2 m;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m) : "l"(*(const unsigned long long*)&_f32x2_mul_a_22), "l"(*(const unsigned long long*)&r));
                        float2 ns = make_float2(((x_0.x < 0.0f) ? p.x : 1.0f), ((x_0.y < 0.0f) ? p.y : 1.0f));
                        gw[0] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m, ns))) | sign_0;
                        float2 x_1 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[1]));
                        float2 v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[1]));
                        unsigned int sign_1 = (gw[1] ^ uw[1]) & 2147516416u;
                        float _abs_23;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_23) : "f"(x_1.x));
                        float _abs_24;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_24) : "f"(x_1.y));
                        float2 ax_1 = make_float2(_abs_23, _abs_24);
                        float _abs_25;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_25) : "f"(v_1.x));
                        float _abs_26;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_26) : "f"(v_1.y));
                        float2 av_1 = make_float2(_abs_25, _abs_26);
                        float2 _f32x2_mul_b_27 = make_float2(k1, k1);
                        float2 te_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_0) : "l"(*(const unsigned long long*)&ax_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_27));
                        float2 _f32x2_mul_b_28 = make_float2(k2, k2);
                        float2 tw_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_0) : "l"(*(const unsigned long long*)&av_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_28));
                        float _exp2_29 = approx_exp2(te_0.x);
                        float _exp2_30 = approx_exp2(te_0.y);
                        float2 e_0 = make_float2(_exp2_29, _exp2_30);
                        float _exp2_31 = approx_exp2(tw_0.x);
                        float _exp2_32 = approx_exp2(tw_0.y);
                        float2 w_0 = make_float2(_exp2_31, _exp2_32);
                        float2 p_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_0) : "l"(*(const unsigned long long*)&e_0), "l"(*(const unsigned long long*)&e_0));
                        float2 d1_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_0);
                        float2 d2_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_0);
                        float2 dw_0 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_0);
                        float2 ng_0 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_0);
                        float2 nu_0 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_0);
                        float _abs_33;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_33) : "f"(x_1.x));
                        float _abs_34;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_34) : "f"(x_1.y));
                        float2 ax_2 = make_float2(_abs_33, _abs_34);
                        float _abs_35;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_35) : "f"(v_1.x));
                        float _abs_36;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_36) : "f"(v_1.y));
                        float2 av_2 = make_float2(_abs_35, _abs_36);
                        float _rcp_37 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_0, d1_0, d1_0), dw_0).x);
                        float _rcp_38 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_0, d1_0, d1_0), dw_0).y);
                        float2 r_2 = make_float2(_rcp_37, _rcp_38);
                        float2 r_1 = r_2;
                        float2 near_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_1) : "l"(*(const unsigned long long*)&ax_2), "l"(*(const unsigned long long*)&d1_0));
                        float2 far_1 = fma_f32x2_rn_noftz(e_0, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_39;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_39) : "f"(near_1.x), "f"(far_1.x));
                        float _min_40;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_40) : "f"(near_1.y), "f"(far_1.y));
                        float2 bng_0 = make_float2(_min_39, _min_40);
                        float2 near_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_2) : "l"(*(const unsigned long long*)&av_2), "l"(*(const unsigned long long*)&dw_0));
                        float2 far_2 = fma_f32x2_rn_noftz(w_0, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_41;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_41) : "f"(near_2.x), "f"(far_2.x));
                        float _min_42;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_42) : "f"(near_2.y), "f"(far_2.y));
                        float2 lnu_0 = make_float2(_min_41, _min_42);
                        float2 _f32x2_mul_a_43 = mul_f32x2_noftz(bng_0, lnu_0);
                        float2 m_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_43), "l"(*(const unsigned long long*)&r_1));
                        float2 ns_0 = make_float2(((x_1.x < 0.0f) ? p_0.x : 1.0f), ((x_1.y < 0.0f) ? p_0.y : 1.0f));
                        gw[1] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_0, ns_0))) | sign_1;
                        float2 x_2 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[2]));
                        float2 v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[2]));
                        unsigned int sign_2 = (gw[2] ^ uw[2]) & 2147516416u;
                        float _abs_44;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_44) : "f"(x_2.x));
                        float _abs_45;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_45) : "f"(x_2.y));
                        float2 ax_3 = make_float2(_abs_44, _abs_45);
                        float _abs_46;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_46) : "f"(v_2.x));
                        float _abs_47;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_47) : "f"(v_2.y));
                        float2 av_3 = make_float2(_abs_46, _abs_47);
                        float2 _f32x2_mul_b_48 = make_float2(k1, k1);
                        float2 te_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_1) : "l"(*(const unsigned long long*)&ax_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_48));
                        float2 _f32x2_mul_b_49 = make_float2(k2, k2);
                        float2 tw_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_1) : "l"(*(const unsigned long long*)&av_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_49));
                        float _exp2_50 = approx_exp2(te_1.x);
                        float _exp2_51 = approx_exp2(te_1.y);
                        float2 e_1 = make_float2(_exp2_50, _exp2_51);
                        float _exp2_52 = approx_exp2(tw_1.x);
                        float _exp2_53 = approx_exp2(tw_1.y);
                        float2 w_1 = make_float2(_exp2_52, _exp2_53);
                        float2 p_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_1) : "l"(*(const unsigned long long*)&e_1), "l"(*(const unsigned long long*)&e_1));
                        float2 d1_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_1);
                        float2 d2_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_1);
                        float2 dw_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_1);
                        float2 ng_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_1);
                        float2 nu_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_1);
                        float _abs_54;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_54) : "f"(x_2.x));
                        float _abs_55;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_55) : "f"(x_2.y));
                        float2 ax_4 = make_float2(_abs_54, _abs_55);
                        float _abs_56;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_56) : "f"(v_2.x));
                        float _abs_57;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_57) : "f"(v_2.y));
                        float2 av_4 = make_float2(_abs_56, _abs_57);
                        float _rcp_58 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1, d1_1, d1_1), dw_1).x);
                        float _rcp_59 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_1, d1_1, d1_1), dw_1).y);
                        float2 r_4 = make_float2(_rcp_58, _rcp_59);
                        float2 r_3 = r_4;
                        float2 near_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_3) : "l"(*(const unsigned long long*)&ax_4), "l"(*(const unsigned long long*)&d1_1));
                        float2 far_3 = fma_f32x2_rn_noftz(e_1, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_60;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_60) : "f"(near_3.x), "f"(far_3.x));
                        float _min_61;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_61) : "f"(near_3.y), "f"(far_3.y));
                        float2 bng_1 = make_float2(_min_60, _min_61);
                        float2 near_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_4) : "l"(*(const unsigned long long*)&av_4), "l"(*(const unsigned long long*)&dw_1));
                        float2 far_4 = fma_f32x2_rn_noftz(w_1, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_62;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_62) : "f"(near_4.x), "f"(far_4.x));
                        float _min_63;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_63) : "f"(near_4.y), "f"(far_4.y));
                        float2 lnu_1 = make_float2(_min_62, _min_63);
                        float2 _f32x2_mul_a_64 = mul_f32x2_noftz(bng_1, lnu_1);
                        float2 m_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_64), "l"(*(const unsigned long long*)&r_3));
                        float2 ns_1 = make_float2(((x_2.x < 0.0f) ? p_1.x : 1.0f), ((x_2.y < 0.0f) ? p_1.y : 1.0f));
                        gw[2] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_1, ns_1))) | sign_2;
                        float2 x_3 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[3]));
                        float2 v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[3]));
                        unsigned int sign_3 = (gw[3] ^ uw[3]) & 2147516416u;
                        float _abs_65;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_65) : "f"(x_3.x));
                        float _abs_66;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_66) : "f"(x_3.y));
                        float2 ax_5 = make_float2(_abs_65, _abs_66);
                        float _abs_67;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_67) : "f"(v_3.x));
                        float _abs_68;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_68) : "f"(v_3.y));
                        float2 av_5 = make_float2(_abs_67, _abs_68);
                        float2 _f32x2_mul_b_69 = make_float2(k1, k1);
                        float2 te_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_2) : "l"(*(const unsigned long long*)&ax_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_69));
                        float2 _f32x2_mul_b_70 = make_float2(k2, k2);
                        float2 tw_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_2) : "l"(*(const unsigned long long*)&av_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_70));
                        float _exp2_71 = approx_exp2(te_2.x);
                        float _exp2_72 = approx_exp2(te_2.y);
                        float2 e_2 = make_float2(_exp2_71, _exp2_72);
                        float _exp2_73 = approx_exp2(tw_2.x);
                        float _exp2_74 = approx_exp2(tw_2.y);
                        float2 w_2 = make_float2(_exp2_73, _exp2_74);
                        float2 p_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_2) : "l"(*(const unsigned long long*)&e_2), "l"(*(const unsigned long long*)&e_2));
                        float2 d1_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_2);
                        float2 d2_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_2);
                        float2 dw_2 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_2);
                        float2 ng_2 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_2);
                        float2 nu_2 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_2);
                        float _abs_75;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_75) : "f"(x_3.x));
                        float _abs_76;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_76) : "f"(x_3.y));
                        float2 ax_6 = make_float2(_abs_75, _abs_76);
                        float _abs_77;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_77) : "f"(v_3.x));
                        float _abs_78;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_78) : "f"(v_3.y));
                        float2 av_6 = make_float2(_abs_77, _abs_78);
                        float _rcp_79 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_2, d1_2, d1_2), dw_2).x);
                        float _rcp_80 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_2, d1_2, d1_2), dw_2).y);
                        float2 r_6 = make_float2(_rcp_79, _rcp_80);
                        float2 r_5 = r_6;
                        float2 near_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_5) : "l"(*(const unsigned long long*)&ax_6), "l"(*(const unsigned long long*)&d1_2));
                        float2 far_5 = fma_f32x2_rn_noftz(e_2, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_81;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_81) : "f"(near_5.x), "f"(far_5.x));
                        float _min_82;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_82) : "f"(near_5.y), "f"(far_5.y));
                        float2 bng_2 = make_float2(_min_81, _min_82);
                        float2 near_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_6) : "l"(*(const unsigned long long*)&av_6), "l"(*(const unsigned long long*)&dw_2));
                        float2 far_6 = fma_f32x2_rn_noftz(w_2, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_83;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_83) : "f"(near_6.x), "f"(far_6.x));
                        float _min_84;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_84) : "f"(near_6.y), "f"(far_6.y));
                        float2 lnu_2 = make_float2(_min_83, _min_84);
                        float2 _f32x2_mul_a_85 = mul_f32x2_noftz(bng_2, lnu_2);
                        float2 m_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_85), "l"(*(const unsigned long long*)&r_5));
                        float2 ns_2 = make_float2(((x_3.x < 0.0f) ? p_2.x : 1.0f), ((x_3.y < 0.0f) ? p_2.y : 1.0f));
                        gw[3] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_2, ns_2))) | sign_3;
                        float2 x_4 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4]));
                        float2 v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[4]));
                        unsigned int sign_4 = (gw[4] ^ uw[4]) & 2147516416u;
                        float _abs_86;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_86) : "f"(x_4.x));
                        float _abs_87;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_87) : "f"(x_4.y));
                        float2 ax_7 = make_float2(_abs_86, _abs_87);
                        float _abs_88;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_88) : "f"(v_4.x));
                        float _abs_89;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_89) : "f"(v_4.y));
                        float2 av_7 = make_float2(_abs_88, _abs_89);
                        float2 _f32x2_mul_b_90 = make_float2(k1, k1);
                        float2 te_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_3) : "l"(*(const unsigned long long*)&ax_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_90));
                        float2 _f32x2_mul_b_91 = make_float2(k2, k2);
                        float2 tw_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_3) : "l"(*(const unsigned long long*)&av_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_91));
                        float _exp2_92 = approx_exp2(te_3.x);
                        float _exp2_93 = approx_exp2(te_3.y);
                        float2 e_3 = make_float2(_exp2_92, _exp2_93);
                        float _exp2_94 = approx_exp2(tw_3.x);
                        float _exp2_95 = approx_exp2(tw_3.y);
                        float2 w_3 = make_float2(_exp2_94, _exp2_95);
                        float2 p_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_3) : "l"(*(const unsigned long long*)&e_3), "l"(*(const unsigned long long*)&e_3));
                        float2 d1_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_3);
                        float2 d2_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_3);
                        float2 dw_3 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_3);
                        float2 ng_3 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_3);
                        float2 nu_3 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_3);
                        float _abs_96;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_96) : "f"(x_4.x));
                        float _abs_97;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_97) : "f"(x_4.y));
                        float2 ax_8 = make_float2(_abs_96, _abs_97);
                        float _abs_98;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_98) : "f"(v_4.x));
                        float _abs_99;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_99) : "f"(v_4.y));
                        float2 av_8 = make_float2(_abs_98, _abs_99);
                        float _rcp_100 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_3, d1_3, d1_3), dw_3).x);
                        float _rcp_101 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_3, d1_3, d1_3), dw_3).y);
                        float2 r_8 = make_float2(_rcp_100, _rcp_101);
                        float2 r_7 = r_8;
                        float2 near_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_7) : "l"(*(const unsigned long long*)&ax_8), "l"(*(const unsigned long long*)&d1_3));
                        float2 far_7 = fma_f32x2_rn_noftz(e_3, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_102;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_102) : "f"(near_7.x), "f"(far_7.x));
                        float _min_103;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_103) : "f"(near_7.y), "f"(far_7.y));
                        float2 bng_3 = make_float2(_min_102, _min_103);
                        float2 near_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_8) : "l"(*(const unsigned long long*)&av_8), "l"(*(const unsigned long long*)&dw_3));
                        float2 far_8 = fma_f32x2_rn_noftz(w_3, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_104;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_104) : "f"(near_8.x), "f"(far_8.x));
                        float _min_105;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_105) : "f"(near_8.y), "f"(far_8.y));
                        float2 lnu_3 = make_float2(_min_104, _min_105);
                        float2 _f32x2_mul_a_106 = mul_f32x2_noftz(bng_3, lnu_3);
                        float2 m_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_106), "l"(*(const unsigned long long*)&r_7));
                        float2 ns_3 = make_float2(((x_4.x < 0.0f) ? p_3.x : 1.0f), ((x_4.y < 0.0f) ? p_3.y : 1.0f));
                        gw[4] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_3, ns_3))) | sign_4;
                        float2 x_5 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[5]));
                        float2 v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[5]));
                        unsigned int sign_5 = (gw[5] ^ uw[5]) & 2147516416u;
                        float _abs_107;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_107) : "f"(x_5.x));
                        float _abs_108;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_108) : "f"(x_5.y));
                        float2 ax_9 = make_float2(_abs_107, _abs_108);
                        float _abs_109;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_109) : "f"(v_5.x));
                        float _abs_110;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_110) : "f"(v_5.y));
                        float2 av_9 = make_float2(_abs_109, _abs_110);
                        float2 _f32x2_mul_b_111 = make_float2(k1, k1);
                        float2 te_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_4) : "l"(*(const unsigned long long*)&ax_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_111));
                        float2 _f32x2_mul_b_112 = make_float2(k2, k2);
                        float2 tw_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_4) : "l"(*(const unsigned long long*)&av_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_112));
                        float _exp2_113 = approx_exp2(te_4.x);
                        float _exp2_114 = approx_exp2(te_4.y);
                        float2 e_4 = make_float2(_exp2_113, _exp2_114);
                        float _exp2_115 = approx_exp2(tw_4.x);
                        float _exp2_116 = approx_exp2(tw_4.y);
                        float2 w_4 = make_float2(_exp2_115, _exp2_116);
                        float2 p_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_4) : "l"(*(const unsigned long long*)&e_4), "l"(*(const unsigned long long*)&e_4));
                        float2 d1_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_4);
                        float2 d2_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_4);
                        float2 dw_4 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_4);
                        float2 ng_4 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_4);
                        float2 nu_4 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_4);
                        float _abs_117;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_117) : "f"(x_5.x));
                        float _abs_118;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_118) : "f"(x_5.y));
                        float2 ax_10 = make_float2(_abs_117, _abs_118);
                        float _abs_119;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_119) : "f"(v_5.x));
                        float _abs_120;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_120) : "f"(v_5.y));
                        float2 av_10 = make_float2(_abs_119, _abs_120);
                        float _rcp_121 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_4, d1_4, d1_4), dw_4).x);
                        float _rcp_122 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_4, d1_4, d1_4), dw_4).y);
                        float2 r_10 = make_float2(_rcp_121, _rcp_122);
                        float2 r_9 = r_10;
                        float2 near_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_9) : "l"(*(const unsigned long long*)&ax_10), "l"(*(const unsigned long long*)&d1_4));
                        float2 far_9 = fma_f32x2_rn_noftz(e_4, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_123;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_123) : "f"(near_9.x), "f"(far_9.x));
                        float _min_124;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_124) : "f"(near_9.y), "f"(far_9.y));
                        float2 bng_4 = make_float2(_min_123, _min_124);
                        float2 near_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_10) : "l"(*(const unsigned long long*)&av_10), "l"(*(const unsigned long long*)&dw_4));
                        float2 far_10 = fma_f32x2_rn_noftz(w_4, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_125;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_125) : "f"(near_10.x), "f"(far_10.x));
                        float _min_126;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_126) : "f"(near_10.y), "f"(far_10.y));
                        float2 lnu_4 = make_float2(_min_125, _min_126);
                        float2 _f32x2_mul_a_127 = mul_f32x2_noftz(bng_4, lnu_4);
                        float2 m_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_127), "l"(*(const unsigned long long*)&r_9));
                        float2 ns_4 = make_float2(((x_5.x < 0.0f) ? p_4.x : 1.0f), ((x_5.y < 0.0f) ? p_4.y : 1.0f));
                        gw[5] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_4, ns_4))) | sign_5;
                        float2 x_6 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[6]));
                        float2 v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[6]));
                        unsigned int sign_6 = (gw[6] ^ uw[6]) & 2147516416u;
                        float _abs_128;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_128) : "f"(x_6.x));
                        float _abs_129;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_129) : "f"(x_6.y));
                        float2 ax_11 = make_float2(_abs_128, _abs_129);
                        float _abs_130;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_130) : "f"(v_6.x));
                        float _abs_131;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_131) : "f"(v_6.y));
                        float2 av_11 = make_float2(_abs_130, _abs_131);
                        float2 _f32x2_mul_b_132 = make_float2(k1, k1);
                        float2 te_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_5) : "l"(*(const unsigned long long*)&ax_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_132));
                        float2 _f32x2_mul_b_133 = make_float2(k2, k2);
                        float2 tw_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_5) : "l"(*(const unsigned long long*)&av_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_133));
                        float _exp2_134 = approx_exp2(te_5.x);
                        float _exp2_135 = approx_exp2(te_5.y);
                        float2 e_5 = make_float2(_exp2_134, _exp2_135);
                        float _exp2_136 = approx_exp2(tw_5.x);
                        float _exp2_137 = approx_exp2(tw_5.y);
                        float2 w_5 = make_float2(_exp2_136, _exp2_137);
                        float2 p_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_5) : "l"(*(const unsigned long long*)&e_5), "l"(*(const unsigned long long*)&e_5));
                        float2 d1_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_5);
                        float2 d2_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_5);
                        float2 dw_5 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_5);
                        float2 ng_5 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_5);
                        float2 nu_5 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_5);
                        float _abs_138;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_138) : "f"(x_6.x));
                        float _abs_139;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_139) : "f"(x_6.y));
                        float2 ax_12 = make_float2(_abs_138, _abs_139);
                        float _abs_140;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_140) : "f"(v_6.x));
                        float _abs_141;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_141) : "f"(v_6.y));
                        float2 av_12 = make_float2(_abs_140, _abs_141);
                        float _rcp_142 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_5, d1_5, d1_5), dw_5).x);
                        float _rcp_143 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_5, d1_5, d1_5), dw_5).y);
                        float2 r_12 = make_float2(_rcp_142, _rcp_143);
                        float2 r_11 = r_12;
                        float2 near_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_11) : "l"(*(const unsigned long long*)&ax_12), "l"(*(const unsigned long long*)&d1_5));
                        float2 far_11 = fma_f32x2_rn_noftz(e_5, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_144;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_144) : "f"(near_11.x), "f"(far_11.x));
                        float _min_145;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_145) : "f"(near_11.y), "f"(far_11.y));
                        float2 bng_5 = make_float2(_min_144, _min_145);
                        float2 near_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_12) : "l"(*(const unsigned long long*)&av_12), "l"(*(const unsigned long long*)&dw_5));
                        float2 far_12 = fma_f32x2_rn_noftz(w_5, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_146;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_146) : "f"(near_12.x), "f"(far_12.x));
                        float _min_147;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_147) : "f"(near_12.y), "f"(far_12.y));
                        float2 lnu_5 = make_float2(_min_146, _min_147);
                        float2 _f32x2_mul_a_148 = mul_f32x2_noftz(bng_5, lnu_5);
                        float2 m_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_148), "l"(*(const unsigned long long*)&r_11));
                        float2 ns_5 = make_float2(((x_6.x < 0.0f) ? p_5.x : 1.0f), ((x_6.y < 0.0f) ? p_5.y : 1.0f));
                        gw[6] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_5, ns_5))) | sign_6;
                        float2 x_7 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[7]));
                        float2 v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[7]));
                        unsigned int sign_7 = (gw[7] ^ uw[7]) & 2147516416u;
                        float _abs_149;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_149) : "f"(x_7.x));
                        float _abs_150;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_150) : "f"(x_7.y));
                        float2 ax_13 = make_float2(_abs_149, _abs_150);
                        float _abs_151;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_151) : "f"(v_7.x));
                        float _abs_152;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_152) : "f"(v_7.y));
                        float2 av_13 = make_float2(_abs_151, _abs_152);
                        float2 _f32x2_mul_b_153 = make_float2(k1, k1);
                        float2 te_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_6) : "l"(*(const unsigned long long*)&ax_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_153));
                        float2 _f32x2_mul_b_154 = make_float2(k2, k2);
                        float2 tw_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_6) : "l"(*(const unsigned long long*)&av_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_154));
                        float _exp2_155 = approx_exp2(te_6.x);
                        float _exp2_156 = approx_exp2(te_6.y);
                        float2 e_6 = make_float2(_exp2_155, _exp2_156);
                        float _exp2_157 = approx_exp2(tw_6.x);
                        float _exp2_158 = approx_exp2(tw_6.y);
                        float2 w_6 = make_float2(_exp2_157, _exp2_158);
                        float2 p_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&p_6) : "l"(*(const unsigned long long*)&e_6), "l"(*(const unsigned long long*)&e_6));
                        float2 d1_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_6);
                        float2 d2_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_6);
                        float2 dw_6 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_6);
                        float2 ng_6 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_6);
                        float2 nu_6 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_6);
                        float _abs_159;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_159) : "f"(x_7.x));
                        float _abs_160;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_160) : "f"(x_7.y));
                        float2 ax_14 = make_float2(_abs_159, _abs_160);
                        float _abs_161;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_161) : "f"(v_7.x));
                        float _abs_162;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_162) : "f"(v_7.y));
                        float2 av_14 = make_float2(_abs_161, _abs_162);
                        float _rcp_163 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_6, d1_6, d1_6), dw_6).x);
                        float _rcp_164 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_6, d1_6, d1_6), dw_6).y);
                        float2 r_14 = make_float2(_rcp_163, _rcp_164);
                        float2 r_13 = r_14;
                        float2 near_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_13) : "l"(*(const unsigned long long*)&ax_14), "l"(*(const unsigned long long*)&d1_6));
                        float2 far_13 = fma_f32x2_rn_noftz(e_6, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_165;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_165) : "f"(near_13.x), "f"(far_13.x));
                        float _min_166;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_166) : "f"(near_13.y), "f"(far_13.y));
                        float2 bng_6 = make_float2(_min_165, _min_166);
                        float2 near_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_14) : "l"(*(const unsigned long long*)&av_14), "l"(*(const unsigned long long*)&dw_6));
                        float2 far_14 = fma_f32x2_rn_noftz(w_6, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_167;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_167) : "f"(near_14.x), "f"(far_14.x));
                        float _min_168;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_168) : "f"(near_14.y), "f"(far_14.y));
                        float2 lnu_6 = make_float2(_min_167, _min_168);
                        float2 _f32x2_mul_a_169 = mul_f32x2_noftz(bng_6, lnu_6);
                        float2 m_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_169), "l"(*(const unsigned long long*)&r_13));
                        float2 ns_6 = make_float2(((x_7.x < 0.0f) ? p_6.x : 1.0f), ((x_7.y < 0.0f) ? p_6.y : 1.0f));
                        gw[7] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_6, ns_6))) | sign_7;
                        if (global_row < rows) {
                            if (mis_h == 0) {
                                {
                                    const unsigned* _raw_stv8_170 = reinterpret_cast<const unsigned*>(gw);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(h_out + (hoff + (long long)(k * 16)))), "r"(_raw_stv8_170[0]), "r"(_raw_stv8_170[1]), "r"(_raw_stv8_170[2]), "r"(_raw_stv8_170[3]), "r"(_raw_stv8_170[4]), "r"(_raw_stv8_170[5]), "r"(_raw_stv8_170[6]), "r"(_raw_stv8_170[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(h_out + (hoff + (long long)(k * 16)))[0] = reinterpret_cast<int4*>(gw)[0];
                                reinterpret_cast<int4*>(h_out + (hoff + (long long)(k * 16) + 8ll))[0] = reinterpret_cast<int4*>(gw + (4))[0];
                            }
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
                    int off_n_2 = bid_n_2 * 128;
                    int global_row_1 = off_m_2 + local_row;
                    int gate_addr_1 = taddr + (unsigned int)(epi_warp * 32 << 16) + epi_stage * 256 + 0 + (unsigned int)gate_tmem_col0;
                    int up_addr_1 = taddr + (unsigned int)(epi_warp * 32 << 16) + epi_stage * 256 + 0 + (unsigned int)up_tmem_col0;
                    long long col_1 = (long long)(off_n_2 + slice_col0);
                    long long row_1 = (long long)global_row_1;
                    long long hoff_1 = row_1 * h_stride + col_1;
                    int mis_h_1 = (int)((unsigned long long)(h_out + hoff_1) & 31ull);
                    long long goff_1 = row_1 * gate_stride + col_1;
                    long long uoff_1 = row_1 * up_stride + col_1;
                    int mis_g_1 = (int)((unsigned long long)(gate_out + goff_1) & 31ull);
                    int mis_u_1 = (int)((unsigned long long)(up_out + uoff_1) & 31ull);
                    mbarrier_wait(mainloop_done_addr + (epi_stage) * 8, _phase_mainloop_done);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    alignas(8) unsigned int gw_1[8];
                    alignas(8) unsigned int uw_1[8];
                    #pragma unroll 1
                    for (int k_1 = 0; k_1 < 4; k_1++) {
                        alignas(8) float acc_1[16];
                        tmem_ld_x16(&acc_1[0], gate_addr_1 + k_1 * 16);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_1[_lp*2 + 0], acc_1[_lp*2+1 + 0]));
                            gw_1[_lp] = *(uint32_t*)&_bf2;
                        }
                        alignas(8) float acc_1_1[16];
                        tmem_ld_x16(&acc_1_1[0], up_addr_1 + k_1 * 16);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_1_1[_lp*2 + 0], acc_1_1[_lp*2+1 + 0]));
                            uw_1[_lp] = *(uint32_t*)&_bf2;
                        }
                        if (global_row_1 < rows) {
                            if (store_gu != 0) {
                                if (mis_g_1 == 0) {
                                    {
                                        const unsigned* _raw_stv8_171 = reinterpret_cast<const unsigned*>(gw_1);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(gate_out + (goff_1 + (long long)(k_1 * 16)))), "r"(_raw_stv8_171[0]), "r"(_raw_stv8_171[1]), "r"(_raw_stv8_171[2]), "r"(_raw_stv8_171[3]), "r"(_raw_stv8_171[4]), "r"(_raw_stv8_171[5]), "r"(_raw_stv8_171[6]), "r"(_raw_stv8_171[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(gate_out + (goff_1 + (long long)(k_1 * 16)))[0] = reinterpret_cast<int4*>(gw_1)[0];
                                    reinterpret_cast<int4*>(gate_out + (goff_1 + (long long)(k_1 * 16) + 8ll))[0] = reinterpret_cast<int4*>(gw_1 + (4))[0];
                                }
                                if (mis_u_1 == 0) {
                                    {
                                        const unsigned* _raw_stv8_172 = reinterpret_cast<const unsigned*>(uw_1);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(up_out + (uoff_1 + (long long)(k_1 * 16)))), "r"(_raw_stv8_172[0]), "r"(_raw_stv8_172[1]), "r"(_raw_stv8_172[2]), "r"(_raw_stv8_172[3]), "r"(_raw_stv8_172[4]), "r"(_raw_stv8_172[5]), "r"(_raw_stv8_172[6]), "r"(_raw_stv8_172[7]) : "memory");
                                    }
                                } else {
                                    reinterpret_cast<int4*>(up_out + (uoff_1 + (long long)(k_1 * 16)))[0] = reinterpret_cast<int4*>(uw_1)[0];
                                    reinterpret_cast<int4*>(up_out + (uoff_1 + (long long)(k_1 * 16) + 8ll))[0] = reinterpret_cast<int4*>(uw_1 + (4))[0];
                                }
                            }
                        }
                        float2 x_8 = cake_bf16x2_to_f32x2(__as_bf16x2(gw_1[0]));
                        float2 v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(uw_1[0]));
                        unsigned int sign_8 = (gw_1[0] ^ uw_1[0]) & 2147516416u;
                        float _abs_173;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_173) : "f"(x_8.x));
                        float _abs_174;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_174) : "f"(x_8.y));
                        float2 ax_15 = make_float2(_abs_173, _abs_174);
                        float _abs_175;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_175) : "f"(v_8.x));
                        float _abs_176;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_176) : "f"(v_8.y));
                        float2 av_15 = make_float2(_abs_175, _abs_176);
                        float2 _f32x2_mul_b_177 = make_float2(k1, k1);
                        float2 te_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_7) : "l"(*(const unsigned long long*)&ax_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_177));
                        float2 _f32x2_mul_b_178 = make_float2(k2, k2);
                        float2 tw_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_7) : "l"(*(const unsigned long long*)&av_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_178));
                        float _exp2_179 = approx_exp2(te_7.x);
                        float _exp2_180 = approx_exp2(te_7.y);
                        float2 e_7 = make_float2(_exp2_179, _exp2_180);
                        float _exp2_181 = approx_exp2(tw_7.x);
                        float _exp2_182 = approx_exp2(tw_7.y);
                        float2 w_7 = make_float2(_exp2_181, _exp2_182);
                        float2 _f32x2_mul_b_183 = make_float2(-1.442695f, -1.442695f);
                        float2 tp;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp) : "l"(*(const unsigned long long*)&ax_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_183));
                        float _exp2_184 = approx_exp2_noftz(tp.x);
                        float _exp2_185 = approx_exp2_noftz(tp.y);
                        float2 p_7 = make_float2(_exp2_184, _exp2_185);
                        float2 d1_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_7);
                        float2 d2_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_7);
                        float2 dw_7 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_7);
                        float2 ng_7 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_7);
                        float2 nu_7 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_7);
                        float _abs_186;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_186) : "f"(x_8.x));
                        float _abs_187;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_187) : "f"(x_8.y));
                        float2 ax_16 = make_float2(_abs_186, _abs_187);
                        float _abs_188;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_188) : "f"(v_8.x));
                        float _abs_189;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_189) : "f"(v_8.y));
                        float2 av_16 = make_float2(_abs_188, _abs_189);
                        float _rcp_190 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7, d1_7, d1_7), dw_7).x);
                        float _rcp_191 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7, d1_7, d1_7), dw_7).y);
                        float2 r_15 = make_float2(_rcp_190, _rcp_191);
                        float2 r_16 = r_15;
                        float2 near_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_15) : "l"(*(const unsigned long long*)&ax_16), "l"(*(const unsigned long long*)&d1_7));
                        float2 far_15 = fma_f32x2_rn_noftz(e_7, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_192;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_192) : "f"(near_15.x), "f"(far_15.x));
                        float _min_193;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_193) : "f"(near_15.y), "f"(far_15.y));
                        float2 bng_7 = make_float2(_min_192, _min_193);
                        float2 near_15_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_15_1) : "l"(*(const unsigned long long*)&av_16), "l"(*(const unsigned long long*)&dw_7));
                        float2 far_15_1 = fma_f32x2_rn_noftz(w_7, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_194;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_194) : "f"(near_15_1.x), "f"(far_15_1.x));
                        float _min_195;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_195) : "f"(near_15_1.y), "f"(far_15_1.y));
                        float2 lnu_7 = make_float2(_min_194, _min_195);
                        float2 _f32x2_mul_a_196 = mul_f32x2_noftz(bng_7, lnu_7);
                        float2 m_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_196), "l"(*(const unsigned long long*)&r_16));
                        float2 ns_7 = make_float2(((x_8.x < 0.0f) ? p_7.x : 1.0f), ((x_8.y < 0.0f) ? p_7.y : 1.0f));
                        gw_1[0] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_7, ns_7))) | sign_8;
                        float2 x_9 = cake_bf16x2_to_f32x2(__as_bf16x2(gw_1[1]));
                        float2 v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(uw_1[1]));
                        unsigned int sign_9 = (gw_1[1] ^ uw_1[1]) & 2147516416u;
                        float _abs_197;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_197) : "f"(x_9.x));
                        float _abs_198;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_198) : "f"(x_9.y));
                        float2 ax_16_1 = make_float2(_abs_197, _abs_198);
                        float _abs_199;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_199) : "f"(v_9.x));
                        float _abs_200;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_200) : "f"(v_9.y));
                        float2 av_16_1 = make_float2(_abs_199, _abs_200);
                        float2 _f32x2_mul_b_201 = make_float2(k1, k1);
                        float2 te_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_7_1) : "l"(*(const unsigned long long*)&ax_16_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_201));
                        float2 _f32x2_mul_b_202 = make_float2(k2, k2);
                        float2 tw_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_7_1) : "l"(*(const unsigned long long*)&av_16_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_202));
                        float _exp2_203 = approx_exp2(te_7_1.x);
                        float _exp2_204 = approx_exp2(te_7_1.y);
                        float2 e_7_1 = make_float2(_exp2_203, _exp2_204);
                        float _exp2_205 = approx_exp2(tw_7_1.x);
                        float _exp2_206 = approx_exp2(tw_7_1.y);
                        float2 w_7_1 = make_float2(_exp2_205, _exp2_206);
                        float2 _f32x2_mul_b_207 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_0) : "l"(*(const unsigned long long*)&ax_16_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_207));
                        float _exp2_208 = approx_exp2_noftz(tp_0.x);
                        float _exp2_209 = approx_exp2_noftz(tp_0.y);
                        float2 p_7_1 = make_float2(_exp2_208, _exp2_209);
                        float2 d1_7_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_7_1);
                        float2 d2_7_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_7_1);
                        float2 dw_7_1 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_7_1);
                        float2 ng_7_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_7_1);
                        float2 nu_7_1 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_7_1);
                        float _abs_210;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_210) : "f"(x_9.x));
                        float _abs_211;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_211) : "f"(x_9.y));
                        float2 ax_17 = make_float2(_abs_210, _abs_211);
                        float _abs_212;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_212) : "f"(v_9.x));
                        float _abs_213;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_213) : "f"(v_9.y));
                        float2 av_17 = make_float2(_abs_212, _abs_213);
                        float _rcp_214 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7_1, d1_7_1, d1_7_1), dw_7_1).x);
                        float _rcp_215 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_7_1, d1_7_1, d1_7_1), dw_7_1).y);
                        float2 r_17 = make_float2(_rcp_214, _rcp_215);
                        float2 r_16_1 = r_17;
                        float2 near_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_16) : "l"(*(const unsigned long long*)&ax_17), "l"(*(const unsigned long long*)&d1_7_1));
                        float2 far_16 = fma_f32x2_rn_noftz(e_7_1, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_216;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_216) : "f"(near_16.x), "f"(far_16.x));
                        float _min_217;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_217) : "f"(near_16.y), "f"(far_16.y));
                        float2 bng_7_1 = make_float2(_min_216, _min_217);
                        float2 near_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_17) : "l"(*(const unsigned long long*)&av_17), "l"(*(const unsigned long long*)&dw_7_1));
                        float2 far_17 = fma_f32x2_rn_noftz(w_7_1, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_218;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_218) : "f"(near_17.x), "f"(far_17.x));
                        float _min_219;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_219) : "f"(near_17.y), "f"(far_17.y));
                        float2 lnu_7_1 = make_float2(_min_218, _min_219);
                        float2 _f32x2_mul_a_220 = mul_f32x2_noftz(bng_7_1, lnu_7_1);
                        float2 m_7_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_7_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_220), "l"(*(const unsigned long long*)&r_16_1));
                        float2 ns_7_1 = make_float2(((x_9.x < 0.0f) ? p_7_1.x : 1.0f), ((x_9.y < 0.0f) ? p_7_1.y : 1.0f));
                        gw_1[1] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_7_1, ns_7_1))) | sign_9;
                        float2 x_10 = cake_bf16x2_to_f32x2(__as_bf16x2(gw_1[2]));
                        float2 v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(uw_1[2]));
                        unsigned int sign_10 = (gw_1[2] ^ uw_1[2]) & 2147516416u;
                        float _abs_221;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_221) : "f"(x_10.x));
                        float _abs_222;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_222) : "f"(x_10.y));
                        float2 ax_18 = make_float2(_abs_221, _abs_222);
                        float _abs_223;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_223) : "f"(v_10.x));
                        float _abs_224;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_224) : "f"(v_10.y));
                        float2 av_18 = make_float2(_abs_223, _abs_224);
                        float2 _f32x2_mul_b_225 = make_float2(k1, k1);
                        float2 te_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_8) : "l"(*(const unsigned long long*)&ax_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_225));
                        float2 _f32x2_mul_b_226 = make_float2(k2, k2);
                        float2 tw_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_8) : "l"(*(const unsigned long long*)&av_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_226));
                        float _exp2_227 = approx_exp2(te_8.x);
                        float _exp2_228 = approx_exp2(te_8.y);
                        float2 e_8 = make_float2(_exp2_227, _exp2_228);
                        float _exp2_229 = approx_exp2(tw_8.x);
                        float _exp2_230 = approx_exp2(tw_8.y);
                        float2 w_8 = make_float2(_exp2_229, _exp2_230);
                        float2 _f32x2_mul_b_231 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_1) : "l"(*(const unsigned long long*)&ax_18), "l"(*(const unsigned long long*)&_f32x2_mul_b_231));
                        float _exp2_232 = approx_exp2_noftz(tp_1.x);
                        float _exp2_233 = approx_exp2_noftz(tp_1.y);
                        float2 p_8 = make_float2(_exp2_232, _exp2_233);
                        float2 d1_8 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_8);
                        float2 d2_8 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_8);
                        float2 dw_8 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_8);
                        float2 ng_8 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_8);
                        float2 nu_8 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_8);
                        float _abs_234;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_234) : "f"(x_10.x));
                        float _abs_235;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_235) : "f"(x_10.y));
                        float2 ax_19 = make_float2(_abs_234, _abs_235);
                        float _abs_236;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_236) : "f"(v_10.x));
                        float _abs_237;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_237) : "f"(v_10.y));
                        float2 av_19 = make_float2(_abs_236, _abs_237);
                        float _rcp_238 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_8, d1_8, d1_8), dw_8).x);
                        float _rcp_239 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_8, d1_8, d1_8), dw_8).y);
                        float2 r_19 = make_float2(_rcp_238, _rcp_239);
                        float2 r_18 = r_19;
                        float2 near_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_18) : "l"(*(const unsigned long long*)&ax_19), "l"(*(const unsigned long long*)&d1_8));
                        float2 far_18 = fma_f32x2_rn_noftz(e_8, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_240;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_240) : "f"(near_18.x), "f"(far_18.x));
                        float _min_241;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_241) : "f"(near_18.y), "f"(far_18.y));
                        float2 bng_8 = make_float2(_min_240, _min_241);
                        float2 near_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_19) : "l"(*(const unsigned long long*)&av_19), "l"(*(const unsigned long long*)&dw_8));
                        float2 far_19 = fma_f32x2_rn_noftz(w_8, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_242;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_242) : "f"(near_19.x), "f"(far_19.x));
                        float _min_243;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_243) : "f"(near_19.y), "f"(far_19.y));
                        float2 lnu_8 = make_float2(_min_242, _min_243);
                        float2 _f32x2_mul_a_244 = mul_f32x2_noftz(bng_8, lnu_8);
                        float2 m_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_244), "l"(*(const unsigned long long*)&r_18));
                        float2 ns_8 = make_float2(((x_10.x < 0.0f) ? p_8.x : 1.0f), ((x_10.y < 0.0f) ? p_8.y : 1.0f));
                        gw_1[2] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_8, ns_8))) | sign_10;
                        float2 x_11 = cake_bf16x2_to_f32x2(__as_bf16x2(gw_1[3]));
                        float2 v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(uw_1[3]));
                        unsigned int sign_11 = (gw_1[3] ^ uw_1[3]) & 2147516416u;
                        float _abs_245;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_245) : "f"(x_11.x));
                        float _abs_246;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_246) : "f"(x_11.y));
                        float2 ax_20 = make_float2(_abs_245, _abs_246);
                        float _abs_247;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_247) : "f"(v_11.x));
                        float _abs_248;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_248) : "f"(v_11.y));
                        float2 av_20 = make_float2(_abs_247, _abs_248);
                        float2 _f32x2_mul_b_249 = make_float2(k1, k1);
                        float2 te_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_9) : "l"(*(const unsigned long long*)&ax_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_249));
                        float2 _f32x2_mul_b_250 = make_float2(k2, k2);
                        float2 tw_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_9) : "l"(*(const unsigned long long*)&av_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_250));
                        float _exp2_251 = approx_exp2(te_9.x);
                        float _exp2_252 = approx_exp2(te_9.y);
                        float2 e_9 = make_float2(_exp2_251, _exp2_252);
                        float _exp2_253 = approx_exp2(tw_9.x);
                        float _exp2_254 = approx_exp2(tw_9.y);
                        float2 w_9 = make_float2(_exp2_253, _exp2_254);
                        float2 _f32x2_mul_b_255 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_2) : "l"(*(const unsigned long long*)&ax_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_255));
                        float _exp2_256 = approx_exp2_noftz(tp_2.x);
                        float _exp2_257 = approx_exp2_noftz(tp_2.y);
                        float2 p_9 = make_float2(_exp2_256, _exp2_257);
                        float2 d1_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_9);
                        float2 d2_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_9);
                        float2 dw_9 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_9);
                        float2 ng_9 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_9);
                        float2 nu_9 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_9);
                        float _abs_258;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_258) : "f"(x_11.x));
                        float _abs_259;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_259) : "f"(x_11.y));
                        float2 ax_21 = make_float2(_abs_258, _abs_259);
                        float _abs_260;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_260) : "f"(v_11.x));
                        float _abs_261;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_261) : "f"(v_11.y));
                        float2 av_21 = make_float2(_abs_260, _abs_261);
                        float _rcp_262 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_9, d1_9, d1_9), dw_9).x);
                        float _rcp_263 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_9, d1_9, d1_9), dw_9).y);
                        float2 r_21 = make_float2(_rcp_262, _rcp_263);
                        float2 r_20 = r_21;
                        float2 near_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_20) : "l"(*(const unsigned long long*)&ax_21), "l"(*(const unsigned long long*)&d1_9));
                        float2 far_20 = fma_f32x2_rn_noftz(e_9, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_264;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_264) : "f"(near_20.x), "f"(far_20.x));
                        float _min_265;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_265) : "f"(near_20.y), "f"(far_20.y));
                        float2 bng_9 = make_float2(_min_264, _min_265);
                        float2 near_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_21) : "l"(*(const unsigned long long*)&av_21), "l"(*(const unsigned long long*)&dw_9));
                        float2 far_21 = fma_f32x2_rn_noftz(w_9, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_266;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_266) : "f"(near_21.x), "f"(far_21.x));
                        float _min_267;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_267) : "f"(near_21.y), "f"(far_21.y));
                        float2 lnu_9 = make_float2(_min_266, _min_267);
                        float2 _f32x2_mul_a_268 = mul_f32x2_noftz(bng_9, lnu_9);
                        float2 m_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_268), "l"(*(const unsigned long long*)&r_20));
                        float2 ns_9 = make_float2(((x_11.x < 0.0f) ? p_9.x : 1.0f), ((x_11.y < 0.0f) ? p_9.y : 1.0f));
                        gw_1[3] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_9, ns_9))) | sign_11;
                        float2 x_12 = cake_bf16x2_to_f32x2(__as_bf16x2(gw_1[4]));
                        float2 v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(uw_1[4]));
                        unsigned int sign_12 = (gw_1[4] ^ uw_1[4]) & 2147516416u;
                        float _abs_269;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_269) : "f"(x_12.x));
                        float _abs_270;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_270) : "f"(x_12.y));
                        float2 ax_22 = make_float2(_abs_269, _abs_270);
                        float _abs_271;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_271) : "f"(v_12.x));
                        float _abs_272;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_272) : "f"(v_12.y));
                        float2 av_22 = make_float2(_abs_271, _abs_272);
                        float2 _f32x2_mul_b_273 = make_float2(k1, k1);
                        float2 te_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_10) : "l"(*(const unsigned long long*)&ax_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_273));
                        float2 _f32x2_mul_b_274 = make_float2(k2, k2);
                        float2 tw_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_10) : "l"(*(const unsigned long long*)&av_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_274));
                        float _exp2_275 = approx_exp2(te_10.x);
                        float _exp2_276 = approx_exp2(te_10.y);
                        float2 e_10 = make_float2(_exp2_275, _exp2_276);
                        float _exp2_277 = approx_exp2(tw_10.x);
                        float _exp2_278 = approx_exp2(tw_10.y);
                        float2 w_10 = make_float2(_exp2_277, _exp2_278);
                        float2 _f32x2_mul_b_279 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_3) : "l"(*(const unsigned long long*)&ax_22), "l"(*(const unsigned long long*)&_f32x2_mul_b_279));
                        float _exp2_280 = approx_exp2_noftz(tp_3.x);
                        float _exp2_281 = approx_exp2_noftz(tp_3.y);
                        float2 p_10 = make_float2(_exp2_280, _exp2_281);
                        float2 d1_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_10);
                        float2 d2_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_10);
                        float2 dw_10 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_10);
                        float2 ng_10 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_10);
                        float2 nu_10 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_10);
                        float _abs_282;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_282) : "f"(x_12.x));
                        float _abs_283;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_283) : "f"(x_12.y));
                        float2 ax_23 = make_float2(_abs_282, _abs_283);
                        float _abs_284;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_284) : "f"(v_12.x));
                        float _abs_285;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_285) : "f"(v_12.y));
                        float2 av_23 = make_float2(_abs_284, _abs_285);
                        float _rcp_286 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_10, d1_10, d1_10), dw_10).x);
                        float _rcp_287 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_10, d1_10, d1_10), dw_10).y);
                        float2 r_23 = make_float2(_rcp_286, _rcp_287);
                        float2 r_22 = r_23;
                        float2 near_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_22) : "l"(*(const unsigned long long*)&ax_23), "l"(*(const unsigned long long*)&d1_10));
                        float2 far_22 = fma_f32x2_rn_noftz(e_10, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_288;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_288) : "f"(near_22.x), "f"(far_22.x));
                        float _min_289;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_289) : "f"(near_22.y), "f"(far_22.y));
                        float2 bng_10 = make_float2(_min_288, _min_289);
                        float2 near_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_23) : "l"(*(const unsigned long long*)&av_23), "l"(*(const unsigned long long*)&dw_10));
                        float2 far_23 = fma_f32x2_rn_noftz(w_10, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_290;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_290) : "f"(near_23.x), "f"(far_23.x));
                        float _min_291;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_291) : "f"(near_23.y), "f"(far_23.y));
                        float2 lnu_10 = make_float2(_min_290, _min_291);
                        float2 _f32x2_mul_a_292 = mul_f32x2_noftz(bng_10, lnu_10);
                        float2 m_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_292), "l"(*(const unsigned long long*)&r_22));
                        float2 ns_10 = make_float2(((x_12.x < 0.0f) ? p_10.x : 1.0f), ((x_12.y < 0.0f) ? p_10.y : 1.0f));
                        gw_1[4] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_10, ns_10))) | sign_12;
                        float2 x_13 = cake_bf16x2_to_f32x2(__as_bf16x2(gw_1[5]));
                        float2 v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(uw_1[5]));
                        unsigned int sign_13 = (gw_1[5] ^ uw_1[5]) & 2147516416u;
                        float _abs_293;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_293) : "f"(x_13.x));
                        float _abs_294;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_294) : "f"(x_13.y));
                        float2 ax_24 = make_float2(_abs_293, _abs_294);
                        float _abs_295;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_295) : "f"(v_13.x));
                        float _abs_296;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_296) : "f"(v_13.y));
                        float2 av_24 = make_float2(_abs_295, _abs_296);
                        float2 _f32x2_mul_b_297 = make_float2(k1, k1);
                        float2 te_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_11) : "l"(*(const unsigned long long*)&ax_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_297));
                        float2 _f32x2_mul_b_298 = make_float2(k2, k2);
                        float2 tw_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_11) : "l"(*(const unsigned long long*)&av_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_298));
                        float _exp2_299 = approx_exp2(te_11.x);
                        float _exp2_300 = approx_exp2(te_11.y);
                        float2 e_11 = make_float2(_exp2_299, _exp2_300);
                        float _exp2_301 = approx_exp2(tw_11.x);
                        float _exp2_302 = approx_exp2(tw_11.y);
                        float2 w_11 = make_float2(_exp2_301, _exp2_302);
                        float2 _f32x2_mul_b_303 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_4) : "l"(*(const unsigned long long*)&ax_24), "l"(*(const unsigned long long*)&_f32x2_mul_b_303));
                        float _exp2_304 = approx_exp2_noftz(tp_4.x);
                        float _exp2_305 = approx_exp2_noftz(tp_4.y);
                        float2 p_11 = make_float2(_exp2_304, _exp2_305);
                        float2 d1_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_11);
                        float2 d2_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_11);
                        float2 dw_11 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_11);
                        float2 ng_11 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_11);
                        float2 nu_11 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_11);
                        float _abs_306;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_306) : "f"(x_13.x));
                        float _abs_307;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_307) : "f"(x_13.y));
                        float2 ax_25 = make_float2(_abs_306, _abs_307);
                        float _abs_308;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_308) : "f"(v_13.x));
                        float _abs_309;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_309) : "f"(v_13.y));
                        float2 av_25 = make_float2(_abs_308, _abs_309);
                        float _rcp_310 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_11, d1_11, d1_11), dw_11).x);
                        float _rcp_311 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_11, d1_11, d1_11), dw_11).y);
                        float2 r_25 = make_float2(_rcp_310, _rcp_311);
                        float2 r_24 = r_25;
                        float2 near_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_24) : "l"(*(const unsigned long long*)&ax_25), "l"(*(const unsigned long long*)&d1_11));
                        float2 far_24 = fma_f32x2_rn_noftz(e_11, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_312;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_312) : "f"(near_24.x), "f"(far_24.x));
                        float _min_313;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_313) : "f"(near_24.y), "f"(far_24.y));
                        float2 bng_11 = make_float2(_min_312, _min_313);
                        float2 near_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_25) : "l"(*(const unsigned long long*)&av_25), "l"(*(const unsigned long long*)&dw_11));
                        float2 far_25 = fma_f32x2_rn_noftz(w_11, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_314;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_314) : "f"(near_25.x), "f"(far_25.x));
                        float _min_315;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_315) : "f"(near_25.y), "f"(far_25.y));
                        float2 lnu_11 = make_float2(_min_314, _min_315);
                        float2 _f32x2_mul_a_316 = mul_f32x2_noftz(bng_11, lnu_11);
                        float2 m_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_316), "l"(*(const unsigned long long*)&r_24));
                        float2 ns_11 = make_float2(((x_13.x < 0.0f) ? p_11.x : 1.0f), ((x_13.y < 0.0f) ? p_11.y : 1.0f));
                        gw_1[5] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_11, ns_11))) | sign_13;
                        float2 x_14 = cake_bf16x2_to_f32x2(__as_bf16x2(gw_1[6]));
                        float2 v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(uw_1[6]));
                        unsigned int sign_14 = (gw_1[6] ^ uw_1[6]) & 2147516416u;
                        float _abs_317;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_317) : "f"(x_14.x));
                        float _abs_318;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_318) : "f"(x_14.y));
                        float2 ax_26 = make_float2(_abs_317, _abs_318);
                        float _abs_319;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_319) : "f"(v_14.x));
                        float _abs_320;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_320) : "f"(v_14.y));
                        float2 av_26 = make_float2(_abs_319, _abs_320);
                        float2 _f32x2_mul_b_321 = make_float2(k1, k1);
                        float2 te_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_12) : "l"(*(const unsigned long long*)&ax_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_321));
                        float2 _f32x2_mul_b_322 = make_float2(k2, k2);
                        float2 tw_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_12) : "l"(*(const unsigned long long*)&av_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_322));
                        float _exp2_323 = approx_exp2(te_12.x);
                        float _exp2_324 = approx_exp2(te_12.y);
                        float2 e_12 = make_float2(_exp2_323, _exp2_324);
                        float _exp2_325 = approx_exp2(tw_12.x);
                        float _exp2_326 = approx_exp2(tw_12.y);
                        float2 w_12 = make_float2(_exp2_325, _exp2_326);
                        float2 _f32x2_mul_b_327 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_5) : "l"(*(const unsigned long long*)&ax_26), "l"(*(const unsigned long long*)&_f32x2_mul_b_327));
                        float _exp2_328 = approx_exp2_noftz(tp_5.x);
                        float _exp2_329 = approx_exp2_noftz(tp_5.y);
                        float2 p_12 = make_float2(_exp2_328, _exp2_329);
                        float2 d1_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_12);
                        float2 d2_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_12);
                        float2 dw_12 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_12);
                        float2 ng_12 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_12);
                        float2 nu_12 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_12);
                        float _abs_330;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_330) : "f"(x_14.x));
                        float _abs_331;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_331) : "f"(x_14.y));
                        float2 ax_27 = make_float2(_abs_330, _abs_331);
                        float _abs_332;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_332) : "f"(v_14.x));
                        float _abs_333;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_333) : "f"(v_14.y));
                        float2 av_27 = make_float2(_abs_332, _abs_333);
                        float _rcp_334 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_12, d1_12, d1_12), dw_12).x);
                        float _rcp_335 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_12, d1_12, d1_12), dw_12).y);
                        float2 r_27 = make_float2(_rcp_334, _rcp_335);
                        float2 r_26 = r_27;
                        float2 near_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_26) : "l"(*(const unsigned long long*)&ax_27), "l"(*(const unsigned long long*)&d1_12));
                        float2 far_26 = fma_f32x2_rn_noftz(e_12, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_336;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_336) : "f"(near_26.x), "f"(far_26.x));
                        float _min_337;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_337) : "f"(near_26.y), "f"(far_26.y));
                        float2 bng_12 = make_float2(_min_336, _min_337);
                        float2 near_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_27) : "l"(*(const unsigned long long*)&av_27), "l"(*(const unsigned long long*)&dw_12));
                        float2 far_27 = fma_f32x2_rn_noftz(w_12, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_338;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_338) : "f"(near_27.x), "f"(far_27.x));
                        float _min_339;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_339) : "f"(near_27.y), "f"(far_27.y));
                        float2 lnu_12 = make_float2(_min_338, _min_339);
                        float2 _f32x2_mul_a_340 = mul_f32x2_noftz(bng_12, lnu_12);
                        float2 m_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_340), "l"(*(const unsigned long long*)&r_26));
                        float2 ns_12 = make_float2(((x_14.x < 0.0f) ? p_12.x : 1.0f), ((x_14.y < 0.0f) ? p_12.y : 1.0f));
                        gw_1[6] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_12, ns_12))) | sign_14;
                        float2 x_15 = cake_bf16x2_to_f32x2(__as_bf16x2(gw_1[7]));
                        float2 v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(uw_1[7]));
                        unsigned int sign_15 = (gw_1[7] ^ uw_1[7]) & 2147516416u;
                        float _abs_341;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_341) : "f"(x_15.x));
                        float _abs_342;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_342) : "f"(x_15.y));
                        float2 ax_28 = make_float2(_abs_341, _abs_342);
                        float _abs_343;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_343) : "f"(v_15.x));
                        float _abs_344;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_344) : "f"(v_15.y));
                        float2 av_28 = make_float2(_abs_343, _abs_344);
                        float2 _f32x2_mul_b_345 = make_float2(k1, k1);
                        float2 te_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&te_13) : "l"(*(const unsigned long long*)&ax_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_345));
                        float2 _f32x2_mul_b_346 = make_float2(k2, k2);
                        float2 tw_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tw_13) : "l"(*(const unsigned long long*)&av_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_346));
                        float _exp2_347 = approx_exp2(te_13.x);
                        float _exp2_348 = approx_exp2(te_13.y);
                        float2 e_13 = make_float2(_exp2_347, _exp2_348);
                        float _exp2_349 = approx_exp2(tw_13.x);
                        float _exp2_350 = approx_exp2(tw_13.y);
                        float2 w_13 = make_float2(_exp2_349, _exp2_350);
                        float2 _f32x2_mul_b_351 = make_float2(-1.442695f, -1.442695f);
                        float2 tp_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&tp_6) : "l"(*(const unsigned long long*)&ax_28), "l"(*(const unsigned long long*)&_f32x2_mul_b_351));
                        float _exp2_352 = approx_exp2_noftz(tp_6.x);
                        float _exp2_353 = approx_exp2_noftz(tp_6.y);
                        float2 p_13 = make_float2(_exp2_352, _exp2_353);
                        float2 d1_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), e_13);
                        float2 d2_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), p_13);
                        float2 dw_13 = add_f32x2_noftz(make_float2(1.0f, 1.0f), w_13);
                        float2 ng_13 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), e_13);
                        float2 nu_13 = sub_f32x2_noftz(make_float2(1.0f, 1.0f), w_13);
                        float _abs_354;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_354) : "f"(x_15.x));
                        float _abs_355;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_355) : "f"(x_15.y));
                        float2 ax_29 = make_float2(_abs_354, _abs_355);
                        float _abs_356;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_356) : "f"(v_15.x));
                        float _abs_357;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_357) : "f"(v_15.y));
                        float2 av_29 = make_float2(_abs_356, _abs_357);
                        float _rcp_358 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_13, d1_13, d1_13), dw_13).x);
                        float _rcp_359 = approx_rcp(mul_f32x2_noftz(fma_f32x2_rn_noftz(p_13, d1_13, d1_13), dw_13).y);
                        float2 r_29 = make_float2(_rcp_358, _rcp_359);
                        float2 r_28 = r_29;
                        float2 near_28;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_28) : "l"(*(const unsigned long long*)&ax_29), "l"(*(const unsigned long long*)&d1_13));
                        float2 far_28 = fma_f32x2_rn_noftz(e_13, make_float2(nb, nb), make_float2(ub, ub));
                        float _min_360;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_360) : "f"(near_28.x), "f"(far_28.x));
                        float _min_361;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_361) : "f"(near_28.y), "f"(far_28.y));
                        float2 bng_13 = make_float2(_min_360, _min_361);
                        float2 near_29;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&near_29) : "l"(*(const unsigned long long*)&av_29), "l"(*(const unsigned long long*)&dw_13));
                        float2 far_29 = fma_f32x2_rn_noftz(w_13, make_float2(nl, nl), make_float2(ul, ul));
                        float _min_362;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_362) : "f"(near_29.x), "f"(far_29.x));
                        float _min_363;
                        asm("min.f32 %0, %1, %2;" : "=f"(_min_363) : "f"(near_29.y), "f"(far_29.y));
                        float2 lnu_13 = make_float2(_min_362, _min_363);
                        float2 _f32x2_mul_a_364 = mul_f32x2_noftz(bng_13, lnu_13);
                        float2 m_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&m_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_364), "l"(*(const unsigned long long*)&r_28));
                        float2 ns_13 = make_float2(((x_15.x < 0.0f) ? p_13.x : 1.0f), ((x_15.y < 0.0f) ? p_13.y : 1.0f));
                        gw_1[7] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(m_13, ns_13))) | sign_15;
                        if (global_row_1 < rows) {
                            if (mis_h_1 == 0) {
                                {
                                    const unsigned* _raw_stv8_365 = reinterpret_cast<const unsigned*>(gw_1);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(h_out + (hoff_1 + (long long)(k_1 * 16)))), "r"(_raw_stv8_365[0]), "r"(_raw_stv8_365[1]), "r"(_raw_stv8_365[2]), "r"(_raw_stv8_365[3]), "r"(_raw_stv8_365[4]), "r"(_raw_stv8_365[5]), "r"(_raw_stv8_365[6]), "r"(_raw_stv8_365[7]) : "memory");
                                }
                            } else {
                                reinterpret_cast<int4*>(h_out + (hoff_1 + (long long)(k_1 * 16)))[0] = reinterpret_cast<int4*>(gw_1)[0];
                                reinterpret_cast<int4*>(h_out + (hoff_1 + (long long)(k_1 * 16) + 8ll))[0] = reinterpret_cast<int4*>(gw_1 + (4))[0];
                            }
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
