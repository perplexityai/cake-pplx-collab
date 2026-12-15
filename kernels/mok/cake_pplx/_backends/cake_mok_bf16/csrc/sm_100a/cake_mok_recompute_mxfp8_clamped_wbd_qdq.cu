/*
 * Copyright 2026 Cursor Research
 * Copyright (c) 2026 by FlashInfer team.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Derived from the Apache-2.0 Mixture of Kittens BF16 training kernels.
 * Modified: generated CUDA implementation and standalone TVM-FFI bindings.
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
struct CakeFastDivmod { int32_t divisor; uint32_t multiplier; uint32_t shift_right; };
static_assert(sizeof(CakeFastDivmod) == 12, "CakeFastDivmod CUDA ABI must be 12 bytes");
static_assert(alignof(CakeFastDivmod) == 4, "CakeFastDivmod CUDA ABI must be 4-byte aligned");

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


__device__ __forceinline__ void tcgen05_mma_mxf8_bs_cta2(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc,
    int sfa_taddr, int sfb_taddr, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale"
        " [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(sfa_taddr), "r"(sfb_taddr),
           "r"(enable_input_d));
}



__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4ULL;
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






__device__ __forceinline__ uint64_t make_sf_cp_desc_lo_sbo128(int lo) {
    const int SBO = 128;
    return (uint64_t)(uint32_t)lo
         | (desc_encode(SBO) << 32ULL)
         | (1ULL << 46ULL);
}


__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4_cta2(
    int taddr, uint64_t s_desc) {
    asm volatile(
        "tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"
        :: "r"(taddr), "l"(s_desc));
}







__device__ __forceinline__ void tma_store_2d(
    const void *tmap, int x, int y, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2}], [%3];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(smem_addr) : "memory");
}


__device__ __forceinline__ void tma_store_3d(
    const void *tmap, int x, int y, int z, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3}], [%4];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_addr) : "memory");
}


__device__ __forceinline__ void tma_store_5d(
    const void *tmap, int x, int y, int z, int w, int v, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.5d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3, %4, %5}], [%6];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(w), "r"(v), "r"(smem_addr) : "memory");
}


__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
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

__device__ __forceinline__ __nv_bfloat162 __as_bf16x2(unsigned int v) {
    __nv_bfloat162_raw raw;
    raw.x = static_cast<unsigned short>(v);
    raw.y = static_cast<unsigned short>(v >> 16);
    return __nv_bfloat162(raw);
}

__device__ __forceinline__ float2 cake_bf16x2_to_f32x2(__nv_bfloat162 v) {
    return __bfloat1622float2(v);
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_mok_recompute_mxfp8_clamped_wbd_qdq(const __grid_constant__ CUtensorMap x_shared, const __grid_constant__ CUtensorMap wg_shared, const __grid_constant__ CUtensorMap wu_shared, const __grid_constant__ CUtensorMap gate_shared_out, const __grid_constant__ CUtensorMap up_shared_out, const __grid_constant__ CUtensorMap gate_shared_in, const __grid_constant__ CUtensorMap up_shared_in, const __grid_constant__ CUtensorMap hidden_shared_out, const __grid_constant__ CUtensorMap x_q_store, const __grid_constant__ CUtensorMap x_sc_store, const __grid_constant__ CUtensorMap x_t_store, const __grid_constant__ CUtensorMap x_sc_t_store, const __grid_constant__ CUtensorMap x_q, const __grid_constant__ CUtensorMap x_sc, const __grid_constant__ CUtensorMap wg_q, const __grid_constant__ CUtensorMap wg_sc, const __grid_constant__ CUtensorMap wu_q, const __grid_constant__ CUtensorMap wu_sc, const __grid_constant__ CUtensorMap gate_routed_out, const __grid_constant__ CUtensorMap up_routed_out, const __grid_constant__ CUtensorMap gate_q_store, const __grid_constant__ CUtensorMap gate_sc_store, const __grid_constant__ CUtensorMap up_q_store, const __grid_constant__ CUtensorMap up_sc_store, const __grid_constant__ CUtensorMap gate_routed_in, const __grid_constant__ CUtensorMap up_routed_in, const __grid_constant__ CUtensorMap hidden_q_store, const __grid_constant__ CUtensorMap hidden_sc_store, const __grid_constant__ CUtensorMap hidden_t_store, const __grid_constant__ CUtensorMap hidden_sc_t_store, unsigned long long* __restrict__ x_peers, int* __restrict__ schedule_rank, int* __restrict__ schedule_token, int* __restrict__ num_tokens, int* __restrict__ counts, int* __restrict__ gate_ready, int* __restrict__ hidden_ready, int* __restrict__ x_ready, unsigned long long* __restrict__ weight_peers, int local_tokens, int hidden, int intermediate, int experts, int topk, int comm_sms, int macro_size, int mini_size, float swiglu_limit, CakeFastDivmod mini_tasks_div, CakeFastDivmod gate_col_blocks_div)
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

    const int mbar_base = smem + 231520;
    #define swiglu_arrived_addr (mbar_base + 0)
    #define gemm_arrived_addr (mbar_base + 24)
    #define scales_arrived_addr (mbar_base + 72)
    #define gemm_finished_addr (mbar_base + 120)
    #define scales_finished_addr (mbar_base + 168)
    #define gemm_arrived4_addr (mbar_base + 216)
    #define gemm_finished4_addr (mbar_base + 248)
    #define output_arrived_addr (mbar_base + 280)
    #define output_finished_addr (mbar_base + 288)
    #define prefix_released_addr (mbar_base + 304)
    #define schedule_arrived_addr (mbar_base + 320)
    #define schedule_finished_addr (mbar_base + 328)
    #define drain_arrived_addr (mbar_base + 336)
    #define dispatch_arrived_addr (mbar_base + 344)
    #define dispatch_arrived_hi_addr (mbar_base + 352)
    #define decode_ready_addr (mbar_base + 360)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    unsigned int* decode_cells = reinterpret_cast<unsigned int*>(smem_raw + 231424);
    const int decode_cells_addr = smem + 231424;
    unsigned int* flat_view = reinterpret_cast<unsigned int*>(smem_raw + 231488);
    const int flat_view_addr = smem + 231488;
    unsigned int* flat_view_0 = reinterpret_cast<unsigned int*>(smem_raw + 231504);
    const int flat_view_addr_0 = smem + 231504;
    __nv_bfloat16* a_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    const int a_smem_addr = smem + 0;
    __nv_bfloat16* b_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + 65536);
    const int b_smem_addr = smem + 65536;
    __nv_bfloat16* b_hi = reinterpret_cast<__nv_bfloat16*>(smem_raw + 131072);
    const int b_hi_addr = smem + 131072;
    __nv_bfloat16* d_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + 206848);
    const int d_smem_addr = smem + 206848;
    __nv_bfloat16* gate_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    const int gate_smem_addr = smem + 0;
    __nv_bfloat16* up_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + 98304);
    const int up_smem_addr = smem + 98304;
    __nv_bfloat16* hidden_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + 196608);
    const int hidden_smem_addr = smem + 196608;
    __nv_bfloat16* flat_view_1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 196608);
    const int flat_view_addr_1 = smem + 196608;
    unsigned int* flat_view_2 = reinterpret_cast<unsigned int*>(smem_raw + 196608);
    const int flat_view_addr_2 = smem + 196608;
    unsigned int* flat_view_3 = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int flat_view_addr_3 = smem + 0;
    unsigned int* flat_view_4 = reinterpret_cast<unsigned int*>(smem_raw + 16384);
    const int flat_view_addr_4 = smem + 16384;
    unsigned int* flat_view_5 = reinterpret_cast<unsigned int*>(smem_raw + 98304);
    const int flat_view_addr_5 = smem + 98304;
    unsigned int* flat_view_6 = reinterpret_cast<unsigned int*>(smem_raw + 114688);
    const int flat_view_addr_6 = smem + 114688;
    unsigned int* flat_view_7 = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int flat_view_addr_7 = smem + 0;
    float* flat_view_8 = reinterpret_cast<float*>(smem_raw + 198656);
    const int flat_view_addr_8 = smem + 198656;
    __nv_bfloat16* smem_v15 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    const int smem_v15_addr = smem + 0;
    __nv_bfloat16* smem_v16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 256);
    const int smem_v16_addr = smem + 256;
    __nv_bfloat16* smem_v17 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 512);
    const int smem_v17_addr = smem + 512;
    __nv_bfloat16* smem_v18 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 768);
    const int smem_v18_addr = smem + 768;
    unsigned int* smem_v19 = reinterpret_cast<unsigned int*>(smem_raw + 131072);
    const int smem_v19_addr = smem + 131072;
    unsigned int* smem_v20 = reinterpret_cast<unsigned int*>(smem_raw + 147456);
    const int smem_v20_addr = smem + 147456;
    unsigned int* smem_v21 = reinterpret_cast<unsigned int*>(smem_raw + 163840);
    const int smem_v21_addr = smem + 163840;
    unsigned int* smem_v22 = reinterpret_cast<unsigned int*>(smem_raw + 164352);
    const int smem_v22_addr = smem + 164352;
    unsigned int* smem_v23 = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int smem_v23_addr = smem + 164864;
    unsigned int* smem_v24 = reinterpret_cast<unsigned int*>(smem_raw + 181248);
    const int smem_v24_addr = smem + 181248;
    unsigned int* smem_v25 = reinterpret_cast<unsigned int*>(smem_raw + 197632);
    const int smem_v25_addr = smem + 197632;
    unsigned int* smem_v26 = reinterpret_cast<unsigned int*>(smem_raw + 198144);
    const int smem_v26_addr = smem + 198144;
    __nv_bfloat16* smem_v27 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    const int smem_v27_addr = smem + 0;
    __nv_bfloat16* smem_v28 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 256);
    const int smem_v28_addr = smem + 256;
    __nv_bfloat16* smem_v29 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 65536);
    const int smem_v29_addr = smem + 65536;
    __nv_bfloat16* smem_v30 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 65792);
    const int smem_v30_addr = smem + 65792;
    uint8_t* smem_v31 = reinterpret_cast<uint8_t*>(smem_raw + 0);
    const int smem_v31_addr = smem + 0;
    uint8_t* smem_v32 = reinterpret_cast<uint8_t*>(smem_raw + 65536);
    const int smem_v32_addr = smem + 65536;
    uint8_t* smem_v33 = reinterpret_cast<uint8_t*>(smem_raw + 131072);
    const int smem_v33_addr = smem + 131072;
    uint8_t* smem_v34 = reinterpret_cast<uint8_t*>(smem_raw + 196608);
    const int smem_v34_addr = smem + 196608;
    uint8_t* smem_v35 = reinterpret_cast<uint8_t*>(smem_raw + 198656);
    const int smem_v35_addr = smem + 198656;
    uint8_t* smem_v36 = reinterpret_cast<uint8_t*>(smem_raw + 202752);
    const int smem_v36_addr = smem + 202752;
    uint8_t* smem_v37 = reinterpret_cast<uint8_t*>(smem_raw + 0);
    const int smem_v37_addr = smem + 0;
    uint8_t* smem_v38 = reinterpret_cast<uint8_t*>(smem_raw + 98304);
    const int smem_v38_addr = smem + 98304;
    uint8_t* smem_v39 = reinterpret_cast<uint8_t*>(smem_raw + 196608);
    const int smem_v39_addr = smem + 196608;
    uint8_t* smem_v40 = reinterpret_cast<uint8_t*>(smem_raw + 199680);
    const int smem_v40_addr = smem + 199680;
    unsigned int* smem_v41 = reinterpret_cast<unsigned int*>(smem_raw + 206848);
    const int smem_v41_addr = smem + 206848;
    unsigned int* smem_v42 = reinterpret_cast<unsigned int*>(smem_raw + 223232);
    const int smem_v42_addr = smem + 223232;
    unsigned int* smem_v43 = reinterpret_cast<unsigned int*>(smem_raw + 227328);
    const int smem_v43_addr = smem + 227328;
    unsigned int* smem_v44 = reinterpret_cast<unsigned int*>(smem_raw + 227840);
    const int smem_v44_addr = smem + 227840;

    // Kernel setup ops
    int tokens = num_tokens[0];
    int routed_tokens = ((tokens) < (macro_size) ? (tokens) : (macro_size));
    int shared_rows = local_tokens / 256;
    int shared_gate = shared_rows * (intermediate / 256);
    int shared_gate_tasks = shared_rows * ((intermediate + 511) / 512);
    int mini_gate = mini_size / 256 * (intermediate / 256);
    int shared_swiglu = (local_tokens / 128 * (intermediate / 128) + 5) / 6;
    int mini_swiglu = (mini_size / 128 * (intermediate / 128) + 5) / 6;
    int shared_tasks = 2 * shared_gate_tasks + shared_swiglu;
    int mini_tasks = 2 * mini_gate + mini_swiglu;
    int comm_clusters = comm_sms / 2;
    int routed_minis = (routed_tokens + mini_size - 1) / mini_size;
    int true_clusters = comm_clusters + shared_tasks + routed_minis * mini_tasks;
    int i_tiles = intermediate / 128;
    if (true_clusters <= bid / 2) {
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 256;");

    // Mbarrier init (46 barriers at smem_raw[231520..231888))

    if (threadIdx.x == 0) {
        // swiglu_arrived: 3 barriers, init_count=1
        mbarrier_init(smem + 231520, 1);
        mbarrier_init(smem + 231528, 1);
        mbarrier_init(smem + 231536, 1);
        // gemm_arrived: 6 barriers, init_count=1
        mbarrier_init(smem + 231544, 1);
        mbarrier_init(smem + 231552, 1);
        mbarrier_init(smem + 231560, 1);
        mbarrier_init(smem + 231568, 1);
        mbarrier_init(smem + 231576, 1);
        mbarrier_init(smem + 231584, 1);
        // scales_arrived: 6 barriers, init_count=1
        mbarrier_init(smem + 231592, 1);
        mbarrier_init(smem + 231600, 1);
        mbarrier_init(smem + 231608, 1);
        mbarrier_init(smem + 231616, 1);
        mbarrier_init(smem + 231624, 1);
        mbarrier_init(smem + 231632, 1);
        // gemm_finished: 6 barriers, init_count=1
        mbarrier_init(smem + 231640, 1);
        mbarrier_init(smem + 231648, 1);
        mbarrier_init(smem + 231656, 1);
        mbarrier_init(smem + 231664, 1);
        mbarrier_init(smem + 231672, 1);
        mbarrier_init(smem + 231680, 1);
        // scales_finished: 6 barriers, init_count=1
        mbarrier_init(smem + 231688, 1);
        mbarrier_init(smem + 231696, 1);
        mbarrier_init(smem + 231704, 1);
        mbarrier_init(smem + 231712, 1);
        mbarrier_init(smem + 231720, 1);
        mbarrier_init(smem + 231728, 1);
        // gemm_arrived4: 4 barriers, init_count=1
        mbarrier_init(smem + 231736, 1);
        mbarrier_init(smem + 231744, 1);
        mbarrier_init(smem + 231752, 1);
        mbarrier_init(smem + 231760, 1);
        // gemm_finished4: 4 barriers, init_count=1
        mbarrier_init(smem + 231768, 1);
        mbarrier_init(smem + 231776, 1);
        mbarrier_init(smem + 231784, 1);
        mbarrier_init(smem + 231792, 1);
        // output_arrived: 1 barriers, init_count=1
        mbarrier_init(smem + 231800, 1);
        // output_finished: 2 barriers, init_count=2
        mbarrier_init(smem + 231808, 2);
        mbarrier_init(smem + 231816, 2);
        // prefix_released: 2 barriers, init_count=2
        mbarrier_init(smem + 231824, 2);
        mbarrier_init(smem + 231832, 2);
        // --- pipeline 'schedule_pipe' ---
        // schedule_arrived: 1 barriers, init_count=1
        mbarrier_init(smem + 231840, 1);
        // schedule_finished: 1 barriers, init_count=16
        mbarrier_init(smem + 231848, 16);
        // drain_arrived: 1 barriers, init_count=1
        mbarrier_init(smem + 231856, 1);
        // dispatch_arrived: 1 barriers, init_count=1
        mbarrier_init(smem + 231864, 1);
        // dispatch_arrived_hi: 1 barriers, init_count=1
        mbarrier_init(smem + 231872, 1);
        // decode_ready: 1 barriers, init_count=1
        mbarrier_init(smem + 231880, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 231888);
    if (warp == 0) {
        int _tmem_hold = smem + 231888;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_tmem_sfa = taddr;
    const unsigned int tmem_tmem_sfb = taddr + 12;
    const unsigned int tmem_accumulator = taddr;

    // Kernel post-init ops
    unsigned int taddr_1 = taddr;
    int cluster = bid / 2;
    int cta_rank_0 = cta_rank;
    int gemm_deep = 0;
    int gemm_wide = 0;
    int gemm_layout = 0;
    int gemm_out0 = 0;
    int gemm_out1 = 0;
    int gemm_acc_tiles = 0;
    int swiglu_seq = 0;
    int dispatch_seq = 0;
    int dispatch_seq_hi = 0;
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (cluster < comm_clusters) {
        int comm_cta = cluster * 2 + cta_rank_0;
        int col_blocks = (hidden + 511) / 512;
        int macro_offset_0 = 0;
        int macro_tokens = ((macro_size) < (tokens - macro_offset_0) ? (macro_size) : (tokens - macro_offset_0));
        int tasks = macro_tokens / 128 * col_blocks;
        int task = comm_cta;
        if (task < tasks) {
            int _min_0 = ((256) < (hidden - task % col_blocks * 512) ? (256) : (hidden - task % col_blocks * 512));
            int peer = -1;
            int peer_token = -1;
            if (tid < 128) {
                peer = schedule_rank[macro_offset_0 + task / col_blocks * 128 + tid];
                peer_token = schedule_token[macro_offset_0 + task / col_blocks * 128 + tid];
            }
            uint32_t cta_count = __syncthreads_count(peer >= 0);
            if (tid == 0) {
                mbarrier_arrive_expect_tx(dispatch_arrived_addr, cta_count * (unsigned int)(_min_0 * 2));
            }
            __syncthreads();
            if (peer >= 0) {
                cp_async_bulk_gmem2smem(smem_v27_addr + (unsigned int)(tid * 256 * 2), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(reinterpret_cast<__nv_bfloat16*>(x_peers[peer])) + (unsigned long long)((unsigned long long)(peer_token / topk) * (unsigned long long)hidden + (unsigned long long)(task % col_blocks * 512)) * (unsigned long long)2), _min_0 * 2, dispatch_arrived_addr);
            } else if (tid < 128) {
                #pragma unroll
                for (int vec = 0; vec < 32; vec++) {
                    asm volatile("st.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"((uint64_t)((unsigned long long)(reinterpret_cast<uint8_t*>(flat_view_7) + (tid * 512 + vec * 16)))), "r"(static_cast<uint32_t>((unsigned int)0)), "r"(static_cast<uint32_t>((unsigned int)0)), "r"(static_cast<uint32_t>((unsigned int)0)), "r"(static_cast<uint32_t>((unsigned int)0)) : "memory");
                }
            }
        }
        while (task < tasks) {
            int row = task / col_blocks * 128;
            int col_block = task % col_blocks;
            int chunk_cols = ((512) < (hidden - col_block * 512) ? (512) : (hidden - col_block * 512));
            int lo_cols = ((256) < (chunk_cols) ? (256) : (chunk_cols));
            int hi_cols = ((0) > (chunk_cols - 256) ? (0) : (chunk_cols - 256));
            if (hi_cols > 0) {
                int peer_1 = -1;
                int peer_token_1 = -1;
                if (tid < 128) {
                    peer_1 = schedule_rank[macro_offset_0 + row + tid];
                    peer_token_1 = schedule_token[macro_offset_0 + row + tid];
                }
                uint32_t cta_count_1 = __syncthreads_count(peer_1 >= 0);
                if (tid == 0) {
                    mbarrier_arrive_expect_tx(dispatch_arrived_hi_addr, cta_count_1 * (unsigned int)(hi_cols * 2));
                }
                __syncthreads();
                if (peer_1 >= 0) {
                    cp_async_bulk_gmem2smem(smem_v29_addr + (unsigned int)(tid * 256 * 2), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(reinterpret_cast<__nv_bfloat16*>(x_peers[peer_1])) + (unsigned long long)((unsigned long long)(peer_token_1 / topk) * (unsigned long long)hidden + (unsigned long long)(col_block * 512) + 256ull) * (unsigned long long)2), hi_cols * 2, dispatch_arrived_hi_addr);
                } else if (tid < 128) {
                    #pragma unroll
                    for (int vec_1 = 0; vec_1 < 32; vec_1++) {
                        asm volatile("st.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"((uint64_t)((unsigned long long)(reinterpret_cast<uint8_t*>(flat_view_7) + (65536 + tid * 512 + vec_1 * 16)))), "r"(static_cast<uint32_t>((unsigned int)0)), "r"(static_cast<uint32_t>((unsigned int)0)), "r"(static_cast<uint32_t>((unsigned int)0)), "r"(static_cast<uint32_t>((unsigned int)0)) : "memory");
                    }
                }
            }
            int _parity_dispatch_arrived = (int)((unsigned int)dispatch_seq % 2);
            mbarrier_wait(dispatch_arrived_addr, _parity_dispatch_arrived);
            dispatch_seq += 1;
            int row_tile = row / 128;
            int k_tiles = hidden / 128;
            int macro_tiles = macro_size / 128;
            if (lo_cols / 128 > 0) {
                if (tid == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 1;");
                }
                __syncthreads();
                if (tid >= 128) {
                    int row_0 = tid - 128;
                    unsigned int scale_word = 0;
                    #pragma unroll 1
                    for (int j = 0; j < 4; j++) {
                        int k_block = (j + (tid - 128) / 8) % 4;
                        alignas(8) unsigned int pairs[16];
                        #pragma unroll
                        for (int k = 0; k < 16; k++) {
                            int col = k_block * 32 + ((tid - 128) * 4 + k * 2) % 32;
                            pairs[k] = flat_view_7[(row_0 * 256 + col) / 2];
                        }
                        uint32_t bf16x2_abs;
                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs) : "r"(pairs[0]));
                        unsigned int amax_pair = bf16x2_abs;
                        #pragma unroll
                        for (int i = 1; i < 16; i++) {
                            uint32_t bf16x2_abs_1;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1) : "r"(pairs[i]));
                            uint32_t bf16x2_max;
                            asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max) : "r"(amax_pair), "r"(bf16x2_abs_1));
                            amax_pair = bf16x2_max;
                        }
                        uint16_t bf16_max;
                        asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max) : "h"((uint16_t)(amax_pair & 65535)), "h"((uint16_t)(amax_pair >> 16)));
                        float amax;
                        asm("cvt.f32.bf16 %0, %1;" : "=f"(amax) : "h"((uint16_t)(bf16_max)));
                        float scale = fmaxf(amax * 0.002232143f, 1e-12f);
                        uint16_t _cvt_rp_satfinite_ue8m0x2_f32_0;
                        asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_0) : "f"(scale), "f"(scale));
                        unsigned int scale_byte = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_0 & 255;
                        unsigned int inverse_lane = 254 - scale_byte << 7;
                        unsigned int inverse = inverse_lane | inverse_lane << 16;
                        alignas(8) unsigned int words[8];
                        #pragma unroll
                        for (int i_1 = 0; i_1 < 8; i_1++) {
                            uint32_t bf16x2_mul;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul) : "r"(pairs[i_1 * 2]), "r"(inverse));
                            uint16_t e4m3x2_bf16x2;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2) : "r"(bf16x2_mul));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            uint32_t bf16x2_mul_1;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1) : "r"(pairs[i_1 * 2 + 1]), "r"(inverse));
                            uint16_t _cvt_satfinite_e4m3x2_bf16x2_1;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_1) : "r"(bf16x2_mul_1));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_1) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            words[i_1] = (unsigned int)e4m3x2_bf16x2 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_1 << 16;
                        }
                        scale_word = scale_word | scale_byte << (unsigned int)(k_block * 8);
                        #pragma unroll
                        for (int k_1 = 0; k_1 < 8; k_1++) {
                            int col_1 = k_block * 32 + ((tid - 128) * 4 + k_1 * 4) % 32;
                            smem_v19[(row_0 * 128 + col_1) / 4] = words[k_1];
                        }
                        float scale_0 = __uint_as_float(scale_byte << 23);
                        alignas(8) unsigned int pairs_0[16];
                        #pragma unroll
                        for (int i_2 = 0; i_2 < 8; i_2++) {
                            float2 lo;
                            asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                "mov.b32 {lo, hi}, pair;\n"
                                "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                : "=f"(lo.x), "=f"(lo.y) : "h"((uint16_t)(words[i_2] & 65535)));
                            float2 hi;
                            asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                "mov.b32 {lo, hi}, pair;\n"
                                "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                : "=f"(hi.x), "=f"(hi.y) : "h"((uint16_t)(words[i_2] >> 16)));
                            pairs_0[i_2 * 2] = __as_u32(__float22bfloat162_rn(make_float2(lo.x * scale_0, lo.y * scale_0)));
                            pairs_0[i_2 * 2 + 1] = __as_u32(__float22bfloat162_rn(make_float2(hi.x * scale_0, hi.y * scale_0)));
                        }
                        #pragma unroll
                        for (int k_2 = 0; k_2 < 16; k_2++) {
                            int col_2 = k_block * 32 + ((tid - 128) * 4 + k_2 * 2) % 32;
                            flat_view_7[(row_0 * 256 + col_2) / 2] = pairs_0[k_2];
                        }
                    }
                    smem_v21[row_0 % 32 * 4 + row_0 / 32] = scale_word;
                }
                __syncthreads();
                if (tid < 128) {
                    int r = tid % 64;
                    int row0 = r * 2;
                    int row1 = row0 + 1;
                    int half = tid / 64;
                    int word_stride = 128;
                    int scale_base0 = (row0 % 32 * 4 + row0 / 32) * 4;
                    int scale_base1 = (row1 % 32 * 4 + row1 / 32) * 4;
                    #pragma unroll 1
                    for (int j_1 = 0; j_1 < 2; j_1++) {
                        int k_block_1 = (half * 2 + j_1 + tid / 8) % 4;
                        alignas(8) unsigned int pairs0[16];
                        alignas(8) unsigned int pairs1[16];
                        #pragma unroll
                        for (int k_3 = 0; k_3 < 16; k_3++) {
                            int col_3 = k_block_1 * 32 + (tid * 4 + k_3 * 2) % 32;
                            unsigned int w0 = flat_view_7[col_3 * word_stride + r];
                            unsigned int w1 = flat_view_7[(col_3 + 1) * word_stride + r];
                            uint32_t lo_1;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_1) : "r"(w0), "r"(w1));
                            uint32_t hi_1;
                            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(hi_1) : "r"(w0), "r"(w1));
                            pairs0[k_3] = lo_1;
                            pairs1[k_3] = hi_1;
                        }
                        uint32_t bf16x2_abs_2;
                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_2) : "r"(pairs0[0]));
                        unsigned int amax_pair_1 = bf16x2_abs_2;
                        #pragma unroll
                        for (int i_3 = 1; i_3 < 16; i_3++) {
                            uint32_t bf16x2_abs_1_1;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_1) : "r"(pairs0[i_3]));
                            uint32_t bf16x2_max_1;
                            asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_1) : "r"(amax_pair_1), "r"(bf16x2_abs_1_1));
                            amax_pair_1 = bf16x2_max_1;
                        }
                        uint16_t bf16_max_1;
                        asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_1) : "h"((uint16_t)(amax_pair_1 & 65535)), "h"((uint16_t)(amax_pair_1 >> 16)));
                        float amax_1;
                        asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_1) : "h"((uint16_t)(bf16_max_1)));
                        float scale_1 = fmaxf(amax_1 * 0.002232143f, 1e-12f);
                        uint16_t _cvt_rp_satfinite_ue8m0x2_f32_2;
                        asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_2) : "f"(scale_1), "f"(scale_1));
                        unsigned int scale_byte_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_2 & 255;
                        unsigned int inverse_lane_1 = 254 - scale_byte_1 << 7;
                        unsigned int inverse_1 = inverse_lane_1 | inverse_lane_1 << 16;
                        alignas(8) unsigned int words_1[8];
                        #pragma unroll
                        for (int i_4 = 0; i_4 < 8; i_4++) {
                            uint32_t bf16x2_mul_2;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_2) : "r"(pairs0[i_4 * 2]), "r"(inverse_1));
                            uint16_t e4m3x2_bf16x2_1;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_1) : "r"(bf16x2_mul_2));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_2);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_1) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            uint32_t bf16x2_mul_1_1;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_1) : "r"(pairs0[i_4 * 2 + 1]), "r"(inverse_1));
                            uint16_t _cvt_satfinite_e4m3x2_bf16x2_3;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_3) : "r"(bf16x2_mul_1_1));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_1);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_3) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            words_1[i_4] = (unsigned int)e4m3x2_bf16x2_1 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_3 << 16;
                        }
                        uint32_t bf16x2_abs_0;
                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_0) : "r"(pairs1[0]));
                        unsigned int amax_pair_0 = bf16x2_abs_0;
                        #pragma unroll
                        for (int i_5 = 1; i_5 < 16; i_5++) {
                            uint32_t bf16x2_abs_1_2;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_2) : "r"(pairs1[i_5]));
                            uint32_t bf16x2_max_2;
                            asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_2) : "r"(amax_pair_0), "r"(bf16x2_abs_1_2));
                            amax_pair_0 = bf16x2_max_2;
                        }
                        uint16_t bf16_max_0;
                        asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_0) : "h"((uint16_t)(amax_pair_0 & 65535)), "h"((uint16_t)(amax_pair_0 >> 16)));
                        float amax_0;
                        asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_0) : "h"((uint16_t)(bf16_max_0)));
                        float scale_1_1 = fmaxf(amax_0 * 0.002232143f, 1e-12f);
                        uint16_t _cvt_rp_satfinite_ue8m0x2_f32_4;
                        asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_4) : "f"(scale_1_1), "f"(scale_1_1));
                        unsigned int scale_byte_0 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_4 & 255;
                        unsigned int inverse_lane_0 = 254 - scale_byte_0 << 7;
                        unsigned int inverse_0 = inverse_lane_0 | inverse_lane_0 << 16;
                        alignas(8) unsigned int words_0[8];
                        #pragma unroll
                        for (int i_6 = 0; i_6 < 8; i_6++) {
                            uint32_t bf16x2_mul_3;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_3) : "r"(pairs1[i_6 * 2]), "r"(inverse_0));
                            uint16_t e4m3x2_bf16x2_2;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_2) : "r"(bf16x2_mul_3));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_3);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_2) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            uint32_t bf16x2_mul_1_2;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_2) : "r"(pairs1[i_6 * 2 + 1]), "r"(inverse_0));
                            uint16_t _cvt_satfinite_e4m3x2_bf16x2_5;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_5) : "r"(bf16x2_mul_1_2));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_2);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_5) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            words_0[i_6] = (unsigned int)e4m3x2_bf16x2_2 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_5 << 16;
                        }
                        #pragma unroll
                        for (int k_4 = 0; k_4 < 8; k_4++) {
                            int col_4 = k_block_1 * 32 + (tid * 4 + k_4 * 4) % 32;
                            smem_v23[(row0 * 128 + col_4) / 4] = words_1[k_4];
                            smem_v23[(row1 * 128 + col_4) / 4] = words_0[k_4];
                        }
                        {
                            uint32_t _byte_6 = static_cast<uint32_t>(scale_byte_1) & 0xFFu;
                            uint32_t _addr_6 = static_cast<uint32_t>(smem_v25_addr + (unsigned int)(scale_base0 + k_block_1));
                            asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_6), "r"(_byte_6) : "memory");
                        }
                        {
                            uint32_t _byte_7 = static_cast<uint32_t>(scale_byte_0) & 0xFFu;
                            uint32_t _addr_7 = static_cast<uint32_t>(smem_v25_addr + (unsigned int)(scale_base1 + k_block_1));
                            asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_7), "r"(_byte_7) : "memory");
                        }
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
                if (tid == 0) {
                    int col_tile_0 = col_block * 4;
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    tma_store_2d((&x_q_store), col_tile_0 * 128, row, smem_v19_addr);
                    tma_store_3d((&x_sc_store), 0, 0, row_tile * k_tiles + col_tile_0, smem_v21_addr);
                    tma_store_2d((&x_t_store), row, col_tile_0 * 128, smem_v23_addr);
                    tma_store_3d((&x_sc_t_store), 0, 0, col_tile_0 * macro_tiles + row_tile, smem_v25_addr);
                    asm volatile("cp.async.bulk.commit_group;");
                }
            }
            if (lo_cols / 128 > 1) {
                if (tid == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 1;");
                }
                __syncthreads();
                if (tid >= 128) {
                    int row_1 = tid - 128;
                    unsigned int scale_word_1 = 0;
                    #pragma unroll 1
                    for (int j_2 = 0; j_2 < 4; j_2++) {
                        int k_block_2 = (j_2 + (tid - 128) / 8) % 4;
                        alignas(8) unsigned int pairs_1[16];
                        #pragma unroll
                        for (int k_5 = 0; k_5 < 16; k_5++) {
                            int col_5 = k_block_2 * 32 + ((tid - 128) * 4 + k_5 * 2) % 32;
                            pairs_1[k_5] = flat_view_7[64 + (row_1 * 256 + col_5) / 2];
                        }
                        uint32_t bf16x2_abs_3;
                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_3) : "r"(pairs_1[0]));
                        unsigned int amax_pair_2 = bf16x2_abs_3;
                        #pragma unroll
                        for (int i_7 = 1; i_7 < 16; i_7++) {
                            uint32_t bf16x2_abs_1_3;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_3) : "r"(pairs_1[i_7]));
                            uint32_t bf16x2_max_3;
                            asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_3) : "r"(amax_pair_2), "r"(bf16x2_abs_1_3));
                            amax_pair_2 = bf16x2_max_3;
                        }
                        uint16_t bf16_max_2;
                        asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_2) : "h"((uint16_t)(amax_pair_2 & 65535)), "h"((uint16_t)(amax_pair_2 >> 16)));
                        float amax_2;
                        asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_2) : "h"((uint16_t)(bf16_max_2)));
                        float scale_2 = fmaxf(amax_2 * 0.002232143f, 1e-12f);
                        uint16_t _cvt_rp_satfinite_ue8m0x2_f32_8;
                        asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_8) : "f"(scale_2), "f"(scale_2));
                        unsigned int scale_byte_2 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_8 & 255;
                        unsigned int inverse_lane_2 = 254 - scale_byte_2 << 7;
                        unsigned int inverse_2 = inverse_lane_2 | inverse_lane_2 << 16;
                        alignas(8) unsigned int words_2[8];
                        #pragma unroll
                        for (int i_8 = 0; i_8 < 8; i_8++) {
                            uint32_t bf16x2_mul_4;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_4) : "r"(pairs_1[i_8 * 2]), "r"(inverse_2));
                            uint16_t e4m3x2_bf16x2_3;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_3) : "r"(bf16x2_mul_4));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_4);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_3) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            uint32_t bf16x2_mul_1_3;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_3) : "r"(pairs_1[i_8 * 2 + 1]), "r"(inverse_2));
                            uint16_t _cvt_satfinite_e4m3x2_bf16x2_9;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_9) : "r"(bf16x2_mul_1_3));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_3);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_9) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            words_2[i_8] = (unsigned int)e4m3x2_bf16x2_3 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_9 << 16;
                        }
                        scale_word_1 = scale_word_1 | scale_byte_2 << (unsigned int)(k_block_2 * 8);
                        #pragma unroll
                        for (int k_6 = 0; k_6 < 8; k_6++) {
                            int col_6 = k_block_2 * 32 + ((tid - 128) * 4 + k_6 * 4) % 32;
                            smem_v20[(row_1 * 128 + col_6) / 4] = words_2[k_6];
                        }
                        float scale_2_1 = __uint_as_float(scale_byte_2 << 23);
                        alignas(8) unsigned int pairs_1_1[16];
                        #pragma unroll
                        for (int i_9 = 0; i_9 < 8; i_9++) {
                            float2 lo_2;
                            asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                "mov.b32 {lo, hi}, pair;\n"
                                "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                : "=f"(lo_2.x), "=f"(lo_2.y) : "h"((uint16_t)(words_2[i_9] & 65535)));
                            float2 hi_2;
                            asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                "mov.b32 {lo, hi}, pair;\n"
                                "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                : "=f"(hi_2.x), "=f"(hi_2.y) : "h"((uint16_t)(words_2[i_9] >> 16)));
                            pairs_1_1[i_9 * 2] = __as_u32(__float22bfloat162_rn(make_float2(lo_2.x * scale_2_1, lo_2.y * scale_2_1)));
                            pairs_1_1[i_9 * 2 + 1] = __as_u32(__float22bfloat162_rn(make_float2(hi_2.x * scale_2_1, hi_2.y * scale_2_1)));
                        }
                        #pragma unroll
                        for (int k_7 = 0; k_7 < 16; k_7++) {
                            int col_7 = k_block_2 * 32 + ((tid - 128) * 4 + k_7 * 2) % 32;
                            flat_view_7[64 + (row_1 * 256 + col_7) / 2] = pairs_1_1[k_7];
                        }
                    }
                    smem_v22[row_1 % 32 * 4 + row_1 / 32] = scale_word_1;
                }
                __syncthreads();
                if (tid < 128) {
                    int r_1 = tid % 64;
                    int row0_1 = r_1 * 2;
                    int row1_1 = row0_1 + 1;
                    int half_1 = tid / 64;
                    int word_stride_1 = 128;
                    int scale_base0_1 = (row0_1 % 32 * 4 + row0_1 / 32) * 4;
                    int scale_base1_1 = (row1_1 % 32 * 4 + row1_1 / 32) * 4;
                    #pragma unroll 1
                    for (int j_3 = 0; j_3 < 2; j_3++) {
                        int k_block_3 = (half_1 * 2 + j_3 + tid / 8) % 4;
                        alignas(8) unsigned int pairs0_1[16];
                        alignas(8) unsigned int pairs1_1[16];
                        #pragma unroll
                        for (int k_8 = 0; k_8 < 16; k_8++) {
                            int col_8 = k_block_3 * 32 + (tid * 4 + k_8 * 2) % 32;
                            unsigned int w0_1 = flat_view_7[64 + col_8 * word_stride_1 + r_1];
                            unsigned int w1_1 = flat_view_7[64 + (col_8 + 1) * word_stride_1 + r_1];
                            uint32_t lo_3;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_3) : "r"(w0_1), "r"(w1_1));
                            uint32_t hi_3;
                            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(hi_3) : "r"(w0_1), "r"(w1_1));
                            pairs0_1[k_8] = lo_3;
                            pairs1_1[k_8] = hi_3;
                        }
                        uint32_t bf16x2_abs_4;
                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_4) : "r"(pairs0_1[0]));
                        unsigned int amax_pair_3 = bf16x2_abs_4;
                        #pragma unroll
                        for (int i_10 = 1; i_10 < 16; i_10++) {
                            uint32_t bf16x2_abs_1_4;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_4) : "r"(pairs0_1[i_10]));
                            uint32_t bf16x2_max_4;
                            asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_4) : "r"(amax_pair_3), "r"(bf16x2_abs_1_4));
                            amax_pair_3 = bf16x2_max_4;
                        }
                        uint16_t bf16_max_3;
                        asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_3) : "h"((uint16_t)(amax_pair_3 & 65535)), "h"((uint16_t)(amax_pair_3 >> 16)));
                        float amax_3;
                        asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_3) : "h"((uint16_t)(bf16_max_3)));
                        float scale_3 = fmaxf(amax_3 * 0.002232143f, 1e-12f);
                        uint16_t _cvt_rp_satfinite_ue8m0x2_f32_10;
                        asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_10) : "f"(scale_3), "f"(scale_3));
                        unsigned int scale_byte_3 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_10 & 255;
                        unsigned int inverse_lane_3 = 254 - scale_byte_3 << 7;
                        unsigned int inverse_3 = inverse_lane_3 | inverse_lane_3 << 16;
                        alignas(8) unsigned int words_3[8];
                        #pragma unroll
                        for (int i_11 = 0; i_11 < 8; i_11++) {
                            uint32_t bf16x2_mul_5;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_5) : "r"(pairs0_1[i_11 * 2]), "r"(inverse_3));
                            uint16_t e4m3x2_bf16x2_4;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_4) : "r"(bf16x2_mul_5));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_5);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_4) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            uint32_t bf16x2_mul_1_4;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_4) : "r"(pairs0_1[i_11 * 2 + 1]), "r"(inverse_3));
                            uint16_t _cvt_satfinite_e4m3x2_bf16x2_11;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_11) : "r"(bf16x2_mul_1_4));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_4);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_11) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            words_3[i_11] = (unsigned int)e4m3x2_bf16x2_4 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_11 << 16;
                        }
                        uint32_t bf16x2_abs_2_1;
                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_2_1) : "r"(pairs1_1[0]));
                        unsigned int amax_pair_1_1 = bf16x2_abs_2_1;
                        #pragma unroll
                        for (int i_12 = 1; i_12 < 16; i_12++) {
                            uint32_t bf16x2_abs_1_5;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_5) : "r"(pairs1_1[i_12]));
                            uint32_t bf16x2_max_5;
                            asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_5) : "r"(amax_pair_1_1), "r"(bf16x2_abs_1_5));
                            amax_pair_1_1 = bf16x2_max_5;
                        }
                        uint16_t bf16_max_1_1;
                        asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_1_1) : "h"((uint16_t)(amax_pair_1_1 & 65535)), "h"((uint16_t)(amax_pair_1_1 >> 16)));
                        float amax_1_1;
                        asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_1_1) : "h"((uint16_t)(bf16_max_1_1)));
                        float scale_3_1 = fmaxf(amax_1_1 * 0.002232143f, 1e-12f);
                        uint16_t _cvt_rp_satfinite_ue8m0x2_f32_12;
                        asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_12) : "f"(scale_3_1), "f"(scale_3_1));
                        unsigned int scale_byte_1_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_12 & 255;
                        unsigned int inverse_lane_1_1 = 254 - scale_byte_1_1 << 7;
                        unsigned int inverse_1_1 = inverse_lane_1_1 | inverse_lane_1_1 << 16;
                        alignas(8) unsigned int words_1_1[8];
                        #pragma unroll
                        for (int i_13 = 0; i_13 < 8; i_13++) {
                            uint32_t bf16x2_mul_6;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_6) : "r"(pairs1_1[i_13 * 2]), "r"(inverse_1_1));
                            uint16_t e4m3x2_bf16x2_5;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_5) : "r"(bf16x2_mul_6));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_6);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_5) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            uint32_t bf16x2_mul_1_5;
                            asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_5) : "r"(pairs1_1[i_13 * 2 + 1]), "r"(inverse_1_1));
                            uint16_t _cvt_satfinite_e4m3x2_bf16x2_13;
                            #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                            asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_13) : "r"(bf16x2_mul_1_5));
                            #else
                            {
                            const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_5);
                            const float _lo = __uint_as_float(_bf16x2 << 16);
                            const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_13) : "f"(_hi), "f"(_lo));
                            }
                            #endif
                            words_1_1[i_13] = (unsigned int)e4m3x2_bf16x2_5 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_13 << 16;
                        }
                        #pragma unroll
                        for (int k_9 = 0; k_9 < 8; k_9++) {
                            int col_9 = k_block_3 * 32 + (tid * 4 + k_9 * 4) % 32;
                            smem_v24[(row0_1 * 128 + col_9) / 4] = words_3[k_9];
                            smem_v24[(row1_1 * 128 + col_9) / 4] = words_1_1[k_9];
                        }
                        {
                            uint32_t _byte_14 = static_cast<uint32_t>(scale_byte_3) & 0xFFu;
                            uint32_t _addr_14 = static_cast<uint32_t>(smem_v26_addr + (unsigned int)(scale_base0_1 + k_block_3));
                            asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_14), "r"(_byte_14) : "memory");
                        }
                        {
                            uint32_t _byte_15 = static_cast<uint32_t>(scale_byte_1_1) & 0xFFu;
                            uint32_t _addr_15 = static_cast<uint32_t>(smem_v26_addr + (unsigned int)(scale_base1_1 + k_block_3));
                            asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_15), "r"(_byte_15) : "memory");
                        }
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
                if (tid == 0) {
                    int col_tile_1 = col_block * 4 + 1;
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    tma_store_2d((&x_q_store), col_tile_1 * 128, row, smem_v20_addr);
                    tma_store_3d((&x_sc_store), 0, 0, row_tile * k_tiles + col_tile_1, smem_v22_addr);
                    tma_store_2d((&x_t_store), row, col_tile_1 * 128, smem_v24_addr);
                    tma_store_3d((&x_sc_t_store), 0, 0, col_tile_1 * macro_tiles + row_tile, smem_v26_addr);
                    asm volatile("cp.async.bulk.commit_group;");
                }
            }
            int next_task = task + comm_sms;
            if (next_task < tasks) {
                int _min_1 = ((256) < (hidden - next_task % col_blocks * 512) ? (256) : (hidden - next_task % col_blocks * 512));
                int peer_2 = -1;
                int peer_token_2 = -1;
                if (tid < 128) {
                    peer_2 = schedule_rank[macro_offset_0 + next_task / col_blocks * 128 + tid];
                    peer_token_2 = schedule_token[macro_offset_0 + next_task / col_blocks * 128 + tid];
                }
                uint32_t cta_count_2 = __syncthreads_count(peer_2 >= 0);
                if (tid == 0) {
                    mbarrier_arrive_expect_tx(dispatch_arrived_addr, cta_count_2 * (unsigned int)(_min_1 * 2));
                }
                __syncthreads();
                if (peer_2 >= 0) {
                    cp_async_bulk_gmem2smem(smem_v27_addr + (unsigned int)(tid * 256 * 2), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(reinterpret_cast<__nv_bfloat16*>(x_peers[peer_2])) + (unsigned long long)((unsigned long long)(peer_token_2 / topk) * (unsigned long long)hidden + (unsigned long long)(next_task % col_blocks * 512)) * (unsigned long long)2), _min_1 * 2, dispatch_arrived_addr);
                } else if (tid < 128) {
                    #pragma unroll
                    for (int vec_2 = 0; vec_2 < 32; vec_2++) {
                        asm volatile("st.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"((uint64_t)((unsigned long long)(reinterpret_cast<uint8_t*>(flat_view_7) + (tid * 512 + vec_2 * 16)))), "r"(static_cast<uint32_t>((unsigned int)0)), "r"(static_cast<uint32_t>((unsigned int)0)), "r"(static_cast<uint32_t>((unsigned int)0)), "r"(static_cast<uint32_t>((unsigned int)0)) : "memory");
                    }
                }
            }
            if (hi_cols > 0) {
                int _parity_dispatch_arrived_hi = (int)((unsigned int)dispatch_seq_hi % 2);
                mbarrier_wait(dispatch_arrived_hi_addr, _parity_dispatch_arrived_hi);
                dispatch_seq_hi += 1;
                int row_tile_0 = row / 128;
                int k_tiles_0 = hidden / 128;
                int macro_tiles_0 = macro_size / 128;
                if (hi_cols / 128 > 0) {
                    if (tid == 0) {
                        asm volatile("cp.async.bulk.wait_group.read 1;");
                    }
                    __syncthreads();
                    if (tid >= 128) {
                        int row_2 = tid - 128;
                        unsigned int scale_word_2 = 0;
                        #pragma unroll 1
                        for (int j_4 = 0; j_4 < 4; j_4++) {
                            int k_block_4 = (j_4 + (tid - 128) / 8) % 4;
                            alignas(8) unsigned int pairs_2[16];
                            #pragma unroll
                            for (int k_10 = 0; k_10 < 16; k_10++) {
                                int col_10 = k_block_4 * 32 + ((tid - 128) * 4 + k_10 * 2) % 32;
                                pairs_2[k_10] = flat_view_7[16384 + (row_2 * 256 + col_10) / 2];
                            }
                            uint32_t bf16x2_abs_5;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_5) : "r"(pairs_2[0]));
                            unsigned int amax_pair_4 = bf16x2_abs_5;
                            #pragma unroll
                            for (int i_14 = 1; i_14 < 16; i_14++) {
                                uint32_t bf16x2_abs_1_6;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_6) : "r"(pairs_2[i_14]));
                                uint32_t bf16x2_max_6;
                                asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_6) : "r"(amax_pair_4), "r"(bf16x2_abs_1_6));
                                amax_pair_4 = bf16x2_max_6;
                            }
                            uint16_t bf16_max_4;
                            asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_4) : "h"((uint16_t)(amax_pair_4 & 65535)), "h"((uint16_t)(amax_pair_4 >> 16)));
                            float amax_4;
                            asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_4) : "h"((uint16_t)(bf16_max_4)));
                            float scale_4 = fmaxf(amax_4 * 0.002232143f, 1e-12f);
                            uint16_t _cvt_rp_satfinite_ue8m0x2_f32_16;
                            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_16) : "f"(scale_4), "f"(scale_4));
                            unsigned int scale_byte_4 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_16 & 255;
                            unsigned int inverse_lane_4 = 254 - scale_byte_4 << 7;
                            unsigned int inverse_4 = inverse_lane_4 | inverse_lane_4 << 16;
                            alignas(8) unsigned int words_4[8];
                            #pragma unroll
                            for (int i_15 = 0; i_15 < 8; i_15++) {
                                uint32_t bf16x2_mul_7;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_7) : "r"(pairs_2[i_15 * 2]), "r"(inverse_4));
                                uint16_t e4m3x2_bf16x2_6;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_6) : "r"(bf16x2_mul_7));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_7);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_6) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                uint32_t bf16x2_mul_1_6;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_6) : "r"(pairs_2[i_15 * 2 + 1]), "r"(inverse_4));
                                uint16_t _cvt_satfinite_e4m3x2_bf16x2_17;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_17) : "r"(bf16x2_mul_1_6));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_6);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_17) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                words_4[i_15] = (unsigned int)e4m3x2_bf16x2_6 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_17 << 16;
                            }
                            scale_word_2 = scale_word_2 | scale_byte_4 << (unsigned int)(k_block_4 * 8);
                            #pragma unroll
                            for (int k_11 = 0; k_11 < 8; k_11++) {
                                int col_11 = k_block_4 * 32 + ((tid - 128) * 4 + k_11 * 4) % 32;
                                smem_v19[(row_2 * 128 + col_11) / 4] = words_4[k_11];
                            }
                            float scale_4_1 = __uint_as_float(scale_byte_4 << 23);
                            alignas(8) unsigned int pairs_2_1[16];
                            #pragma unroll
                            for (int i_16 = 0; i_16 < 8; i_16++) {
                                float2 lo_4;
                                asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                    "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                    "mov.b32 {lo, hi}, pair;\n"
                                    "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                    : "=f"(lo_4.x), "=f"(lo_4.y) : "h"((uint16_t)(words_4[i_16] & 65535)));
                                float2 hi_4;
                                asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                    "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                    "mov.b32 {lo, hi}, pair;\n"
                                    "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                    : "=f"(hi_4.x), "=f"(hi_4.y) : "h"((uint16_t)(words_4[i_16] >> 16)));
                                pairs_2_1[i_16 * 2] = __as_u32(__float22bfloat162_rn(make_float2(lo_4.x * scale_4_1, lo_4.y * scale_4_1)));
                                pairs_2_1[i_16 * 2 + 1] = __as_u32(__float22bfloat162_rn(make_float2(hi_4.x * scale_4_1, hi_4.y * scale_4_1)));
                            }
                            #pragma unroll
                            for (int k_12 = 0; k_12 < 16; k_12++) {
                                int col_12 = k_block_4 * 32 + ((tid - 128) * 4 + k_12 * 2) % 32;
                                flat_view_7[16384 + (row_2 * 256 + col_12) / 2] = pairs_2_1[k_12];
                            }
                        }
                        smem_v21[row_2 % 32 * 4 + row_2 / 32] = scale_word_2;
                    }
                    __syncthreads();
                    if (tid < 128) {
                        int r_2 = tid % 64;
                        int row0_2 = r_2 * 2;
                        int row1_2 = row0_2 + 1;
                        int half_2 = tid / 64;
                        int word_stride_2 = 128;
                        int scale_base0_2 = (row0_2 % 32 * 4 + row0_2 / 32) * 4;
                        int scale_base1_2 = (row1_2 % 32 * 4 + row1_2 / 32) * 4;
                        #pragma unroll 1
                        for (int j_5 = 0; j_5 < 2; j_5++) {
                            int k_block_5 = (half_2 * 2 + j_5 + tid / 8) % 4;
                            alignas(8) unsigned int pairs0_2[16];
                            alignas(8) unsigned int pairs1_2[16];
                            #pragma unroll
                            for (int k_13 = 0; k_13 < 16; k_13++) {
                                int col_13 = k_block_5 * 32 + (tid * 4 + k_13 * 2) % 32;
                                unsigned int w0_2 = flat_view_7[16384 + col_13 * word_stride_2 + r_2];
                                unsigned int w1_2 = flat_view_7[16384 + (col_13 + 1) * word_stride_2 + r_2];
                                uint32_t lo_5;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_5) : "r"(w0_2), "r"(w1_2));
                                uint32_t hi_5;
                                asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(hi_5) : "r"(w0_2), "r"(w1_2));
                                pairs0_2[k_13] = lo_5;
                                pairs1_2[k_13] = hi_5;
                            }
                            uint32_t bf16x2_abs_6;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_6) : "r"(pairs0_2[0]));
                            unsigned int amax_pair_5 = bf16x2_abs_6;
                            #pragma unroll
                            for (int i_17 = 1; i_17 < 16; i_17++) {
                                uint32_t bf16x2_abs_1_7;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_7) : "r"(pairs0_2[i_17]));
                                uint32_t bf16x2_max_7;
                                asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_7) : "r"(amax_pair_5), "r"(bf16x2_abs_1_7));
                                amax_pair_5 = bf16x2_max_7;
                            }
                            uint16_t bf16_max_5;
                            asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_5) : "h"((uint16_t)(amax_pair_5 & 65535)), "h"((uint16_t)(amax_pair_5 >> 16)));
                            float amax_5;
                            asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_5) : "h"((uint16_t)(bf16_max_5)));
                            float scale_5 = fmaxf(amax_5 * 0.002232143f, 1e-12f);
                            uint16_t _cvt_rp_satfinite_ue8m0x2_f32_18;
                            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_18) : "f"(scale_5), "f"(scale_5));
                            unsigned int scale_byte_5 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_18 & 255;
                            unsigned int inverse_lane_5 = 254 - scale_byte_5 << 7;
                            unsigned int inverse_5 = inverse_lane_5 | inverse_lane_5 << 16;
                            alignas(8) unsigned int words_5[8];
                            #pragma unroll
                            for (int i_18 = 0; i_18 < 8; i_18++) {
                                uint32_t bf16x2_mul_8;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_8) : "r"(pairs0_2[i_18 * 2]), "r"(inverse_5));
                                uint16_t e4m3x2_bf16x2_7;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_7) : "r"(bf16x2_mul_8));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_8);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_7) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                uint32_t bf16x2_mul_1_7;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_7) : "r"(pairs0_2[i_18 * 2 + 1]), "r"(inverse_5));
                                uint16_t _cvt_satfinite_e4m3x2_bf16x2_19;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_19) : "r"(bf16x2_mul_1_7));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_7);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_19) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                words_5[i_18] = (unsigned int)e4m3x2_bf16x2_7 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_19 << 16;
                            }
                            uint32_t bf16x2_abs_3_1;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_3_1) : "r"(pairs1_2[0]));
                            unsigned int amax_pair_2_1 = bf16x2_abs_3_1;
                            #pragma unroll
                            for (int i_19 = 1; i_19 < 16; i_19++) {
                                uint32_t bf16x2_abs_1_8;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_8) : "r"(pairs1_2[i_19]));
                                uint32_t bf16x2_max_8;
                                asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_8) : "r"(amax_pair_2_1), "r"(bf16x2_abs_1_8));
                                amax_pair_2_1 = bf16x2_max_8;
                            }
                            uint16_t bf16_max_2_1;
                            asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_2_1) : "h"((uint16_t)(amax_pair_2_1 & 65535)), "h"((uint16_t)(amax_pair_2_1 >> 16)));
                            float amax_2_1;
                            asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_2_1) : "h"((uint16_t)(bf16_max_2_1)));
                            float scale_5_1 = fmaxf(amax_2_1 * 0.002232143f, 1e-12f);
                            uint16_t _cvt_rp_satfinite_ue8m0x2_f32_20;
                            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_20) : "f"(scale_5_1), "f"(scale_5_1));
                            unsigned int scale_byte_2_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_20 & 255;
                            unsigned int inverse_lane_2_1 = 254 - scale_byte_2_1 << 7;
                            unsigned int inverse_2_1 = inverse_lane_2_1 | inverse_lane_2_1 << 16;
                            alignas(8) unsigned int words_2_1[8];
                            #pragma unroll
                            for (int i_20 = 0; i_20 < 8; i_20++) {
                                uint32_t bf16x2_mul_9;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_9) : "r"(pairs1_2[i_20 * 2]), "r"(inverse_2_1));
                                uint16_t e4m3x2_bf16x2_8;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_8) : "r"(bf16x2_mul_9));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_9);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_8) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                uint32_t bf16x2_mul_1_8;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_8) : "r"(pairs1_2[i_20 * 2 + 1]), "r"(inverse_2_1));
                                uint16_t _cvt_satfinite_e4m3x2_bf16x2_21;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_21) : "r"(bf16x2_mul_1_8));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_8);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_21) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                words_2_1[i_20] = (unsigned int)e4m3x2_bf16x2_8 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_21 << 16;
                            }
                            #pragma unroll
                            for (int k_14 = 0; k_14 < 8; k_14++) {
                                int col_14 = k_block_5 * 32 + (tid * 4 + k_14 * 4) % 32;
                                smem_v23[(row0_2 * 128 + col_14) / 4] = words_5[k_14];
                                smem_v23[(row1_2 * 128 + col_14) / 4] = words_2_1[k_14];
                            }
                            {
                                uint32_t _byte_22 = static_cast<uint32_t>(scale_byte_5) & 0xFFu;
                                uint32_t _addr_22 = static_cast<uint32_t>(smem_v25_addr + (unsigned int)(scale_base0_2 + k_block_5));
                                asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_22), "r"(_byte_22) : "memory");
                            }
                            {
                                uint32_t _byte_23 = static_cast<uint32_t>(scale_byte_2_1) & 0xFFu;
                                uint32_t _addr_23 = static_cast<uint32_t>(smem_v25_addr + (unsigned int)(scale_base1_2 + k_block_5));
                                asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_23), "r"(_byte_23) : "memory");
                            }
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncthreads();
                    if (tid == 0) {
                        int col_tile_2 = col_block * 4 + 2;
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        tma_store_2d((&x_q_store), col_tile_2 * 128, row, smem_v19_addr);
                        tma_store_3d((&x_sc_store), 0, 0, row_tile_0 * k_tiles_0 + col_tile_2, smem_v21_addr);
                        tma_store_2d((&x_t_store), row, col_tile_2 * 128, smem_v23_addr);
                        tma_store_3d((&x_sc_t_store), 0, 0, col_tile_2 * macro_tiles_0 + row_tile_0, smem_v25_addr);
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                }
                if (hi_cols / 128 > 1) {
                    if (tid == 0) {
                        asm volatile("cp.async.bulk.wait_group.read 1;");
                    }
                    __syncthreads();
                    if (tid >= 128) {
                        int row_3 = tid - 128;
                        unsigned int scale_word_3 = 0;
                        #pragma unroll 1
                        for (int j_6 = 0; j_6 < 4; j_6++) {
                            int k_block_6 = (j_6 + (tid - 128) / 8) % 4;
                            alignas(8) unsigned int pairs_3[16];
                            #pragma unroll
                            for (int k_15 = 0; k_15 < 16; k_15++) {
                                int col_15 = k_block_6 * 32 + ((tid - 128) * 4 + k_15 * 2) % 32;
                                pairs_3[k_15] = flat_view_7[16448 + (row_3 * 256 + col_15) / 2];
                            }
                            uint32_t bf16x2_abs_7;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_7) : "r"(pairs_3[0]));
                            unsigned int amax_pair_6 = bf16x2_abs_7;
                            #pragma unroll
                            for (int i_21 = 1; i_21 < 16; i_21++) {
                                uint32_t bf16x2_abs_1_9;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_9) : "r"(pairs_3[i_21]));
                                uint32_t bf16x2_max_9;
                                asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_9) : "r"(amax_pair_6), "r"(bf16x2_abs_1_9));
                                amax_pair_6 = bf16x2_max_9;
                            }
                            uint16_t bf16_max_6;
                            asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_6) : "h"((uint16_t)(amax_pair_6 & 65535)), "h"((uint16_t)(amax_pair_6 >> 16)));
                            float amax_6;
                            asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_6) : "h"((uint16_t)(bf16_max_6)));
                            float scale_6 = fmaxf(amax_6 * 0.002232143f, 1e-12f);
                            uint16_t _cvt_rp_satfinite_ue8m0x2_f32_24;
                            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_24) : "f"(scale_6), "f"(scale_6));
                            unsigned int scale_byte_6 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_24 & 255;
                            unsigned int inverse_lane_6 = 254 - scale_byte_6 << 7;
                            unsigned int inverse_6 = inverse_lane_6 | inverse_lane_6 << 16;
                            alignas(8) unsigned int words_6[8];
                            #pragma unroll
                            for (int i_22 = 0; i_22 < 8; i_22++) {
                                uint32_t bf16x2_mul_10;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_10) : "r"(pairs_3[i_22 * 2]), "r"(inverse_6));
                                uint16_t e4m3x2_bf16x2_9;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_9) : "r"(bf16x2_mul_10));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_10);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_9) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                uint32_t bf16x2_mul_1_9;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_9) : "r"(pairs_3[i_22 * 2 + 1]), "r"(inverse_6));
                                uint16_t _cvt_satfinite_e4m3x2_bf16x2_25;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_25) : "r"(bf16x2_mul_1_9));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_9);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_25) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                words_6[i_22] = (unsigned int)e4m3x2_bf16x2_9 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_25 << 16;
                            }
                            scale_word_3 = scale_word_3 | scale_byte_6 << (unsigned int)(k_block_6 * 8);
                            #pragma unroll
                            for (int k_16 = 0; k_16 < 8; k_16++) {
                                int col_16 = k_block_6 * 32 + ((tid - 128) * 4 + k_16 * 4) % 32;
                                smem_v20[(row_3 * 128 + col_16) / 4] = words_6[k_16];
                            }
                            float scale_6_1 = __uint_as_float(scale_byte_6 << 23);
                            alignas(8) unsigned int pairs_3_1[16];
                            #pragma unroll
                            for (int i_23 = 0; i_23 < 8; i_23++) {
                                float2 lo_6;
                                asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                    "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                    "mov.b32 {lo, hi}, pair;\n"
                                    "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                    : "=f"(lo_6.x), "=f"(lo_6.y) : "h"((uint16_t)(words_6[i_23] & 65535)));
                                float2 hi_6;
                                asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                    "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                    "mov.b32 {lo, hi}, pair;\n"
                                    "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                    : "=f"(hi_6.x), "=f"(hi_6.y) : "h"((uint16_t)(words_6[i_23] >> 16)));
                                pairs_3_1[i_23 * 2] = __as_u32(__float22bfloat162_rn(make_float2(lo_6.x * scale_6_1, lo_6.y * scale_6_1)));
                                pairs_3_1[i_23 * 2 + 1] = __as_u32(__float22bfloat162_rn(make_float2(hi_6.x * scale_6_1, hi_6.y * scale_6_1)));
                            }
                            #pragma unroll
                            for (int k_17 = 0; k_17 < 16; k_17++) {
                                int col_17 = k_block_6 * 32 + ((tid - 128) * 4 + k_17 * 2) % 32;
                                flat_view_7[16448 + (row_3 * 256 + col_17) / 2] = pairs_3_1[k_17];
                            }
                        }
                        smem_v22[row_3 % 32 * 4 + row_3 / 32] = scale_word_3;
                    }
                    __syncthreads();
                    if (tid < 128) {
                        int r_3 = tid % 64;
                        int row0_3 = r_3 * 2;
                        int row1_3 = row0_3 + 1;
                        int half_3 = tid / 64;
                        int word_stride_3 = 128;
                        int scale_base0_3 = (row0_3 % 32 * 4 + row0_3 / 32) * 4;
                        int scale_base1_3 = (row1_3 % 32 * 4 + row1_3 / 32) * 4;
                        #pragma unroll 1
                        for (int j_7 = 0; j_7 < 2; j_7++) {
                            int k_block_7 = (half_3 * 2 + j_7 + tid / 8) % 4;
                            alignas(8) unsigned int pairs0_3[16];
                            alignas(8) unsigned int pairs1_3[16];
                            #pragma unroll
                            for (int k_18 = 0; k_18 < 16; k_18++) {
                                int col_18 = k_block_7 * 32 + (tid * 4 + k_18 * 2) % 32;
                                unsigned int w0_3 = flat_view_7[16448 + col_18 * word_stride_3 + r_3];
                                unsigned int w1_3 = flat_view_7[16448 + (col_18 + 1) * word_stride_3 + r_3];
                                uint32_t lo_7;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_7) : "r"(w0_3), "r"(w1_3));
                                uint32_t hi_7;
                                asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(hi_7) : "r"(w0_3), "r"(w1_3));
                                pairs0_3[k_18] = lo_7;
                                pairs1_3[k_18] = hi_7;
                            }
                            uint32_t bf16x2_abs_8;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_8) : "r"(pairs0_3[0]));
                            unsigned int amax_pair_7 = bf16x2_abs_8;
                            #pragma unroll
                            for (int i_24 = 1; i_24 < 16; i_24++) {
                                uint32_t bf16x2_abs_1_10;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_10) : "r"(pairs0_3[i_24]));
                                uint32_t bf16x2_max_10;
                                asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_10) : "r"(amax_pair_7), "r"(bf16x2_abs_1_10));
                                amax_pair_7 = bf16x2_max_10;
                            }
                            uint16_t bf16_max_7;
                            asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_7) : "h"((uint16_t)(amax_pair_7 & 65535)), "h"((uint16_t)(amax_pair_7 >> 16)));
                            float amax_7;
                            asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_7) : "h"((uint16_t)(bf16_max_7)));
                            float scale_7 = fmaxf(amax_7 * 0.002232143f, 1e-12f);
                            uint16_t _cvt_rp_satfinite_ue8m0x2_f32_26;
                            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_26) : "f"(scale_7), "f"(scale_7));
                            unsigned int scale_byte_7 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_26 & 255;
                            unsigned int inverse_lane_7 = 254 - scale_byte_7 << 7;
                            unsigned int inverse_7 = inverse_lane_7 | inverse_lane_7 << 16;
                            alignas(8) unsigned int words_7[8];
                            #pragma unroll
                            for (int i_25 = 0; i_25 < 8; i_25++) {
                                uint32_t bf16x2_mul_11;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_11) : "r"(pairs0_3[i_25 * 2]), "r"(inverse_7));
                                uint16_t e4m3x2_bf16x2_10;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_10) : "r"(bf16x2_mul_11));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_11);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_10) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                uint32_t bf16x2_mul_1_10;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_10) : "r"(pairs0_3[i_25 * 2 + 1]), "r"(inverse_7));
                                uint16_t _cvt_satfinite_e4m3x2_bf16x2_27;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_27) : "r"(bf16x2_mul_1_10));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_10);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_27) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                words_7[i_25] = (unsigned int)e4m3x2_bf16x2_10 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_27 << 16;
                            }
                            uint32_t bf16x2_abs_4_1;
                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_4_1) : "r"(pairs1_3[0]));
                            unsigned int amax_pair_3_1 = bf16x2_abs_4_1;
                            #pragma unroll
                            for (int i_26 = 1; i_26 < 16; i_26++) {
                                uint32_t bf16x2_abs_1_11;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_11) : "r"(pairs1_3[i_26]));
                                uint32_t bf16x2_max_11;
                                asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_11) : "r"(amax_pair_3_1), "r"(bf16x2_abs_1_11));
                                amax_pair_3_1 = bf16x2_max_11;
                            }
                            uint16_t bf16_max_3_1;
                            asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_3_1) : "h"((uint16_t)(amax_pair_3_1 & 65535)), "h"((uint16_t)(amax_pair_3_1 >> 16)));
                            float amax_3_1;
                            asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_3_1) : "h"((uint16_t)(bf16_max_3_1)));
                            float scale_7_1 = fmaxf(amax_3_1 * 0.002232143f, 1e-12f);
                            uint16_t _cvt_rp_satfinite_ue8m0x2_f32_28;
                            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_28) : "f"(scale_7_1), "f"(scale_7_1));
                            unsigned int scale_byte_3_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_28 & 255;
                            unsigned int inverse_lane_3_1 = 254 - scale_byte_3_1 << 7;
                            unsigned int inverse_3_1 = inverse_lane_3_1 | inverse_lane_3_1 << 16;
                            alignas(8) unsigned int words_3_1[8];
                            #pragma unroll
                            for (int i_27 = 0; i_27 < 8; i_27++) {
                                uint32_t bf16x2_mul_12;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_12) : "r"(pairs1_3[i_27 * 2]), "r"(inverse_3_1));
                                uint16_t e4m3x2_bf16x2_11;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_11) : "r"(bf16x2_mul_12));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_12);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_11) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                uint32_t bf16x2_mul_1_11;
                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_11) : "r"(pairs1_3[i_27 * 2 + 1]), "r"(inverse_3_1));
                                uint16_t _cvt_satfinite_e4m3x2_bf16x2_29;
                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_29) : "r"(bf16x2_mul_1_11));
                                #else
                                {
                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_11);
                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_29) : "f"(_hi), "f"(_lo));
                                }
                                #endif
                                words_3_1[i_27] = (unsigned int)e4m3x2_bf16x2_11 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_29 << 16;
                            }
                            #pragma unroll
                            for (int k_19 = 0; k_19 < 8; k_19++) {
                                int col_19 = k_block_7 * 32 + (tid * 4 + k_19 * 4) % 32;
                                smem_v24[(row0_3 * 128 + col_19) / 4] = words_7[k_19];
                                smem_v24[(row1_3 * 128 + col_19) / 4] = words_3_1[k_19];
                            }
                            {
                                uint32_t _byte_30 = static_cast<uint32_t>(scale_byte_7) & 0xFFu;
                                uint32_t _addr_30 = static_cast<uint32_t>(smem_v26_addr + (unsigned int)(scale_base0_3 + k_block_7));
                                asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_30), "r"(_byte_30) : "memory");
                            }
                            {
                                uint32_t _byte_31 = static_cast<uint32_t>(scale_byte_3_1) & 0xFFu;
                                uint32_t _addr_31 = static_cast<uint32_t>(smem_v26_addr + (unsigned int)(scale_base1_3 + k_block_7));
                                asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_31), "r"(_byte_31) : "memory");
                            }
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncthreads();
                    if (tid == 0) {
                        int col_tile_3 = col_block * 4 + 2 + 1;
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        tma_store_2d((&x_q_store), col_tile_3 * 128, row, smem_v20_addr);
                        tma_store_3d((&x_sc_store), 0, 0, row_tile_0 * k_tiles_0 + col_tile_3, smem_v22_addr);
                        tma_store_2d((&x_t_store), row, col_tile_3 * 128, smem_v24_addr);
                        tma_store_3d((&x_sc_t_store), 0, 0, col_tile_3 * macro_tiles_0 + row_tile_0, smem_v26_addr);
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                }
            }
            if (tid == 0) {
                asm volatile("cp.async.bulk.wait_group 0;");
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(x_ready)) + ((macro_offset_0 + row) / mini_size))), "r"(static_cast<unsigned int>(1)) : "memory");
            }
            __syncthreads();
            task = next_task;
        }
    } else {
        int iteration = 0;
        int mini = 0;
        int task_1 = 0;
        int swiglu = 0;
        if (shared_tasks <= cluster - comm_clusters) {
            uint32_t fast_div_q = (mini_tasks_div.divisor != 1) ? (__umulhi((uint32_t)((unsigned int)(cluster - comm_clusters - shared_tasks)), mini_tasks_div.multiplier) >> mini_tasks_div.shift_right) : (uint32_t)((unsigned int)(cluster - comm_clusters - shared_tasks));
            uint32_t fast_div_r = (uint32_t)((unsigned int)(cluster - comm_clusters - shared_tasks)) - fast_div_q * (uint32_t)(mini_tasks_div.divisor);
            mini = (int)fast_div_q;
            task_1 = (int)fast_div_r;
            if (task_1 >= 2 * mini_gate && task_1 < 2 * mini_gate + mini_swiglu) {
                swiglu = 1;
            }
        }
        if (shared_tasks > cluster - comm_clusters && cluster - comm_clusters >= 2 * shared_gate_tasks && cluster - comm_clusters < 2 * shared_gate_tasks + shared_swiglu) {
            swiglu = 1;
        }
        int tile_word_0 = mini;
        int tile_word_1 = task_1;
        int tile_word_2 = swiglu;
        int tile_word_3 = 0;
        int tile_word_4 = 0;
        int tile_word_5 = 0;
        int tile_word_6 = 0;
        int tile_word_7 = 0;
        int tile_word_8 = 0;
        int tile_word_9 = 0;
        int tile_word_10 = 0;
        int tile_word_11 = 0;
        int tile_word_12 = 0;
        int tile_word_13 = 0;
        if (cluster < true_clusters) {
            int x = 0;
            int y = 0;
            int expert = 0;
            int k_start = 0;
            int k_end = 0;
            int first = 0;
            int col_blocks_1 = 0;
            int iterations = 0;
            int global_mini = 0;
            int macro_rows = 0;
            int macro_k = 0;
            if (shared_tasks <= cluster - comm_clusters) {
                if (task_1 < 2 * mini_gate) {
                    int gate_task = task_1;
                    if (task_1 >= mini_gate) {
                        gate_task = task_1 - mini_gate;
                    }
                    int col_blocks_0 = (intermediate + 256 - 1) / 256;
                    int x_0 = -1;
                    int y_0 = -1;
                    int expert_0 = -1;
                    int k_start_0 = 0;
                    int k_end_0 = 0;
                    int first_0 = 0;
                    int first_block = mini * (mini_size / 256);
                    int end_block = ((first_block + mini_size / 256) < (tokens / 256) ? (first_block + mini_size / 256) : (tokens / 256));
                    int block = first_block;
                    uint32_t fast_div_q_1 = (gate_col_blocks_div.divisor != 1) ? (__umulhi((uint32_t)((unsigned int)gate_task), gate_col_blocks_div.multiplier) >> gate_col_blocks_div.shift_right) : (uint32_t)((unsigned int)gate_task);
                    uint32_t fast_div_r_1 = (uint32_t)((unsigned int)gate_task) - fast_div_q_1 * (uint32_t)(gate_col_blocks_div.divisor);
                    block = first_block + (int)fast_div_q_1;
                    if (block < end_block) {
                        int index = counts[3 * experts + block];
                        int offset = counts[experts + index] / 256;
                        int first_row = ((first_block) > (offset) ? (first_block) : (offset));
                        int _min_32 = ((end_block) < (offset + counts[index] / 256) ? (end_block) : (offset + counts[index] / 256));
                        int rows = _min_32 - first_row;
                        int supergroup = (gate_task - (first_row - first_block) * col_blocks_0) / (rows * 8);
                        int full_cols = col_blocks_0 / 8 * 8;
                        int row_4 = 0;
                        int col_20 = 0;
                        if (gate_task - (first_row - first_block) * col_blocks_0 < rows * full_cols) {
                            row_4 = (gate_task - (first_row - first_block) * col_blocks_0) % (rows * 8) / 8;
                            col_20 = supergroup * 8 + (gate_task - (first_row - first_block) * col_blocks_0) % 8;
                        } else if (col_blocks_0 > full_cols) {
                            row_4 = (gate_task - (first_row - first_block) * col_blocks_0 - rows * full_cols) / (col_blocks_0 - full_cols);
                            col_20 = full_cols + (gate_task - (first_row - first_block) * col_blocks_0 - rows * full_cols) % (col_blocks_0 - full_cols);
                        }
                        if ((supergroup & 1) != 0) {
                            row_4 = rows - row_4 - 1;
                        }
                        x_0 = first_row + row_4;
                        y_0 = col_20;
                        expert_0 = index;
                    }
                    int iterations_7 = hidden / 128;
                    int global_mini_8 = mini;
                    int macro_rows_9 = 0;
                    int macro_k_10 = 0;
                    x = x_0;
                    y = y_0;
                    expert = expert_0;
                    k_start = k_start_0;
                    k_end = k_end_0;
                    first = first_0;
                    col_blocks_1 = col_blocks_0;
                    iterations = iterations_7;
                    global_mini = global_mini_8;
                    macro_rows = macro_rows_9;
                    macro_k = macro_k_10;
                }
            }
            tile_word_3 = x;
            tile_word_4 = y;
            tile_word_5 = expert;
            tile_word_6 = k_start;
            tile_word_7 = k_end;
            tile_word_8 = first;
            tile_word_9 = col_blocks_1;
            tile_word_10 = iterations;
            tile_word_11 = global_mini;
            tile_word_12 = macro_rows;
            tile_word_13 = macro_k;
        }
        while (cluster >= 0 && cluster < true_clusters) {
            if (tid / 32 == 5) {
                if (warp == 5) {
                    if (elect_sync()) {
                        if (cta_rank_0 == 0) {
                            int _parity_schedule_finished = (int)((unsigned int)iteration % 2) ^ 1;
                            mbarrier_wait_cluster_hint(schedule_finished_addr, _parity_schedule_finished, 10000000);
                            asm volatile(
                                "clusterlaunchcontrol.try_cancel.async.shared::cta"
                                    ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                                    " [%0], [%1];"
                                :: "r"(flat_view_addr + 0 * 16 + 0 * 16), "r"(schedule_arrived_addr + 0 * 8)
                                : "memory");
                        }
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(schedule_arrived_addr), "r"((uint32_t)(16)) : "memory");
                    }
                }
            }
            int compute = cluster - comm_clusters;
            if (compute < shared_gate_tasks) {
                int col_blocks_2 = (intermediate + 512 - 1) / 512;
                int x_1 = -1;
                int y_1 = -1;
                int expert_1 = -1;
                int k_start_1 = 0;
                int k_end_1 = 0;
                int first_1 = 0;
                int row_blocks = local_tokens / 256;
                if (row_blocks > 0 && compute < row_blocks * col_blocks_2) {
                    int supergroup_1 = compute / (row_blocks * 8);
                    int full_cols_1 = col_blocks_2 / 8 * 8;
                    int row_5 = 0;
                    int col_21 = 0;
                    if (compute < row_blocks * full_cols_1) {
                        row_5 = compute % (row_blocks * 8) / 8;
                        col_21 = supergroup_1 * 8 + compute % 8;
                    } else if (col_blocks_2 > full_cols_1) {
                        row_5 = (compute - row_blocks * full_cols_1) / (col_blocks_2 - full_cols_1);
                        col_21 = full_cols_1 + (compute - row_blocks * full_cols_1) % (col_blocks_2 - full_cols_1);
                    }
                    if ((supergroup_1 & 1) != 0) {
                        row_5 = row_blocks - row_5 - 1;
                    }
                    x_1 = row_5;
                    y_1 = col_21;
                    expert_1 = 0;
                }
                int has_hi = 0;
                has_hi = (int)((y_1 * 2 + 1) * 256 < intermediate);
                int global_mini_1 = 0;
                int macro_rows_1 = 0;
                int iterations_1 = hidden / 64;
                if (expert_1 < 0) {
                    if (tid == 0) {
                    }
                } else {
                    if (tid / 32 == 7) {
                        if (warp == 7) {
                            if (elect_sync()) {
                                {
                                    int _min_33 = ((mini_size) < (tokens - global_mini_1 * mini_size) ? (mini_size) : (tokens - global_mini_1 * mini_size));
                                    int mini_rows = ((0) > (_min_33) ? (0) : (_min_33));
                                    int required = (mini_rows + 127) / 128 * ((hidden + 511) / 512);
                                }
                                if (gemm_layout != 0) {
                                    int _stage_gemm_finished = (int)((unsigned int)(gemm_deep + 6 - 1) % 6);
                                    int _parity_gemm_finished = (int)((unsigned int)(gemm_deep + 6 - 1) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished) * 8, _parity_gemm_finished);
                                    int _stage_gemm_finished_1 = (int)((unsigned int)(gemm_deep + 6 - 2) % 6);
                                    int _parity_gemm_finished_1 = (int)((unsigned int)(gemm_deep + 6 - 2) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_1) * 8, _parity_gemm_finished_1);
                                    int _stage_gemm_finished_2 = (int)((unsigned int)(gemm_deep + 6 - 3) % 6);
                                    int _parity_gemm_finished_2 = (int)((unsigned int)(gemm_deep + 6 - 3) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_2) * 8, _parity_gemm_finished_2);
                                    int _stage_gemm_finished_3 = (int)((unsigned int)(gemm_deep + 6 - 4) % 6);
                                    int _parity_gemm_finished_3 = (int)((unsigned int)(gemm_deep + 6 - 4) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_3) * 8, _parity_gemm_finished_3);
                                    int _stage_gemm_finished_4 = (int)((unsigned int)(gemm_deep + 6 - 5) % 6);
                                    int _parity_gemm_finished_4 = (int)((unsigned int)(gemm_deep + 6 - 5) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_4) * 8, _parity_gemm_finished_4);
                                    int _stage_gemm_finished_5 = (int)((unsigned int)(gemm_deep + 6 - 6) % 6);
                                    int _parity_gemm_finished_5 = (int)((unsigned int)(gemm_deep + 6 - 6) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_5) * 8, _parity_gemm_finished_5);
                                }
                                #pragma unroll 1
                                for (int idx = 0; idx < iterations_1; idx++) {
                                    int _stage_gemm_finished4 = (int)((unsigned int)(gemm_wide + idx) % 4);
                                    int _parity_gemm_finished4 = (int)((unsigned int)(gemm_wide + idx) / 4 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4) * 8, _parity_gemm_finished4);
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                        :: "r"(a_smem_addr + (unsigned int)(gemm_wide + idx) % 4 * 16384), "l"((&x_shared)), "r"(0), "r"(x_1 * 256 + cta_rank_0 * 128), "r"(idx), "r"(0), "r"(0),
                                           "r"(((gemm_arrived4_addr + ((int)((unsigned int)(gemm_wide + idx) % 4)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                        :: "r"(b_smem_addr + (unsigned int)(gemm_wide + idx) % 4 * 16384), "l"((&wg_shared)), "r"(0), "r"(y_1 * 2 * 256 + cta_rank_0 * 128), "r"(idx), "r"(expert_1), "r"(0),
                                           "r"(((gemm_arrived4_addr + ((int)((unsigned int)(gemm_wide + idx) % 4)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                        :: "r"(b_hi_addr + (unsigned int)(gemm_wide + idx) % 4 * 16384), "l"((&wg_shared)), "r"(0), "r"((y_1 * 2 + 1) * 256 + cta_rank_0 * 128), "r"(idx), "r"(expert_1), "r"(0),
                                           "r"(((gemm_arrived4_addr + ((int)((unsigned int)(gemm_wide + idx) % 4)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                }
                            }
                        }
                    } else if (tid / 32 == 4 && cta_rank_0 == 0) {
                        if (warp == 4) {
                            if (elect_sync()) {
                                int _stage_output_finished = (int)((unsigned int)gemm_acc_tiles % 2);
                                int _parity_output_finished = (int)((unsigned int)gemm_acc_tiles / 2 % 2) ^ 1;
                                mbarrier_wait(output_finished_addr + (_stage_output_finished) * 8, _parity_output_finished);
                                int _stage_output_finished_1 = (int)((unsigned int)(gemm_acc_tiles + 1) % 2);
                                int _parity_output_finished_1 = (int)((unsigned int)(gemm_acc_tiles + 1) / 2 % 2) ^ 1;
                                mbarrier_wait(output_finished_addr + (_stage_output_finished_1) * 8, _parity_output_finished_1);
                                int _stage_prefix_released = (int)((unsigned int)gemm_acc_tiles % 2);
                                int _parity_prefix_released = (int)((unsigned int)gemm_acc_tiles / 2 % 2) ^ 1;
                                mbarrier_wait(prefix_released_addr + (_stage_prefix_released) * 8, _parity_prefix_released);
                                int _stage_prefix_released_1 = (int)((unsigned int)(gemm_acc_tiles + 1) % 2);
                                int _parity_prefix_released_1 = (int)((unsigned int)(gemm_acc_tiles + 1) / 2 % 2) ^ 1;
                                mbarrier_wait(prefix_released_addr + (_stage_prefix_released_1) * 8, _parity_prefix_released_1);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                #pragma unroll 1
                                for (int idx_1 = 0; idx_1 < iterations_1; idx_1++) {
                                    mbarrier_arrive_expect_tx(gemm_arrived4_addr + ((int)((unsigned int)(gemm_wide + idx_1) % 4)) * 8, 98304);
                                    int _stage_gemm_arrived4 = (int)((unsigned int)(gemm_wide + idx_1) % 4);
                                    int _parity_gemm_arrived4 = (int)((unsigned int)(gemm_wide + idx_1) / 4 % 2);
                                    mbarrier_wait(gemm_arrived4_addr + (_stage_gemm_arrived4) * 8, _parity_gemm_arrived4);
                                    int _smem_desc_lo_34 = (((a_smem_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_wide + idx_1) % 4)) * 1024;
                                    int _smem_desc_lo_35 = (((b_smem_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_wide + idx_1) % 4)) * 1024;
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
            "mov.b32 id, 272630928;\n\t"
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
            :: "r"(_smem_desc_lo_34), "r"(_smem_desc_lo_35), "r"(tmem_accumulator), "r"(((idx_1 == 0) ? 0 : 1)) : "memory");
                                    int _smem_desc_lo_36 = (((a_smem_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_wide + idx_1) % 4)) * 1024;
                                    int _smem_desc_lo_37 = (((b_hi_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_wide + idx_1) % 4)) * 1024;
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
            "mov.b32 id, 272630928;\n\t"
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
            :: "r"(_smem_desc_lo_36), "r"(_smem_desc_lo_37), "r"((tmem_accumulator + (256))), "r"(((idx_1 == 0) ? 0 : 1)) : "memory");
                                    tcgen05_commit_cg2_multicast(gemm_finished4_addr + ((int)((unsigned int)(gemm_wide + idx_1) % 4)) * 8, (uint16_t)(3));
                                }
                                tcgen05_commit_cg2_multicast(output_arrived_addr, (uint16_t)(3));
                            }
                        }
                    } else {
                        if (tid < 128) {
                            int _parity_output_arrived = (int)((unsigned int)gemm_out0 % 2);
                            mbarrier_wait(output_arrived_addr, _parity_output_arrived);
                            alignas(8) unsigned int packed[128];
                            #pragma unroll
                            for (int grp = 0; grp < 4; grp++) {
                                unsigned int col0 = (unsigned int)(grp * 64);
                                unsigned int col1 = (unsigned int)(grp * 64 + 32);
                                unsigned int row0_4 = taddr_1 + (unsigned int)(tid / 32 * 32 << 16);
                                unsigned int row1_4 = taddr_1 + (unsigned int)(tid / 32 * 32 + 16 << 16);
                                alignas(8) float tmem_load_0[16];
                                alignas(8) float tmem_load_1[16];
                                alignas(8) float tmem_load_2[16];
                                alignas(8) float tmem_load_3[16];
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0[15]))
                                    : "r"(row0_4 + col0));
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1[15]))
                                    : "r"(row1_4 + col0));
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2[15]))
                                    : "r"(row0_4 + col1));
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3[15]))
                                    : "r"(row1_4 + col1));
                                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                #pragma unroll
                                for (int pair = 0; pair < 8; pair++) {
                                    packed[grp * 32 + pair] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_0[pair * 2], tmem_load_0[pair * 2 + 1])));
                                    packed[grp * 32 + 8 + pair] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1[pair * 2], tmem_load_1[pair * 2 + 1])));
                                    packed[grp * 32 + 16 + pair] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_2[pair * 2], tmem_load_2[pair * 2 + 1])));
                                    packed[grp * 32 + 24 + pair] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_3[pair * 2], tmem_load_3[pair * 2 + 1])));
                                }
                            }
                            int last = 1;
                            last = 1 - has_hi;
                            if (last != 0) {
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile(
                                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                        :: "r"((output_finished_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                    asm volatile(
                                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                        :: "r"((prefix_released_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                    asm volatile(
                                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                        :: "r"((output_finished_addr + ((int)((unsigned int)(gemm_acc_tiles + 1) % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                    asm volatile(
                                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                        :: "r"((prefix_released_addr + ((int)((unsigned int)(gemm_acc_tiles + 1) % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                }
                            }
                            if (tid == 0) {
                                int previous_offset = macro_size;
                                int output_row = x_1 * 256 + cta_rank_0 * 128;
                                int _min_38 = ((macro_size) < (tokens - previous_offset) ? (macro_size) : (tokens - previous_offset));
                                if (output_row < _min_38) {
                                }
                            }
                            #pragma unroll
                            for (int chunk = 0; chunk < 8; chunk++) {
                                if (tid == 0) {
                                    asm volatile("cp.async.bulk.wait_group.read 2;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                int warp_0 = tid / 32;
                                int lane_1 = tid % 32;
                                #pragma unroll
                                for (int half_4 = 0; half_4 < 2; half_4++) {
                                    #pragma unroll
                                    for (int col_tile = 0; col_tile < 2; col_tile++) {
                                        int row_6 = warp_0 * 32 + half_4 * 16 + lane_1 % 16;
                                        int col_22 = col_tile * 16 + lane_1 / 16 * 8;
                                        unsigned int address = d_smem_addr + (unsigned int)(chunk % 3 * 8192) + (unsigned int)((row_6 * 32 + col_22) * 2);
                                        address = address ^ (address & 511) >> 7 << 4;
                                        int offset_1 = chunk * 16 + half_4 * 8 + col_tile * 4;
                                        uint32_t _stmatrix_addr_39 = static_cast<uint32_t>(address);
                                        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                            :: "r"(_stmatrix_addr_39), "r"(*reinterpret_cast<const uint32_t*>(&packed[offset_1])), "r"(*reinterpret_cast<const uint32_t*>(&packed[offset_1 + 1])), "r"(*reinterpret_cast<const uint32_t*>(&packed[offset_1 + 2])), "r"(*reinterpret_cast<const uint32_t*>(&packed[offset_1 + 3]))
                                            : "memory");
                                    }
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2, %3, %4, %5}], [%6], %7;"
                                        :: "l"((&gate_shared_out)), "r"(0), "r"(x_1 * 256 + cta_rank_0 * 128), "r"(y_1 * 2 * 8 + chunk), "r"(0), "r"(0), "r"(d_smem_addr + (unsigned int)(chunk % 3 * 8192)), "l"(0x12F0000000000000ULL) : "memory");
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                            }
                            if (has_hi != 0) {
                                alignas(8) unsigned int packed_0[128];
                                #pragma unroll
                                for (int grp_1 = 0; grp_1 < 4; grp_1++) {
                                    unsigned int col0_1 = 256 + (unsigned int)(grp_1 * 64);
                                    unsigned int col1_1 = 256 + (unsigned int)(grp_1 * 64 + 32);
                                    unsigned int row0_5 = taddr_1 + (unsigned int)(tid / 32 * 32 << 16);
                                    unsigned int row1_5 = taddr_1 + (unsigned int)(tid / 32 * 32 + 16 << 16);
                                    alignas(8) float tmem_load_1_0[16];
                                    alignas(8) float tmem_load_1_1[16];
                                    alignas(8) float tmem_load_1_2[16];
                                    alignas(8) float tmem_load_1_3[16];
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0[15]))
                                        : "r"(row0_5 + col0_1));
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1[15]))
                                        : "r"(row1_5 + col0_1));
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2[15]))
                                        : "r"(row0_5 + col1_1));
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3[15]))
                                        : "r"(row1_5 + col1_1));
                                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                    #pragma unroll
                                    for (int pair_1 = 0; pair_1 < 8; pair_1++) {
                                        packed_0[grp_1 * 32 + pair_1] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_0[pair_1 * 2], tmem_load_1_0[pair_1 * 2 + 1])));
                                        packed_0[grp_1 * 32 + 8 + pair_1] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_1[pair_1 * 2], tmem_load_1_1[pair_1 * 2 + 1])));
                                        packed_0[grp_1 * 32 + 16 + pair_1] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_2[pair_1 * 2], tmem_load_1_2[pair_1 * 2 + 1])));
                                        packed_0[grp_1 * 32 + 24 + pair_1] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_3[pair_1 * 2], tmem_load_1_3[pair_1 * 2 + 1])));
                                    }
                                }
                                int last_1 = 1;
                                if (last_1 != 0) {
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile(
                                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                            :: "r"((output_finished_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                        asm volatile(
                                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                            :: "r"((prefix_released_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                        asm volatile(
                                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                            :: "r"((output_finished_addr + ((int)((unsigned int)(gemm_acc_tiles + 1) % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                        asm volatile(
                                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                            :: "r"((prefix_released_addr + ((int)((unsigned int)(gemm_acc_tiles + 1) % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                    }
                                }
                                #pragma unroll
                                for (int chunk_1 = 0; chunk_1 < 8; chunk_1++) {
                                    if (tid == 0) {
                                        asm volatile("cp.async.bulk.wait_group.read 2;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    int warp_0_1 = tid / 32;
                                    int lane_2 = tid % 32;
                                    #pragma unroll
                                    for (int half_5 = 0; half_5 < 2; half_5++) {
                                        #pragma unroll
                                        for (int col_tile_4 = 0; col_tile_4 < 2; col_tile_4++) {
                                            int row_7 = warp_0_1 * 32 + half_5 * 16 + lane_2 % 16;
                                            int col_23 = col_tile_4 * 16 + lane_2 / 16 * 8;
                                            unsigned int address_1 = d_smem_addr + (unsigned int)((8 + chunk_1) % 3 * 8192) + (unsigned int)((row_7 * 32 + col_23) * 2);
                                            address_1 = address_1 ^ (address_1 & 511) >> 7 << 4;
                                            int offset_2 = chunk_1 * 16 + half_5 * 8 + col_tile_4 * 4;
                                            uint32_t _stmatrix_addr_40 = static_cast<uint32_t>(address_1);
                                            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                                :: "r"(_stmatrix_addr_40), "r"(*reinterpret_cast<const uint32_t*>(&packed_0[offset_2])), "r"(*reinterpret_cast<const uint32_t*>(&packed_0[offset_2 + 1])), "r"(*reinterpret_cast<const uint32_t*>(&packed_0[offset_2 + 2])), "r"(*reinterpret_cast<const uint32_t*>(&packed_0[offset_2 + 3]))
                                                : "memory");
                                        }
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.5d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2, %3, %4, %5}], [%6], %7;"
                                            :: "l"((&gate_shared_out)), "r"(0), "r"(x_1 * 256 + cta_rank_0 * 128), "r"((y_1 * 2 + 1) * 8 + chunk_1), "r"(0), "r"(0), "r"(d_smem_addr + (unsigned int)((8 + chunk_1) % 3 * 8192)), "l"(0x12F0000000000000ULL) : "memory");
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                }
                            }
                            if (tid == 0) {
                                asm volatile("cp.async.bulk.wait_group.read 0;");
                            }
                            asm volatile("barrier.sync 4, 128;" ::: "memory");
                            if (tid / 32 == 0) {
                                if (warp == 0) {
                                    if (elect_sync()) {
                                        asm volatile("cp.async.bulk.wait_group 0;");
                                        bool enabled_value = 1;
                                        if (enabled_value != 0) {
                                            asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(gate_ready)) + ((macro_rows_1 + x_1) * (intermediate / 256) + y_1 * 2))), "r"(static_cast<unsigned int>(1)) : "memory");
                                        }
                                        if (has_hi != 0) {
                                            asm volatile("cp.async.bulk.wait_group 0;");
                                            bool enabled_value_0 = 1;
                                            if (enabled_value_0 != 0) {
                                                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(gate_ready)) + ((macro_rows_1 + x_1) * (intermediate / 256) + y_1 * 2 + 1))), "r"(static_cast<unsigned int>(1)) : "memory");
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    gemm_wide += iterations_1;
                    gemm_layout += -gemm_layout;
                    gemm_out0 += 1;
                    gemm_acc_tiles += 2;
                }
            } else if (compute < 2 * shared_gate_tasks) {
                int col_blocks_3 = (intermediate + 512 - 1) / 512;
                int x_2 = -1;
                int y_2 = -1;
                int expert_2 = -1;
                int k_start_2 = 0;
                int k_end_2 = 0;
                int first_2 = 0;
                int row_blocks_1 = local_tokens / 256;
                if (row_blocks_1 > 0 && compute - shared_gate_tasks < row_blocks_1 * col_blocks_3) {
                    int supergroup_2 = (compute - shared_gate_tasks) / (row_blocks_1 * 8);
                    int full_cols_2 = col_blocks_3 / 8 * 8;
                    int row_8 = 0;
                    int col_24 = 0;
                    if (compute - shared_gate_tasks < row_blocks_1 * full_cols_2) {
                        row_8 = (compute - shared_gate_tasks) % (row_blocks_1 * 8) / 8;
                        col_24 = supergroup_2 * 8 + (compute - shared_gate_tasks) % 8;
                    } else if (col_blocks_3 > full_cols_2) {
                        row_8 = (compute - shared_gate_tasks - row_blocks_1 * full_cols_2) / (col_blocks_3 - full_cols_2);
                        col_24 = full_cols_2 + (compute - shared_gate_tasks - row_blocks_1 * full_cols_2) % (col_blocks_3 - full_cols_2);
                    }
                    if ((supergroup_2 & 1) != 0) {
                        row_8 = row_blocks_1 - row_8 - 1;
                    }
                    x_2 = row_8;
                    y_2 = col_24;
                    expert_2 = 0;
                }
                int has_hi_1 = 0;
                has_hi_1 = (int)((y_2 * 2 + 1) * 256 < intermediate);
                int global_mini_2 = 0;
                int macro_rows_2 = 0;
                int iterations_2 = hidden / 64;
                if (expert_2 < 0) {
                    if (tid == 0) {
                    }
                } else {
                    if (tid / 32 == 7) {
                        if (warp == 7) {
                            if (elect_sync()) {
                                {
                                    int _min_41 = ((mini_size) < (tokens - global_mini_2 * mini_size) ? (mini_size) : (tokens - global_mini_2 * mini_size));
                                    int mini_rows_1 = ((0) > (_min_41) ? (0) : (_min_41));
                                    int required_1 = (mini_rows_1 + 127) / 128 * ((hidden + 511) / 512);
                                }
                                if (gemm_layout != 0) {
                                    int _stage_gemm_finished_6 = (int)((unsigned int)(gemm_deep + 6 - 1) % 6);
                                    int _parity_gemm_finished_6 = (int)((unsigned int)(gemm_deep + 6 - 1) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_6) * 8, _parity_gemm_finished_6);
                                    int _stage_gemm_finished_7 = (int)((unsigned int)(gemm_deep + 6 - 2) % 6);
                                    int _parity_gemm_finished_7 = (int)((unsigned int)(gemm_deep + 6 - 2) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_7) * 8, _parity_gemm_finished_7);
                                    int _stage_gemm_finished_8 = (int)((unsigned int)(gemm_deep + 6 - 3) % 6);
                                    int _parity_gemm_finished_8 = (int)((unsigned int)(gemm_deep + 6 - 3) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_8) * 8, _parity_gemm_finished_8);
                                    int _stage_gemm_finished_9 = (int)((unsigned int)(gemm_deep + 6 - 4) % 6);
                                    int _parity_gemm_finished_9 = (int)((unsigned int)(gemm_deep + 6 - 4) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_9) * 8, _parity_gemm_finished_9);
                                    int _stage_gemm_finished_10 = (int)((unsigned int)(gemm_deep + 6 - 5) % 6);
                                    int _parity_gemm_finished_10 = (int)((unsigned int)(gemm_deep + 6 - 5) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_10) * 8, _parity_gemm_finished_10);
                                    int _stage_gemm_finished_11 = (int)((unsigned int)(gemm_deep + 6 - 6) % 6);
                                    int _parity_gemm_finished_11 = (int)((unsigned int)(gemm_deep + 6 - 6) / 6 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_11) * 8, _parity_gemm_finished_11);
                                }
                                #pragma unroll 1
                                for (int idx_2 = 0; idx_2 < iterations_2; idx_2++) {
                                    int _stage_gemm_finished4_1 = (int)((unsigned int)(gemm_wide + idx_2) % 4);
                                    int _parity_gemm_finished4_1 = (int)((unsigned int)(gemm_wide + idx_2) / 4 % 2) ^ 1;
                                    mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4_1) * 8, _parity_gemm_finished4_1);
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                        :: "r"(a_smem_addr + (unsigned int)(gemm_wide + idx_2) % 4 * 16384), "l"((&x_shared)), "r"(0), "r"(x_2 * 256 + cta_rank_0 * 128), "r"(idx_2), "r"(0), "r"(0),
                                           "r"(((gemm_arrived4_addr + ((int)((unsigned int)(gemm_wide + idx_2) % 4)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                        :: "r"(b_smem_addr + (unsigned int)(gemm_wide + idx_2) % 4 * 16384), "l"((&wu_shared)), "r"(0), "r"(y_2 * 2 * 256 + cta_rank_0 * 128), "r"(idx_2), "r"(expert_2), "r"(0),
                                           "r"(((gemm_arrived4_addr + ((int)((unsigned int)(gemm_wide + idx_2) % 4)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                        :: "r"(b_hi_addr + (unsigned int)(gemm_wide + idx_2) % 4 * 16384), "l"((&wu_shared)), "r"(0), "r"((y_2 * 2 + 1) * 256 + cta_rank_0 * 128), "r"(idx_2), "r"(expert_2), "r"(0),
                                           "r"(((gemm_arrived4_addr + ((int)((unsigned int)(gemm_wide + idx_2) % 4)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                }
                            }
                        }
                    } else if (tid / 32 == 4 && cta_rank_0 == 0) {
                        if (warp == 4) {
                            if (elect_sync()) {
                                int _stage_output_finished_2 = (int)((unsigned int)gemm_acc_tiles % 2);
                                int _parity_output_finished_2 = (int)((unsigned int)gemm_acc_tiles / 2 % 2) ^ 1;
                                mbarrier_wait(output_finished_addr + (_stage_output_finished_2) * 8, _parity_output_finished_2);
                                int _stage_output_finished_3 = (int)((unsigned int)(gemm_acc_tiles + 1) % 2);
                                int _parity_output_finished_3 = (int)((unsigned int)(gemm_acc_tiles + 1) / 2 % 2) ^ 1;
                                mbarrier_wait(output_finished_addr + (_stage_output_finished_3) * 8, _parity_output_finished_3);
                                int _stage_prefix_released_2 = (int)((unsigned int)gemm_acc_tiles % 2);
                                int _parity_prefix_released_2 = (int)((unsigned int)gemm_acc_tiles / 2 % 2) ^ 1;
                                mbarrier_wait(prefix_released_addr + (_stage_prefix_released_2) * 8, _parity_prefix_released_2);
                                int _stage_prefix_released_3 = (int)((unsigned int)(gemm_acc_tiles + 1) % 2);
                                int _parity_prefix_released_3 = (int)((unsigned int)(gemm_acc_tiles + 1) / 2 % 2) ^ 1;
                                mbarrier_wait(prefix_released_addr + (_stage_prefix_released_3) * 8, _parity_prefix_released_3);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                #pragma unroll 1
                                for (int idx_3 = 0; idx_3 < iterations_2; idx_3++) {
                                    mbarrier_arrive_expect_tx(gemm_arrived4_addr + ((int)((unsigned int)(gemm_wide + idx_3) % 4)) * 8, 98304);
                                    int _stage_gemm_arrived4_1 = (int)((unsigned int)(gemm_wide + idx_3) % 4);
                                    int _parity_gemm_arrived4_1 = (int)((unsigned int)(gemm_wide + idx_3) / 4 % 2);
                                    mbarrier_wait(gemm_arrived4_addr + (_stage_gemm_arrived4_1) * 8, _parity_gemm_arrived4_1);
                                    int _smem_desc_lo_42 = (((a_smem_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_wide + idx_3) % 4)) * 1024;
                                    int _smem_desc_lo_43 = (((b_smem_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_wide + idx_3) % 4)) * 1024;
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
            "mov.b32 id, 272630928;\n\t"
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
            :: "r"(_smem_desc_lo_42), "r"(_smem_desc_lo_43), "r"(tmem_accumulator), "r"(((idx_3 == 0) ? 0 : 1)) : "memory");
                                    int _smem_desc_lo_44 = (((a_smem_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_wide + idx_3) % 4)) * 1024;
                                    int _smem_desc_lo_45 = (((b_hi_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_wide + idx_3) % 4)) * 1024;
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
            "mov.b32 id, 272630928;\n\t"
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
            :: "r"(_smem_desc_lo_44), "r"(_smem_desc_lo_45), "r"((tmem_accumulator + (256))), "r"(((idx_3 == 0) ? 0 : 1)) : "memory");
                                    tcgen05_commit_cg2_multicast(gemm_finished4_addr + ((int)((unsigned int)(gemm_wide + idx_3) % 4)) * 8, (uint16_t)(3));
                                }
                                tcgen05_commit_cg2_multicast(output_arrived_addr, (uint16_t)(3));
                            }
                        }
                    } else {
                        if (tid < 128) {
                            int _parity_output_arrived_1 = (int)((unsigned int)gemm_out0 % 2);
                            mbarrier_wait(output_arrived_addr, _parity_output_arrived_1);
                            alignas(8) unsigned int packed_1[128];
                            #pragma unroll
                            for (int grp_2 = 0; grp_2 < 4; grp_2++) {
                                unsigned int col0_2 = (unsigned int)(grp_2 * 64);
                                unsigned int col1_2 = (unsigned int)(grp_2 * 64 + 32);
                                unsigned int row0_6 = taddr_1 + (unsigned int)(tid / 32 * 32 << 16);
                                unsigned int row1_6 = taddr_1 + (unsigned int)(tid / 32 * 32 + 16 << 16);
                                alignas(8) float tmem_load_0_1[16];
                                alignas(8) float tmem_load_1_4[16];
                                alignas(8) float tmem_load_2_1[16];
                                alignas(8) float tmem_load_3_1[16];
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_0_1[15]))
                                    : "r"(row0_6 + col0_2));
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_4[15]))
                                    : "r"(row1_6 + col0_2));
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_2_1[15]))
                                    : "r"(row0_6 + col1_2));
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_3_1[15]))
                                    : "r"(row1_6 + col1_2));
                                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                #pragma unroll
                                for (int pair_2 = 0; pair_2 < 8; pair_2++) {
                                    packed_1[grp_2 * 32 + pair_2] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_0_1[pair_2 * 2], tmem_load_0_1[pair_2 * 2 + 1])));
                                    packed_1[grp_2 * 32 + 8 + pair_2] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_4[pair_2 * 2], tmem_load_1_4[pair_2 * 2 + 1])));
                                    packed_1[grp_2 * 32 + 16 + pair_2] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_2_1[pair_2 * 2], tmem_load_2_1[pair_2 * 2 + 1])));
                                    packed_1[grp_2 * 32 + 24 + pair_2] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_3_1[pair_2 * 2], tmem_load_3_1[pair_2 * 2 + 1])));
                                }
                            }
                            int last_2 = 1;
                            last_2 = 1 - has_hi_1;
                            if (last_2 != 0) {
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile(
                                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                        :: "r"((output_finished_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                    asm volatile(
                                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                        :: "r"((prefix_released_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                    asm volatile(
                                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                        :: "r"((output_finished_addr + ((int)((unsigned int)(gemm_acc_tiles + 1) % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                    asm volatile(
                                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                        :: "r"((prefix_released_addr + ((int)((unsigned int)(gemm_acc_tiles + 1) % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                }
                            }
                            if (tid == 0) {
                                int previous_offset_1 = macro_size;
                                int output_row_1 = x_2 * 256 + cta_rank_0 * 128;
                                int _min_46 = ((macro_size) < (tokens - previous_offset_1) ? (macro_size) : (tokens - previous_offset_1));
                                if (output_row_1 < _min_46) {
                                }
                            }
                            #pragma unroll
                            for (int chunk_2 = 0; chunk_2 < 8; chunk_2++) {
                                if (tid == 0) {
                                    asm volatile("cp.async.bulk.wait_group.read 2;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                int warp_0_2 = tid / 32;
                                int lane_3 = tid % 32;
                                #pragma unroll
                                for (int half_6 = 0; half_6 < 2; half_6++) {
                                    #pragma unroll
                                    for (int col_tile_5 = 0; col_tile_5 < 2; col_tile_5++) {
                                        int row_9 = warp_0_2 * 32 + half_6 * 16 + lane_3 % 16;
                                        int col_25 = col_tile_5 * 16 + lane_3 / 16 * 8;
                                        unsigned int address_2 = d_smem_addr + (unsigned int)(chunk_2 % 3 * 8192) + (unsigned int)((row_9 * 32 + col_25) * 2);
                                        address_2 = address_2 ^ (address_2 & 511) >> 7 << 4;
                                        int offset_3 = chunk_2 * 16 + half_6 * 8 + col_tile_5 * 4;
                                        uint32_t _stmatrix_addr_47 = static_cast<uint32_t>(address_2);
                                        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                            :: "r"(_stmatrix_addr_47), "r"(*reinterpret_cast<const uint32_t*>(&packed_1[offset_3])), "r"(*reinterpret_cast<const uint32_t*>(&packed_1[offset_3 + 1])), "r"(*reinterpret_cast<const uint32_t*>(&packed_1[offset_3 + 2])), "r"(*reinterpret_cast<const uint32_t*>(&packed_1[offset_3 + 3]))
                                            : "memory");
                                    }
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2, %3, %4, %5}], [%6], %7;"
                                        :: "l"((&up_shared_out)), "r"(0), "r"(x_2 * 256 + cta_rank_0 * 128), "r"(y_2 * 2 * 8 + chunk_2), "r"(0), "r"(0), "r"(d_smem_addr + (unsigned int)(chunk_2 % 3 * 8192)), "l"(0x12F0000000000000ULL) : "memory");
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                            }
                            if (has_hi_1 != 0) {
                                alignas(8) unsigned int packed_0_1[128];
                                #pragma unroll
                                for (int grp_3 = 0; grp_3 < 4; grp_3++) {
                                    unsigned int col0_3 = 256 + (unsigned int)(grp_3 * 64);
                                    unsigned int col1_3 = 256 + (unsigned int)(grp_3 * 64 + 32);
                                    unsigned int row0_7 = taddr_1 + (unsigned int)(tid / 32 * 32 << 16);
                                    unsigned int row1_7 = taddr_1 + (unsigned int)(tid / 32 * 32 + 16 << 16);
                                    alignas(8) float tmem_load_1_0_1[16];
                                    alignas(8) float tmem_load_1_1_1[16];
                                    alignas(8) float tmem_load_1_2_1[16];
                                    alignas(8) float tmem_load_1_3_1[16];
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_0_1[15]))
                                        : "r"(row0_7 + col0_3));
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_1_1[15]))
                                        : "r"(row1_7 + col0_3));
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_2_1[15]))
                                        : "r"(row0_7 + col1_3));
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&tmem_load_1_3_1[15]))
                                        : "r"(row1_7 + col1_3));
                                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                    #pragma unroll
                                    for (int pair_3 = 0; pair_3 < 8; pair_3++) {
                                        packed_0_1[grp_3 * 32 + pair_3] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_0_1[pair_3 * 2], tmem_load_1_0_1[pair_3 * 2 + 1])));
                                        packed_0_1[grp_3 * 32 + 8 + pair_3] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_1_1[pair_3 * 2], tmem_load_1_1_1[pair_3 * 2 + 1])));
                                        packed_0_1[grp_3 * 32 + 16 + pair_3] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_2_1[pair_3 * 2], tmem_load_1_2_1[pair_3 * 2 + 1])));
                                        packed_0_1[grp_3 * 32 + 24 + pair_3] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_3_1[pair_3 * 2], tmem_load_1_3_1[pair_3 * 2 + 1])));
                                    }
                                }
                                int last_1_1 = 1;
                                if (last_1_1 != 0) {
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile(
                                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                            :: "r"((output_finished_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                        asm volatile(
                                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                            :: "r"((prefix_released_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                        asm volatile(
                                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                            :: "r"((output_finished_addr + ((int)((unsigned int)(gemm_acc_tiles + 1) % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                        asm volatile(
                                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                            :: "r"((prefix_released_addr + ((int)((unsigned int)(gemm_acc_tiles + 1) % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                    }
                                }
                                #pragma unroll
                                for (int chunk_3 = 0; chunk_3 < 8; chunk_3++) {
                                    if (tid == 0) {
                                        asm volatile("cp.async.bulk.wait_group.read 2;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    int warp_0_3 = tid / 32;
                                    int lane_4 = tid % 32;
                                    #pragma unroll
                                    for (int half_7 = 0; half_7 < 2; half_7++) {
                                        #pragma unroll
                                        for (int col_tile_6 = 0; col_tile_6 < 2; col_tile_6++) {
                                            int row_10 = warp_0_3 * 32 + half_7 * 16 + lane_4 % 16;
                                            int col_26 = col_tile_6 * 16 + lane_4 / 16 * 8;
                                            unsigned int address_3 = d_smem_addr + (unsigned int)((8 + chunk_3) % 3 * 8192) + (unsigned int)((row_10 * 32 + col_26) * 2);
                                            address_3 = address_3 ^ (address_3 & 511) >> 7 << 4;
                                            int offset_4 = chunk_3 * 16 + half_7 * 8 + col_tile_6 * 4;
                                            uint32_t _stmatrix_addr_48 = static_cast<uint32_t>(address_3);
                                            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                                :: "r"(_stmatrix_addr_48), "r"(*reinterpret_cast<const uint32_t*>(&packed_0_1[offset_4])), "r"(*reinterpret_cast<const uint32_t*>(&packed_0_1[offset_4 + 1])), "r"(*reinterpret_cast<const uint32_t*>(&packed_0_1[offset_4 + 2])), "r"(*reinterpret_cast<const uint32_t*>(&packed_0_1[offset_4 + 3]))
                                                : "memory");
                                        }
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.5d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2, %3, %4, %5}], [%6], %7;"
                                            :: "l"((&up_shared_out)), "r"(0), "r"(x_2 * 256 + cta_rank_0 * 128), "r"((y_2 * 2 + 1) * 8 + chunk_3), "r"(0), "r"(0), "r"(d_smem_addr + (unsigned int)((8 + chunk_3) % 3 * 8192)), "l"(0x12F0000000000000ULL) : "memory");
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                }
                            }
                            if (tid == 0) {
                                asm volatile("cp.async.bulk.wait_group.read 0;");
                            }
                            asm volatile("barrier.sync 4, 128;" ::: "memory");
                            if (tid / 32 == 0) {
                                if (warp == 0) {
                                    if (elect_sync()) {
                                        asm volatile("cp.async.bulk.wait_group 0;");
                                        bool enabled_value_1 = 1;
                                        if (enabled_value_1 != 0) {
                                            asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(gate_ready)) + ((macro_rows_2 + x_2) * (intermediate / 256) + y_2 * 2))), "r"(static_cast<unsigned int>(1)) : "memory");
                                        }
                                        if (has_hi_1 != 0) {
                                            asm volatile("cp.async.bulk.wait_group 0;");
                                            bool enabled_value_1_1 = 1;
                                            if (enabled_value_1_1 != 0) {
                                                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(gate_ready)) + ((macro_rows_2 + x_2) * (intermediate / 256) + y_2 * 2 + 1))), "r"(static_cast<unsigned int>(1)) : "memory");
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    gemm_wide += iterations_2;
                    gemm_layout += -gemm_layout;
                    gemm_out0 += 1;
                    gemm_acc_tiles += 2;
                }
            } else {
                if (compute < shared_tasks) {
                    int col_blocks_4 = intermediate / 128;
                    int num_tiles = local_tokens / 128 * col_blocks_4;
                    int macro_row_offset = 0;
                    int first_tile = (compute - 2 * shared_gate_tasks) * 6 + cta_rank_0 * 3;
                    int tile_end = num_tiles;
                    if (first_tile < tile_end) {
                        int first_row_1 = first_tile / col_blocks_4;
                        int first_col = first_tile % col_blocks_4;
                        if (tid == 0) {
                            #pragma unroll
                            for (int stage = 0; stage < 3; stage++) {
                                if (tile_end > first_tile + stage) {
                                    int slot = (int)((unsigned int)(swiglu_seq + stage) % 3);
                                    int row_11 = first_row_1;
                                    int col_27 = first_col + stage;
                                    if (col_27 >= col_blocks_4) {
                                        row_11 = row_11 + 1;
                                        col_27 = col_27 - col_blocks_4;
                                    }
                                    mbarrier_arrive_expect_tx(swiglu_arrived_addr + ((int)((unsigned int)(swiglu_seq + stage) % 3)) * 8, 65536);
                                    int parent = row_11 / 2 * (intermediate / 256) + col_27 / 2;
                                    int poll_first;
                                    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_first) : "l"(gate_ready + parent) : "memory");
                                    int poll = poll_first;
                                    while (poll < 4) {
                                        asm volatile("nanosleep.u32 %0;" :: "r"(16));
                                        int poll_next;
                                        asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_next) : "l"(gate_ready + parent) : "memory");
                                        poll = poll_next;
                                    }
                                    asm volatile("fence.acquire.gpu;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                                        :: "r"(gate_smem_addr + (unsigned int)(slot * 32768)), "l"((&gate_shared_in)), "r"(0), "r"((row_11 - macro_row_offset) * 128), "r"(col_27 * 2), "r"(0), "r"(0), "r"(swiglu_arrived_addr + ((int)((unsigned int)(swiglu_seq + stage) % 3)) * 8) : "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                                        :: "r"(up_smem_addr + (unsigned int)(slot * 32768)), "l"((&up_shared_in)), "r"(0), "r"((row_11 - macro_row_offset) * 128), "r"(col_27 * 2), "r"(0), "r"(0), "r"(swiglu_arrived_addr + ((int)((unsigned int)(swiglu_seq + stage) % 3)) * 8) : "memory");
                                }
                            }
                        }
                        #pragma unroll 1
                        for (int stage_1 = 0; stage_1 < 3; stage_1++) {
                            if (tile_end > first_tile + stage_1) {
                                int slot_1 = (int)((unsigned int)(swiglu_seq + stage_1) % 3);
                                int _stage_swiglu_arrived = (int)((unsigned int)(swiglu_seq + stage_1) % 3);
                                int _parity_swiglu_arrived = (int)((unsigned int)(swiglu_seq + stage_1) / 3 % 2);
                                mbarrier_wait(swiglu_arrived_addr + (_stage_swiglu_arrived) * 8, _parity_swiglu_arrived);
                                int row_12 = first_row_1;
                                int col_28 = first_col + stage_1;
                                if (col_28 >= col_blocks_4) {
                                    row_12 = row_12 + 1;
                                    col_28 = col_28 - col_blocks_4;
                                }
                                alignas(8) float gate[64];
                                alignas(8) float up[64];
                                alignas(8) float denominator[64];
                                int warp_1 = tid / 32;
                                int local_warp = warp_1 / 4 + warp_1 % 4 * 2;
                                int lane_5 = tid % 32;
                                #pragma unroll
                                for (int tile_col = 0; tile_col < 8; tile_col++) {
                                    alignas(8) unsigned int packed_2[4];
                                    unsigned int address_4 = gate_smem_addr + (unsigned int)(slot_1 * 32768) + (unsigned int)(((tile_col * 16 + lane_5 / 16 * 8) / 64 * 128 * 64 + (local_warp * 16 + lane_5 % 16) * 64 + (tile_col * 16 + lane_5 / 16 * 8) % 64) * 2);
                                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                        : "=r"(packed_2[0]), "=r"(packed_2[1]), "=r"(packed_2[2]), "=r"(packed_2[3])
                                        : "r"(address_4 ^ (address_4 & 1023) >> 7 << 4)
                                        : "memory");
                                    #pragma unroll
                                    for (int pair_4 = 0; pair_4 < 4; pair_4++) {
                                        float2 cvt_f32 = cake_bf16x2_to_f32x2(__as_bf16x2(packed_2[pair_4]));
                                        gate[tile_col * 8 + pair_4 * 2] = cvt_f32.x;
                                        gate[tile_col * 8 + pair_4 * 2 + 1] = cvt_f32.y;
                                    }
                                }
                                int warp_0_4 = tid / 32;
                                int local_warp_0 = warp_0_4 / 4 + warp_0_4 % 4 * 2;
                                int lane_0 = tid % 32;
                                #pragma unroll
                                for (int tile_col_1 = 0; tile_col_1 < 8; tile_col_1++) {
                                    alignas(8) unsigned int packed_3[4];
                                    unsigned int address_5 = up_smem_addr + (unsigned int)(slot_1 * 32768) + (unsigned int)(((tile_col_1 * 16 + lane_0 / 16 * 8) / 64 * 128 * 64 + (local_warp_0 * 16 + lane_0 % 16) * 64 + (tile_col_1 * 16 + lane_0 / 16 * 8) % 64) * 2);
                                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                        : "=r"(packed_3[0]), "=r"(packed_3[1]), "=r"(packed_3[2]), "=r"(packed_3[3])
                                        : "r"(address_5 ^ (address_5 & 1023) >> 7 << 4)
                                        : "memory");
                                    #pragma unroll
                                    for (int pair_5 = 0; pair_5 < 4; pair_5++) {
                                        float2 cvt_f32_1 = cake_bf16x2_to_f32x2(__as_bf16x2(packed_3[pair_5]));
                                        up[tile_col_1 * 8 + pair_5 * 2] = cvt_f32_1.x;
                                        up[tile_col_1 * 8 + pair_5 * 2 + 1] = cvt_f32_1.y;
                                    }
                                }
                                #pragma unroll
                                for (int elem = 0; elem < 64; elem++) {
                                    gate[elem] = fminf(gate[elem], swiglu_limit);
                                }
                                #pragma unroll
                                for (int elem_1 = 0; elem_1 < 64; elem_1++) {
                                    up[elem_1] = fminf(fmaxf(up[elem_1], -swiglu_limit), swiglu_limit);
                                }
                                #pragma unroll
                                for (int elem_2 = 0; elem_2 < 64; elem_2++) {
                                    denominator[elem_2] = gate[elem_2] * -1.0f;
                                }
                                #pragma unroll
                                for (int elem_3 = 0; elem_3 < 64; elem_3++) {
                                    float _exp_49 = expf(denominator[elem_3]);
                                    denominator[elem_3] = _exp_49;
                                }
                                #pragma unroll
                                for (int elem_4 = 0; elem_4 < 64; elem_4++) {
                                    denominator[elem_4] = denominator[elem_4] + 1.0f;
                                }
                                #pragma unroll
                                for (int elem_5 = 0; elem_5 < 64; elem_5++) {
                                    gate[elem_5] = gate[elem_5] / denominator[elem_5];
                                }
                                #pragma unroll
                                for (int elem_6 = 0; elem_6 < 64; elem_6++) {
                                    gate[elem_6] = gate[elem_6] * up[elem_6];
                                }
                                if (tid == 0) {
                                    asm volatile("cp.async.bulk.wait_group.read 0;");
                                }
                                __syncthreads();
                                int warp_4 = tid / 32;
                                int local_warp_5 = warp_4 / 4 + warp_4 % 4 * 2;
                                int lane_6 = tid % 32;
                                #pragma unroll
                                for (int tile_col_2 = 0; tile_col_2 < 8; tile_col_2++) {
                                    alignas(8) unsigned int packed_4[4];
                                    #pragma unroll
                                    for (int pair_6 = 0; pair_6 < 4; pair_6++) {
                                        packed_4[pair_6] = __as_u32(__float22bfloat162_rn(make_float2(gate[tile_col_2 * 8 + pair_6 * 2], gate[tile_col_2 * 8 + pair_6 * 2 + 1])));
                                    }
                                    unsigned int address_6 = hidden_smem_addr + (unsigned int)(((tile_col_2 * 16 + lane_6 / 16 * 8) / 64 * 128 * 64 + (local_warp_5 * 16 + lane_6 % 16) * 64 + (tile_col_2 * 16 + lane_6 / 16 * 8) % 64) * 2);
                                    uint32_t _stmatrix_addr_50 = static_cast<uint32_t>(address_6 ^ (address_6 & 1023) >> 7 << 4);
                                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                        :: "r"(_stmatrix_addr_50), "r"(*reinterpret_cast<const uint32_t*>(&packed_4[0])), "r"(*reinterpret_cast<const uint32_t*>(&packed_4[1])), "r"(*reinterpret_cast<const uint32_t*>(&packed_4[2])), "r"(*reinterpret_cast<const uint32_t*>(&packed_4[3]))
                                        : "memory");
                                }
                                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                __syncthreads();
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    tma_store_5d((&hidden_shared_out), 0, (row_12 - macro_row_offset) * 128, col_28 * 2, 0, 0, hidden_smem_addr);
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                            }
                        }
                        if (tid == 0) {
                            asm volatile("cp.async.bulk.wait_group 0;");
                            #pragma unroll
                            for (int stage_2 = 0; stage_2 < 3; stage_2++) {
                                if (tile_end > first_tile + stage_2) {
                                    int row_13 = first_row_1;
                                    if (col_blocks_4 <= first_col + stage_2) {
                                        row_13 = row_13 + 1;
                                    }
                                    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(hidden_ready)) + (row_13 / 2))), "r"(static_cast<unsigned int>(1)) : "memory");
                                }
                            }
                        }
                        int _min_51 = ((3) < (tile_end - first_tile) ? (3) : (tile_end - first_tile));
                        swiglu_seq += _min_51;
                    }
                } else if (tile_word_1 < mini_gate) {
                    int acc_buffer = gemm_acc_tiles % 2;
                    int other_buffer = acc_buffer ^ 1;
                    unsigned int acc_taddr = taddr_1 + (unsigned int)(acc_buffer * 256);
                    int has_hi_2 = 0;
                    int iterations_3 = tile_word_10;
                    int global_mini_3 = tile_word_11;
                    int macro_rows_3 = tile_word_12;
                    int macro_k_1 = tile_word_13;
                    if (tile_word_5 < 0) {
                        if (tid == 0) {
                        }
                    } else {
                        if (tid / 32 == 7) {
                            if (warp == 7) {
                                if (elect_sync()) {
                                    {
                                        int _min_52 = ((mini_size) < (tokens - global_mini_3 * mini_size) ? (mini_size) : (tokens - global_mini_3 * mini_size));
                                        int mini_rows_2 = ((0) > (_min_52) ? (0) : (_min_52));
                                        int required_2 = (mini_rows_2 + 127) / 128 * ((hidden + 511) / 512);
                                        bool enabled_value_2 = 1;
                                        if (enabled_value_2 != 0) {
                                            int poll_1_first;
                                            asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_1_first) : "l"(x_ready + global_mini_3) : "memory");
                                            int poll_1 = poll_1_first;
                                            while (poll_1 < required_2) {
                                                asm volatile("nanosleep.u32 %0;" :: "r"(16));
                                                int poll_1_next;
                                                asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_1_next) : "l"(x_ready + global_mini_3) : "memory");
                                                poll_1 = poll_1_next;
                                            }
                                            asm volatile("fence.acquire.gpu;" ::: "memory");
                                        }
                                    }
                                    if (gemm_layout != 1) {
                                        int _stage_gemm_finished4_2 = (int)((unsigned int)(gemm_wide + 4 - 1) % 4);
                                        int _parity_gemm_finished4_2 = (int)((unsigned int)(gemm_wide + 4 - 1) / 4 % 2) ^ 1;
                                        mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4_2) * 8, _parity_gemm_finished4_2);
                                        int _stage_gemm_finished4_3 = (int)((unsigned int)(gemm_wide + 4 - 2) % 4);
                                        int _parity_gemm_finished4_3 = (int)((unsigned int)(gemm_wide + 4 - 2) / 4 % 2) ^ 1;
                                        mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4_3) * 8, _parity_gemm_finished4_3);
                                        int _stage_gemm_finished4_4 = (int)((unsigned int)(gemm_wide + 4 - 3) % 4);
                                        int _parity_gemm_finished4_4 = (int)((unsigned int)(gemm_wide + 4 - 3) / 4 % 2) ^ 1;
                                        mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4_4) * 8, _parity_gemm_finished4_4);
                                        int _stage_gemm_finished4_5 = (int)((unsigned int)(gemm_wide + 4 - 4) % 4);
                                        int _parity_gemm_finished4_5 = (int)((unsigned int)(gemm_wide + 4 - 4) / 4 % 2) ^ 1;
                                        mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4_5) * 8, _parity_gemm_finished4_5);
                                    }
                                    #pragma unroll 1
                                    for (int idx_4 = 0; idx_4 < iterations_3; idx_4++) {
                                        int _stage_gemm_finished_12 = (int)((unsigned int)(gemm_deep + idx_4) % 6);
                                        int _parity_gemm_finished_12 = (int)((unsigned int)(gemm_deep + idx_4) / 6 % 2) ^ 1;
                                        mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_12) * 8, _parity_gemm_finished_12);
                                        asm volatile(
                                            "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                            " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(smem_v37_addr + (unsigned int)(gemm_deep + idx_4) % 6 * 16384), "l"((&x_q)), "r"(0), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(idx_4), "r"(0), "r"(0),
                                               "r"(((gemm_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_4) % 6)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                            " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(smem_v38_addr + (unsigned int)(gemm_deep + idx_4) % 6 * 16384), "l"((&wg_q)), "r"(0), "r"(tile_word_4 * 256 + cta_rank_0 * 128), "r"(idx_4), "r"(tile_word_5), "r"(0),
                                               "r"(((gemm_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_4) % 6)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                    }
                                }
                            }
                        } else if (tid / 32 == 6) {
                            if (warp == 6) {
                                if (elect_sync()) {
                                    {
                                        int _min_53 = ((mini_size) < (tokens - global_mini_3 * mini_size) ? (mini_size) : (tokens - global_mini_3 * mini_size));
                                        int mini_rows_3 = ((0) > (_min_53) ? (0) : (_min_53));
                                        int required_3 = (mini_rows_3 + 127) / 128 * ((hidden + 511) / 512);
                                        bool enabled_value_3 = 1;
                                        if (enabled_value_3 != 0) {
                                            int poll_2_first;
                                            asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_2_first) : "l"(x_ready + global_mini_3) : "memory");
                                            int poll_2 = poll_2_first;
                                            while (poll_2 < required_3) {
                                                asm volatile("nanosleep.u32 %0;" :: "r"(16));
                                                int poll_2_next;
                                                asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_2_next) : "l"(x_ready + global_mini_3) : "memory");
                                                poll_2 = poll_2_next;
                                            }
                                            asm volatile("fence.acquire.gpu;" ::: "memory");
                                        }
                                    }
                                    if (gemm_layout != 1) {
                                        int _stage_scales_finished = (int)((unsigned int)(gemm_deep + 6 - 1) % 6);
                                        int _parity_scales_finished = (int)((unsigned int)(gemm_deep + 6 - 1) / 6 % 2) ^ 1;
                                        mbarrier_wait(scales_finished_addr + (_stage_scales_finished) * 8, _parity_scales_finished);
                                        int _stage_scales_finished_1 = (int)((unsigned int)(gemm_deep + 6 - 2) % 6);
                                        int _parity_scales_finished_1 = (int)((unsigned int)(gemm_deep + 6 - 2) / 6 % 2) ^ 1;
                                        mbarrier_wait(scales_finished_addr + (_stage_scales_finished_1) * 8, _parity_scales_finished_1);
                                        int _stage_scales_finished_2 = (int)((unsigned int)(gemm_deep + 6 - 3) % 6);
                                        int _parity_scales_finished_2 = (int)((unsigned int)(gemm_deep + 6 - 3) / 6 % 2) ^ 1;
                                        mbarrier_wait(scales_finished_addr + (_stage_scales_finished_2) * 8, _parity_scales_finished_2);
                                        int _stage_scales_finished_3 = (int)((unsigned int)(gemm_deep + 6 - 4) % 6);
                                        int _parity_scales_finished_3 = (int)((unsigned int)(gemm_deep + 6 - 4) / 6 % 2) ^ 1;
                                        mbarrier_wait(scales_finished_addr + (_stage_scales_finished_3) * 8, _parity_scales_finished_3);
                                        int _stage_scales_finished_4 = (int)((unsigned int)(gemm_deep + 6 - 5) % 6);
                                        int _parity_scales_finished_4 = (int)((unsigned int)(gemm_deep + 6 - 5) / 6 % 2) ^ 1;
                                        mbarrier_wait(scales_finished_addr + (_stage_scales_finished_4) * 8, _parity_scales_finished_4);
                                        int _stage_scales_finished_5 = (int)((unsigned int)(gemm_deep + 6 - 6) % 6);
                                        int _parity_scales_finished_5 = (int)((unsigned int)(gemm_deep + 6 - 6) / 6 % 2) ^ 1;
                                        mbarrier_wait(scales_finished_addr + (_stage_scales_finished_5) * 8, _parity_scales_finished_5);
                                    }
                                    #pragma unroll 1
                                    for (int idx_5 = 0; idx_5 < iterations_3; idx_5++) {
                                        int _stage_scales_finished_6 = (int)((unsigned int)(gemm_deep + idx_5) % 6);
                                        int _parity_scales_finished_6 = (int)((unsigned int)(gemm_deep + idx_5) / 6 % 2) ^ 1;
                                        mbarrier_wait(scales_finished_addr + (_stage_scales_finished_6) * 8, _parity_scales_finished_6);
                                        asm volatile(
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                            :: "r"(smem_v39_addr + (unsigned int)(gemm_deep + idx_5) % 6 * 512), "l"((&x_sc)), "r"(0), "r"(0), "r"((tile_word_3 * 2 + cta_rank_0) * (hidden / 128) + idx_5),
                                               "r"(((scales_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_5) % 6)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                            :: "r"(smem_v40_addr + (unsigned int)(gemm_deep + idx_5) % 6 * 1024 + (unsigned int)(cta_rank_0 * 512)), "l"((&wg_sc)), "r"(0), "r"(0), "r"((tile_word_5 * (intermediate / 128) + tile_word_4 * 2 + cta_rank_0) * (hidden / 128) + idx_5),
                                               "r"(((scales_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_5) % 6)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(3)) : "memory");
                                    }
                                }
                            }
                        } else {
                            if (tid / 32 == 4 && cta_rank_0 == 0) {
                                if (warp == 4) {
                                    if (elect_sync()) {
                                        int _stage_output_finished_4 = (int)((unsigned int)gemm_acc_tiles % 2);
                                        int _parity_output_finished_4 = (int)((unsigned int)gemm_acc_tiles / 2 % 2) ^ 1;
                                        mbarrier_wait(output_finished_addr + (_stage_output_finished_4) * 8, _parity_output_finished_4);
                                        int _stage_prefix_released_4 = (int)((unsigned int)gemm_acc_tiles % 2);
                                        int _parity_prefix_released_4 = (int)((unsigned int)gemm_acc_tiles / 2 % 2) ^ 1;
                                        mbarrier_wait(prefix_released_addr + (_stage_prefix_released_4) * 8, _parity_prefix_released_4);
                                        int _stage_prefix_released_5 = (int)((unsigned int)(gemm_acc_tiles + 1) % 2);
                                        int _parity_prefix_released_5 = (int)((unsigned int)(gemm_acc_tiles + 1) / 2 % 2) ^ 1;
                                        mbarrier_wait(prefix_released_addr + (_stage_prefix_released_5) * 8, _parity_prefix_released_5);
                                        asm volatile("tcgen05.fence::after_thread_sync;");
                                        #pragma unroll 1
                                        for (int idx_6 = 0; idx_6 < iterations_3; idx_6++) {
                                            mbarrier_arrive_expect_tx(scales_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_6) % 6)) * 8, 3072);
                                            int _stage_scales_arrived = (int)((unsigned int)(gemm_deep + idx_6) % 6);
                                            int _parity_scales_arrived = (int)((unsigned int)(gemm_deep + idx_6) / 6 % 2);
                                            mbarrier_wait(scales_arrived_addr + (_stage_scales_arrived) * 8, _parity_scales_arrived);
                                            int buffer = idx_6 % 3;
                                            int sfa_slot = buffer + other_buffer * 64;
                                            int sfb_slot = buffer + other_buffer * 32;
                                            tcgen05_cp_32x128b_warpx4_cta2(tmem_tmem_sfa + sfa_slot * 4, make_sf_cp_desc_lo_sbo128((((smem_v39_addr) >> 4) + ((unsigned int)(gemm_deep + idx_6) % 6) * 32)));
                                            tcgen05_cp_32x128b_warpx4_cta2(tmem_tmem_sfb + sfb_slot * 8, make_sf_cp_desc_lo_sbo128((((smem_v40_addr) >> 4) + ((unsigned int)(gemm_deep + idx_6) % 6) * 64)));
                                            tcgen05_cp_32x128b_warpx4_cta2((tmem_tmem_sfb + sfb_slot * 8 + 4), make_sf_cp_desc_lo_sbo128((((smem_v40_addr) >> 4) + ((unsigned int)(gemm_deep + idx_6) % 6) * 64 + 32)));
                                            tcgen05_commit_cg2_multicast(scales_finished_addr + ((int)((unsigned int)(gemm_deep + idx_6) % 6)) * 8, (uint16_t)(3));
                                            mbarrier_arrive_expect_tx(gemm_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_6) % 6)) * 8, 65536);
                                            int _stage_gemm_arrived = (int)((unsigned int)(gemm_deep + idx_6) % 6);
                                            int _parity_gemm_arrived = (int)((unsigned int)(gemm_deep + idx_6) / 6 % 2);
                                            mbarrier_wait(gemm_arrived_addr + (_stage_gemm_arrived) * 8, _parity_gemm_arrived);
                                            int _smem_desc_lo_54 = (((smem_v37_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_deep + idx_6) % 6)) * 1024;
                                            int _smem_desc_lo_55 = (((smem_v38_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_deep + idx_6) % 6)) * 1024;
                                            {
                                                uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_54) | ((uint64_t)0x40004040 << 32);
                                                uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_55) | ((uint64_t)0x40004040 << 32);

                                                tcgen05_mma_mxf8_bs_cta2((tmem_accumulator + (acc_buffer * 256)), a_desc + 0, b_desc + 0,
                                                    0x10c00000U, tmem_tmem_sfa + sfa_slot * 4, tmem_tmem_sfb + sfb_slot * 8, ((idx_6 == 0) ? 0 : 1));
                                                tcgen05_mma_mxf8_bs_cta2((tmem_accumulator + (acc_buffer * 256)), a_desc + 2, b_desc + 2,
                                                    0x30c00010U, tmem_tmem_sfa + sfa_slot * 4, tmem_tmem_sfb + sfb_slot * 8, 1);
                                                tcgen05_mma_mxf8_bs_cta2((tmem_accumulator + (acc_buffer * 256)), a_desc + 4, b_desc + 4,
                                                    0x50c00020U, tmem_tmem_sfa + sfa_slot * 4, tmem_tmem_sfb + sfb_slot * 8, 1);
                                                tcgen05_mma_mxf8_bs_cta2((tmem_accumulator + (acc_buffer * 256)), a_desc + 6, b_desc + 6,
                                                    0x70c00030U, tmem_tmem_sfa + sfa_slot * 4, tmem_tmem_sfb + sfb_slot * 8, 1);
                                            }
                                            tcgen05_commit_cg2_multicast(gemm_finished_addr + ((int)((unsigned int)(gemm_deep + idx_6) % 6)) * 8, (uint16_t)(3));
                                        }
                                        tcgen05_commit_cg2_multicast(output_arrived_addr, (uint16_t)(3));
                                    }
                                }
                            } else if (tid < 128) {
                                int _parity_output_arrived_2 = (int)((unsigned int)gemm_out0 % 2);
                                mbarrier_wait(output_arrived_addr, _parity_output_arrived_2);
                                int warp_row = tid / 32 * 32;
                                alignas(8) unsigned int packed_5[128];
                                #pragma unroll
                                for (int i_28 = 0; i_28 < 4; i_28++) {
                                    alignas(8) float tmem_load_0_2[32];
                                    alignas(8) float tmem_load_1_5[32];
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                        : "=f"(tmem_load_0_2[0]), "=f"(tmem_load_0_2[1]), "=f"(tmem_load_0_2[2]), "=f"(tmem_load_0_2[3]), "=f"(tmem_load_0_2[4]), "=f"(tmem_load_0_2[5]), "=f"(tmem_load_0_2[6]), "=f"(tmem_load_0_2[7]), "=f"(tmem_load_0_2[8]), "=f"(tmem_load_0_2[9]), "=f"(tmem_load_0_2[10]), "=f"(tmem_load_0_2[11]), "=f"(tmem_load_0_2[12]), "=f"(tmem_load_0_2[13]), "=f"(tmem_load_0_2[14]), "=f"(tmem_load_0_2[15]), "=f"(tmem_load_0_2[16]), "=f"(tmem_load_0_2[17]), "=f"(tmem_load_0_2[18]), "=f"(tmem_load_0_2[19]), "=f"(tmem_load_0_2[20]), "=f"(tmem_load_0_2[21]), "=f"(tmem_load_0_2[22]), "=f"(tmem_load_0_2[23]), "=f"(tmem_load_0_2[24]), "=f"(tmem_load_0_2[25]), "=f"(tmem_load_0_2[26]), "=f"(tmem_load_0_2[27]), "=f"(tmem_load_0_2[28]), "=f"(tmem_load_0_2[29]), "=f"(tmem_load_0_2[30]), "=f"(tmem_load_0_2[31])
                                        : "r"(acc_taddr + (unsigned int)(warp_row << 16) + (unsigned int)(i_28 * 64)));
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                        : "=f"(tmem_load_1_5[0]), "=f"(tmem_load_1_5[1]), "=f"(tmem_load_1_5[2]), "=f"(tmem_load_1_5[3]), "=f"(tmem_load_1_5[4]), "=f"(tmem_load_1_5[5]), "=f"(tmem_load_1_5[6]), "=f"(tmem_load_1_5[7]), "=f"(tmem_load_1_5[8]), "=f"(tmem_load_1_5[9]), "=f"(tmem_load_1_5[10]), "=f"(tmem_load_1_5[11]), "=f"(tmem_load_1_5[12]), "=f"(tmem_load_1_5[13]), "=f"(tmem_load_1_5[14]), "=f"(tmem_load_1_5[15]), "=f"(tmem_load_1_5[16]), "=f"(tmem_load_1_5[17]), "=f"(tmem_load_1_5[18]), "=f"(tmem_load_1_5[19]), "=f"(tmem_load_1_5[20]), "=f"(tmem_load_1_5[21]), "=f"(tmem_load_1_5[22]), "=f"(tmem_load_1_5[23]), "=f"(tmem_load_1_5[24]), "=f"(tmem_load_1_5[25]), "=f"(tmem_load_1_5[26]), "=f"(tmem_load_1_5[27]), "=f"(tmem_load_1_5[28]), "=f"(tmem_load_1_5[29]), "=f"(tmem_load_1_5[30]), "=f"(tmem_load_1_5[31])
                                        : "r"(acc_taddr + (unsigned int)(warp_row << 16) + (unsigned int)(i_28 * 64 + 32)));
                                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                    #pragma unroll
                                    for (int j_8 = 0; j_8 < 16; j_8++) {
                                        packed_5[i_28 * 32 + j_8] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_0_2[2 * j_8], tmem_load_0_2[2 * j_8 + 1])));
                                        packed_5[i_28 * 32 + 16 + j_8] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_5[2 * j_8], tmem_load_1_5[2 * j_8 + 1])));
                                    }
                                    if (i_28 == 0) {
                                        asm volatile("barrier.sync 1, 128;" ::: "memory");
                                        if (tid == 0) {
                                            asm volatile(
                                                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                                :: "r"((prefix_released_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                        }
                                    }
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile(
                                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                        :: "r"((output_finished_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                }
                                unsigned int scale_word_4 = 0;
                                alignas(8) unsigned int block_0[16];
                                #pragma unroll
                                for (int j_0 = 0; j_0 < 16; j_0++) {
                                    block_0[j_0] = packed_5[j_0];
                                }
                                #pragma unroll
                                for (int j_1_1 = 0; j_1_1 < 4; j_1_1++) {
                                    unsigned int address_0 = d_smem_addr + (unsigned int)(tid * 64) + (unsigned int)(j_1_1 * 16);
                                    address_0 = address_0 ^ (address_0 & 511) >> 7 << 4;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_0 - smem_v41_addr)), "r"(packed_5[4 * j_1_1]), "r"(packed_5[4 * j_1_1 + 1]), "r"(packed_5[4 * j_1_1 + 2]), "r"(packed_5[4 * j_1_1 + 3]) : "memory");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    tma_store_5d((&gate_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8, 0, 0, d_smem_addr);
                                    asm volatile("cp.async.bulk.commit_group;");
                                    asm volatile("cp.async.bulk.wait_group.read 1;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                uint32_t bf16x2_abs_9;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_9) : "r"(block_0[0]));
                                unsigned int amax_pair_8 = bf16x2_abs_9;
                                #pragma unroll
                                for (int i_0 = 1; i_0 < 16; i_0++) {
                                    uint32_t bf16x2_abs_1_12;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_12) : "r"(block_0[i_0]));
                                    uint32_t bf16x2_max_12;
                                    asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_12) : "r"(amax_pair_8), "r"(bf16x2_abs_1_12));
                                    amax_pair_8 = bf16x2_max_12;
                                }
                                uint16_t bf16_max_8;
                                asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_8) : "h"((uint16_t)(amax_pair_8 & 65535)), "h"((uint16_t)(amax_pair_8 >> 16)));
                                float amax_8;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_8) : "h"((uint16_t)(bf16_max_8)));
                                float scale_8 = fmaxf(amax_8 * 0.002232143f, 1e-12f);
                                uint16_t _cvt_rp_satfinite_ue8m0x2_f32_56;
                                asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_56) : "f"(scale_8), "f"(scale_8));
                                unsigned int scale_byte_8 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_56 & 255;
                                unsigned int inverse_lane_8 = 254 - scale_byte_8 << 7;
                                unsigned int inverse_8 = inverse_lane_8 | inverse_lane_8 << 16;
                                alignas(8) unsigned int words_8[8];
                                #pragma unroll
                                for (int i_1_1 = 0; i_1_1 < 8; i_1_1++) {
                                    uint32_t bf16x2_mul_13;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_13) : "r"(block_0[i_1_1 * 2]), "r"(inverse_8));
                                    uint16_t e4m3x2_bf16x2_12;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_12) : "r"(bf16x2_mul_13));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_13);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_12) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    uint32_t bf16x2_mul_1_12;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_12) : "r"(block_0[i_1_1 * 2 + 1]), "r"(inverse_8));
                                    uint16_t _cvt_satfinite_e4m3x2_bf16x2_57;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_57) : "r"(bf16x2_mul_1_12));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_12);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_57) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    words_8[i_1_1] = (unsigned int)e4m3x2_bf16x2_12 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_57 << 16;
                                }
                                scale_word_4 = scale_word_4 | scale_byte_8;
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_8[0]), "r"(words_8[1]), "r"(words_8[2]), "r"(words_8[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_8[4]), "r"(words_8[5]), "r"(words_8[6]), "r"(words_8[7]) : "memory");
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2}], [%3], %4;"
                                        :: "l"((&gate_q_store)), "r"(tile_word_4 * 256), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                                alignas(8) unsigned int block_1[16];
                                #pragma unroll
                                for (int j_2_1 = 0; j_2_1 < 16; j_2_1++) {
                                    block_1[j_2_1] = packed_5[16 + j_2_1];
                                }
                                #pragma unroll
                                for (int j_3_1 = 0; j_3_1 < 4; j_3_1++) {
                                    unsigned int address_1_1 = d_smem_addr + 8192 + (unsigned int)(tid * 64) + (unsigned int)(j_3_1 * 16);
                                    address_1_1 = address_1_1 ^ (address_1_1 & 511) >> 7 << 4;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_1_1 - smem_v41_addr)), "r"(packed_5[16 + 4 * j_3_1]), "r"(packed_5[16 + 4 * j_3_1 + 1]), "r"(packed_5[16 + 4 * j_3_1 + 2]), "r"(packed_5[16 + 4 * j_3_1 + 3]) : "memory");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    tma_store_5d((&gate_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 1, 0, 0, d_smem_addr + 8192);
                                    asm volatile("cp.async.bulk.commit_group;");
                                    asm volatile("cp.async.bulk.wait_group.read 1;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                uint32_t bf16x2_abs_5_1;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_5_1) : "r"(block_1[0]));
                                unsigned int amax_pair_4_1 = bf16x2_abs_5_1;
                                #pragma unroll
                                for (int i_2_1 = 1; i_2_1 < 16; i_2_1++) {
                                    uint32_t bf16x2_abs_1_13;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_13) : "r"(block_1[i_2_1]));
                                    uint32_t bf16x2_max_13;
                                    asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_13) : "r"(amax_pair_4_1), "r"(bf16x2_abs_1_13));
                                    amax_pair_4_1 = bf16x2_max_13;
                                }
                                uint16_t bf16_max_4_1;
                                asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_4_1) : "h"((uint16_t)(amax_pair_4_1 & 65535)), "h"((uint16_t)(amax_pair_4_1 >> 16)));
                                float amax_4_1;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_4_1) : "h"((uint16_t)(bf16_max_4_1)));
                                float scale_8_1 = fmaxf(amax_4_1 * 0.002232143f, 1e-12f);
                                uint16_t _cvt_rp_satfinite_ue8m0x2_f32_58;
                                asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_58) : "f"(scale_8_1), "f"(scale_8_1));
                                unsigned int scale_byte_4_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_58 & 255;
                                unsigned int inverse_lane_4_1 = 254 - scale_byte_4_1 << 7;
                                unsigned int inverse_4_1 = inverse_lane_4_1 | inverse_lane_4_1 << 16;
                                alignas(8) unsigned int words_4_1[8];
                                #pragma unroll
                                for (int i_3_1 = 0; i_3_1 < 8; i_3_1++) {
                                    uint32_t bf16x2_mul_14;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_14) : "r"(block_1[i_3_1 * 2]), "r"(inverse_4_1));
                                    uint16_t e4m3x2_bf16x2_13;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_13) : "r"(bf16x2_mul_14));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_14);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_13) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    uint32_t bf16x2_mul_1_13;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_13) : "r"(block_1[i_3_1 * 2 + 1]), "r"(inverse_4_1));
                                    uint16_t _cvt_satfinite_e4m3x2_bf16x2_59;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_59) : "r"(bf16x2_mul_1_13));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_13);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_59) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    words_4_1[i_3_1] = (unsigned int)e4m3x2_bf16x2_13 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_59 << 16;
                                }
                                scale_word_4 = scale_word_4 | scale_byte_4_1 << 8;
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_4_1[0]), "r"(words_4_1[1]), "r"(words_4_1[2]), "r"(words_4_1[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_4_1[4]), "r"(words_4_1[5]), "r"(words_4_1[6]), "r"(words_4_1[7]) : "memory");
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2}], [%3], %4;"
                                        :: "l"((&gate_q_store)), "r"(tile_word_4 * 256 + 32), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                                alignas(8) unsigned int block_2[16];
                                #pragma unroll
                                for (int j_4_1 = 0; j_4_1 < 16; j_4_1++) {
                                    block_2[j_4_1] = packed_5[32 + j_4_1];
                                }
                                #pragma unroll
                                for (int j_5_1 = 0; j_5_1 < 4; j_5_1++) {
                                    unsigned int address_2_1 = d_smem_addr + (unsigned int)(tid * 64) + (unsigned int)(j_5_1 * 16);
                                    address_2_1 = address_2_1 ^ (address_2_1 & 511) >> 7 << 4;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_2_1 - smem_v41_addr)), "r"(packed_5[32 + 4 * j_5_1]), "r"(packed_5[32 + 4 * j_5_1 + 1]), "r"(packed_5[32 + 4 * j_5_1 + 2]), "r"(packed_5[32 + 4 * j_5_1 + 3]) : "memory");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    tma_store_5d((&gate_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 2, 0, 0, d_smem_addr);
                                    asm volatile("cp.async.bulk.commit_group;");
                                    asm volatile("cp.async.bulk.wait_group.read 1;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                uint32_t bf16x2_abs_6_1;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_6_1) : "r"(block_2[0]));
                                unsigned int amax_pair_5_1 = bf16x2_abs_6_1;
                                #pragma unroll
                                for (int i_4_1 = 1; i_4_1 < 16; i_4_1++) {
                                    uint32_t bf16x2_abs_1_14;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_14) : "r"(block_2[i_4_1]));
                                    uint32_t bf16x2_max_14;
                                    asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_14) : "r"(amax_pair_5_1), "r"(bf16x2_abs_1_14));
                                    amax_pair_5_1 = bf16x2_max_14;
                                }
                                uint16_t bf16_max_5_1;
                                asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_5_1) : "h"((uint16_t)(amax_pair_5_1 & 65535)), "h"((uint16_t)(amax_pair_5_1 >> 16)));
                                float amax_5_1;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_5_1) : "h"((uint16_t)(bf16_max_5_1)));
                                float scale_9 = fmaxf(amax_5_1 * 0.002232143f, 1e-12f);
                                uint16_t _cvt_rp_satfinite_ue8m0x2_f32_60;
                                asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_60) : "f"(scale_9), "f"(scale_9));
                                unsigned int scale_byte_5_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_60 & 255;
                                unsigned int inverse_lane_5_1 = 254 - scale_byte_5_1 << 7;
                                unsigned int inverse_5_1 = inverse_lane_5_1 | inverse_lane_5_1 << 16;
                                alignas(8) unsigned int words_5_1[8];
                                #pragma unroll
                                for (int i_5_1 = 0; i_5_1 < 8; i_5_1++) {
                                    uint32_t bf16x2_mul_15;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_15) : "r"(block_2[i_5_1 * 2]), "r"(inverse_5_1));
                                    uint16_t e4m3x2_bf16x2_14;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_14) : "r"(bf16x2_mul_15));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_15);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_14) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    uint32_t bf16x2_mul_1_14;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_14) : "r"(block_2[i_5_1 * 2 + 1]), "r"(inverse_5_1));
                                    uint16_t _cvt_satfinite_e4m3x2_bf16x2_61;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_61) : "r"(bf16x2_mul_1_14));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_14);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_61) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    words_5_1[i_5_1] = (unsigned int)e4m3x2_bf16x2_14 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_61 << 16;
                                }
                                scale_word_4 = scale_word_4 | scale_byte_5_1 << 16;
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_5_1[0]), "r"(words_5_1[1]), "r"(words_5_1[2]), "r"(words_5_1[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_5_1[4]), "r"(words_5_1[5]), "r"(words_5_1[6]), "r"(words_5_1[7]) : "memory");
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2}], [%3], %4;"
                                        :: "l"((&gate_q_store)), "r"(tile_word_4 * 256 + 64), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                                alignas(8) unsigned int block_3[16];
                                #pragma unroll
                                for (int j_6_1 = 0; j_6_1 < 16; j_6_1++) {
                                    block_3[j_6_1] = packed_5[48 + j_6_1];
                                }
                                #pragma unroll
                                for (int j_7_1 = 0; j_7_1 < 4; j_7_1++) {
                                    unsigned int address_3_1 = d_smem_addr + 8192 + (unsigned int)(tid * 64) + (unsigned int)(j_7_1 * 16);
                                    address_3_1 = address_3_1 ^ (address_3_1 & 511) >> 7 << 4;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_3_1 - smem_v41_addr)), "r"(packed_5[48 + 4 * j_7_1]), "r"(packed_5[48 + 4 * j_7_1 + 1]), "r"(packed_5[48 + 4 * j_7_1 + 2]), "r"(packed_5[48 + 4 * j_7_1 + 3]) : "memory");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    tma_store_5d((&gate_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 3, 0, 0, d_smem_addr + 8192);
                                    asm volatile("cp.async.bulk.commit_group;");
                                    asm volatile("cp.async.bulk.wait_group.read 1;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                uint32_t bf16x2_abs_7_1;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_7_1) : "r"(block_3[0]));
                                unsigned int amax_pair_6_1 = bf16x2_abs_7_1;
                                #pragma unroll
                                for (int i_6_1 = 1; i_6_1 < 16; i_6_1++) {
                                    uint32_t bf16x2_abs_1_15;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_15) : "r"(block_3[i_6_1]));
                                    uint32_t bf16x2_max_15;
                                    asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_15) : "r"(amax_pair_6_1), "r"(bf16x2_abs_1_15));
                                    amax_pair_6_1 = bf16x2_max_15;
                                }
                                uint16_t bf16_max_6_1;
                                asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_6_1) : "h"((uint16_t)(amax_pair_6_1 & 65535)), "h"((uint16_t)(amax_pair_6_1 >> 16)));
                                float amax_6_1;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_6_1) : "h"((uint16_t)(bf16_max_6_1)));
                                float scale_10 = fmaxf(amax_6_1 * 0.002232143f, 1e-12f);
                                uint16_t _cvt_rp_satfinite_ue8m0x2_f32_62;
                                asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_62) : "f"(scale_10), "f"(scale_10));
                                unsigned int scale_byte_6_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_62 & 255;
                                unsigned int inverse_lane_6_1 = 254 - scale_byte_6_1 << 7;
                                unsigned int inverse_6_1 = inverse_lane_6_1 | inverse_lane_6_1 << 16;
                                alignas(8) unsigned int words_6_1[8];
                                #pragma unroll
                                for (int i_7_1 = 0; i_7_1 < 8; i_7_1++) {
                                    uint32_t bf16x2_mul_16;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_16) : "r"(block_3[i_7_1 * 2]), "r"(inverse_6_1));
                                    uint16_t e4m3x2_bf16x2_15;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_15) : "r"(bf16x2_mul_16));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_16);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_15) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    uint32_t bf16x2_mul_1_15;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_15) : "r"(block_3[i_7_1 * 2 + 1]), "r"(inverse_6_1));
                                    uint16_t _cvt_satfinite_e4m3x2_bf16x2_63;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_63) : "r"(bf16x2_mul_1_15));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_15);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_63) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    words_6_1[i_7_1] = (unsigned int)e4m3x2_bf16x2_15 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_63 << 16;
                                }
                                scale_word_4 = scale_word_4 | scale_byte_6_1 << 24;
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_6_1[0]), "r"(words_6_1[1]), "r"(words_6_1[2]), "r"(words_6_1[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_6_1[4]), "r"(words_6_1[5]), "r"(words_6_1[6]), "r"(words_6_1[7]) : "memory");
                                smem_v43[tid % 32 * 4 + tid / 32] = scale_word_4;
                                scale_word_4 = 0;
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2}], [%3], %4;"
                                        :: "l"((&gate_q_store)), "r"(tile_word_4 * 256 + 96), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                    tma_store_3d((&gate_sc_store), 0, 0, (tile_word_3 * 2 + cta_rank_0) * i_tiles + tile_word_4 * 2, smem_v43_addr);
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                                alignas(8) unsigned int block_4[16];
                                #pragma unroll
                                for (int j_8_1 = 0; j_8_1 < 16; j_8_1++) {
                                    block_4[j_8_1] = packed_5[64 + j_8_1];
                                }
                                #pragma unroll
                                for (int j_9 = 0; j_9 < 4; j_9++) {
                                    unsigned int address_4_1 = d_smem_addr + (unsigned int)(tid * 64) + (unsigned int)(j_9 * 16);
                                    address_4_1 = address_4_1 ^ (address_4_1 & 511) >> 7 << 4;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_4_1 - smem_v41_addr)), "r"(packed_5[64 + 4 * j_9]), "r"(packed_5[64 + 4 * j_9 + 1]), "r"(packed_5[64 + 4 * j_9 + 2]), "r"(packed_5[64 + 4 * j_9 + 3]) : "memory");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    tma_store_5d((&gate_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 4, 0, 0, d_smem_addr);
                                    asm volatile("cp.async.bulk.commit_group;");
                                    asm volatile("cp.async.bulk.wait_group.read 1;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                uint32_t bf16x2_abs_8_1;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_8_1) : "r"(block_4[0]));
                                unsigned int amax_pair_7_1 = bf16x2_abs_8_1;
                                #pragma unroll
                                for (int i_8_1 = 1; i_8_1 < 16; i_8_1++) {
                                    uint32_t bf16x2_abs_1_16;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_16) : "r"(block_4[i_8_1]));
                                    uint32_t bf16x2_max_16;
                                    asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_16) : "r"(amax_pair_7_1), "r"(bf16x2_abs_1_16));
                                    amax_pair_7_1 = bf16x2_max_16;
                                }
                                uint16_t bf16_max_7_1;
                                asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_7_1) : "h"((uint16_t)(amax_pair_7_1 & 65535)), "h"((uint16_t)(amax_pair_7_1 >> 16)));
                                float amax_7_1;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_7_1) : "h"((uint16_t)(bf16_max_7_1)));
                                float scale_11 = fmaxf(amax_7_1 * 0.002232143f, 1e-12f);
                                uint16_t _cvt_rp_satfinite_ue8m0x2_f32_64;
                                asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_64) : "f"(scale_11), "f"(scale_11));
                                unsigned int scale_byte_7_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_64 & 255;
                                unsigned int inverse_lane_7_1 = 254 - scale_byte_7_1 << 7;
                                unsigned int inverse_7_1 = inverse_lane_7_1 | inverse_lane_7_1 << 16;
                                alignas(8) unsigned int words_7_1[8];
                                #pragma unroll
                                for (int i_9_1 = 0; i_9_1 < 8; i_9_1++) {
                                    uint32_t bf16x2_mul_17;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_17) : "r"(block_4[i_9_1 * 2]), "r"(inverse_7_1));
                                    uint16_t e4m3x2_bf16x2_16;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_16) : "r"(bf16x2_mul_17));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_17);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_16) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    uint32_t bf16x2_mul_1_16;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_16) : "r"(block_4[i_9_1 * 2 + 1]), "r"(inverse_7_1));
                                    uint16_t _cvt_satfinite_e4m3x2_bf16x2_65;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_65) : "r"(bf16x2_mul_1_16));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_16);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_65) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    words_7_1[i_9_1] = (unsigned int)e4m3x2_bf16x2_16 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_65 << 16;
                                }
                                scale_word_4 = scale_word_4 | scale_byte_7_1;
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_7_1[0]), "r"(words_7_1[1]), "r"(words_7_1[2]), "r"(words_7_1[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_7_1[4]), "r"(words_7_1[5]), "r"(words_7_1[6]), "r"(words_7_1[7]) : "memory");
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2}], [%3], %4;"
                                        :: "l"((&gate_q_store)), "r"(tile_word_4 * 256 + 128), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                                alignas(8) unsigned int block_5[16];
                                #pragma unroll
                                for (int j_10 = 0; j_10 < 16; j_10++) {
                                    block_5[j_10] = packed_5[80 + j_10];
                                }
                                #pragma unroll
                                for (int j_11 = 0; j_11 < 4; j_11++) {
                                    unsigned int address_5_1 = d_smem_addr + 8192 + (unsigned int)(tid * 64) + (unsigned int)(j_11 * 16);
                                    address_5_1 = address_5_1 ^ (address_5_1 & 511) >> 7 << 4;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_5_1 - smem_v41_addr)), "r"(packed_5[80 + 4 * j_11]), "r"(packed_5[80 + 4 * j_11 + 1]), "r"(packed_5[80 + 4 * j_11 + 2]), "r"(packed_5[80 + 4 * j_11 + 3]) : "memory");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    tma_store_5d((&gate_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 5, 0, 0, d_smem_addr + 8192);
                                    asm volatile("cp.async.bulk.commit_group;");
                                    asm volatile("cp.async.bulk.wait_group.read 1;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                uint32_t bf16x2_abs_9_1;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_9_1) : "r"(block_5[0]));
                                unsigned int amax_pair_8_1 = bf16x2_abs_9_1;
                                #pragma unroll
                                for (int i_10_1 = 1; i_10_1 < 16; i_10_1++) {
                                    uint32_t bf16x2_abs_1_17;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_17) : "r"(block_5[i_10_1]));
                                    uint32_t bf16x2_max_17;
                                    asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_17) : "r"(amax_pair_8_1), "r"(bf16x2_abs_1_17));
                                    amax_pair_8_1 = bf16x2_max_17;
                                }
                                uint16_t bf16_max_8_1;
                                asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_8_1) : "h"((uint16_t)(amax_pair_8_1 & 65535)), "h"((uint16_t)(amax_pair_8_1 >> 16)));
                                float amax_8_1;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_8_1) : "h"((uint16_t)(bf16_max_8_1)));
                                float scale_12 = fmaxf(amax_8_1 * 0.002232143f, 1e-12f);
                                uint16_t _cvt_rp_satfinite_ue8m0x2_f32_66;
                                asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_66) : "f"(scale_12), "f"(scale_12));
                                unsigned int scale_byte_8_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_66 & 255;
                                unsigned int inverse_lane_8_1 = 254 - scale_byte_8_1 << 7;
                                unsigned int inverse_8_1 = inverse_lane_8_1 | inverse_lane_8_1 << 16;
                                alignas(8) unsigned int words_8_1[8];
                                #pragma unroll
                                for (int i_11_1 = 0; i_11_1 < 8; i_11_1++) {
                                    uint32_t bf16x2_mul_18;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_18) : "r"(block_5[i_11_1 * 2]), "r"(inverse_8_1));
                                    uint16_t e4m3x2_bf16x2_17;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_17) : "r"(bf16x2_mul_18));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_18);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_17) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    uint32_t bf16x2_mul_1_17;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_17) : "r"(block_5[i_11_1 * 2 + 1]), "r"(inverse_8_1));
                                    uint16_t _cvt_satfinite_e4m3x2_bf16x2_67;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_67) : "r"(bf16x2_mul_1_17));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_17);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_67) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    words_8_1[i_11_1] = (unsigned int)e4m3x2_bf16x2_17 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_67 << 16;
                                }
                                scale_word_4 = scale_word_4 | scale_byte_8_1 << 8;
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_8_1[0]), "r"(words_8_1[1]), "r"(words_8_1[2]), "r"(words_8_1[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_8_1[4]), "r"(words_8_1[5]), "r"(words_8_1[6]), "r"(words_8_1[7]) : "memory");
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2}], [%3], %4;"
                                        :: "l"((&gate_q_store)), "r"(tile_word_4 * 256 + 160), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                                alignas(8) unsigned int block_6[16];
                                #pragma unroll
                                for (int j_12 = 0; j_12 < 16; j_12++) {
                                    block_6[j_12] = packed_5[96 + j_12];
                                }
                                #pragma unroll
                                for (int j_13 = 0; j_13 < 4; j_13++) {
                                    unsigned int address_6_1 = d_smem_addr + (unsigned int)(tid * 64) + (unsigned int)(j_13 * 16);
                                    address_6_1 = address_6_1 ^ (address_6_1 & 511) >> 7 << 4;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_6_1 - smem_v41_addr)), "r"(packed_5[96 + 4 * j_13]), "r"(packed_5[96 + 4 * j_13 + 1]), "r"(packed_5[96 + 4 * j_13 + 2]), "r"(packed_5[96 + 4 * j_13 + 3]) : "memory");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    tma_store_5d((&gate_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 6, 0, 0, d_smem_addr);
                                    asm volatile("cp.async.bulk.commit_group;");
                                    asm volatile("cp.async.bulk.wait_group.read 1;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                uint32_t bf16x2_abs_10;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_10) : "r"(block_6[0]));
                                unsigned int amax_pair_9 = bf16x2_abs_10;
                                #pragma unroll
                                for (int i_12_1 = 1; i_12_1 < 16; i_12_1++) {
                                    uint32_t bf16x2_abs_1_18;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_18) : "r"(block_6[i_12_1]));
                                    uint32_t bf16x2_max_18;
                                    asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_18) : "r"(amax_pair_9), "r"(bf16x2_abs_1_18));
                                    amax_pair_9 = bf16x2_max_18;
                                }
                                uint16_t bf16_max_9;
                                asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_9) : "h"((uint16_t)(amax_pair_9 & 65535)), "h"((uint16_t)(amax_pair_9 >> 16)));
                                float amax_9;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_9) : "h"((uint16_t)(bf16_max_9)));
                                float scale_13 = fmaxf(amax_9 * 0.002232143f, 1e-12f);
                                uint16_t _cvt_rp_satfinite_ue8m0x2_f32_68;
                                asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_68) : "f"(scale_13), "f"(scale_13));
                                unsigned int scale_byte_9 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_68 & 255;
                                unsigned int inverse_lane_9 = 254 - scale_byte_9 << 7;
                                unsigned int inverse_9 = inverse_lane_9 | inverse_lane_9 << 16;
                                alignas(8) unsigned int words_9[8];
                                #pragma unroll
                                for (int i_13_1 = 0; i_13_1 < 8; i_13_1++) {
                                    uint32_t bf16x2_mul_19;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_19) : "r"(block_6[i_13_1 * 2]), "r"(inverse_9));
                                    uint16_t e4m3x2_bf16x2_18;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_18) : "r"(bf16x2_mul_19));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_19);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_18) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    uint32_t bf16x2_mul_1_18;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_18) : "r"(block_6[i_13_1 * 2 + 1]), "r"(inverse_9));
                                    uint16_t _cvt_satfinite_e4m3x2_bf16x2_69;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_69) : "r"(bf16x2_mul_1_18));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_18);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_69) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    words_9[i_13_1] = (unsigned int)e4m3x2_bf16x2_18 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_69 << 16;
                                }
                                scale_word_4 = scale_word_4 | scale_byte_9 << 16;
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_9[0]), "r"(words_9[1]), "r"(words_9[2]), "r"(words_9[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_9[4]), "r"(words_9[5]), "r"(words_9[6]), "r"(words_9[7]) : "memory");
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2}], [%3], %4;"
                                        :: "l"((&gate_q_store)), "r"(tile_word_4 * 256 + 192), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                                alignas(8) unsigned int block_7[16];
                                #pragma unroll
                                for (int j_14 = 0; j_14 < 16; j_14++) {
                                    block_7[j_14] = packed_5[112 + j_14];
                                }
                                #pragma unroll
                                for (int j_15 = 0; j_15 < 4; j_15++) {
                                    unsigned int address_7 = d_smem_addr + 8192 + (unsigned int)(tid * 64) + (unsigned int)(j_15 * 16);
                                    address_7 = address_7 ^ (address_7 & 511) >> 7 << 4;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_7 - smem_v41_addr)), "r"(packed_5[112 + 4 * j_15]), "r"(packed_5[112 + 4 * j_15 + 1]), "r"(packed_5[112 + 4 * j_15 + 2]), "r"(packed_5[112 + 4 * j_15 + 3]) : "memory");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    tma_store_5d((&gate_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 7, 0, 0, d_smem_addr + 8192);
                                    asm volatile("cp.async.bulk.commit_group;");
                                    asm volatile("cp.async.bulk.wait_group.read 1;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                uint32_t bf16x2_abs_11;
                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_11) : "r"(block_7[0]));
                                unsigned int amax_pair_10 = bf16x2_abs_11;
                                #pragma unroll
                                for (int i_14_1 = 1; i_14_1 < 16; i_14_1++) {
                                    uint32_t bf16x2_abs_1_19;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_19) : "r"(block_7[i_14_1]));
                                    uint32_t bf16x2_max_19;
                                    asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_19) : "r"(amax_pair_10), "r"(bf16x2_abs_1_19));
                                    amax_pair_10 = bf16x2_max_19;
                                }
                                uint16_t bf16_max_10;
                                asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_10) : "h"((uint16_t)(amax_pair_10 & 65535)), "h"((uint16_t)(amax_pair_10 >> 16)));
                                float amax_10;
                                asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_10) : "h"((uint16_t)(bf16_max_10)));
                                float scale_14 = fmaxf(amax_10 * 0.002232143f, 1e-12f);
                                uint16_t _cvt_rp_satfinite_ue8m0x2_f32_70;
                                asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_70) : "f"(scale_14), "f"(scale_14));
                                unsigned int scale_byte_10 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_70 & 255;
                                unsigned int inverse_lane_10 = 254 - scale_byte_10 << 7;
                                unsigned int inverse_10 = inverse_lane_10 | inverse_lane_10 << 16;
                                alignas(8) unsigned int words_10[8];
                                #pragma unroll
                                for (int i_15_1 = 0; i_15_1 < 8; i_15_1++) {
                                    uint32_t bf16x2_mul_20;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_20) : "r"(block_7[i_15_1 * 2]), "r"(inverse_10));
                                    uint16_t e4m3x2_bf16x2_19;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_19) : "r"(bf16x2_mul_20));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_20);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_19) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    uint32_t bf16x2_mul_1_19;
                                    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_19) : "r"(block_7[i_15_1 * 2 + 1]), "r"(inverse_10));
                                    uint16_t _cvt_satfinite_e4m3x2_bf16x2_71;
                                    #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_71) : "r"(bf16x2_mul_1_19));
                                    #else
                                    {
                                    const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_19);
                                    const float _lo = __uint_as_float(_bf16x2 << 16);
                                    const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_71) : "f"(_hi), "f"(_lo));
                                    }
                                    #endif
                                    words_10[i_15_1] = (unsigned int)e4m3x2_bf16x2_19 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_71 << 16;
                                }
                                scale_word_4 = scale_word_4 | scale_byte_10 << 24;
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_10[0]), "r"(words_10[1]), "r"(words_10[2]), "r"(words_10[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_10[4]), "r"(words_10[5]), "r"(words_10[6]), "r"(words_10[7]) : "memory");
                                smem_v44[tid % 32 * 4 + tid / 32] = scale_word_4;
                                scale_word_4 = 0;
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                        " [%0, {%1, %2}], [%3], %4;"
                                        :: "l"((&gate_q_store)), "r"(tile_word_4 * 256 + 224), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                    tma_store_3d((&gate_sc_store), 0, 0, (tile_word_3 * 2 + cta_rank_0) * i_tiles + tile_word_4 * 2 + 1, smem_v44_addr);
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                                asm volatile("barrier.sync 1, 128;" ::: "memory");
                                if (tid == 0) {
                                    asm volatile("cp.async.bulk.wait_group.read 0;");
                                }
                                asm volatile("barrier.sync 4, 128;" ::: "memory");
                                if (tid / 32 == 0) {
                                    if (warp == 0) {
                                        if (elect_sync()) {
                                            asm volatile("cp.async.bulk.wait_group 0;");
                                            bool enabled_value_4 = 1;
                                            if (enabled_value_4 != 0) {
                                                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(gate_ready)) + (shared_gate + (macro_rows_3 + tile_word_3) * (intermediate / 256) + tile_word_4))), "r"(static_cast<unsigned int>(1)) : "memory");
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        gemm_deep += iterations_3;
                        gemm_layout += 1 - gemm_layout;
                        gemm_out0 += 1;
                        gemm_acc_tiles += 1;
                    }
                } else {
                    if (tile_word_1 < 2 * mini_gate) {
                        int acc_buffer_1 = gemm_acc_tiles % 2;
                        int other_buffer_1 = acc_buffer_1 ^ 1;
                        unsigned int acc_taddr_1 = taddr_1 + (unsigned int)(acc_buffer_1 * 256);
                        int has_hi_3 = 0;
                        int iterations_4 = tile_word_10;
                        int global_mini_4 = tile_word_11;
                        int macro_rows_4 = tile_word_12;
                        int macro_k_2 = tile_word_13;
                        if (tile_word_5 < 0) {
                            if (tid == 0) {
                            }
                        } else {
                            if (tid / 32 == 7) {
                                if (warp == 7) {
                                    if (elect_sync()) {
                                        {
                                            int _min_72 = ((mini_size) < (tokens - global_mini_4 * mini_size) ? (mini_size) : (tokens - global_mini_4 * mini_size));
                                            int mini_rows_4 = ((0) > (_min_72) ? (0) : (_min_72));
                                            int required_4 = (mini_rows_4 + 127) / 128 * ((hidden + 511) / 512);
                                            bool enabled_value_5 = 1;
                                            if (enabled_value_5 != 0) {
                                                int poll_3_first;
                                                asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_3_first) : "l"(x_ready + global_mini_4) : "memory");
                                                int poll_3 = poll_3_first;
                                                while (poll_3 < required_4) {
                                                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                                                    int poll_3_next;
                                                    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_3_next) : "l"(x_ready + global_mini_4) : "memory");
                                                    poll_3 = poll_3_next;
                                                }
                                                asm volatile("fence.acquire.gpu;" ::: "memory");
                                            }
                                        }
                                        if (gemm_layout != 1) {
                                            int _stage_gemm_finished4_6 = (int)((unsigned int)(gemm_wide + 4 - 1) % 4);
                                            int _parity_gemm_finished4_6 = (int)((unsigned int)(gemm_wide + 4 - 1) / 4 % 2) ^ 1;
                                            mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4_6) * 8, _parity_gemm_finished4_6);
                                            int _stage_gemm_finished4_7 = (int)((unsigned int)(gemm_wide + 4 - 2) % 4);
                                            int _parity_gemm_finished4_7 = (int)((unsigned int)(gemm_wide + 4 - 2) / 4 % 2) ^ 1;
                                            mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4_7) * 8, _parity_gemm_finished4_7);
                                            int _stage_gemm_finished4_8 = (int)((unsigned int)(gemm_wide + 4 - 3) % 4);
                                            int _parity_gemm_finished4_8 = (int)((unsigned int)(gemm_wide + 4 - 3) / 4 % 2) ^ 1;
                                            mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4_8) * 8, _parity_gemm_finished4_8);
                                            int _stage_gemm_finished4_9 = (int)((unsigned int)(gemm_wide + 4 - 4) % 4);
                                            int _parity_gemm_finished4_9 = (int)((unsigned int)(gemm_wide + 4 - 4) / 4 % 2) ^ 1;
                                            mbarrier_wait(gemm_finished4_addr + (_stage_gemm_finished4_9) * 8, _parity_gemm_finished4_9);
                                        }
                                        #pragma unroll 1
                                        for (int idx_7 = 0; idx_7 < iterations_4; idx_7++) {
                                            int _stage_gemm_finished_13 = (int)((unsigned int)(gemm_deep + idx_7) % 6);
                                            int _parity_gemm_finished_13 = (int)((unsigned int)(gemm_deep + idx_7) / 6 % 2) ^ 1;
                                            mbarrier_wait(gemm_finished_addr + (_stage_gemm_finished_13) * 8, _parity_gemm_finished_13);
                                            asm volatile(
                                                "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                                " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                                :: "r"(smem_v37_addr + (unsigned int)(gemm_deep + idx_7) % 6 * 16384), "l"((&x_q)), "r"(0), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(idx_7), "r"(0), "r"(0),
                                                   "r"(((gemm_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_7) % 6)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                            asm volatile(
                                                "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                                " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                                :: "r"(smem_v38_addr + (unsigned int)(gemm_deep + idx_7) % 6 * 16384), "l"((&wu_q)), "r"(0), "r"(tile_word_4 * 256 + cta_rank_0 * 128), "r"(idx_7), "r"(tile_word_5), "r"(0),
                                                   "r"(((gemm_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_7) % 6)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                        }
                                    }
                                }
                            } else if (tid / 32 == 6) {
                                if (warp == 6) {
                                    if (elect_sync()) {
                                        {
                                            int _min_73 = ((mini_size) < (tokens - global_mini_4 * mini_size) ? (mini_size) : (tokens - global_mini_4 * mini_size));
                                            int mini_rows_5 = ((0) > (_min_73) ? (0) : (_min_73));
                                            int required_5 = (mini_rows_5 + 127) / 128 * ((hidden + 511) / 512);
                                            bool enabled_value_6 = 1;
                                            if (enabled_value_6 != 0) {
                                                int poll_4_first;
                                                asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_4_first) : "l"(x_ready + global_mini_4) : "memory");
                                                int poll_4 = poll_4_first;
                                                while (poll_4 < required_5) {
                                                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                                                    int poll_4_next;
                                                    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_4_next) : "l"(x_ready + global_mini_4) : "memory");
                                                    poll_4 = poll_4_next;
                                                }
                                                asm volatile("fence.acquire.gpu;" ::: "memory");
                                            }
                                        }
                                        if (gemm_layout != 1) {
                                            int _stage_scales_finished_7 = (int)((unsigned int)(gemm_deep + 6 - 1) % 6);
                                            int _parity_scales_finished_7 = (int)((unsigned int)(gemm_deep + 6 - 1) / 6 % 2) ^ 1;
                                            mbarrier_wait(scales_finished_addr + (_stage_scales_finished_7) * 8, _parity_scales_finished_7);
                                            int _stage_scales_finished_8 = (int)((unsigned int)(gemm_deep + 6 - 2) % 6);
                                            int _parity_scales_finished_8 = (int)((unsigned int)(gemm_deep + 6 - 2) / 6 % 2) ^ 1;
                                            mbarrier_wait(scales_finished_addr + (_stage_scales_finished_8) * 8, _parity_scales_finished_8);
                                            int _stage_scales_finished_9 = (int)((unsigned int)(gemm_deep + 6 - 3) % 6);
                                            int _parity_scales_finished_9 = (int)((unsigned int)(gemm_deep + 6 - 3) / 6 % 2) ^ 1;
                                            mbarrier_wait(scales_finished_addr + (_stage_scales_finished_9) * 8, _parity_scales_finished_9);
                                            int _stage_scales_finished_10 = (int)((unsigned int)(gemm_deep + 6 - 4) % 6);
                                            int _parity_scales_finished_10 = (int)((unsigned int)(gemm_deep + 6 - 4) / 6 % 2) ^ 1;
                                            mbarrier_wait(scales_finished_addr + (_stage_scales_finished_10) * 8, _parity_scales_finished_10);
                                            int _stage_scales_finished_11 = (int)((unsigned int)(gemm_deep + 6 - 5) % 6);
                                            int _parity_scales_finished_11 = (int)((unsigned int)(gemm_deep + 6 - 5) / 6 % 2) ^ 1;
                                            mbarrier_wait(scales_finished_addr + (_stage_scales_finished_11) * 8, _parity_scales_finished_11);
                                            int _stage_scales_finished_12 = (int)((unsigned int)(gemm_deep + 6 - 6) % 6);
                                            int _parity_scales_finished_12 = (int)((unsigned int)(gemm_deep + 6 - 6) / 6 % 2) ^ 1;
                                            mbarrier_wait(scales_finished_addr + (_stage_scales_finished_12) * 8, _parity_scales_finished_12);
                                        }
                                        #pragma unroll 1
                                        for (int idx_8 = 0; idx_8 < iterations_4; idx_8++) {
                                            int _stage_scales_finished_13 = (int)((unsigned int)(gemm_deep + idx_8) % 6);
                                            int _parity_scales_finished_13 = (int)((unsigned int)(gemm_deep + idx_8) / 6 % 2) ^ 1;
                                            mbarrier_wait(scales_finished_addr + (_stage_scales_finished_13) * 8, _parity_scales_finished_13);
                                            asm volatile(
                                                "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                                :: "r"(smem_v39_addr + (unsigned int)(gemm_deep + idx_8) % 6 * 512), "l"((&x_sc)), "r"(0), "r"(0), "r"((tile_word_3 * 2 + cta_rank_0) * (hidden / 128) + idx_8),
                                                   "r"(((scales_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_8) % 6)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(1 << cta_rank_0)) : "memory");
                                            asm volatile(
                                                "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                                :: "r"(smem_v40_addr + (unsigned int)(gemm_deep + idx_8) % 6 * 1024 + (unsigned int)(cta_rank_0 * 512)), "l"((&wu_sc)), "r"(0), "r"(0), "r"((tile_word_5 * (intermediate / 128) + tile_word_4 * 2 + cta_rank_0) * (hidden / 128) + idx_8),
                                                   "r"(((scales_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_8) % 6)) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(3)) : "memory");
                                        }
                                    }
                                }
                            } else {
                                if (tid / 32 == 4 && cta_rank_0 == 0) {
                                    if (warp == 4) {
                                        if (elect_sync()) {
                                            int _stage_output_finished_5 = (int)((unsigned int)gemm_acc_tiles % 2);
                                            int _parity_output_finished_5 = (int)((unsigned int)gemm_acc_tiles / 2 % 2) ^ 1;
                                            mbarrier_wait(output_finished_addr + (_stage_output_finished_5) * 8, _parity_output_finished_5);
                                            int _stage_prefix_released_6 = (int)((unsigned int)gemm_acc_tiles % 2);
                                            int _parity_prefix_released_6 = (int)((unsigned int)gemm_acc_tiles / 2 % 2) ^ 1;
                                            mbarrier_wait(prefix_released_addr + (_stage_prefix_released_6) * 8, _parity_prefix_released_6);
                                            int _stage_prefix_released_7 = (int)((unsigned int)(gemm_acc_tiles + 1) % 2);
                                            int _parity_prefix_released_7 = (int)((unsigned int)(gemm_acc_tiles + 1) / 2 % 2) ^ 1;
                                            mbarrier_wait(prefix_released_addr + (_stage_prefix_released_7) * 8, _parity_prefix_released_7);
                                            asm volatile("tcgen05.fence::after_thread_sync;");
                                            #pragma unroll 1
                                            for (int idx_9 = 0; idx_9 < iterations_4; idx_9++) {
                                                mbarrier_arrive_expect_tx(scales_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_9) % 6)) * 8, 3072);
                                                int _stage_scales_arrived_1 = (int)((unsigned int)(gemm_deep + idx_9) % 6);
                                                int _parity_scales_arrived_1 = (int)((unsigned int)(gemm_deep + idx_9) / 6 % 2);
                                                mbarrier_wait(scales_arrived_addr + (_stage_scales_arrived_1) * 8, _parity_scales_arrived_1);
                                                int buffer_1 = idx_9 % 3;
                                                int sfa_slot_1 = buffer_1 + other_buffer_1 * 64;
                                                int sfb_slot_1 = buffer_1 + other_buffer_1 * 32;
                                                tcgen05_cp_32x128b_warpx4_cta2(tmem_tmem_sfa + sfa_slot_1 * 4, make_sf_cp_desc_lo_sbo128((((smem_v39_addr) >> 4) + ((unsigned int)(gemm_deep + idx_9) % 6) * 32)));
                                                tcgen05_cp_32x128b_warpx4_cta2(tmem_tmem_sfb + sfb_slot_1 * 8, make_sf_cp_desc_lo_sbo128((((smem_v40_addr) >> 4) + ((unsigned int)(gemm_deep + idx_9) % 6) * 64)));
                                                tcgen05_cp_32x128b_warpx4_cta2((tmem_tmem_sfb + sfb_slot_1 * 8 + 4), make_sf_cp_desc_lo_sbo128((((smem_v40_addr) >> 4) + ((unsigned int)(gemm_deep + idx_9) % 6) * 64 + 32)));
                                                tcgen05_commit_cg2_multicast(scales_finished_addr + ((int)((unsigned int)(gemm_deep + idx_9) % 6)) * 8, (uint16_t)(3));
                                                mbarrier_arrive_expect_tx(gemm_arrived_addr + ((int)((unsigned int)(gemm_deep + idx_9) % 6)) * 8, 65536);
                                                int _stage_gemm_arrived_1 = (int)((unsigned int)(gemm_deep + idx_9) % 6);
                                                int _parity_gemm_arrived_1 = (int)((unsigned int)(gemm_deep + idx_9) / 6 % 2);
                                                mbarrier_wait(gemm_arrived_addr + (_stage_gemm_arrived_1) * 8, _parity_gemm_arrived_1);
                                                int _smem_desc_lo_74 = (((smem_v37_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_deep + idx_9) % 6)) * 1024;
                                                int _smem_desc_lo_75 = (((smem_v38_addr) >> 4) & 0x3FFF) + ((int)((unsigned int)(gemm_deep + idx_9) % 6)) * 1024;
                                                {
                                                    uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_74) | ((uint64_t)0x40004040 << 32);
                                                    uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_75) | ((uint64_t)0x40004040 << 32);

                                                    tcgen05_mma_mxf8_bs_cta2((tmem_accumulator + (acc_buffer_1 * 256)), a_desc + 0, b_desc + 0,
                                                        0x10c00000U, tmem_tmem_sfa + sfa_slot_1 * 4, tmem_tmem_sfb + sfb_slot_1 * 8, ((idx_9 == 0) ? 0 : 1));
                                                    tcgen05_mma_mxf8_bs_cta2((tmem_accumulator + (acc_buffer_1 * 256)), a_desc + 2, b_desc + 2,
                                                        0x30c00010U, tmem_tmem_sfa + sfa_slot_1 * 4, tmem_tmem_sfb + sfb_slot_1 * 8, 1);
                                                    tcgen05_mma_mxf8_bs_cta2((tmem_accumulator + (acc_buffer_1 * 256)), a_desc + 4, b_desc + 4,
                                                        0x50c00020U, tmem_tmem_sfa + sfa_slot_1 * 4, tmem_tmem_sfb + sfb_slot_1 * 8, 1);
                                                    tcgen05_mma_mxf8_bs_cta2((tmem_accumulator + (acc_buffer_1 * 256)), a_desc + 6, b_desc + 6,
                                                        0x70c00030U, tmem_tmem_sfa + sfa_slot_1 * 4, tmem_tmem_sfb + sfb_slot_1 * 8, 1);
                                                }
                                                tcgen05_commit_cg2_multicast(gemm_finished_addr + ((int)((unsigned int)(gemm_deep + idx_9) % 6)) * 8, (uint16_t)(3));
                                            }
                                            tcgen05_commit_cg2_multicast(output_arrived_addr, (uint16_t)(3));
                                        }
                                    }
                                } else if (tid < 128) {
                                    int _parity_output_arrived_3 = (int)((unsigned int)gemm_out0 % 2);
                                    mbarrier_wait(output_arrived_addr, _parity_output_arrived_3);
                                    int warp_row_1 = tid / 32 * 32;
                                    alignas(8) unsigned int packed_6[128];
                                    #pragma unroll
                                    for (int i_29 = 0; i_29 < 4; i_29++) {
                                        alignas(8) float tmem_load_0_3[32];
                                        alignas(8) float tmem_load_1_6[32];
                                        asm volatile(
                                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                            : "=f"(tmem_load_0_3[0]), "=f"(tmem_load_0_3[1]), "=f"(tmem_load_0_3[2]), "=f"(tmem_load_0_3[3]), "=f"(tmem_load_0_3[4]), "=f"(tmem_load_0_3[5]), "=f"(tmem_load_0_3[6]), "=f"(tmem_load_0_3[7]), "=f"(tmem_load_0_3[8]), "=f"(tmem_load_0_3[9]), "=f"(tmem_load_0_3[10]), "=f"(tmem_load_0_3[11]), "=f"(tmem_load_0_3[12]), "=f"(tmem_load_0_3[13]), "=f"(tmem_load_0_3[14]), "=f"(tmem_load_0_3[15]), "=f"(tmem_load_0_3[16]), "=f"(tmem_load_0_3[17]), "=f"(tmem_load_0_3[18]), "=f"(tmem_load_0_3[19]), "=f"(tmem_load_0_3[20]), "=f"(tmem_load_0_3[21]), "=f"(tmem_load_0_3[22]), "=f"(tmem_load_0_3[23]), "=f"(tmem_load_0_3[24]), "=f"(tmem_load_0_3[25]), "=f"(tmem_load_0_3[26]), "=f"(tmem_load_0_3[27]), "=f"(tmem_load_0_3[28]), "=f"(tmem_load_0_3[29]), "=f"(tmem_load_0_3[30]), "=f"(tmem_load_0_3[31])
                                            : "r"(acc_taddr_1 + (unsigned int)(warp_row_1 << 16) + (unsigned int)(i_29 * 64)));
                                        asm volatile(
                                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                            : "=f"(tmem_load_1_6[0]), "=f"(tmem_load_1_6[1]), "=f"(tmem_load_1_6[2]), "=f"(tmem_load_1_6[3]), "=f"(tmem_load_1_6[4]), "=f"(tmem_load_1_6[5]), "=f"(tmem_load_1_6[6]), "=f"(tmem_load_1_6[7]), "=f"(tmem_load_1_6[8]), "=f"(tmem_load_1_6[9]), "=f"(tmem_load_1_6[10]), "=f"(tmem_load_1_6[11]), "=f"(tmem_load_1_6[12]), "=f"(tmem_load_1_6[13]), "=f"(tmem_load_1_6[14]), "=f"(tmem_load_1_6[15]), "=f"(tmem_load_1_6[16]), "=f"(tmem_load_1_6[17]), "=f"(tmem_load_1_6[18]), "=f"(tmem_load_1_6[19]), "=f"(tmem_load_1_6[20]), "=f"(tmem_load_1_6[21]), "=f"(tmem_load_1_6[22]), "=f"(tmem_load_1_6[23]), "=f"(tmem_load_1_6[24]), "=f"(tmem_load_1_6[25]), "=f"(tmem_load_1_6[26]), "=f"(tmem_load_1_6[27]), "=f"(tmem_load_1_6[28]), "=f"(tmem_load_1_6[29]), "=f"(tmem_load_1_6[30]), "=f"(tmem_load_1_6[31])
                                            : "r"(acc_taddr_1 + (unsigned int)(warp_row_1 << 16) + (unsigned int)(i_29 * 64 + 32)));
                                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                        #pragma unroll
                                        for (int j_16 = 0; j_16 < 16; j_16++) {
                                            packed_6[i_29 * 32 + j_16] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_0_3[2 * j_16], tmem_load_0_3[2 * j_16 + 1])));
                                            packed_6[i_29 * 32 + 16 + j_16] = __as_u32(__float22bfloat162_rn(make_float2(tmem_load_1_6[2 * j_16], tmem_load_1_6[2 * j_16 + 1])));
                                        }
                                        if (i_29 == 0) {
                                            asm volatile("barrier.sync 1, 128;" ::: "memory");
                                            if (tid == 0) {
                                                asm volatile(
                                                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                                    :: "r"((prefix_released_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                            }
                                        }
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile(
                                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                            :: "r"((output_finished_addr + ((int)((unsigned int)gemm_acc_tiles % 2)) * 8) & 0xFEFFFFFF) : "memory");
                                    }
                                    unsigned int scale_word_5 = 0;
                                    alignas(8) unsigned int block_8[16];
                                    #pragma unroll
                                    for (int j_16_1 = 0; j_16_1 < 16; j_16_1++) {
                                        block_8[j_16_1] = packed_6[j_16_1];
                                    }
                                    #pragma unroll
                                    for (int j_17 = 0; j_17 < 4; j_17++) {
                                        unsigned int address_8 = d_smem_addr + (unsigned int)(tid * 64) + (unsigned int)(j_17 * 16);
                                        address_8 = address_8 ^ (address_8 & 511) >> 7 << 4;
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_8 - smem_v41_addr)), "r"(packed_6[4 * j_17]), "r"(packed_6[4 * j_17 + 1]), "r"(packed_6[4 * j_17 + 2]), "r"(packed_6[4 * j_17 + 3]) : "memory");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        tma_store_5d((&up_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8, 0, 0, d_smem_addr);
                                        asm volatile("cp.async.bulk.commit_group;");
                                        asm volatile("cp.async.bulk.wait_group.read 1;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    uint32_t bf16x2_abs_12;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_12) : "r"(block_8[0]));
                                    unsigned int amax_pair_11 = bf16x2_abs_12;
                                    #pragma unroll
                                    for (int i_16_1 = 1; i_16_1 < 16; i_16_1++) {
                                        uint32_t bf16x2_abs_1_20;
                                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_20) : "r"(block_8[i_16_1]));
                                        uint32_t bf16x2_max_20;
                                        asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_20) : "r"(amax_pair_11), "r"(bf16x2_abs_1_20));
                                        amax_pair_11 = bf16x2_max_20;
                                    }
                                    uint16_t bf16_max_11;
                                    asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_11) : "h"((uint16_t)(amax_pair_11 & 65535)), "h"((uint16_t)(amax_pair_11 >> 16)));
                                    float amax_11;
                                    asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_11) : "h"((uint16_t)(bf16_max_11)));
                                    float scale_15 = fmaxf(amax_11 * 0.002232143f, 1e-12f);
                                    uint16_t _cvt_rp_satfinite_ue8m0x2_f32_76;
                                    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_76) : "f"(scale_15), "f"(scale_15));
                                    unsigned int scale_byte_11 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_76 & 255;
                                    unsigned int inverse_lane_11 = 254 - scale_byte_11 << 7;
                                    unsigned int inverse_11 = inverse_lane_11 | inverse_lane_11 << 16;
                                    alignas(8) unsigned int words_11[8];
                                    #pragma unroll
                                    for (int i_17_1 = 0; i_17_1 < 8; i_17_1++) {
                                        uint32_t bf16x2_mul_21;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_21) : "r"(block_8[i_17_1 * 2]), "r"(inverse_11));
                                        uint16_t e4m3x2_bf16x2_20;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_20) : "r"(bf16x2_mul_21));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_21);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_20) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        uint32_t bf16x2_mul_1_20;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_20) : "r"(block_8[i_17_1 * 2 + 1]), "r"(inverse_11));
                                        uint16_t _cvt_satfinite_e4m3x2_bf16x2_77;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_77) : "r"(bf16x2_mul_1_20));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_20);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_77) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        words_11[i_17_1] = (unsigned int)e4m3x2_bf16x2_20 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_77 << 16;
                                    }
                                    scale_word_5 = scale_word_5 | scale_byte_11;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_11[0]), "r"(words_11[1]), "r"(words_11[2]), "r"(words_11[3]) : "memory");
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_11[4]), "r"(words_11[5]), "r"(words_11[6]), "r"(words_11[7]) : "memory");
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2}], [%3], %4;"
                                            :: "l"((&up_q_store)), "r"(tile_word_4 * 256), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                    alignas(8) unsigned int block_9[16];
                                    #pragma unroll
                                    for (int j_18 = 0; j_18 < 16; j_18++) {
                                        block_9[j_18] = packed_6[16 + j_18];
                                    }
                                    #pragma unroll
                                    for (int j_19 = 0; j_19 < 4; j_19++) {
                                        unsigned int address_9 = d_smem_addr + 8192 + (unsigned int)(tid * 64) + (unsigned int)(j_19 * 16);
                                        address_9 = address_9 ^ (address_9 & 511) >> 7 << 4;
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_9 - smem_v41_addr)), "r"(packed_6[16 + 4 * j_19]), "r"(packed_6[16 + 4 * j_19 + 1]), "r"(packed_6[16 + 4 * j_19 + 2]), "r"(packed_6[16 + 4 * j_19 + 3]) : "memory");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        tma_store_5d((&up_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 1, 0, 0, d_smem_addr + 8192);
                                        asm volatile("cp.async.bulk.commit_group;");
                                        asm volatile("cp.async.bulk.wait_group.read 1;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    uint32_t bf16x2_abs_12_1;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_12_1) : "r"(block_9[0]));
                                    unsigned int amax_pair_11_1 = bf16x2_abs_12_1;
                                    #pragma unroll
                                    for (int i_18_1 = 1; i_18_1 < 16; i_18_1++) {
                                        uint32_t bf16x2_abs_1_21;
                                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_21) : "r"(block_9[i_18_1]));
                                        uint32_t bf16x2_max_21;
                                        asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_21) : "r"(amax_pair_11_1), "r"(bf16x2_abs_1_21));
                                        amax_pair_11_1 = bf16x2_max_21;
                                    }
                                    uint16_t bf16_max_11_1;
                                    asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_11_1) : "h"((uint16_t)(amax_pair_11_1 & 65535)), "h"((uint16_t)(amax_pair_11_1 >> 16)));
                                    float amax_11_1;
                                    asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_11_1) : "h"((uint16_t)(bf16_max_11_1)));
                                    float scale_15_1 = fmaxf(amax_11_1 * 0.002232143f, 1e-12f);
                                    uint16_t _cvt_rp_satfinite_ue8m0x2_f32_78;
                                    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_78) : "f"(scale_15_1), "f"(scale_15_1));
                                    unsigned int scale_byte_11_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_78 & 255;
                                    unsigned int inverse_lane_11_1 = 254 - scale_byte_11_1 << 7;
                                    unsigned int inverse_11_1 = inverse_lane_11_1 | inverse_lane_11_1 << 16;
                                    alignas(8) unsigned int words_11_1[8];
                                    #pragma unroll
                                    for (int i_19_1 = 0; i_19_1 < 8; i_19_1++) {
                                        uint32_t bf16x2_mul_22;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_22) : "r"(block_9[i_19_1 * 2]), "r"(inverse_11_1));
                                        uint16_t e4m3x2_bf16x2_21;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_21) : "r"(bf16x2_mul_22));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_22);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_21) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        uint32_t bf16x2_mul_1_21;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_21) : "r"(block_9[i_19_1 * 2 + 1]), "r"(inverse_11_1));
                                        uint16_t _cvt_satfinite_e4m3x2_bf16x2_79;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_79) : "r"(bf16x2_mul_1_21));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_21);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_79) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        words_11_1[i_19_1] = (unsigned int)e4m3x2_bf16x2_21 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_79 << 16;
                                    }
                                    scale_word_5 = scale_word_5 | scale_byte_11_1 << 8;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_11_1[0]), "r"(words_11_1[1]), "r"(words_11_1[2]), "r"(words_11_1[3]) : "memory");
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_11_1[4]), "r"(words_11_1[5]), "r"(words_11_1[6]), "r"(words_11_1[7]) : "memory");
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2}], [%3], %4;"
                                            :: "l"((&up_q_store)), "r"(tile_word_4 * 256 + 32), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                    alignas(8) unsigned int block_10[16];
                                    #pragma unroll
                                    for (int j_20 = 0; j_20 < 16; j_20++) {
                                        block_10[j_20] = packed_6[32 + j_20];
                                    }
                                    #pragma unroll
                                    for (int j_21 = 0; j_21 < 4; j_21++) {
                                        unsigned int address_10 = d_smem_addr + (unsigned int)(tid * 64) + (unsigned int)(j_21 * 16);
                                        address_10 = address_10 ^ (address_10 & 511) >> 7 << 4;
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_10 - smem_v41_addr)), "r"(packed_6[32 + 4 * j_21]), "r"(packed_6[32 + 4 * j_21 + 1]), "r"(packed_6[32 + 4 * j_21 + 2]), "r"(packed_6[32 + 4 * j_21 + 3]) : "memory");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        tma_store_5d((&up_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 2, 0, 0, d_smem_addr);
                                        asm volatile("cp.async.bulk.commit_group;");
                                        asm volatile("cp.async.bulk.wait_group.read 1;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    uint32_t bf16x2_abs_13;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_13) : "r"(block_10[0]));
                                    unsigned int amax_pair_12 = bf16x2_abs_13;
                                    #pragma unroll
                                    for (int i_20_1 = 1; i_20_1 < 16; i_20_1++) {
                                        uint32_t bf16x2_abs_1_22;
                                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_22) : "r"(block_10[i_20_1]));
                                        uint32_t bf16x2_max_22;
                                        asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_22) : "r"(amax_pair_12), "r"(bf16x2_abs_1_22));
                                        amax_pair_12 = bf16x2_max_22;
                                    }
                                    uint16_t bf16_max_12;
                                    asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_12) : "h"((uint16_t)(amax_pair_12 & 65535)), "h"((uint16_t)(amax_pair_12 >> 16)));
                                    float amax_12;
                                    asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_12) : "h"((uint16_t)(bf16_max_12)));
                                    float scale_16 = fmaxf(amax_12 * 0.002232143f, 1e-12f);
                                    uint16_t _cvt_rp_satfinite_ue8m0x2_f32_80;
                                    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_80) : "f"(scale_16), "f"(scale_16));
                                    unsigned int scale_byte_12 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_80 & 255;
                                    unsigned int inverse_lane_12 = 254 - scale_byte_12 << 7;
                                    unsigned int inverse_12 = inverse_lane_12 | inverse_lane_12 << 16;
                                    alignas(8) unsigned int words_12[8];
                                    #pragma unroll
                                    for (int i_21_1 = 0; i_21_1 < 8; i_21_1++) {
                                        uint32_t bf16x2_mul_23;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_23) : "r"(block_10[i_21_1 * 2]), "r"(inverse_12));
                                        uint16_t e4m3x2_bf16x2_22;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_22) : "r"(bf16x2_mul_23));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_23);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_22) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        uint32_t bf16x2_mul_1_22;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_22) : "r"(block_10[i_21_1 * 2 + 1]), "r"(inverse_12));
                                        uint16_t _cvt_satfinite_e4m3x2_bf16x2_81;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_81) : "r"(bf16x2_mul_1_22));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_22);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_81) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        words_12[i_21_1] = (unsigned int)e4m3x2_bf16x2_22 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_81 << 16;
                                    }
                                    scale_word_5 = scale_word_5 | scale_byte_12 << 16;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_12[0]), "r"(words_12[1]), "r"(words_12[2]), "r"(words_12[3]) : "memory");
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_12[4]), "r"(words_12[5]), "r"(words_12[6]), "r"(words_12[7]) : "memory");
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2}], [%3], %4;"
                                            :: "l"((&up_q_store)), "r"(tile_word_4 * 256 + 64), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                    alignas(8) unsigned int block_11[16];
                                    #pragma unroll
                                    for (int j_22 = 0; j_22 < 16; j_22++) {
                                        block_11[j_22] = packed_6[48 + j_22];
                                    }
                                    #pragma unroll
                                    for (int j_23 = 0; j_23 < 4; j_23++) {
                                        unsigned int address_11 = d_smem_addr + 8192 + (unsigned int)(tid * 64) + (unsigned int)(j_23 * 16);
                                        address_11 = address_11 ^ (address_11 & 511) >> 7 << 4;
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_11 - smem_v41_addr)), "r"(packed_6[48 + 4 * j_23]), "r"(packed_6[48 + 4 * j_23 + 1]), "r"(packed_6[48 + 4 * j_23 + 2]), "r"(packed_6[48 + 4 * j_23 + 3]) : "memory");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        tma_store_5d((&up_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 3, 0, 0, d_smem_addr + 8192);
                                        asm volatile("cp.async.bulk.commit_group;");
                                        asm volatile("cp.async.bulk.wait_group.read 1;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    uint32_t bf16x2_abs_14;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_14) : "r"(block_11[0]));
                                    unsigned int amax_pair_13 = bf16x2_abs_14;
                                    #pragma unroll
                                    for (int i_22_1 = 1; i_22_1 < 16; i_22_1++) {
                                        uint32_t bf16x2_abs_1_23;
                                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_23) : "r"(block_11[i_22_1]));
                                        uint32_t bf16x2_max_23;
                                        asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_23) : "r"(amax_pair_13), "r"(bf16x2_abs_1_23));
                                        amax_pair_13 = bf16x2_max_23;
                                    }
                                    uint16_t bf16_max_13;
                                    asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_13) : "h"((uint16_t)(amax_pair_13 & 65535)), "h"((uint16_t)(amax_pair_13 >> 16)));
                                    float amax_13;
                                    asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_13) : "h"((uint16_t)(bf16_max_13)));
                                    float scale_17 = fmaxf(amax_13 * 0.002232143f, 1e-12f);
                                    uint16_t _cvt_rp_satfinite_ue8m0x2_f32_82;
                                    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_82) : "f"(scale_17), "f"(scale_17));
                                    unsigned int scale_byte_13 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_82 & 255;
                                    unsigned int inverse_lane_13 = 254 - scale_byte_13 << 7;
                                    unsigned int inverse_13 = inverse_lane_13 | inverse_lane_13 << 16;
                                    alignas(8) unsigned int words_13[8];
                                    #pragma unroll
                                    for (int i_23_1 = 0; i_23_1 < 8; i_23_1++) {
                                        uint32_t bf16x2_mul_24;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_24) : "r"(block_11[i_23_1 * 2]), "r"(inverse_13));
                                        uint16_t e4m3x2_bf16x2_23;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_23) : "r"(bf16x2_mul_24));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_24);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_23) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        uint32_t bf16x2_mul_1_23;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_23) : "r"(block_11[i_23_1 * 2 + 1]), "r"(inverse_13));
                                        uint16_t _cvt_satfinite_e4m3x2_bf16x2_83;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_83) : "r"(bf16x2_mul_1_23));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_23);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_83) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        words_13[i_23_1] = (unsigned int)e4m3x2_bf16x2_23 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_83 << 16;
                                    }
                                    scale_word_5 = scale_word_5 | scale_byte_13 << 24;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_13[0]), "r"(words_13[1]), "r"(words_13[2]), "r"(words_13[3]) : "memory");
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_13[4]), "r"(words_13[5]), "r"(words_13[6]), "r"(words_13[7]) : "memory");
                                    smem_v43[tid % 32 * 4 + tid / 32] = scale_word_5;
                                    scale_word_5 = 0;
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2}], [%3], %4;"
                                            :: "l"((&up_q_store)), "r"(tile_word_4 * 256 + 96), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                        tma_store_3d((&up_sc_store), 0, 0, (tile_word_3 * 2 + cta_rank_0) * i_tiles + tile_word_4 * 2, smem_v43_addr);
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                    alignas(8) unsigned int block_12[16];
                                    #pragma unroll
                                    for (int j_24 = 0; j_24 < 16; j_24++) {
                                        block_12[j_24] = packed_6[64 + j_24];
                                    }
                                    #pragma unroll
                                    for (int j_25 = 0; j_25 < 4; j_25++) {
                                        unsigned int address_12 = d_smem_addr + (unsigned int)(tid * 64) + (unsigned int)(j_25 * 16);
                                        address_12 = address_12 ^ (address_12 & 511) >> 7 << 4;
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_12 - smem_v41_addr)), "r"(packed_6[64 + 4 * j_25]), "r"(packed_6[64 + 4 * j_25 + 1]), "r"(packed_6[64 + 4 * j_25 + 2]), "r"(packed_6[64 + 4 * j_25 + 3]) : "memory");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        tma_store_5d((&up_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 4, 0, 0, d_smem_addr);
                                        asm volatile("cp.async.bulk.commit_group;");
                                        asm volatile("cp.async.bulk.wait_group.read 1;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    uint32_t bf16x2_abs_15;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_15) : "r"(block_12[0]));
                                    unsigned int amax_pair_14 = bf16x2_abs_15;
                                    #pragma unroll
                                    for (int i_24_1 = 1; i_24_1 < 16; i_24_1++) {
                                        uint32_t bf16x2_abs_1_24;
                                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_24) : "r"(block_12[i_24_1]));
                                        uint32_t bf16x2_max_24;
                                        asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_24) : "r"(amax_pair_14), "r"(bf16x2_abs_1_24));
                                        amax_pair_14 = bf16x2_max_24;
                                    }
                                    uint16_t bf16_max_14;
                                    asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_14) : "h"((uint16_t)(amax_pair_14 & 65535)), "h"((uint16_t)(amax_pair_14 >> 16)));
                                    float amax_14;
                                    asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_14) : "h"((uint16_t)(bf16_max_14)));
                                    float scale_18 = fmaxf(amax_14 * 0.002232143f, 1e-12f);
                                    uint16_t _cvt_rp_satfinite_ue8m0x2_f32_84;
                                    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_84) : "f"(scale_18), "f"(scale_18));
                                    unsigned int scale_byte_14 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_84 & 255;
                                    unsigned int inverse_lane_14 = 254 - scale_byte_14 << 7;
                                    unsigned int inverse_14 = inverse_lane_14 | inverse_lane_14 << 16;
                                    alignas(8) unsigned int words_14[8];
                                    #pragma unroll
                                    for (int i_25_1 = 0; i_25_1 < 8; i_25_1++) {
                                        uint32_t bf16x2_mul_25;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_25) : "r"(block_12[i_25_1 * 2]), "r"(inverse_14));
                                        uint16_t e4m3x2_bf16x2_24;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_24) : "r"(bf16x2_mul_25));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_25);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_24) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        uint32_t bf16x2_mul_1_24;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_24) : "r"(block_12[i_25_1 * 2 + 1]), "r"(inverse_14));
                                        uint16_t _cvt_satfinite_e4m3x2_bf16x2_85;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_85) : "r"(bf16x2_mul_1_24));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_24);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_85) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        words_14[i_25_1] = (unsigned int)e4m3x2_bf16x2_24 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_85 << 16;
                                    }
                                    scale_word_5 = scale_word_5 | scale_byte_14;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_14[0]), "r"(words_14[1]), "r"(words_14[2]), "r"(words_14[3]) : "memory");
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_14[4]), "r"(words_14[5]), "r"(words_14[6]), "r"(words_14[7]) : "memory");
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2}], [%3], %4;"
                                            :: "l"((&up_q_store)), "r"(tile_word_4 * 256 + 128), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                    alignas(8) unsigned int block_13[16];
                                    #pragma unroll
                                    for (int j_26 = 0; j_26 < 16; j_26++) {
                                        block_13[j_26] = packed_6[80 + j_26];
                                    }
                                    #pragma unroll
                                    for (int j_27 = 0; j_27 < 4; j_27++) {
                                        unsigned int address_13 = d_smem_addr + 8192 + (unsigned int)(tid * 64) + (unsigned int)(j_27 * 16);
                                        address_13 = address_13 ^ (address_13 & 511) >> 7 << 4;
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_13 - smem_v41_addr)), "r"(packed_6[80 + 4 * j_27]), "r"(packed_6[80 + 4 * j_27 + 1]), "r"(packed_6[80 + 4 * j_27 + 2]), "r"(packed_6[80 + 4 * j_27 + 3]) : "memory");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        tma_store_5d((&up_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 5, 0, 0, d_smem_addr + 8192);
                                        asm volatile("cp.async.bulk.commit_group;");
                                        asm volatile("cp.async.bulk.wait_group.read 1;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    uint32_t bf16x2_abs_16;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_16) : "r"(block_13[0]));
                                    unsigned int amax_pair_15 = bf16x2_abs_16;
                                    #pragma unroll
                                    for (int i_26_1 = 1; i_26_1 < 16; i_26_1++) {
                                        uint32_t bf16x2_abs_1_25;
                                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_25) : "r"(block_13[i_26_1]));
                                        uint32_t bf16x2_max_25;
                                        asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_25) : "r"(amax_pair_15), "r"(bf16x2_abs_1_25));
                                        amax_pair_15 = bf16x2_max_25;
                                    }
                                    uint16_t bf16_max_15;
                                    asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_15) : "h"((uint16_t)(amax_pair_15 & 65535)), "h"((uint16_t)(amax_pair_15 >> 16)));
                                    float amax_15;
                                    asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_15) : "h"((uint16_t)(bf16_max_15)));
                                    float scale_19 = fmaxf(amax_15 * 0.002232143f, 1e-12f);
                                    uint16_t _cvt_rp_satfinite_ue8m0x2_f32_86;
                                    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_86) : "f"(scale_19), "f"(scale_19));
                                    unsigned int scale_byte_15 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_86 & 255;
                                    unsigned int inverse_lane_15 = 254 - scale_byte_15 << 7;
                                    unsigned int inverse_15 = inverse_lane_15 | inverse_lane_15 << 16;
                                    alignas(8) unsigned int words_15[8];
                                    #pragma unroll
                                    for (int i_27_1 = 0; i_27_1 < 8; i_27_1++) {
                                        uint32_t bf16x2_mul_26;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_26) : "r"(block_13[i_27_1 * 2]), "r"(inverse_15));
                                        uint16_t e4m3x2_bf16x2_25;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_25) : "r"(bf16x2_mul_26));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_26);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_25) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        uint32_t bf16x2_mul_1_25;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_25) : "r"(block_13[i_27_1 * 2 + 1]), "r"(inverse_15));
                                        uint16_t _cvt_satfinite_e4m3x2_bf16x2_87;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_87) : "r"(bf16x2_mul_1_25));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_25);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_87) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        words_15[i_27_1] = (unsigned int)e4m3x2_bf16x2_25 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_87 << 16;
                                    }
                                    scale_word_5 = scale_word_5 | scale_byte_15 << 8;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_15[0]), "r"(words_15[1]), "r"(words_15[2]), "r"(words_15[3]) : "memory");
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_15[4]), "r"(words_15[5]), "r"(words_15[6]), "r"(words_15[7]) : "memory");
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2}], [%3], %4;"
                                            :: "l"((&up_q_store)), "r"(tile_word_4 * 256 + 160), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                    alignas(8) unsigned int block_14[16];
                                    #pragma unroll
                                    for (int j_28 = 0; j_28 < 16; j_28++) {
                                        block_14[j_28] = packed_6[96 + j_28];
                                    }
                                    #pragma unroll
                                    for (int j_29 = 0; j_29 < 4; j_29++) {
                                        unsigned int address_14 = d_smem_addr + (unsigned int)(tid * 64) + (unsigned int)(j_29 * 16);
                                        address_14 = address_14 ^ (address_14 & 511) >> 7 << 4;
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_14 - smem_v41_addr)), "r"(packed_6[96 + 4 * j_29]), "r"(packed_6[96 + 4 * j_29 + 1]), "r"(packed_6[96 + 4 * j_29 + 2]), "r"(packed_6[96 + 4 * j_29 + 3]) : "memory");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        tma_store_5d((&up_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 6, 0, 0, d_smem_addr);
                                        asm volatile("cp.async.bulk.commit_group;");
                                        asm volatile("cp.async.bulk.wait_group.read 1;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    uint32_t bf16x2_abs_17;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_17) : "r"(block_14[0]));
                                    unsigned int amax_pair_16 = bf16x2_abs_17;
                                    #pragma unroll
                                    for (int i_28_1 = 1; i_28_1 < 16; i_28_1++) {
                                        uint32_t bf16x2_abs_1_26;
                                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_26) : "r"(block_14[i_28_1]));
                                        uint32_t bf16x2_max_26;
                                        asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_26) : "r"(amax_pair_16), "r"(bf16x2_abs_1_26));
                                        amax_pair_16 = bf16x2_max_26;
                                    }
                                    uint16_t bf16_max_16;
                                    asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_16) : "h"((uint16_t)(amax_pair_16 & 65535)), "h"((uint16_t)(amax_pair_16 >> 16)));
                                    float amax_16;
                                    asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_16) : "h"((uint16_t)(bf16_max_16)));
                                    float scale_20 = fmaxf(amax_16 * 0.002232143f, 1e-12f);
                                    uint16_t _cvt_rp_satfinite_ue8m0x2_f32_88;
                                    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_88) : "f"(scale_20), "f"(scale_20));
                                    unsigned int scale_byte_16 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_88 & 255;
                                    unsigned int inverse_lane_16 = 254 - scale_byte_16 << 7;
                                    unsigned int inverse_16 = inverse_lane_16 | inverse_lane_16 << 16;
                                    alignas(8) unsigned int words_16[8];
                                    #pragma unroll
                                    for (int i_29_1 = 0; i_29_1 < 8; i_29_1++) {
                                        uint32_t bf16x2_mul_27;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_27) : "r"(block_14[i_29_1 * 2]), "r"(inverse_16));
                                        uint16_t e4m3x2_bf16x2_26;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_26) : "r"(bf16x2_mul_27));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_27);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_26) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        uint32_t bf16x2_mul_1_26;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_26) : "r"(block_14[i_29_1 * 2 + 1]), "r"(inverse_16));
                                        uint16_t _cvt_satfinite_e4m3x2_bf16x2_89;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_89) : "r"(bf16x2_mul_1_26));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_26);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_89) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        words_16[i_29_1] = (unsigned int)e4m3x2_bf16x2_26 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_89 << 16;
                                    }
                                    scale_word_5 = scale_word_5 | scale_byte_16 << 16;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_16[0]), "r"(words_16[1]), "r"(words_16[2]), "r"(words_16[3]) : "memory");
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_16[4]), "r"(words_16[5]), "r"(words_16[6]), "r"(words_16[7]) : "memory");
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2}], [%3], %4;"
                                            :: "l"((&up_q_store)), "r"(tile_word_4 * 256 + 192), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                    alignas(8) unsigned int block_15[16];
                                    #pragma unroll
                                    for (int j_30 = 0; j_30 < 16; j_30++) {
                                        block_15[j_30] = packed_6[112 + j_30];
                                    }
                                    #pragma unroll
                                    for (int j_31 = 0; j_31 < 4; j_31++) {
                                        unsigned int address_15 = d_smem_addr + 8192 + (unsigned int)(tid * 64) + (unsigned int)(j_31 * 16);
                                        address_15 = address_15 ^ (address_15 & 511) >> 7 << 4;
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v41_addr + (address_15 - smem_v41_addr)), "r"(packed_6[112 + 4 * j_31]), "r"(packed_6[112 + 4 * j_31 + 1]), "r"(packed_6[112 + 4 * j_31 + 2]), "r"(packed_6[112 + 4 * j_31 + 3]) : "memory");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        tma_store_5d((&up_routed_out), 0, tile_word_3 * 256 + cta_rank_0 * 128, tile_word_4 * 8 + 7, 0, 0, d_smem_addr + 8192);
                                        asm volatile("cp.async.bulk.commit_group;");
                                        asm volatile("cp.async.bulk.wait_group.read 1;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    uint32_t bf16x2_abs_18;
                                    asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_18) : "r"(block_15[0]));
                                    unsigned int amax_pair_17 = bf16x2_abs_18;
                                    #pragma unroll
                                    for (int i_30 = 1; i_30 < 16; i_30++) {
                                        uint32_t bf16x2_abs_1_27;
                                        asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_27) : "r"(block_15[i_30]));
                                        uint32_t bf16x2_max_27;
                                        asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_27) : "r"(amax_pair_17), "r"(bf16x2_abs_1_27));
                                        amax_pair_17 = bf16x2_max_27;
                                    }
                                    uint16_t bf16_max_17;
                                    asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_17) : "h"((uint16_t)(amax_pair_17 & 65535)), "h"((uint16_t)(amax_pair_17 >> 16)));
                                    float amax_17;
                                    asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_17) : "h"((uint16_t)(bf16_max_17)));
                                    float scale_21 = fmaxf(amax_17 * 0.002232143f, 1e-12f);
                                    uint16_t _cvt_rp_satfinite_ue8m0x2_f32_90;
                                    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_90) : "f"(scale_21), "f"(scale_21));
                                    unsigned int scale_byte_17 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_90 & 255;
                                    unsigned int inverse_lane_17 = 254 - scale_byte_17 << 7;
                                    unsigned int inverse_17 = inverse_lane_17 | inverse_lane_17 << 16;
                                    alignas(8) unsigned int words_17[8];
                                    #pragma unroll
                                    for (int i_31 = 0; i_31 < 8; i_31++) {
                                        uint32_t bf16x2_mul_28;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_28) : "r"(block_15[i_31 * 2]), "r"(inverse_17));
                                        uint16_t e4m3x2_bf16x2_27;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_27) : "r"(bf16x2_mul_28));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_28);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_27) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        uint32_t bf16x2_mul_1_27;
                                        asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_27) : "r"(block_15[i_31 * 2 + 1]), "r"(inverse_17));
                                        uint16_t _cvt_satfinite_e4m3x2_bf16x2_91;
                                        #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                        asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_91) : "r"(bf16x2_mul_1_27));
                                        #else
                                        {
                                        const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_27);
                                        const float _lo = __uint_as_float(_bf16x2 << 16);
                                        const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_91) : "f"(_hi), "f"(_lo));
                                        }
                                        #endif
                                        words_17[i_31] = (unsigned int)e4m3x2_bf16x2_27 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_91 << 16;
                                    }
                                    scale_word_5 = scale_word_5 | scale_byte_17 << 24;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32)), "r"(words_17[0]), "r"(words_17[1]), "r"(words_17[2]), "r"(words_17[3]) : "memory");
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v42_addr + (unsigned int)(tid * 32 + 16)), "r"(words_17[4]), "r"(words_17[5]), "r"(words_17[6]), "r"(words_17[7]) : "memory");
                                    smem_v44[tid % 32 * 4 + tid / 32] = scale_word_5;
                                    scale_word_5 = 0;
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                                            " [%0, {%1, %2}], [%3], %4;"
                                            :: "l"((&up_q_store)), "r"(tile_word_4 * 256 + 224), "r"(tile_word_3 * 256 + cta_rank_0 * 128), "r"(smem_v42_addr), "l"(0x12F0000000000000ULL) : "memory");
                                        tma_store_3d((&up_sc_store), 0, 0, (tile_word_3 * 2 + cta_rank_0) * i_tiles + tile_word_4 * 2 + 1, smem_v44_addr);
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                                    if (tid == 0) {
                                        asm volatile("cp.async.bulk.wait_group.read 0;");
                                    }
                                    asm volatile("barrier.sync 4, 128;" ::: "memory");
                                    if (tid / 32 == 0) {
                                        if (warp == 0) {
                                            if (elect_sync()) {
                                                asm volatile("cp.async.bulk.wait_group 0;");
                                                bool enabled_value_7 = 1;
                                                if (enabled_value_7 != 0) {
                                                    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(gate_ready)) + (shared_gate + (macro_rows_4 + tile_word_3) * (intermediate / 256) + tile_word_4))), "r"(static_cast<unsigned int>(1)) : "memory");
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            gemm_deep += iterations_4;
                            gemm_layout += 1 - gemm_layout;
                            gemm_out0 += 1;
                            gemm_acc_tiles += 1;
                        }
                    } else {
                        int col_blocks_5 = intermediate / 128;
                        int num_tiles_1 = tokens / 128 * col_blocks_5;
                        int macro_row_offset_1 = 0;
                        int global_mini_5 = tile_word_0;
                        int mini_tiles = mini_size / 128 * col_blocks_5;
                        int first_tile_1 = (tile_word_1 - 2 * mini_gate) * 6 + cta_rank_0 * 3 + global_mini_5 * mini_tiles;
                        int tile_end_1 = ((num_tiles_1) < ((global_mini_5 + 1) * mini_tiles) ? (num_tiles_1) : ((global_mini_5 + 1) * mini_tiles));
                        int macro_tiles_1 = macro_size / 128;
                        if (first_tile_1 < tile_end_1) {
                            int first_row_2 = first_tile_1 / col_blocks_5;
                            int first_col_1 = first_tile_1 % col_blocks_5;
                            if (tid == 0) {
                                if (tile_end_1 > first_tile_1) {
                                    int row_4_1 = first_row_2;
                                    int col_0 = first_col_1;
                                    if (col_0 >= col_blocks_5) {
                                        row_4_1 = row_4_1 + 1;
                                        col_0 = col_0 - col_blocks_5;
                                    }
                                    mbarrier_arrive_expect_tx(swiglu_arrived_addr + ((int)((unsigned int)swiglu_seq % 3)) * 8, 65536);
                                    int parent_1 = row_4_1 / 2 * (intermediate / 256) + col_0 / 2;
                                    int poll_5_first;
                                    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_5_first) : "l"(gate_ready + (shared_gate + parent_1)) : "memory");
                                    int poll_5 = poll_5_first;
                                    while (poll_5 < 4) {
                                        asm volatile("nanosleep.u32 %0;" :: "r"(16));
                                        int poll_5_next;
                                        asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_5_next) : "l"(gate_ready + (shared_gate + parent_1)) : "memory");
                                        poll_5 = poll_5_next;
                                    }
                                    asm volatile("fence.acquire.gpu;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                                        :: "r"(gate_smem_addr + (unsigned int)swiglu_seq % 3 * 32768), "l"((&gate_routed_in)), "r"(0), "r"((row_4_1 - macro_row_offset_1) * 128), "r"(col_0 * 2), "r"(0), "r"(0), "r"(swiglu_arrived_addr + ((int)((unsigned int)swiglu_seq % 3)) * 8) : "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                                        :: "r"(up_smem_addr + (unsigned int)swiglu_seq % 3 * 32768), "l"((&up_routed_in)), "r"(0), "r"((row_4_1 - macro_row_offset_1) * 128), "r"(col_0 * 2), "r"(0), "r"(0), "r"(swiglu_arrived_addr + ((int)((unsigned int)swiglu_seq % 3)) * 8) : "memory");
                                }
                                if (tile_end_1 > first_tile_1 + 1) {
                                    int row_5_1 = first_row_2;
                                    int col_1_1 = first_col_1 + 1;
                                    if (col_1_1 >= col_blocks_5) {
                                        row_5_1 = row_5_1 + 1;
                                        col_1_1 = col_1_1 - col_blocks_5;
                                    }
                                    mbarrier_arrive_expect_tx(swiglu_arrived_addr + ((int)((unsigned int)(swiglu_seq + 1) % 3)) * 8, 65536);
                                    int parent_2 = row_5_1 / 2 * (intermediate / 256) + col_1_1 / 2;
                                    int poll_6_first;
                                    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_6_first) : "l"(gate_ready + (shared_gate + parent_2)) : "memory");
                                    int poll_6 = poll_6_first;
                                    while (poll_6 < 4) {
                                        asm volatile("nanosleep.u32 %0;" :: "r"(16));
                                        int poll_6_next;
                                        asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_6_next) : "l"(gate_ready + (shared_gate + parent_2)) : "memory");
                                        poll_6 = poll_6_next;
                                    }
                                    asm volatile("fence.acquire.gpu;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                                        :: "r"(gate_smem_addr + (unsigned int)(swiglu_seq + 1) % 3 * 32768), "l"((&gate_routed_in)), "r"(0), "r"((row_5_1 - macro_row_offset_1) * 128), "r"(col_1_1 * 2), "r"(0), "r"(0), "r"(swiglu_arrived_addr + ((int)((unsigned int)(swiglu_seq + 1) % 3)) * 8) : "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                                        :: "r"(up_smem_addr + (unsigned int)(swiglu_seq + 1) % 3 * 32768), "l"((&up_routed_in)), "r"(0), "r"((row_5_1 - macro_row_offset_1) * 128), "r"(col_1_1 * 2), "r"(0), "r"(0), "r"(swiglu_arrived_addr + ((int)((unsigned int)(swiglu_seq + 1) % 3)) * 8) : "memory");
                                }
                                if (tile_end_1 > first_tile_1 + 2) {
                                    int row_6_1 = first_row_2;
                                    int col_2_1 = first_col_1 + 2;
                                    if (col_2_1 >= col_blocks_5) {
                                        row_6_1 = row_6_1 + 1;
                                        col_2_1 = col_2_1 - col_blocks_5;
                                    }
                                    mbarrier_arrive_expect_tx(swiglu_arrived_addr + ((int)((unsigned int)(swiglu_seq + 2) % 3)) * 8, 65536);
                                    int parent_3 = row_6_1 / 2 * (intermediate / 256) + col_2_1 / 2;
                                    int poll_7_first;
                                    asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_7_first) : "l"(gate_ready + (shared_gate + parent_3)) : "memory");
                                    int poll_7 = poll_7_first;
                                    while (poll_7 < 4) {
                                        asm volatile("nanosleep.u32 %0;" :: "r"(16));
                                        int poll_7_next;
                                        asm volatile("ld.relaxed.gpu.s32 %0, [%1];" : "=r"(poll_7_next) : "l"(gate_ready + (shared_gate + parent_3)) : "memory");
                                        poll_7 = poll_7_next;
                                    }
                                    asm volatile("fence.acquire.gpu;" ::: "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                                        :: "r"(gate_smem_addr + (unsigned int)(swiglu_seq + 2) % 3 * 32768), "l"((&gate_routed_in)), "r"(0), "r"((row_6_1 - macro_row_offset_1) * 128), "r"(col_2_1 * 2), "r"(0), "r"(0), "r"(swiglu_arrived_addr + ((int)((unsigned int)(swiglu_seq + 2) % 3)) * 8) : "memory");
                                    asm volatile(
                                        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                                        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                                        :: "r"(up_smem_addr + (unsigned int)(swiglu_seq + 2) % 3 * 32768), "l"((&up_routed_in)), "r"(0), "r"((row_6_1 - macro_row_offset_1) * 128), "r"(col_2_1 * 2), "r"(0), "r"(0), "r"(swiglu_arrived_addr + ((int)((unsigned int)(swiglu_seq + 2) % 3)) * 8) : "memory");
                                }
                            }
                            #pragma unroll 1
                            for (int stage_3 = 0; stage_3 < 3; stage_3++) {
                                if (tile_end_1 > first_tile_1 + stage_3) {
                                    int _stage_swiglu_arrived_1 = (int)((unsigned int)(swiglu_seq + stage_3) % 3);
                                    int _parity_swiglu_arrived_1 = (int)((unsigned int)(swiglu_seq + stage_3) / 3 % 2);
                                    mbarrier_wait(swiglu_arrived_addr + (_stage_swiglu_arrived_1) * 8, _parity_swiglu_arrived_1);
                                    int slot_2 = (int)((unsigned int)(swiglu_seq + stage_3) % 3);
                                    int row_14 = first_row_2;
                                    int col_29 = first_col_1 + stage_3;
                                    if (col_29 >= col_blocks_5) {
                                        row_14 = row_14 + 1;
                                        col_29 = col_29 - col_blocks_5;
                                    }
                                    alignas(8) float gate_1[64];
                                    alignas(8) float up_1[64];
                                    alignas(8) float denominator_1[64];
                                    int warp_2 = tid / 32;
                                    int local_warp_1 = warp_2 / 4 + warp_2 % 4 * 2;
                                    int lane_7 = tid % 32;
                                    #pragma unroll
                                    for (int tile_col_3 = 0; tile_col_3 < 8; tile_col_3++) {
                                        alignas(8) unsigned int packed_7[4];
                                        unsigned int address_16 = gate_smem_addr + (unsigned int)(slot_2 * 32768) + (unsigned int)(((tile_col_3 * 16 + lane_7 / 16 * 8) / 64 * 128 * 64 + (local_warp_1 * 16 + lane_7 % 16) * 64 + (tile_col_3 * 16 + lane_7 / 16 * 8) % 64) * 2);
                                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                            : "=r"(packed_7[0]), "=r"(packed_7[1]), "=r"(packed_7[2]), "=r"(packed_7[3])
                                            : "r"(address_16 ^ (address_16 & 1023) >> 7 << 4)
                                            : "memory");
                                        #pragma unroll
                                        for (int pair_7 = 0; pair_7 < 4; pair_7++) {
                                            float2 cvt_f32_2 = cake_bf16x2_to_f32x2(__as_bf16x2(packed_7[pair_7]));
                                            gate_1[tile_col_3 * 8 + pair_7 * 2] = cvt_f32_2.x;
                                            gate_1[tile_col_3 * 8 + pair_7 * 2 + 1] = cvt_f32_2.y;
                                        }
                                    }
                                    int warp_1_1 = tid / 32;
                                    int local_warp_1_1 = warp_1_1 / 4 + warp_1_1 % 4 * 2;
                                    int lane_1_1 = tid % 32;
                                    #pragma unroll
                                    for (int tile_col_4 = 0; tile_col_4 < 8; tile_col_4++) {
                                        alignas(8) unsigned int packed_8[4];
                                        unsigned int address_17 = up_smem_addr + (unsigned int)(slot_2 * 32768) + (unsigned int)(((tile_col_4 * 16 + lane_1_1 / 16 * 8) / 64 * 128 * 64 + (local_warp_1_1 * 16 + lane_1_1 % 16) * 64 + (tile_col_4 * 16 + lane_1_1 / 16 * 8) % 64) * 2);
                                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                            : "=r"(packed_8[0]), "=r"(packed_8[1]), "=r"(packed_8[2]), "=r"(packed_8[3])
                                            : "r"(address_17 ^ (address_17 & 1023) >> 7 << 4)
                                            : "memory");
                                        #pragma unroll
                                        for (int pair_8 = 0; pair_8 < 4; pair_8++) {
                                            float2 cvt_f32_3 = cake_bf16x2_to_f32x2(__as_bf16x2(packed_8[pair_8]));
                                            up_1[tile_col_4 * 8 + pair_8 * 2] = cvt_f32_3.x;
                                            up_1[tile_col_4 * 8 + pair_8 * 2 + 1] = cvt_f32_3.y;
                                        }
                                    }
                                    #pragma unroll
                                    for (int elem_7 = 0; elem_7 < 64; elem_7++) {
                                        gate_1[elem_7] = fminf(gate_1[elem_7], swiglu_limit);
                                    }
                                    #pragma unroll
                                    for (int elem_8 = 0; elem_8 < 64; elem_8++) {
                                        up_1[elem_8] = fminf(fmaxf(up_1[elem_8], -swiglu_limit), swiglu_limit);
                                    }
                                    #pragma unroll
                                    for (int elem_9 = 0; elem_9 < 64; elem_9++) {
                                        denominator_1[elem_9] = gate_1[elem_9] * -1.0f;
                                    }
                                    #pragma unroll
                                    for (int elem_10 = 0; elem_10 < 64; elem_10++) {
                                        float _exp_92 = expf(denominator_1[elem_10]);
                                        denominator_1[elem_10] = _exp_92;
                                    }
                                    #pragma unroll
                                    for (int elem_11 = 0; elem_11 < 64; elem_11++) {
                                        denominator_1[elem_11] = denominator_1[elem_11] + 1.0f;
                                    }
                                    #pragma unroll
                                    for (int elem_12 = 0; elem_12 < 64; elem_12++) {
                                        gate_1[elem_12] = gate_1[elem_12] / denominator_1[elem_12];
                                    }
                                    #pragma unroll
                                    for (int elem_13 = 0; elem_13 < 64; elem_13++) {
                                        gate_1[elem_13] = gate_1[elem_13] * up_1[elem_13];
                                    }
                                    int warp_w = tid / 32;
                                    int local_warp_w = warp_w / 4 + warp_w % 4 * 2;
                                    int lane_w = tid % 32;
                                    alignas(8) float row_w[2];
                                    int r_tile_0 = local_warp_w * 16 + lane_w / 4;
                                    float w_val_0 = 0.0f;
                                    int w_peer_0 = schedule_rank[row_14 * 128 + r_tile_0];
                                    int w_tok_0 = schedule_token[row_14 * 128 + r_tile_0];
                                    if (w_peer_0 >= 0) {
                                        w_val_0 = reinterpret_cast<float*>(weight_peers[w_peer_0])[w_tok_0];
                                    }
                                    row_w[0] = w_val_0;
                                    int r_tile_1 = local_warp_w * 16 + 8 + lane_w / 4;
                                    float w_val_1 = 0.0f;
                                    int w_peer_1 = schedule_rank[row_14 * 128 + r_tile_1];
                                    int w_tok_1 = schedule_token[row_14 * 128 + r_tile_1];
                                    if (w_peer_1 >= 0) {
                                        w_val_1 = reinterpret_cast<float*>(weight_peers[w_peer_1])[w_tok_1];
                                    }
                                    row_w[1] = w_val_1;
                                    #pragma unroll
                                    for (int w_col = 0; w_col < 8; w_col++) {
                                        #pragma unroll
                                        for (int w_pair = 0; w_pair < 4; w_pair++) {
                                            float w_use = row_w[w_pair % 2];
                                            gate_1[w_col * 8 + w_pair * 2] = gate_1[w_col * 8 + w_pair * 2] * w_use;
                                            gate_1[w_col * 8 + w_pair * 2 + 1] = gate_1[w_col * 8 + w_pair * 2 + 1] * w_use;
                                        }
                                    }
                                    __syncthreads();
                                    int warp_4_1 = tid / 32;
                                    int local_warp_5_1 = warp_4_1 / 4 + warp_4_1 % 4 * 2;
                                    int lane_6_1 = tid % 32;
                                    #pragma unroll
                                    for (int tile_col_5 = 0; tile_col_5 < 8; tile_col_5++) {
                                        alignas(8) unsigned int packed_9[4];
                                        #pragma unroll
                                        for (int pair_9 = 0; pair_9 < 4; pair_9++) {
                                            packed_9[pair_9] = __as_u32(__float22bfloat162_rn(make_float2(gate_1[tile_col_5 * 8 + pair_9 * 2], gate_1[tile_col_5 * 8 + pair_9 * 2 + 1])));
                                        }
                                        int row_0_1 = local_warp_5_1 * 16 + lane_6_1 % 16;
                                        int col_1_2 = tile_col_5 * 16 + lane_6_1 / 16 * 8;
                                        uint32_t _stmatrix_addr_93 = static_cast<uint32_t>(flat_view_addr_1 + (unsigned int)((row_0_1 * 136 + col_1_2) * 2));
                                        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                            :: "r"(_stmatrix_addr_93), "r"(*reinterpret_cast<const uint32_t*>(&packed_9[0])), "r"(*reinterpret_cast<const uint32_t*>(&packed_9[1])), "r"(*reinterpret_cast<const uint32_t*>(&packed_9[2])), "r"(*reinterpret_cast<const uint32_t*>(&packed_9[3]))
                                            : "memory");
                                    }
                                    __syncthreads();
                                    int out_base = slot_2 * 8192;
                                    if (tid >= 128) {
                                        int row_7_1 = tid - 128;
                                        unsigned int scale_word_6 = 0;
                                        #pragma unroll 1
                                        for (int j_32 = 0; j_32 < 4; j_32++) {
                                            int k_block_8 = (j_32 + (tid - 128) / 8) % 4;
                                            alignas(8) unsigned int pairs_4[16];
                                            #pragma unroll
                                            for (int k_20 = 0; k_20 < 16; k_20++) {
                                                int col_3_1 = k_block_8 * 32 + ((tid - 128) * 4 + k_20 * 2) % 32;
                                                pairs_4[k_20] = flat_view_2[(row_7_1 * 136 + col_3_1) / 2];
                                            }
                                            uint32_t bf16x2_abs_19;
                                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_19) : "r"(pairs_4[0]));
                                            unsigned int amax_pair_18 = bf16x2_abs_19;
                                            #pragma unroll
                                            for (int i_32 = 1; i_32 < 16; i_32++) {
                                                uint32_t bf16x2_abs_1_28;
                                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_28) : "r"(pairs_4[i_32]));
                                                uint32_t bf16x2_max_28;
                                                asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_28) : "r"(amax_pair_18), "r"(bf16x2_abs_1_28));
                                                amax_pair_18 = bf16x2_max_28;
                                            }
                                            uint16_t bf16_max_18;
                                            asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_18) : "h"((uint16_t)(amax_pair_18 & 65535)), "h"((uint16_t)(amax_pair_18 >> 16)));
                                            float amax_18;
                                            asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_18) : "h"((uint16_t)(bf16_max_18)));
                                            float scale_22 = fmaxf(amax_18 * 0.002232143f, 1e-12f);
                                            uint16_t _cvt_rp_satfinite_ue8m0x2_f32_94;
                                            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_94) : "f"(scale_22), "f"(scale_22));
                                            unsigned int scale_byte_18 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_94 & 255;
                                            unsigned int inverse_lane_18 = 254 - scale_byte_18 << 7;
                                            unsigned int inverse_18 = inverse_lane_18 | inverse_lane_18 << 16;
                                            alignas(8) unsigned int words_18[8];
                                            #pragma unroll
                                            for (int i_33 = 0; i_33 < 8; i_33++) {
                                                uint32_t bf16x2_mul_29;
                                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_29) : "r"(pairs_4[i_33 * 2]), "r"(inverse_18));
                                                uint16_t e4m3x2_bf16x2_28;
                                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_28) : "r"(bf16x2_mul_29));
                                                #else
                                                {
                                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_29);
                                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_28) : "f"(_hi), "f"(_lo));
                                                }
                                                #endif
                                                uint32_t bf16x2_mul_1_28;
                                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_28) : "r"(pairs_4[i_33 * 2 + 1]), "r"(inverse_18));
                                                uint16_t _cvt_satfinite_e4m3x2_bf16x2_95;
                                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_95) : "r"(bf16x2_mul_1_28));
                                                #else
                                                {
                                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_28);
                                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_95) : "f"(_hi), "f"(_lo));
                                                }
                                                #endif
                                                words_18[i_33] = (unsigned int)e4m3x2_bf16x2_28 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_95 << 16;
                                            }
                                            scale_word_6 = scale_word_6 | scale_byte_18 << (unsigned int)(k_block_8 * 8);
                                            #pragma unroll
                                            for (int k_21 = 0; k_21 < 8; k_21++) {
                                                int col_4_1 = k_block_8 * 32 + ((tid - 128) * 4 + k_21 * 4) % 32;
                                                flat_view_3[out_base + (row_7_1 * 128 + col_4_1) / 4] = words_18[k_21];
                                            }
                                            float scale_22_1 = __uint_as_float(scale_byte_18 << 23);
                                            alignas(8) unsigned int pairs_4_1[16];
                                            #pragma unroll
                                            for (int i_34 = 0; i_34 < 8; i_34++) {
                                                float2 lo_8;
                                                asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                                    "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                                    "mov.b32 {lo, hi}, pair;\n"
                                                    "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                                    : "=f"(lo_8.x), "=f"(lo_8.y) : "h"((uint16_t)(words_18[i_34] & 65535)));
                                                float2 hi_8;
                                                asm("{ .reg .b32 pair; .reg .b16 lo, hi;\n"
                                                    "cvt.rn.f16x2.e4m3x2 pair, %2;\n"
                                                    "mov.b32 {lo, hi}, pair;\n"
                                                    "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
                                                    : "=f"(hi_8.x), "=f"(hi_8.y) : "h"((uint16_t)(words_18[i_34] >> 16)));
                                                pairs_4_1[i_34 * 2] = __as_u32(__float22bfloat162_rn(make_float2(lo_8.x * scale_22_1, lo_8.y * scale_22_1)));
                                                pairs_4_1[i_34 * 2 + 1] = __as_u32(__float22bfloat162_rn(make_float2(hi_8.x * scale_22_1, hi_8.y * scale_22_1)));
                                            }
                                            #pragma unroll
                                            for (int k_22 = 0; k_22 < 16; k_22++) {
                                                int col_5_1 = k_block_8 * 32 + ((tid - 128) * 4 + k_22 * 2) % 32;
                                                flat_view_2[(row_7_1 * 136 + col_5_1) / 2] = pairs_4_1[k_22];
                                            }
                                        }
                                        flat_view_4[out_base + row_7_1 % 32 * 4 + row_7_1 / 32] = scale_word_6;
                                    }
                                    __syncthreads();
                                    if (tid < 128) {
                                        int r_4 = tid % 64;
                                        int row0_8 = r_4 * 2;
                                        int row1_8 = row0_8 + 1;
                                        int half_8 = tid / 64;
                                        int word_stride_4 = 68;
                                        int scale_base0_4 = (row0_8 % 32 * 4 + row0_8 / 32) * 4;
                                        int scale_base1_4 = (row1_8 % 32 * 4 + row1_8 / 32) * 4;
                                        #pragma unroll 1
                                        for (int j_33 = 0; j_33 < 2; j_33++) {
                                            int k_block_9 = (half_8 * 2 + j_33 + tid / 8) % 4;
                                            alignas(8) unsigned int pairs0_4[16];
                                            alignas(8) unsigned int pairs1_4[16];
                                            #pragma unroll
                                            for (int k_23 = 0; k_23 < 16; k_23++) {
                                                int col_6_1 = k_block_9 * 32 + (tid * 4 + k_23 * 2) % 32;
                                                unsigned int w0_4 = flat_view_2[col_6_1 * word_stride_4 + r_4];
                                                unsigned int w1_4 = flat_view_2[(col_6_1 + 1) * word_stride_4 + r_4];
                                                uint32_t lo_9;
                                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_9) : "r"(w0_4), "r"(w1_4));
                                                uint32_t hi_9;
                                                asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(hi_9) : "r"(w0_4), "r"(w1_4));
                                                pairs0_4[k_23] = lo_9;
                                                pairs1_4[k_23] = hi_9;
                                            }
                                            uint32_t bf16x2_abs_20;
                                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_20) : "r"(pairs0_4[0]));
                                            unsigned int amax_pair_19 = bf16x2_abs_20;
                                            #pragma unroll
                                            for (int i_35 = 1; i_35 < 16; i_35++) {
                                                uint32_t bf16x2_abs_1_29;
                                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_29) : "r"(pairs0_4[i_35]));
                                                uint32_t bf16x2_max_29;
                                                asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_29) : "r"(amax_pair_19), "r"(bf16x2_abs_1_29));
                                                amax_pair_19 = bf16x2_max_29;
                                            }
                                            uint16_t bf16_max_19;
                                            asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_19) : "h"((uint16_t)(amax_pair_19 & 65535)), "h"((uint16_t)(amax_pair_19 >> 16)));
                                            float amax_19;
                                            asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_19) : "h"((uint16_t)(bf16_max_19)));
                                            float scale_23 = fmaxf(amax_19 * 0.002232143f, 1e-12f);
                                            uint16_t _cvt_rp_satfinite_ue8m0x2_f32_96;
                                            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_96) : "f"(scale_23), "f"(scale_23));
                                            unsigned int scale_byte_19 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_96 & 255;
                                            unsigned int inverse_lane_19 = 254 - scale_byte_19 << 7;
                                            unsigned int inverse_19 = inverse_lane_19 | inverse_lane_19 << 16;
                                            alignas(8) unsigned int words_19[8];
                                            #pragma unroll
                                            for (int i_36 = 0; i_36 < 8; i_36++) {
                                                uint32_t bf16x2_mul_30;
                                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_30) : "r"(pairs0_4[i_36 * 2]), "r"(inverse_19));
                                                uint16_t e4m3x2_bf16x2_29;
                                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_29) : "r"(bf16x2_mul_30));
                                                #else
                                                {
                                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_30);
                                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_29) : "f"(_hi), "f"(_lo));
                                                }
                                                #endif
                                                uint32_t bf16x2_mul_1_29;
                                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_29) : "r"(pairs0_4[i_36 * 2 + 1]), "r"(inverse_19));
                                                uint16_t _cvt_satfinite_e4m3x2_bf16x2_97;
                                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_97) : "r"(bf16x2_mul_1_29));
                                                #else
                                                {
                                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_29);
                                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_97) : "f"(_hi), "f"(_lo));
                                                }
                                                #endif
                                                words_19[i_36] = (unsigned int)e4m3x2_bf16x2_29 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_97 << 16;
                                            }
                                            uint32_t bf16x2_abs_19_1;
                                            asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_19_1) : "r"(pairs1_4[0]));
                                            unsigned int amax_pair_18_1 = bf16x2_abs_19_1;
                                            #pragma unroll
                                            for (int i_37 = 1; i_37 < 16; i_37++) {
                                                uint32_t bf16x2_abs_1_30;
                                                asm("abs.bf16x2 %0, %1;" : "=r"(bf16x2_abs_1_30) : "r"(pairs1_4[i_37]));
                                                uint32_t bf16x2_max_30;
                                                asm("max.bf16x2 %0, %1, %2;" : "=r"(bf16x2_max_30) : "r"(amax_pair_18_1), "r"(bf16x2_abs_1_30));
                                                amax_pair_18_1 = bf16x2_max_30;
                                            }
                                            uint16_t bf16_max_18_1;
                                            asm("max.bf16 %0, %1, %2;" : "=h"(bf16_max_18_1) : "h"((uint16_t)(amax_pair_18_1 & 65535)), "h"((uint16_t)(amax_pair_18_1 >> 16)));
                                            float amax_18_1;
                                            asm("cvt.f32.bf16 %0, %1;" : "=f"(amax_18_1) : "h"((uint16_t)(bf16_max_18_1)));
                                            float scale_23_1 = fmaxf(amax_18_1 * 0.002232143f, 1e-12f);
                                            uint16_t _cvt_rp_satfinite_ue8m0x2_f32_98;
                                            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_cvt_rp_satfinite_ue8m0x2_f32_98) : "f"(scale_23_1), "f"(scale_23_1));
                                            unsigned int scale_byte_18_1 = (unsigned int)_cvt_rp_satfinite_ue8m0x2_f32_98 & 255;
                                            unsigned int inverse_lane_18_1 = 254 - scale_byte_18_1 << 7;
                                            unsigned int inverse_18_1 = inverse_lane_18_1 | inverse_lane_18_1 << 16;
                                            alignas(8) unsigned int words_18_1[8];
                                            #pragma unroll
                                            for (int i_38 = 0; i_38 < 8; i_38++) {
                                                uint32_t bf16x2_mul_31;
                                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_31) : "r"(pairs1_4[i_38 * 2]), "r"(inverse_18_1));
                                                uint16_t e4m3x2_bf16x2_30;
                                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(e4m3x2_bf16x2_30) : "r"(bf16x2_mul_31));
                                                #else
                                                {
                                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_31);
                                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3x2_bf16x2_30) : "f"(_hi), "f"(_lo));
                                                }
                                                #endif
                                                uint32_t bf16x2_mul_1_30;
                                                asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf16x2_mul_1_30) : "r"(pairs1_4[i_38 * 2 + 1]), "r"(inverse_18_1));
                                                uint16_t _cvt_satfinite_e4m3x2_bf16x2_99;
                                                #if !defined(CAKE_CVT_SATFINITE_E4M3X2_BF16X2_FALLBACK) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                                                asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_99) : "r"(bf16x2_mul_1_30));
                                                #else
                                                {
                                                const uint32_t _bf16x2 = (uint32_t)(bf16x2_mul_1_30);
                                                const float _lo = __uint_as_float(_bf16x2 << 16);
                                                const float _hi = __uint_as_float(_bf16x2 & 0xFFFF0000u);
                                                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_bf16x2_99) : "f"(_hi), "f"(_lo));
                                                }
                                                #endif
                                                words_18_1[i_38] = (unsigned int)e4m3x2_bf16x2_30 | (unsigned int)_cvt_satfinite_e4m3x2_bf16x2_99 << 16;
                                            }
                                            #pragma unroll
                                            for (int k_24 = 0; k_24 < 8; k_24++) {
                                                int col_7_1 = k_block_9 * 32 + (tid * 4 + k_24 * 4) % 32;
                                                flat_view_5[out_base + (row0_8 * 128 + col_7_1) / 4] = words_19[k_24];
                                                flat_view_5[out_base + (row1_8 * 128 + col_7_1) / 4] = words_18_1[k_24];
                                            }
                                            {
                                                uint32_t _byte_100 = static_cast<uint32_t>(scale_byte_19) & 0xFFu;
                                                uint32_t _addr_100 = static_cast<uint32_t>(flat_view_addr_6 + (unsigned int)(out_base * 4 + scale_base0_4 + k_block_9));
                                                asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_100), "r"(_byte_100) : "memory");
                                            }
                                            {
                                                uint32_t _byte_101 = static_cast<uint32_t>(scale_byte_18_1) & 0xFFu;
                                                uint32_t _addr_101 = static_cast<uint32_t>(flat_view_addr_6 + (unsigned int)(out_base * 4 + scale_base1_4 + k_block_9));
                                                asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_101), "r"(_byte_101) : "memory");
                                            }
                                        }
                                    }
                                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                    __syncthreads();
                                    if (tid == 0) {
                                        int local_row = row_14 - macro_row_offset_1;
                                        tma_store_2d((&hidden_q_store), col_29 * 128, local_row * 128, flat_view_addr_3 + (unsigned int)(slot_2 * 32768));
                                        tma_store_3d((&hidden_sc_store), 0, 0, local_row * col_blocks_5 + col_29, flat_view_addr_4 + (unsigned int)(slot_2 * 32768));
                                        tma_store_2d((&hidden_t_store), local_row * 128, col_29 * 128, flat_view_addr_5 + (unsigned int)(slot_2 * 32768));
                                        tma_store_3d((&hidden_sc_t_store), 0, 0, col_29 * macro_tiles_1 + local_row, flat_view_addr_6 + (unsigned int)(slot_2 * 32768));
                                        asm volatile("cp.async.bulk.commit_group;");
                                    }
                                }
                            }
                            if (tid == 0) {
                                asm volatile("cp.async.bulk.wait_group 0;");
                                if (tile_end_1 > first_tile_1) {
                                    int row_8_1 = first_row_2;
                                    if (col_blocks_5 <= first_col_1) {
                                        row_8_1 = row_8_1 + 1;
                                    }
                                    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(hidden_ready)) + (shared_rows + row_8_1 / 2))), "r"(static_cast<unsigned int>(1)) : "memory");
                                }
                                if (tile_end_1 > first_tile_1 + 1) {
                                    int row_9_1 = first_row_2;
                                    if (col_blocks_5 <= first_col_1 + 1) {
                                        row_9_1 = row_9_1 + 1;
                                    }
                                    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(hidden_ready)) + (shared_rows + row_9_1 / 2))), "r"(static_cast<unsigned int>(1)) : "memory");
                                }
                                if (tile_end_1 > first_tile_1 + 2) {
                                    int row_10_1 = first_row_2;
                                    if (col_blocks_5 <= first_col_1 + 2) {
                                        row_10_1 = row_10_1 + 1;
                                    }
                                    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(hidden_ready)) + (shared_rows + row_10_1 / 2))), "r"(static_cast<unsigned int>(1)) : "memory");
                                }
                            }
                        }
                        int _min_103 = ((3) < (tile_end_1 - first_tile_1) ? (3) : (tile_end_1 - first_tile_1));
                        int _max_102 = ((0) > (_min_103) ? (0) : (_min_103));
                        swiglu_seq += _max_102;
                    }
                }
            }
            if (tid / 32 == 5) {
                if (warp == 5) {
                    if (elect_sync()) {
                        int _parity_schedule_arrived = (int)((unsigned int)iteration % 2);
                        mbarrier_wait_cluster_hint(schedule_arrived_addr, _parity_schedule_arrived, 10000000);
                        uint32_t _clc_valid_0 = 0;
                        uint32_t _clc_ctaid_x_0;
                        uint32_t _clc_ctaid_y_0;
                        uint32_t _clc_ctaid_z_0;
                        asm volatile(
                            "{\n\t"
                            ".reg .pred p1;\n\t"
                            ".reg .b128 clc_r;\n\t"
                            "ld.shared.b128 clc_r, [%4];\n\t"
                            "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                            "selp.u32 %3, 1, 0, p1;\n\t"
                            "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                            "}\n"
                            : "=r"(_clc_ctaid_x_0), "=r"(_clc_ctaid_y_0), "=r"(_clc_ctaid_z_0), "=r"(_clc_valid_0)
                            : "r"(flat_view_addr + 0 * 16 + 0 * 16)
                            : "memory");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int decoded_cluster = -1;
                        if (_clc_valid_0 != 0) {
                            decoded_cluster = (int)(_clc_ctaid_x_0 / 2);
                        }
                        int mini_0 = 0;
                        int task_0 = 0;
                        int swiglu_0 = 0;
                        if (shared_tasks <= decoded_cluster - comm_clusters) {
                            uint32_t fast_div_q_2 = (mini_tasks_div.divisor != 1) ? (__umulhi((uint32_t)((unsigned int)(decoded_cluster - comm_clusters - shared_tasks)), mini_tasks_div.multiplier) >> mini_tasks_div.shift_right) : (uint32_t)((unsigned int)(decoded_cluster - comm_clusters - shared_tasks));
                            uint32_t fast_div_r_2 = (uint32_t)((unsigned int)(decoded_cluster - comm_clusters - shared_tasks)) - fast_div_q_2 * (uint32_t)(mini_tasks_div.divisor);
                            mini_0 = (int)fast_div_q_2;
                            task_0 = (int)fast_div_r_2;
                            if (task_0 >= 2 * mini_gate && task_0 < 2 * mini_gate + mini_swiglu) {
                                swiglu_0 = 1;
                            }
                        }
                        if (shared_tasks > decoded_cluster - comm_clusters && decoded_cluster - comm_clusters >= 2 * shared_gate_tasks && decoded_cluster - comm_clusters < 2 * shared_gate_tasks + shared_swiglu) {
                            swiglu_0 = 1;
                        }
                        int tile_word_14 = 0;
                        int tile_word_15 = 0;
                        int tile_word_16 = 0;
                        int tile_word_17 = 0;
                        int tile_word_18 = 0;
                        int tile_word_19 = 0;
                        int tile_word_20 = 0;
                        int tile_word_21 = 0;
                        int tile_word_22 = 0;
                        int tile_word_23 = 0;
                        int tile_word_24 = 0;
                        if (decoded_cluster < true_clusters) {
                            int x_3 = 0;
                            int y_3 = 0;
                            int expert_3 = 0;
                            int k_start_3 = 0;
                            int k_end_3 = 0;
                            int first_3 = 0;
                            int col_blocks_6 = 0;
                            int iterations_5 = 0;
                            int global_mini_6 = 0;
                            int macro_rows_5 = 0;
                            int macro_k_3 = 0;
                            if (shared_tasks <= decoded_cluster - comm_clusters) {
                                if (task_0 < 2 * mini_gate) {
                                    int gate_task_1 = task_0;
                                    if (task_0 >= mini_gate) {
                                        gate_task_1 = task_0 - mini_gate;
                                    }
                                    int col_blocks_1_1 = (intermediate + 256 - 1) / 256;
                                    int x_1_1 = -1;
                                    int y_1_1 = -1;
                                    int expert_1_1 = -1;
                                    int k_start_1_1 = 0;
                                    int k_end_1_1 = 0;
                                    int first_1_1 = 0;
                                    int first_block_1 = mini_0 * (mini_size / 256);
                                    int end_block_1 = ((first_block_1 + mini_size / 256) < (tokens / 256) ? (first_block_1 + mini_size / 256) : (tokens / 256));
                                    int block_16 = first_block_1;
                                    uint32_t fast_div_q_3 = (gate_col_blocks_div.divisor != 1) ? (__umulhi((uint32_t)((unsigned int)gate_task_1), gate_col_blocks_div.multiplier) >> gate_col_blocks_div.shift_right) : (uint32_t)((unsigned int)gate_task_1);
                                    uint32_t fast_div_r_3 = (uint32_t)((unsigned int)gate_task_1) - fast_div_q_3 * (uint32_t)(gate_col_blocks_div.divisor);
                                    block_16 = first_block_1 + (int)fast_div_q_3;
                                    if (block_16 < end_block_1) {
                                        int index_1 = counts[3 * experts + block_16];
                                        int offset_5 = counts[experts + index_1] / 256;
                                        int first_row_3 = ((first_block_1) > (offset_5) ? (first_block_1) : (offset_5));
                                        int _min_104 = ((end_block_1) < (offset_5 + counts[index_1] / 256) ? (end_block_1) : (offset_5 + counts[index_1] / 256));
                                        int rows_1 = _min_104 - first_row_3;
                                        int supergroup_3 = (gate_task_1 - (first_row_3 - first_block_1) * col_blocks_1_1) / (rows_1 * 8);
                                        int full_cols_3 = col_blocks_1_1 / 8 * 8;
                                        int row_15 = 0;
                                        int col_30 = 0;
                                        if (gate_task_1 - (first_row_3 - first_block_1) * col_blocks_1_1 < rows_1 * full_cols_3) {
                                            row_15 = (gate_task_1 - (first_row_3 - first_block_1) * col_blocks_1_1) % (rows_1 * 8) / 8;
                                            col_30 = supergroup_3 * 8 + (gate_task_1 - (first_row_3 - first_block_1) * col_blocks_1_1) % 8;
                                        } else if (col_blocks_1_1 > full_cols_3) {
                                            row_15 = (gate_task_1 - (first_row_3 - first_block_1) * col_blocks_1_1 - rows_1 * full_cols_3) / (col_blocks_1_1 - full_cols_3);
                                            col_30 = full_cols_3 + (gate_task_1 - (first_row_3 - first_block_1) * col_blocks_1_1 - rows_1 * full_cols_3) % (col_blocks_1_1 - full_cols_3);
                                        }
                                        if ((supergroup_3 & 1) != 0) {
                                            row_15 = rows_1 - row_15 - 1;
                                        }
                                        x_1_1 = first_row_3 + row_15;
                                        y_1_1 = col_30;
                                        expert_1_1 = index_1;
                                    }
                                    int iterations_7_1 = hidden / 128;
                                    int global_mini_8_1 = mini_0;
                                    int macro_rows_9_1 = 0;
                                    int macro_k_10_1 = 0;
                                    x_3 = x_1_1;
                                    y_3 = y_1_1;
                                    expert_3 = expert_1_1;
                                    k_start_3 = k_start_1_1;
                                    k_end_3 = k_end_1_1;
                                    first_3 = first_1_1;
                                    col_blocks_6 = col_blocks_1_1;
                                    iterations_5 = iterations_7_1;
                                    global_mini_6 = global_mini_8_1;
                                    macro_rows_5 = macro_rows_9_1;
                                    macro_k_3 = macro_k_10_1;
                                }
                            }
                            tile_word_14 = x_3;
                            tile_word_15 = y_3;
                            tile_word_16 = expert_3;
                            tile_word_17 = k_start_3;
                            tile_word_18 = k_end_3;
                            tile_word_19 = first_3;
                            tile_word_20 = col_blocks_6;
                            tile_word_21 = iterations_5;
                            tile_word_22 = global_mini_6;
                            tile_word_23 = macro_rows_5;
                            tile_word_24 = macro_k_3;
                        }
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(decode_cells_addr + 0), "r"((unsigned int)decoded_cluster), "r"((unsigned int)swiglu_0), "r"((unsigned int)task_0), "r"((unsigned int)mini_0) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(decode_cells_addr + 16), "r"((unsigned int)tile_word_14), "r"((unsigned int)tile_word_15), "r"((unsigned int)tile_word_16), "r"((unsigned int)tile_word_17) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(decode_cells_addr + 32), "r"((unsigned int)tile_word_18), "r"((unsigned int)tile_word_19), "r"((unsigned int)tile_word_20), "r"((unsigned int)tile_word_21) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(decode_cells_addr + 48), "r"((unsigned int)tile_word_22), "r"((unsigned int)tile_word_23), "r"((unsigned int)tile_word_24), "r"(0) : "memory");
                        mbarrier_arrive(decode_ready_addr);
                    }
                }
            }
            int _parity_decode_ready = (int)((unsigned int)iteration % 2);
            mbarrier_wait(decode_ready_addr, _parity_decode_ready);
            alignas(8) unsigned int q_0[4];
#if defined(_MSC_VER)
            uint64_t _smem_raw_105[2];
            asm volatile("{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }" : "=l"(_smem_raw_105[0]), "=l"(_smem_raw_105[1]) : "r"(decode_cells_addr + 0) : "memory");
#else
            __int128_t _smem_raw_105;
            asm volatile("ld.shared.b128 %0, [%1];" : "=q"(_smem_raw_105) : "r"(decode_cells_addr + 0) : "memory");
#endif
            q_0[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_105)[0];
            q_0[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_105)[1];
            q_0[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_105)[2];
            q_0[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_105)[3];
            alignas(8) unsigned int q_1[4];
#if defined(_MSC_VER)
            uint64_t _smem_raw_106[2];
            asm volatile("{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }" : "=l"(_smem_raw_106[0]), "=l"(_smem_raw_106[1]) : "r"(decode_cells_addr + 16) : "memory");
#else
            __int128_t _smem_raw_106;
            asm volatile("ld.shared.b128 %0, [%1];" : "=q"(_smem_raw_106) : "r"(decode_cells_addr + 16) : "memory");
#endif
            q_1[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_106)[0];
            q_1[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_106)[1];
            q_1[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_106)[2];
            q_1[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_106)[3];
            alignas(8) unsigned int q_2[4];
#if defined(_MSC_VER)
            uint64_t _smem_raw_107[2];
            asm volatile("{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }" : "=l"(_smem_raw_107[0]), "=l"(_smem_raw_107[1]) : "r"(decode_cells_addr + 32) : "memory");
#else
            __int128_t _smem_raw_107;
            asm volatile("ld.shared.b128 %0, [%1];" : "=q"(_smem_raw_107) : "r"(decode_cells_addr + 32) : "memory");
#endif
            q_2[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_107)[0];
            q_2[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_107)[1];
            q_2[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_107)[2];
            q_2[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_107)[3];
            alignas(8) unsigned int q_3[4];
#if defined(_MSC_VER)
            uint64_t _smem_raw_108[2];
            asm volatile("{ .reg .b128 b; ld.shared.b128 b, [%2]; mov.b128 {%0, %1}, b; }" : "=l"(_smem_raw_108[0]), "=l"(_smem_raw_108[1]) : "r"(decode_cells_addr + 48) : "memory");
#else
            __int128_t _smem_raw_108;
            asm volatile("ld.shared.b128 %0, [%1];" : "=q"(_smem_raw_108) : "r"(decode_cells_addr + 48) : "memory");
#endif
            q_3[0] = reinterpret_cast<const uint32_t*>(&_smem_raw_108)[0];
            q_3[1] = reinterpret_cast<const uint32_t*>(&_smem_raw_108)[1];
            q_3[2] = reinterpret_cast<const uint32_t*>(&_smem_raw_108)[2];
            q_3[3] = reinterpret_cast<const uint32_t*>(&_smem_raw_108)[3];
            cluster = (int)q_0[0];
            int tile_word_25 = (int)q_0[1];
            int tile_word_26 = (int)q_0[2];
            int tile_word_27 = (int)q_0[3];
            __syncwarp();
            if (elect_sync()) {
                asm volatile(
                    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                    :: "r"((schedule_finished_addr) & 0xFEFFFFFF) : "memory");
            }
            if (tile_word_2 != 0 && cluster >= 0 && tile_word_25 == 0) {
                asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
                asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            }
            tile_word_0 = tile_word_27;
            tile_word_1 = tile_word_26;
            tile_word_2 = tile_word_25;
            tile_word_3 = (int)q_1[0];
            tile_word_4 = (int)q_1[1];
            tile_word_5 = (int)q_1[2];
            tile_word_6 = (int)q_1[3];
            tile_word_7 = (int)q_2[0];
            tile_word_8 = (int)q_2[1];
            tile_word_9 = (int)q_2[2];
            tile_word_10 = (int)q_2[3];
            tile_word_11 = (int)q_3[0];
            tile_word_12 = (int)q_3[1];
            tile_word_13 = (int)q_3[2];
            iteration += 1;
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (cluster >= 0 && cta_rank_0 == 0 && tid == 32 * 5) {
            int drain_iteration = 0;
            while (1) {
                asm volatile(
                    "clusterlaunchcontrol.try_cancel.async.shared::cta"
                        ".mbarrier::complete_tx::bytes.b128"
                        " [%0], [%1];"
                    :: "r"(flat_view_addr_0 + 0 * 16 + 0 * 16), "r"(drain_arrived_addr + 0 * 8)
                    : "memory");
                mbarrier_arrive_expect_tx(drain_arrived_addr, 16);
                int _parity_drain_arrived = (int)((unsigned int)drain_iteration % 2);
                mbarrier_wait(drain_arrived_addr, _parity_drain_arrived);
                uint32_t clc_valid = 0;
                uint32_t _cx;
                uint32_t _cy;
                uint32_t _cz;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                    "}\n"
                    : "=r"(_cx), "=r"(_cy), "=r"(_cz), "=r"(clc_valid)
                    : "r"(flat_view_addr_0 + 0 * 16 + 0 * 16)
                    : "memory");
                if (clc_valid == 0) {
                    break;
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                drain_iteration += 1;
            }
        }
    }

    // ---- Role: warp_role_0 ----
    if (warp == 0) {
        // idle — no tasks assigned
    }
    // ---- Role: warp_role_1 ----
    if (warp == 1) {
        // idle — no tasks assigned
    }
    // ---- Role: warp_role_2 ----
    if (warp == 2) {
        // idle — no tasks assigned
    }
    // ---- Role: warp_role_3 ----
    if (warp == 3) {
        // idle — no tasks assigned
    }
    // ---- Role: warp_role_4 ----
    if (warp == 4) {
        // idle — no tasks assigned
    }
    // ---- Role: warp_role_5 ----
    if (warp == 5) {
        // idle — no tasks assigned
    }
    // ---- Role: warp_role_6 ----
    if (warp == 6) {
        // idle — no tasks assigned
    }
    // ---- Role: warp_role_7 ----
    if (warp == 7) {
        // idle — no tasks assigned
    }

    // Cleanup
    asm volatile("barrier.cluster.arrive.release.aligned;");
    asm volatile("barrier.cluster.wait.acquire.aligned;");

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"

