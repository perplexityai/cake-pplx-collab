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

#define LAUNCH_MIN_BLOCKS 3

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






__device__ __forceinline__ void tcgen05_commit_leader(
    int mbar_addr, uint32_t leader) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "setp.ne.b32 leader, %1, 0;\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(leader) : "memory");
}

extern "C" {

__global__ __launch_bounds__(128, LAUNCH_MIN_BLOCKS) void
kernel_cake_gdn_train_3328e66d97379afad2ce(__nv_bfloat16* __restrict__ A, __nv_bfloat16* __restrict__ v, float* __restrict__ beta, __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ h, float* __restrict__ vn32, int* __restrict__ chunk_start, int* __restrict__ chunk_len, int num_v_heads, int v_row_heads, int round_u)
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

    const int mbar_base = smem + 73984;
    #define m1_addr (mbar_base + 0)
    #define m2_addr (mbar_base + 8)
    #define l1_addr (mbar_base + 16)
    #define l2_addr (mbar_base + 24)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    __nv_bfloat16* s_h = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    const int s_h_addr = smem + 0;
    __nv_bfloat16* s_w = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
    const int s_w_addr = smem + 32768;
    __nv_bfloat16* s_v = reinterpret_cast<__nv_bfloat16*>(smem_raw + 49152);
    const int s_v_addr = smem + 49152;
    __nv_bfloat16* s_vT = reinterpret_cast<__nv_bfloat16*>(smem_raw + 49152);
    const int s_vT_addr = smem + 49152;
    __nv_bfloat16* s_a = reinterpret_cast<__nv_bfloat16*>(smem_raw + 65536);
    const int s_a_addr = smem + 65536;
    float* s_b = reinterpret_cast<float*>(smem_raw + 73728);
    const int s_b_addr = smem + 73728;

    // Mbarrier init (4 barriers at smem_raw[73984..74016))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // m1: 1 barriers, init_count=1
            mbarrier_init(smem + 73984, 1);
            // m2: 1 barriers, init_count=1
            mbarrier_init(smem + 73992, 1);
            // l1: 1 barriers, init_count=128
            mbarrier_init(smem + 74000, 128);
            // l2: 1 barriers, init_count=128
            mbarrier_init(smem + 74008, 128);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (64 columns, 64 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 74016);
    if (warp == 0) {
        int _tmem_hold = smem + 74016;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(64) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tm_vn = taddr;

    // === Task calls (declaration order) ===
    int tid_1 = tid;
    int warp_1 = warp;
    int chunk = blockIdx.x;
    int hv = blockIdx.y;
    int tok0 = chunk_start[chunk];
    int n_valid = chunk_len[chunk];
    long long h_base = ((long long)chunk * (long long)num_v_heads + (long long)hv) * 16384ll;
    int r0 = tid / 16;
    int c0 = tid % 16 * 8;
    long long src0 = h_base + (long long)(r0 * 128 + c0);
    unsigned int dst0 = s_h_addr + (unsigned int)(c0 / 64 * 16384 + (r0 * 128 + c0 % 64 * 2 ^ (r0 * 128 + c0 % 64 * 2 >> 7 & 7) << 4));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 0), "l"(h + (src0 + 0ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 1024), "l"(h + (src0 + 1024ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 2048), "l"(h + (src0 + 2048ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 3072), "l"(h + (src0 + 3072ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 4096), "l"(h + (src0 + 4096ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 5120), "l"(h + (src0 + 5120ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 6144), "l"(h + (src0 + 6144ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 7168), "l"(h + (src0 + 7168ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 8192), "l"(h + (src0 + 8192ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 9216), "l"(h + (src0 + 9216ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 10240), "l"(h + (src0 + 10240ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 11264), "l"(h + (src0 + 11264ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 12288), "l"(h + (src0 + 12288ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 13312), "l"(h + (src0 + 13312ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 14336), "l"(h + (src0 + 14336ll)));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
        :: "r"(dst0 + 15360), "l"(h + (src0 + 15360ll)));
    int r0_0 = tid / 16;
    int c0_0 = tid % 16 * 8;
    long long row_stride = (long long)num_v_heads * 128ll;
    long long src_row = (long long)(tok0 + r0_0) * row_stride + (long long)hv * 128ll + (long long)c0_0;
    unsigned int dst0_0 = s_w_addr + (unsigned int)(c0_0 / 64 * 8192 + (r0_0 * 128 + c0_0 % 64 * 2 ^ (r0_0 * 128 + c0_0 % 64 * 2 >> 7 & 7) << 4));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_0 + 0), "l"(w + src_row), "r"((n_valid > r0_0) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_0 + 1024), "l"(w + (src_row + 8ll * row_stride)), "r"((n_valid > r0_0 + 8) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_0 + 2048), "l"(w + (src_row + 16ll * row_stride)), "r"((n_valid > r0_0 + 16) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_0 + 3072), "l"(w + (src_row + 24ll * row_stride)), "r"((n_valid > r0_0 + 24) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_0 + 4096), "l"(w + (src_row + 32ll * row_stride)), "r"((n_valid > r0_0 + 32) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_0 + 5120), "l"(w + (src_row + 40ll * row_stride)), "r"((n_valid > r0_0 + 40) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_0 + 6144), "l"(w + (src_row + 48ll * row_stride)), "r"((n_valid > r0_0 + 48) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_0 + 7168), "l"(w + (src_row + 56ll * row_stride)), "r"((n_valid > r0_0 + 56) ? 16 : 0));
    int r0_1 = tid / 16;
    int c0_1 = tid % 16 * 8;
    long long row_stride_0 = (long long)v_row_heads * 128ll;
    long long src_row_0 = (long long)(tok0 + r0_1) * row_stride_0 + (long long)hv * 128ll + (long long)c0_1;
    unsigned int dst0_1 = s_v_addr + (unsigned int)(c0_1 / 64 * 8192 + (r0_1 * 128 + c0_1 % 64 * 2 ^ (r0_1 * 128 + c0_1 % 64 * 2 >> 7 & 7) << 4));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_1 + 0), "l"(v + src_row_0), "r"((n_valid > r0_1) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_1 + 1024), "l"(v + (src_row_0 + 8ll * row_stride_0)), "r"((n_valid > r0_1 + 8) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_1 + 2048), "l"(v + (src_row_0 + 16ll * row_stride_0)), "r"((n_valid > r0_1 + 16) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_1 + 3072), "l"(v + (src_row_0 + 24ll * row_stride_0)), "r"((n_valid > r0_1 + 24) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_1 + 4096), "l"(v + (src_row_0 + 32ll * row_stride_0)), "r"((n_valid > r0_1 + 32) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_1 + 5120), "l"(v + (src_row_0 + 40ll * row_stride_0)), "r"((n_valid > r0_1 + 40) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_1 + 6144), "l"(v + (src_row_0 + 48ll * row_stride_0)), "r"((n_valid > r0_1 + 48) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_1 + 7168), "l"(v + (src_row_0 + 56ll * row_stride_0)), "r"((n_valid > r0_1 + 56) ? 16 : 0));
    int r0_2 = tid / 8;
    int c0_2 = tid % 8 * 8;
    long long row_stride_1 = (long long)num_v_heads * 64ll;
    long long src_row_1 = (long long)(tok0 + r0_2) * row_stride_1 + (long long)hv * 64ll + (long long)c0_2;
    unsigned int dst0_2 = s_a_addr + (unsigned int)(c0_2 / 64 * 8192 + (r0_2 * 128 + c0_2 % 64 * 2 ^ (r0_2 * 128 + c0_2 % 64 * 2 >> 7 & 7) << 4));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_2 + 0), "l"(A + src_row_1), "r"((n_valid > r0_2) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_2 + 2048), "l"(A + (src_row_1 + 16ll * row_stride_1)), "r"((n_valid > r0_2 + 16) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_2 + 4096), "l"(A + (src_row_1 + 32ll * row_stride_1)), "r"((n_valid > r0_2 + 32) ? 16 : 0));
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(dst0_2 + 6144), "l"(A + (src_row_1 + 48ll * row_stride_1)), "r"((n_valid > r0_2 + 48) ? 16 : 0));
    asm volatile("cp.async.commit_group;");
    if (tid_1 < 64) {
        float beta_val = 0.0f;
        if (tid_1 < n_valid) {
            beta_val = beta[(long long)(tok0 + tid_1) * (long long)num_v_heads + (long long)hv];
        }
        s_b[tid_1] = beta_val;
    }
    alignas(8) unsigned int words[4];
    alignas(8) float vals8[8];
    alignas(8) unsigned int pk4[4];
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    int s_row0 = tid / 16;
    int s_col = tid % 16 * 8;
    int base = s_col / 64 * 8192 + s_row0 * 128 + (s_col % 64 * 2 ^ s_row0 << 4);
    int o_k_0 = base;
    float b_k_0 = s_b[s_row0];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
        : "r"(s_v_addr + (unsigned int)o_k_0));
    vals8[0] = __uint_as_float(words[0] << 16) * b_k_0;
    vals8[1] = __uint_as_float(words[0] & 4294901760u) * b_k_0;
    vals8[2] = __uint_as_float(words[1] << 16) * b_k_0;
    vals8[3] = __uint_as_float(words[1] & 4294901760u) * b_k_0;
    vals8[4] = __uint_as_float(words[2] << 16) * b_k_0;
    vals8[5] = __uint_as_float(words[2] & 4294901760u) * b_k_0;
    vals8[6] = __uint_as_float(words[3] << 16) * b_k_0;
    vals8[7] = __uint_as_float(words[3] & 4294901760u) * b_k_0;
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals8[_lp*2 + 0], vals8[_lp*2+1 + 0]));
        pk4[_lp] = *(uint32_t*)&_bf2;
    }
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(s_v_addr + (unsigned int)o_k_0), "r"(pk4[0]), "r"(pk4[1]), "r"(pk4[2]), "r"(pk4[3]));
    int o_k_1 = base + 1024;
    float b_k_1 = s_b[s_row0 + 8];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
        : "r"(s_v_addr + (unsigned int)o_k_1));
    vals8[0] = __uint_as_float(words[0] << 16) * b_k_1;
    vals8[1] = __uint_as_float(words[0] & 4294901760u) * b_k_1;
    vals8[2] = __uint_as_float(words[1] << 16) * b_k_1;
    vals8[3] = __uint_as_float(words[1] & 4294901760u) * b_k_1;
    vals8[4] = __uint_as_float(words[2] << 16) * b_k_1;
    vals8[5] = __uint_as_float(words[2] & 4294901760u) * b_k_1;
    vals8[6] = __uint_as_float(words[3] << 16) * b_k_1;
    vals8[7] = __uint_as_float(words[3] & 4294901760u) * b_k_1;
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals8[_lp*2 + 0], vals8[_lp*2+1 + 0]));
        pk4[_lp] = *(uint32_t*)&_bf2;
    }
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(s_v_addr + (unsigned int)o_k_1), "r"(pk4[0]), "r"(pk4[1]), "r"(pk4[2]), "r"(pk4[3]));
    int o_k_2 = base + 2048;
    float b_k_2 = s_b[s_row0 + 16];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
        : "r"(s_v_addr + (unsigned int)o_k_2));
    vals8[0] = __uint_as_float(words[0] << 16) * b_k_2;
    vals8[1] = __uint_as_float(words[0] & 4294901760u) * b_k_2;
    vals8[2] = __uint_as_float(words[1] << 16) * b_k_2;
    vals8[3] = __uint_as_float(words[1] & 4294901760u) * b_k_2;
    vals8[4] = __uint_as_float(words[2] << 16) * b_k_2;
    vals8[5] = __uint_as_float(words[2] & 4294901760u) * b_k_2;
    vals8[6] = __uint_as_float(words[3] << 16) * b_k_2;
    vals8[7] = __uint_as_float(words[3] & 4294901760u) * b_k_2;
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals8[_lp*2 + 0], vals8[_lp*2+1 + 0]));
        pk4[_lp] = *(uint32_t*)&_bf2;
    }
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(s_v_addr + (unsigned int)o_k_2), "r"(pk4[0]), "r"(pk4[1]), "r"(pk4[2]), "r"(pk4[3]));
    int o_k_3 = base + 3072;
    float b_k_3 = s_b[s_row0 + 24];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
        : "r"(s_v_addr + (unsigned int)o_k_3));
    vals8[0] = __uint_as_float(words[0] << 16) * b_k_3;
    vals8[1] = __uint_as_float(words[0] & 4294901760u) * b_k_3;
    vals8[2] = __uint_as_float(words[1] << 16) * b_k_3;
    vals8[3] = __uint_as_float(words[1] & 4294901760u) * b_k_3;
    vals8[4] = __uint_as_float(words[2] << 16) * b_k_3;
    vals8[5] = __uint_as_float(words[2] & 4294901760u) * b_k_3;
    vals8[6] = __uint_as_float(words[3] << 16) * b_k_3;
    vals8[7] = __uint_as_float(words[3] & 4294901760u) * b_k_3;
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals8[_lp*2 + 0], vals8[_lp*2+1 + 0]));
        pk4[_lp] = *(uint32_t*)&_bf2;
    }
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(s_v_addr + (unsigned int)o_k_3), "r"(pk4[0]), "r"(pk4[1]), "r"(pk4[2]), "r"(pk4[3]));
    int o_k_4 = base + 4096;
    float b_k_4 = s_b[s_row0 + 32];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
        : "r"(s_v_addr + (unsigned int)o_k_4));
    vals8[0] = __uint_as_float(words[0] << 16) * b_k_4;
    vals8[1] = __uint_as_float(words[0] & 4294901760u) * b_k_4;
    vals8[2] = __uint_as_float(words[1] << 16) * b_k_4;
    vals8[3] = __uint_as_float(words[1] & 4294901760u) * b_k_4;
    vals8[4] = __uint_as_float(words[2] << 16) * b_k_4;
    vals8[5] = __uint_as_float(words[2] & 4294901760u) * b_k_4;
    vals8[6] = __uint_as_float(words[3] << 16) * b_k_4;
    vals8[7] = __uint_as_float(words[3] & 4294901760u) * b_k_4;
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals8[_lp*2 + 0], vals8[_lp*2+1 + 0]));
        pk4[_lp] = *(uint32_t*)&_bf2;
    }
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(s_v_addr + (unsigned int)o_k_4), "r"(pk4[0]), "r"(pk4[1]), "r"(pk4[2]), "r"(pk4[3]));
    int o_k_5 = base + 5120;
    float b_k_5 = s_b[s_row0 + 40];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
        : "r"(s_v_addr + (unsigned int)o_k_5));
    vals8[0] = __uint_as_float(words[0] << 16) * b_k_5;
    vals8[1] = __uint_as_float(words[0] & 4294901760u) * b_k_5;
    vals8[2] = __uint_as_float(words[1] << 16) * b_k_5;
    vals8[3] = __uint_as_float(words[1] & 4294901760u) * b_k_5;
    vals8[4] = __uint_as_float(words[2] << 16) * b_k_5;
    vals8[5] = __uint_as_float(words[2] & 4294901760u) * b_k_5;
    vals8[6] = __uint_as_float(words[3] << 16) * b_k_5;
    vals8[7] = __uint_as_float(words[3] & 4294901760u) * b_k_5;
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals8[_lp*2 + 0], vals8[_lp*2+1 + 0]));
        pk4[_lp] = *(uint32_t*)&_bf2;
    }
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(s_v_addr + (unsigned int)o_k_5), "r"(pk4[0]), "r"(pk4[1]), "r"(pk4[2]), "r"(pk4[3]));
    int o_k_6 = base + 6144;
    float b_k_6 = s_b[s_row0 + 48];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
        : "r"(s_v_addr + (unsigned int)o_k_6));
    vals8[0] = __uint_as_float(words[0] << 16) * b_k_6;
    vals8[1] = __uint_as_float(words[0] & 4294901760u) * b_k_6;
    vals8[2] = __uint_as_float(words[1] << 16) * b_k_6;
    vals8[3] = __uint_as_float(words[1] & 4294901760u) * b_k_6;
    vals8[4] = __uint_as_float(words[2] << 16) * b_k_6;
    vals8[5] = __uint_as_float(words[2] & 4294901760u) * b_k_6;
    vals8[6] = __uint_as_float(words[3] << 16) * b_k_6;
    vals8[7] = __uint_as_float(words[3] & 4294901760u) * b_k_6;
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals8[_lp*2 + 0], vals8[_lp*2+1 + 0]));
        pk4[_lp] = *(uint32_t*)&_bf2;
    }
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(s_v_addr + (unsigned int)o_k_6), "r"(pk4[0]), "r"(pk4[1]), "r"(pk4[2]), "r"(pk4[3]));
    int o_k_7 = base + 7168;
    float b_k_7 = s_b[s_row0 + 56];
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
        : "r"(s_v_addr + (unsigned int)o_k_7));
    vals8[0] = __uint_as_float(words[0] << 16) * b_k_7;
    vals8[1] = __uint_as_float(words[0] & 4294901760u) * b_k_7;
    vals8[2] = __uint_as_float(words[1] << 16) * b_k_7;
    vals8[3] = __uint_as_float(words[1] & 4294901760u) * b_k_7;
    vals8[4] = __uint_as_float(words[2] << 16) * b_k_7;
    vals8[5] = __uint_as_float(words[2] & 4294901760u) * b_k_7;
    vals8[6] = __uint_as_float(words[3] << 16) * b_k_7;
    vals8[7] = __uint_as_float(words[3] & 4294901760u) * b_k_7;
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals8[_lp*2 + 0], vals8[_lp*2+1 + 0]));
        pk4[_lp] = *(uint32_t*)&_bf2;
    }
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(s_v_addr + (unsigned int)o_k_7), "r"(pk4[0]), "r"(pk4[1]), "r"(pk4[2]), "r"(pk4[3]));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    unsigned long long _mbarrier_arrival_token_0;
    asm volatile(
        "mbarrier.arrive.release.cta.b64 %0, [%1], %2;"
        : "=l"(_mbarrier_arrival_token_0)
        : "l"(smem_raw + ((l1_addr) - smem)), "r"((uint32_t)(1)) : "memory");
    __syncthreads();
    unsigned int _phase_l1_0 = 0;
    mbarrier_wait(l1_addr, _phase_l1_0);
    _phase_l1_0 ^= 1;
    int row_off = warp_1 * 32 << 16;
    unsigned int _phase_m1_0 = 0;
    unsigned int _phase_l2_0 = 0;
    if (round_u != 0) {
        if (warp_1 == 0) {
            uint32_t _elected_1 = elect_sync();
            asm volatile("{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %0, 0;\n\t@leader tcgen05.fence::after_thread_sync;\n\t}\n" :: "r"(_elected_1));
#if __CUDA_ARCH__ == 1070
            int _smem_desc_lo_2 = (((s_vT_addr) >> 4) & 0x7FFF) | 0x2000000;
            int _smem_desc_lo_3 = ((s_a_addr) >> 4) & 0x7FFF;
#else
            int _smem_desc_lo_2 = (((s_vT_addr) >> 4) & 0x3FFF) | 0x2000000;
            int _smem_desc_lo_3 = ((s_a_addr) >> 4) & 0x3FFF;
#endif
            asm volatile(
            "{\n\t"
            ".reg .pred leader, p0, p1;\n\t"
            ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
            ".reg .b64 da, db;\n\t"
            "setp.ne.b32 leader, %4, 0;\n\t"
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
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 128;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 128;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 128;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(_smem_desc_lo_2), "r"(_smem_desc_lo_3), "r"(tm_vn), "r"(0), "r"(_elected_1) : "memory");
            tcgen05_commit_leader(m1_addr, _elected_1);
        }
        mbarrier_wait(m1_addr, _phase_m1_0);
        _phase_m1_0 ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;");
        alignas(8) float uv[64];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
            : "=f"(uv[0]), "=f"(uv[1]), "=f"(uv[2]), "=f"(uv[3]), "=f"(uv[4]), "=f"(uv[5]), "=f"(uv[6]), "=f"(uv[7]), "=f"(uv[8]), "=f"(uv[9]), "=f"(uv[10]), "=f"(uv[11]), "=f"(uv[12]), "=f"(uv[13]), "=f"(uv[14]), "=f"(uv[15]), "=f"(uv[16]), "=f"(uv[17]), "=f"(uv[18]), "=f"(uv[19]), "=f"(uv[20]), "=f"(uv[21]), "=f"(uv[22]), "=f"(uv[23]), "=f"(uv[24]), "=f"(uv[25]), "=f"(uv[26]), "=f"(uv[27]), "=f"(uv[28]), "=f"(uv[29]), "=f"(uv[30]), "=f"(uv[31])
            : "r"(tm_vn + row_off));
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
            : "=f"(uv[32]), "=f"(uv[33]), "=f"(uv[34]), "=f"(uv[35]), "=f"(uv[36]), "=f"(uv[37]), "=f"(uv[38]), "=f"(uv[39]), "=f"(uv[40]), "=f"(uv[41]), "=f"(uv[42]), "=f"(uv[43]), "=f"(uv[44]), "=f"(uv[45]), "=f"(uv[46]), "=f"(uv[47]), "=f"(uv[48]), "=f"(uv[49]), "=f"(uv[50]), "=f"(uv[51]), "=f"(uv[52]), "=f"(uv[53]), "=f"(uv[54]), "=f"(uv[55]), "=f"(uv[56]), "=f"(uv[57]), "=f"(uv[58]), "=f"(uv[59]), "=f"(uv[60]), "=f"(uv[61]), "=f"(uv[62]), "=f"(uv[63])
            : "r"(tm_vn + row_off + 32));
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        alignas(8) unsigned int up[32];
        #pragma unroll
        for (int _lp = 0; _lp < 32; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
            up[_lp] = *(uint32_t*)&_bf2;
        }
        uv[0] = __uint_as_float(up[0] << 16);
        uv[1] = __uint_as_float(up[0] & 4294901760u);
        uv[2] = __uint_as_float(up[1] << 16);
        uv[3] = __uint_as_float(up[1] & 4294901760u);
        uv[4] = __uint_as_float(up[2] << 16);
        uv[5] = __uint_as_float(up[2] & 4294901760u);
        uv[6] = __uint_as_float(up[3] << 16);
        uv[7] = __uint_as_float(up[3] & 4294901760u);
        uv[8] = __uint_as_float(up[4] << 16);
        uv[9] = __uint_as_float(up[4] & 4294901760u);
        uv[10] = __uint_as_float(up[5] << 16);
        uv[11] = __uint_as_float(up[5] & 4294901760u);
        uv[12] = __uint_as_float(up[6] << 16);
        uv[13] = __uint_as_float(up[6] & 4294901760u);
        uv[14] = __uint_as_float(up[7] << 16);
        uv[15] = __uint_as_float(up[7] & 4294901760u);
        uv[16] = __uint_as_float(up[8] << 16);
        uv[17] = __uint_as_float(up[8] & 4294901760u);
        uv[18] = __uint_as_float(up[9] << 16);
        uv[19] = __uint_as_float(up[9] & 4294901760u);
        uv[20] = __uint_as_float(up[10] << 16);
        uv[21] = __uint_as_float(up[10] & 4294901760u);
        uv[22] = __uint_as_float(up[11] << 16);
        uv[23] = __uint_as_float(up[11] & 4294901760u);
        uv[24] = __uint_as_float(up[12] << 16);
        uv[25] = __uint_as_float(up[12] & 4294901760u);
        uv[26] = __uint_as_float(up[13] << 16);
        uv[27] = __uint_as_float(up[13] & 4294901760u);
        uv[28] = __uint_as_float(up[14] << 16);
        uv[29] = __uint_as_float(up[14] & 4294901760u);
        uv[30] = __uint_as_float(up[15] << 16);
        uv[31] = __uint_as_float(up[15] & 4294901760u);
        uv[32] = __uint_as_float(up[16] << 16);
        uv[33] = __uint_as_float(up[16] & 4294901760u);
        uv[34] = __uint_as_float(up[17] << 16);
        uv[35] = __uint_as_float(up[17] & 4294901760u);
        uv[36] = __uint_as_float(up[18] << 16);
        uv[37] = __uint_as_float(up[18] & 4294901760u);
        uv[38] = __uint_as_float(up[19] << 16);
        uv[39] = __uint_as_float(up[19] & 4294901760u);
        uv[40] = __uint_as_float(up[20] << 16);
        uv[41] = __uint_as_float(up[20] & 4294901760u);
        uv[42] = __uint_as_float(up[21] << 16);
        uv[43] = __uint_as_float(up[21] & 4294901760u);
        uv[44] = __uint_as_float(up[22] << 16);
        uv[45] = __uint_as_float(up[22] & 4294901760u);
        uv[46] = __uint_as_float(up[23] << 16);
        uv[47] = __uint_as_float(up[23] & 4294901760u);
        uv[48] = __uint_as_float(up[24] << 16);
        uv[49] = __uint_as_float(up[24] & 4294901760u);
        uv[50] = __uint_as_float(up[25] << 16);
        uv[51] = __uint_as_float(up[25] & 4294901760u);
        uv[52] = __uint_as_float(up[26] << 16);
        uv[53] = __uint_as_float(up[26] & 4294901760u);
        uv[54] = __uint_as_float(up[27] << 16);
        uv[55] = __uint_as_float(up[27] & 4294901760u);
        uv[56] = __uint_as_float(up[28] << 16);
        uv[57] = __uint_as_float(up[28] & 4294901760u);
        uv[58] = __uint_as_float(up[29] << 16);
        uv[59] = __uint_as_float(up[29] & 4294901760u);
        uv[60] = __uint_as_float(up[30] << 16);
        uv[61] = __uint_as_float(up[30] & 4294901760u);
        uv[62] = __uint_as_float(up[31] << 16);
        uv[63] = __uint_as_float(up[31] & 4294901760u);
        asm volatile(
            "tcgen05.st.sync.aligned.32x32b.x64.b32"
            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};"
            :: "r"(tm_vn + row_off), "f"(uv[0]), "f"(uv[1]), "f"(uv[2]), "f"(uv[3]), "f"(uv[4]), "f"(uv[5]), "f"(uv[6]), "f"(uv[7]), "f"(uv[8]), "f"(uv[9]), "f"(uv[10]), "f"(uv[11]), "f"(uv[12]), "f"(uv[13]), "f"(uv[14]), "f"(uv[15]), "f"(uv[16]), "f"(uv[17]), "f"(uv[18]), "f"(uv[19]), "f"(uv[20]), "f"(uv[21]), "f"(uv[22]), "f"(uv[23]), "f"(uv[24]), "f"(uv[25]), "f"(uv[26]), "f"(uv[27]), "f"(uv[28]), "f"(uv[29]), "f"(uv[30]), "f"(uv[31]), "f"(uv[32]), "f"(uv[33]), "f"(uv[34]), "f"(uv[35]), "f"(uv[36]), "f"(uv[37]), "f"(uv[38]), "f"(uv[39]), "f"(uv[40]), "f"(uv[41]), "f"(uv[42]), "f"(uv[43]), "f"(uv[44]), "f"(uv[45]), "f"(uv[46]), "f"(uv[47]), "f"(uv[48]), "f"(uv[49]), "f"(uv[50]), "f"(uv[51]), "f"(uv[52]), "f"(uv[53]), "f"(uv[54]), "f"(uv[55]), "f"(uv[56]), "f"(uv[57]), "f"(uv[58]), "f"(uv[59]), "f"(uv[60]), "f"(uv[61]), "f"(uv[62]), "f"(uv[63]));
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;");
        mbarrier_arrive(l2_addr);
        __syncthreads();
        mbarrier_wait(l2_addr, _phase_l2_0);
        _phase_l2_0 ^= 1;
        if (warp_1 == 0) {
            uint32_t _elected_4 = elect_sync();
            asm volatile("{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %0, 0;\n\t@leader tcgen05.fence::after_thread_sync;\n\t}\n" :: "r"(_elected_4));
#if __CUDA_ARCH__ == 1070
            int _smem_desc_lo_5 = ((s_h_addr) >> 4) & 0x7FFF;
            int _smem_desc_lo_6 = ((s_w_addr) >> 4) & 0x7FFF;
#else
            int _smem_desc_lo_5 = ((s_h_addr) >> 4) & 0x3FFF;
            int _smem_desc_lo_6 = ((s_w_addr) >> 4) & 0x3FFF;
#endif
            asm volatile(
            "{\n\t"
            ".reg .pred leader, p0, p1;\n\t"
            ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
            ".reg .b64 da, db;\n\t"
            "setp.ne.b32 leader, %5, 0;\n\t"
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 adhi, 0x40004040;\n\t"
            "mov.b32 bdhi, 0x40004040;\n\t"
            "mov.b32 id, %4;\n\t"
            "mov.b32 alo, %0;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 1018;\n\t"
            "add.u32 blo, blo, 506;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(_smem_desc_lo_5), "r"(_smem_desc_lo_6), "r"(tm_vn), "r"(1), "r"((((uint32_t)(135267472)) | ((uint32_t)(0) << 13) | ((uint32_t)(1) << 14))), "r"(_elected_4) : "memory");
            tcgen05_commit_leader(m2_addr, _elected_4);
        }
    } else if (warp_1 == 0) {
        uint32_t _elected_7 = elect_sync();
        asm volatile("{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %0, 0;\n\t@leader tcgen05.fence::after_thread_sync;\n\t}\n" :: "r"(_elected_7));
#if __CUDA_ARCH__ == 1070
        int _smem_desc_lo_8 = (((s_vT_addr) >> 4) & 0x7FFF) | 0x2000000;
        int _smem_desc_lo_9 = ((s_a_addr) >> 4) & 0x7FFF;
#else
        int _smem_desc_lo_8 = (((s_vT_addr) >> 4) & 0x3FFF) | 0x2000000;
        int _smem_desc_lo_9 = ((s_a_addr) >> 4) & 0x3FFF;
#endif
        asm volatile(
            "{\n\t"
            ".reg .pred leader, p0, p1;\n\t"
            ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
            ".reg .b64 da, db;\n\t"
            "setp.ne.b32 leader, %4, 0;\n\t"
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
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 128;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 128;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 128;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(_smem_desc_lo_8), "r"(_smem_desc_lo_9), "r"(tm_vn), "r"(0), "r"(_elected_7) : "memory");
#if __CUDA_ARCH__ == 1070
        int _smem_desc_lo_10 = ((s_h_addr) >> 4) & 0x7FFF;
        int _smem_desc_lo_11 = ((s_w_addr) >> 4) & 0x7FFF;
#else
        int _smem_desc_lo_10 = ((s_h_addr) >> 4) & 0x3FFF;
        int _smem_desc_lo_11 = ((s_w_addr) >> 4) & 0x3FFF;
#endif
        asm volatile(
            "{\n\t"
            ".reg .pred leader, p0, p1;\n\t"
            ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
            ".reg .b64 da, db;\n\t"
            "setp.ne.b32 leader, %5, 0;\n\t"
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 adhi, 0x40004040;\n\t"
            "mov.b32 bdhi, 0x40004040;\n\t"
            "mov.b32 id, %4;\n\t"
            "mov.b32 alo, %0;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 1018;\n\t"
            "add.u32 blo, blo, 506;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(_smem_desc_lo_10), "r"(_smem_desc_lo_11), "r"(tm_vn), "r"(1), "r"((((uint32_t)(135267472)) | ((uint32_t)(0) << 13) | ((uint32_t)(1) << 14))), "r"(_elected_7) : "memory");
        tcgen05_commit_leader(m2_addr, _elected_7);
    }
    unsigned int _phase_m2_0 = 0;
    mbarrier_wait(m2_addr, _phase_m2_0);
    _phase_m2_0 ^= 1;
    asm volatile("tcgen05.fence::after_thread_sync;");
    int vrow = warp_1 * 32 + lane;
    long long out_base = ((long long)tok0 * (long long)num_v_heads + (long long)hv) * 128ll + (long long)vrow;
    long long tok_step = (long long)num_v_heads * 128ll;
    alignas(8) float vv[64];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=f"(vv[0]), "=f"(vv[1]), "=f"(vv[2]), "=f"(vv[3]), "=f"(vv[4]), "=f"(vv[5]), "=f"(vv[6]), "=f"(vv[7]), "=f"(vv[8]), "=f"(vv[9]), "=f"(vv[10]), "=f"(vv[11]), "=f"(vv[12]), "=f"(vv[13]), "=f"(vv[14]), "=f"(vv[15]), "=f"(vv[16]), "=f"(vv[17]), "=f"(vv[18]), "=f"(vv[19]), "=f"(vv[20]), "=f"(vv[21]), "=f"(vv[22]), "=f"(vv[23]), "=f"(vv[24]), "=f"(vv[25]), "=f"(vv[26]), "=f"(vv[27]), "=f"(vv[28]), "=f"(vv[29]), "=f"(vv[30]), "=f"(vv[31])
        : "r"(tm_vn + row_off));
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=f"(vv[32]), "=f"(vv[33]), "=f"(vv[34]), "=f"(vv[35]), "=f"(vv[36]), "=f"(vv[37]), "=f"(vv[38]), "=f"(vv[39]), "=f"(vv[40]), "=f"(vv[41]), "=f"(vv[42]), "=f"(vv[43]), "=f"(vv[44]), "=f"(vv[45]), "=f"(vv[46]), "=f"(vv[47]), "=f"(vv[48]), "=f"(vv[49]), "=f"(vv[50]), "=f"(vv[51]), "=f"(vv[52]), "=f"(vv[53]), "=f"(vv[54]), "=f"(vv[55]), "=f"(vv[56]), "=f"(vv[57]), "=f"(vv[58]), "=f"(vv[59]), "=f"(vv[60]), "=f"(vv[61]), "=f"(vv[62]), "=f"(vv[63])
        : "r"(tm_vn + row_off + 32));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 0ll * tok_step])), "f"(vv[(0) + 0]), "r"((unsigned int)(0 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 1ll * tok_step])), "f"(vv[(1) + 0]), "r"((unsigned int)(1 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 2ll * tok_step])), "f"(vv[(2) + 0]), "r"((unsigned int)(2 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 3ll * tok_step])), "f"(vv[(3) + 0]), "r"((unsigned int)(3 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 4ll * tok_step])), "f"(vv[(4) + 0]), "r"((unsigned int)(4 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 5ll * tok_step])), "f"(vv[(5) + 0]), "r"((unsigned int)(5 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 6ll * tok_step])), "f"(vv[(6) + 0]), "r"((unsigned int)(6 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 7ll * tok_step])), "f"(vv[(7) + 0]), "r"((unsigned int)(7 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 8ll * tok_step])), "f"(vv[(8) + 0]), "r"((unsigned int)(8 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 9ll * tok_step])), "f"(vv[(9) + 0]), "r"((unsigned int)(9 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 10ll * tok_step])), "f"(vv[(10) + 0]), "r"((unsigned int)(10 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 11ll * tok_step])), "f"(vv[(11) + 0]), "r"((unsigned int)(11 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 12ll * tok_step])), "f"(vv[(12) + 0]), "r"((unsigned int)(12 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 13ll * tok_step])), "f"(vv[(13) + 0]), "r"((unsigned int)(13 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 14ll * tok_step])), "f"(vv[(14) + 0]), "r"((unsigned int)(14 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 15ll * tok_step])), "f"(vv[(15) + 0]), "r"((unsigned int)(15 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 16ll * tok_step])), "f"(vv[(16) + 0]), "r"((unsigned int)(16 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 17ll * tok_step])), "f"(vv[(17) + 0]), "r"((unsigned int)(17 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 18ll * tok_step])), "f"(vv[(18) + 0]), "r"((unsigned int)(18 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 19ll * tok_step])), "f"(vv[(19) + 0]), "r"((unsigned int)(19 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 20ll * tok_step])), "f"(vv[(20) + 0]), "r"((unsigned int)(20 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 21ll * tok_step])), "f"(vv[(21) + 0]), "r"((unsigned int)(21 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 22ll * tok_step])), "f"(vv[(22) + 0]), "r"((unsigned int)(22 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 23ll * tok_step])), "f"(vv[(23) + 0]), "r"((unsigned int)(23 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 24ll * tok_step])), "f"(vv[(24) + 0]), "r"((unsigned int)(24 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 25ll * tok_step])), "f"(vv[(25) + 0]), "r"((unsigned int)(25 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 26ll * tok_step])), "f"(vv[(26) + 0]), "r"((unsigned int)(26 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 27ll * tok_step])), "f"(vv[(27) + 0]), "r"((unsigned int)(27 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 28ll * tok_step])), "f"(vv[(28) + 0]), "r"((unsigned int)(28 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 29ll * tok_step])), "f"(vv[(29) + 0]), "r"((unsigned int)(29 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 30ll * tok_step])), "f"(vv[(30) + 0]), "r"((unsigned int)(30 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 31ll * tok_step])), "f"(vv[(31) + 0]), "r"((unsigned int)(31 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 32ll * tok_step])), "f"(vv[(32) + 0]), "r"((unsigned int)(32 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 33ll * tok_step])), "f"(vv[(33) + 0]), "r"((unsigned int)(33 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 34ll * tok_step])), "f"(vv[(34) + 0]), "r"((unsigned int)(34 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 35ll * tok_step])), "f"(vv[(35) + 0]), "r"((unsigned int)(35 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 36ll * tok_step])), "f"(vv[(36) + 0]), "r"((unsigned int)(36 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 37ll * tok_step])), "f"(vv[(37) + 0]), "r"((unsigned int)(37 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 38ll * tok_step])), "f"(vv[(38) + 0]), "r"((unsigned int)(38 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 39ll * tok_step])), "f"(vv[(39) + 0]), "r"((unsigned int)(39 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 40ll * tok_step])), "f"(vv[(40) + 0]), "r"((unsigned int)(40 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 41ll * tok_step])), "f"(vv[(41) + 0]), "r"((unsigned int)(41 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 42ll * tok_step])), "f"(vv[(42) + 0]), "r"((unsigned int)(42 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 43ll * tok_step])), "f"(vv[(43) + 0]), "r"((unsigned int)(43 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 44ll * tok_step])), "f"(vv[(44) + 0]), "r"((unsigned int)(44 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 45ll * tok_step])), "f"(vv[(45) + 0]), "r"((unsigned int)(45 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 46ll * tok_step])), "f"(vv[(46) + 0]), "r"((unsigned int)(46 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 47ll * tok_step])), "f"(vv[(47) + 0]), "r"((unsigned int)(47 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 48ll * tok_step])), "f"(vv[(48) + 0]), "r"((unsigned int)(48 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 49ll * tok_step])), "f"(vv[(49) + 0]), "r"((unsigned int)(49 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 50ll * tok_step])), "f"(vv[(50) + 0]), "r"((unsigned int)(50 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 51ll * tok_step])), "f"(vv[(51) + 0]), "r"((unsigned int)(51 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 52ll * tok_step])), "f"(vv[(52) + 0]), "r"((unsigned int)(52 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 53ll * tok_step])), "f"(vv[(53) + 0]), "r"((unsigned int)(53 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 54ll * tok_step])), "f"(vv[(54) + 0]), "r"((unsigned int)(54 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 55ll * tok_step])), "f"(vv[(55) + 0]), "r"((unsigned int)(55 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 56ll * tok_step])), "f"(vv[(56) + 0]), "r"((unsigned int)(56 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 57ll * tok_step])), "f"(vv[(57) + 0]), "r"((unsigned int)(57 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 58ll * tok_step])), "f"(vv[(58) + 0]), "r"((unsigned int)(58 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 59ll * tok_step])), "f"(vv[(59) + 0]), "r"((unsigned int)(59 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 60ll * tok_step])), "f"(vv[(60) + 0]), "r"((unsigned int)(60 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 61ll * tok_step])), "f"(vv[(61) + 0]), "r"((unsigned int)(61 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 62ll * tok_step])), "f"(vv[(62) + 0]), "r"((unsigned int)(62 < n_valid)) : "memory");
    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&vn32[out_base + 63ll * tok_step])), "f"(vv[(63) + 0]), "r"((unsigned int)(63 < n_valid)) : "memory");
    asm volatile("tcgen05.fence::before_thread_sync;");
    __syncthreads();
    if (warp_1 == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(64));
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
}

} // extern "C"
