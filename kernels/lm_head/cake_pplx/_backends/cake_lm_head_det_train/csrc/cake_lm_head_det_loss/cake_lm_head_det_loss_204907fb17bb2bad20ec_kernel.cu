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

extern "C" {

__global__ __launch_bounds__(512) void
kernel_cake_lm_head_det_loss_204907fb17bb2bad20ec(long long* __restrict__ FL_LAB, long long* __restrict__ FL_XMAP, int* __restrict__ FL_OFF, int* __restrict__ FL_ENT, int fl_n, int fl_V, int fl_xmap)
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

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    int* counters = reinterpret_cast<int*>(smem_raw + 0);
    const int counters_addr = smem + 0;
    int* sc_below = reinterpret_cast<int*>(smem_raw + 131072);
    const int _sc_below_addr = smem + 131072;
    int* sc_labels = reinterpret_cast<int*>(smem_raw + 131200);
    const int _sc_labels_addr = smem + 131200;

    // === Task calls (declaration order) ===
    int vb = blockIdx.x * 2048;
    int row = warp * 2048;
    unsigned int lanes_below = (1 << (unsigned int)lane) - 1;
    int warp_steps = ((fl_n + 31) / 32 + 15) / 16;
    int first = warp * warp_steps * 32;
    long long labs[8];
    int xrows[8];
    #pragma unroll
    for (int k = 0; k < 16; k++) {
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(counters_addr + (unsigned int)((row + k * 128 + lane * 4) * 4)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
    }
    __syncwarp();
    int below = 0;
    for (int s0 = 0; s0 < warp_steps; s0 += 8) {
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            labs[u] = -1ll;
            int ls_j = first + (s0 + u) * 32 + lane;
            if (s0 + u < warp_steps && ls_j < fl_n) {
                labs[u] = FL_LAB[ls_j];
            }
        }
        #pragma unroll
        for (int u_1 = 0; u_1 < 8; u_1++) {
            long long a_lab = labs[u_1];
            if ((unsigned long long)a_lab < (unsigned long long)vb) {
                below += 1;
            }
            unsigned long long a_off = (unsigned long long)a_lab - (unsigned long long)vb;
            bool a_in = (unsigned long long)a_lab < (unsigned long long)fl_V && a_off < 2048ull;
            unsigned int a_range = __ballot_sync(0xFFFFFFFF, a_in);
            if (a_range != 0) {
                unsigned int a_key = (unsigned int)a_off & 2047;
                unsigned int sl_peers = a_range;
                if ((unsigned int)__popc(a_range) > 1) {
                    unsigned int sl_bit_0 = a_key & 1;
                    unsigned int sl_plane_0 = __ballot_sync(0xFFFFFFFF, sl_bit_0 != 0);
                    sl_peers = sl_peers & (sl_plane_0 ^ sl_bit_0 - 1);
                    unsigned int sl_bit_1 = a_key >> 1 & 1;
                    unsigned int sl_plane_1 = __ballot_sync(0xFFFFFFFF, sl_bit_1 != 0);
                    sl_peers = sl_peers & (sl_plane_1 ^ sl_bit_1 - 1);
                    unsigned int sl_bit_2 = a_key >> 2 & 1;
                    unsigned int sl_plane_2 = __ballot_sync(0xFFFFFFFF, sl_bit_2 != 0);
                    sl_peers = sl_peers & (sl_plane_2 ^ sl_bit_2 - 1);
                    unsigned int sl_bit_3 = a_key >> 3 & 1;
                    unsigned int sl_plane_3 = __ballot_sync(0xFFFFFFFF, sl_bit_3 != 0);
                    sl_peers = sl_peers & (sl_plane_3 ^ sl_bit_3 - 1);
                    unsigned int sl_bit_4 = a_key >> 4 & 1;
                    unsigned int sl_plane_4 = __ballot_sync(0xFFFFFFFF, sl_bit_4 != 0);
                    sl_peers = sl_peers & (sl_plane_4 ^ sl_bit_4 - 1);
                    unsigned int sl_bit_5 = a_key >> 5 & 1;
                    unsigned int sl_plane_5 = __ballot_sync(0xFFFFFFFF, sl_bit_5 != 0);
                    sl_peers = sl_peers & (sl_plane_5 ^ sl_bit_5 - 1);
                    unsigned int sl_bit_6 = a_key >> 6 & 1;
                    unsigned int sl_plane_6 = __ballot_sync(0xFFFFFFFF, sl_bit_6 != 0);
                    sl_peers = sl_peers & (sl_plane_6 ^ sl_bit_6 - 1);
                    unsigned int sl_bit_7 = a_key >> 7 & 1;
                    unsigned int sl_plane_7 = __ballot_sync(0xFFFFFFFF, sl_bit_7 != 0);
                    sl_peers = sl_peers & (sl_plane_7 ^ sl_bit_7 - 1);
                    unsigned int sl_bit_8 = a_key >> 8 & 1;
                    unsigned int sl_plane_8 = __ballot_sync(0xFFFFFFFF, sl_bit_8 != 0);
                    sl_peers = sl_peers & (sl_plane_8 ^ sl_bit_8 - 1);
                    unsigned int sl_bit_9 = a_key >> 9 & 1;
                    unsigned int sl_plane_9 = __ballot_sync(0xFFFFFFFF, sl_bit_9 != 0);
                    sl_peers = sl_peers & (sl_plane_9 ^ sl_bit_9 - 1);
                    unsigned int sl_bit_10 = a_key >> 10 & 1;
                    unsigned int sl_plane_10 = __ballot_sync(0xFFFFFFFF, sl_bit_10 != 0);
                    sl_peers = sl_peers & (sl_plane_10 ^ sl_bit_10 - 1);
                }
                int a_before = (int)(unsigned int)__popc(sl_peers & lanes_below);
                int a_group = (int)(unsigned int)__popc(sl_peers);
                int a_held = 0;
                if (a_in) {
                    a_held = counters[row + (int)a_key];
                }
                __syncwarp();
                if (a_in && a_before + 1 == a_group) {
                    counters[row + (int)a_key] = a_held + a_group;
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();
    // CtaScanSum: threads=512, warps=16
    int _below_prefix;
    int base;
    {
        const uint32_t _below_prefix_own = (uint32_t)(below);
        uint32_t _below_prefix_ws = _below_prefix_own;
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _below_prefix_ws, 1, 32); if (lane >= 1) { _below_prefix_ws += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _below_prefix_ws, 2, 32); if (lane >= 2) { _below_prefix_ws += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _below_prefix_ws, 4, 32); if (lane >= 4) { _below_prefix_ws += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _below_prefix_ws, 8, 32); if (lane >= 8) { _below_prefix_ws += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _below_prefix_ws, 16, 32); if (lane >= 16) { _below_prefix_ws += peer; } }
        if (lane == 31) { sc_below[warp] = (int)_below_prefix_ws; }
        __syncthreads();
        const uint32_t _below_prefix_wt = (lane < 16) ? (uint32_t)sc_below[lane] : 0;
        uint32_t _below_prefix_wsum = _below_prefix_wt;
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _below_prefix_wsum, 1, 32); if (lane >= 1) { _below_prefix_wsum += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _below_prefix_wsum, 2, 32); if (lane >= 2) { _below_prefix_wsum += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _below_prefix_wsum, 4, 32); if (lane >= 4) { _below_prefix_wsum += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, _below_prefix_wsum, 8, 32); if (lane >= 8) { _below_prefix_wsum += peer; } }
        base = (int)__shfl_sync(0xFFFFFFFF, _below_prefix_wsum, 15);
        const uint32_t _below_prefix_before = __shfl_sync(0xFFFFFFFF, _below_prefix_wsum - _below_prefix_wt, warp);
        _below_prefix = (int)(_below_prefix_ws + _below_prefix_before);
    }
    int label0 = tid * 4;
    int running[4] = {0};
    int words[4];
    #pragma unroll
    for (int w = 0; w < 16; w++) {
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
            : "r"(counters_addr + (unsigned int)((w * 2048 + label0) * 4)));
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(counters_addr + (unsigned int)((w * 2048 + label0) * 4)), "r"(running[0]), "r"(running[1]), "r"(running[2]), "r"(running[3]) : "memory");
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            running[q] = running[q] + words[q];
        }
    }
    int own = running[0] + running[1] + running[2] + running[3];
    // CtaScanSum: threads=512, warps=16
    int labels_prefix;
    int labels_total;
    {
        const uint32_t labels_prefix_own = (uint32_t)(own);
        uint32_t labels_prefix_ws = labels_prefix_own;
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, labels_prefix_ws, 1, 32); if (lane >= 1) { labels_prefix_ws += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, labels_prefix_ws, 2, 32); if (lane >= 2) { labels_prefix_ws += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, labels_prefix_ws, 4, 32); if (lane >= 4) { labels_prefix_ws += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, labels_prefix_ws, 8, 32); if (lane >= 8) { labels_prefix_ws += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, labels_prefix_ws, 16, 32); if (lane >= 16) { labels_prefix_ws += peer; } }
        if (lane == 31) { sc_labels[warp] = (int)labels_prefix_ws; }
        __syncthreads();
        const uint32_t labels_prefix_wt = (lane < 16) ? (uint32_t)sc_labels[lane] : 0;
        uint32_t labels_prefix_wsum = labels_prefix_wt;
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, labels_prefix_wsum, 1, 32); if (lane >= 1) { labels_prefix_wsum += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, labels_prefix_wsum, 2, 32); if (lane >= 2) { labels_prefix_wsum += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, labels_prefix_wsum, 4, 32); if (lane >= 4) { labels_prefix_wsum += peer; } }
        { uint32_t peer = __shfl_up_sync(0xFFFFFFFF, labels_prefix_wsum, 8, 32); if (lane >= 8) { labels_prefix_wsum += peer; } }
        labels_total = (int)__shfl_sync(0xFFFFFFFF, labels_prefix_wsum, 15);
        const uint32_t labels_prefix_before = __shfl_sync(0xFFFFFFFF, labels_prefix_wsum - labels_prefix_wt, warp);
        labels_prefix = (int)(labels_prefix_ws - labels_prefix_own + labels_prefix_before);
    }
    int at[4];
    int place = base + labels_prefix;
    #pragma unroll
    for (int q_1 = 0; q_1 < 4; q_1++) {
        at[q_1] = place;
        if (vb + label0 + q_1 < fl_V) {
            FL_OFF[vb + label0 + q_1] = place;
        }
        place = place + running[q_1];
    }
    if (tid == 0 && vb < fl_V && vb + 2048 >= fl_V) {
        FL_OFF[fl_V] = base + labels_total;
    }
    #pragma unroll
    for (int w_1 = 0; w_1 < 16; w_1++) {
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&words[0])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words[(0) + 3]))
            : "r"(counters_addr + (unsigned int)((w_1 * 2048 + label0) * 4)));
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(counters_addr + (unsigned int)((w_1 * 2048 + label0) * 4)), "r"(words[0] + at[0]), "r"(words[1] + at[1]), "r"(words[2] + at[2]), "r"(words[3] + at[3]) : "memory");
    }
    __syncthreads();
    int pair[2];
    for (int s0_1 = 0; s0_1 < warp_steps; s0_1 += 8) {
        #pragma unroll
        for (int u_2 = 0; u_2 < 8; u_2++) {
            labs[u_2] = -1ll;
            int ls_j_1 = first + (s0_1 + u_2) * 32 + lane;
            if (s0_1 + u_2 < warp_steps && ls_j_1 < fl_n) {
                labs[u_2] = FL_LAB[ls_j_1];
            }
        }
        #pragma unroll
        for (int u_3 = 0; u_3 < 8; u_3++) {
            xrows[u_3] = first + (s0_1 + u_3) * 32 + lane;
            if (fl_xmap != 0 && (unsigned long long)labs[u_3] < (unsigned long long)fl_V && (unsigned long long)labs[u_3] - (unsigned long long)vb < 2048ull) {
                xrows[u_3] = (int)FL_XMAP[xrows[u_3]];
            }
        }
        #pragma unroll
        for (int u_4 = 0; u_4 < 8; u_4++) {
            long long b_lab = labs[u_4];
            unsigned long long b_off = (unsigned long long)b_lab - (unsigned long long)vb;
            bool b_in = (unsigned long long)b_lab < (unsigned long long)fl_V && b_off < 2048ull;
            unsigned int b_range = __ballot_sync(0xFFFFFFFF, b_in);
            if (b_range != 0) {
                unsigned int b_key = (unsigned int)b_off & 2047;
                unsigned int sl_peers_1 = b_range;
                if ((unsigned int)__popc(b_range) > 1) {
                    unsigned int sl_bit_11 = b_key & 1;
                    unsigned int sl_plane_11 = __ballot_sync(0xFFFFFFFF, sl_bit_11 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_11 ^ sl_bit_11 - 1);
                    unsigned int sl_bit_12 = b_key >> 1 & 1;
                    unsigned int sl_plane_12 = __ballot_sync(0xFFFFFFFF, sl_bit_12 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_12 ^ sl_bit_12 - 1);
                    unsigned int sl_bit_13 = b_key >> 2 & 1;
                    unsigned int sl_plane_13 = __ballot_sync(0xFFFFFFFF, sl_bit_13 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_13 ^ sl_bit_13 - 1);
                    unsigned int sl_bit_14 = b_key >> 3 & 1;
                    unsigned int sl_plane_14 = __ballot_sync(0xFFFFFFFF, sl_bit_14 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_14 ^ sl_bit_14 - 1);
                    unsigned int sl_bit_15 = b_key >> 4 & 1;
                    unsigned int sl_plane_15 = __ballot_sync(0xFFFFFFFF, sl_bit_15 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_15 ^ sl_bit_15 - 1);
                    unsigned int sl_bit_16 = b_key >> 5 & 1;
                    unsigned int sl_plane_16 = __ballot_sync(0xFFFFFFFF, sl_bit_16 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_16 ^ sl_bit_16 - 1);
                    unsigned int sl_bit_17 = b_key >> 6 & 1;
                    unsigned int sl_plane_17 = __ballot_sync(0xFFFFFFFF, sl_bit_17 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_17 ^ sl_bit_17 - 1);
                    unsigned int sl_bit_18 = b_key >> 7 & 1;
                    unsigned int sl_plane_18 = __ballot_sync(0xFFFFFFFF, sl_bit_18 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_18 ^ sl_bit_18 - 1);
                    unsigned int sl_bit_19 = b_key >> 8 & 1;
                    unsigned int sl_plane_19 = __ballot_sync(0xFFFFFFFF, sl_bit_19 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_19 ^ sl_bit_19 - 1);
                    unsigned int sl_bit_20 = b_key >> 9 & 1;
                    unsigned int sl_plane_20 = __ballot_sync(0xFFFFFFFF, sl_bit_20 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_20 ^ sl_bit_20 - 1);
                    unsigned int sl_bit_21 = b_key >> 10 & 1;
                    unsigned int sl_plane_21 = __ballot_sync(0xFFFFFFFF, sl_bit_21 != 0);
                    sl_peers_1 = sl_peers_1 & (sl_plane_21 ^ sl_bit_21 - 1);
                }
                int b_before = (int)(unsigned int)__popc(sl_peers_1 & lanes_below);
                int b_group = (int)(unsigned int)__popc(sl_peers_1);
                int b_held = 0;
                if (b_in) {
                    b_held = counters[row + (int)b_key];
                    pair[0] = first + (s0_1 + u_4) * 32 + lane;
                    pair[1] = xrows[u_4];
                    {
                        int2 _iv2 = make_int2(pair[0 + 0], pair[0 + 1]);
                        *reinterpret_cast<int2*>(FL_ENT + 2 * (b_held + b_before) + 0) = _iv2;
                    }
                }
                __syncwarp();
                if (b_in && b_before + 1 == b_group) {
                    counters[row + (int)b_key] = b_held + b_group;
                }
                __syncwarp();
            }
        }
    }
}

} // extern "C"
