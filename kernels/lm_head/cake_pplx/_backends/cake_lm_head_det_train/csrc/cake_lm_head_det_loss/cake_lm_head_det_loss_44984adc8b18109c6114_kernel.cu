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

__device__ __noinline__ void hot_rows(int* hr, unsigned int* hm, unsigned int h_ring, float* h_acc, int* h_ent, float* h_res, __nv_bfloat16* h_x, int h_ld, int h_ldx, int h_H)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;
    int c0 = blockIdx.y * 128;
    int hcol = c0 + warp * 32 + lane;
    bool hlive = hcol < h_H;
    for (int hw = 0; hw < 4; hw++) {
        if (hm[hw] != 0) {
            for (int hl = 0; hl < 32; hl++) {
                int h_row = hr[(hw * 32 + hl) * 4];
                int h_a = hr[(hw * 32 + hl) * 4 + 1];
                int h_b = hr[(hw * 32 + hl) * 4 + 2];
                if (h_b != h_a) {
                    int h_c = h_b - h_a;
                    int h_stages = (h_c + 15) / 16;
                    int h_e = h_a + lane;
                    int h_t = warp * 32 + lane;
                    int cp_e = h_a + h_t / 16;
                    int cp_col = c0 + h_t % 16 * 8;
                    unsigned int cp_dst = h_ring + (unsigned int)(h_t / 16 * 256 + h_t % 16 * 16);
                    int jq[4] = {0};
                    float rq[4] = {0};
                    int xq[8] = {0};
                    #pragma unroll
                    for (int s = 0; s < 3; s++) {
                        #pragma unroll
                        for (int i = 0; i < 2; i++) {
                            xq[s * 2 + i] = 0;
                            if (cp_e + s * 16 + i * 8 < h_b) {
                                xq[s * 2 + i] = h_ent[2 * (cp_e + s * 16 + i * 8) + 1];
                            }
                        }
                    }
                    #pragma unroll
                    for (int s_1 = 0; s_1 < 3; s_1++) {
                        #pragma unroll
                        for (int i_1 = 0; i_1 < 2; i_1++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .pred p;\n\t"
                                "setp.ne.b32 p, %0, 0;\n\t"
                                "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                "}"
                                :: "r"((cp_e + s_1 * 16 + i_1 * 8 < h_b && cp_col < h_H) ? 1 : 0), "r"(cp_dst + (unsigned int)(s_1 * 4096 + i_1 * 8 * 256)), "l"(h_x + ((long long)xq[s_1 * 2 + i_1] * (long long)h_ldx + (long long)cp_col)));
                        }
                        asm volatile("cp.async.commit_group;");
                    }
                    #pragma unroll
                    for (int s_2 = 0; s_2 < 4; s_2++) {
                        #pragma unroll
                        for (int i_2 = 0; i_2 < 2; i_2++) {
                            xq[s_2 * 2 + i_2] = 0;
                            if (cp_e + (3 + s_2) * 16 + i_2 * 8 < h_b) {
                                xq[s_2 * 2 + i_2] = h_ent[2 * (cp_e + (3 + s_2) * 16 + i_2 * 8) + 1];
                            }
                        }
                        if (h_e + s_2 * 16 < h_b) {
                            int hq_j = h_ent[2 * (h_e + s_2 * 16)];
                            rq[s_2] = h_res[hq_j];
                        }
                        if (h_e + (4 + s_2) * 16 < h_b) {
                            jq[s_2] = h_ent[2 * (h_e + (4 + s_2) * 16)];
                        }
                    }
                    float hv[1] = {0};
                    long long h_dst = (long long)h_row * (long long)h_ld + (long long)hcol;
                    if (hlive) {
                        hv[0] = h_acc[h_dst];
                    }
                    float _abs_0;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_0) : "f"(hv[0]));
                    int hg = ((hlive && _abs_0 <= 3.4028235e+38f) ? 1 : 0);
                    unsigned int h_lane_byte = (unsigned int)(h_t * 2);
                    int h_groups = (h_stages + 3) / 4;
                    for (int h_group = 0; h_group < h_groups; h_group++) {
                        #pragma unroll
                        for (int u = 0; u < 4; u++) {
                            float h_r = rq[u];
                            rq[u] = 0.0f;
                            if (h_e + (h_group * 4 + u + 4) * 16 < h_b) {
                                rq[u] = h_res[jq[u]];
                            }
                            jq[u] = 0;
                            if (h_e + (h_group * 4 + u + 8) * 16 < h_b) {
                                jq[u] = h_ent[2 * (h_e + (h_group * 4 + u + 8) * 16)];
                            }
                            asm volatile("cp.async.wait_group 2;");
                            __syncthreads();
                            #pragma unroll
                            for (int i_3 = 0; i_3 < 2; i_3++) {
                                asm volatile(
                                    "{\n\t"
                                    ".reg .pred p;\n\t"
                                    "setp.ne.b32 p, %0, 0;\n\t"
                                    "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                    "}"
                                    :: "r"((cp_e + (h_group * 4 + u + 4 - 1) * 16 + i_3 * 8 < h_b && cp_col < h_H) ? 1 : 0), "r"(cp_dst + (unsigned int)((u + 4 - 1) % 4 * 4096 + i_3 * 8 * 256)), "l"(h_x + ((long long)xq[u * 2 + i_3] * (long long)h_ldx + (long long)cp_col)));
                            }
                            asm volatile("cp.async.commit_group;");
                            #pragma unroll
                            for (int i_4 = 0; i_4 < 2; i_4++) {
                                xq[u * 2 + i_4] = 0;
                                if (cp_e + (h_group * 4 + u + 4 - 1 + 4) * 16 + i_4 * 8 < h_b) {
                                    xq[u * 2 + i_4] = h_ent[2 * (cp_e + (h_group * 4 + u + 4 - 1 + 4) * 16 + i_4 * 8) + 1];
                                }
                            }
                            unsigned int fs_xb[8] = {0};
                            float fs_r[8] = {0};
                            #pragma unroll
                            for (int k0 = 0; k0 < 16; k0 += 8) {
                                #pragma unroll
                                for (int k = 0; k < 8; k++) {
                                    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&fs_xb[k])) : "r"(h_ring + (unsigned int)(u % 4 * 4096) + h_lane_byte + (unsigned int)((k0 + k) * 256)));
                                    unsigned int _shfl_sync_1 = __shfl_sync(0xFFFFFFFF, __as_u32(h_r), k0 + k);
                                    fs_r[k] = __uint_as_float(_shfl_sync_1);
                                }
                                #pragma unroll
                                for (int k_1 = 0; k_1 < 8; k_1++) {
                                    float fs_x = __uint_as_float(fs_xb[k_1] << 16);
                                    int _min_3 = ((16) < (h_c - (h_group * 4 + u) * 16) ? (16) : (h_c - (h_group * 4 + u) * 16));
                                    int _max_2 = ((0) > (_min_3) ? (0) : (_min_3));
                                    if (k0 + k_1 < _max_2 && hg != 0 && fs_r[k_1] != 0.0f && fs_x != 0.0f) {
                                        float _fma_4;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_4) : "f"(fs_r[k_1]), "f"(fs_x), "f"(hv[0]));
                                        hv[0] = _fma_4;
                                    }
                                }
                            }
                        }
                    }
                    asm volatile("cp.async.wait_group 0;");
                    __syncthreads();
                    if (hlive) {
                        {
                            auto _gst_5 = h_acc + h_dst;
                            __builtin_assume(__isGlobal(_gst_5));
                            *(reinterpret_cast<float*>(_gst_5) + (0)) = hv[0];
                        }
                    }
                }
            }
        }
    }
}

extern "C" {

__global__ __launch_bounds__(128) void
kernel_cake_lm_head_det_loss_44984adc8b18109c6114(float* __restrict__ ACC, long long* __restrict__ FL_LAB, long long* __restrict__ FL_XMAP, int* __restrict__ FL_OFF, int* __restrict__ FL_ENT, float* __restrict__ FL_R, __nv_bfloat16* __restrict__ FL_X, int rows_acc, int ld, int H, int fl_ldx, int fl_n, int fl_V, int fl_v0, int fl_mode, int fl_xmap, int fl_xvec)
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
    __nv_bfloat16* _ring = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    const int ring_addr = smem + 0;
    int* hot_records = reinterpret_cast<int*>(smem_raw + 16384);
    const int _hot_records_addr = smem + 16384;
    unsigned int* hot_masks = reinterpret_cast<unsigned int*>(smem_raw + 18432);
    const int _hot_masks_addr = smem + 18432;

    // === Task calls (declaration order) ===
    int col = blockIdx.y * 128 + lane * 4;
    bool live = col < H;
    int slot = blockIdx.x * 128 + warp * 32 + lane;
    int first = 0;
    long long lab = -1ll;
    int nxt = 0;
    int end = 0;
    int x0 = 0;
    float r0 = 0.0f;
    if (fl_mode == 2) {
        int e = FL_OFF[fl_v0] + slot;
        if (e < FL_OFF[fl_v0 + rows_acc]) {
            int j = FL_ENT[2 * e];
            x0 = FL_ENT[2 * e + 1];
            lab = FL_LAB[j];
            r0 = FL_R[j];
            int lab_a = FL_OFF[(int)lab];
            int lab_b = FL_OFF[(int)lab + 1];
            if (lab_a == e) {
                first = 1;
                nxt = e + 1;
                end = lab_b;
            }
        }
    } else if (slot < fl_n) {
        lab = FL_LAB[slot];
        if ((unsigned long long)lab - (unsigned long long)fl_v0 < (unsigned long long)rows_acc) {
            first = 1;
            #pragma unroll 8
            for (int k = 0; k < slot; k++) {
                if (FL_LAB[k] == lab) {
                    first = 0;
                }
            }
            nxt = slot + 1;
            end = fl_n;
            x0 = slot;
            if (fl_xmap != 0) {
                x0 = (int)FL_XMAP[slot];
            }
            r0 = FL_R[slot];
        }
    }
    int row = (int)lab - fl_v0;
    int hot_end = nxt - 1;
    if (fl_mode == 2 && H > 0 && H % 8 == 0 && fl_ldx % 8 == 0 && (unsigned long long)FL_X % 16ull == 0ull) {
        if (first != 0 && end - nxt >= 128) {
            hot_end = end;
            first = 0;
        }
    }
    int hot_at = (warp * 32 + lane) * 4;
    hot_records[hot_at] = row;
    hot_records[hot_at + 1] = nxt - 1;
    hot_records[hot_at + 2] = hot_end;
    unsigned int _warp_vote_0 = __ballot_sync(0xFFFFFFFF, hot_end != nxt - 1);
    hot_masks[warp] = _warp_vote_0;
    float o[8] = {0};
    int g[8] = {0};
    unsigned int xw[32] = {0};
    float rs[16] = {0};
    int p_has[2] = {0};
    int p_row[2] = {0};
    int p_nxt[2] = {0};
    int p_end[2] = {0};
    int p_x0[2] = {0};
    float p_r0[2] = {0};
    unsigned int rows_left = __ballot_sync(0xFFFFFFFF, first != 0);
    int pair_count = ((int)(unsigned int)__popc(rows_left) + 1) / 2;
    for (int _pair = 0; _pair < pair_count; _pair++) {
        #pragma unroll
        for (int b = 0; b < 2; b++) {
            int _find_first_set_1 = __ffs(rows_left);
            int p_src = _find_first_set_1 - 1 & 31;
            p_has[b] = ((rows_left != 0) ? 1 : 0);
            rows_left = rows_left & rows_left - 1;
            int _shfl_sync_2 = __shfl_sync(0xFFFFFFFF, row, p_src);
            p_row[b] = _shfl_sync_2;
            int _shfl_sync_3 = __shfl_sync(0xFFFFFFFF, nxt, p_src);
            p_nxt[b] = _shfl_sync_3;
            int _shfl_sync_4 = __shfl_sync(0xFFFFFFFF, end, p_src);
            p_end[b] = _shfl_sync_4;
            int _shfl_sync_5 = __shfl_sync(0xFFFFFFFF, x0, p_src);
            p_x0[b] = _shfl_sync_5;
            unsigned int _shfl_sync_6 = __shfl_sync(0xFFFFFFFF, __as_u32(r0), p_src);
            p_r0[b] = __uint_as_float(_shfl_sync_6);
            if (p_has[b] == 0) {
                p_nxt[b] = 0;
                p_end[b] = 0;
                p_r0[b] = 0.0f;
            }
        }
        #pragma unroll
        for (int b_1 = 0; b_1 < 2; b_1++) {
            if (p_has[b_1] != 0 && live) {
                if (p_r0[b_1] != 0.0f) {
                    long long lx_off = (long long)p_x0[b_1] * (long long)fl_ldx + (long long)col;
                    if (fl_xvec != 0) {
                        {
                            const uint2* _ivptr_7 = reinterpret_cast<const uint2*>(FL_X + lx_off + 0);
                            uint2 _ivld_7;
                            _ivld_7 = *_ivptr_7;
                            xw[2 * b_1 + 0] = _ivld_7.x;
                            xw[2 * b_1 + 1] = _ivld_7.y;
                        }
                    } else {
                        float lx_f[4];
                        #pragma unroll
                        for (int q = 0; q < 4; q++) {
                            {
                                __nv_bfloat16 _bf16_8 = *reinterpret_cast<const __nv_bfloat16*>(FL_X + (lx_off + (long long)q) + 0);
                                lx_f[q] = __bfloat162float(_bf16_8);
                            }
                        }
                        xw[2 * b_1] = __as_u32(lx_f[0]) >> 16 | __as_u32(lx_f[1]) & 4294901760u;
                        xw[2 * b_1 + 1] = __as_u32(lx_f[2]) >> 16 | __as_u32(lx_f[3]) & 4294901760u;
                    }
                }
                long long p_off = (long long)p_row[b_1] * (long long)ld + (long long)col;
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(ACC + p_off + 0);
                    o[4 * b_1 + 0] = _v4.x;
                    o[4 * b_1 + 1] = _v4.y;
                    o[4 * b_1 + 2] = _v4.z;
                    o[4 * b_1 + 3] = _v4.w;
                }
            }
        }
        #pragma unroll
        for (int b_2 = 0; b_2 < 2; b_2++) {
            #pragma unroll
            for (int q_1 = 0; q_1 < 4; q_1++) {
                float _abs_10;
                asm("abs.f32 %0, %1;" : "=f"(_abs_10) : "f"(o[4 * b_2 + q_1]));
                g[4 * b_2 + q_1] = ((_abs_10 <= 3.4028235e+38f) ? 1 : 0);
            }
            if (p_r0[b_2] != 0.0f) {
                float fe_x[4];
                fe_x[0] = __uint_as_float(xw[2 * b_2] << 16);
                fe_x[1] = __uint_as_float(xw[2 * b_2] & 4294901760u);
                fe_x[2] = __uint_as_float(xw[2 * b_2 + 1] << 16);
                fe_x[3] = __uint_as_float(xw[2 * b_2 + 1] & 4294901760u);
                #pragma unroll
                for (int q_2 = 0; q_2 < 4; q_2++) {
                    if (g[4 * b_2 + q_2] != 0 && fe_x[q_2] != 0.0f) {
                        float _fma_11;
                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_11) : "f"(p_r0[b_2]), "f"(fe_x[q_2]), "f"(o[4 * b_2 + q_2]));
                        o[4 * b_2 + q_2] = _fma_11;
                    }
                }
            }
        }
        #pragma unroll
        for (int b_3 = 0; b_3 < 2; b_3++) {
            int p_first = __shfl_sync(0xFFFFFFFF, p_nxt[b_3], 0);
            int p_last = __shfl_sync(0xFFFFFFFF, p_end[b_3], 0);
            long long p_lab = (long long)fl_v0 + (long long)p_row[b_3];
            if (fl_mode == 2) {
                int fr_e = p_first + lane;
                int fr_ix = 0;
                float fr_ir = 0.0f;
                if (fr_e < p_last) {
                    int fr_j = FL_ENT[2 * fr_e];
                    fr_ix = FL_ENT[2 * fr_e + 1];
                    fr_ir = FL_R[fr_j];
                }
                int fr_nx = 0;
                float fr_nr = 0.0f;
                if (fr_e + 32 < p_last) {
                    int fr_j2 = FL_ENT[2 * (fr_e + 32)];
                    fr_nx = FL_ENT[2 * (fr_e + 32) + 1];
                    fr_nr = FL_R[fr_j2];
                }
                int fr_c0 = col - lane * 4;
                int _min_12 = ((64) < (H - 1 - fr_c0) ? (64) : (H - 1 - fr_c0));
                int fr_cmid = fr_c0 + _min_12;
                int _min_13 = ((127) < (H - 1 - fr_c0) ? (127) : (H - 1 - fr_c0));
                int fr_clast = fr_c0 + _min_13;
                for (int e0 = p_first; e0 < p_last; e0 += 32) {
                    bool fr_warm = fr_nr != 0.0f;
                    long long fr_row = (long long)fr_nx * (long long)fl_ldx;
                    if (fr_warm) { asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(FL_X + (fr_row + (long long)fr_c0)))); }
                    if (fr_warm) { asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(FL_X + (fr_row + (long long)fr_cmid)))); }
                    if (fr_warm) { asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(FL_X + (fr_row + (long long)fr_clast)))); }
                    int fr_cx = fr_ix;
                    float fr_cr = fr_ir;
                    fr_ix = fr_nx;
                    fr_ir = fr_nr;
                    int fr_ne = e0 + 64 + lane;
                    fr_nx = 0;
                    fr_nr = 0.0f;
                    if (fr_ne < p_last) {
                        int fr_nj = FL_ENT[2 * fr_ne];
                        fr_nx = FL_ENT[2 * fr_ne + 1];
                        fr_nr = FL_R[fr_nj];
                    }
                    unsigned int fr_mask = __ballot_sync(0xFFFFFFFF, fr_cr != 0.0f);
                    unsigned int fc_left = fr_mask;
                    int fc_batches = ((int)(unsigned int)__popc(fr_mask) + 15) / 16;
                    for (int _fc_batch = 0; _fc_batch < fc_batches; _fc_batch++) {
                        int fc_count = (int)(unsigned int)__popc(fc_left);
                        #pragma unroll
                        for (int k_1 = 0; k_1 < 16; k_1++) {
                            int _find_first_set_14 = __ffs(fc_left);
                            int fc_src = _find_first_set_14 - 1 & 31;
                            fc_left = fc_left & fc_left - 1;
                            int fc_xr = __shfl_sync(0xFFFFFFFF, fr_cx, fc_src);
                            unsigned int _shfl_sync_15 = __shfl_sync(0xFFFFFFFF, __as_u32(fr_cr), fc_src);
                            rs[k_1] = __uint_as_float(_shfl_sync_15);
                            if (k_1 < fc_count && live) {
                                long long lx_off_1 = (long long)fc_xr * (long long)fl_ldx + (long long)col;
                                if (fl_xvec != 0) {
                                    {
                                        const uint2* _ivptr_16 = reinterpret_cast<const uint2*>(FL_X + lx_off_1 + 0);
                                        uint2 _ivld_16;
                                        _ivld_16 = *_ivptr_16;
                                        xw[2 * k_1 + 0] = _ivld_16.x;
                                        xw[2 * k_1 + 1] = _ivld_16.y;
                                    }
                                } else {
                                    float lx_f_1[4];
                                    #pragma unroll
                                    for (int q_3 = 0; q_3 < 4; q_3++) {
                                        {
                                            __nv_bfloat16 _bf16_17 = *reinterpret_cast<const __nv_bfloat16*>(FL_X + (lx_off_1 + (long long)q_3) + 0);
                                            lx_f_1[q_3] = __bfloat162float(_bf16_17);
                                        }
                                    }
                                    xw[2 * k_1] = __as_u32(lx_f_1[0]) >> 16 | __as_u32(lx_f_1[1]) & 4294901760u;
                                    xw[2 * k_1 + 1] = __as_u32(lx_f_1[2]) >> 16 | __as_u32(lx_f_1[3]) & 4294901760u;
                                }
                            }
                        }
                        #pragma unroll
                        for (int k_2 = 0; k_2 < 16; k_2++) {
                            if (k_2 < fc_count) {
                                float fe_x_1[4];
                                fe_x_1[0] = __uint_as_float(xw[2 * k_2] << 16);
                                fe_x_1[1] = __uint_as_float(xw[2 * k_2] & 4294901760u);
                                fe_x_1[2] = __uint_as_float(xw[2 * k_2 + 1] << 16);
                                fe_x_1[3] = __uint_as_float(xw[2 * k_2 + 1] & 4294901760u);
                                #pragma unroll
                                for (int q_4 = 0; q_4 < 4; q_4++) {
                                    if (g[4 * b_3 + q_4] != 0 && fe_x_1[q_4] != 0.0f) {
                                        float _fma_18;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_18) : "f"(rs[k_2]), "f"(fe_x_1[q_4]), "f"(o[4 * b_3 + q_4]));
                                        o[4 * b_3 + q_4] = _fma_18;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (int k0 = p_first; k0 < p_last; k0 += 32) {
                    int fs_k = k0 + lane;
                    int fs_x = 0;
                    float fs_r = 0.0f;
                    if (fs_k < p_last) {
                        if (FL_LAB[fs_k] == p_lab) {
                            fs_x = fs_k;
                            if (fl_xmap != 0) {
                                fs_x = (int)FL_XMAP[fs_k];
                            }
                            fs_r = FL_R[fs_k];
                        }
                    }
                    unsigned int fs_mask = __ballot_sync(0xFFFFFFFF, fs_r != 0.0f);
                    unsigned int fc_left_1 = fs_mask;
                    int fc_batches_1 = ((int)(unsigned int)__popc(fs_mask) + 15) / 16;
                    for (int _fc_batch_1 = 0; _fc_batch_1 < fc_batches_1; _fc_batch_1++) {
                        int fc_count_1 = (int)(unsigned int)__popc(fc_left_1);
                        #pragma unroll
                        for (int k_3 = 0; k_3 < 16; k_3++) {
                            int _find_first_set_19 = __ffs(fc_left_1);
                            int fc_src_1 = _find_first_set_19 - 1 & 31;
                            fc_left_1 = fc_left_1 & fc_left_1 - 1;
                            int fc_xr_1 = __shfl_sync(0xFFFFFFFF, fs_x, fc_src_1);
                            unsigned int _shfl_sync_20 = __shfl_sync(0xFFFFFFFF, __as_u32(fs_r), fc_src_1);
                            rs[k_3] = __uint_as_float(_shfl_sync_20);
                            if (k_3 < fc_count_1 && live) {
                                long long lx_off_2 = (long long)fc_xr_1 * (long long)fl_ldx + (long long)col;
                                if (fl_xvec != 0) {
                                    {
                                        const uint2* _ivptr_21 = reinterpret_cast<const uint2*>(FL_X + lx_off_2 + 0);
                                        uint2 _ivld_21;
                                        _ivld_21 = *_ivptr_21;
                                        xw[2 * k_3 + 0] = _ivld_21.x;
                                        xw[2 * k_3 + 1] = _ivld_21.y;
                                    }
                                } else {
                                    float lx_f_2[4];
                                    #pragma unroll
                                    for (int q_5 = 0; q_5 < 4; q_5++) {
                                        {
                                            __nv_bfloat16 _bf16_22 = *reinterpret_cast<const __nv_bfloat16*>(FL_X + (lx_off_2 + (long long)q_5) + 0);
                                            lx_f_2[q_5] = __bfloat162float(_bf16_22);
                                        }
                                    }
                                    xw[2 * k_3] = __as_u32(lx_f_2[0]) >> 16 | __as_u32(lx_f_2[1]) & 4294901760u;
                                    xw[2 * k_3 + 1] = __as_u32(lx_f_2[2]) >> 16 | __as_u32(lx_f_2[3]) & 4294901760u;
                                }
                            }
                        }
                        #pragma unroll
                        for (int k_4 = 0; k_4 < 16; k_4++) {
                            if (k_4 < fc_count_1) {
                                float fe_x_2[4];
                                fe_x_2[0] = __uint_as_float(xw[2 * k_4] << 16);
                                fe_x_2[1] = __uint_as_float(xw[2 * k_4] & 4294901760u);
                                fe_x_2[2] = __uint_as_float(xw[2 * k_4 + 1] << 16);
                                fe_x_2[3] = __uint_as_float(xw[2 * k_4 + 1] & 4294901760u);
                                #pragma unroll
                                for (int q_6 = 0; q_6 < 4; q_6++) {
                                    if (g[4 * b_3 + q_6] != 0 && fe_x_2[q_6] != 0.0f) {
                                        float _fma_23;
                                        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_23) : "f"(rs[k_4]), "f"(fe_x_2[q_6]), "f"(o[4 * b_3 + q_6]));
                                        o[4 * b_3 + q_6] = _fma_23;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (p_has[b_3] != 0 && live) {
                long long p_dst = (long long)p_row[b_3] * (long long)ld + (long long)col;
                {
                    float4 _v4 = make_float4(o[4 * b_3 + 0], o[4 * b_3 + 1], o[4 * b_3 + 2], o[4 * b_3 + 3]);
                    *reinterpret_cast<float4*>((ACC + p_dst) + 0) = _v4;
                }
            }
        }
    }
    if (fl_mode == 2) {
        __syncthreads();
        if ((hot_masks[0] | hot_masks[1] | hot_masks[2] | hot_masks[3]) != 0) {
            hot_rows(hot_records, hot_masks, ring_addr, ACC, FL_ENT, FL_R, FL_X, ld, fl_ldx, H);
        }
    }
}

} // extern "C"
