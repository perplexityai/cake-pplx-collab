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

template <typename T, int N>
struct CakeParamArray {
    T v[N];
    __device__ __forceinline__ const T& operator[](int i) const { return v[i]; }
};

#define LAUNCH_MIN_BLOCKS 9

#include <math_constants.h>

__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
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

__global__ __launch_bounds__(96, LAUNCH_MIN_BLOCKS) void
kernel_cake_clamped_swiglu_det_train_51bdb702408275ace7fe(__nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ up, __nv_bfloat16* __restrict__ dh, float* __restrict__ w, __nv_bfloat16* __restrict__ d_gate, __nv_bfloat16* __restrict__ d_up, float* __restrict__ d_weight, int rows, long long gate_stride, long long up_stride, long long dh_stride, long long d_gate_stride, long long d_up_stride, float limit, int weighted, unsigned int* __restrict__ counters0, unsigned int* __restrict__ counters1, int first_slot, int first_die, int chunk_shift, int item_rows, const CakeParamArray<int, 256> sm_table)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    __shared__ __align__(16) unsigned char smem_static_raw[9248];

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    unsigned int* _vectors = reinterpret_cast<unsigned int*>(smem_static_raw + 0);
    const int pool_addr = (int)(unsigned long long)__cvta_generic_to_shared(_vectors);
    int* claim = reinterpret_cast<int*>(smem_static_raw + 9216);
    const int _addr = (int)(unsigned long long)__cvta_generic_to_shared(claim);

    // === Task calls (declaration order) ===
    int lane_1 = tid & 31;
    int run = tid >> 5;
    long long col = (long long)((run * 3 * 32 + lane_1) * 8);
    unsigned int lane_addr = pool_addr + (unsigned int)(16 * lane_1);
    int last = first_slot + 9 * (rows - 1) >> chunk_shift;
    int most = ((1 << chunk_shift) + 8) / 9;
    int per_chunk = (most + item_rows - 1) / item_rows;
    int chunks = last + 2 - first_die >> 1;
    int _max_0 = ((chunks - 1) > (0) ? (chunks - 1) : (0));
    int final = first_die + 2 * _max_0;
    int first = ((((final << chunk_shift) - first_slot + 8) / 9) > (0) ? (((final << chunk_shift) - first_slot + 8) / 9) : (0));
    int _max_1 = ((((final + 1 << chunk_shift) - first_slot + 8) / 9) > (0) ? (((final + 1 << chunk_shift) - first_slot + 8) / 9) : (0));
    int end = ((_max_1) < (rows) ? (_max_1) : (rows));
    int tail = (end - first + item_rows - 1) / item_rows;
    int items0 = ((chunks == 0) ? 0 : (chunks - 1) * per_chunk + tail);
    int chunks_0 = last + 2 - (first_die ^ 1) >> 1;
    int _max_2 = ((chunks_0 - 1) > (0) ? (chunks_0 - 1) : (0));
    int final_0 = (first_die ^ 1) + 2 * _max_2;
    int first_0 = ((((final_0 << chunk_shift) - first_slot + 8) / 9) > (0) ? (((final_0 << chunk_shift) - first_slot + 8) / 9) : (0));
    int _max_3 = ((((final_0 + 1 << chunk_shift) - first_slot + 8) / 9) > (0) ? (((final_0 + 1 << chunk_shift) - first_slot + 8) / 9) : (0));
    int end_0 = ((_max_3) < (rows) ? (_max_3) : (rows));
    int tail_0 = (end_0 - first_0 + item_rows - 1) / item_rows;
    int items1 = ((chunks_0 == 0) ? 0 : (chunks_0 - 1) * per_chunk + tail_0);
    int trips;
    asm volatile("redux.sync.min.s32 %0, %1, 0xFFFFFFFF;" : "=r"(trips) : "r"(items0 + items1 + 1));
    if (tid == 0) {
        uint32_t _read_special_reg_4;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(_read_special_reg_4));
        int sm = (int)_read_special_reg_4;
        int entry = sm_table[sm];
        uint32_t _read_special_reg_5;
        asm("mov.u32 %0, %%locality_domain_id;" : "=r"(_read_special_reg_5));
        int hw_die = (int)_read_special_reg_5;
        int table_die = entry >> 20 & 15;
        int die_xor = table_die ^ hw_die;
        int die = table_die;
        int home = die & 1;
        claim[2] = home;
        claim[3] = 0;
        claim[4] = items0;
        claim[5] = items1;
        int most_0 = ((1 << chunk_shift) + 8) / 9;
        int per_chunk_0 = (most_0 + item_rows - 1) / item_rows;
        claim[7] = per_chunk_0;
        uint32_t _read_special_reg_6;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(_read_special_reg_6));
        int sm_0 = (int)_read_special_reg_6;
        int entry_0 = sm_table[sm_0];
        claim[2] = (entry_0 >> 20 ^ entry_0 >> 28) & 1;
    }
    #pragma unroll 1
    for (int trip = 0; trip < trips; trip++) {
        if (tid == 0) {
            int home_1 = claim[2];
            int visit = claim[3];
            int items0_0 = claim[4];
            int items1_0 = claim[5];
            int mine = -1;
            if (visit == 0) {
                unsigned int taken = 0;
                if (home_1 == 0) {
                    uint32_t _atomic_fetch_inc_7;
                    asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(_atomic_fetch_inc_7) : "l"(counters0), "r"(static_cast<uint32_t>((unsigned int)(items0_0 + num_bids - 1))) : "memory");
                    taken = _atomic_fetch_inc_7;
                } else {
                    uint32_t _atomic_fetch_inc_8;
                    asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(_atomic_fetch_inc_8) : "l"(counters1), "r"(static_cast<uint32_t>((unsigned int)(items1_0 + num_bids - 1))) : "memory");
                    taken = _atomic_fetch_inc_8;
                }
                mine = (int)taken;
            }
            int v = visit;
            int found = -1;
            if (v == 0) {
                if (mine < ((home_1 == 1) ? items1_0 : items0_0)) {
                    found = mine * 2 + home_1;
                } else {
                    v = 1;
                }
            }
            if (v == 1) {
                int other = home_1 ^ 1;
                unsigned int taken_1 = 0;
                if (other == 0) {
                    uint32_t _atomic_fetch_inc_9;
                    asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(_atomic_fetch_inc_9) : "l"(counters0), "r"(static_cast<uint32_t>((unsigned int)(items0_0 + num_bids - 1))) : "memory");
                    taken_1 = _atomic_fetch_inc_9;
                } else {
                    uint32_t _atomic_fetch_inc_10;
                    asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(_atomic_fetch_inc_10) : "l"(counters1), "r"(static_cast<uint32_t>((unsigned int)(items1_0 + num_bids - 1))) : "memory");
                    taken_1 = _atomic_fetch_inc_10;
                }
                int theirs = (int)taken_1;
                if (theirs < ((other == 1) ? items1_0 : items0_0)) {
                    found = theirs * 2 + other;
                } else {
                    v = 2;
                }
            }
            claim[3] = v;
            int lo = -1;
            int hi = 0;
            if (found >= 0) {
                int per_chunk_1 = claim[7];
                int item = found >> 1;
                int pair = item / per_chunk_1;
                int chunk = (found & 1 ^ first_die) + 2 * pair;
                int _max_11 = ((((chunk << chunk_shift) - first_slot + 8) / 9) > (0) ? (((chunk << chunk_shift) - first_slot + 8) / 9) : (0));
                int lo_0 = _max_11 + (item - pair * per_chunk_1) * item_rows;
                int _max_12 = ((((chunk + 1 << chunk_shift) - first_slot + 8) / 9) > (0) ? (((chunk + 1 << chunk_shift) - first_slot + 8) / 9) : (0));
                int bound = ((_max_12) < (rows) ? (_max_12) : (rows));
                lo = lo_0;
                int _min_13 = ((lo_0 + item_rows) < (bound) ? (lo_0 + item_rows) : (bound));
                hi = _min_13;
            }
            claim[0] = lo;
            claim[1] = hi;
        }
        __syncthreads();
        int lo_1;
        asm volatile("redux.sync.min.s32 %0, %1, 0xFFFFFFFF;" : "=r"(lo_1) : "r"(claim[0]));
        int hi_1;
        asm volatile("redux.sync.min.s32 %0, %1, 0xFFFFFFFF;" : "=r"(hi_1) : "r"(claim[1]));
        __syncthreads();
        if (lo_1 < 0) {
            break;
        }
        #pragma unroll 1
        for (int row = lo_1; row < hi_1; row++) {
            long long goff = (long long)row * gate_stride + col;
            long long uoff = (long long)row * up_stride + col;
            long long doff = (long long)row * dh_stride + col;
            long long goff_o = (long long)row * d_gate_stride + col;
            long long uoff_o = (long long)row * d_up_stride + col;
            float wv = w[row * weighted];
            float wr = ((weighted != 0) ? wv : 1.0f);
            float2 wr2 = make_float2(wr, wr);
            unsigned int gw[12];
            unsigned int uw[12];
            unsigned int dw[12];
            long long step_0 = 0ll;
            {
                uint4 _uv4_14 = *reinterpret_cast<const uint4*>(gate + (goff + step_0) + 0);
                gw[0 + 0] = _uv4_14.x;
                gw[0 + 1] = _uv4_14.y;
                gw[0 + 2] = _uv4_14.z;
                gw[0 + 3] = _uv4_14.w;
            }
            {
                uint4 _uv4_15 = *reinterpret_cast<const uint4*>(up + (uoff + step_0) + 0);
                uw[0 + 0] = _uv4_15.x;
                uw[0 + 1] = _uv4_15.y;
                uw[0 + 2] = _uv4_15.z;
                uw[0 + 3] = _uv4_15.w;
            }
            {
                uint4 _uv4_16 = *reinterpret_cast<const uint4*>(dh + (doff + step_0) + 0);
                dw[0 + 0] = _uv4_16.x;
                dw[0 + 1] = _uv4_16.y;
                dw[0 + 2] = _uv4_16.z;
                dw[0 + 3] = _uv4_16.w;
            }
            long long step_1 = 256ll;
            {
                uint4 _uv4_17 = *reinterpret_cast<const uint4*>(gate + (goff + step_1) + 0);
                gw[4 + 0] = _uv4_17.x;
                gw[4 + 1] = _uv4_17.y;
                gw[4 + 2] = _uv4_17.z;
                gw[4 + 3] = _uv4_17.w;
            }
            {
                uint4 _uv4_18 = *reinterpret_cast<const uint4*>(up + (uoff + step_1) + 0);
                uw[4 + 0] = _uv4_18.x;
                uw[4 + 1] = _uv4_18.y;
                uw[4 + 2] = _uv4_18.z;
                uw[4 + 3] = _uv4_18.w;
            }
            {
                uint4 _uv4_19 = *reinterpret_cast<const uint4*>(dh + (doff + step_1) + 0);
                dw[4 + 0] = _uv4_19.x;
                dw[4 + 1] = _uv4_19.y;
                dw[4 + 2] = _uv4_19.z;
                dw[4 + 3] = _uv4_19.w;
            }
            long long step_2 = 512ll;
            {
                uint4 _uv4_20 = *reinterpret_cast<const uint4*>(gate + (goff + step_2) + 0);
                gw[8 + 0] = _uv4_20.x;
                gw[8 + 1] = _uv4_20.y;
                gw[8 + 2] = _uv4_20.z;
                gw[8 + 3] = _uv4_20.w;
            }
            {
                uint4 _uv4_21 = *reinterpret_cast<const uint4*>(up + (uoff + step_2) + 0);
                uw[8 + 0] = _uv4_21.x;
                uw[8 + 1] = _uv4_21.y;
                uw[8 + 2] = _uv4_21.z;
                uw[8 + 3] = _uv4_21.w;
            }
            {
                uint4 _uv4_22 = *reinterpret_cast<const uint4*>(dh + (doff + step_2) + 0);
                dw[8 + 0] = _uv4_22.x;
                dw[8 + 1] = _uv4_22.y;
                dw[8 + 2] = _uv4_22.z;
                dw[8 + 3] = _uv4_22.w;
            }
            unsigned int dgw[12];
            unsigned int duw[12];
            float av[8];
            float2 chains = make_float2(0.0f, 0.0f);
            __nv_bfloat162 lowest_0 = __as_bf16x2(gw[0]);
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[1]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[2]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[3]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[4]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[5]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[6]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[7]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[8]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[9]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[10]));
            lowest_0 = __hmin2_nan(lowest_0, __as_bf16x2(gw[11]));
            float2 pair_1 = cake_bf16x2_to_f32x2(lowest_0);
            float lowest;
            asm("min.NaN.f32 %0, %1, %2;" : "=f"(lowest) : "f"(pair_1.x), "f"(pair_1.y));
            float _min_24;
            asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_24) : "f"(lowest), "f"(limit));
            int _warp_vote_23 = __all_sync(0xFFFFFFFF, _min_24 > -87.0f);
            if (_warp_vote_23 != 0) {
                float2 chains_0 = chains;
                float2 x_0 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[0]));
                float2 v_0 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[0]));
                float2 d_0 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[0]));
                float neg;
                asm("neg.f32 %0, %1;" : "=f"(neg) : "f"(limit));
                float _min_25;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_25) : "f"(x_0.x), "f"(limit));
                float _min_26;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_26) : "f"(x_0.y), "f"(limit));
                float2 gc = make_float2(_min_25, _min_26);
                float _min_28;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_28) : "f"(v_0.x), "f"(limit));
                float _max_27;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_27) : "f"(_min_28), "f"(neg));
                float _min_30;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_30) : "f"(v_0.y), "f"(limit));
                float _max_29;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_29) : "f"(_min_30), "f"(neg));
                float2 uc = make_float2(_max_27, _max_29);
                float2 _f32x2_mul_b_31 = make_float2(-1.442695f, -1.442695f);
                float2 t;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t) : "l"(*(const unsigned long long*)&gc), "l"(*(const unsigned long long*)&_f32x2_mul_b_31));
                float e0 = approx_exp2(t.x);
                float e1 = approx_exp2(t.y);
                float2 nd = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0, e1));
                float _rcp_32 = approx_rcp(-nd.x);
                float _rcp_33 = approx_rcp(-nd.y);
                float2 r = make_float2(_rcp_32, _rcp_33);
                float2 s = fma_f32x2_rn_noftz(r, fma_f32x2_rn_noftz(nd, r, make_float2(1.0f, 1.0f)), r);
                float2 dhw_0;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_0) : "l"(*(const unsigned long long*)&d_0), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_0 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc, s), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s), s);
                float2 ucm_0 = make_float2(((x_0.x <= limit) ? uc.x : 0.0f), ((x_0.y <= limit) ? uc.y : 0.0f));
                float2 silm_0 = make_float2(((uc.x == v_0.x) ? mul_f32x2_noftz(gc, s).x : 0.0f), ((uc.y == v_0.y) ? mul_f32x2_noftz(gc, s).y : 0.0f));
                dgw[0] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_0, ucm_0), dsilu_0)));
                duw[0] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_0, silm_0)));
                float2 _f32x2_mul_a_34 = mul_f32x2_noftz(gc, s);
                float2 a_0;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_34), "l"(*(const unsigned long long*)&uc));
                av[0] = a_0.x;
                av[1] = a_0.y;
                chains_0 = fma_f32x2_rn_noftz(d_0, a_0, chains_0);
                float2 x_1 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[1]));
                float2 v_1 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[1]));
                float2 d_1 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[1]));
                float neg_0;
                asm("neg.f32 %0, %1;" : "=f"(neg_0) : "f"(limit));
                float _min_35;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_35) : "f"(x_1.x), "f"(limit));
                float _min_36;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_36) : "f"(x_1.y), "f"(limit));
                float2 gc_0 = make_float2(_min_35, _min_36);
                float _min_38;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_38) : "f"(v_1.x), "f"(limit));
                float _max_37;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_37) : "f"(_min_38), "f"(neg_0));
                float _min_40;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_40) : "f"(v_1.y), "f"(limit));
                float _max_39;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_39) : "f"(_min_40), "f"(neg_0));
                float2 uc_0 = make_float2(_max_37, _max_39);
                float2 _f32x2_mul_b_41 = make_float2(-1.442695f, -1.442695f);
                float2 t_0;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_0) : "l"(*(const unsigned long long*)&gc_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_41));
                float e0_0 = approx_exp2(t_0.x);
                float e1_0 = approx_exp2(t_0.y);
                float2 nd_0 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_0, e1_0));
                float _rcp_42 = approx_rcp(-nd_0.x);
                float _rcp_43 = approx_rcp(-nd_0.y);
                float2 r_0 = make_float2(_rcp_42, _rcp_43);
                float2 s_0 = fma_f32x2_rn_noftz(r_0, fma_f32x2_rn_noftz(nd_0, r_0, make_float2(1.0f, 1.0f)), r_0);
                float2 dhw_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_1) : "l"(*(const unsigned long long*)&d_1), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_1 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_0, s_0), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_0), s_0);
                float2 ucm_1 = make_float2(((x_1.x <= limit) ? uc_0.x : 0.0f), ((x_1.y <= limit) ? uc_0.y : 0.0f));
                float2 silm_1 = make_float2(((uc_0.x == v_1.x) ? mul_f32x2_noftz(gc_0, s_0).x : 0.0f), ((uc_0.y == v_1.y) ? mul_f32x2_noftz(gc_0, s_0).y : 0.0f));
                dgw[1] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_1, ucm_1), dsilu_1)));
                duw[1] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_1, silm_1)));
                float2 _f32x2_mul_a_44 = mul_f32x2_noftz(gc_0, s_0);
                float2 a_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_44), "l"(*(const unsigned long long*)&uc_0));
                av[2] = a_1.x;
                av[3] = a_1.y;
                chains_0 = fma_f32x2_rn_noftz(d_1, a_1, chains_0);
                float2 x_2 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[2]));
                float2 v_2 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[2]));
                float2 d_2 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[2]));
                float neg_1;
                asm("neg.f32 %0, %1;" : "=f"(neg_1) : "f"(limit));
                float _min_45;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_45) : "f"(x_2.x), "f"(limit));
                float _min_46;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_46) : "f"(x_2.y), "f"(limit));
                float2 gc_1 = make_float2(_min_45, _min_46);
                float _min_48;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_48) : "f"(v_2.x), "f"(limit));
                float _max_47;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_47) : "f"(_min_48), "f"(neg_1));
                float _min_50;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_50) : "f"(v_2.y), "f"(limit));
                float _max_49;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_49) : "f"(_min_50), "f"(neg_1));
                float2 uc_1 = make_float2(_max_47, _max_49);
                float2 _f32x2_mul_b_51 = make_float2(-1.442695f, -1.442695f);
                float2 t_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_1) : "l"(*(const unsigned long long*)&gc_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_51));
                float e0_1 = approx_exp2(t_1.x);
                float e1_1 = approx_exp2(t_1.y);
                float2 nd_1 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_1, e1_1));
                float _rcp_52 = approx_rcp(-nd_1.x);
                float _rcp_53 = approx_rcp(-nd_1.y);
                float2 r_1 = make_float2(_rcp_52, _rcp_53);
                float2 s_1 = fma_f32x2_rn_noftz(r_1, fma_f32x2_rn_noftz(nd_1, r_1, make_float2(1.0f, 1.0f)), r_1);
                float2 dhw_2;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_2) : "l"(*(const unsigned long long*)&d_2), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_2 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_1, s_1), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_1), s_1);
                float2 ucm_2 = make_float2(((x_2.x <= limit) ? uc_1.x : 0.0f), ((x_2.y <= limit) ? uc_1.y : 0.0f));
                float2 silm_2 = make_float2(((uc_1.x == v_2.x) ? mul_f32x2_noftz(gc_1, s_1).x : 0.0f), ((uc_1.y == v_2.y) ? mul_f32x2_noftz(gc_1, s_1).y : 0.0f));
                dgw[2] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_2, ucm_2), dsilu_2)));
                duw[2] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_2, silm_2)));
                float2 _f32x2_mul_a_54 = mul_f32x2_noftz(gc_1, s_1);
                float2 a_2;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_54), "l"(*(const unsigned long long*)&uc_1));
                av[4] = a_2.x;
                av[5] = a_2.y;
                chains_0 = fma_f32x2_rn_noftz(d_2, a_2, chains_0);
                float2 x_3 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[3]));
                float2 v_3 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[3]));
                float2 d_3 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[3]));
                float neg_2;
                asm("neg.f32 %0, %1;" : "=f"(neg_2) : "f"(limit));
                float _min_55;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_55) : "f"(x_3.x), "f"(limit));
                float _min_56;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_56) : "f"(x_3.y), "f"(limit));
                float2 gc_2 = make_float2(_min_55, _min_56);
                float _min_58;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_58) : "f"(v_3.x), "f"(limit));
                float _max_57;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_57) : "f"(_min_58), "f"(neg_2));
                float _min_60;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_60) : "f"(v_3.y), "f"(limit));
                float _max_59;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_59) : "f"(_min_60), "f"(neg_2));
                float2 uc_2 = make_float2(_max_57, _max_59);
                float2 _f32x2_mul_b_61 = make_float2(-1.442695f, -1.442695f);
                float2 t_2;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_2) : "l"(*(const unsigned long long*)&gc_2), "l"(*(const unsigned long long*)&_f32x2_mul_b_61));
                float e0_2 = approx_exp2(t_2.x);
                float e1_2 = approx_exp2(t_2.y);
                float2 nd_2 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_2, e1_2));
                float _rcp_62 = approx_rcp(-nd_2.x);
                float _rcp_63 = approx_rcp(-nd_2.y);
                float2 r_2 = make_float2(_rcp_62, _rcp_63);
                float2 s_2 = fma_f32x2_rn_noftz(r_2, fma_f32x2_rn_noftz(nd_2, r_2, make_float2(1.0f, 1.0f)), r_2);
                float2 dhw_3;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_3) : "l"(*(const unsigned long long*)&d_3), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_3 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_2, s_2), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_2), s_2);
                float2 ucm_3 = make_float2(((x_3.x <= limit) ? uc_2.x : 0.0f), ((x_3.y <= limit) ? uc_2.y : 0.0f));
                float2 silm_3 = make_float2(((uc_2.x == v_3.x) ? mul_f32x2_noftz(gc_2, s_2).x : 0.0f), ((uc_2.y == v_3.y) ? mul_f32x2_noftz(gc_2, s_2).y : 0.0f));
                dgw[3] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_3, ucm_3), dsilu_3)));
                duw[3] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_3, silm_3)));
                float2 _f32x2_mul_a_64 = mul_f32x2_noftz(gc_2, s_2);
                float2 a_3;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_64), "l"(*(const unsigned long long*)&uc_2));
                av[6] = a_3.x;
                av[7] = a_3.y;
                chains_0 = fma_f32x2_rn_noftz(d_3, a_3, chains_0);
                chains = chains_0;
            } else {
                float2 chains_1 = chains;
                float2 x_4 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[0]));
                float2 v_4 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[0]));
                float2 d_4 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[0]));
                float neg_3;
                asm("neg.f32 %0, %1;" : "=f"(neg_3) : "f"(limit));
                float _min_65;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_65) : "f"(x_4.x), "f"(limit));
                float _min_66;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_66) : "f"(x_4.y), "f"(limit));
                float2 gc_3 = make_float2(_min_65, _min_66);
                float _min_68;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_68) : "f"(v_4.x), "f"(limit));
                float _max_67;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_67) : "f"(_min_68), "f"(neg_3));
                float _min_70;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_70) : "f"(v_4.y), "f"(limit));
                float _max_69;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_69) : "f"(_min_70), "f"(neg_3));
                float2 uc_3 = make_float2(_max_67, _max_69);
                float2 _f32x2_mul_b_71 = make_float2(-1.442695f, -1.442695f);
                float2 t_3;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_3) : "l"(*(const unsigned long long*)&gc_3), "l"(*(const unsigned long long*)&_f32x2_mul_b_71));
                float _sub_72;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_72) : "f"(t_3.x), "f"(126.0f));
                float u = ((t_3.x > 126.0f) ? _sub_72 : t_3.x);
                float z = approx_exp2(u);
                float _fma_73;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_73) : "f"(z), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn = ((t_3.x > 126.0f) ? z : _fma_73);
                float r_3 = approx_rcp(dn);
                float _fma_74;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_74) : "f"(-dn), "f"(r_3), "f"(1.0f));
                float q;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q) : "f"(r_3), "f"(_fma_74), "f"(r_3));
                float _sub_75;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_75) : "f"(t_3.y), "f"(126.0f));
                float u_0 = ((t_3.y > 126.0f) ? _sub_75 : t_3.y);
                float z_0 = approx_exp2(u_0);
                float _fma_76;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_76) : "f"(z_0), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_0 = ((t_3.y > 126.0f) ? z_0 : _fma_76);
                float r_3_1 = approx_rcp(dn_0);
                float _fma_77;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_77) : "f"(-dn_0), "f"(r_3_1), "f"(1.0f));
                float q_0;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_0) : "f"(r_3_1), "f"(_fma_77), "f"(r_3_1));
                float _fma_78;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_78) : "f"(q), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_79;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_79) : "f"(q_0), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_3 = make_float2(_fma_78, _fma_79);
                float2 dhw_4;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_4) : "l"(*(const unsigned long long*)&d_4), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_4 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_3, s_3), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_3), s_3);
                float2 ucm_4 = make_float2(((x_4.x <= limit) ? uc_3.x : 0.0f), ((x_4.y <= limit) ? uc_3.y : 0.0f));
                float2 silm_4 = make_float2(((uc_3.x == v_4.x) ? mul_f32x2_noftz(gc_3, s_3).x : 0.0f), ((uc_3.y == v_4.y) ? mul_f32x2_noftz(gc_3, s_3).y : 0.0f));
                dgw[0] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_4, ucm_4), dsilu_4)));
                duw[0] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_4, silm_4)));
                float2 _f32x2_mul_a_80 = mul_f32x2_noftz(gc_3, s_3);
                float2 a_4;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_80), "l"(*(const unsigned long long*)&uc_3));
                av[0] = a_4.x;
                av[1] = a_4.y;
                chains_1 = fma_f32x2_rn_noftz(d_4, a_4, chains_1);
                float2 x_5 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[1]));
                float2 v_5 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[1]));
                float2 d_5 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[1]));
                float neg_3_1;
                asm("neg.f32 %0, %1;" : "=f"(neg_3_1) : "f"(limit));
                float _min_81;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_81) : "f"(x_5.x), "f"(limit));
                float _min_82;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_82) : "f"(x_5.y), "f"(limit));
                float2 gc_3_1 = make_float2(_min_81, _min_82);
                float _min_84;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_84) : "f"(v_5.x), "f"(limit));
                float _max_83;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_83) : "f"(_min_84), "f"(neg_3_1));
                float _min_86;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_86) : "f"(v_5.y), "f"(limit));
                float _max_85;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_85) : "f"(_min_86), "f"(neg_3_1));
                float2 uc_3_1 = make_float2(_max_83, _max_85);
                float2 _f32x2_mul_b_87 = make_float2(-1.442695f, -1.442695f);
                float2 t_3_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_3_1) : "l"(*(const unsigned long long*)&gc_3_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_87));
                float _sub_88;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_88) : "f"(t_3_1.x), "f"(126.0f));
                float u_1 = ((t_3_1.x > 126.0f) ? _sub_88 : t_3_1.x);
                float z_1 = approx_exp2(u_1);
                float _fma_89;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_89) : "f"(z_1), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_1 = ((t_3_1.x > 126.0f) ? z_1 : _fma_89);
                float r_4 = approx_rcp(dn_1);
                float _fma_90;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_90) : "f"(-dn_1), "f"(r_4), "f"(1.0f));
                float q_1;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_1) : "f"(r_4), "f"(_fma_90), "f"(r_4));
                float _sub_91;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_91) : "f"(t_3_1.y), "f"(126.0f));
                float u_2 = ((t_3_1.y > 126.0f) ? _sub_91 : t_3_1.y);
                float z_2 = approx_exp2(u_2);
                float _fma_92;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_92) : "f"(z_2), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_2 = ((t_3_1.y > 126.0f) ? z_2 : _fma_92);
                float r_5 = approx_rcp(dn_2);
                float _fma_93;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_93) : "f"(-dn_2), "f"(r_5), "f"(1.0f));
                float q_2;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_2) : "f"(r_5), "f"(_fma_93), "f"(r_5));
                float _fma_94;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_94) : "f"(q_1), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_95;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_95) : "f"(q_2), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_3_1 = make_float2(_fma_94, _fma_95);
                float2 dhw_5;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_5) : "l"(*(const unsigned long long*)&d_5), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_5 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_3_1, s_3_1), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_3_1), s_3_1);
                float2 ucm_5 = make_float2(((x_5.x <= limit) ? uc_3_1.x : 0.0f), ((x_5.y <= limit) ? uc_3_1.y : 0.0f));
                float2 silm_5 = make_float2(((uc_3_1.x == v_5.x) ? mul_f32x2_noftz(gc_3_1, s_3_1).x : 0.0f), ((uc_3_1.y == v_5.y) ? mul_f32x2_noftz(gc_3_1, s_3_1).y : 0.0f));
                dgw[1] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_5, ucm_5), dsilu_5)));
                duw[1] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_5, silm_5)));
                float2 _f32x2_mul_a_96 = mul_f32x2_noftz(gc_3_1, s_3_1);
                float2 a_5;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_96), "l"(*(const unsigned long long*)&uc_3_1));
                av[2] = a_5.x;
                av[3] = a_5.y;
                chains_1 = fma_f32x2_rn_noftz(d_5, a_5, chains_1);
                float2 x_6 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[2]));
                float2 v_6 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[2]));
                float2 d_6 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[2]));
                float neg_4;
                asm("neg.f32 %0, %1;" : "=f"(neg_4) : "f"(limit));
                float _min_97;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_97) : "f"(x_6.x), "f"(limit));
                float _min_98;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_98) : "f"(x_6.y), "f"(limit));
                float2 gc_4 = make_float2(_min_97, _min_98);
                float _min_100;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_100) : "f"(v_6.x), "f"(limit));
                float _max_99;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_99) : "f"(_min_100), "f"(neg_4));
                float _min_102;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_102) : "f"(v_6.y), "f"(limit));
                float _max_101;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_101) : "f"(_min_102), "f"(neg_4));
                float2 uc_4 = make_float2(_max_99, _max_101);
                float2 _f32x2_mul_b_103 = make_float2(-1.442695f, -1.442695f);
                float2 t_4;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_4) : "l"(*(const unsigned long long*)&gc_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_103));
                float _sub_104;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_104) : "f"(t_4.x), "f"(126.0f));
                float u_3 = ((t_4.x > 126.0f) ? _sub_104 : t_4.x);
                float z_3 = approx_exp2(u_3);
                float _fma_105;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_105) : "f"(z_3), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_3 = ((t_4.x > 126.0f) ? z_3 : _fma_105);
                float r_6 = approx_rcp(dn_3);
                float _fma_106;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_106) : "f"(-dn_3), "f"(r_6), "f"(1.0f));
                float q_3;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_3) : "f"(r_6), "f"(_fma_106), "f"(r_6));
                float _sub_107;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_107) : "f"(t_4.y), "f"(126.0f));
                float u_4 = ((t_4.y > 126.0f) ? _sub_107 : t_4.y);
                float z_4 = approx_exp2(u_4);
                float _fma_108;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_108) : "f"(z_4), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_4 = ((t_4.y > 126.0f) ? z_4 : _fma_108);
                float r_7 = approx_rcp(dn_4);
                float _fma_109;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_109) : "f"(-dn_4), "f"(r_7), "f"(1.0f));
                float q_4;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_4) : "f"(r_7), "f"(_fma_109), "f"(r_7));
                float _fma_110;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_110) : "f"(q_3), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_111;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_111) : "f"(q_4), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_4 = make_float2(_fma_110, _fma_111);
                float2 dhw_6;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_6) : "l"(*(const unsigned long long*)&d_6), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_6 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_4, s_4), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_4), s_4);
                float2 ucm_6 = make_float2(((x_6.x <= limit) ? uc_4.x : 0.0f), ((x_6.y <= limit) ? uc_4.y : 0.0f));
                float2 silm_6 = make_float2(((uc_4.x == v_6.x) ? mul_f32x2_noftz(gc_4, s_4).x : 0.0f), ((uc_4.y == v_6.y) ? mul_f32x2_noftz(gc_4, s_4).y : 0.0f));
                dgw[2] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_6, ucm_6), dsilu_6)));
                duw[2] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_6, silm_6)));
                float2 _f32x2_mul_a_112 = mul_f32x2_noftz(gc_4, s_4);
                float2 a_6;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_112), "l"(*(const unsigned long long*)&uc_4));
                av[4] = a_6.x;
                av[5] = a_6.y;
                chains_1 = fma_f32x2_rn_noftz(d_6, a_6, chains_1);
                float2 x_7 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[3]));
                float2 v_7 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[3]));
                float2 d_7 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[3]));
                float neg_5;
                asm("neg.f32 %0, %1;" : "=f"(neg_5) : "f"(limit));
                float _min_113;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_113) : "f"(x_7.x), "f"(limit));
                float _min_114;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_114) : "f"(x_7.y), "f"(limit));
                float2 gc_5 = make_float2(_min_113, _min_114);
                float _min_116;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_116) : "f"(v_7.x), "f"(limit));
                float _max_115;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_115) : "f"(_min_116), "f"(neg_5));
                float _min_118;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_118) : "f"(v_7.y), "f"(limit));
                float _max_117;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_117) : "f"(_min_118), "f"(neg_5));
                float2 uc_5 = make_float2(_max_115, _max_117);
                float2 _f32x2_mul_b_119 = make_float2(-1.442695f, -1.442695f);
                float2 t_5;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_5) : "l"(*(const unsigned long long*)&gc_5), "l"(*(const unsigned long long*)&_f32x2_mul_b_119));
                float _sub_120;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_120) : "f"(t_5.x), "f"(126.0f));
                float u_5 = ((t_5.x > 126.0f) ? _sub_120 : t_5.x);
                float z_5 = approx_exp2(u_5);
                float _fma_121;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_121) : "f"(z_5), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_5 = ((t_5.x > 126.0f) ? z_5 : _fma_121);
                float r_8 = approx_rcp(dn_5);
                float _fma_122;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_122) : "f"(-dn_5), "f"(r_8), "f"(1.0f));
                float q_5;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_5) : "f"(r_8), "f"(_fma_122), "f"(r_8));
                float _sub_123;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_123) : "f"(t_5.y), "f"(126.0f));
                float u_6 = ((t_5.y > 126.0f) ? _sub_123 : t_5.y);
                float z_6 = approx_exp2(u_6);
                float _fma_124;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_124) : "f"(z_6), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_6 = ((t_5.y > 126.0f) ? z_6 : _fma_124);
                float r_9 = approx_rcp(dn_6);
                float _fma_125;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_125) : "f"(-dn_6), "f"(r_9), "f"(1.0f));
                float q_6;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_6) : "f"(r_9), "f"(_fma_125), "f"(r_9));
                float _fma_126;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_126) : "f"(q_5), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_127;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_127) : "f"(q_6), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_5 = make_float2(_fma_126, _fma_127);
                float2 dhw_7;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_7) : "l"(*(const unsigned long long*)&d_7), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_7 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_5, s_5), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_5), s_5);
                float2 ucm_7 = make_float2(((x_7.x <= limit) ? uc_5.x : 0.0f), ((x_7.y <= limit) ? uc_5.y : 0.0f));
                float2 silm_7 = make_float2(((uc_5.x == v_7.x) ? mul_f32x2_noftz(gc_5, s_5).x : 0.0f), ((uc_5.y == v_7.y) ? mul_f32x2_noftz(gc_5, s_5).y : 0.0f));
                dgw[3] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_7, ucm_7), dsilu_7)));
                duw[3] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_7, silm_7)));
                float2 _f32x2_mul_a_128 = mul_f32x2_noftz(gc_5, s_5);
                float2 a_7;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_128), "l"(*(const unsigned long long*)&uc_5));
                av[6] = a_7.x;
                av[7] = a_7.y;
                chains_1 = fma_f32x2_rn_noftz(d_7, a_7, chains_1);
                chains = chains_1;
            }
            long long put_0 = 0ll;
            reinterpret_cast<int4*>(d_gate + (goff_o + put_0))[0] = reinterpret_cast<int4*>(dgw)[0];
            reinterpret_cast<int4*>(d_up + (uoff_o + put_0))[0] = reinterpret_cast<int4*>(duw)[0];
            if (run > 0) {
                unsigned int at_0 = lane_addr + (unsigned int)(1536 * ((run - 1) * 3));
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(at_0), "r"(dw[0]), "r"(dw[1]), "r"(dw[2]), "r"(dw[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(at_0 + 512), "r"(__as_u32(av[0])), "r"(__as_u32(av[1])), "r"(__as_u32(av[2])), "r"(__as_u32(av[3])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(at_0 + 1024), "r"(__as_u32(av[4])), "r"(__as_u32(av[5])), "r"(__as_u32(av[6])), "r"(__as_u32(av[7])) : "memory");
            }
            float _min_130;
            asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_130) : "f"(lowest), "f"(limit));
            int _warp_vote_129 = __all_sync(0xFFFFFFFF, _min_130 > -87.0f);
            if (_warp_vote_129 != 0) {
                float2 chains_2 = chains;
                float2 x_8 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4]));
                float2 v_8 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[4]));
                float2 d_8 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[4]));
                float neg_6;
                asm("neg.f32 %0, %1;" : "=f"(neg_6) : "f"(limit));
                float _min_131;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_131) : "f"(x_8.x), "f"(limit));
                float _min_132;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_132) : "f"(x_8.y), "f"(limit));
                float2 gc_6 = make_float2(_min_131, _min_132);
                float _min_134;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_134) : "f"(v_8.x), "f"(limit));
                float _max_133;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_133) : "f"(_min_134), "f"(neg_6));
                float _min_136;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_136) : "f"(v_8.y), "f"(limit));
                float _max_135;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_135) : "f"(_min_136), "f"(neg_6));
                float2 uc_6 = make_float2(_max_133, _max_135);
                float2 _f32x2_mul_b_137 = make_float2(-1.442695f, -1.442695f);
                float2 t_6;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_6) : "l"(*(const unsigned long long*)&gc_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_137));
                float e0_3 = approx_exp2(t_6.x);
                float e1_3 = approx_exp2(t_6.y);
                float2 nd_3 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_3, e1_3));
                float _rcp_138 = approx_rcp(-nd_3.x);
                float _rcp_139 = approx_rcp(-nd_3.y);
                float2 r_10 = make_float2(_rcp_138, _rcp_139);
                float2 s_6 = fma_f32x2_rn_noftz(r_10, fma_f32x2_rn_noftz(nd_3, r_10, make_float2(1.0f, 1.0f)), r_10);
                float2 dhw_8;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_8) : "l"(*(const unsigned long long*)&d_8), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_8 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_6, s_6), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_6), s_6);
                float2 ucm_8 = make_float2(((x_8.x <= limit) ? uc_6.x : 0.0f), ((x_8.y <= limit) ? uc_6.y : 0.0f));
                float2 silm_8 = make_float2(((uc_6.x == v_8.x) ? mul_f32x2_noftz(gc_6, s_6).x : 0.0f), ((uc_6.y == v_8.y) ? mul_f32x2_noftz(gc_6, s_6).y : 0.0f));
                dgw[4] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_8, ucm_8), dsilu_8)));
                duw[4] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_8, silm_8)));
                float2 _f32x2_mul_a_140 = mul_f32x2_noftz(gc_6, s_6);
                float2 a_8;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_140), "l"(*(const unsigned long long*)&uc_6));
                av[0] = a_8.x;
                av[1] = a_8.y;
                chains_2 = fma_f32x2_rn_noftz(d_8, a_8, chains_2);
                float2 x_9 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[5]));
                float2 v_9 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[5]));
                float2 d_9 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[5]));
                float neg_6_1;
                asm("neg.f32 %0, %1;" : "=f"(neg_6_1) : "f"(limit));
                float _min_141;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_141) : "f"(x_9.x), "f"(limit));
                float _min_142;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_142) : "f"(x_9.y), "f"(limit));
                float2 gc_6_1 = make_float2(_min_141, _min_142);
                float _min_144;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_144) : "f"(v_9.x), "f"(limit));
                float _max_143;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_143) : "f"(_min_144), "f"(neg_6_1));
                float _min_146;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_146) : "f"(v_9.y), "f"(limit));
                float _max_145;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_145) : "f"(_min_146), "f"(neg_6_1));
                float2 uc_6_1 = make_float2(_max_143, _max_145);
                float2 _f32x2_mul_b_147 = make_float2(-1.442695f, -1.442695f);
                float2 t_6_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_6_1) : "l"(*(const unsigned long long*)&gc_6_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_147));
                float e0_3_1 = approx_exp2(t_6_1.x);
                float e1_3_1 = approx_exp2(t_6_1.y);
                float2 nd_3_1 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_3_1, e1_3_1));
                float _rcp_148 = approx_rcp(-nd_3_1.x);
                float _rcp_149 = approx_rcp(-nd_3_1.y);
                float2 r_10_1 = make_float2(_rcp_148, _rcp_149);
                float2 s_6_1 = fma_f32x2_rn_noftz(r_10_1, fma_f32x2_rn_noftz(nd_3_1, r_10_1, make_float2(1.0f, 1.0f)), r_10_1);
                float2 dhw_9;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_9) : "l"(*(const unsigned long long*)&d_9), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_9 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_6_1, s_6_1), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_6_1), s_6_1);
                float2 ucm_9 = make_float2(((x_9.x <= limit) ? uc_6_1.x : 0.0f), ((x_9.y <= limit) ? uc_6_1.y : 0.0f));
                float2 silm_9 = make_float2(((uc_6_1.x == v_9.x) ? mul_f32x2_noftz(gc_6_1, s_6_1).x : 0.0f), ((uc_6_1.y == v_9.y) ? mul_f32x2_noftz(gc_6_1, s_6_1).y : 0.0f));
                dgw[5] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_9, ucm_9), dsilu_9)));
                duw[5] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_9, silm_9)));
                float2 _f32x2_mul_a_150 = mul_f32x2_noftz(gc_6_1, s_6_1);
                float2 a_9;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_150), "l"(*(const unsigned long long*)&uc_6_1));
                av[2] = a_9.x;
                av[3] = a_9.y;
                chains_2 = fma_f32x2_rn_noftz(d_9, a_9, chains_2);
                float2 x_10 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[6]));
                float2 v_10 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[6]));
                float2 d_10 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[6]));
                float neg_7;
                asm("neg.f32 %0, %1;" : "=f"(neg_7) : "f"(limit));
                float _min_151;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_151) : "f"(x_10.x), "f"(limit));
                float _min_152;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_152) : "f"(x_10.y), "f"(limit));
                float2 gc_7 = make_float2(_min_151, _min_152);
                float _min_154;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_154) : "f"(v_10.x), "f"(limit));
                float _max_153;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_153) : "f"(_min_154), "f"(neg_7));
                float _min_156;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_156) : "f"(v_10.y), "f"(limit));
                float _max_155;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_155) : "f"(_min_156), "f"(neg_7));
                float2 uc_7 = make_float2(_max_153, _max_155);
                float2 _f32x2_mul_b_157 = make_float2(-1.442695f, -1.442695f);
                float2 t_7;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_7) : "l"(*(const unsigned long long*)&gc_7), "l"(*(const unsigned long long*)&_f32x2_mul_b_157));
                float e0_4 = approx_exp2(t_7.x);
                float e1_4 = approx_exp2(t_7.y);
                float2 nd_4 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_4, e1_4));
                float _rcp_158 = approx_rcp(-nd_4.x);
                float _rcp_159 = approx_rcp(-nd_4.y);
                float2 r_11 = make_float2(_rcp_158, _rcp_159);
                float2 s_7 = fma_f32x2_rn_noftz(r_11, fma_f32x2_rn_noftz(nd_4, r_11, make_float2(1.0f, 1.0f)), r_11);
                float2 dhw_10;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_10) : "l"(*(const unsigned long long*)&d_10), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_10 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_7, s_7), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_7), s_7);
                float2 ucm_10 = make_float2(((x_10.x <= limit) ? uc_7.x : 0.0f), ((x_10.y <= limit) ? uc_7.y : 0.0f));
                float2 silm_10 = make_float2(((uc_7.x == v_10.x) ? mul_f32x2_noftz(gc_7, s_7).x : 0.0f), ((uc_7.y == v_10.y) ? mul_f32x2_noftz(gc_7, s_7).y : 0.0f));
                dgw[6] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_10, ucm_10), dsilu_10)));
                duw[6] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_10, silm_10)));
                float2 _f32x2_mul_a_160 = mul_f32x2_noftz(gc_7, s_7);
                float2 a_10;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_160), "l"(*(const unsigned long long*)&uc_7));
                av[4] = a_10.x;
                av[5] = a_10.y;
                chains_2 = fma_f32x2_rn_noftz(d_10, a_10, chains_2);
                float2 x_11 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[7]));
                float2 v_11 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[7]));
                float2 d_11 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[7]));
                float neg_8;
                asm("neg.f32 %0, %1;" : "=f"(neg_8) : "f"(limit));
                float _min_161;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_161) : "f"(x_11.x), "f"(limit));
                float _min_162;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_162) : "f"(x_11.y), "f"(limit));
                float2 gc_8 = make_float2(_min_161, _min_162);
                float _min_164;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_164) : "f"(v_11.x), "f"(limit));
                float _max_163;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_163) : "f"(_min_164), "f"(neg_8));
                float _min_166;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_166) : "f"(v_11.y), "f"(limit));
                float _max_165;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_165) : "f"(_min_166), "f"(neg_8));
                float2 uc_8 = make_float2(_max_163, _max_165);
                float2 _f32x2_mul_b_167 = make_float2(-1.442695f, -1.442695f);
                float2 t_8;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_8) : "l"(*(const unsigned long long*)&gc_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_167));
                float e0_5 = approx_exp2(t_8.x);
                float e1_5 = approx_exp2(t_8.y);
                float2 nd_5 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_5, e1_5));
                float _rcp_168 = approx_rcp(-nd_5.x);
                float _rcp_169 = approx_rcp(-nd_5.y);
                float2 r_12 = make_float2(_rcp_168, _rcp_169);
                float2 s_8 = fma_f32x2_rn_noftz(r_12, fma_f32x2_rn_noftz(nd_5, r_12, make_float2(1.0f, 1.0f)), r_12);
                float2 dhw_11;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_11) : "l"(*(const unsigned long long*)&d_11), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_11 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_8, s_8), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_8), s_8);
                float2 ucm_11 = make_float2(((x_11.x <= limit) ? uc_8.x : 0.0f), ((x_11.y <= limit) ? uc_8.y : 0.0f));
                float2 silm_11 = make_float2(((uc_8.x == v_11.x) ? mul_f32x2_noftz(gc_8, s_8).x : 0.0f), ((uc_8.y == v_11.y) ? mul_f32x2_noftz(gc_8, s_8).y : 0.0f));
                dgw[7] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_11, ucm_11), dsilu_11)));
                duw[7] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_11, silm_11)));
                float2 _f32x2_mul_a_170 = mul_f32x2_noftz(gc_8, s_8);
                float2 a_11;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_170), "l"(*(const unsigned long long*)&uc_8));
                av[6] = a_11.x;
                av[7] = a_11.y;
                chains_2 = fma_f32x2_rn_noftz(d_11, a_11, chains_2);
                chains = chains_2;
            } else {
                float2 chains_3 = chains;
                float2 x_12 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[4]));
                float2 v_12 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[4]));
                float2 d_12 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[4]));
                float neg_9;
                asm("neg.f32 %0, %1;" : "=f"(neg_9) : "f"(limit));
                float _min_171;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_171) : "f"(x_12.x), "f"(limit));
                float _min_172;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_172) : "f"(x_12.y), "f"(limit));
                float2 gc_9 = make_float2(_min_171, _min_172);
                float _min_174;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_174) : "f"(v_12.x), "f"(limit));
                float _max_173;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_173) : "f"(_min_174), "f"(neg_9));
                float _min_176;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_176) : "f"(v_12.y), "f"(limit));
                float _max_175;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_175) : "f"(_min_176), "f"(neg_9));
                float2 uc_9 = make_float2(_max_173, _max_175);
                float2 _f32x2_mul_b_177 = make_float2(-1.442695f, -1.442695f);
                float2 t_9;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_9) : "l"(*(const unsigned long long*)&gc_9), "l"(*(const unsigned long long*)&_f32x2_mul_b_177));
                float _sub_178;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_178) : "f"(t_9.x), "f"(126.0f));
                float u_7 = ((t_9.x > 126.0f) ? _sub_178 : t_9.x);
                float z_7 = approx_exp2(u_7);
                float _fma_179;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_179) : "f"(z_7), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_7 = ((t_9.x > 126.0f) ? z_7 : _fma_179);
                float r_13 = approx_rcp(dn_7);
                float _fma_180;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_180) : "f"(-dn_7), "f"(r_13), "f"(1.0f));
                float q_7;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_7) : "f"(r_13), "f"(_fma_180), "f"(r_13));
                float _sub_181;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_181) : "f"(t_9.y), "f"(126.0f));
                float u_7_1 = ((t_9.y > 126.0f) ? _sub_181 : t_9.y);
                float z_7_1 = approx_exp2(u_7_1);
                float _fma_182;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_182) : "f"(z_7_1), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_7_1 = ((t_9.y > 126.0f) ? z_7_1 : _fma_182);
                float r_13_1 = approx_rcp(dn_7_1);
                float _fma_183;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_183) : "f"(-dn_7_1), "f"(r_13_1), "f"(1.0f));
                float q_7_1;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_7_1) : "f"(r_13_1), "f"(_fma_183), "f"(r_13_1));
                float _fma_184;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_184) : "f"(q_7), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_185;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_185) : "f"(q_7_1), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_9 = make_float2(_fma_184, _fma_185);
                float2 dhw_12;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_12) : "l"(*(const unsigned long long*)&d_12), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_12 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_9, s_9), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_9), s_9);
                float2 ucm_12 = make_float2(((x_12.x <= limit) ? uc_9.x : 0.0f), ((x_12.y <= limit) ? uc_9.y : 0.0f));
                float2 silm_12 = make_float2(((uc_9.x == v_12.x) ? mul_f32x2_noftz(gc_9, s_9).x : 0.0f), ((uc_9.y == v_12.y) ? mul_f32x2_noftz(gc_9, s_9).y : 0.0f));
                dgw[4] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_12, ucm_12), dsilu_12)));
                duw[4] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_12, silm_12)));
                float2 _f32x2_mul_a_186 = mul_f32x2_noftz(gc_9, s_9);
                float2 a_12;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_186), "l"(*(const unsigned long long*)&uc_9));
                av[0] = a_12.x;
                av[1] = a_12.y;
                chains_3 = fma_f32x2_rn_noftz(d_12, a_12, chains_3);
                float2 x_13 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[5]));
                float2 v_13 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[5]));
                float2 d_13 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[5]));
                float neg_9_1;
                asm("neg.f32 %0, %1;" : "=f"(neg_9_1) : "f"(limit));
                float _min_187;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_187) : "f"(x_13.x), "f"(limit));
                float _min_188;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_188) : "f"(x_13.y), "f"(limit));
                float2 gc_9_1 = make_float2(_min_187, _min_188);
                float _min_190;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_190) : "f"(v_13.x), "f"(limit));
                float _max_189;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_189) : "f"(_min_190), "f"(neg_9_1));
                float _min_192;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_192) : "f"(v_13.y), "f"(limit));
                float _max_191;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_191) : "f"(_min_192), "f"(neg_9_1));
                float2 uc_9_1 = make_float2(_max_189, _max_191);
                float2 _f32x2_mul_b_193 = make_float2(-1.442695f, -1.442695f);
                float2 t_9_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_9_1) : "l"(*(const unsigned long long*)&gc_9_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_193));
                float _sub_194;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_194) : "f"(t_9_1.x), "f"(126.0f));
                float u_8 = ((t_9_1.x > 126.0f) ? _sub_194 : t_9_1.x);
                float z_8 = approx_exp2(u_8);
                float _fma_195;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_195) : "f"(z_8), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_8 = ((t_9_1.x > 126.0f) ? z_8 : _fma_195);
                float r_14 = approx_rcp(dn_8);
                float _fma_196;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_196) : "f"(-dn_8), "f"(r_14), "f"(1.0f));
                float q_8;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_8) : "f"(r_14), "f"(_fma_196), "f"(r_14));
                float _sub_197;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_197) : "f"(t_9_1.y), "f"(126.0f));
                float u_9 = ((t_9_1.y > 126.0f) ? _sub_197 : t_9_1.y);
                float z_9 = approx_exp2(u_9);
                float _fma_198;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_198) : "f"(z_9), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_9 = ((t_9_1.y > 126.0f) ? z_9 : _fma_198);
                float r_15 = approx_rcp(dn_9);
                float _fma_199;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_199) : "f"(-dn_9), "f"(r_15), "f"(1.0f));
                float q_9;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_9) : "f"(r_15), "f"(_fma_199), "f"(r_15));
                float _fma_200;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_200) : "f"(q_8), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_201;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_201) : "f"(q_9), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_9_1 = make_float2(_fma_200, _fma_201);
                float2 dhw_13;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_13) : "l"(*(const unsigned long long*)&d_13), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_13 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_9_1, s_9_1), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_9_1), s_9_1);
                float2 ucm_13 = make_float2(((x_13.x <= limit) ? uc_9_1.x : 0.0f), ((x_13.y <= limit) ? uc_9_1.y : 0.0f));
                float2 silm_13 = make_float2(((uc_9_1.x == v_13.x) ? mul_f32x2_noftz(gc_9_1, s_9_1).x : 0.0f), ((uc_9_1.y == v_13.y) ? mul_f32x2_noftz(gc_9_1, s_9_1).y : 0.0f));
                dgw[5] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_13, ucm_13), dsilu_13)));
                duw[5] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_13, silm_13)));
                float2 _f32x2_mul_a_202 = mul_f32x2_noftz(gc_9_1, s_9_1);
                float2 a_13;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_202), "l"(*(const unsigned long long*)&uc_9_1));
                av[2] = a_13.x;
                av[3] = a_13.y;
                chains_3 = fma_f32x2_rn_noftz(d_13, a_13, chains_3);
                float2 x_14 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[6]));
                float2 v_14 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[6]));
                float2 d_14 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[6]));
                float neg_10;
                asm("neg.f32 %0, %1;" : "=f"(neg_10) : "f"(limit));
                float _min_203;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_203) : "f"(x_14.x), "f"(limit));
                float _min_204;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_204) : "f"(x_14.y), "f"(limit));
                float2 gc_10 = make_float2(_min_203, _min_204);
                float _min_206;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_206) : "f"(v_14.x), "f"(limit));
                float _max_205;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_205) : "f"(_min_206), "f"(neg_10));
                float _min_208;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_208) : "f"(v_14.y), "f"(limit));
                float _max_207;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_207) : "f"(_min_208), "f"(neg_10));
                float2 uc_10 = make_float2(_max_205, _max_207);
                float2 _f32x2_mul_b_209 = make_float2(-1.442695f, -1.442695f);
                float2 t_10;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_10) : "l"(*(const unsigned long long*)&gc_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_209));
                float _sub_210;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_210) : "f"(t_10.x), "f"(126.0f));
                float u_10 = ((t_10.x > 126.0f) ? _sub_210 : t_10.x);
                float z_10 = approx_exp2(u_10);
                float _fma_211;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_211) : "f"(z_10), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_10 = ((t_10.x > 126.0f) ? z_10 : _fma_211);
                float r_16 = approx_rcp(dn_10);
                float _fma_212;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_212) : "f"(-dn_10), "f"(r_16), "f"(1.0f));
                float q_10;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_10) : "f"(r_16), "f"(_fma_212), "f"(r_16));
                float _sub_213;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_213) : "f"(t_10.y), "f"(126.0f));
                float u_11 = ((t_10.y > 126.0f) ? _sub_213 : t_10.y);
                float z_11 = approx_exp2(u_11);
                float _fma_214;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_214) : "f"(z_11), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_11 = ((t_10.y > 126.0f) ? z_11 : _fma_214);
                float r_17 = approx_rcp(dn_11);
                float _fma_215;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_215) : "f"(-dn_11), "f"(r_17), "f"(1.0f));
                float q_11;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_11) : "f"(r_17), "f"(_fma_215), "f"(r_17));
                float _fma_216;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_216) : "f"(q_10), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_217;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_217) : "f"(q_11), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_10 = make_float2(_fma_216, _fma_217);
                float2 dhw_14;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_14) : "l"(*(const unsigned long long*)&d_14), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_14 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_10, s_10), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_10), s_10);
                float2 ucm_14 = make_float2(((x_14.x <= limit) ? uc_10.x : 0.0f), ((x_14.y <= limit) ? uc_10.y : 0.0f));
                float2 silm_14 = make_float2(((uc_10.x == v_14.x) ? mul_f32x2_noftz(gc_10, s_10).x : 0.0f), ((uc_10.y == v_14.y) ? mul_f32x2_noftz(gc_10, s_10).y : 0.0f));
                dgw[6] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_14, ucm_14), dsilu_14)));
                duw[6] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_14, silm_14)));
                float2 _f32x2_mul_a_218 = mul_f32x2_noftz(gc_10, s_10);
                float2 a_14;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_218), "l"(*(const unsigned long long*)&uc_10));
                av[4] = a_14.x;
                av[5] = a_14.y;
                chains_3 = fma_f32x2_rn_noftz(d_14, a_14, chains_3);
                float2 x_15 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[7]));
                float2 v_15 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[7]));
                float2 d_15 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[7]));
                float neg_11;
                asm("neg.f32 %0, %1;" : "=f"(neg_11) : "f"(limit));
                float _min_219;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_219) : "f"(x_15.x), "f"(limit));
                float _min_220;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_220) : "f"(x_15.y), "f"(limit));
                float2 gc_11 = make_float2(_min_219, _min_220);
                float _min_222;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_222) : "f"(v_15.x), "f"(limit));
                float _max_221;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_221) : "f"(_min_222), "f"(neg_11));
                float _min_224;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_224) : "f"(v_15.y), "f"(limit));
                float _max_223;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_223) : "f"(_min_224), "f"(neg_11));
                float2 uc_11 = make_float2(_max_221, _max_223);
                float2 _f32x2_mul_b_225 = make_float2(-1.442695f, -1.442695f);
                float2 t_11;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_11) : "l"(*(const unsigned long long*)&gc_11), "l"(*(const unsigned long long*)&_f32x2_mul_b_225));
                float _sub_226;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_226) : "f"(t_11.x), "f"(126.0f));
                float u_12 = ((t_11.x > 126.0f) ? _sub_226 : t_11.x);
                float z_12 = approx_exp2(u_12);
                float _fma_227;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_227) : "f"(z_12), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_12 = ((t_11.x > 126.0f) ? z_12 : _fma_227);
                float r_18 = approx_rcp(dn_12);
                float _fma_228;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_228) : "f"(-dn_12), "f"(r_18), "f"(1.0f));
                float q_12;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_12) : "f"(r_18), "f"(_fma_228), "f"(r_18));
                float _sub_229;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_229) : "f"(t_11.y), "f"(126.0f));
                float u_13 = ((t_11.y > 126.0f) ? _sub_229 : t_11.y);
                float z_13 = approx_exp2(u_13);
                float _fma_230;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_230) : "f"(z_13), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_13 = ((t_11.y > 126.0f) ? z_13 : _fma_230);
                float r_19 = approx_rcp(dn_13);
                float _fma_231;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_231) : "f"(-dn_13), "f"(r_19), "f"(1.0f));
                float q_13;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_13) : "f"(r_19), "f"(_fma_231), "f"(r_19));
                float _fma_232;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_232) : "f"(q_12), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_233;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_233) : "f"(q_13), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_11 = make_float2(_fma_232, _fma_233);
                float2 dhw_15;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_15) : "l"(*(const unsigned long long*)&d_15), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_15 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_11, s_11), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_11), s_11);
                float2 ucm_15 = make_float2(((x_15.x <= limit) ? uc_11.x : 0.0f), ((x_15.y <= limit) ? uc_11.y : 0.0f));
                float2 silm_15 = make_float2(((uc_11.x == v_15.x) ? mul_f32x2_noftz(gc_11, s_11).x : 0.0f), ((uc_11.y == v_15.y) ? mul_f32x2_noftz(gc_11, s_11).y : 0.0f));
                dgw[7] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_15, ucm_15), dsilu_15)));
                duw[7] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_15, silm_15)));
                float2 _f32x2_mul_a_234 = mul_f32x2_noftz(gc_11, s_11);
                float2 a_15;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_234), "l"(*(const unsigned long long*)&uc_11));
                av[6] = a_15.x;
                av[7] = a_15.y;
                chains_3 = fma_f32x2_rn_noftz(d_15, a_15, chains_3);
                chains = chains_3;
            }
            long long put_1 = 256ll;
            reinterpret_cast<int4*>(d_gate + (goff_o + put_1))[0] = reinterpret_cast<int4*>(dgw + (4))[0];
            reinterpret_cast<int4*>(d_up + (uoff_o + put_1))[0] = reinterpret_cast<int4*>(duw + (4))[0];
            if (run > 0) {
                unsigned int at_1 = lane_addr + (unsigned int)(1536 * ((run - 1) * 3 + 1));
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(at_1), "r"(dw[4]), "r"(dw[5]), "r"(dw[6]), "r"(dw[7]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(at_1 + 512), "r"(__as_u32(av[0])), "r"(__as_u32(av[1])), "r"(__as_u32(av[2])), "r"(__as_u32(av[3])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(at_1 + 1024), "r"(__as_u32(av[4])), "r"(__as_u32(av[5])), "r"(__as_u32(av[6])), "r"(__as_u32(av[7])) : "memory");
            }
            float _min_236;
            asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_236) : "f"(lowest), "f"(limit));
            int _warp_vote_235 = __all_sync(0xFFFFFFFF, _min_236 > -87.0f);
            if (_warp_vote_235 != 0) {
                float2 chains_4 = chains;
                float2 x_16 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[8]));
                float2 v_16 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[8]));
                float2 d_16 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[8]));
                float neg_12;
                asm("neg.f32 %0, %1;" : "=f"(neg_12) : "f"(limit));
                float _min_237;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_237) : "f"(x_16.x), "f"(limit));
                float _min_238;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_238) : "f"(x_16.y), "f"(limit));
                float2 gc_12 = make_float2(_min_237, _min_238);
                float _min_240;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_240) : "f"(v_16.x), "f"(limit));
                float _max_239;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_239) : "f"(_min_240), "f"(neg_12));
                float _min_242;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_242) : "f"(v_16.y), "f"(limit));
                float _max_241;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_241) : "f"(_min_242), "f"(neg_12));
                float2 uc_12 = make_float2(_max_239, _max_241);
                float2 _f32x2_mul_b_243 = make_float2(-1.442695f, -1.442695f);
                float2 t_12;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_12) : "l"(*(const unsigned long long*)&gc_12), "l"(*(const unsigned long long*)&_f32x2_mul_b_243));
                float e0_6 = approx_exp2(t_12.x);
                float e1_6 = approx_exp2(t_12.y);
                float2 nd_6 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_6, e1_6));
                float _rcp_244 = approx_rcp(-nd_6.x);
                float _rcp_245 = approx_rcp(-nd_6.y);
                float2 r_20 = make_float2(_rcp_244, _rcp_245);
                float2 s_12 = fma_f32x2_rn_noftz(r_20, fma_f32x2_rn_noftz(nd_6, r_20, make_float2(1.0f, 1.0f)), r_20);
                float2 dhw_16;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_16) : "l"(*(const unsigned long long*)&d_16), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_16 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_12, s_12), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_12), s_12);
                float2 ucm_16 = make_float2(((x_16.x <= limit) ? uc_12.x : 0.0f), ((x_16.y <= limit) ? uc_12.y : 0.0f));
                float2 silm_16 = make_float2(((uc_12.x == v_16.x) ? mul_f32x2_noftz(gc_12, s_12).x : 0.0f), ((uc_12.y == v_16.y) ? mul_f32x2_noftz(gc_12, s_12).y : 0.0f));
                dgw[8] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_16, ucm_16), dsilu_16)));
                duw[8] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_16, silm_16)));
                float2 _f32x2_mul_a_246 = mul_f32x2_noftz(gc_12, s_12);
                float2 a_16;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_16) : "l"(*(const unsigned long long*)&_f32x2_mul_a_246), "l"(*(const unsigned long long*)&uc_12));
                av[0] = a_16.x;
                av[1] = a_16.y;
                chains_4 = fma_f32x2_rn_noftz(d_16, a_16, chains_4);
                float2 x_17 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[9]));
                float2 v_17 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[9]));
                float2 d_17 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[9]));
                float neg_12_1;
                asm("neg.f32 %0, %1;" : "=f"(neg_12_1) : "f"(limit));
                float _min_247;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_247) : "f"(x_17.x), "f"(limit));
                float _min_248;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_248) : "f"(x_17.y), "f"(limit));
                float2 gc_12_1 = make_float2(_min_247, _min_248);
                float _min_250;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_250) : "f"(v_17.x), "f"(limit));
                float _max_249;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_249) : "f"(_min_250), "f"(neg_12_1));
                float _min_252;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_252) : "f"(v_17.y), "f"(limit));
                float _max_251;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_251) : "f"(_min_252), "f"(neg_12_1));
                float2 uc_12_1 = make_float2(_max_249, _max_251);
                float2 _f32x2_mul_b_253 = make_float2(-1.442695f, -1.442695f);
                float2 t_12_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_12_1) : "l"(*(const unsigned long long*)&gc_12_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_253));
                float e0_6_1 = approx_exp2(t_12_1.x);
                float e1_6_1 = approx_exp2(t_12_1.y);
                float2 nd_6_1 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_6_1, e1_6_1));
                float _rcp_254 = approx_rcp(-nd_6_1.x);
                float _rcp_255 = approx_rcp(-nd_6_1.y);
                float2 r_20_1 = make_float2(_rcp_254, _rcp_255);
                float2 s_12_1 = fma_f32x2_rn_noftz(r_20_1, fma_f32x2_rn_noftz(nd_6_1, r_20_1, make_float2(1.0f, 1.0f)), r_20_1);
                float2 dhw_17;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_17) : "l"(*(const unsigned long long*)&d_17), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_17 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_12_1, s_12_1), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_12_1), s_12_1);
                float2 ucm_17 = make_float2(((x_17.x <= limit) ? uc_12_1.x : 0.0f), ((x_17.y <= limit) ? uc_12_1.y : 0.0f));
                float2 silm_17 = make_float2(((uc_12_1.x == v_17.x) ? mul_f32x2_noftz(gc_12_1, s_12_1).x : 0.0f), ((uc_12_1.y == v_17.y) ? mul_f32x2_noftz(gc_12_1, s_12_1).y : 0.0f));
                dgw[9] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_17, ucm_17), dsilu_17)));
                duw[9] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_17, silm_17)));
                float2 _f32x2_mul_a_256 = mul_f32x2_noftz(gc_12_1, s_12_1);
                float2 a_17;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_256), "l"(*(const unsigned long long*)&uc_12_1));
                av[2] = a_17.x;
                av[3] = a_17.y;
                chains_4 = fma_f32x2_rn_noftz(d_17, a_17, chains_4);
                float2 x_18 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[10]));
                float2 v_18 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[10]));
                float2 d_18 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[10]));
                float neg_13;
                asm("neg.f32 %0, %1;" : "=f"(neg_13) : "f"(limit));
                float _min_257;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_257) : "f"(x_18.x), "f"(limit));
                float _min_258;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_258) : "f"(x_18.y), "f"(limit));
                float2 gc_13 = make_float2(_min_257, _min_258);
                float _min_260;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_260) : "f"(v_18.x), "f"(limit));
                float _max_259;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_259) : "f"(_min_260), "f"(neg_13));
                float _min_262;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_262) : "f"(v_18.y), "f"(limit));
                float _max_261;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_261) : "f"(_min_262), "f"(neg_13));
                float2 uc_13 = make_float2(_max_259, _max_261);
                float2 _f32x2_mul_b_263 = make_float2(-1.442695f, -1.442695f);
                float2 t_13;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_13) : "l"(*(const unsigned long long*)&gc_13), "l"(*(const unsigned long long*)&_f32x2_mul_b_263));
                float e0_7 = approx_exp2(t_13.x);
                float e1_7 = approx_exp2(t_13.y);
                float2 nd_7 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_7, e1_7));
                float _rcp_264 = approx_rcp(-nd_7.x);
                float _rcp_265 = approx_rcp(-nd_7.y);
                float2 r_21 = make_float2(_rcp_264, _rcp_265);
                float2 s_13 = fma_f32x2_rn_noftz(r_21, fma_f32x2_rn_noftz(nd_7, r_21, make_float2(1.0f, 1.0f)), r_21);
                float2 dhw_18;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_18) : "l"(*(const unsigned long long*)&d_18), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_18 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_13, s_13), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_13), s_13);
                float2 ucm_18 = make_float2(((x_18.x <= limit) ? uc_13.x : 0.0f), ((x_18.y <= limit) ? uc_13.y : 0.0f));
                float2 silm_18 = make_float2(((uc_13.x == v_18.x) ? mul_f32x2_noftz(gc_13, s_13).x : 0.0f), ((uc_13.y == v_18.y) ? mul_f32x2_noftz(gc_13, s_13).y : 0.0f));
                dgw[10] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_18, ucm_18), dsilu_18)));
                duw[10] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_18, silm_18)));
                float2 _f32x2_mul_a_266 = mul_f32x2_noftz(gc_13, s_13);
                float2 a_18;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_266), "l"(*(const unsigned long long*)&uc_13));
                av[4] = a_18.x;
                av[5] = a_18.y;
                chains_4 = fma_f32x2_rn_noftz(d_18, a_18, chains_4);
                float2 x_19 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[11]));
                float2 v_19 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[11]));
                float2 d_19 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[11]));
                float neg_14;
                asm("neg.f32 %0, %1;" : "=f"(neg_14) : "f"(limit));
                float _min_267;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_267) : "f"(x_19.x), "f"(limit));
                float _min_268;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_268) : "f"(x_19.y), "f"(limit));
                float2 gc_14 = make_float2(_min_267, _min_268);
                float _min_270;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_270) : "f"(v_19.x), "f"(limit));
                float _max_269;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_269) : "f"(_min_270), "f"(neg_14));
                float _min_272;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_272) : "f"(v_19.y), "f"(limit));
                float _max_271;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_271) : "f"(_min_272), "f"(neg_14));
                float2 uc_14 = make_float2(_max_269, _max_271);
                float2 _f32x2_mul_b_273 = make_float2(-1.442695f, -1.442695f);
                float2 t_14;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_14) : "l"(*(const unsigned long long*)&gc_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_273));
                float e0_8 = approx_exp2(t_14.x);
                float e1_8 = approx_exp2(t_14.y);
                float2 nd_8 = sub_f32x2_noftz(make_float2(-1.0f, -1.0f), make_float2(e0_8, e1_8));
                float _rcp_274 = approx_rcp(-nd_8.x);
                float _rcp_275 = approx_rcp(-nd_8.y);
                float2 r_22 = make_float2(_rcp_274, _rcp_275);
                float2 s_14 = fma_f32x2_rn_noftz(r_22, fma_f32x2_rn_noftz(nd_8, r_22, make_float2(1.0f, 1.0f)), r_22);
                float2 dhw_19;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_19) : "l"(*(const unsigned long long*)&d_19), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_19 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_14, s_14), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_14), s_14);
                float2 ucm_19 = make_float2(((x_19.x <= limit) ? uc_14.x : 0.0f), ((x_19.y <= limit) ? uc_14.y : 0.0f));
                float2 silm_19 = make_float2(((uc_14.x == v_19.x) ? mul_f32x2_noftz(gc_14, s_14).x : 0.0f), ((uc_14.y == v_19.y) ? mul_f32x2_noftz(gc_14, s_14).y : 0.0f));
                dgw[11] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_19, ucm_19), dsilu_19)));
                duw[11] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_19, silm_19)));
                float2 _f32x2_mul_a_276 = mul_f32x2_noftz(gc_14, s_14);
                float2 a_19;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_276), "l"(*(const unsigned long long*)&uc_14));
                av[6] = a_19.x;
                av[7] = a_19.y;
                chains_4 = fma_f32x2_rn_noftz(d_19, a_19, chains_4);
                chains = chains_4;
            } else {
                float2 chains_5 = chains;
                float2 x_20 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[8]));
                float2 v_20 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[8]));
                float2 d_20 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[8]));
                float neg_15;
                asm("neg.f32 %0, %1;" : "=f"(neg_15) : "f"(limit));
                float _min_277;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_277) : "f"(x_20.x), "f"(limit));
                float _min_278;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_278) : "f"(x_20.y), "f"(limit));
                float2 gc_15 = make_float2(_min_277, _min_278);
                float _min_280;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_280) : "f"(v_20.x), "f"(limit));
                float _max_279;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_279) : "f"(_min_280), "f"(neg_15));
                float _min_282;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_282) : "f"(v_20.y), "f"(limit));
                float _max_281;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_281) : "f"(_min_282), "f"(neg_15));
                float2 uc_15 = make_float2(_max_279, _max_281);
                float2 _f32x2_mul_b_283 = make_float2(-1.442695f, -1.442695f);
                float2 t_15;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_15) : "l"(*(const unsigned long long*)&gc_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_283));
                float _sub_284;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_284) : "f"(t_15.x), "f"(126.0f));
                float u_14 = ((t_15.x > 126.0f) ? _sub_284 : t_15.x);
                float z_14 = approx_exp2(u_14);
                float _fma_285;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_285) : "f"(z_14), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_14 = ((t_15.x > 126.0f) ? z_14 : _fma_285);
                float r_23 = approx_rcp(dn_14);
                float _fma_286;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_286) : "f"(-dn_14), "f"(r_23), "f"(1.0f));
                float q_14;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_14) : "f"(r_23), "f"(_fma_286), "f"(r_23));
                float _sub_287;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_287) : "f"(t_15.y), "f"(126.0f));
                float u_14_1 = ((t_15.y > 126.0f) ? _sub_287 : t_15.y);
                float z_14_1 = approx_exp2(u_14_1);
                float _fma_288;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_288) : "f"(z_14_1), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_14_1 = ((t_15.y > 126.0f) ? z_14_1 : _fma_288);
                float r_23_1 = approx_rcp(dn_14_1);
                float _fma_289;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_289) : "f"(-dn_14_1), "f"(r_23_1), "f"(1.0f));
                float q_14_1;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_14_1) : "f"(r_23_1), "f"(_fma_289), "f"(r_23_1));
                float _fma_290;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_290) : "f"(q_14), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_291;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_291) : "f"(q_14_1), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_15 = make_float2(_fma_290, _fma_291);
                float2 dhw_20;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_20) : "l"(*(const unsigned long long*)&d_20), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_20 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_15, s_15), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_15), s_15);
                float2 ucm_20 = make_float2(((x_20.x <= limit) ? uc_15.x : 0.0f), ((x_20.y <= limit) ? uc_15.y : 0.0f));
                float2 silm_20 = make_float2(((uc_15.x == v_20.x) ? mul_f32x2_noftz(gc_15, s_15).x : 0.0f), ((uc_15.y == v_20.y) ? mul_f32x2_noftz(gc_15, s_15).y : 0.0f));
                dgw[8] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_20, ucm_20), dsilu_20)));
                duw[8] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_20, silm_20)));
                float2 _f32x2_mul_a_292 = mul_f32x2_noftz(gc_15, s_15);
                float2 a_20;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_20) : "l"(*(const unsigned long long*)&_f32x2_mul_a_292), "l"(*(const unsigned long long*)&uc_15));
                av[0] = a_20.x;
                av[1] = a_20.y;
                chains_5 = fma_f32x2_rn_noftz(d_20, a_20, chains_5);
                float2 x_21 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[9]));
                float2 v_21 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[9]));
                float2 d_21 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[9]));
                float neg_15_1;
                asm("neg.f32 %0, %1;" : "=f"(neg_15_1) : "f"(limit));
                float _min_293;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_293) : "f"(x_21.x), "f"(limit));
                float _min_294;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_294) : "f"(x_21.y), "f"(limit));
                float2 gc_15_1 = make_float2(_min_293, _min_294);
                float _min_296;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_296) : "f"(v_21.x), "f"(limit));
                float _max_295;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_295) : "f"(_min_296), "f"(neg_15_1));
                float _min_298;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_298) : "f"(v_21.y), "f"(limit));
                float _max_297;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_297) : "f"(_min_298), "f"(neg_15_1));
                float2 uc_15_1 = make_float2(_max_295, _max_297);
                float2 _f32x2_mul_b_299 = make_float2(-1.442695f, -1.442695f);
                float2 t_15_1;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_15_1) : "l"(*(const unsigned long long*)&gc_15_1), "l"(*(const unsigned long long*)&_f32x2_mul_b_299));
                float _sub_300;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_300) : "f"(t_15_1.x), "f"(126.0f));
                float u_15 = ((t_15_1.x > 126.0f) ? _sub_300 : t_15_1.x);
                float z_15 = approx_exp2(u_15);
                float _fma_301;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_301) : "f"(z_15), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_15 = ((t_15_1.x > 126.0f) ? z_15 : _fma_301);
                float r_24 = approx_rcp(dn_15);
                float _fma_302;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_302) : "f"(-dn_15), "f"(r_24), "f"(1.0f));
                float q_15;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_15) : "f"(r_24), "f"(_fma_302), "f"(r_24));
                float _sub_303;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_303) : "f"(t_15_1.y), "f"(126.0f));
                float u_16 = ((t_15_1.y > 126.0f) ? _sub_303 : t_15_1.y);
                float z_16 = approx_exp2(u_16);
                float _fma_304;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_304) : "f"(z_16), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_16 = ((t_15_1.y > 126.0f) ? z_16 : _fma_304);
                float r_25 = approx_rcp(dn_16);
                float _fma_305;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_305) : "f"(-dn_16), "f"(r_25), "f"(1.0f));
                float q_16;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_16) : "f"(r_25), "f"(_fma_305), "f"(r_25));
                float _fma_306;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_306) : "f"(q_15), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_307;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_307) : "f"(q_16), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_15_1 = make_float2(_fma_306, _fma_307);
                float2 dhw_21;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_21) : "l"(*(const unsigned long long*)&d_21), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_21 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_15_1, s_15_1), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_15_1), s_15_1);
                float2 ucm_21 = make_float2(((x_21.x <= limit) ? uc_15_1.x : 0.0f), ((x_21.y <= limit) ? uc_15_1.y : 0.0f));
                float2 silm_21 = make_float2(((uc_15_1.x == v_21.x) ? mul_f32x2_noftz(gc_15_1, s_15_1).x : 0.0f), ((uc_15_1.y == v_21.y) ? mul_f32x2_noftz(gc_15_1, s_15_1).y : 0.0f));
                dgw[9] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_21, ucm_21), dsilu_21)));
                duw[9] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_21, silm_21)));
                float2 _f32x2_mul_a_308 = mul_f32x2_noftz(gc_15_1, s_15_1);
                float2 a_21;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_308), "l"(*(const unsigned long long*)&uc_15_1));
                av[2] = a_21.x;
                av[3] = a_21.y;
                chains_5 = fma_f32x2_rn_noftz(d_21, a_21, chains_5);
                float2 x_22 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[10]));
                float2 v_22 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[10]));
                float2 d_22 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[10]));
                float neg_16;
                asm("neg.f32 %0, %1;" : "=f"(neg_16) : "f"(limit));
                float _min_309;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_309) : "f"(x_22.x), "f"(limit));
                float _min_310;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_310) : "f"(x_22.y), "f"(limit));
                float2 gc_16 = make_float2(_min_309, _min_310);
                float _min_312;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_312) : "f"(v_22.x), "f"(limit));
                float _max_311;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_311) : "f"(_min_312), "f"(neg_16));
                float _min_314;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_314) : "f"(v_22.y), "f"(limit));
                float _max_313;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_313) : "f"(_min_314), "f"(neg_16));
                float2 uc_16 = make_float2(_max_311, _max_313);
                float2 _f32x2_mul_b_315 = make_float2(-1.442695f, -1.442695f);
                float2 t_16;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_16) : "l"(*(const unsigned long long*)&gc_16), "l"(*(const unsigned long long*)&_f32x2_mul_b_315));
                float _sub_316;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_316) : "f"(t_16.x), "f"(126.0f));
                float u_17 = ((t_16.x > 126.0f) ? _sub_316 : t_16.x);
                float z_17 = approx_exp2(u_17);
                float _fma_317;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_317) : "f"(z_17), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_17 = ((t_16.x > 126.0f) ? z_17 : _fma_317);
                float r_26 = approx_rcp(dn_17);
                float _fma_318;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_318) : "f"(-dn_17), "f"(r_26), "f"(1.0f));
                float q_17;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_17) : "f"(r_26), "f"(_fma_318), "f"(r_26));
                float _sub_319;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_319) : "f"(t_16.y), "f"(126.0f));
                float u_18 = ((t_16.y > 126.0f) ? _sub_319 : t_16.y);
                float z_18 = approx_exp2(u_18);
                float _fma_320;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_320) : "f"(z_18), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_18 = ((t_16.y > 126.0f) ? z_18 : _fma_320);
                float r_27 = approx_rcp(dn_18);
                float _fma_321;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_321) : "f"(-dn_18), "f"(r_27), "f"(1.0f));
                float q_18;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_18) : "f"(r_27), "f"(_fma_321), "f"(r_27));
                float _fma_322;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_322) : "f"(q_17), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_323;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_323) : "f"(q_18), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_16 = make_float2(_fma_322, _fma_323);
                float2 dhw_22;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_22) : "l"(*(const unsigned long long*)&d_22), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_22 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_16, s_16), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_16), s_16);
                float2 ucm_22 = make_float2(((x_22.x <= limit) ? uc_16.x : 0.0f), ((x_22.y <= limit) ? uc_16.y : 0.0f));
                float2 silm_22 = make_float2(((uc_16.x == v_22.x) ? mul_f32x2_noftz(gc_16, s_16).x : 0.0f), ((uc_16.y == v_22.y) ? mul_f32x2_noftz(gc_16, s_16).y : 0.0f));
                dgw[10] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_22, ucm_22), dsilu_22)));
                duw[10] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_22, silm_22)));
                float2 _f32x2_mul_a_324 = mul_f32x2_noftz(gc_16, s_16);
                float2 a_22;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_22) : "l"(*(const unsigned long long*)&_f32x2_mul_a_324), "l"(*(const unsigned long long*)&uc_16));
                av[4] = a_22.x;
                av[5] = a_22.y;
                chains_5 = fma_f32x2_rn_noftz(d_22, a_22, chains_5);
                float2 x_23 = cake_bf16x2_to_f32x2(__as_bf16x2(gw[11]));
                float2 v_23 = cake_bf16x2_to_f32x2(__as_bf16x2(uw[11]));
                float2 d_23 = cake_bf16x2_to_f32x2(__as_bf16x2(dw[11]));
                float neg_17;
                asm("neg.f32 %0, %1;" : "=f"(neg_17) : "f"(limit));
                float _min_325;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_325) : "f"(x_23.x), "f"(limit));
                float _min_326;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_326) : "f"(x_23.y), "f"(limit));
                float2 gc_17 = make_float2(_min_325, _min_326);
                float _min_328;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_328) : "f"(v_23.x), "f"(limit));
                float _max_327;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_327) : "f"(_min_328), "f"(neg_17));
                float _min_330;
                asm("min.NaN.f32 %0, %1, %2;" : "=f"(_min_330) : "f"(v_23.y), "f"(limit));
                float _max_329;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_329) : "f"(_min_330), "f"(neg_17));
                float2 uc_17 = make_float2(_max_327, _max_329);
                float2 _f32x2_mul_b_331 = make_float2(-1.442695f, -1.442695f);
                float2 t_17;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t_17) : "l"(*(const unsigned long long*)&gc_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_331));
                float _sub_332;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_332) : "f"(t_17.x), "f"(126.0f));
                float u_19 = ((t_17.x > 126.0f) ? _sub_332 : t_17.x);
                float z_19 = approx_exp2(u_19);
                float _fma_333;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_333) : "f"(z_19), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_19 = ((t_17.x > 126.0f) ? z_19 : _fma_333);
                float r_28 = approx_rcp(dn_19);
                float _fma_334;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_334) : "f"(-dn_19), "f"(r_28), "f"(1.0f));
                float q_19;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_19) : "f"(r_28), "f"(_fma_334), "f"(r_28));
                float _sub_335;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_335) : "f"(t_17.y), "f"(126.0f));
                float u_20 = ((t_17.y > 126.0f) ? _sub_335 : t_17.y);
                float z_20 = approx_exp2(u_20);
                float _fma_336;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_336) : "f"(z_20), "f"(1.1754944e-38f), "f"(1.1754944e-38f));
                float dn_20 = ((t_17.y > 126.0f) ? z_20 : _fma_336);
                float r_29 = approx_rcp(dn_20);
                float _fma_337;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(_fma_337) : "f"(-dn_20), "f"(r_29), "f"(1.0f));
                float q_20;
                asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q_20) : "f"(r_29), "f"(_fma_337), "f"(r_29));
                float _fma_338;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_338) : "f"(q_19), "f"(1.1754944e-38f), "f"(0.0f));
                float _fma_339;
                asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(_fma_339) : "f"(q_20), "f"(1.1754944e-38f), "f"(0.0f));
                float2 s_17 = make_float2(_fma_338, _fma_339);
                float2 dhw_23;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&dhw_23) : "l"(*(const unsigned long long*)&d_23), "l"(*(const unsigned long long*)&wr2));
                float2 dsilu_23 = fma_f32x2_rn_noftz(mul_f32x2_noftz(gc_17, s_17), sub_f32x2_noftz(make_float2(1.0f, 1.0f), s_17), s_17);
                float2 ucm_23 = make_float2(((x_23.x <= limit) ? uc_17.x : 0.0f), ((x_23.y <= limit) ? uc_17.y : 0.0f));
                float2 silm_23 = make_float2(((uc_17.x == v_23.x) ? mul_f32x2_noftz(gc_17, s_17).x : 0.0f), ((uc_17.y == v_23.y) ? mul_f32x2_noftz(gc_17, s_17).y : 0.0f));
                dgw[11] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(mul_f32x2_noftz(dhw_23, ucm_23), dsilu_23)));
                duw[11] = __as_u32(__float22bfloat162_rn(mul_f32x2_noftz(dhw_23, silm_23)));
                float2 _f32x2_mul_a_340 = mul_f32x2_noftz(gc_17, s_17);
                float2 a_23;
                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_340), "l"(*(const unsigned long long*)&uc_17));
                av[6] = a_23.x;
                av[7] = a_23.y;
                chains_5 = fma_f32x2_rn_noftz(d_23, a_23, chains_5);
                chains = chains_5;
            }
            long long put_2 = 512ll;
            reinterpret_cast<int4*>(d_gate + (goff_o + put_2))[0] = reinterpret_cast<int4*>(dgw + (8))[0];
            reinterpret_cast<int4*>(d_up + (uoff_o + put_2))[0] = reinterpret_cast<int4*>(duw + (8))[0];
            if (run > 0) {
                unsigned int at_2 = lane_addr + (unsigned int)(1536 * ((run - 1) * 3 + 2));
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(at_2), "r"(dw[8]), "r"(dw[9]), "r"(dw[10]), "r"(dw[11]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(at_2 + 512), "r"(__as_u32(av[0])), "r"(__as_u32(av[1])), "r"(__as_u32(av[2])), "r"(__as_u32(av[3])) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(at_2 + 1024), "r"(__as_u32(av[4])), "r"(__as_u32(av[5])), "r"(__as_u32(av[6])), "r"(__as_u32(av[7])) : "memory");
            }
            __syncthreads();
            if (run == 0) {
                unsigned int read_at_0 = lane_addr + 0;
                unsigned int dv_0[4];
                unsigned int ab_0[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&dv_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&dv_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&dv_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&dv_0[(0) + 3]))
                    : "r"(read_at_0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&ab_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_0[(0) + 3]))
                    : "r"(read_at_0 + 512));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&ab_0[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_0[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_0[(4) + 3]))
                    : "r"(read_at_0 + 1024));
                float2 d_24 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_0[0]));
                float2 a_24 = make_float2(__uint_as_float(ab_0[0]), __uint_as_float(ab_0[1]));
                chains = fma_f32x2_rn_noftz(d_24, a_24, chains);
                float2 d_25 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_0[1]));
                float2 a_25 = make_float2(__uint_as_float(ab_0[2]), __uint_as_float(ab_0[3]));
                chains = fma_f32x2_rn_noftz(d_25, a_25, chains);
                float2 d_26 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_0[2]));
                float2 a_26 = make_float2(__uint_as_float(ab_0[4]), __uint_as_float(ab_0[5]));
                chains = fma_f32x2_rn_noftz(d_26, a_26, chains);
                float2 d_27 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_0[3]));
                float2 a_27 = make_float2(__uint_as_float(ab_0[6]), __uint_as_float(ab_0[7]));
                chains = fma_f32x2_rn_noftz(d_27, a_27, chains);
                unsigned int read_at_1 = lane_addr + 1536;
                unsigned int dv_1[4];
                unsigned int ab_1[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&dv_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&dv_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&dv_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&dv_1[(0) + 3]))
                    : "r"(read_at_1));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&ab_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_1[(0) + 3]))
                    : "r"(read_at_1 + 512));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&ab_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_1[(4) + 3]))
                    : "r"(read_at_1 + 1024));
                float2 d_28 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_1[0]));
                float2 a_28 = make_float2(__uint_as_float(ab_1[0]), __uint_as_float(ab_1[1]));
                chains = fma_f32x2_rn_noftz(d_28, a_28, chains);
                float2 d_29 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_1[1]));
                float2 a_29 = make_float2(__uint_as_float(ab_1[2]), __uint_as_float(ab_1[3]));
                chains = fma_f32x2_rn_noftz(d_29, a_29, chains);
                float2 d_30 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_1[2]));
                float2 a_30 = make_float2(__uint_as_float(ab_1[4]), __uint_as_float(ab_1[5]));
                chains = fma_f32x2_rn_noftz(d_30, a_30, chains);
                float2 d_31 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_1[3]));
                float2 a_31 = make_float2(__uint_as_float(ab_1[6]), __uint_as_float(ab_1[7]));
                chains = fma_f32x2_rn_noftz(d_31, a_31, chains);
                unsigned int read_at_2 = lane_addr + 3072;
                unsigned int dv_2[4];
                unsigned int ab_2[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&dv_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&dv_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&dv_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&dv_2[(0) + 3]))
                    : "r"(read_at_2));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&ab_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_2[(0) + 3]))
                    : "r"(read_at_2 + 512));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&ab_2[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_2[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_2[(4) + 3]))
                    : "r"(read_at_2 + 1024));
                float2 d_32 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_2[0]));
                float2 a_32 = make_float2(__uint_as_float(ab_2[0]), __uint_as_float(ab_2[1]));
                chains = fma_f32x2_rn_noftz(d_32, a_32, chains);
                float2 d_33 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_2[1]));
                float2 a_33 = make_float2(__uint_as_float(ab_2[2]), __uint_as_float(ab_2[3]));
                chains = fma_f32x2_rn_noftz(d_33, a_33, chains);
                float2 d_34 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_2[2]));
                float2 a_34 = make_float2(__uint_as_float(ab_2[4]), __uint_as_float(ab_2[5]));
                chains = fma_f32x2_rn_noftz(d_34, a_34, chains);
                float2 d_35 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_2[3]));
                float2 a_35 = make_float2(__uint_as_float(ab_2[6]), __uint_as_float(ab_2[7]));
                chains = fma_f32x2_rn_noftz(d_35, a_35, chains);
                unsigned int read_at_3 = lane_addr + 4608;
                unsigned int dv_3[4];
                unsigned int ab_3[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&dv_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&dv_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&dv_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&dv_3[(0) + 3]))
                    : "r"(read_at_3));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&ab_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_3[(0) + 3]))
                    : "r"(read_at_3 + 512));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&ab_3[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_3[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_3[(4) + 3]))
                    : "r"(read_at_3 + 1024));
                float2 d_36 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_3[0]));
                float2 a_36 = make_float2(__uint_as_float(ab_3[0]), __uint_as_float(ab_3[1]));
                chains = fma_f32x2_rn_noftz(d_36, a_36, chains);
                float2 d_37 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_3[1]));
                float2 a_37 = make_float2(__uint_as_float(ab_3[2]), __uint_as_float(ab_3[3]));
                chains = fma_f32x2_rn_noftz(d_37, a_37, chains);
                float2 d_38 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_3[2]));
                float2 a_38 = make_float2(__uint_as_float(ab_3[4]), __uint_as_float(ab_3[5]));
                chains = fma_f32x2_rn_noftz(d_38, a_38, chains);
                float2 d_39 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_3[3]));
                float2 a_39 = make_float2(__uint_as_float(ab_3[6]), __uint_as_float(ab_3[7]));
                chains = fma_f32x2_rn_noftz(d_39, a_39, chains);
                unsigned int read_at_4 = lane_addr + 6144;
                unsigned int dv_4[4];
                unsigned int ab_4[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&dv_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&dv_4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&dv_4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&dv_4[(0) + 3]))
                    : "r"(read_at_4));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&ab_4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_4[(0) + 3]))
                    : "r"(read_at_4 + 512));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_4[4])), "=r"(*reinterpret_cast<uint32_t*>(&ab_4[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_4[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_4[(4) + 3]))
                    : "r"(read_at_4 + 1024));
                float2 d_40 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_4[0]));
                float2 a_40 = make_float2(__uint_as_float(ab_4[0]), __uint_as_float(ab_4[1]));
                chains = fma_f32x2_rn_noftz(d_40, a_40, chains);
                float2 d_41 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_4[1]));
                float2 a_41 = make_float2(__uint_as_float(ab_4[2]), __uint_as_float(ab_4[3]));
                chains = fma_f32x2_rn_noftz(d_41, a_41, chains);
                float2 d_42 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_4[2]));
                float2 a_42 = make_float2(__uint_as_float(ab_4[4]), __uint_as_float(ab_4[5]));
                chains = fma_f32x2_rn_noftz(d_42, a_42, chains);
                float2 d_43 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_4[3]));
                float2 a_43 = make_float2(__uint_as_float(ab_4[6]), __uint_as_float(ab_4[7]));
                chains = fma_f32x2_rn_noftz(d_43, a_43, chains);
                unsigned int read_at_5 = lane_addr + 7680;
                unsigned int dv_5[4];
                unsigned int ab_5[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&dv_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&dv_5[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&dv_5[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&dv_5[(0) + 3]))
                    : "r"(read_at_5));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&ab_5[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_5[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_5[(0) + 3]))
                    : "r"(read_at_5 + 512));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ab_5[4])), "=r"(*reinterpret_cast<uint32_t*>(&ab_5[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ab_5[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ab_5[(4) + 3]))
                    : "r"(read_at_5 + 1024));
                float2 d_44 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_5[0]));
                float2 a_44 = make_float2(__uint_as_float(ab_5[0]), __uint_as_float(ab_5[1]));
                chains = fma_f32x2_rn_noftz(d_44, a_44, chains);
                float2 d_45 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_5[1]));
                float2 a_45 = make_float2(__uint_as_float(ab_5[2]), __uint_as_float(ab_5[3]));
                chains = fma_f32x2_rn_noftz(d_45, a_45, chains);
                float2 d_46 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_5[2]));
                float2 a_46 = make_float2(__uint_as_float(ab_5[4]), __uint_as_float(ab_5[5]));
                chains = fma_f32x2_rn_noftz(d_46, a_46, chains);
                float2 d_47 = cake_bf16x2_to_f32x2(__as_bf16x2(dv_5[3]));
                float2 a_47 = make_float2(__uint_as_float(ab_5[6]), __uint_as_float(ab_5[7]));
                chains = fma_f32x2_rn_noftz(d_47, a_47, chains);
                float total;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(total) : "f"(chains.x), "f"(chains.y));
                float _shfl_xor_sync_341 = __shfl_xor_sync(0xFFFFFFFF, total, 16);
                total = total + _shfl_xor_sync_341;
                float _shfl_xor_sync_342 = __shfl_xor_sync(0xFFFFFFFF, total, 8);
                total = total + _shfl_xor_sync_342;
                float _shfl_xor_sync_343 = __shfl_xor_sync(0xFFFFFFFF, total, 4);
                total = total + _shfl_xor_sync_343;
                float _shfl_xor_sync_344 = __shfl_xor_sync(0xFFFFFFFF, total, 2);
                total = total + _shfl_xor_sync_344;
                float _shfl_xor_sync_345 = __shfl_xor_sync(0xFFFFFFFF, total, 1);
                total = total + _shfl_xor_sync_345;
                if (lane_1 == 0) {
                    *(reinterpret_cast<float*>(d_weight + row) + (0)) = total;
                }
            }
            __syncthreads();
        }
    }
}

} // extern "C"
