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

// Row stages for the deterministic policy loss. The vocabulary buffer is
// overwritten by dZ in the BF16 path. Each pass has one writer per column.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include "cake_ffi_checks.h"

namespace {
using tvm::ffi::TensorView;
using BF16 = __nv_bfloat16;
using Index = int64_t;
constexpr int Threads = 256;
constexpr int Tile = 2048;

// Shared integer atomics only build sets. Floating-point reductions always
// follow the same tree, including for a partially occupied last tile.
template <bool Maximum = false>
__device__ float reduce(float x) {
  __shared__ float scratch[8];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  #pragma unroll
  for (int i = 16; i; i /= 2) {
    float y = __shfl_xor_sync(0xffffffff, x, i);
    x = Maximum ? fmaxf(x, y) : x + y;
  }
  __syncthreads();
  if (!lane) scratch[warp] = x;
  __syncthreads();
  x = scratch[lane % 8];
  #pragma unroll
  for (int i = 4; i; i /= 2) {
    float y = __shfl_xor_sync(0xffffffff, x, i);
    x = Maximum ? fmaxf(x, y) : x + y;
  }
  return x;
}

// A row of projection statistics contains one (max, sum-exp) pair per
// 256 BF16 logits. For K <= 32, a warp can group the captured IDs by tile.
// Reuse untouched tiles and read only the touched tiles to separate the two
// positive sums. The shared bitmap covers at most 1024 tiles (V <= 262144).
__device__ __forceinline__ float tail_from_gemm_stats(
    const BF16* z, const float2* stats, const int* ids, int k, int v, unsigned* mask) {
  static_assert(Threads == 256);
  constexpr unsigned Full = 0xffffffffu;
  __shared__ unsigned touched[32];  // One bit per 256-column GEMM tile.
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tiles = v / 256;
  if (!warp) touched[lane] = 0;
  int id = lane < k ? ids[lane] : -1;
  if (unsigned(id) >= unsigned(v)) id = -1;
  const int tile = id >> 8;
  const unsigned same = __match_any_sync(Full, tile);
  __syncthreads();
  if (!warp && id >= 0) {
    atomicOr(touched + (tile >> 5), 1u << (tile & 31));
    atomicOr(mask + (id >> 5), 1u << (id & 31));
  }

  float2 part[4];
  float m = -CUDART_INF_F;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    int t = threadIdx.x + i * Threads;
    part[i] = t < tiles ? stats[t] : make_float2(-CUDART_INF_F, 0.f);
    m = fmaxf(m, part[i].x);
  }
  m = reduce<true>(m);  // Includes a CTA barrier after marking touched tiles.
  float outside = 0.f, inside = 0.f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    int t = threadIdx.x + i * Threads;
    unsigned hit = (touched[t >> 5] >> (t & 31)) & 1u;
    if (t < tiles && !hit)
      outside = fmaf(part[i].y, expf(part[i].x - m), outside);
  }

  // Each warp sees the 32 ids in its lanes. The first lane of each group
  // assigns one tile to a warp. Iterate set bits in a fixed order, even
  // when multiple captured columns occupy the same lane of the same tile.
  for (int j = warp; j < k; j += Threads / 32) {
    unsigned members = __shfl_sync(Full, same, j);
    int t = __shfl_sync(Full, tile, j);
    if (t < 0 || __ffs(members) - 1 != j) continue;
    unsigned bits = 0;
    do {
      const int c = __shfl_sync(Full, id, __ffs(members) - 1);
      bits |= unsigned((c & 31) == lane) << ((c >> 5) & 7);
      members &= members - 1;
    } while (members);
    float tile_outside = 0.f, tile_inside = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float p = expf(float(z[t * 256 + i * 32 + lane]) - m);
      const bool keep = bits & (1u << i);
      tile_inside += keep ? p : 0.f;
      tile_outside += keep ? 0.f : p;
    }
    inside += tile_inside;
    outside += tile_outside;
  }
  outside = reduce(outside);
  inside = reduce(inside);
  return outside / (outside + inside);
}

__global__ void screen_tail(const BF16* z, const float2* stats,
                            const Index* labels, const Index* rows,
                            const int* ids, int k, int v, unsigned* mask,
                            float* mass, const float* qtail, float cap) {
  const Index r = blockIdx.x;
  if (labels[r] < 0) {
    if (!threadIdx.x) mass[r] = 0.f;
    return;
  }
  const Index src = rows ? rows[r] : r;
  const float p = tail_from_gemm_stats(
      z + r*v, stats + r*(v/256), ids + src*k, k, v,
      mask + r*(v/32));
  // Only skip a full reduction when phi is zero. Allow one absolute error
  // budget for each positive sum. Near the cap or above it, -1 requests
  // the original reduction order, including for the strict equality test.
  constexpr float Margin = 2 * 1e-6f;
  if (!threadIdx.x) mass[r] = p + Margin < cap * qtail[src] ? p : -1.f;
}

__global__ void check_capture(const Index* labels, const int* ids, const float* logq,
                              const float* qtail, int k, int v, int* valid) {
  Index r = blockIdx.x;
  if (labels[r] < 0) return;
  __shared__ int seen[2048];
  for (int i = threadIdx.x; i < 2048; i += Threads) seen[i] = -1;
  __syncthreads();
  bool bad = !(qtail[r] >= 0 && qtail[r] <= 1);
  for (int i = threadIdx.x; i < k; i += Threads) {
    int id = ids[r*k+i];
    float q = logq[r*k+i];
    if (id < 0 || id >= v || !isfinite(q) || q > 0) {
      bad = true;
      continue;
    }
    // At most K <= 1024 of 2048 slots are occupied.
    unsigned slot = (unsigned(id) * 2654435769u) >> 21;
    while (true) {
      int previous = atomicCAS(&seen[slot], -1, id);
      if (previous == id) bad = true;
      if (previous == -1 || previous == id) break;
      slot = (slot + 1) & 2047;
    }
  }
  if (__syncthreads_or(bad) && !threadIdx.x) atomicExch(valid, 0);
}

__global__ void mark_ids(const Index* labels, const Index* rows, const int* ids,
                         int k, int v, unsigned* mask) {
  Index r = blockIdx.x;
  if (labels && labels[r] < 0) return;
  Index src = rows ? rows[r] : r;
  for (int i = threadIdx.x; i < k; i += Threads) {
    int id = ids[src*k+i];
    if (unsigned(id) < unsigned(v))
      atomicOr(mask + (r*v+id)/32, 1u << (id & 31));
  }
}

// Sum the tail directly and normalize by a second positive sum. Avoid
// subtracting near-unit captured mass or exp(z - rounded_lse) at large offsets.
template <class T, bool Tail, bool Guard = false>
__global__ void partials(const T* z, const unsigned* mask, int v, float4* out,
                         const float* gate = nullptr) {
  if (Guard && gate[blockIdx.y] >= 0.f) return;
  const Index r = blockIdx.y;
  const int start = blockIdx.x * Tile;
  const int col = start + threadIdx.x;
  const int lane = threadIdx.x % 32;
  // The first eight lanes fetch the warp's eight mask words once. Broadcast
  // one word per iteration without changing the FP32 accumulation order.
  static_assert(Tile / Threads <= 32);
  const int word = (threadIdx.x / 32) + lane * (Threads / 32);
  unsigned bits = 0;
  if (Tail && lane < Tile/Threads && start + word*32 < v)
    bits = mask[(r*v + start)/32 + word];
  float a[Tile/Threads], m = -CUDART_INF_F;
  z += r*v;
  #pragma unroll
  for (int i = 0; i < Tile/Threads; ++i) {
    int j = col + i * Threads;
    a[i] = j < v ? float(z[j]) : -CUDART_INF_F;
    m = fmaxf(m, a[i]);
  }
  m = reduce<true>(m);
  float all = 0, tail = 0;
  #pragma unroll
  for (int i = 0; i < Tile/Threads; ++i) {
    float p = expf(a[i] - m);
    all += p;
    if (Tail) {
      unsigned chunk = __shfl_sync(0xffffffff, bits, i);
      tail += (chunk & (1u << lane)) ? 0.f : p;
    }
  }
  all = reduce(all);
  if (Tail) tail = reduce(tail);
  if (!threadIdx.x) out[r*gridDim.x+blockIdx.x] = make_float4(m, all, tail, 0);
}

template <bool Tail, bool Guard = false>
__global__ void normalize(const float4* parts, int tiles, float* result, float* logsum) {
  if (Guard && result[blockIdx.x] >= 0.f) return;
  int r = blockIdx.x;
  parts += Index(r)*tiles;
  float m = -CUDART_INF_F;
  for (int i = threadIdx.x; i < tiles; i += Threads) m = fmaxf(m, parts[i].x);
  m = reduce<true>(m);
  float all = 0, tail = 0;
  for (int i = threadIdx.x; i < tiles; i += Threads) {
    float4 part = parts[i];
    float scale = expf(part.x - m);
    all += part.y * scale;
    if (Tail) tail += part.z * scale;
  }
  all = reduce(all);
  if (Tail) tail = reduce(tail);
  if (!threadIdx.x) {
    if (Tail) result[r] = tail / all;
    else {
      result[r] = m;
      logsum[r] = logf(all);
    }
  }
}

struct Sample {
  float d, term;
};

__device__ Sample sample(float lp, float infer, float w, float cap, bool truncate) {
  float ratio = expf(lp - infer);
  float f = fminf(ratio, cap);
  return {(truncate || ratio <= cap) ? -w * f : 0.f, w * f};
}

__device__ void store(BF16* dz, Index pos, float s, bool label, float* residual) {
  BF16 hi = __float2bfloat16_rn(s);
  dz[pos] = hi;
  if (label) *residual = isfinite(float(hi)) ? s - float(hi) : 0.f;
}

__global__ void centered(const BF16* z, const Index* labels, const Index* rows, const int* ids,
                         const float* logq, const float* qtail, const float* ptail,
                         const float* lse, const float* logp, const float* infer,
                         const float* weights, float* d, float* term, float* coeff,
                         BF16* fix, float* residual, int k, int v,
                         float cap, float logcap, bool truncate) {
  Index r = blockIdx.x, y = labels[r];
  if (y < 0) {
    if (!threadIdx.x) {
      coeff[r] = d[r] = term[r] = 0;
      if (residual) residual[r] = 0.f;
    }
    return;
  }
  Index src = rows ? rows[r] : r;
  float w = weights[r], tail = ptail[r], limit = cap * qtail[src];
  float phi = tail > limit ? (truncate ? 1.f - limit / tail : 1.f) : 0.f;
  Sample s = sample(logp[r], infer[r], w, cap, truncate);
  int col[4];
  float p[4], removed[4], mass = 0, center = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    int j = threadIdx.x + i * Threads;
    col[i] = j < k ? ids[src*k+j] : -1;
    if (unsigned(col[i]) < unsigned(v)) {
      float lp = float(z[r*v + col[i]]) - lse[r];
      float lq = logq[src*k+j];
      p[i] = expf(lp);
      // The exact same decision and removed mass serve both M and dZ.
      removed[i] = lp - lq > logcap ? (truncate ? p[i] - cap * expf(lq) : p[i]) : 0.f;
      mass += removed[i];
      center += (phi * p[i] - removed[i]) * lp;
    }
  }
  mass = reduce(mass) + phi * tail;
  center = reduce(center);
  if (!threadIdx.x) {
    d[r] = s.d;
    term[r] = s.term - w * center;  // loss_reduce negates the sum
    coeff[r] = w * (mass - phi);
  }
  if (!residual) return;
  // Save the K exceptional columns and the label before the vectorized
  // dense pass overwrites the logits. Slot K always holds the label.
  bool hit = false;
  fix += r*(k+1);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (unsigned(col[i]) < unsigned(v)) {
      bool label = col[i] == y;
      float first = __fmul_rn(s.d, float(label) - p[i]);
      float grad = first + w * (p[i] * mass - removed[i]);
      hit |= label;
      store(fix, label ? k : int(threadIdx.x) + i*Threads, grad, label, residual+r);
    }
  }
  if (!__syncthreads_or(hit) && !threadIdx.x) {
    if (y >= v) {
      residual[r] = 0.f;
      return;
    }
    float py = expf(float(z[r*v + y]) - lse[r]);
    float first = __fmul_rn(s.d, 1.f - py);
    float c = w * (mass - phi);
    store(fix, k, first + c * py, true, residual+r);
  }
}

// No per-column mask or label branch. The following kernel restores the
// sparse exceptions once, after this streaming read/write of aligned packs.
template <int Groups>
__global__ void dense_tail(BF16* dz, const Index* labels, const float* lse,
                           const float* d, const float* coeff, int v) {
  int r = blockIdx.y;
  const int start = blockIdx.x * Groups * blockDim.x + threadIdx.x;
  const Index base = Index(r)*(v/8);
  auto out = reinterpret_cast<uint4*>(dz) + base;
  if (labels[r] < 0) {
    for (int g = 0; g < Groups; ++g)
      if (start + g*blockDim.x < v/8) out[start + g*blockDim.x] = make_uint4(0, 0, 0, 0);
    return;
  }
  float ls = lse[r], scale = d[r], c = coeff[r];
  uint4 buf[Groups];
  #pragma unroll
  for (int g = 0; g < Groups; ++g) {
    const int vi = start + g*blockDim.x;
    if (vi < v/8) buf[g] = out[vi];
  }
  #pragma unroll
  for (int g = 0; g < Groups; ++g) {
    const int vi = start + g*blockDim.x;
    if (vi >= v/8) break;
    unsigned a[4] = {buf[g].x, buf[g].y, buf[g].z, buf[g].w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float lo = expf(__uint_as_float(a[i] << 16) - ls);
      float hi = expf(__uint_as_float(a[i] & 0xffff0000u) - ls);
      float p = __fmul_rn(scale, 0.f - lo) + c * lo;
      float q = __fmul_rn(scale, 0.f - hi) + c * hi;
      __nv_bfloat162 pair = __floats2bfloat162_rn(p, q);
      a[i] = __bfloat16_as_ushort(pair.x) | (unsigned(__bfloat16_as_ushort(pair.y)) << 16);
    }
    out[vi] = make_uint4(a[0], a[1], a[2], a[3]);
  }
}

__global__ void scatter_fixes(BF16* z, const Index* labels, const Index* rows,
                              const int* ids, const BF16* fix, int k, int v) {
  const Index r = blockIdx.x;
  const Index y = labels[r];
  if (y < 0) return;
  Index src = rows ? rows[r] : r;
  for (int j = threadIdx.x; j < k; j += blockDim.x) {
    int col = ids[src*k+j];
    if (unsigned(col) < unsigned(v) && col != y) z[r*v + col] = fix[r*(k+1) + j];
  }
  if (!threadIdx.x && y < v) z[r*v + y] = fix[r*(k+1) + k];
}

// In FP32 mode keep the two parts of logsumexp separate. Subtract the
// maximum first, also on the label, so an offset cannot erase the log sum.
template <bool Precise>
__global__ void policy(const float* z, const Index* labels, const float* m, const float* ls,
                       float* logp, const float* infer, const float* weights,
                       float* d, float* term, int n, int v, float cap) {
  Index r = blockIdx.x * Threads + threadIdx.x;
  if (r >= n) return;
  Index y = labels[r];
  bool valid = y >= 0 && y < v;
  if (Precise) logp[r] = valid ? (z[r*v+y] - m[r]) - ls[r] : 0.f;
  Sample s = valid ? sample(logp[r], infer[r], weights[r], cap, false) : Sample{0.f, 0.f};
  d[r] = s.d;
  term[r] = s.term;
}

// One thread owns eight contiguous columns of a row. Both buffers come
// from aligned allocations, and the LM-head vocabulary is a multiple of 256.
struct alignas(16) PackedPolicyDz {
  __nv_bfloat162 a, b, c, d;
};

__global__ void gradient_fp32_packed(
    BF16* __restrict__ dz, const float* __restrict__ z, const Index* labels,
    const float* m, const float* ls, const float* d, float* residual, int v) {
  static_assert(Tile == 8 * Threads);
  static_assert(sizeof(PackedPolicyDz) == 16);
  const Index r = blockIdx.y;
  const int col = blockIdx.x * Tile + threadIdx.x * 8;
  if (col >= v) return;
  const Index pos = r * v + col;
  const Index y = labels[r];
  if (y < 0 || y >= v) {
    if (!col) residual[r] = 0.f;
    if (y < 0) {
      *reinterpret_cast<uint4*>(dz + pos) = make_uint4(0, 0, 0, 0);
      return;
    }
  }

  const float4 a = *reinterpret_cast<const float4*>(z + pos);
  const float4 b = *reinterpret_cast<const float4*>(z + pos + 4);
  const float values[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  const float maximum = m[r], logsum = ls[r], scale = d[r];
  const int label = y < v ? int(y) : -1;
  float grad[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float p = expf((values[i] - maximum) - logsum);
    grad[i] = __fmul_rn(scale, float(label == col + i) - p);
  }
  *reinterpret_cast<PackedPolicyDz*>(dz + pos) = {
      __float22bfloat162_rn(make_float2(grad[0], grad[1])),
      __float22bfloat162_rn(make_float2(grad[2], grad[3])),
      __float22bfloat162_rn(make_float2(grad[4], grad[5])),
      __float22bfloat162_rn(make_float2(grad[6], grad[7]))};
  if (label >= col && label < col + 8) {
    // Select from registers only in the vector containing the label.
    float s = grad[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i)
      if (label == col + i) s = grad[i];
    const float hi = float(__float2bfloat16_rn(s));
    residual[r] = isfinite(hi) ? s - hi : 0.f;
  }
}

template <class T>
T* ptr(TensorView t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}

cudaStream_t stream(TensorView t) {
  auto dev = t.device();
  return static_cast<cudaStream_t>(TVMFFIEnvGetStream(dev.device_type, dev.device_id));
}

void checked() {
  auto status = cudaGetLastError();
  TVM_FFI_CHECK(status == cudaSuccess, RuntimeError) << cudaGetErrorString(status);
}

void Check(TensorView labels, TensorView ids, TensorView logq, TensorView qtail,
           int64_t vocab, TensorView valid) {
  tvm::ffi::CUDADeviceGuard guard(labels.device().device_id);
  check_capture<<<labels.size(0), Threads, 0, stream(labels)>>>(
      ptr<Index>(labels), ptr<int>(ids), ptr<float>(logq), ptr<float>(qtail),
      ids.size(1), vocab, ptr<int>(valid));
  checked();
}

void Tail(TensorView z, TensorView labels, TensorView rows, TensorView ids,
          TensorView mask, TensorView parts, TensorView mass,
          TensorView stats, TensorView qtail, double cap) {
  tvm::ffi::CUDADeviceGuard guard(z.device().device_id);
  int n = z.size(0), v = z.size(1), tiles = (v + Tile - 1) / Tile;
  cudaStream_t s = stream(z);
  auto idx = rows.size(0) ? ptr<Index>(rows) : nullptr;
  if (stats.size(0)) {
    screen_tail<<<n, Threads, 0, s>>>(
        ptr<BF16>(z), ptr<float2>(stats), ptr<Index>(labels), idx, ptr<int>(ids),
        ids.size(1), v, ptr<unsigned>(mask), ptr<float>(mass), ptr<float>(qtail), cap);
    partials<BF16, true, true><<<dim3(tiles, n), Threads, 0, s>>>(
        ptr<BF16>(z), ptr<unsigned>(mask), v, ptr<float4>(parts), ptr<float>(mass));
    normalize<true, true><<<n, Threads, 0, s>>>(
        ptr<float4>(parts), tiles, ptr<float>(mass), nullptr);
  } else {
    mark_ids<<<n, Threads, 0, s>>>(
        labels.size(0) ? ptr<Index>(labels) : nullptr, idx,
        ptr<int>(ids), ids.size(1), v, ptr<unsigned>(mask));
    partials<BF16, true><<<dim3(tiles, n), Threads, 0, s>>>(
        ptr<BF16>(z), ptr<unsigned>(mask), v, ptr<float4>(parts));
    normalize<true><<<n, Threads, 0, s>>>(
        ptr<float4>(parts), tiles, ptr<float>(mass), nullptr);
  }
  checked();
}

void Center(TensorView z, TensorView labels, TensorView rows, TensorView ids, TensorView logq,
            TensorView qtail, TensorView mass, TensorView fix, TensorView lse, TensorView logp,
            TensorView infer, TensorView weights, TensorView d, TensorView term, TensorView coeff,
            TensorView residual, double cap, double logcap, bool truncate) {
  tvm::ffi::CUDADeviceGuard guard(z.device().device_id);
  int n = z.size(0), v = z.size(1);
  cudaStream_t s = stream(z);
  auto rl = residual.size(0) ? ptr<float>(residual) : nullptr;
  auto idx = rows.size(0) ? ptr<Index>(rows) : nullptr;
  const int k = ids.size(1);
  centered<<<n, Threads, 0, s>>>(
      ptr<BF16>(z), ptr<Index>(labels), idx,
      ptr<int>(ids), ptr<float>(logq), ptr<float>(qtail), ptr<float>(mass), ptr<float>(lse),
      ptr<float>(logp), ptr<float>(infer), ptr<float>(weights), ptr<float>(d), ptr<float>(term),
      ptr<float>(coeff), ptr<BF16>(fix), rl, k, v, cap, logcap, truncate);
  if (rl) {
    constexpr int Packs = 4, Block = 128;
    constexpr int Columns = Packs * Block * 8;
    dense_tail<Packs><<<dim3((v+Columns-1)/Columns, n), Block, 0, s>>>(
        ptr<BF16>(z), ptr<Index>(labels), ptr<float>(lse), ptr<float>(d), ptr<float>(coeff), v);
    scatter_fixes<<<n, k <= 32 ? 32 : Threads, 0, s>>>(
        ptr<BF16>(z), ptr<Index>(labels), idx, ptr<int>(ids), ptr<BF16>(fix), k, v);
  }
  checked();
}

void Run(TensorView z, TensorView dz, TensorView labels, TensorView parts,
         TensorView m, TensorView ls, TensorView logp, TensorView infer, TensorView weights,
         TensorView d, TensorView term, TensorView residual, double cap) {
  tvm::ffi::CUDADeviceGuard guard(z.device().device_id);
  int n = z.size(0), v = z.size(1), tiles = (v+Tile-1)/Tile;
  cudaStream_t s = stream(z);
  if (z.dtype().code == kDLBfloat) {
    // The label and statistics are already available from the BF16 path.
    policy<false><<<(n+Threads-1)/Threads, Threads, 0, s>>>(
        nullptr, ptr<Index>(labels), nullptr, nullptr, ptr<float>(logp),
        ptr<float>(infer), ptr<float>(weights), ptr<float>(d), ptr<float>(term), n, v, cap);
  } else {
    partials<float, false><<<dim3(tiles, n), Threads, 0, s>>>(
        ptr<float>(z), nullptr, v, ptr<float4>(parts));
    normalize<false><<<n, Threads, 0, s>>>(
        ptr<float4>(parts), tiles, ptr<float>(m), ptr<float>(ls));
    policy<true><<<(n+Threads-1)/Threads, Threads, 0, s>>>(
        ptr<float>(z), ptr<Index>(labels), ptr<float>(m), ptr<float>(ls),
        ptr<float>(logp), ptr<float>(infer), ptr<float>(weights), ptr<float>(d),
        ptr<float>(term), n, v, cap);
    if (residual.size(0)) gradient_fp32_packed<<<dim3(tiles, n), Threads, 0, s>>>(
        ptr<BF16>(dz), ptr<float>(z), ptr<Index>(labels), ptr<float>(m),
        ptr<float>(ls), ptr<float>(d), ptr<float>(residual), v);
  }
  checked();
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(check, Check);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tail, Tail);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(center, Center);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(build_cuda_version, cake_ffi_build_cuda_version);
