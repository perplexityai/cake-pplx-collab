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
// overwritten by dZ in the BF16 path. Each column has exactly one writer.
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

__device__ bool captured(const unsigned* mask, Index pos) {
  return (mask[pos/32] >> (pos & 31)) & 1;
}

// Sum the tail directly and normalize by a second positive sum. Avoid
// subtracting near-unit captured mass or exp(z - rounded_lse) at large offsets.
template <class T, bool Tail>
__global__ void partials(const T* z, const unsigned* mask, int v, float4* out) {
  Index r = blockIdx.y, start = blockIdx.x * Tile;
  float a[Tile/Threads], m = -CUDART_INF_F;
  #pragma unroll
  for (int i = 0; i < Tile/Threads; ++i) {
    Index col = start + i * Threads + threadIdx.x;
    a[i] = col < v ? float(z[r*v + col]) : -CUDART_INF_F;
    m = fmaxf(m, a[i]);
  }
  m = reduce<true>(m);
  float all = 0, tail = 0;
  #pragma unroll
  for (int i = 0; i < Tile/Threads; ++i) {
    Index col = start + i * Threads + threadIdx.x;
    float p = expf(a[i] - m);
    all += p;
    if (Tail && col < v && !captured(mask, r*v + col)) tail += p;
  }
  all = reduce(all);
  if (Tail) tail = reduce(tail);
  if (!threadIdx.x) out[r*gridDim.x+blockIdx.x] = make_float4(m, all, tail, 0);
}

template <bool Tail>
__global__ void normalize(const float4* parts, int tiles, float* result, float* logsum) {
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

__global__ void centered(BF16* z, const Index* labels, const Index* rows, const int* ids,
                         const float* logq, const float* qtail, const float* ptail,
                         const float* lse, const float* logp, const float* infer,
                         const float* weights, float* d, float* term, float* coeff,
                         float* residual, int k, int v, float cap, float logcap, bool truncate) {
  Index r = blockIdx.x, y = labels[r];
  if (y < 0) {
    if (!threadIdx.x) coeff[r] = d[r] = term[r] = 0;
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
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (unsigned(col[i]) < unsigned(v)) {
      bool label = col[i] == y;
      float first = __fmul_rn(s.d, float(label) - p[i]);
      float grad = first + w * (p[i] * mass - removed[i]);
      store(z, r*v + col[i], grad, label, residual+r);
    }
  }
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

template <bool Precise>
__global__ void gradient(BF16* dz, const float* z, const Index* labels,
                         const unsigned* mask, const float* m, const float* ls,
                         const float* d, const float* coeff, float* residual, int v) {
  Index r = blockIdx.y, y = labels[r];
  if ((y < 0 || y >= v) && !threadIdx.x && !blockIdx.x) residual[r] = 0;
  #pragma unroll
  for (int i = 0; i < Tile/Threads; ++i) {
    int col = blockIdx.x * Tile + i * Threads + threadIdx.x;
    if (col >= v) break;
    Index pos = r*v + col;
    if (!Precise && captured(mask, pos)) continue;  // already written by centered
    if (y < 0) {
      dz[pos] = __float2bfloat16_rn(0.f);
      continue;
    }
    float lp = Precise ? (z[pos] - m[r]) - ls[r] : float(dz[pos]) - m[r];
    float p = expf(lp);
    float first = __fmul_rn(d[r], float(y == col) - p);
    store(dz, pos, Precise ? first : first + coeff[r] * p, y == col, residual+r);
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
          TensorView mask, TensorView parts, TensorView mass) {
  tvm::ffi::CUDADeviceGuard guard(z.device().device_id);
  int n = z.size(0), v = z.size(1), tiles = (v + Tile - 1) / Tile;
  cudaStream_t s = stream(z);
  mark_ids<<<n, Threads, 0, s>>>(
      labels.size(0) ? ptr<Index>(labels) : nullptr, rows.size(0) ? ptr<Index>(rows) : nullptr,
      ptr<int>(ids), ids.size(1), v, ptr<unsigned>(mask));
  partials<BF16, true><<<dim3(tiles, n), Threads, 0, s>>>(
      ptr<BF16>(z), ptr<unsigned>(mask), v, ptr<float4>(parts));
  normalize<true><<<n, Threads, 0, s>>>(ptr<float4>(parts), tiles, ptr<float>(mass), nullptr);
  checked();
}

void Center(TensorView z, TensorView labels, TensorView rows, TensorView ids, TensorView logq,
            TensorView qtail, TensorView mass, TensorView mask, TensorView lse, TensorView logp,
            TensorView infer, TensorView weights, TensorView d, TensorView term, TensorView coeff,
            TensorView residual, double cap, double logcap, bool truncate) {
  tvm::ffi::CUDADeviceGuard guard(z.device().device_id);
  int n = z.size(0), v = z.size(1);
  cudaStream_t s = stream(z);
  auto rl = residual.size(0) ? ptr<float>(residual) : nullptr;
  centered<<<n, Threads, 0, s>>>(
      ptr<BF16>(z), ptr<Index>(labels), rows.size(0) ? ptr<Index>(rows) : nullptr,
      ptr<int>(ids), ptr<float>(logq), ptr<float>(qtail), ptr<float>(mass), ptr<float>(lse),
      ptr<float>(logp), ptr<float>(infer), ptr<float>(weights), ptr<float>(d), ptr<float>(term),
      ptr<float>(coeff), rl, ids.size(1), v, cap, logcap, truncate);
  if (rl) gradient<false><<<dim3((v+Tile-1)/Tile, n), Threads, 0, s>>>(
      ptr<BF16>(z), nullptr, ptr<Index>(labels), ptr<unsigned>(mask), ptr<float>(lse),
      nullptr, ptr<float>(d), ptr<float>(coeff), rl, v);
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
    if (residual.size(0)) gradient<true><<<dim3(tiles, n), Threads, 0, s>>>(
        ptr<BF16>(dz), ptr<float>(z), ptr<Index>(labels), nullptr, ptr<float>(m),
        ptr<float>(ls), ptr<float>(d), nullptr, ptr<float>(residual), v);
  }
  checked();
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(check, Check);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tail, Tail);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(center, Center);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(build_cuda_version, cake_ffi_build_cuda_version);
