#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#ifdef __CUDACC__
#define VSK_HD __host__ __device__
#else
#define VSK_HD
#endif

namespace verified_softmax {

namespace detail {

VSK_HD inline double exp_scalar(double x) noexcept {
#ifdef __CUDA_ARCH__
  return ::exp(x);
#else
  return std::exp(x);
#endif
}

VSK_HD inline float exp_scalar(float x) noexcept {
#ifdef __CUDA_ARCH__
  return ::expf(x);
#else
  return std::exp(x);
#endif
}

template <typename T>
VSK_HD inline T max_scalar(T a, T b) noexcept {
  return (a >= b) ? a : b;
}

}  // namespace detail

/// Milakov-Gimelshein (2018) online softmax reduction state (m, d), where
/// m is the running maximum and d = sum_i exp(x_i - m) is the shifted normalizer.
template <typename T>
struct OnlineSoftmaxState {
  T m;
  T d;
  bool valid;

  VSK_HD static constexpr OnlineSoftmaxState empty() noexcept {
    return OnlineSoftmaxState{T(0), T(0), false};
  }

  VSK_HD static constexpr OnlineSoftmaxState singleton(T x) noexcept {
    return OnlineSoftmaxState{x, T(1), true};
  }

  /// Associative block-merge operator (exact in real arithmetic).
  VSK_HD static inline OnlineSoftmaxState merge(
      const OnlineSoftmaxState& a,
      const OnlineSoftmaxState& b) noexcept {
    if (!a.valid) return b;
    if (!b.valid) return a;
    const T m_new = detail::max_scalar(a.m, b.m);
    const T sa = detail::exp_scalar(a.m - m_new);
    const T sb = detail::exp_scalar(b.m - m_new);
    return OnlineSoftmaxState{m_new, a.d * sa + b.d * sb, true};
  }

  VSK_HD inline void update(T x) noexcept {
    *this = merge(*this, singleton(x));
  }
};

/// FlashAttention-style tiled online attention state (m, d, o), where
/// m is the running score maximum, d = sum_i exp(s_i - m) is the normalizer,
/// and o = sum_i exp(s_i - m) * v_i is the unnormalized weighted value sum.
/// The normalized attention output is o / d.
template <typename T>
struct OnlineAttentionState {
  T m;
  T d;
  T o;
  bool valid;

  VSK_HD static constexpr OnlineAttentionState empty() noexcept {
    return OnlineAttentionState{T(0), T(0), T(0), false};
  }

  VSK_HD static constexpr OnlineAttentionState singleton(T score, T value) noexcept {
    return OnlineAttentionState{score, T(1), value, true};
  }

  /// Associative tile-merge operator (exact in real arithmetic).
  VSK_HD static inline OnlineAttentionState merge(
      const OnlineAttentionState& a,
      const OnlineAttentionState& b) noexcept {
    if (!a.valid) return b;
    if (!b.valid) return a;
    const T m_new = detail::max_scalar(a.m, b.m);
    const T sa = detail::exp_scalar(a.m - m_new);
    const T sb = detail::exp_scalar(b.m - m_new);
    return OnlineAttentionState{
        m_new,
        a.d * sa + b.d * sb,
        a.o * sa + b.o * sb,
        true};
  }

  VSK_HD inline void update(T score, T value) noexcept {
    *this = merge(*this, singleton(score, value));
  }

  VSK_HD inline T output() const noexcept {
    return valid ? (o / d) : T(0);
  }
};

/// Two-pass max-shifted safe softmax:
///   m = max_i x_i
///   d = sum_i exp(x_i - m)
///   out[i] = exp(x_i - m) / d
template <typename T>
VSK_HD inline OnlineSoftmaxState<T> safe_softmax(const T* x, T* out, std::size_t n) noexcept {
  if (n == 0) return OnlineSoftmaxState<T>::empty();
  T m = x[0];
  for (std::size_t i = 1; i < n; ++i) {
    m = detail::max_scalar(m, x[i]);
  }
  T d = T(0);
  for (std::size_t i = 0; i < n; ++i) {
    const T w = detail::exp_scalar(x[i] - m);
    out[i] = w;
    d += w;
  }
  for (std::size_t i = 0; i < n; ++i) {
    out[i] /= d;
  }
  return OnlineSoftmaxState<T>{m, d, true};
}

inline OnlineSoftmaxState<double> safe_softmax_fp64(
    const double* x, double* out, std::size_t n) noexcept {
  return safe_softmax<double>(x, out, n);
}

inline OnlineSoftmaxState<float> safe_softmax_fp32(
    const float* x, float* out, std::size_t n) noexcept {
  return safe_softmax<float>(x, out, n);
}

/// Single-pass online softmax state reduction.
template <typename T>
VSK_HD inline OnlineSoftmaxState<T> online_softmax_reduce(
    const T* x, std::size_t n) noexcept {
  OnlineSoftmaxState<T> st = OnlineSoftmaxState<T>::empty();
  for (std::size_t i = 0; i < n; ++i) {
    st.update(x[i]);
  }
  return st;
}

/// Single-pass reduction followed by normalization pass.
template <typename T>
VSK_HD inline OnlineSoftmaxState<T> online_softmax(
    const T* x, T* out, std::size_t n) noexcept {
  const OnlineSoftmaxState<T> st = online_softmax_reduce(x, n);
  if (!st.valid) return st;
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = detail::exp_scalar(x[i] - st.m) / st.d;
  }
  return st;
}

/// Tiled softmax state reduction with configurable tile size.
template <typename T>
VSK_HD inline OnlineSoftmaxState<T> tiled_softmax_reduce(
    const T* x, std::size_t n, std::size_t tile_size) noexcept {
  if (n == 0) return OnlineSoftmaxState<T>::empty();
  const std::size_t step = (tile_size == 0) ? n : tile_size;
  OnlineSoftmaxState<T> total = OnlineSoftmaxState<T>::empty();
  for (std::size_t start = 0; start < n; start += step) {
    const std::size_t end = (start + step < n) ? (start + step) : n;
    OnlineSoftmaxState<T> tile = OnlineSoftmaxState<T>::empty();
    for (std::size_t i = start; i < end; ++i) {
      tile.update(x[i]);
    }
    total = OnlineSoftmaxState<T>::merge(total, tile);
  }
  return total;
}

/// Tiled FlashAttention-style 1D scalar-value attention reduction.
template <typename T>
VSK_HD inline OnlineAttentionState<T> tiled_online_attention_1d_state(
    const T* scores, const T* values, std::size_t n, std::size_t tile_size) noexcept {
  if (n == 0) return OnlineAttentionState<T>::empty();
  const std::size_t step = (tile_size == 0) ? n : tile_size;
  OnlineAttentionState<T> total = OnlineAttentionState<T>::empty();
  for (std::size_t start = 0; start < n; start += step) {
    const std::size_t end = (start + step < n) ? (start + step) : n;
    OnlineAttentionState<T> tile = OnlineAttentionState<T>::empty();
    for (std::size_t i = start; i < end; ++i) {
      tile.update(scores[i], values[i]);
    }
    total = OnlineAttentionState<T>::merge(total, tile);
  }
  return total;
}

template <typename T>
VSK_HD inline T tiled_online_attention_1d(
    const T* scores, const T* values, std::size_t n, std::size_t tile_size) noexcept {
  return tiled_online_attention_1d_state(scores, values, n, tile_size).output();
}

/// Reference two-pass 1D attention: sum_i safe_softmax(scores)[i] * values[i].
template <typename T>
inline T two_pass_attention_1d(const T* scores, const T* values, std::size_t n) {
  if (n == 0) return T(0);
  std::vector<T> probs(n);
  safe_softmax<T>(scores, probs.data(), n);
  T acc = T(0);
  for (std::size_t i = 0; i < n; ++i) {
    acc += probs[i] * values[i];
  }
  return acc;
}

#ifdef __CUDACC__
/// CUDA block-level tiled online softmax kernel (one row per block).
template <typename T, int BLOCK_DIM = 256>
__global__ void cuda_online_softmax_rows_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    std::size_t num_rows,
    std::size_t row_len) {
  const std::size_t row = blockIdx.x;
  if (row >= num_rows || row_len == 0) return;
  const T* row_in = input + row * row_len;
  T* row_out = output + row * row_len;

  OnlineSoftmaxState<T> local = OnlineSoftmaxState<T>::empty();
  for (std::size_t i = threadIdx.x; i < row_len; i += blockDim.x) {
    local.update(row_in[i]);
  }

  __shared__ OnlineSoftmaxState<T> shared[BLOCK_DIM];
  shared[threadIdx.x] = local;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] = OnlineSoftmaxState<T>::merge(
          shared[threadIdx.x], shared[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  const OnlineSoftmaxState<T> total = shared[0];
  for (std::size_t i = threadIdx.x; i < row_len; i += blockDim.x) {
    row_out[i] = detail::exp_scalar(row_in[i] - total.m) / total.d;
  }
}
#endif  // __CUDACC__

}  // namespace verified_softmax
