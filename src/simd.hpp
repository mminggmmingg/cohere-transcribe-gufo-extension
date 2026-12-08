// AVX-512 kernels for the CPU work beside the NPU: exp, gates, softmax and
// the attention of one head. Every Strix Halo CPU has AVX-512.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "bf16.hpp"

namespace cohere_transcribe {

/// 16 bf16 values as floats.
inline __m512 LoadBf16(const std::uint16_t* p) {
  const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
}

/// exp(x), about 1 ulp, clamped to +-87.
inline __m512 Exp(__m512 x) {
  x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)),
                    _mm512_set1_ps(87.f));
  const __m512 n =
      _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)),
                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 r =
      _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f),
                       _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x));
  __m512 p = _mm512_set1_ps(1.98756912e-4f);
  for (const float c : {1.39304355e-3f, 8.33345205e-3f, 4.16664124e-2f,
                        1.66666672e-1f, 0.5f, 1.f, 1.f})
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
  return _mm512_scalef_ps(p, n);
}

/// value * sigmoid(gate): SiLU when both are the same.
inline __m512 Gate(__m512 value, __m512 gate) {
  const __m512 e = Exp(_mm512_sub_ps(_mm512_setzero_ps(), gate));
  return _mm512_div_ps(value, _mm512_add_ps(_mm512_set1_ps(1.f), e));
}

inline void Softmax(float* x, int n) {
  float top = x[0], sum = 0;
  for (int i = 1; i < n; ++i)
    top = std::max(top, x[i]);
  for (int i = 0; i < n; i += 16) {
    const __mmask16 live = n - i >= 16 ? 0xffff : (1u << (n - i)) - 1;
    const __m512 e = _mm512_maskz_mov_ps(
        live, Exp(_mm512_sub_ps(_mm512_maskz_loadu_ps(live, x + i),
                                _mm512_set1_ps(top))));
    _mm512_mask_storeu_ps(x + i, live, e);
    sum += _mm512_reduce_add_ps(e);
  }
  for (int i = 0; i < n; ++i)
    x[i] /= sum;
}

/// out = softmax(q k^T * scale) v over `rows` rows of one head of kDim values
/// (a multiple of 16). q, k and v rows lie `stride` floats apart, output rows
/// `out_stride`.
template<int kDim>
void HeadAttention(const float* q, const float* k, const float* v,
                   std::size_t stride, int rows, float scale, float* out,
                   std::size_t out_stride) {
  constexpr int kQueries = 12;  // rows at once: 24 accumulators
  constexpr int kRegs = kDim / 16;
  static thread_local std::vector<float> keys, scores, values;
  const int panels = (rows + 15) / 16, even = (panels + 1) / 2 * 2;
  const std::size_t score_row = std::size_t(even) * 16;
  keys.assign(score_row * kDim, 0.f);
  scores.resize(kQueries * score_row);
  values.resize(std::size_t(rows) * kDim);
  // Keys in panels of 16 rows, so one load covers 16 scores.
  for (int t = 0; t < rows; ++t) {
    float* p = keys.data() + std::size_t(t / 16) * kDim * 16 + t % 16;
    for (int d = 0; d < kDim; ++d)
      p[d * 16] = k[t * stride + d];
    std::copy_n(v + t * stride, kDim, values.data() + std::size_t(t) * kDim);
  }
  const __mmask16 tail = rows % 16 ? (1u << (rows % 16)) - 1 : 0xffff;
  for (int first = 0; first < rows; first += kQueries) {
    const int n = std::min(kQueries, rows - first);
    for (int p = 0; p < even; p += 2) {
      __m512 acc[kQueries][2];
      for (auto& a : acc)
        a[0] = a[1] = _mm512_setzero_ps();
      const float* k0 = keys.data() + std::size_t(p) * kDim * 16;
      const float* k1 = k0 + kDim * 16;
      for (int d = 0; d < kDim; ++d) {
        const __m512 x0 = _mm512_loadu_ps(k0 + d * 16);
        const __m512 x1 = _mm512_loadu_ps(k1 + d * 16);
#pragma GCC unroll 12
        for (int i = 0; i < kQueries; ++i) {
          const int row = first + (i < n ? i : 0);
          const __m512 b = _mm512_set1_ps(q[std::size_t(row) * stride + d]);
          acc[i][0] = _mm512_fmadd_ps(b, x0, acc[i][0]);
          acc[i][1] = _mm512_fmadd_ps(b, x1, acc[i][1]);
        }
      }
      for (int i = 0; i < n; ++i) {
        float* s = scores.data() + i * score_row + p * 16;
        _mm512_storeu_ps(s, acc[i][0]);
        _mm512_storeu_ps(s + 16, acc[i][1]);
      }
    }
    for (int i = 0; i < n; ++i) {
      float* s = scores.data() + i * score_row;
      const auto live = [&](int p) { return p + 1 < panels ? 0xffff : tail; };
      __m512 top = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
      for (int p = 0; p < panels; ++p) {
        const __m512 x =
            _mm512_mul_ps(_mm512_loadu_ps(s + p * 16), _mm512_set1_ps(scale));
        _mm512_storeu_ps(s + p * 16, x);
        top = _mm512_mask_max_ps(top, live(p), top, x);
      }
      top = _mm512_set1_ps(_mm512_reduce_max_ps(top));
      __m512 sum = _mm512_setzero_ps();
      for (int p = 0; p < panels; ++p) {
        const __m512 e = _mm512_maskz_mov_ps(
            live(p), Exp(_mm512_sub_ps(_mm512_loadu_ps(s + p * 16), top)));
        _mm512_storeu_ps(s + p * 16, e);
        sum = _mm512_add_ps(sum, e);
      }
      const __m512 inverse = _mm512_set1_ps(1.f / _mm512_reduce_add_ps(sum));
      for (int p = 0; p < panels; ++p)
        _mm512_storeu_ps(s + p * 16,
                         _mm512_mul_ps(_mm512_loadu_ps(s + p * 16), inverse));
    }
    for (int i = 0; i < n; i += 2) {  // two output rows per pass over values
      const bool two = i + 1 < n;
      const float* s0 = scores.data() + i * score_row;
      const float* s1 = two ? s0 + score_row : s0;
      __m512 acc[2][kRegs];
      for (auto& row : acc)
        for (auto& a : row)
          a = _mm512_setzero_ps();
      for (int t = 0; t < rows; ++t) {
        const __m512 b0 = _mm512_set1_ps(s0[t]), b1 = _mm512_set1_ps(s1[t]);
        const float* x = values.data() + std::size_t(t) * kDim;
#pragma GCC unroll 10
        for (int z = 0; z < kRegs; ++z) {
          const __m512 y = _mm512_loadu_ps(x + z * 16);
          acc[0][z] = _mm512_fmadd_ps(b0, y, acc[0][z]);
          acc[1][z] = _mm512_fmadd_ps(b1, y, acc[1][z]);
        }
      }
      for (int r = 0; r <= int(two); ++r)
        for (int z = 0; z < kRegs; ++z)
          _mm512_storeu_ps(
              out + std::size_t(first + i + r) * out_stride + z * 16,
              acc[r][z]);
    }
  }
}

}  // namespace cohere_transcribe
