// Matrix-vector products in int8 with AVX-512 VNNI.
#include "int8_matrix.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>

#include "bf16.hpp"

namespace cohere_transcribe {

void Int8Matrix::SetRow(int row, const std::uint16_t* bf16) {
  for (int b = 0; b < inputs_ / kBlock; ++b) {
    const std::uint16_t* x = bf16 + b * kBlock;
    const std::size_t at = std::size_t(row) * (inputs_ / kBlock) + b;
    float top = 0;
    for (int i = 0; i < kBlock; ++i)
      top = std::max(top, std::fabs(FromBf16(x[i])));
    const float scale = top / 127.f, inverse = scale > 0 ? 1.f / scale : 0.f;
    int sum = 0;
    for (int i = 0; i < kBlock; ++i) {
      const auto w = std::int8_t(std::lrintf(FromBf16(x[i]) * inverse));
      weights_[at * kBlock + i] = w;
      sum += w;
    }
    scales_[at] = scale;
    offsets_[at] = -128.f * float(sum) * scale;  // undoes value + 128
  }
}

void Int8Matrix::Quantize(const float* x, int n, Vector* out) {
  for (int b = 0; b < n / kBlock; ++b) {
    const float* v = x + b * kBlock;
    __m512 top = _mm512_setzero_ps();
    for (int i = 0; i < kBlock; i += 16)
      top = _mm512_max_ps(top, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
    const float scale = _mm512_reduce_max_ps(top) / 127.f;
    const __m512 inverse = _mm512_set1_ps(scale > 0 ? 1.f / scale : 0.f);
    out->scales[b] = scale;
    for (int i = 0; i < kBlock; i += 16) {
      const __m512i q =
          _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(v + i), inverse));
      _mm_store_si128(
          reinterpret_cast<__m128i*>(out->values + b * kBlock + i),
          _mm512_cvtepi32_epi8(_mm512_add_epi32(q, _mm512_set1_epi32(128))));
    }
  }
}

void Int8Matrix::Multiply(const Vector& x, float* y, int begin, int end) const {
  const int blocks = inputs_ / kBlock;
  for (int r = begin; r < end; ++r) {
    const std::int8_t* w = weights_.data() + std::size_t(r) * inputs_;
    const float* scale = scales_.data() + std::size_t(r) * blocks;
    const float* offset = offsets_.data() + std::size_t(r) * blocks;
    __m512 sum = _mm512_setzero_ps(), correction = sum;
    for (int b = 0; b < blocks; ++b, w += kBlock) {
      _mm_prefetch(reinterpret_cast<const char*>(w + 2048), _MM_HINT_T0);
      const __m512i dot = _mm512_dpbusd_epi32(
          _mm512_setzero_si512(), _mm512_load_si512(x.values + b * kBlock),
          _mm512_loadu_si512(w));
      sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),
                            _mm512_set1_ps(scale[b] * x.scales[b]), sum);
    }
    for (int b = 0; b < blocks; b += 16)
      correction = _mm512_fmadd_ps(_mm512_loadu_ps(offset + b),
                                   _mm512_load_ps(x.scales + b), correction);
    y[r] = _mm512_reduce_add_ps(_mm512_add_ps(sum, correction));
  }
}

}  // namespace cohere_transcribe
