// Matrix-vector products in int8 with AVX-512 VNNI.
#include "int8_matrix.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>

#include "bf16.hpp"

namespace cohere_transcribe {

void Int8Matrix::SetRow(int row, const std::uint16_t* bf16) {
  const int blocks = inputs_ / kBlock;
  for (int b = 0; b < blocks; ++b) {
    const std::uint16_t* x = bf16 + b * kBlock;
    const std::size_t at = std::size_t(row) * blocks + b;
    const std::size_t packed =
        ((std::size_t(row / kRows) * blocks + b) * kRows + row % kRows) *
        kBlock;
    float top = 0;
    for (int i = 0; i < kBlock; ++i)
      top = std::max(top, std::fabs(FromBf16(x[i])));
    const float scale = top / 127.f, inverse = scale > 0 ? 1.f / scale : 0.f;
    int sum = 0;
    for (int i = 0; i < kBlock; ++i) {
      const auto w = std::int8_t(std::lrintf(FromBf16(x[i]) * inverse));
      weights_[packed + i] = w;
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
  const int full = blocks & ~15;
  const auto tail = __mmask16((1u << (blocks - full)) - 1);
  const auto tile = [&]<int Rows>(int r) {
    const std::int8_t* w =
        weights_.data() +
        (std::size_t(r / kRows) * blocks * kRows + r % kRows) * kBlock;
    const float* scale = scales_.data() + std::size_t(r) * blocks;
    const float* offset = offsets_.data() + std::size_t(r) * blocks;
    __m512 sum[Rows]{};
    // Reuse the activation block across rows and interleave independent
    // accumulators. Each row keeps the original block and reduction order.
    for (int b = 0; b < blocks; ++b) {
      const auto* block_weights = w + b * kBlock * kRows;
      const auto values = _mm512_load_si512(x.values + b * kBlock);
      const float activation_scale = x.scales[b];
      for (int i = 0; i < Rows; ++i) {
        const auto dot =
            _mm512_dpbusd_epi32(_mm512_setzero_si512(), values,
                                _mm512_loadu_si512(block_weights + i * kBlock));
        const auto factor =
            _mm512_set1_ps(scale[i * blocks + b] * activation_scale);
        sum[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), factor, sum[i]);
      }
    }
    for (int i = 0; i < Rows; ++i) {
      const float* row_offset = offset + i * blocks;
      __m512 correction = _mm512_setzero_ps();
      for (int b = 0; b < full; b += 16)
        correction = _mm512_fmadd_ps(_mm512_loadu_ps(row_offset + b),
                                     _mm512_load_ps(x.scales + b), correction);
      if (tail)
        correction = _mm512_fmadd_ps(
            _mm512_maskz_loadu_ps(tail, row_offset + full),
            _mm512_maskz_loadu_ps(tail, x.scales + full), correction);
      y[r + i] = _mm512_reduce_add_ps(_mm512_add_ps(sum[i], correction));
    }
  };
  int r = begin;
  for (; r < end && r % kRows != 0; ++r)
    tile.template operator()<1>(r);
  for (; r + kRows <= end; r += kRows)
    tile.template operator()<kRows>(r);
  for (; r < end; ++r)
    tile.template operator()<1>(r);
}

}  // namespace cohere_transcribe
