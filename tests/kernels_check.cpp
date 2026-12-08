#include "kernels_check.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "simd.hpp"

double AttentionError() {
  constexpr int kDim = 160, kStride = 3 * kDim;
  std::mt19937 rng(7);
  std::normal_distribution<float> normal;
  double worst = 0;
  for (const int rows : {1, 11, 16, 33, 100}) {
    std::vector<float> qkv(std::size_t(rows) * kStride), out(rows * kDim);
    for (float& v : qkv)
      v = normal(rng);
    const float* k = qkv.data() + kDim;
    const float* v = k + kDim;
    cohere_transcribe::HeadAttention<kDim>(qkv.data(), k, v, kStride, rows,
                                           0.08f, out.data(), kDim);
    for (int r = 0; r < rows; ++r) {
      std::vector<double> weights(rows), sum(kDim);
      double total = 0;
      for (int t = 0; t < rows; ++t) {
        double dot = 0;
        for (int i = 0; i < kDim; ++i)
          dot += double(qkv[r * kStride + i]) * k[t * kStride + i];
        total += weights[t] = std::exp(dot * 0.08);
      }
      for (int t = 0; t < rows; ++t)
        for (int i = 0; i < kDim; ++i)
          sum[i] += weights[t] / total * v[t * kStride + i];
      for (int i = 0; i < kDim; ++i)
        worst = std::max(worst, std::fabs(sum[i] - out[r * kDim + i]));
    }
  }
  return worst;
}
