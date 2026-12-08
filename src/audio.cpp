#include "audio.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <gufo/ext/experimental/npu.hpp>
#include <limits>
#include <numbers>

namespace cohere_transcribe {
namespace {

constexpr std::size_t kPiece = 35 * kSampleRate, kSearch = 5 * kSampleRate,
                      kQuiet = kSampleRate / 10;
constexpr int kFft = 512, kWindow = 400, kBins = kFft / 2 + 1;

using Complex = std::complex<float>;

struct Tables {
  std::array<float, kWindow> window;  // symmetric Hann
  std::array<Complex, kFft / 2> twiddles;
  std::array<std::uint16_t, kFft> reversed;
  struct Filter {
    int first;
    std::vector<float> weights;
  };
  std::array<Filter, kMels> mel;  // Slaney scale and normalization

  Tables() {
    constexpr double kPi = std::numbers::pi;
    for (int i = 0; i < kWindow; ++i)
      window[i] = float(0.5 - 0.5 * std::cos(2 * kPi * i / (kWindow - 1)));
    for (int i = 0; i < kFft / 2; ++i)
      twiddles[i] = Complex(std::polar(1.0, -2 * kPi * i / kFft));
    for (int i = 0; i < kFft; ++i) {
      int r = 0;
      for (int bit = 1; bit < kFft; bit <<= 1)
        r = r << 1 | int((i & bit) != 0);
      reversed[i] = std::uint16_t(r);
    }
    // Linear below 1 kHz (200/3 Hz per mel), logarithmic above.
    const double step = std::log(6.4) / 27, top = 15 + std::log(8.0) / step;
    const auto hertz = [&](int i) {
      const double m = top * i / (kMels + 1);
      return m < 15 ? m * 200 / 3 : 1000 * std::exp(step * (m - 15));
    };
    for (int m = 0; m < kMels; ++m) {
      const double lo = hertz(m), mid = hertz(m + 1), hi = hertz(m + 2);
      mel[m].first = kBins;
      for (int b = 0; b < kBins; ++b) {
        const double f = double(b) * kSampleRate / kFft;
        const double w = std::min((f - lo) / (mid - lo), (hi - f) / (hi - mid));
        if (w <= 0)
          continue;
        mel[m].first = std::min(mel[m].first, b);
        mel[m].weights.push_back(float(w * 2 / (hi - lo)));
      }
    }
  }
};

void Fft(const Tables& t, std::array<Complex, kFft>& x) {
  for (int i = 0; i < kFft; ++i)
    if (i < t.reversed[i])
      std::swap(x[i], x[t.reversed[i]]);
  for (int half = 1; half < kFft; half *= 2)
    for (int i = 0; i < kFft; i += 2 * half)
      for (int j = 0; j < half; ++j) {
        const Complex w = t.twiddles[j * (kFft / 2 / half)],
                      b = x[i + j + half];
        const Complex p(w.real() * b.real() - w.imag() * b.imag(),
                        w.real() * b.imag() + w.imag() * b.real());
        x[i + j + half] = x[i + j] - p;
        x[i + j] += p;
      }
}

// Noise of standard deviation 1e-5, fixed per sample position, as the
// reference adds: it keeps digital silence off the logarithm's floor.
float Dither(std::uint64_t i) {
  std::uint64_t z = (i + 1) * 0x9e3779b97f4a7c15u;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
  z ^= z >> 31;
  const float a = float(std::uint32_t(z)) * 0x1p-32f;
  const float b = float(std::uint32_t(z >> 32)) * 0x1p-32f;
  return (a - b) * 2.4494897e-5f;  // a - b has variance 1/6
}

}  // namespace

std::vector<std::pair<std::size_t, std::size_t>> SplitAudio(
    std::span<const float> samples) {
  std::vector<std::pair<std::size_t, std::size_t>> out;
  std::size_t begin = 0;
  while (samples.size() - begin > kPiece) {
    const std::size_t search = begin + kPiece - kSearch;
    std::size_t cut = search;
    double least = std::numeric_limits<double>::infinity();
    for (std::size_t i = search; i + kQuiet < begin + kPiece; i += kQuiet) {
      double energy = 0;
      for (const float x : samples.subspan(i, kQuiet))
        energy += double(x) * x;
      if (energy < least) {
        least = energy;
        cut = i;
      }
    }
    out.emplace_back(begin, cut);
    begin = cut;
  }
  out.emplace_back(begin, samples.size());
  return out;
}

std::vector<float> LogMel(std::span<const float> samples) {
  static const Tables tables;
  const std::size_t n = samples.size(), frames = n / kHop;
  std::vector<float> x(n + kFft);  // kFft / 2 zeros on both sides
  for (std::size_t i = 0; i < n; ++i)
    x[kFft / 2 + i] = samples[i] + Dither(i);
  for (std::size_t i = n; i-- > 1;)  // preemphasis
    x[kFft / 2 + i] -= 0.97f * x[kFft / 2 + i - 1];

  std::vector<float> out(frames * kMels);
  gufo::npu::host::ParallelFor(
      (frames + 1) / 2, 64, [&](std::size_t begin, std::size_t end) {
        std::array<Complex, kFft> z;
        for (std::size_t pair = begin; pair < end; ++pair) {
          // Two real frames per complex transform.
          const std::size_t f = pair * 2;
          const bool two = f + 1 < frames;
          constexpr int kPad = (kFft - kWindow) / 2;
          z.fill({});
          const float* s = x.data() + f * kHop + kPad;
          for (int i = 0; i < kWindow; ++i)
            z[kPad + i] = {s[i] * tables.window[i],
                           two ? s[kHop + i] * tables.window[i] : 0.f};
          Fft(tables, z);
          std::array<float, kBins> power[2];
          for (int b = 0; b < kBins; ++b) {
            const Complex p = z[b], q = std::conj(z[(kFft - b) % kFft]);
            power[0][b] = std::norm(p + q) / 4;
            power[1][b] = std::norm(p - q) / 4;
          }
          for (int k = 0; k <= int(two); ++k)
            for (int m = 0; m < kMels; ++m) {
              const auto& filter = tables.mel[m];
              float sum = 0x1p-24f;
              for (std::size_t i = 0; i < filter.weights.size(); ++i)
                sum += filter.weights[i] * power[k][filter.first + i];
              out[(f + k) * kMels + m] = std::log(sum);
            }
        }
      });

  for (int m = 0; m < kMels; ++m) {
    double mean = 0, variance = 0;
    for (std::size_t f = 0; f < frames; ++f)
      mean += out[f * kMels + m];
    mean /= double(frames);
    for (std::size_t f = 0; f < frames; ++f)
      variance += std::pow(out[f * kMels + m] - mean, 2);
    const double scale = 1 / (std::sqrt(variance / double(frames - 1)) + 1e-5);
    for (std::size_t f = 0; f < frames; ++f)
      out[f * kMels + m] = float((out[f * kMels + m] - mean) * scale);
  }
  return out;
}

}  // namespace cohere_transcribe
