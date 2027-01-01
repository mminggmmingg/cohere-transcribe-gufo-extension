#include "model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iterator>

#include "audio.hpp"
#include "bf16.hpp"
#include "packed_weights.hpp"
#include "simd.hpp"
#include "text.hpp"

namespace cohere_transcribe {
namespace {

namespace host = gufo::npu::host;
using gufo::npu::BfpGemm;

constexpr float kEpsilon = 2.44140625e-10f;
constexpr float kTheta = 10000.f;

using Bf16 = std::vector<std::uint16_t>;

Bf16 Stack(std::initializer_list<std::span<const std::uint16_t>> parts) {
  Bf16 out;
  for (const auto& part : parts)
    out.insert(out.end(), part.begin(), part.end());
  return out;
}

// An NPU output tile has 128 outputs. Gate and value rows are interleaved 64
// by 64, so every tile holds both sides of its gates and the epilogue can
// multiply them without a copy.
constexpr int kSide = 64;

template<typename T>
std::vector<T> Interleave(std::span<const T> gate, std::span<const T> value,
                          int outputs) {
  const std::size_t block = gate.size() / std::size_t(outputs) * kSide;
  std::vector<T> out;
  out.reserve(gate.size() * 2);
  for (std::size_t at = 0; at < gate.size(); at += block) {
    out.insert(out.end(), gate.begin() + at, gate.begin() + at + block);
    out.insert(out.end(), value.begin() + at, value.begin() + at + block);
  }
  return out;
}

// Uploads the matrix `weights` returns, or only takes its place in an arena
// that is filled from a file.
template<typename Weights>
int Place(bool adopt, BfpGemm& gemm, int n, int k, const Weights& weights) {
  if (!adopt)
    return gemm.UploadBf16(n, k, weights());
  try {
    return gemm.Adopt(n, k);
  } catch (const gufo::npu::Error& e) {
    throw StaleWeights(e.what());
  }
}

// Add the projected residual while Gufo unpacks the BF16 tile. The unpack
// workers own disjoint rectangles of x, so no intermediate tensor is needed.
void ProjectResidual(BfpGemm& gemm, BfpGemm::Call call, float* x,
                     std::span<const float> bias, float scale) {
  const std::size_t dim = bias.size();
  const BfpGemm::Epilogue add = [&](int row, int rows, int column, int width,
                                    const std::uint16_t* tile) {
    for (int r = 0; r < rows; ++r) {
      float* dest = x + std::size_t(row + r) * dim + column;
      const auto* values = tile + r * 2 * kSide;
      for (int i = 0; i < width; ++i)
        dest[i] += scale * (FromBf16(values[i]) + bias[column + i]);
    }
  };
  call.epilogue = &add;
  gemm.Run(call);
}

// 3 x 3 convolution with stride 2 and one pixel of zero padding over
// [height][width][in] pixels, then SiLU when `activate`. `weights` is
// [3][3][256]; a depthwise input has 256 channels, the first one has one.
template<int kIn>
std::vector<float> Conv3x3(const std::vector<float>& x, int height, int width,
                           const std::vector<float>& weights,
                           const std::vector<float>& bias, bool activate) {
  constexpr int kOut = 256;
  const int rows = (height + 1) / 2, columns = width / 2;
  std::vector<float> out(std::size_t(rows) * columns * kOut);
  host::ParallelFor(rows, 4, [&](std::size_t begin, std::size_t end) {
    for (int r = int(begin); r < int(end); ++r)
      for (int c = 0; c < columns; ++c)
        for (int i = 0; i < kOut; i += 16) {
          __m512 sum = _mm512_loadu_ps(bias.data() + i);
          for (int dy = 0; dy < 3; ++dy)
            for (int dx = 0; dx < 3; ++dx) {
              const int y = 2 * r + dy - 1, z = 2 * c + dx - 1;
              if (y < 0 || y >= height || z < 0 || z >= width)
                continue;
              const float* in = x.data() + (std::size_t(y) * width + z) * kIn;
              sum = _mm512_fmadd_ps(
                  kIn == 1 ? _mm512_set1_ps(*in) : _mm512_loadu_ps(in + i),
                  _mm512_loadu_ps(weights.data() + (dy * 3 + dx) * kOut + i),
                  sum);
            }
          _mm512_storeu_ps(
              out.data() + (std::size_t(r) * columns + c) * kOut + i,
              activate ? Gate(sum, sum) : sum);
        }
  });
  return out;
}

void Silu(std::vector<float>& x, const std::vector<float>& bias) {
  const std::size_t dim = bias.size();
  host::ParallelFor(
      x.size() / dim, 256, [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r)
          for (std::size_t i = 0; i < dim; i += 16) {
            float* p = x.data() + r * dim + i;
            const __m512 v = _mm512_add_ps(_mm512_loadu_ps(p),
                                           _mm512_loadu_ps(bias.data() + i));
            _mm512_storeu_ps(p, Gate(v, v));
          }
      });
}

}  // namespace

Encoder::Encoder(const Weights& w, BfpGemm& first, BfpGemm& second, bool adopt)
    : input_gemm_(first) {
  // [256][1][3][3] filters as [3][3][256].
  const auto filter = [&](const std::string& name) {
    const auto x = w.Floats(name + ".weight", {kChannels, 1, 3, 3});
    std::vector<float> out(x.size());
    for (int c = 0; c < kChannels; ++c)
      for (int i = 0; i < 9; ++i)
        out[i * kChannels + c] = x[c * 9 + i];
    return out;
  };
  const std::string pre = "encoder.pre_encode.";
  first_conv_ = filter(pre + "conv.0");
  first_conv_bias_ = w.Floats(pre + "conv.0.bias", {kChannels});
  for (int i = 0; i < 2; ++i) {
    const std::string depthwise = pre + "conv." + std::to_string(2 + 3 * i);
    const std::string pointwise = pre + "conv." + std::to_string(3 + 3 * i);
    downsample_[i] = {
        filter(depthwise), w.Floats(depthwise + ".bias", {kChannels}),
        w.Floats(pointwise + ".bias", {kChannels}),
        Place(adopt, first, kChannels, kChannels, [&] {
          return w.Bf16(pointwise + ".weight", {kChannels, kChannels, 1, 1});
        })};
  }
  constexpr int kPooled = kChannels * kMels / 8;
  input_ = Place(adopt, first, kDim, kPooled,
                 [&] { return w.Bf16(pre + "out.weight", {kDim, kPooled}); });
  input_bias_ = w.Floats(pre + "out.bias", {kDim});
  final_norm_ = w.Floats("encoder.final_norm.weight", {kDim});
  input_end_ = first.arena_used();

  layers_.resize(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    Layer& layer = layers_[l];
    const std::string p = "encoder.layers." + std::to_string(l) + ".";
    BfpGemm& gemm = l < kLayers / 2 ? first : second;
    layer.gemm = &gemm;
    const auto feed_forward = [&](const std::string& name) {
      const std::string f = p + name + ".";
      const auto gate = w.Floats(f + "gate_proj.bias", {kInner});
      const auto up = w.Floats(f + "up_proj.bias", {kInner});
      FeedForward ff;
      ff.norm = w.Floats(p + "norm_" + name + ".weight", {kDim});
      ff.gate_up_bias = Interleave<float>(gate, up, kInner);
      ff.down_bias = w.Floats(f + "down_proj.bias", {kDim});
      ff.gate_up = Place(adopt, gemm, 2 * kInner, kDim, [&] {
        return Interleave(w.Bf16(f + "gate_proj.weight", {kInner, kDim}),
                          w.Bf16(f + "up_proj.weight", {kInner, kDim}), kInner);
      });
      ff.down = Place(adopt, gemm, kDim, kInner, [&] {
        return w.Bf16(f + "down_proj.weight", {kDim, kInner});
      });
      return ff;
    };
    layer.before = feed_forward("feed_forward1");

    const std::string a = p + "self_attn.";
    layer.attention_norm = w.Floats(p + "norm_self_att.weight", {kDim});
    layer.qkv = Place(adopt, gemm, 3 * kDim, kDim, [&] {
      return Stack({w.Bf16(a + "linear_q.weight", {kDim, kDim}),
                    w.Bf16(a + "linear_k.weight", {kDim, kDim}),
                    w.Bf16(a + "linear_v.weight", {kDim, kDim})});
    });
    layer.query_norm = w.Floats(a + "q_norm.weight", {kHeadDim});
    layer.key_norm = w.Floats(a + "k_norm.weight", {kHeadDim});
    layer.output = Place(adopt, gemm, kDim, kDim, [&] {
      return w.Bf16(a + "linear_out.weight", {kDim, kDim});
    });
    layer.output_bias = w.Floats(a + "linear_out.bias", {kDim});

    const std::string c = p + "conv.";
    layer.conv_norm = w.Floats(p + "norm_conv.weight", {kDim});
    // The first half of the outputs is the value, the second its gate.
    const auto in = w.Bf16(c + "pointwise_conv1.weight", {2 * kDim, kDim, 1});
    const auto in_bias = w.Floats(c + "pointwise_conv1.bias", {2 * kDim});
    const std::span<const float> bias(in_bias);
    layer.conv_in = Place(adopt, gemm, 2 * kDim, kDim, [&] {
      return Interleave(in.subspan(in.size() / 2), in.first(in.size() / 2),
                        kDim);
    });
    layer.conv_in_bias = Interleave(bias.subspan(kDim), bias.first(kDim), kDim);
    // The batch norm is folded into the depthwise filter.
    const std::string n = c + "batch_norm.";
    const auto weight = w.Floats(n + "weight", {kDim});
    const auto offset = w.Floats(n + "bias", {kDim});
    const auto mean = w.Floats(n + "running_mean", {kDim});
    const auto variance = w.Floats(n + "running_var", {kDim});
    const auto taps = w.Floats(c + "depthwise_conv.weight", {kDim, 1, kKernel});
    const auto tap_bias = w.Floats(c + "depthwise_conv.bias", {kDim});
    layer.depthwise.resize(kKernel * kDim);
    layer.depthwise_bias.resize(kDim);
    for (int i = 0; i < kDim; ++i) {
      const float scale = weight[i] / std::sqrt(variance[i] + 1e-5f);
      for (int k = 0; k < kKernel; ++k)
        layer.depthwise[k * kDim + i] = taps[i * kKernel + k] * scale;
      layer.depthwise_bias[i] = offset[i] + (tap_bias[i] - mean[i]) * scale;
    }
    layer.conv_out = Place(adopt, gemm, kDim, kDim, [&] {
      return w.Bf16(c + "pointwise_conv2.weight", {kDim, kDim, 1});
    });
    layer.conv_out_bias = w.Floats(c + "pointwise_conv2.bias", {kDim});
    layer.after = feed_forward("feed_forward2");
    layer.arena = l < kLayers / 2 ? 0 : 1;
    layer.arena_end = gemm.arena_used();
  }
}

std::vector<float> Encoder::Subsample(std::span<const float> mel) {
  int height = int(mel.size() / kMels), width = kMels;
  std::vector<float> x = Conv3x3<1>({mel.begin(), mel.end()}, height, width,
                                    first_conv_, first_conv_bias_, true);
  for (const Downsample& d : downsample_) {
    height = (height + 1) / 2;
    width /= 2;
    const auto y = Conv3x3<kChannels>(x, height, width, d.depthwise,
                                      d.depthwise_bias, false);
    x.resize(y.size());
    input_gemm_.Run(d.pointwise, y.data(), int(y.size() / kChannels), x.data());
    Silu(x, d.pointwise_bias);
  }
  height = (height + 1) / 2;
  // [time][frequency][channel] to [time][channel][frequency].
  constexpr int kBands = kMels / 8;
  std::vector<float> rows(x.size()), out(std::size_t(height) * kDim);
  for (int t = 0; t < height; ++t)
    for (int f = 0; f < kBands; ++f)
      for (int c = 0; c < kChannels; ++c)
        rows[(std::size_t(t) * kChannels + c) * kBands + f] =
            x[(std::size_t(t) * kBands + f) * kChannels + c];
  input_gemm_.Run(input_, rows.data(), height, out.data());
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] += input_bias_[i % kDim];
  return out;
}

void Encoder::Apply(BfpGemm& gemm, const FeedForward& ff, float* x, int rows) {
  host::RmsNormRows(x, normed_.data(), rows, kDim, ff.norm.data(), kEpsilon);
  // silu(gate) * up, kept in bf16: the NPU rounds its input further anyway.
  const BfpGemm::Epilogue swiglu = [&](int r0, int n, int n0, int,
                                       const std::uint16_t* tile) {
    const float* bias = ff.gate_up_bias.data() + n0;
    for (int r = 0; r < n; ++r, tile += 2 * kSide)
      for (int i = 0; i < kSide; i += 16) {
        const __m512 gate =
            _mm512_add_ps(LoadBf16(tile + i), _mm512_loadu_ps(bias + i));
        const __m512 up = _mm512_add_ps(LoadBf16(tile + kSide + i),
                                        _mm512_loadu_ps(bias + kSide + i));
        const __m256bh y =
            _mm512_cvtneps_pbh(Gate(_mm512_mul_ps(gate, up), gate));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(
                gated_.data() + std::size_t(r0 + r) * kInner + n0 / 2 + i),
            (__m256i)y);
      }
  };
  gemm.Run(BfpGemm::Call{.id = ff.gate_up,
                         .x = normed_.data(),
                         .rows = rows,
                         .y = nullptr,
                         .epilogue = &swiglu});
  ProjectResidual(gemm,
                  {.id = ff.down,
                   .x = nullptr,
                   .rows = rows,
                   .y = nullptr,
                   .x16 = gated_.data()},
                  x, ff.down_bias, 0.5f);
}

void Encoder::Attend(const Layer& layer, float* x, int rows) {
  host::RmsNormRows(x, normed_.data(), rows, kDim, layer.attention_norm.data(),
                    kEpsilon);
  layer.gemm->Run(layer.qkv, normed_.data(), rows, product_.data());
  host::ParallelFor(rows, 16, [&](std::size_t begin, std::size_t end) {
    for (std::size_t r = begin; r < end; ++r) {
      float* q = product_.data() + r * 3 * kDim;
      const float* cos = rope_.data() + r * kHeadDim;
      host::RmsNormRows(q, q, kHeads, kHeadDim, layer.query_norm.data(),
                        kEpsilon);
      host::RmsNormRows(q + kDim, q + kDim, kHeads, kHeadDim,
                        layer.key_norm.data(), kEpsilon);
      host::RopeNeoxRow(q, 2 * kHeads, kHeadDim, kHeadDim, cos,
                        cos + kHeadDim / 2);
    }
  });
  host::ParallelFor(kHeads, 1, [&](std::size_t begin, std::size_t end) {
    for (std::size_t h = begin; h < end; ++h) {
      const float* q = product_.data() + h * kHeadDim;
      HeadAttention<kHeadDim>(q, q + kDim, q + 2 * kDim, 3 * kDim, rows,
                              1.f / std::sqrt(float(kHeadDim)),
                              normed_.data() + h * kHeadDim, kDim);
    }
  });
  ProjectResidual(
      *layer.gemm,
      {.id = layer.output, .x = normed_.data(), .rows = rows, .y = nullptr}, x,
      layer.output_bias, 1.f);
}

void Encoder::Convolve(const Layer& layer, float* x, int rows) {
  host::RmsNormRows(x, normed_.data(), rows, kDim, layer.conv_norm.data(),
                    kEpsilon);
  float* inner = padded_.data() + std::size_t(kKernel / 2) * kDim;
  const BfpGemm::Epilogue glu = [&](int r0, int n, int n0, int,
                                    const std::uint16_t* tile) {
    const float* bias = layer.conv_in_bias.data() + n0;
    for (int r = 0; r < n; ++r, tile += 2 * kSide)
      for (int i = 0; i < kSide; i += 16)
        _mm512_storeu_ps(
            inner + std::size_t(r0 + r) * kDim + n0 / 2 + i,
            Gate(_mm512_add_ps(LoadBf16(tile + kSide + i),
                               _mm512_loadu_ps(bias + kSide + i)),
                 _mm512_add_ps(LoadBf16(tile + i), _mm512_loadu_ps(bias + i))));
  };
  layer.gemm->Run(BfpGemm::Call{.id = layer.conv_in,
                                .x = normed_.data(),
                                .rows = rows,
                                .y = nullptr,
                                .epilogue = &glu});
  host::ParallelFor(rows, 16, [&](std::size_t begin, std::size_t end) {
    for (std::size_t r = begin; r < end; ++r)
      for (int i = 0; i < kDim; i += 16) {
        __m512 sum = _mm512_loadu_ps(layer.depthwise_bias.data() + i);
        for (int k = 0; k < kKernel; ++k)
          sum = _mm512_fmadd_ps(
              _mm512_loadu_ps(padded_.data() + (r + k) * kDim + i),
              _mm512_loadu_ps(layer.depthwise.data() + k * kDim + i), sum);
        _mm512_storeu_ps(normed_.data() + r * kDim + i, Gate(sum, sum));
      }
  });
  ProjectResidual(
      *layer.gemm,
      {.id = layer.conv_out, .x = normed_.data(), .rows = rows, .y = nullptr},
      x, layer.conv_out_bias, 1.f);
}

std::vector<float> Encoder::Run(std::span<const float> mel,
                                const Cancelled& cancelled, const Wait& wait) {
  if (wait)
    wait(0, input_end_);
  std::vector<float> x = Subsample(mel);
  const int rows = int(x.size() / kDim);
  normed_.resize(x.size());
  product_.resize(std::size_t(rows) * 3 * kDim);
  gated_.resize(std::size_t(rows) * kInner);
  padded_.assign(std::size_t(rows + kKernel - 1) * kDim, 0.f);
  for (int t = int(rope_.size() / kHeadDim); t < rows; ++t)  // cos, then sin
    for (const bool sine : {false, true})
      for (int i = 0; i < kHeadDim; i += 2) {
        const double angle =
            t * std::pow(double(kTheta), -double(i) / kHeadDim);
        rope_.push_back(float(sine ? std::sin(angle) : std::cos(angle)));
      }
  for (const Layer& layer : layers_) {
    if (cancelled && cancelled())
      return {};
    if (wait)
      wait(layer.arena, layer.arena_end);
    Apply(*layer.gemm, layer.before, x.data(), rows);
    Attend(layer, x.data(), rows);
    Convolve(layer, x.data(), rows);
    Apply(*layer.gemm, layer.after, x.data(), rows);
  }
  host::RmsNormRows(x.data(), x.data(), rows, kDim, final_norm_.data(),
                    kEpsilon);
  return x;
}

namespace {

Int8Matrix ToInt8(int outputs, int inputs,
                  std::initializer_list<std::span<const std::uint16_t>> parts) {
  const Bf16 w = Stack(parts);
  Int8Matrix out(outputs, inputs);
  host::ParallelFor(outputs, 64, [&](std::size_t begin, std::size_t end) {
    for (std::size_t r = begin; r < end; ++r)
      out.SetRow(int(r), w.data() + r * inputs);
  });
  return out;
}

}  // namespace

void Decoder::Multiply(const Int8Matrix& matrix, const float* x, float* y) {
  Int8Matrix::Vector v;
  Int8Matrix::Quantize(x, matrix.inputs(), &v);
  if (npu_) {
    npu_->Multiply(matrix, v, y);
    return;
  }
  // Split only products large enough to repay waking a thread.
  const std::size_t grain = std::size_t(768 << 10) / matrix.inputs();
  host::ParallelFor(matrix.outputs(), grain,
                    [&](std::size_t begin, std::size_t end) {
                      matrix.Multiply(v, y, int(begin), int(end));
                    });
}

namespace {
// out += softmax(q . keys) values for one head over rows `stride` apart.
void Attend(const float* q, const float* keys, const float* values,
            std::size_t stride, int rows, int dim, float* out) {
  static thread_local std::vector<float> scores;
  scores.resize(std::size_t(rows) + 16);
  for (int t = 0; t < rows; ++t)
    scores[t] = host::Dot(q, keys + t * stride, dim) / std::sqrt(float(dim));
  Softmax(scores.data(), rows);
  for (int t = 0; t < rows; ++t)
    host::Axpy(scores[t], values + t * stride, out, dim);
}

}  // namespace

Decoder::Decoder(gufo::npu::Device& device, const Weights& w, BfpGemm& gemm,
                 bool adopt)
    : gemm_(gemm) {
  const std::string d = "transf_decoder._decoder.";
  constexpr int kHalf = kDim / 2;
  Bf16 cross;
  layers_.resize(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    Layer& y = layers_[l];
    const std::string p = d + "layers." + std::to_string(l) + ".";
    const std::string s = p + "self_attention.", c = p + "cross_attention.";
    y.self_norm = w.Floats(p + "self_norm.weight", {kDim});
    y.query_norm = w.Floats(s + "q_norm.weight", {kHeadDim});
    y.key_norm = w.Floats(s + "k_norm.weight", {kHeadDim});
    y.qkv = ToInt8(2 * kDim, kDim,
                   {w.Bf16(s + "q_proj.weight", {kDim, kDim}),
                    w.Bf16(s + "k_proj.weight", {kHalf, kDim}),
                    w.Bf16(s + "v_proj.weight", {kHalf, kDim})});
    y.self_output =
        ToInt8(kDim, kDim, {w.Bf16(s + "o_proj.weight", {kDim, kDim})});
    y.cross_norm = w.Floats(p + "cross_norm.weight", {kDim});
    y.cross_query_norm = w.Floats(c + "q_norm.weight", {kHeadDim});
    y.cross_key_norm = w.Floats(c + "k_norm.weight", {kHeadDim});
    y.cross_query =
        ToInt8(kDim, kDim, {w.Bf16(c + "q_proj.weight", {kDim, kDim})});
    y.cross_output =
        ToInt8(kDim, kDim, {w.Bf16(c + "o_proj.weight", {kDim, kDim})});
    y.ff_norm = w.Floats(p + "ffn_norm.weight", {kDim});
    y.gate_up = ToInt8(2 * kInner, kDim,
                       {w.Bf16(p + "ffn.gate_proj.weight", {kInner, kDim}),
                        w.Bf16(p + "ffn.up_proj.weight", {kInner, kDim})});
    y.down = ToInt8(kDim, kInner,
                    {w.Bf16(p + "ffn.down_proj.weight", {kDim, kInner})});
    for (const char* name : {"k_proj.weight", "v_proj.weight"})
      std::ranges::copy(w.Bf16(c + name, {kDim, kDim}),
                        std::back_inserter(cross));
  }
  bridge_ = Place(adopt, gemm, kDim, Encoder::kDim, [&] {
    return w.Bf16(d + "encoder_bridge.weight", {kDim, Encoder::kDim});
  });
  cross_ = Place(adopt, gemm, 2 * kDim * kLayers, kDim, [&] { return cross; });
  final_norm_ = w.Floats(d + "final_norm.weight", {kDim});
  embedding_ =
      w.Bf16(d + "embedding.token_embedding.weight", {kVocabulary, kDim});
  head_ = ToInt8(kVocabulary, kDim, {embedding_});
  const char* mode = std::getenv("GUFO_COHERE_INT8");
  if (mode && std::string_view(mode) == "npu") {
    npu_ = std::make_unique<DecoderNpu>(device);
    for (auto& layer : layers_) {
      for (auto* matrix : {&layer.qkv, &layer.self_output, &layer.cross_query,
                           &layer.cross_output, &layer.gate_up, &layer.down})
        npu_->Upload(*matrix);
    }
    npu_->Upload(head_);
  } else if (mode && (std::string_view(mode) == "fused" ||
                      std::string_view(mode) == "self")) {
    fused_ = std::make_unique<FusedDecoder>(device, *this,
                                            std::string_view(mode) == "self");
  }
}

void Decoder::Step(std::int32_t token, std::int32_t position, float* x,
                   float* logits) {
  for (int i = 0; i < kDim; ++i)
    x[i] = FromBf16(embedding_[std::size_t(token) * kDim + i]);
  if (fused_ && fused_->AttentionEnabled()) {
    fused_->Token(x, logits, position);
    return;
  }
  static_assert(kHeads == 2 * kKeyHeads);
  constexpr int kHalf = kDim / 2;
  constexpr int kRotaryHalf = kHeadDim / 2;
  static const auto frequencies = [] {
    std::array<double, kRotaryHalf> values{};
    for (int i = 0; i < kRotaryHalf; ++i)
      values[i] = std::pow(double(kTheta), -double(2 * i) / kHeadDim);
    return values;
  }();
  const std::size_t rotary_offset = std::size_t(position) * kHeadDim;
  if (rotary_offset == rope_.size()) {
    rope_.resize(rotary_offset + kHeadDim);
    for (int i = 0; i < kRotaryHalf; ++i) {
      const double angle = double(position) * frequencies[i];
      rope_[rotary_offset + i] = float(std::cos(angle));
      rope_[rotary_offset + kRotaryHalf + i] = float(std::sin(angle));
    }
  }
  const float* rotary = rope_.data() + rotary_offset;
  float normed[kDim], mixed[kDim], y[2 * kInner], gated[kInner];
  const auto add = [&] {
    for (int i = 0; i < kDim; ++i)
      x[i] += y[i];
  };
  if (fused_)
    fused_->Begin(x, y);
  for (std::size_t l = 0; l < layers_.size(); ++l) {
    Layer& layer = layers_[l];
    if (!fused_) {
      host::RmsNormRows(x, normed, 1, kDim, layer.self_norm.data(), kEpsilon);
      Multiply(layer.qkv, normed, y);
    }
    float *key = y + kDim, *value = key + kHalf;
    host::RmsNormRows(y, y, kHeads, kHeadDim, layer.query_norm.data(),
                      kEpsilon);
    host::RmsNormRows(key, key, kKeyHeads, kHeadDim, layer.key_norm.data(),
                      kEpsilon);
    host::RopeNeoxRow(y, kHeads + kKeyHeads, kHeadDim, kHeadDim, rotary,
                      rotary + kRotaryHalf);
    layer.keys.insert(layer.keys.end(), key, value);
    layer.values.insert(layer.values.end(), value, value + kHalf);
    std::fill_n(mixed, kDim, 0.f);
    for (int h = 0; h < kHeads; ++h) {
      const int at = h / 2 * kHeadDim;  // two query heads share a key head
      Attend(y + h * kHeadDim, layer.keys.data() + at, layer.values.data() + at,
             kHalf, position + 1, kHeadDim, mixed + h * kHeadDim);
    }
    if (fused_) {
      fused_->AfterSelf(int(l), mixed, y);
    } else {
      Multiply(layer.self_output, mixed, y);
      add();

      host::RmsNormRows(x, normed, 1, kDim, layer.cross_norm.data(), kEpsilon);
      Multiply(layer.cross_query, normed, y);
    }
    host::RmsNormRows(y, y, kHeads, kHeadDim, layer.cross_query_norm.data(),
                      kEpsilon);
    std::fill_n(mixed, kDim, 0.f);
    const std::size_t plane = std::size_t(rows_) * kHeadDim;
    const float* kv = cross_kv_.data() + l * 2 * kHeads * plane;
    for (int h = 0; h < kHeads; ++h) {
      const float* keys = kv + 2 * h * plane;
      Attend(y + h * kHeadDim, keys, keys + plane, kHeadDim, rows_, kHeadDim,
             mixed + h * kHeadDim);
    }
    if (fused_) {
      fused_->AfterCross(int(l), mixed, y, logits);
      continue;
    }
    Multiply(layer.cross_output, mixed, y);
    add();

    host::RmsNormRows(x, normed, 1, kDim, layer.ff_norm.data(), kEpsilon);
    Multiply(layer.gate_up, normed, y);
    host::GatedRows(y, 0, y + kInner, 0, gated, 0, 1, kInner,
                    host::Activation::kSilu);
    Multiply(layer.down, gated, y);
    add();
  }
}

std::vector<std::int32_t> Decoder::Run(
    std::span<const float> encoded, std::span<const std::int32_t> prompt,
    std::size_t most,
    const std::function<bool(std::span<const std::int32_t>)>& on_token) {
  rows_ = int(encoded.size() / Encoder::kDim);
  const std::size_t rows = std::size_t(rows_);
  bridged_.resize(rows * kDim);
  gemm_.Run(bridge_, encoded.data(), rows_, bridged_.data());
  cross_kv_.resize(rows * 2 * kDim * kLayers);
  static_assert(kHeadDim == 2 * kSide);
  // One output tile is one K or V head. Put its rows next to each other for
  // the decoder's per-head scans and normalize K after the same BF16 rounding.
  const BfpGemm::Epilogue unpack = [&](int row, int count, int column,
                                       int width, const std::uint16_t* tile) {
    const int layer = column / (2 * kDim);
    const int offset = column % (2 * kDim);
    const int head = (offset % kDim) / kHeadDim;
    const bool value = offset >= kDim;
    const std::size_t plane = std::size_t((layer * kHeads + head) * 2 + value);
    for (int r = 0; r < count; ++r) {
      float* out = cross_kv_.data() + (plane * rows + row + r) * kHeadDim;
      host::Bf16ToFloat(tile + r * 2 * kSide, out, width);
      if (!value)
        host::RmsNormRows(out, out, 1, kHeadDim,
                          layers_[layer].cross_key_norm.data(), kEpsilon);
    }
  };
  gemm_.Run(BfpGemm::Call{.id = cross_,
                          .x = bridged_.data(),
                          .rows = rows_,
                          .y = nullptr,
                          .epilogue = &unpack});
  if (fused_ && fused_->AttentionEnabled())
    fused_->SetAudio(cross_kv_.data(), rows_);
  for (Layer& layer : layers_) {
    layer.keys.clear();
    layer.values.clear();
  }
  std::vector<std::int32_t> ids;
  std::vector<float> logits(kVocabulary);
  float x[kDim];
  std::int32_t position = 0;
  for (std::size_t i = 0; i < prompt.size(); ++i)
    Step(prompt[i], position++, x,
         i + 1 == prompt.size() ? logits.data() : nullptr);
  while (ids.size() < most) {
    if (!fused_) {
      host::RmsNormRows(x, x, 1, kDim, final_norm_.data(), kEpsilon);
      Multiply(head_, x, logits.data());
    }
    const auto token =
        std::int32_t(std::ranges::max_element(logits) - logits.begin());
    if (token == kEndOfText)
      break;
    ids.push_back(token);
    if ((on_token && !on_token(ids)) || ids.size() == most)
      break;
    Step(token, position++, x, logits.data());
  }
  return ids;
}

}  // namespace cohere_transcribe
