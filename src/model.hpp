// Cohere Transcribe 2 (2B): a 48-layer Conformer encoder and an 8-layer
// decoder. Every encoder matrix runs on the XDNA 2 NPU through Gufo's BfpGemm;
// norms, rotary embeddings, attention scores, gates and depthwise convolutions
// run on a few CPU threads between the products. The INT8 projections use the
// CPU, cohere_i8 or cohere_fused. Cross-attention keys and values
// use BfpGemm.
#pragma once

#include <cstdint>
#include <functional>
#include <gufo/ext/experimental/npu.hpp>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "decoder_npu.hpp"
#include "fused_decoder.hpp"
#include "weights.hpp"

namespace cohere_transcribe {

using Cancelled = std::function<bool()>;
/// Returns when the first `bytes` of weight arena 0 or 1 are loaded.
using Wait = std::function<void(int arena, std::size_t bytes)>;

class Encoder {
public:
  static constexpr int kDim = 1280, kLayers = 48;

  /// With `adopt`, the matrices only take their places in the arenas, which
  /// someone else fills.
  Encoder(const Weights& weights, gufo::npu::BfpGemm& first,
          gufo::npu::BfpGemm& second, bool adopt);

  /// Encodes [frames][kMels] features into rows of kDim, one per 80 ms.
  /// Returns no rows when cancelled.
  [[nodiscard]] std::vector<float> Run(std::span<const float> mel,
                                       const Cancelled& cancelled,
                                       const Wait& wait = {});

private:
  static constexpr int kInner = 3840, kHeads = 8, kHeadDim = kDim / kHeads,
                       kKernel = 9, kChannels = 256;

  struct FeedForward {
    std::vector<float> norm, gate_up_bias, down_bias;
    int gate_up, down;
  };
  struct Layer {
    gufo::npu::BfpGemm* gemm;
    int arena;
    std::size_t arena_end;
    FeedForward before, after;
    std::vector<float> attention_norm, query_norm, key_norm, output_bias;
    int qkv, output;
    std::vector<float> conv_norm, conv_in_bias, depthwise, depthwise_bias,
        conv_out_bias;
    int conv_in, conv_out;
  };
  struct Downsample {  // depthwise 3 x 3 with stride 2, then pointwise
    std::vector<float> depthwise, depthwise_bias, pointwise_bias;
    int pointwise;
  };

  std::vector<float> Subsample(std::span<const float> mel);
  void Apply(gufo::npu::BfpGemm& gemm, const FeedForward& ff, float* x,
             int rows);
  void Attend(const Layer& layer, float* x, int rows);
  void Convolve(const Layer& layer, float* x, int rows);

  gufo::npu::BfpGemm& input_gemm_;
  std::vector<float> first_conv_, first_conv_bias_, input_bias_, final_norm_;
  Downsample downsample_[2];
  int input_{};
  std::size_t input_end_{};
  std::vector<Layer> layers_;
  // Work buffers, kept between requests.
  std::vector<float> normed_, product_, padded_, rope_;
  std::vector<std::uint16_t> gated_;
};

class Decoder {
public:
  static constexpr int kDim = 1024, kLayers = 8;

  Decoder(gufo::npu::Device& device, const Weights& weights,
          gufo::npu::BfpGemm& gemm, bool adopt);

  /// Greedy tokens after `prompt` for the encoder's rows, up to the end token
  /// or `most` tokens. `on_token` sees the tokens so far; false stops.
  [[nodiscard]] std::vector<std::int32_t> Run(
      std::span<const float> encoded, std::span<const std::int32_t> prompt,
      std::size_t most,
      const std::function<bool(std::span<const std::int32_t>)>& on_token);

private:
  static constexpr int kHeads = 8, kKeyHeads = 4, kHeadDim = kDim / kHeads,
                       kInner = 3 * kDim;

  struct Layer {
    std::vector<float> self_norm, query_norm, key_norm;
    Int8Matrix qkv, self_output;
    std::vector<float> cross_norm, cross_query_norm, cross_key_norm;
    Int8Matrix cross_query, cross_output;
    std::vector<float> ff_norm;
    Int8Matrix gate_up, down;
    std::vector<float> keys, values;  // of the tokens so far
  };

  friend class FusedDecoder;
  std::unique_ptr<FusedDecoder> fused_;
  std::unique_ptr<DecoderNpu> npu_;
  void Multiply(const Int8Matrix& matrix, const float* x, float* y);
  void Step(std::int32_t token, std::int32_t position, float* x, float* logits);

  gufo::npu::BfpGemm& gemm_;
  int bridge_{}, cross_{};
  std::vector<Layer> layers_;
  std::vector<float> final_norm_;
  std::span<const std::uint16_t> embedding_;
  Int8Matrix head_;
  std::vector<float> rope_;
  std::vector<float> bridged_;
  std::vector<float> cross_kv_;  // [layer][head][key or value][row][kHeadDim]
  int rows_{};
};

}  // namespace cohere_transcribe
