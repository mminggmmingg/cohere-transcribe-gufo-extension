#pragma once

#include <gufo/ext/experimental/npu.hpp>
#include <vector>

#include "int8_matrix.hpp"

namespace cohere_transcribe {
class Decoder;

class FusedDecoder {
public:
  FusedDecoder(gufo::npu::Device& device, Decoder& decoder, bool attention);
  bool AttentionEnabled() const { return attention_; }
  void SetAudio(const float* kv, int rows);
  void Token(const float* embedding, float* logits, int position);
  void Begin(const float* embedding, float* qkv);
  void AfterSelf(int layer, const float* mixed, float* query);
  void AfterCross(int layer, const float* mixed, float* qkv, float* logits);

private:
  enum Kind { Normalize, Residual, GateUp, Down, Cache, Attention, Cross };
  struct Phase {
    Kind kind;
    int source, aux, target;
    Int8Matrix* matrix;
    std::vector<std::uint32_t> words;
  };
  struct Chain {
    std::vector<Phase> phases;
    gufo::npu::Instructions instructions;
    std::vector<gufo::npu::Instructions::Patch> token, group, audio;
    int position{}, audio_groups{2};
  };
  Phase Upload(Int8Matrix& matrix, Kind kind, int source, int aux, int target);
  Chain Compile(std::vector<Phase> phases);
  std::vector<std::uint32_t> AttentionWords(const Phase& phase, int position,
                                            int groups);
  void CheckAttention(const Phase& phase);
  void Run(Chain& chain, const float* input, int offset, float* output);
  void Check(const Phase& phase);

  gufo::npu::Program program_;
  gufo::npu::DispatchLibrary dispatch_;
  gufo::npu::Buffer state_, weights_;
  std::size_t used_{};
  Chain first_, final_;
  std::vector<Chain> self_, cross_;
  bool verify_, profile_, attention_;
  int position_{}, audio_rows_{};
};
}  // namespace cohere_transcribe
