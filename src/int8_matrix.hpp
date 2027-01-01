#pragma once

#include <cstdint>
#include <vector>

namespace cohere_transcribe {

/// An [outputs][inputs] matrix as int8 with one scale per 64 weights; inputs
/// is a multiple of 64, at most kMaxInputs.
class Int8Matrix {
public:
  static constexpr int kBlock = 64, kMaxInputs = 3072;

  /// A vector as uint8 (value + 128) with one scale per 64 values.
  struct Vector {
    alignas(64) std::uint8_t values[kMaxInputs];
    alignas(64) float scales[kMaxInputs / kBlock];
  };

  Int8Matrix() = default;
  Int8Matrix(int outputs, int inputs)
      : outputs_(outputs),
        inputs_(inputs),
        weights_(std::size_t((outputs + kRows - 1) / kRows) * kRows * inputs),
        scales_(std::size_t(outputs) * (inputs / kBlock)),
        offsets_(scales_.size()) {}

  [[nodiscard]] int outputs() const { return outputs_; }
  [[nodiscard]] int inputs() const { return inputs_; }

  /// Quantizes one row of bf16 weights.
  void SetRow(int row, const std::uint16_t* bf16);

  /// `n` is a multiple of 64.
  static void Quantize(const float* x, int n, Vector* out);

  /// y[r] = row r times x, for rows [begin, end).
  void Multiply(const Vector& x, float* y, int begin, int end) const;

private:
  friend class DecoderNpu;
  friend class FusedDecoder;
  std::size_t stream_{};
  static constexpr int kRows = 4;
  int outputs_{}, inputs_{};
  // [row group][input block][row within the group][64 weights]
  std::vector<std::int8_t> weights_;
  // [output row][input block]
  std::vector<float> scales_, offsets_;
};

}  // namespace cohere_transcribe
