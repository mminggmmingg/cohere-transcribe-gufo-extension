#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include "int8_matrix.hpp"

namespace cohere_transcribe {

// Owned by one serialized decoder. All 49 matrices share the weight arena.
class DecoderNpu {
public:
  explicit DecoderNpu(gufo::npu::Device& device);
  void Upload(Int8Matrix& matrix);
  void Multiply(const Int8Matrix& matrix, const Int8Matrix::Vector& x,
                float* y);

private:
  gufo::npu::Program program_;
  gufo::npu::DispatchLibrary dispatch_;
  gufo::npu::Buffer input_, weights_, output_;
  std::size_t used_{};
  std::vector<gufo::npu::Instructions> streams_;
  std::vector<float> results_;
  bool verify_, profile_;
};

}  // namespace cohere_transcribe
