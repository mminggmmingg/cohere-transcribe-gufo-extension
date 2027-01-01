#include "decoder_npu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace cohere_transcribe {
namespace {
constexpr int kCores = 32, kRecord = 4096, kBlock = Int8Matrix::kBlock;
constexpr int kBlocks = kRecord / kBlock;
constexpr int kStride = kRecord + kBlocks * sizeof(float);

// Each shim supplies two cores. Each column returns four interleaved records.
std::size_t WeightRecord(int core, int record, int records) {
  return ((core / 2) * records + record) * 2 + core % 2;
}

std::size_t OutputRecord(int core, int record, int records) {
  return ((core / 4) * records + record) * 4 + core % 4;
}
}  // namespace

DecoderNpu::DecoderNpu(gufo::npu::Device& device)
    : verify_(std::getenv("GUFO_COHERE_VERIFY_INT8") != nullptr),
      profile_(std::getenv("GUFO_NPU_PROFILE") != nullptr) {
  const auto dir = gufo::npu::FindDesign("cohere_i8");
  program_ = gufo::npu::Program::Load(device, dir / "cohere_i8.xclbin");
#ifdef _WIN32
  const auto library = dir / "cohere_i8_dispatch.dll";
#else
  const auto library = dir / "cohere_i8_dispatch.so";
#endif
  dispatch_ = gufo::npu::DispatchLibrary::Open(library, 3);
  input_ = program_.Allocate(2 * kStride, 3);
  weights_ = program_.Allocate(136 << 20, 4);
  output_ = program_.Allocate(64 << 10, 5);
  std::memset(input_.data(), 0, input_.size());
}

void DecoderNpu::Upload(Int8Matrix& matrix) {
  const int width = matrix.inputs();
  const int bytes = matrix.outputs() * width;
  const int packed_bytes = bytes / kRecord * kStride;
  if ((width != 1024 && width != 3072) || bytes % (kCores * kRecord) ||
      matrix.outputs() % kCores || used_ + packed_bytes > weights_.size() ||
      bytes / kRecord * 4 * sizeof(float) > output_.size())
    throw std::runtime_error("Unsupported Cohere INT8 matrix");
  const int records = bytes / (kCores * kRecord);
  const int blocks = width / kBlock;
  std::vector<std::int8_t> packed(packed_bytes);
  for (int core = 0; core < kCores; ++core)
    for (int r = 0; r < records; ++r) {
      auto* dst = packed.data() + WeightRecord(core, r, records) * kStride;
      for (int b = 0; b < kBlocks; ++b) {
        const int index = (core * records + r) * kBlocks + b;
        std::memcpy(dst + kRecord + b * sizeof(float), &matrix.scales_[index],
                    sizeof(float));
        const int row = index / blocks;
        constexpr int group = Int8Matrix::kRows;
        const int src =
            (row / group * blocks + index % blocks) * group + row % group;
        std::memcpy(dst + b * kBlock, matrix.weights_.data() + src * kBlock,
                    kBlock);
      }
    }
  std::memcpy(weights_.data() + used_, packed.data(), packed_bytes);
  weights_.ToDevice(used_, packed_bytes);
  const std::int32_t args[] = {int(used_ / 4), records, width};
  const auto words = dispatch_.Generate(args);
  if (words.size() <= 4)
    throw std::runtime_error("Cohere INT8 dispatch generation failed");
  auto stream = program_.AllocateInstructions(words.size());
  stream.Assign(words);
  matrix.stream_ = streams_.size();
  streams_.push_back(std::move(stream));
  used_ += packed_bytes;
  if (!verify_) {
    std::vector<std::int8_t>().swap(matrix.weights_);
    std::vector<float>().swap(matrix.scales_);
  }
  std::vector<float>().swap(matrix.offsets_);
}

void DecoderNpu::Multiply(const Int8Matrix& matrix, const Int8Matrix::Vector& x,
                          float* y) {
  const int width = matrix.inputs();
  const int blocks = width / kBlock;
  const int count = matrix.outputs() * blocks;
  const int records = count / (kCores * kBlocks);
  auto* values = reinterpret_cast<std::int8_t*>(input_.data());
  for (int i = 0; i < width; ++i)
    values[i] = std::int8_t(int(x.values[i]) - 128);
  std::memcpy(values + kRecord, x.scales, blocks * sizeof(float));
  std::memcpy(values + kStride, values, kStride);
  input_.ToDevice();
  const auto start = std::chrono::steady_clock::now();
  program_.Start(streams_.at(matrix.stream_), {&input_, &weights_, &output_})
      .Wait();
  if (profile_)
    std::fprintf(stderr, "cohere_i8: %dx%d %.1f us\n", matrix.outputs(), width,
                 std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - start)
                     .count());
  const int floats = kCores * records * 4;
  results_.resize(floats);
  output_.FromDevice(0, floats * sizeof(float));
  std::memcpy(results_.data(), output_.data(), floats * sizeof(float));
  for (int core = 0; core < kCores; ++core) {
    for (int r = 0; r < records; ++r) {
      // A 3072-wide row can straddle records. Only completed rows are emitted.
      const int first = r * kRecord / width;
      const int rows = (r + 1) * kRecord / width - first;
      const auto* src = results_.data() + OutputRecord(core, r, records) * 4;
      std::memcpy(y + core * (matrix.outputs() / kCores) + first, src,
                  rows * sizeof(float));
    }
  }
  if (verify_) {
    for (int row = 0; row < matrix.outputs(); ++row) {
      float reference = 0, magnitude = 0;
      for (int b = 0; b < blocks; ++b) {
        constexpr int group = Int8Matrix::kRows;
        const auto* w =
            matrix.weights_.data() +
            ((row / group * blocks + b) * group + row % group) * kBlock;
        int dot = 0;
        for (int i = 0; i < kBlock; ++i)
          dot += (int(x.values[b * kBlock + i]) - 128) * w[i];
        const float term =
            float(dot) * (matrix.scales_[row * blocks + b] * x.scales[b]);
        reference += term;
        magnitude += std::abs(term);
      }
      if (!std::isfinite(y[row]) ||
          std::abs(reference - y[row]) > 1e-5f * magnitude + 1e-7f)
        throw std::runtime_error("Cohere INT8 output mismatch at " +
                                 std::to_string(row) + " expected " +
                                 std::to_string(reference) + " got " +
                                 std::to_string(y[row]));
    }
  }
}

}  // namespace cohere_transcribe
