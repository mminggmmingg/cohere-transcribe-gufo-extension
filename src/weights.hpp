// The checkpoint's BF16 tensors, read from a mapped model.safetensors.
#pragma once

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace cohere_transcribe {

class Weights {
public:
  /// Throws std::runtime_error when the file or a tensor is not as expected.
  explicit Weights(const std::filesystem::path& file);
  ~Weights();
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  /// The values of a BF16 tensor of this shape.
  [[nodiscard]] std::span<const std::uint16_t> Bf16(
      const std::string& name,
      std::initializer_list<std::uint64_t> shape) const;
  [[nodiscard]] std::vector<float> Floats(
      const std::string& name,
      std::initializer_list<std::uint64_t> shape) const;

  /// Lets the kernel drop the file's pages from this process; reading a tensor
  /// again brings them back.
  void DropPages() const;

private:
  struct Entry {
    std::vector<std::uint64_t> shape;
    std::uint64_t begin, end;  // bytes from the start of the file
  };
  const std::byte* data_{};
  std::size_t size_{};
  std::unordered_map<std::string, Entry> tensors_;
};

}  // namespace cohere_transcribe
