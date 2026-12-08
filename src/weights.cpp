#include "weights.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <functional>
#include <gufo/ext/safetensors.hpp>
#include <numeric>
#include <stdexcept>

#include "bf16.hpp"

namespace cohere_transcribe {

Weights::Weights(const std::filesystem::path& file) {
  const int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
  struct stat info{};
  if (fd < 0 || fstat(fd, &info) != 0 || info.st_size <= 0) {
    if (fd >= 0)
      close(fd);
    throw std::runtime_error("cannot read " + file.string());
  }
  size_ = std::size_t(info.st_size);
  void* map = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map == MAP_FAILED)
    throw std::runtime_error("cannot map " + file.string());
  data_ = static_cast<const std::byte*>(map);
  try {
    const auto header = gufo::safetensors::Parse({data_, size_});
    for (const auto& t : header.tensors)
      if (t.dtype == gufo::safetensors::Dtype::kBF16)
        tensors_[t.name] = {t.shape, header.payload_offset + t.begin,
                            header.payload_offset + t.end};
  } catch (...) {
    munmap(map, size_);
    throw;
  }
}

Weights::~Weights() {
  munmap(const_cast<std::byte*>(data_), size_);
}

void Weights::DropPages() const {
  madvise(const_cast<std::byte*>(data_), size_, MADV_DONTNEED);
}

std::span<const std::uint16_t> Weights::Bf16(
    const std::string& name, std::initializer_list<std::uint64_t> shape) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end() || !std::ranges::equal(it->second.shape, shape))
    throw std::runtime_error("the checkpoint has no BF16 tensor " + name +
                             " of the expected shape");
  const std::size_t n = std::accumulate(shape.begin(), shape.end(),
                                        std::size_t(1), std::multiplies<>());
  // Gufo's reader already keeps the offsets inside the file. Check the span
  // here as well, and that the values can be read as 16-bit words.
  const Entry& entry = it->second;
  if (entry.begin > entry.end || entry.end > size_ ||
      entry.end - entry.begin != n * sizeof(std::uint16_t))
    throw std::runtime_error("the BF16 tensor " + name +
                             " does not lie within the checkpoint");
  if (entry.begin % alignof(std::uint16_t) != 0)
    throw std::runtime_error("the BF16 tensor " + name +
                             " does not start on a 2-byte boundary");
  return {reinterpret_cast<const std::uint16_t*>(data_ + entry.begin), n};
}

std::vector<float> Weights::Floats(
    const std::string& name, std::initializer_list<std::uint64_t> shape) const {
  const auto values = Bf16(name, shape);
  std::vector<float> out(values.size());
  std::ranges::transform(values, out.begin(), FromBf16);
  return out;
}

}  // namespace cohere_transcribe
