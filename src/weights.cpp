#include "weights.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <functional>
#include <gufo/ext/safetensors.hpp>
#include <numeric>
#include <stdexcept>
#include <system_error>

#include "bf16.hpp"

namespace cohere_transcribe {
namespace {

void Unmap(const std::byte* data, [[maybe_unused]] std::size_t size) {
#ifdef _WIN32
  UnmapViewOfFile(data);
#else
  munmap(const_cast<std::byte*>(data), size);
#endif
}

}  // namespace

Weights::Weights(const std::filesystem::path& file) {
#ifdef _WIN32
  const HANDLE fd =
      CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fd == INVALID_HANDLE_VALUE)
    throw std::system_error(GetLastError(), std::system_category(),
                            "cannot open the checkpoint");
  LARGE_INTEGER length{};
  if (!GetFileSizeEx(fd, &length) || length.QuadPart <= 0) {
    CloseHandle(fd);
    throw std::runtime_error("cannot get the checkpoint size");
  }
  size_ = std::size_t(length.QuadPart);
  const HANDLE mapping =
      CreateFileMappingW(fd, nullptr, PAGE_READONLY, 0, 0, nullptr);
  const DWORD mapping_error = GetLastError();
  CloseHandle(fd);
  if (!mapping)
    throw std::system_error(mapping_error, std::system_category(),
                            "cannot create the checkpoint mapping");
  const void* map = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
  const DWORD view_error = GetLastError();
  CloseHandle(mapping);
  if (!map)
    throw std::system_error(view_error, std::system_category(),
                            "cannot map the checkpoint");
#else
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
#endif
  data_ = static_cast<const std::byte*>(map);
  try {
    const auto header = gufo::safetensors::Parse({data_, size_});
    for (const auto& t : header.tensors)
      if (t.dtype == gufo::safetensors::Dtype::kBF16)
        tensors_[t.name] = {t.shape, header.payload_offset + t.begin,
                            header.payload_offset + t.end};
  } catch (...) {
    Unmap(data_, size_);
    throw;
  }
}

Weights::~Weights() {
  Unmap(data_, size_);
}

void Weights::DropPages() const {
#ifndef _WIN32
  madvise(const_cast<std::byte*>(data_), size_, MADV_DONTNEED);
#endif
  // Windows can trim file-backed pages under pressure. The decoder still
  // needs a stable pointer into this view for the token embedding.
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
