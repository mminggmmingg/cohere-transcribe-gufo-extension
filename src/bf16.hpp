#pragma once

#include <cstdint>
#include <cstring>

namespace cohere_transcribe {

inline float FromBf16(std::uint16_t h) {
  const std::uint32_t bits = std::uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

}  // namespace cohere_transcribe
