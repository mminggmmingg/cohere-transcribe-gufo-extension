#pragma once

namespace cohere_transcribe {

// Keep this check in a translation unit compiled without the SIMD flags.
[[nodiscard]] bool HasSimd();

}  // namespace cohere_transcribe
