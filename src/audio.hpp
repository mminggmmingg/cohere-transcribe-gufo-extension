// Audio front end: splits long recordings at quiet points and computes the
// normalized log-mel features the model was trained on.
#pragma once

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace cohere_transcribe {

inline constexpr int kSampleRate = 16000, kHop = 160, kMels = 128;

/// [begin, end) sample ranges of at most 35 s. Recordings over 35 s are cut
/// at the quietest 0.1 s of the last 5 s of each piece.
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> SplitAudio(
    std::span<const float> samples);

/// [frames][kMels] features of 16 kHz samples, one frame per 10 ms, each mel
/// band normalized to zero mean and unit variance. Needs at least 2 frames.
[[nodiscard]] std::vector<float> LogMel(std::span<const float> samples);

}  // namespace cohere_transcribe
