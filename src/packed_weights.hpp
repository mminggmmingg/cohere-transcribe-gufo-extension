// The NPU's packed weights in a file. Direct reads bring them from the SSD into
// memory lent to the NPU, past the page cache and without CPU work, and the
// encoder starts while they arrive. Between uses the memory can be given back.
#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <gufo/ext/experimental/npu.hpp>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cohere_transcribe {

/// The file does not fit this build of Gufo or of the extension: write it anew.
struct StaleWeights : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class PackedWeights {
public:
  using Arenas = std::array<gufo::npu::BfpGemm*, 2>;

  /// `key` names the checkpoint; another key needs a new file.
  PackedWeights(std::filesystem::path file, std::string key);
  ~PackedWeights();
  PackedWeights(const PackedWeights&) = delete;
  PackedWeights& operator=(const PackedWeights&) = delete;

  /// Reads the file's table. False when there is no file for this key.
  [[nodiscard]] bool Open();
  /// Writes the file from arenas that hold every matrix.
  void Write(const Arenas& arenas);

  /// Lends fresh memory to the arenas and starts reading into it. Throws
  /// StaleWeights when they refuse the file's manifests.
  void Load(const Arenas& arenas);
  /// Returns when the first `bytes` of arena `index` are there; throws when a
  /// read failed.
  void Wait(int index, std::size_t bytes);
  /// Stops reading and gives the memory back.
  void Release();
  [[nodiscard]] bool loaded() const { return memory_ != nullptr; }

private:
  struct Piece {
    std::uint64_t arena, offset, bytes, position;  // position in the file
  };

  void Read(int fd);

  std::filesystem::path file_;
  std::string key_;
  std::array<std::size_t, 2> sizes_{};
  std::array<std::vector<std::uint64_t>, 2> manifests_;  // Gufo's, per arena
  std::vector<Piece> pieces_;

  Arenas arenas_{};
  std::byte* memory_{};
  std::size_t mapped_{};
  std::vector<std::jthread> readers_;
  std::mutex mutex_;
  std::condition_variable arrived_;
  std::vector<bool> done_;
  std::size_t next_{}, complete_{};  // pieces taken; pieces done from the first
  std::exception_ptr error_;
};

}  // namespace cohere_transcribe
