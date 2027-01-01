// Checks the parts that need no NPU: the audio front end against transformers'
// features, text handling, reading a checkpoint, and the AVX-512 kernels
// against plain loops.
// Usage: cohere_transcribe_test FIXTURES [MODEL_DIR]; with a model directory
// it also checks the tokenizer.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "audio.hpp"
#include "bf16.hpp"
#include "cpu.hpp"
#include "int8_matrix.hpp"
#include "kernels_check.hpp"
#include "paths.hpp"
#include "text.hpp"
#include "weights.hpp"

namespace ct = cohere_transcribe;

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  failures += !ok;
}

void Audio(const std::filesystem::path& fixtures) {
  std::vector<float> x(20800);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double t = double(i) / ct::kSampleRate, pi = std::numbers::pi;
    x[i] = float((0.3 * std::sin(2 * pi * (200 + 1500 * t) * t) +
                  0.05 * std::sin(2 * pi * 3100 * t)) *
                 (0.2 + std::pow(std::sin(5 * t), 2)));
  }
  const auto mel = ct::LogMel(x);
  // Every tenth frame of the reference, one line each.
  std::ifstream file(fixtures / "mel.txt");
  const std::vector<float> reference{std::istream_iterator<float>(file), {}};
  double error = 0, power = 0;
  if (mel.size() == 130 * ct::kMels && reference.size() == 13 * ct::kMels)
    for (std::size_t i = 0; i < reference.size(); ++i) {
      const std::size_t frame = i / ct::kMels * 10;
      const float value = mel[frame * ct::kMels + i % ct::kMels];
      error += std::pow(value - reference[i], 2);
      power += std::pow(reference[i], 2);
    }
  std::printf("     mel: %zu frames, relative error %.1e\n",
              mel.size() / ct::kMels, std::sqrt(error / power));
  Check(power > 0 && std::sqrt(error / power) < 2e-2,
        "features match transformers");

  Check(ct::SplitAudio(std::vector<float>(35 * ct::kSampleRate)).size() == 1,
        "35 s stay whole");
  std::vector<float> noise(80 * ct::kSampleRate, 0.1f);
  std::fill_n(noise.begin() + 32 * ct::kSampleRate, ct::kSampleRate / 5, 0.f);
  const auto pieces = ct::SplitAudio(noise);
  Check(pieces.size() == 3 && pieces[0].second == 32 * ct::kSampleRate &&
            pieces[1].first == pieces[0].second &&
            pieces.back().second == noise.size(),
        "long audio splits at the quiet point");
}

void Languages() {
  Check(ct::LanguageCode("ko") == "ko" && ct::LanguageCode("Korean") == "ko" &&
            ct::LanguageCode("") == "unklang" && ct::LanguageCode("xx").empty(),
        "language names and codes");
  Check(ct::Join("a", "b", "en") == "a b" && ct::Join("", "b", "en") == "b" &&
            ct::Join("今日", "明日", "ja") == "今日明日" &&
            ct::Join("今日", "明日", "unklang") == "今日明日" &&
            ct::Join("오늘", "내일", "unklang") == "오늘 내일",
        "pieces join with the language's spacing");
}

void Tokenizer(const std::filesystem::path& model) {
  const ct::Text text(model / "tokenizer.json");
  Check(text.Prompt("ko", true) ==
            std::vector<std::int32_t>{13764, 7, 4, 5, 222, 110},
        "prompt tokens");
  // The bytes of U+D55C as byte tokens (<0x00> is 255).
  const std::vector<std::int32_t> ids{255 + 0xed, 255 + 0x95, 255 + 0x9c};
  const std::span<const std::int32_t> all(ids);
  Check(text.Decode(all) == "한" && text.Decode(all.first(2), true).empty() &&
            text.Decode(all.first(1)) == "�",
        "byte tokens join into characters");
}

void Kernels() {
  std::mt19937 rng(7);
  std::normal_distribution<float> normal;
  constexpr int kOut = 37, kIn = 1024;
  std::vector<std::uint16_t> w(kOut * kIn);
  std::vector<float> x(kIn), y(kOut);
  for (auto& v : w) {
    const float f = normal(rng);
    std::uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    v = std::uint16_t(bits >> 16);
  }
  for (float& v : x)
    v = normal(rng);
  ct::Int8Matrix matrix(kOut, kIn);
  ct::Int8Matrix::Vector q;
  for (int r = 0; r < kOut; ++r)
    matrix.SetRow(r, w.data() + r * kIn);
  ct::Int8Matrix::Quantize(x.data(), kIn, &q);
  matrix.Multiply(q, y.data(), 0, kOut);
  std::vector<float> one_row(kOut);
  for (int r = 0; r < kOut; ++r)
    matrix.Multiply(q, one_row.data(), r, r + 1);
  Check(y == one_row, "blocked int8 products match single rows exactly");
  for (int r = 1; r < kOut - 1; ++r)
    one_row[r] = 0.f;
  matrix.Multiply(q, one_row.data(), 1, kOut - 1);
  Check(y == one_row, "int8 products allow unaligned row ranges");
  double error = 0, power = 0;
  for (int r = 0; r < kOut; ++r) {
    double sum = 0;
    for (int i = 0; i < kIn; ++i)
      sum += double(ct::FromBf16(w[r * kIn + i])) * x[i];
    error += std::pow(y[r] - sum, 2);
    power += sum * sum;
  }
  std::printf("     int8: relative error %.1e\n", std::sqrt(error / power));
  Check(std::sqrt(error / power) < 1.5e-2, "int8 products");
  constexpr int kTailInputs = 1088;
  const std::vector<std::uint16_t> ones(kTailInputs, 0x3f80);
  const std::vector<float> input(kTailInputs, 1.f);
  ct::Int8Matrix tail(4, kTailInputs);
  for (int r = 0; r < tail.outputs(); ++r)
    tail.SetRow(r, ones.data());
  ct::Int8Matrix::Quantize(input.data(), kTailInputs, &q);
  tail.Multiply(q, y.data(), 0, tail.outputs());
  for (int r = 0; r < tail.outputs(); ++r)
    Check(std::abs(y[r] - kTailInputs) < 0.001f,
          "int8 products handle a partial correction block");
  Check(AttentionError() < 1e-5, "attention of one head");
}

// A safetensors file with the BF16 tensor "w" = {1, 2}: its header is padded
// with `pad` spaces, and `payload` of the tensor's 4 bytes follow it.
void WriteCheckpoint(const std::filesystem::path& path, std::size_t pad,
                     std::size_t payload = 4) {
  std::string header =
      R"({"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
  header.append(pad, ' ');
  std::ofstream file(path, std::ios::binary);
  for (int i = 0; i < 8; ++i)
    file.put(char(std::uint64_t(header.size()) >> (8 * i)));
  file << header;
  file.write("\x80\x3f\x00\x40", std::streamsize(payload));
}

void Checkpoint() {
  const auto dir = std::filesystem::temp_directory_path() /
                   ct::PathFromUtf8("cohere_transcribe_ä_" +
                                    std::to_string(std::random_device{}()));
  std::filesystem::create_directories(dir);
  const std::size_t header =
      std::string_view(
          R"({"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})")
          .size();
  const std::size_t aligned = (8 - header % 8) % 8;  // payload at 8 bytes
  // Why reading "w" fails; empty when it does not.
  const auto refusal = [](const std::filesystem::path& path,
                          std::initializer_list<std::uint64_t> shape) {
    try {
      const ct::Weights weights(path);
      (void)weights.Bf16("w", shape);
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string();
  };

  WriteCheckpoint(dir / "good.safetensors", aligned);
  try {
    const ct::Weights weights(dir / "good.safetensors");
    Check(weights.Floats("w", {2}) == std::vector<float>{1, 2},
          "a checkpoint's tensor");
  } catch (const std::exception& e) {
    std::printf("     %s\n", e.what());
    Check(false, "a checkpoint's tensor");
  }
  Check(!refusal(dir / "good.safetensors", {1, 2}).empty(),
        "a tensor of another shape is refused");
  WriteCheckpoint(dir / "odd.safetensors", aligned + 1);
  Check(refusal(dir / "odd.safetensors", {2}).ends_with("2-byte boundary"),
        "a tensor off a 2-byte boundary is refused");
  WriteCheckpoint(dir / "cut.safetensors", aligned, 2);
  Check(!refusal(dir / "cut.safetensors", {2}).empty(),
        "a cut checkpoint is refused");
  std::filesystem::remove_all(dir);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2)
    return 2;
  Audio(argv[1]);
  Languages();
  Checkpoint();
  if (ct::HasSimd())
    Kernels();
  else
    std::puts("skip AVX-512 kernels: required CPU or OS features unavailable");
  if (argc > 2)
    Tokenizer(argv[2]);
  return failures != 0;
}
