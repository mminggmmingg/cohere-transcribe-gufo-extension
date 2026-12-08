// Token IDs to text, and the prompt that selects language and style.
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cohere_transcribe {

inline constexpr int kVocabulary = 16384, kEndOfText = 3;

/// The model's code for a language given by ISO code or English name, or
/// "unklang" for none: the model then detects it. Empty when unsupported.
[[nodiscard]] std::string LanguageCode(std::string_view language);

class Text {
public:
  /// Reads tokenizer.json; throws std::runtime_error when it is not as
  /// expected.
  explicit Text(const std::filesystem::path& tokenizer);

  /// The decoder's prompt for a LanguageCode.
  [[nodiscard]] std::vector<std::int32_t> Prompt(std::string_view code,
                                                 bool clean) const;
  /// UTF-8 text without special tokens and surrounding spaces. A character
  /// whose last bytes are still to come is left out when `partial`.
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> ids,
                                   bool partial = false) const;

private:
  std::vector<std::string> pieces_;
};

/// `text` followed by the next piece of a long recording. Chinese and
/// Japanese join without a space; for "unklang" the script decides.
[[nodiscard]] std::string Join(std::string_view text, std::string_view next,
                               std::string_view code);

}  // namespace cohere_transcribe
