#include "text.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "paths.hpp"

namespace cohere_transcribe {
namespace {

constexpr int kFirstByte = 255, kFirstPiece = kFirstByte + 256;
constexpr std::string_view kSpace = "▁", kReplacement = "�";

// The length of the character at text[i]; 0 when its bytes are not valid
// UTF-8, -1 when the text ends inside it.
int CharacterBytes(std::string_view text, std::size_t i) {
  const auto byte = [&](std::size_t at) { return std::uint8_t(text[at]); };
  const std::uint8_t lead = byte(i);
  const int n = lead < 0x80                   ? 1
                : lead >= 0xc2 && lead < 0xe0 ? 2
                : lead >= 0xe0 && lead < 0xf0 ? 3
                : lead >= 0xf0 && lead < 0xf5 ? 4
                                              : 0;
  for (int k = 1; k < n; ++k) {
    if (i + std::size_t(k) >= text.size())
      return -1;
    const std::uint8_t b = byte(i + std::size_t(k));
    // The second byte also rules out overlong forms, surrogates and code
    // points past U+10FFFF.
    const std::uint8_t lo = k > 1          ? 0x80
                            : lead == 0xe0 ? 0xa0
                            : lead == 0xf0 ? 0x90
                                           : 0x80;
    const std::uint8_t hi = k > 1          ? 0xbf
                            : lead == 0xed ? 0x9f
                            : lead == 0xf4 ? 0x8f
                                           : 0xbf;
    if (b < lo || b > hi)
      return 0;
  }
  return n;
}

bool ChineseOrJapanese(std::string_view text) {
  std::size_t letters = 0, cjk = 0;
  for (std::size_t i = 0; i < text.size();) {
    const int n = std::max(1, CharacterBytes(text, i));
    char32_t c = std::uint8_t(text[i]);
    if (n > 1) {
      c &= 0x7fu >> n;
      for (int k = 1; k < n; ++k)
        c = c << 6 | (std::uint8_t(text[i + std::size_t(k)]) & 0x3f);
    }
    i += std::size_t(n);
    const auto in = [c](char32_t lo, char32_t hi) {
      return c >= lo && c <= hi;
    };
    const bool wide = in(0x3041, 0x30ff) || in(0x31f0, 0x31ff) ||
                      in(0x3400, 0x4dbf) || in(0x4e00, 0x9fff) ||
                      in(0xf900, 0xfaff) || in(0xff66, 0xff9f) ||
                      in(0x20000, 0x2fa1f);
    const bool other =
        in('A', 'Z') || in('a', 'z') || in(0xc0, 0x1fff) || in(0xac00, 0xd7a3);
    letters += wide || other;
    cjk += wide;
  }
  return 2 * cjk > letters;
}

}  // namespace

std::string LanguageCode(std::string_view language) {
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 14>
      kLanguages{{{"ar", "arabic"},
                  {"de", "german"},
                  {"el", "greek"},
                  {"en", "english"},
                  {"es", "spanish"},
                  {"fr", "french"},
                  {"it", "italian"},
                  {"ja", "japanese"},
                  {"ko", "korean"},
                  {"nl", "dutch"},
                  {"pl", "polish"},
                  {"pt", "portuguese"},
                  {"vi", "vietnamese"},
                  {"zh", "chinese"}}};
  std::string name(language);
  for (char& c : name)
    c = c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c;
  if (name.empty() || name == "auto")
    return "unklang";
  for (const auto& [code, full] : kLanguages)
    if (name == code || name == full)
      return std::string(code);
  return {};
}

Text::Text(const std::filesystem::path& tokenizer) : pieces_(kVocabulary) {
  std::ifstream file(tokenizer, std::ios::binary);
  const std::string json{std::istreambuf_iterator<char>(file), {}};
  const auto root = gufo::json::parse(json);
  const auto* model = root.find("model");
  const auto* vocabulary = model ? model->find("vocab") : nullptr;
  if (!vocabulary || vocabulary->members().size() != pieces_.size())
    throw std::runtime_error("unexpected vocabulary in " +
                             PathToUtf8(tokenizer));
  for (const auto& [piece, id] : vocabulary->members()) {
    std::string& text = pieces_.at(id.as_size(pieces_.size()));
    for (std::size_t i = 0; i < piece.size();)
      if (std::string_view(piece).substr(i).starts_with(kSpace)) {
        text += ' ';
        i += kSpace.size();
      } else {
        text += piece[i++];
      }
  }
  if (pieces_[kFirstByte] != "<0x00>" || pieces_[kEndOfText] != "<|endoftext|>")
    throw std::runtime_error("unexpected tokens in " + PathToUtf8(tokenizer));
}

std::vector<std::int32_t> Text::Prompt(std::string_view code,
                                       bool clean) const {
  const auto id = [&](std::string_view token) {
    const auto it =
        std::find(pieces_.begin(), pieces_.begin() + kFirstByte, token);
    if (it == pieces_.begin() + kFirstByte)
      throw std::runtime_error("no token " + std::string(token));
    return std::int32_t(it - pieces_.begin());
  };
  const auto space =
      std::find(pieces_.begin() + kFirstPiece, pieces_.end(), " ");
  return {std::int32_t(space - pieces_.begin()),
          id("<|startofcontext|>"),
          id("<|startoftranscript|>"),
          id("<|pnc|>"),
          id(clean ? "<|clean|>" : "<|verbatim|>"),
          id("<|" + std::string(code) + "|>")};
}

std::string Text::Decode(std::span<const std::int32_t> ids,
                         bool partial) const {
  std::string raw, text;
  for (const std::int32_t id : ids)
    if (id >= kFirstPiece && id < kVocabulary)
      raw += pieces_[std::size_t(id)];
    else if (id >= kFirstByte && id < kFirstPiece)
      raw += char(id - kFirstByte);
  for (std::size_t i = 0; i < raw.size();) {
    const int n = CharacterBytes(raw, i);
    if (n > 0) {
      text.append(raw, i, std::size_t(n));
      i += std::size_t(n);
    } else if (n < 0 && partial) {
      break;
    } else {
      text += kReplacement;
      ++i;
    }
  }
  const std::size_t first = text.find_first_not_of(" \n\r\t");
  if (first == std::string::npos)
    return {};
  return text.substr(first, text.find_last_not_of(" \n\r\t") - first + 1);
}

std::string Join(std::string_view text, std::string_view next,
                 std::string_view code) {
  std::string out(text);
  const bool spaced = code == "unklang"
                          ? !ChineseOrJapanese(out + std::string(next))
                          : code != "zh" && code != "ja";
  if (!text.empty() && !next.empty() && spaced)
    out += ' ';
  return out += next;
}

}  // namespace cohere_transcribe
