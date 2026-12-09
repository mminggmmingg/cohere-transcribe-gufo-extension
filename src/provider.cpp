// Registers Cohere Transcribe 2 as a Gufo speech recognition provider.
#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/asr.hpp>
#include <gufo/ext/audio.hpp>
#include <gufo/ext/experimental/npu.hpp>
#include <gufo/ext/generated/cohere_transcribe_constants.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/registry.hpp>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "audio.hpp"
#include "model.hpp"
#include "text.hpp"

namespace cohere_transcribe {
namespace {

namespace ext = gufo::ext;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kMaximumTokens = 512;  // prompt included
constexpr std::int64_t kDefaultThreads = 2;
// The longest recording decoded here, from the file that `gufo transcribe`
// passes on; Gufo's server decodes its uploads itself, also up to 30 minutes.
// At 16 kHz the samples take 115 MB.
constexpr std::uint64_t kMaximumSeconds = 30 * 60;

double Milliseconds(Clock::time_point since) {
  return std::chrono::duration<double, std::milli>(Clock::now() - since)
      .count();
}

// Whether the directory holds this architecture, and in `*supported` whether
// it is the 2B checkpoint and not the smaller Nano.
bool ReadConfig(const fs::path& root, bool* supported) {
  try {
    std::ifstream file(root / "config.json", std::ios::binary);
    if (!file)
      return false;
    const std::string json{std::istreambuf_iterator<char>(file), {}};
    const auto config = gufo::json::parse(json);
    if (config.member_str("model_type") != "cohere_asr_v2")
      return false;
    const auto* encoder = config.find("encoder_config");
    const auto* decoder = config.find("decoder_config");
    *supported =
        encoder && decoder &&
        encoder->member_size("hidden_size") == Encoder::kDim &&
        encoder->member_size("num_hidden_layers") == Encoder::kLayers &&
        decoder->member_size("hidden_size") == Decoder::kDim &&
        decoder->member_size("num_hidden_layers") == Decoder::kLayers;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool Probe(std::string_view root) {
  bool supported = false;
  return ReadConfig(fs::path(root), &supported);
}

bool Resolve(std::string_view root, std::string* error) {
  const fs::path dir(root);
  bool supported = false;
  std::string problem;
  if (!ReadConfig(dir, &supported))
    problem = "no Cohere Transcribe 2 config.json in " + dir.string();
  else if (!supported)
    problem = "only the 2B cohere-transcribe-2.0 checkpoint is supported";
  else
    for (const char* name : {"model.safetensors", "tokenizer.json"})
      if (problem.empty() && !fs::is_regular_file(dir / name))
        problem = "missing " + (dir / name).string();
  if (!problem.empty() && error)
    *error = problem;
  return problem.empty();
}

class Runner final : public ext::AsrRunner {
public:
  Runner(const fs::path& root, unsigned threads, bool clean)
      : share_(std::max(1u, std::thread::hardware_concurrency() / threads)),
        clean_(clean),
        weights_(root / "model.safetensors"),
        text_(root / "tokenizer.json"),
        device_(gufo::npu::Device::Open()),
        first_(Arena()),
        second_(Arena()),
        encoder_(weights_, first_, second_),
        decoder_(weights_, second_) {
    // The first dispatch of each shape builds its instruction stream.
    const std::vector<float> silence(kSampleRate);
    const gufo::npu::host::SharePool pool(0, share_);
    (void)encoder_.Run(LogMel(silence), {});
  }

  std::string ModelId() const override { return "cohere-transcribe-2"; }

  bool Transcribe(const ext::TranscriptionRequest& request,
                  const ext::CancellationCheck& is_cancelled,
                  ext::TranscriptionResult* result,
                  std::string* error) override {
    const auto start = Clock::now();
    *result = {};
    const auto fail = [&](const std::string& message) {
      result->timings.total_ms = Milliseconds(start);
      if (error)
        *error = message;
      return false;
    };
    const auto cancelled = [&] { return is_cancelled && is_cancelled(); };
    try {
      // request.context is left out: this model takes no text prompt.
      const std::string code = LanguageCode(request.language.value_or(""));
      if (code.empty())
        return fail("unsupported language " + *request.language);
      const auto prompt = text_.Prompt(code, clean_);
      std::vector<float> decoded;
      std::span<const float> samples = request.pcm16k;
      if (!request.wav.empty()) {
        if (!Decode(request.wav, cancelled, &decoded, error)) {
          result->invalid_audio = !cancelled();
          result->timings.total_ms = Milliseconds(start);
          return false;
        }
        samples = decoded;
      }
      result->timings.decode_audio_ms = Milliseconds(start);
      result->audio_samples = samples.size();
      if (code != "unklang")
        result->language = code;

      const auto queued = Clock::now();
      std::unique_lock lock(mutex_, std::defer_lock);
      while (!lock.try_lock_for(std::chrono::milliseconds(20)))
        if (cancelled()) {
          result->timings.queue_ms = Milliseconds(queued);
          return fail("cancelled");
        }
      result->timings.queue_ms = Milliseconds(queued);

      const gufo::npu::host::SharePool pool(0, share_);
      for (const auto& [begin, end] : SplitAudio(samples)) {
        if (end - begin < kSampleRate / 10)
          continue;  // too short to hold speech
        auto step = Clock::now();
        const auto mel = LogMel(samples.subspan(begin, end - begin));
        result->mel_frames += mel.size() / kMels;
        result->timings.feature_extraction_ms += Milliseconds(step);

        step = Clock::now();
        const auto encoded = encoder_.Run(mel, cancelled);
        if (encoded.empty())
          return fail("cancelled");
        result->audio_tokens += encoded.size() / Encoder::kDim;
        result->timings.audio_encoder_ms += Milliseconds(step);

        step = Clock::now();
        bool stopped = false;
        const auto ids = decoder_.Run(
            encoded, prompt,
            std::min(request.max_new_tokens, kMaximumTokens - prompt.size()),
            [&](std::span<const std::int32_t> so_far) {
              stopped = cancelled() ||
                        (request.on_text &&
                         !request.on_text(Join(
                             result->text, text_.Decode(so_far, true), code)));
              return !stopped;
            });
        if (stopped)
          return fail("cancelled");
        result->text = Join(result->text, text_.Decode(ids), code);
        result->generated_ids.insert(result->generated_ids.end(), ids.begin(),
                                     ids.end());
        result->prompt_tokens += prompt.size();
        ++result->chunks;
        result->timings.text_decoder_ms += Milliseconds(step);
      }
      result->decoded = result->text;
      result->timings.total_ms = Milliseconds(start);
      return true;
    } catch (const std::exception& e) {
      return fail(e.what());
    }
  }

private:
  // Half of the model: an arena holds at most 2 GiB.
  gufo::npu::BfpGemm Arena() {
    return gufo::npu::BfpGemm::Open(device_, gufo::npu::FindDesign("bfpgemm"),
                                    std::size_t(1600) << 20);
  }

  static bool Decode(std::span<const std::byte> bytes,
                     const std::function<bool()>& cancelled,
                     std::vector<float>* out, std::string* error) {
    try {
      auto audio =
          gufo::core::DecodeAudio(bytes,
                                  {.formats = gufo::core::AudioFormats::kAll,
                                   .max_seconds = kMaximumSeconds,
                                   .downmix_mono = true},
                                  cancelled);
      *out = audio.sample_rate == kSampleRate
                 ? std::move(audio.samples)
                 : gufo::core::Resample(audio.samples, audio.sample_rate,
                                        kSampleRate);
      return true;
    } catch (const std::exception& e) {
      if (error)
        *error = e.what();
      return false;
    }
  }

  unsigned share_;  // of the hardware threads: one part in `share_`
  bool clean_;
  std::timed_mutex mutex_;  // one recording at a time
  Weights weights_;
  Text text_;
  gufo::npu::Device device_;
  gufo::npu::BfpGemm first_, second_;
  Encoder encoder_;
  Decoder decoder_;
};

std::unique_ptr<ext::AsrRunner> CreateWithOptions(
    const ext::AsrRunnerOptions& options, std::string* error) {
  const auto fail = [&](const std::string& message) {
    if (error)
      *error = message;
    return nullptr;
  };
  if (!options.projector_path.empty())
    return fail("Cohere Transcribe 2 does not take --mmproj");
  if (!Resolve(options.model_root, error))
    return nullptr;
  if (!__builtin_cpu_supports("avx512vnni") ||
      !__builtin_cpu_supports("avx512bf16"))
    return fail("this extension needs a CPU with AVX-512 VNNI and BF16");
  const auto* threads =
      ext::FindOption<std::int64_t>(options.provider_options, "--cpu-threads");
  const auto* clean =
      ext::FindOption<bool>(options.provider_options, "--clean");
  const std::int64_t count = threads ? *threads : kDefaultThreads;
  if (count < 1 || count > std::int64_t(std::thread::hardware_concurrency()))
    return fail("--cpu-threads must be between 1 and the CPU's threads");
  try {
    return std::make_unique<Runner>(options.model_root, unsigned(count),
                                    clean && *clean);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

std::unique_ptr<ext::AsrRunner> Create(const std::string& root,
                                       std::size_t context,
                                       std::string* error) {
  ext::AsrRunnerOptions options;
  options.model_root = root;
  options.maximum_context_tokens = context;
  return CreateWithOptions(options, error);
}

}  // namespace
}  // namespace cohere_transcribe

void cohere_transcribe_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_cohere_transcribe::
                           kProvider_cohere_transcribe_2);
  registry.AddAsrProvider({
      .id = "cohere-transcribe-2",
      .probe = &cohere_transcribe::Probe,
      .resolve = &cohere_transcribe::Resolve,
      .create = &cohere_transcribe::Create,
      .create_with_options = &cohere_transcribe::CreateWithOptions,
  });
}

void cohere_transcribe_register(gufo::ext::Registry& registry) {
  (void)registry;
}
