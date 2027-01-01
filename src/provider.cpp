// Registers Cohere Transcribe 2 as a Gufo speech recognition provider.
#include <algorithm>
#include <chrono>
#include <condition_variable>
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
#include "cpu.hpp"
#include "model.hpp"
#include "packed_weights.hpp"
#include "paths.hpp"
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
  return ReadConfig(PathFromUtf8(root), &supported);
}

bool Resolve(std::string_view root, std::string* error) {
  const fs::path dir = PathFromUtf8(root);
  bool supported = false;
  std::string problem;
  if (!ReadConfig(dir, &supported))
    problem = "no Cohere Transcribe 2 config.json in " + PathToUtf8(dir);
  else if (!supported)
    problem = "only the 2B cohere-transcribe-2.0 checkpoint is supported";
  else
    for (const char* name : {"model.safetensors", "tokenizer.json"})
      if (problem.empty() && !fs::is_regular_file(dir / name))
        problem = "missing " + PathToUtf8(dir / name);
  if (!problem.empty() && error)
    *error = problem;
  return problem.empty();
}

// The packed weights depend on the checkpoint; Gufo checks its own packing.
std::string PackingKey(const fs::path& weights) {
  return "cohere-transcribe-2 " + std::to_string(fs::file_size(weights)) + " " +
         std::to_string(
             fs::last_write_time(weights).time_since_epoch().count());
}

struct RunnerOptions {
  unsigned threads;
  bool clean;
  fs::path packed;      // empty: the weights stay in memory
  bool repack = false;  // write the packed file even if there is one
  std::chrono::seconds unload_after;
};

class Runner final : public ext::AsrRunner {
public:
  Runner(const fs::path& root, const RunnerOptions& options)
      : share_(std::max(1u,
                        std::thread::hardware_concurrency() / options.threads)),
        clean_(options.clean),
        unload_after_(options.unload_after),
        weights_(root / "model.safetensors"),
        text_(root / "tokenizer.json"),
        device_(gufo::npu::Device::Open()),
        packed_file_(
            options.packed.empty()
                ? nullptr
                : std::make_unique<PackedWeights>(
                      options.packed, PackingKey(root / "model.safetensors"))),
        adopt_(packed_file_ && !options.repack && packed_file_->Open()),
        first_(Arena()),
        second_(Arena()),
        packed_(std::move(packed_file_)),
        loading_((adopt_ ? packed_->Load({&first_, &second_}) : void(), 0)),
        encoder_(weights_, first_, second_, adopt_),
        decoder_(device_, weights_, second_, adopt_) {
    if (packed_ && !adopt_) {
      packed_->Write({&first_, &second_});
      packed_->Load({&first_, &second_});
    }
    // The first dispatch of each shape builds its instruction stream.
    const std::vector<float> silence(kSampleRate);
    {
      const gufo::npu::host::SharePool pool(0, share_);
      (void)encoder_.Run(LogMel(silence), {}, Waiter());
    }
    weights_.DropPages();
    last_use_ = Clock::now();
    if (packed_)
      unloader_ = std::jthread([this](std::stop_token stop) { Unload(stop); });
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

      struct Use {
        Clock::time_point& last;
        ~Use() { last = Clock::now(); }
      } use{last_use_};
      if (packed_ && !packed_->loaded())
        packed_->Load({&first_, &second_});
      const gufo::npu::host::SharePool pool(0, share_);
      for (const auto& [begin, end] : SplitAudio(samples)) {
        if (end - begin < kSampleRate / 10)
          continue;  // too short to hold speech
        auto step = Clock::now();
        const auto mel = LogMel(samples.subspan(begin, end - begin));
        result->mel_frames += mel.size() / kMels;
        result->timings.feature_extraction_ms += Milliseconds(step);

        step = Clock::now();
        const auto encoded = encoder_.Run(mel, cancelled, Waiter());
        if (encoded.empty())
          return fail("cancelled");
        result->audio_tokens += encoded.size() / Encoder::kDim;
        result->timings.audio_encoder_ms += Milliseconds(step);

        step = Clock::now();
        if (packed_)
          packed_->Wait(1, second_.arena_used());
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
  Wait Waiter() {
    if (!packed_)
      return {};
    return
        [this](int arena, std::size_t bytes) { packed_->Wait(arena, bytes); };
  }

  // Gives the weights' memory back after `unload_after_` without a request.
  void Unload(const std::stop_token& stop) {
    std::mutex sleep;
    std::condition_variable_any wake;
    while (!stop.stop_requested()) {
      std::unique_lock nap(sleep);
      wake.wait_for(nap, stop, std::chrono::seconds(1), [] { return false; });
      const std::unique_lock lock(mutex_, std::try_to_lock);
      if (lock && packed_->loaded() &&
          Clock::now() - last_use_ >= unload_after_)
        packed_->Release();
    }
  }

  // Half of the model: an arena holds at most 2 GiB. With a packed file, the
  // memory comes with Load.
  gufo::npu::BfpGemm Arena() {
    return gufo::npu::BfpGemm::Open(device_, gufo::npu::FindDesign("bfpgemm"),
                                    adopt_ ? 4096 : std::size_t(1600) << 20);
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
  std::chrono::seconds unload_after_;
  std::timed_mutex mutex_;  // one recording at a time
  Clock::time_point last_use_;
  Weights weights_;
  Text text_;
  gufo::npu::Device device_;
  std::unique_ptr<PackedWeights> packed_file_;  // until packed_ takes it
  bool adopt_;  // the packed file exists: upload nothing
  gufo::npu::BfpGemm first_, second_;
  std::unique_ptr<PackedWeights> packed_;  // goes before the arenas it fills
  int loading_;  // starts the reads before the encoder takes its places
  Encoder encoder_;
  Decoder decoder_;
  std::jthread unloader_;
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
  if (!HasSimd())
    return fail(
        "Cohere Transcribe 2 requires AVX-512 VNNI and BF16 enabled by the OS");
  const auto* threads =
      ext::FindOption<std::int64_t>(options.provider_options, "--cpu-threads");
  const auto* clean =
      ext::FindOption<bool>(options.provider_options, "--clean");
  const auto* packed =
      ext::FindOption<std::string>(options.provider_options, "--npu-weights");
  const auto* unload =
      ext::FindOption<std::int64_t>(options.provider_options, "--unload-after");
  if (unload && (!packed || *unload < 0))
    return fail("--unload-after needs --npu-weights and at least 0 seconds");
  const std::int64_t count = threads ? *threads : kDefaultThreads;
  if (count < 1 || count > std::int64_t(std::thread::hardware_concurrency()))
    return fail("--cpu-threads must be between 1 and the CPU's threads");
  RunnerOptions runner{
      .threads = unsigned(count),
      .clean = clean && *clean,
      .packed = packed ? PathFromUtf8(*packed) : fs::path{},
      .unload_after = std::chrono::seconds(unload ? *unload : 300)};
  try {
    const auto root = PathFromUtf8(options.model_root);
    try {
      return std::make_unique<Runner>(root, runner);
    } catch (const StaleWeights&) {
      runner.repack = true;
      return std::make_unique<Runner>(root, runner);
    }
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
