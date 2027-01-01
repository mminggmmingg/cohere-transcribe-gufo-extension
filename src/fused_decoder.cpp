#include "fused_decoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "model.hpp"

namespace cohere_transcribe {
namespace {
namespace host = gufo::npu::host;
constexpr int kDim = 1024, kStride = 1088, kCores = 32;
// State offsets in 32-bit words. Each input DMA reads 64 padding words.
constexpr int kHidden = 0, kSelf = kStride, kCross = 2 * kStride,
              kMixed = 3 * kStride, kGated = 4 * kStride, kOutput = 8192,
              kNorm = 24576;
constexpr int kPositions = 512, kHead = 128, kPlane = kPositions * 2 * kHead;
// Self mode uses one XRT buffer. Keep transient QKV adjacent to the
// per-token headers, then interleave each layer's activations with four
// planes of [position][K,V]. This keeps the second drain stride in range.
constexpr int kRotary = 65536, kQkv = 650000, kQkvStride = 4096;
constexpr int kLayer = 18432 + 4 * kPlane, kWork = 700000, kAudio = 6 << 20;
constexpr int kArena = 14 << 20;
constexpr int kHistory = kWork + 16384;
static_assert(kRotary + kPositions * kHead <= kQkv - kStride);
static_assert(kQkv + Decoder::kLayers * kQkvStride <= kWork - kStride);
static_assert(kHistory + 4 * kPlane + kStride + 64 <= kWork + kLayer);
static_assert(kWork + Decoder::kLayers * kLayer + kDim <= kAudio);
static_assert(kAudio + Decoder::kLayers * 8 * kPlane <= kArena);
// A one-record DMA uses a different descriptor encoding. Always schedule
// at least two records, then mask all positions beyond the valid length.
int Groups(int rows) {
  return std::max(2, (rows + 3) / 4);
}
static_assert(kNorm + (3 * Decoder::kLayers + 1) * kStride <= 65536);
}  // namespace

FusedDecoder::FusedDecoder(gufo::npu::Device& device, Decoder& decoder,
                           bool attention)
    : verify_(std::getenv("GUFO_COHERE_VERIFY_INT8") != nullptr),
      profile_(std::getenv("GUFO_NPU_PROFILE") != nullptr),
      attention_(attention) {
  const std::string name = attention ? "cohere_self" : "cohere_fused";
  const auto dir = gufo::npu::FindDesign(name);
  program_ = gufo::npu::Program::Load(device, dir / (name + ".xclbin"));
#ifdef _WIN32
  const auto library = dir / (name + "_dispatch.dll");
#else
  const auto library = dir / (name + "_dispatch.so");
#endif
  dispatch_ = gufo::npu::DispatchLibrary::Open(library, attention ? 14 : 9);
  state_ = program_.Allocate(attention ? 192 << 20 : 65536 * 4, 3);
  if (!attention)
    weights_ = program_.Allocate(136 << 20, 4);
  std::memset(state_.data(), 0, state_.size());
  auto* state = state_.as<float>().data();
  if (attention) {
    for (int t = 0; t < kPositions; ++t) {
      const int at = kRotary + t * kHead;
      for (int i = 0; i < 64; ++i) {
        const double angle = t * std::pow(10000., -double(i) / 64);
        state[at + i] = float(std::cos(angle));
        state[at + 64 + i] = float(std::sin(angle));
      }
    }
  }
  int next = kNorm;
  const auto norm = [&](const std::vector<float>& values, int source) {
    const int at = attention ? source - kStride : next;
    std::memcpy(state_.as<float>().data() + at, values.data(),
                kDim * sizeof(float));
    next += kStride;
    return at;
  };
  std::vector<Phase> pending;
  int hidden = attention ? kWork : kHidden;
  for (int index = 0; index < Decoder::kLayers; ++index) {
    auto& layer = decoder.layers_[index];
    const int base = kWork + index * kLayer;
    const int qkv = attention ? kQkv + index * kQkvStride : kOutput;
    const int mixed = attention ? hidden + kStride : kMixed;
    const int residual = attention ? base + 4 * kStride : kSelf;
    const int query = attention ? base + 7 * kStride : kOutput;
    const int cross_in = attention ? residual + kStride : kMixed;
    const int cross_out = attention ? base + 10 * kStride : kCross;
    const int gated = attention ? cross_out + kDim : kGated;
    const int down = attention ? base + kLayer : kHidden;
    pending.push_back(Upload(layer.qkv, Normalize, hidden,
                             norm(layer.self_norm, hidden), qkv));
    if (attention) {
      std::copy_n(layer.query_norm.data(), kHead, state + qkv - 1024);
      std::copy_n(layer.key_norm.data(), kHead, state + qkv - 1024 + kHead);
      const int history = kHistory + index * kLayer;

      pending.push_back({Attention, qkv, history, mixed, nullptr, {}});
    } else {
      if (index == 0)
        first_ = Compile(std::move(pending));
      else
        cross_.push_back(Compile(std::move(pending)));
      pending.clear();
    }
    pending.push_back(
        Upload(layer.self_output, Residual, mixed, hidden, residual));
    pending.push_back(Upload(layer.cross_query, Normalize, residual,
                             norm(layer.cross_norm, residual), query));
    if (attention) {
      std::copy_n(layer.cross_query_norm.data(), kHead,
                  state + query - kStride);
      pending.push_back(
          {Cross, query, kAudio + index * 8 * kPlane, cross_in, nullptr, {}});
    } else {
      self_.push_back(Compile(std::move(pending)));
      pending.clear();
    }
    pending.push_back(
        Upload(layer.cross_output, Residual, cross_in, residual, cross_out));
    pending.push_back(Upload(layer.gate_up, GateUp, cross_out,
                             norm(layer.ff_norm, cross_out), gated));
    pending.push_back(Upload(layer.down, Down, gated, cross_out, down));
    hidden = down;
  }
  if (attention)
    first_ = Compile(pending);
  else
    cross_.push_back(Compile(pending));
  pending.push_back(Upload(decoder.head_, Normalize, hidden,
                           norm(decoder.final_norm_, hidden), kOutput));
  final_ = Compile(std::move(pending));
  state_.ToDevice();
}

FusedDecoder::Phase FusedDecoder::Upload(Int8Matrix& matrix, Kind kind,
                                         int source, int aux, int target) {
  const int width = matrix.inputs();
  const int tiles = matrix.outputs() / (kind == GateUp ? 2 : 1) / kDim;
  const int chunks = width / kDim;
  const int per_tile = 16 * chunks * (kind == GateUp ? 2 : 1);
  const int per_stream = tiles * per_tile;
  if (attention_) {
    const int info[] = {kind, chunks, tiles, per_tile, 0, 0};
    std::memcpy(state_.as<float>().data() + aux - 64, info, sizeof(info));
  }
  const int bytes = 16 * per_stream * kStride * 4;
  if (tiles <= 0 || chunks != (kind == Down ? 3 : 1) ||
      std::size_t(bytes) != matrix.scales_.size() * 68 ||
      used_ + bytes > (136u << 20))
    throw std::runtime_error("Invalid fused Cohere matrix");
  std::vector<std::int8_t> packed(bytes);
  for (int core = 0; core < kCores; ++core)
    for (int tile = 0; tile < tiles; ++tile) {
      // Drains join four cores in each column, one 32-row tile at a time.
      const int first = ((core / 4 * tiles + tile) * 4 + core % 4) * 32;
      for (int r = 0; r < per_tile / 2; ++r) {
        const int record =
            core / 2 * per_stream + tile * per_tile + 2 * r + core % 2;
        auto* dst = packed.data() + record * kStride * 4;
        for (int b = 0; b < 64; ++b) {
          const int index = r * 64 + b;
          const int blocks = width / 64;
          const int line =
              attention_ ? (r / (blocks / 4)) * 16 + b % 16 : index / blocks;
          const int row =
              first + line % 32 + (line / 32) * (matrix.outputs() / 2);
          const int block =
              attention_ ? (r % (blocks / 4)) * 4 + b / 16 : index % blocks;
          constexpr int group = Int8Matrix::kRows;
          const int src = (row / group * blocks + block) * group + row % group;
          const auto* codes = matrix.weights_.data() + src * 64;
          if (attention_) {
            auto* lane = dst + (b / 8) * 512 + b % 8;
            for (int k = 0; k < 64; ++k)
              lane[k * 8] = codes[k];
          } else {
            std::memcpy(dst + b * 64, codes, 64);
          }
          std::memcpy(dst + 4096 + b * 4, &matrix.scales_[row * blocks + block],
                      4);
        }
      }
    }
  auto& arena = attention_ ? state_ : weights_;
  const int base = int(used_ / 4) + (attention_ ? kArena : 0);
  std::memcpy(arena.data() + base * 4, packed.data(), bytes);
  if (!attention_)
    arena.ToDevice(used_, bytes);
  const std::int32_t args[] = {
      base,
      attention_ ? (kind == Down ? 1024 : source - aux + 64) : source,
      attention_ ? aux - 64 : aux,
      target,
      attention_ ? 128 * tiles : int(kind),
      chunks,
      tiles,
      attention_ ? per_stream : per_tile,
      attention_ ? per_stream * kStride : per_stream,
      0,
      0,
      128,
      kStride,
      0};
  used_ += bytes;
  const auto words = dispatch_.Generate(std::span(args, attention_ ? 14 : 9));
  if (words.size() <= 4 || words[3] != words.size_bytes())
    throw std::runtime_error("Invalid fused Cohere instruction stream");
  if (!verify_) {
    std::vector<std::int8_t>().swap(matrix.weights_);
    std::vector<float>().swap(matrix.scales_);
    std::vector<float>().swap(matrix.offsets_);
  }
  return {kind, source, aux, target, &matrix, {words.begin(), words.end()}};
}

std::vector<std::uint32_t> FusedDecoder::AttentionWords(const Phase& p, int pos,
                                                        int groups) {
  const bool cross = p.kind == Cross;
  const std::int32_t args[] = {p.aux,
                               cross ? kStride + 64 : 1024,
                               p.source - kStride - (cross ? 64 : 0),
                               p.target,
                               128,
                               cross ? 1 : 2,
                               cross ? 1 : 2,
                               groups,
                               0,
                               cross ? kPlane : 0,
                               cross ? 0 : kPlane,
                               cross ? 128 : p.aux - p.target + pos * 256,
                               1024,
                               cross ? 0 : kPlane - 256};
  auto words = dispatch_.Generate(args);
  if (words.size() <= 4 || words[3] != words.size_bytes())
    throw std::runtime_error("Invalid attention instruction stream");
  return {words.begin(), words.end()};
}

FusedDecoder::Chain FusedDecoder::Compile(std::vector<Phase> phases) {
  Chain chain;
  std::vector<std::uint32_t> txn{phases[0].words[0], phases[0].words[1], 0, 0};
  for (auto& phase : phases) {
    if (!phase.matrix) {
      phase.words = AttentionWords(phase, 0, 2);
      const auto patches = [&](int pos, int groups) {
        auto diff = gufo::npu::DiffInstructions(
            phase.words, AttentionWords(phase, pos, groups));
        for (auto& patch : diff)
          patch.index += std::uint32_t(txn.size() - 4);
        return diff;
      };
      if (phase.kind != Cross) {
        auto token = patches(1, 2);
        chain.token.insert(chain.token.end(), token.begin(), token.end());
      }
      {
        auto group = patches(0, 3);
        auto& dst = phase.kind == Cross ? chain.audio : chain.group;
        dst.insert(dst.end(), group.begin(), group.end());
      }
    }
    txn[2] += phase.words[2];
    txn.insert(txn.end(), phase.words.begin() + 4, phase.words.end());
    if (!verify_)
      std::vector<std::uint32_t>().swap(phase.words);
  }
  txn[3] = std::uint32_t(txn.size() * 4);
  chain.instructions = program_.AllocateInstructions(txn.size());
  chain.instructions.Assign(txn);
  chain.phases = std::move(phases);
  return chain;
}

void FusedDecoder::Run(Chain& chain, const float* input, int offset,
                       float* output) {
  std::memcpy(state_.as<float>().data() + offset, input, kDim * 4);
  state_.ToDevice(offset * 4, kDim * 4);
  if (!chain.token.empty()) {
    chain.instructions.Apply(chain.token,
                             std::uint32_t(position_ - chain.position));

    if (Groups(position_ + 1) != Groups(chain.position + 1))
      chain.instructions.Apply(
          chain.group,
          std::uint32_t(Groups(position_ + 1) - Groups(chain.position + 1)));
    chain.position = position_;
    const int audio_groups = Groups(audio_rows_);
    if (audio_groups != chain.audio_groups) {
      chain.instructions.Apply(
          chain.audio, std::uint32_t(audio_groups - chain.audio_groups));
      chain.audio_groups = audio_groups;
    }
    if (verify_) {
      std::size_t offset = 4;
      for (const auto& ph : chain.phases) {
        if (!ph.matrix) {
          auto ref = AttentionWords(
              ph, position_,
              ph.kind == Cross ? audio_groups : Groups(position_ + 1));
          if (ref.size() != ph.words.size())
            throw std::runtime_error("Attention instruction size mismatch");
          for (std::size_t i = 4; i < ref.size(); ++i)
            if (ref[i] != chain.instructions.words()[offset + i - 4])
              throw std::runtime_error(
                  "instruction mismatch phase " + std::to_string(ph.kind) +
                  " word " + std::to_string(i) + " expected " +
                  std::to_string(ref[i]) + " got " +
                  std::to_string(chain.instructions.words()[offset + i - 4]));
        }
        offset += ph.words.size() - 4;
      }
    }
  }
  const auto start = std::chrono::steady_clock::now();
  if (attention_)
    program_.Start(chain.instructions, {&state_}).Wait();
  else
    program_.Start(chain.instructions, {&state_, &weights_}).Wait();
  if (profile_)
    std::fprintf(stderr, "cohere_fused: %zu phases %.1f us\n",
                 chain.phases.size(),
                 std::chrono::duration<double, std::micro>(
                     std::chrono::steady_clock::now() - start)
                     .count());
  if (verify_) {
    state_.FromDevice(0, attention_ ? kArena * 4 : state_.size());
    for (const auto& phase : chain.phases)
      if (phase.matrix)
        Check(phase);
      else
        CheckAttention(phase);
  }
  if (output) {
    const auto bytes = chain.phases.back().matrix->outputs() * sizeof(float);
    state_.FromDevice(kOutput * 4, bytes);
    std::memcpy(output, state_.as<float>().data() + kOutput, bytes);
  }
}

void FusedDecoder::SetAudio(const float* kv, int rows) {
  if (rows < 1 || rows > kPositions)
    throw std::runtime_error("Invalid cross attention size");
  audio_rows_ = rows;
  float* state = state_.as<float>().data();
  for (int l = 0; l < Decoder::kLayers; ++l) {
    const int header = kWork + l * kLayer + 6 * kStride - 64;
    int info[] = {Cross, 1, 1, Groups(rows), rows, 0};
    std::memcpy(state + header, info, sizeof(info));
    state_.ToDevice(header * 4, 64);
    for (int h = 0; h < 8; ++h) {
      int plane = (l * 8 + h);
      float* dst = state + kAudio + plane * kPlane;
      const auto* key = kv + plane * 2 * rows * kHead;
      for (int t = 0; t < rows; ++t) {
        std::memcpy(dst + 256 * t, key + t * kHead, 512);
        std::memcpy(dst + 256 * t + kHead, key + (rows + t) * kHead, 512);
      }
      state_.ToDevice((kAudio + plane * kPlane) * 4, rows * 1024);
    }
  }
}

void FusedDecoder::Token(const float* embedding, float* logits, int position) {
  if (position < 0 || position >= kPositions)
    throw std::runtime_error("Self attention position out of range");
  position_ = position;
  auto* state = state_.as<float>().data();
  for (int i = 0; i < Decoder::kLayers; ++i) {
    float* header = state + kQkv + i * kQkvStride - kStride;
    const int info[] = {Attention, 2, 1, Groups(position + 1), position + 1, 1};
    std::memcpy(header, info, sizeof(info));
    std::memcpy(header + 64 + 256, state + kRotary + position * kHead, 512);
  }
  state_.ToDevice((kQkv - kStride) * 4, Decoder::kLayers * kQkvStride * 4);
  Run(logits ? final_ : first_, embedding, kWork, logits);
}

void FusedDecoder::Begin(const float* embedding, float* qkv) {
  Run(first_, embedding, kHidden, qkv);
}

void FusedDecoder::AfterSelf(int layer, const float* mixed, float* query) {
  Run(self_.at(layer), mixed, kMixed, query);
}

void FusedDecoder::AfterCross(int layer, const float* mixed, float* qkv,
                              float* logits) {
  const bool last = layer == Decoder::kLayers - 1;
  Run(last && logits ? final_ : cross_.at(layer), mixed, kMixed,
      last ? logits : qkv);
}

void FusedDecoder::CheckAttention(const Phase& phase) {
  if (phase.kind == Attention) {
    Phase cache = phase;
    cache.kind = Cache;
    CheckAttention(cache);
  }
  const float* state = state_.as<float>().data();
  const float* qkv = state + phase.source;
  const float* rotary = state + kRotary + position_ * kHead;
  double error = 0, power = 0;
  auto compare = [&](const float* expected, const float* actual) {
    for (int i = 0; i < kHead; ++i) {
      double diff = expected[i] - actual[i];
      error += diff * diff;
      power += double(expected[i]) * expected[i];
    }
  };
  const bool cache = phase.kind == Cache;
  const bool cross = phase.kind == Cross;
  const int last = cross ? audio_rows_ - 1 : position_;
  for (int h = 0; h < (cache ? 4 : 8); ++h) {
    const float* history =
        state + phase.aux + (cache || cross ? h : h / 2) * kPlane;
    float head[kHead];
    host::RmsNormRows(qkv + (cache ? 1024 : 0) + h * kHead, head, 1, kHead,
                      cross ? qkv - kStride : qkv - 1024 + (cache ? kHead : 0),
                      2.44140625e-10f);
    if (!cross)
      host::RopeNeoxRow(head, 1, kHead, kHead, rotary, rotary + 64);
    if (cache) {
      compare(head, history + position_ * 256);
      compare(qkv + 1536 + h * kHead, history + position_ * 256 + kHead);
    } else {
      float scores[kPositions], out[kHead]{};
      for (int t = 0; t <= last; ++t)
        scores[t] =
            host::Dot(head, history + t * 256, kHead) / std::sqrt(float(kHead));
      const float top = *std::max_element(scores, scores + last + 1);
      float total = 0;
      for (int t = 0; t <= last; ++t)
        total += (scores[t] = std::exp(scores[t] - top));
      for (int t = 0; t <= last; ++t)
        host::Axpy(scores[t] / total, history + t * 256 + kHead, out, kHead);
      compare(out, state + phase.target + h * kHead);
    }
  }
  double relative = std::sqrt(error / (power + 1e-20));
  std::fprintf(stderr, "self_check: phase %d position %d relative %.7g\n",
               int(phase.kind), position_, relative);
  if (!std::isfinite(relative) || relative > 0.001)
    throw std::runtime_error("Self attention reference mismatch");
}

void FusedDecoder::Check(const Phase& phase) {
  const auto& matrix = *phase.matrix;
  const float* state = state_.as<float>().data();
  const float* x = state + phase.source;
  const float* aux = state + phase.aux;
  float normed[kDim];
  if (phase.kind == Normalize || phase.kind == GateUp) {
    host::RmsNormRows(x, normed, 1, kDim, aux, 2.44140625e-10f);
    x = normed;
  }
  Int8Matrix::Vector quantized;
  Int8Matrix::Quantize(x, matrix.inputs(), &quantized);
  int n = matrix.outputs();
  std::vector<float> expected(n);
  matrix.Multiply(quantized, expected.data(), 0, n);
  if (phase.kind == GateUp) {
    n /= 2;
    std::vector<float> gated(n);
    host::GatedRows(expected.data(), 0, expected.data() + n, 0, gated.data(), 0,
                    1, n, host::Activation::kSilu);
    expected.swap(gated);
  }
  double err = 0, power = 0;
  for (int i = 0; i < n; ++i) {
    float value = expected[i];
    if (phase.kind == Residual || phase.kind == Down)
      value += aux[i];
    const double delta = value - state[phase.target + i];
    err += delta * delta;
    power += double(value) * value;
  }
  const double relative = std::sqrt(err / (power + 1e-20));
  std::fprintf(stderr, "cohere_check: phase %d relative %.7g\n",
               int(phase.kind), relative);
  if (!std::isfinite(relative) || relative > 0.02)
    throw std::runtime_error("Fused Cohere phase failed CPU reference check");
}

}  // namespace cohere_transcribe
