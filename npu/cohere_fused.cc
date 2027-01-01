// One tile emits 32 consecutive rows. For SwiGLU the weights are ordered
// as 32 gate rows followed by the corresponding 32 up rows.
#include <stdint.h>

#include <aie_api/aie.hpp>

namespace {
enum Phase { Normalize, Residual, GateUp, Down, Cache, Attention, Cross };
using V = aie::vector<float, 16>;
alignas(64) float aux[1024], scales[48], rows[64], normalized[1024];
alignas(64) int8_t codes[3072 + 64];
#ifdef COHERE_SELF
alignas(64) int8_t vectors[6144];
#endif
int kind, core, chunk, record, position, row;
float sum;

V scalar(float x) {
  return aie::broadcast<float, 16>(x);
}
V product(V x, V y) {
  return aie::mul(x, y).to_vector<float>();
}

V negative_exp(V x) {
  // Evaluate exp(-abs(x)) on a reduced interval in FP32. Repeated
  // squaring keeps the exponent nonpositive even for large gate values.
  V t = product(aie::min(x, scalar(32)), scalar(-1.f / 64));
  V e = scalar(1.f / 720);
  for (float coefficient : {1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f})
    e = aie::add(product(t, e), scalar(coefficient));
  for (int j = 0; j < 6; ++j)
    e = product(e, e);
  return e;
}

void rms_norm(const float* x) {
  auto squares = aie::zeros<accfloat, 16>();
  for (int i = 0; i < 1024; i += 16) {
    V v = aie::load_v<16>(x + i);
    squares = aie::mac(squares, v, v);
  }
  V mean = product(scalar(aie::reduce_add(squares.to_vector<float>())),
                   scalar(1.f / 1024));
  V factor = aie::invsqrt(aie::add(mean, scalar(2.44140625e-10f)));
  for (int i = 0; i < 1024; i += 16) {
    V v = product(aie::load_v<16>(x + i), factor);
    aie::store_v(normalized + i, product(v, aie::load_v<16>(aux + i)));
  }
}
#ifdef COHERE_SELF
// One column computes one query head. Its four workers own 32 output
// channels each. Cache writes instead assign a column to a K or V vector.
alignas(64) float head[128], value[128], query[128], mixed[32];
int length;
V maximum, denominator;

void rotate(float* data, const float* norm, const float* rope) {
  auto squares = aie::zeros<accfloat, 16>();
  for (int i = 0; i < 128; i += 16) {
    V v = aie::load_v<16>(data + i);
    squares = aie::mac(squares, v, v);
  }
  V mean = product(scalar(aie::reduce_add(squares.to_vector<float>())),
                   scalar(1.f / 128));
  V factor = aie::invsqrt(aie::add(mean, scalar(2.44140625e-10f)));
  for (int i = 0; i < 64; i += 16) {
    V a = product(product(aie::load_v<16>(data + i), factor),
                  aie::load_v<16>(norm + i));
    V b = product(product(aie::load_v<16>(data + 64 + i), factor),
                  aie::load_v<16>(norm + 64 + i));
    if (kind == Cross) {
      aie::store_v(data + i, a);
      aie::store_v(data + 64 + i, b);
      continue;
    }
    V c = aie::load_v<16>(rope + i), s = aie::load_v<16>(rope + 64 + i);
    aie::store_v(data + i, aie::sub(product(a, c), product(b, s)));
    aie::store_v(data + 64 + i, aie::add(product(b, c), product(a, s)));
  }
}

void attention_input(const float* x) {
  const int col = core / 4;
  if (kind == Attention)
    x += 64;
  if (chunk == 0) {
    for (int i = 0; i < 128; i += 16)
      aie::store_v(query + i, aie::load_v<16>(x + col * 128 + i));
    if (kind == Cross)
      rotate(query, aux, nullptr);
  } else {
    // Two adjacent query heads share the current key and value.
    for (int i = 0; i < 128; i += 16) {
      aie::store_v(head + i, aie::load_v<16>(x + (col / 2) * 128 + i));
      aie::store_v(value + i, aie::load_v<16>(x + 512 + (col / 2) * 128 + i));
    }
    rotate(query, aux, aux + 256);
    rotate(head, aux + 128, aux + 256);
  }
  ++chunk;
}

// Online stable softmax over four [K,V] pairs at a time. Never include
// padding or stale positions left by an earlier utterance.
void fold(const float* kv) {
  alignas(64) float scores[16], probabilities[16];
  aie::store_v(scores, scalar(-1e30f));
  const int remaining = length - record++ * 4;
  int valid = remaining;
  if (valid <= 0)
    return;
  if (valid > 4)
    valid = 4;
  // The last position is still in registers. Its DMA write follows this fold.
  const int current = kind == Attention ? remaining - 1 : -1;
  for (int t = 0; t < valid; ++t) {
    const float* k = t == current ? head : kv + 256 * t;
    auto acc = aie::zeros<accfloat, 16>();
    for (int i = 0; i < 128; i += 16)
      acc = aie::mac(acc, aie::load_v<16>(query + i), aie::load_v<16>(k + i));
    scores[t] = aie::reduce_add(acc.to_vector<float>());
  }
  V logits = product(aie::load_v<16>(scores), scalar(0.08838834764831845f));
  V next = aie::max(maximum, scalar(aie::reduce_max(logits)));
  V rescale = negative_exp(aie::sub(next, maximum));
  V p = negative_exp(aie::sub(next, logits));
  p = aie::select(p, scalar(0), aie::lt(logits, scalar(-1e25f)));
  aie::store_v(probabilities, p);
  denominator =
      aie::add(product(denominator, rescale), scalar(aie::reduce_add(p)));
  maximum = next;
  for (int i = 0; i < 32; i += 16) {
    auto total = aie::mul(aie::load_v<16>(mixed + i), rescale);
    for (int t = 0; t < valid; ++t)
      total =
          aie::mac(total,
                   aie::load_v<16>((t == current ? value : kv + t * 256 + 128) +
                                   (core % 4) * 32 + i),
                   scalar(probabilities[t]));
    aie::store_v(mixed + i, total.to_vector<float>());
  }
}
#endif
}  // namespace

extern "C" void begin_phase(const float* extra, int32_t* params, int id) {
#ifdef COHERE_SELF
  // Leading words describe the operation, input chunks, output tiles,
  // records per tile, valid positions and optional second (KV) output.
  for (int i = 0; i < 6; ++i)
    params[i] = reinterpret_cast<const int32_t*>(extra)[i];
  extra += 64;
#endif
  kind = params[0];
  core = id;
#ifdef COHERE_SELF
  if (kind == Cross || kind == Attention) {
    maximum = scalar(-1e30f);
    denominator = scalar(0);
    for (int i = 0; i < 32; i += 16)
      aie::store_v(mixed + i, scalar(0));
  }
  length = params[4];
#endif
  chunk = record = position = row = 0;
  sum = 0;
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  for (int i = 0; i < 1024; i += 16)
    aie::store_v(aux + i, aie::load_v<16>(extra + i));
}

extern "C" void prepare(const float* x) {
#ifdef COHERE_SELF
  if (kind == Down)
    x += 64;
  if (kind >= Cache) {
    attention_input(x);
    return;
  }
#endif
  if (kind == Normalize || kind == GateUp) {
    rms_norm(x);
    x = normalized;
  }
  alignas(64) float maxima[16], inverse[16];
  for (int b = 0; b < 16; ++b) {
    V peak = scalar(0);
    for (int i = 0; i < 64; i += 16)
      peak = aie::max(peak, aie::abs(aie::load_v<16>(x + 64 * b + i)));
    maxima[b] = aie::reduce_max(peak);
  }
  V scale = product(aie::load_v<16>(maxima), scalar(1.f / 127));
  aie::store_v(scales + 16 * chunk, scale);
  auto zero = aie::le(scale, scalar(0));
  aie::store_v(inverse, aie::inv(aie::select(scale, scalar(1), zero)));
  for (int b = 0; b < 16; ++b) {
    V factor = scalar(inverse[b]);
    for (int i = 0; i < 64; i += 16) {
      int at = 64 * b + i;
      V v = product(aie::load_v<16>(x + at), factor);
      aie::store_v(codes + 1024 * chunk + at, aie::to_fixed<int8>(v, 0));
    }
  }
#ifdef COHERE_SELF
  for (int i = 0; i < 1024; i += 16) {
    auto x = aie::load_v<16>(codes + 1024 * chunk + i);
    aie::store_v(vectors + 2048 * chunk + i * 2, x);
    aie::store_v(vectors + 2048 * chunk + i * 2 + 16,
                 aie::shuffle_down_rotate(x, 8));
  }
#endif
  ++chunk;
}

extern "C" void project(const int8_t* weights) {
#ifdef COHERE_SELF
  if (kind == Attention || kind == Cross) {
    fold(reinterpret_cast<const float*>(weights));
    return;
  }
#endif
  if ((record++ & 1) != (core & 1))
    return;
  const auto* ws = reinterpret_cast<const float*>(weights + 4096);
#ifdef COHERE_SELF
  // Each record holds four input blocks for 16 output rows. Compute
  // eight dot products together on the native matrix unit.
  static aie::accum<accfloat, 16> partial;
  auto acc = position ? partial : aie::zeros<accfloat, 16>();
  for (int b = 0; b < 4; ++b) {
    const auto* x = vectors + (position + b) * 128;
    const auto* w = weights + b * 1024;
    aie::mmul<2, 8, 8, int8, int8> lo, hi;
    auto first = aie::load_v<16>(x);
    lo.mul(first, aie::load_v<64>(w));
    hi.mul(first, aie::load_v<64>(w + 512));
#pragma clang loop unroll(full)
    for (int i = 1; i < 8; ++i) {
      auto a = aie::load_v<16>(x + 16 * i);
      lo.mac(a, aie::load_v<64>(w + i * 64));
      hi.mac(a, aie::load_v<64>(w + 512 + i * 64));
    }
    auto dots = aie::concat(lo.to_vector<int32>().extract<8>(0),
                            hi.to_vector<int32>().extract<8>(0));
    V factor =
        product(aie::load_v<16>(ws + 16 * b), scalar(scales[position + b]));
    acc = aie::mac(acc, aie::to_float(dots), factor);
  }
  position += 4;
  if (position == chunk * 16) {
    aie::store_v(rows + row, acc.to_vector<float>());
    row += 16;
    position = 0;
  } else {
    partial = acc;
  }
#else
  for (int g = 0; g < 4; ++g) {
    alignas(64) int32_t dots[16];
    for (int b = 0; b < 16; ++b) {
      auto x = aie::load_v<64>(codes + position * 1024 + b * 64);
      auto w = aie::load_v<64>(weights + g * 1024 + b * 64);
      dots[b] = aie::reduce_add(aie::mul(x, w).to_vector<int32>());
    }
    V factor = product(aie::load_v<16>(ws + 16 * g),
                       aie::load_v<16>(scales + position * 16));
    sum +=
        aie::reduce_add(product(aie::to_float(aie::load_v<16>(dots)), factor));
    if (++position == chunk) {
      rows[row++] = sum;
      position = 0;
      sum = 0;
    }
  }
#endif
}

extern "C" void finish_tile(float* out) {
  for (int i = 0; i < 32; i += 16) {
#ifdef COHERE_SELF
    if (kind >= Cache) {
      V result =
          kind == Attention && row
              ? aie::load_v<16>(((core / 4) % 2 ? value : head) +
                                (core % 4) * 32 + i)
              : product(aie::load_v<16>(mixed + i), aie::inv(denominator));
      aie::store_v(out + i, result);
      continue;
    }
#endif
    V v = aie::load_v<16>(rows + i);
    if (kind == GateUp) {
      V e = negative_exp(aie::abs(v));
      V reciprocal = aie::inv(aie::add(scalar(1), e));
      V sigmoid = aie::select(reciprocal, product(e, reciprocal),
                              aie::lt(v, scalar(0)));
      v = product(product(v, sigmoid), aie::load_v<16>(rows + 32 + i));
    } else if (kind == Residual || kind == Down) {
      v = aie::add(v, aie::load_v<16>(aux + core * 32 + i));
    }
    aie::store_v(out + i, v);
  }
  row = kind == Attention ? 1 : 0;
}
