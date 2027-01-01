// One core consumes one 4096-byte weight payload per iteration. A record
// covers 64 successive blocks, potentially crossing an output row.
#include <aie_api/aie.hpp>
#include <stdint.h>

static int start;
static float sum;

extern "C" void save_activation(const int8_t* src, int8_t* dst) {
  start = 0;
  sum = 0;
  for (int i = 0; i < 4352; i += 64)
    aie::store_v(dst + i, aie::load_v<64>(src + i));
}

extern "C" void project(const int8_t* activation, const int8_t* weights,
                        float* output, const int32_t* config) {
  const int width = config[1];
  // 1024 and 3072 both divide three records. Keep the input position
  // across records for the down projection.
  auto* xs = reinterpret_cast<const float*>(activation + 4096);
  auto* ws = reinterpret_cast<const float*>(weights + 4096);
  int index = start;
  int row = 0;
  for (int i = 0; i < 4; ++i) output[i] = 0;
  for (int group = 0; group < 4; ++group) {
    alignas(64) int32_t dots[16];
    for (int b = 0; b < 16; ++b) {
      auto x = aie::load_v<64>(activation + index + b * 64);
      auto w = aie::load_v<64>(weights + group * 1024 + b * 64);
      dots[b] = aie::reduce_add(aie::mul(x, w).to_vector<int32>());
    }
    auto scales = aie::mul(aie::load_v<16>(ws + group * 16),
                           aie::load_v<16>(xs + index / 64)).to_vector<float>();
    auto values = aie::to_float(aie::load_v<16>(dots));
    sum += aie::reduce_add(aie::mul(values, scales).to_vector<float>());
    index += 1024;
    if (index == width) {
      output[row++] = sum;
      sum = 0;
      index = 0;
    }
  }
  start = index;
}
