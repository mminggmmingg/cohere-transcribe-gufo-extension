#include "cpu.hpp"

#ifdef _WIN32
#include <intrin.h>
#include <windows.h>
#endif

namespace cohere_transcribe {

bool HasSimd() {
#ifdef _WIN32
  int regs[4];
  __cpuid(regs, 0);
  if (regs[0] < 7)
    return false;
  __cpuid(regs, 1);
  constexpr unsigned kAvx = (1u << 12) | (1u << 27) | (1u << 28);
  // XMM, YMM, opmask and the two ZMM state components must be saved by Windows.
  constexpr unsigned kXState = 0xe6;
  if ((regs[2] & kAvx) != kAvx ||
      (GetEnabledXStateFeatures() & kXState) != kXState)
    return false;
  __cpuidex(regs, 7, 0);
  constexpr unsigned kAvx512 =
      (1u << 5) | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
  if (regs[0] < 1 || (regs[1] & kAvx512) != kAvx512 ||
      (regs[2] & (1u << 11)) == 0)
    return false;
  __cpuidex(regs, 7, 1);
  return (regs[0] & (1u << 5)) != 0;
#else
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
         __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512vnni") &&
         __builtin_cpu_supports("avx512bf16");
#endif
}

}  // namespace cohere_transcribe
