/*************************************************************************
 * See LICENSE.txt for license information
 ************************************************************************/
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace pressure {
struct Config {
  // 0 is idle, 1..100 select a tensor level, 101 is the legacy workload.
  static constexpr unsigned cublas = 101;
  unsigned level = 100;
  unsigned warmupMs = 2000;
  bool contention = false;

  // Spatial scales concurrent blocks. Contention keeps multiple waves ready
  // and scales arithmetic per block. A batch is one timed graph replay.
  int threads() const { return contention ? 1024 : 256; }
  int steps() const { return contention ? 8 + level : 256; }
  int kernels() const { return contention ? 1 : 8; }
  double batchFlops(int grid) const {
    return double(grid) * kernels() * (threads() / 32) * steps() * 4 * 2 * 16 * 16 * 16;
  }

  long long key() const { return (static_cast<long long>(warmupMs) << 8) | (contention ? 128 : 0) | level; }
  int blocks(int sms) const {
    if (!level || level == cublas) return 0;
    if (contention) return 8 * sms;
    int count = (sms * level + 50) / 100;
    return count ? count : 1;
  }
};

inline bool decimal(const char* text, unsigned limit, unsigned& result) {
  if (!*text || text[std::strspn(text, "0123456789")]) return false;
  unsigned long value = std::strtoul(text, nullptr, 10);
  if (value > limit) return false;
  result = static_cast<unsigned>(value);
  return true;
}

inline bool readConfig(Config& config) {
  const char* mode = std::getenv("NCCL_TESTS_CONGESTION");
  if (mode) {
    if (!std::strcmp(mode, "none")) config.level = 0;
    else if (!std::strcmp(mode, "high") || !std::strcmp(mode, "cublas")) config.level = Config::cublas;
    else if (!decimal(mode, 100, config.level)) {
      std::fprintf(stderr, "NCCL_TESTS_CONGESTION must be an integer in [0,100], none, cublas or high\n");
      return false;
    }
  }
  const char* shape = std::getenv("NCCL_TESTS_CONGESTION_MODE");
  if (shape && !std::strcmp(shape, "contention")) config.contention = true;
  else if (shape && std::strcmp(shape, "spatial")) {
    std::fprintf(stderr, "NCCL_TESTS_CONGESTION_MODE must be spatial or contention\n");
    return false;
  }
  const char* ms = std::getenv("NCCL_TESTS_CONGESTION_WARMUP_MS");
  if (ms && !decimal(ms, 600000, config.warmupMs)) {
    std::fprintf(stderr, "NCCL_TESTS_CONGESTION_WARMUP_MS must be an integer in [0,600000]\n");
    return false;
  }
  return true;
}
} // namespace pressure
