/*************************************************************************
 * See LICENSE.txt for license information
 ************************************************************************/
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace pressure {
struct Config {
  // 0 is idle, 1..100 select a spatial fraction, 101 is the legacy workload.
  static constexpr unsigned cublas = 101;
  unsigned level = 100;
  unsigned warmupMs = 2000;

  long long key() const { return (static_cast<long long>(warmupMs) << 8) | level; }
  int blocks(int sms) const {
    if (!level || level == cublas) return 0;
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
  const char* ms = std::getenv("NCCL_TESTS_CONGESTION_WARMUP_MS");
  if (ms && !decimal(ms, 600000, config.warmupMs)) {
    std::fprintf(stderr, "NCCL_TESTS_CONGESTION_WARMUP_MS must be an integer in [0,600000]\n");
    return false;
  }
  return true;
}
} // namespace pressure
