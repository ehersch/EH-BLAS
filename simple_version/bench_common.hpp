// Shared pieces for the matmul benchmarks: runtime-sized matrix types, a
// deterministic fill, a checksum (to prove every variant computes the same
// product) and a best-of timer. Output is one CSV line per measurement:
//   variant,size,seed,ms,checksum,threads
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Vector-of-vectors layout: every row is its own heap allocation.
struct NormalMatrix {
  size_t n, m;
  std::vector<std::vector<int>> d;
  NormalMatrix(size_t n, size_t m) : n(n), m(m), d(n, std::vector<int>(m)) {}
  int &operator()(size_t i, size_t j) { return d[i][j]; }
  const int &operator()(size_t i, size_t j) const { return d[i][j]; }
};

// One contiguous row-major block.
struct FlatMatrix {
  size_t n, m;
  std::vector<int> d;
  FlatMatrix(size_t n, size_t m) : n(n), m(m), d(n * m) {}
  int &operator()(size_t i, size_t j) { return d[i * m + j]; }
  const int &operator()(size_t i, size_t j) const { return d[i * m + j]; }
};

// Values in [0, 9], fully determined by (seed, i, j) so every layout holds
// identical data.
inline int cell_value(uint64_t seed, size_t i, size_t j) {
  uint64_t x = seed * 0x9E3779B97F4A7C15ull + i * 0xBF58476D1CE4E5B9ull +
               j * 0x94D049BB133111EBull;
  x ^= x >> 31;
  x *= 0xD6E8FEB86659FD93ull;
  x ^= x >> 29;
  return (int)(x % 10);
}

template <class Mat> void fill_random(Mat &A, uint64_t seed) {
  for (size_t i = 0; i < A.n; i++)
    for (size_t j = 0; j < A.m; j++)
      A(i, j) = cell_value(seed, i, j);
}

template <class Mat> uint64_t checksum(const Mat &A) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < A.n; i++)
    for (size_t j = 0; j < A.m; j++)
      h = (h ^ (uint64_t)(uint32_t)A(i, j)) * 1099511628211ull;
  return h;
}

// Best wall time (ms) of run(). Repeats until ~100 ms has been spent so tiny
// matrices are not dominated by timer resolution; a slow run executes once.
template <class F> double best_ms(F &&run) {
  double best = 1e300, total = 0;
  int runs = 0;
  while (runs < 1 || (total < 100.0 && runs < 500)) {
    auto t0 = std::chrono::steady_clock::now();
    run();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (ms < best)
      best = ms;
    total += ms;
    runs++;
  }
  return best;
}

// True if no filter was given, or `name` equals one of the filters.
inline bool wanted(const char *name, int argc, char **argv, int first) {
  if (argc <= first)
    return true;
  for (int a = first; a < argc; a++)
    if (std::strcmp(name, argv[a]) == 0)
      return true;
  return false;
}

inline void report(const char *variant, size_t size, uint64_t seed, double ms,
                   uint64_t sum, int threads) {
  std::printf("%s,%zu,%llu,%.6f,%llu,%d\n", variant, size,
              (unsigned long long)seed, ms, (unsigned long long)sum, threads);
  std::fflush(stdout);
}
