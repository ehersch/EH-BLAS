// i-k-j matmul parallelized by hand with std::thread (no OpenMP runtime):
//   ikj_threads          T threads, each gets one contiguous slice of rows (static split)
//   ikj_threads_blocked  same split, tiled kernel (tile of B stays in L1)
//   ikj_threads_dynamic  T threads pull 32-row blocks from a shared atomic counter, tiled kernel
//   ikj_thread_per_row   one thread per row of C (n <= 2048 only): shows thread-creation cost
// usage: [NUM_THREADS=8] matmul_threads SIZE SEED [variant ...]
//
// Threads are created and joined inside every multiply, and that cost is part of the timing.
#include "bench_common.hpp"

#include <algorithm>
#include <atomic>
#include <thread>

constexpr size_t KB = 64;
constexpr size_t JB = 256;
constexpr size_t IB = 64;
constexpr size_t DYN_BLOCK = 32;
constexpr size_t PER_ROW_MAX_N = 2048;

using Ptr = int *__restrict;
using CPtr = const int *__restrict;

// Rows [i0, i1) of C = A * B, plain i-k-j.
static void rows_simple(CPtr A, CPtr B, Ptr C, size_t n, size_t i0, size_t i1) {
  for (size_t i = i0; i < i1; i++) {
    int *__restrict c = C + i * n;
    std::fill(c, c + n, 0);
    for (size_t k = 0; k < n; k++) {
      const int a = A[i * n + k];
      const int *__restrict b = B + k * n;
#pragma omp simd
      for (size_t j = 0; j < n; j++)
        c[j] += a * b[j];
    }
  }
}

// Rows [i0, i1) of C, tiled: a KB x JB tile of B is reused for every row of the block.
static void rows_blocked(CPtr A, CPtr B, Ptr C, size_t n, size_t i0, size_t i1) {
  for (size_t ib = i0; ib < i1; ib += IB) {
    const size_t iend = std::min(ib + IB, i1);
    for (size_t i = ib; i < iend; i++)
      std::fill(C + i * n, C + (i + 1) * n, 0);
    for (size_t kb = 0; kb < n; kb += KB) {
      const size_t kend = std::min(kb + KB, n);
      for (size_t jb = 0; jb < n; jb += JB) {
        const size_t jend = std::min(jb + JB, n);
        for (size_t i = ib; i < iend; i++) {
          int *__restrict c = C + i * n;
          for (size_t k = kb; k < kend; k++) {
            const int a = A[i * n + k];
            const int *__restrict b = B + k * n;
#pragma omp simd
            for (size_t j = jb; j < jend; j++)
              c[j] += a * b[j];
          }
        }
      }
    }
  }
}

static int g_threads = 8;

// Split rows into g_threads contiguous slices, one std::thread each.
template <class RowKernel>
static void static_split(CPtr A, CPtr B, Ptr C, size_t n, RowKernel kernel) {
  const size_t T = (size_t)g_threads;
  const size_t chunk = (n + T - 1) / T;
  std::vector<std::thread> pool;
  for (size_t t = 1; t < T; t++) {
    const size_t i0 = std::min(n, t * chunk), i1 = std::min(n, (t + 1) * chunk);
    if (i0 < i1)
      pool.emplace_back(kernel, A, B, C, n, i0, i1);
  }
  kernel(A, B, C, n, 0, std::min(n, chunk)); // the calling thread does slice 0
  for (auto &th : pool)
    th.join();
}

static void ikj_threads(CPtr A, CPtr B, Ptr C, size_t n) {
  static_split(A, B, C, n, rows_simple);
}

static void ikj_threads_blocked(CPtr A, CPtr B, Ptr C, size_t n) {
  static_split(A, B, C, n, rows_blocked);
}

// Work queue: whichever thread finishes first takes the next block of rows, so fast
// (performance) cores do more rows than slow (efficiency) cores.
static void ikj_threads_dynamic(CPtr A, CPtr B, Ptr C, size_t n) {
  std::atomic<size_t> next{0};
  auto worker = [&] {
    for (;;) {
      const size_t i0 = next.fetch_add(DYN_BLOCK);
      if (i0 >= n)
        return;
      rows_blocked(A, B, C, n, i0, std::min(i0 + DYN_BLOCK, n));
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < g_threads; t++)
    pool.emplace_back(worker);
  worker();
  for (auto &th : pool)
    th.join();
}

// One thread per row. All n threads are alive at once, so this is mostly a measurement of
// what creating thousands of threads costs, not a practical kernel.
static void ikj_thread_per_row(CPtr A, CPtr B, Ptr C, size_t n) {
  std::vector<std::thread> pool;
  pool.reserve(n);
  for (size_t i = 0; i < n; i++)
    pool.emplace_back(rows_simple, A, B, C, n, i, i + 1);
  for (auto &th : pool)
    th.join();
}

template <class K>
static void run_variant(const char *name, K kernel, size_t n, uint64_t seed, int threads,
                        int argc, char **argv) {
  if (!wanted(name, argc, argv, 3))
    return;
  FlatMatrix A(n, n), B(n, n), C(n, n);
  fill_random(A, seed);
  fill_random(B, seed + 1000003);
  double ms = best_ms([&] { kernel(A.d.data(), B.d.data(), C.d.data(), n); });
  report(name, n, seed, ms, checksum(C), threads);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: [NUM_THREADS=k] %s SIZE SEED [variant ...]\n", argv[0]);
    return 1;
  }
  size_t n = std::strtoull(argv[1], nullptr, 10);
  uint64_t seed = std::strtoull(argv[2], nullptr, 10);
  g_threads = std::max(1u, std::thread::hardware_concurrency());
  if (const char *e = std::getenv("NUM_THREADS"))
    g_threads = std::max(1, std::atoi(e));

  run_variant("ikj_threads", ikj_threads, n, seed, g_threads, argc, argv);
  run_variant("ikj_threads_blocked", ikj_threads_blocked, n, seed, g_threads, argc, argv);
  run_variant("ikj_threads_dynamic", ikj_threads_dynamic, n, seed, g_threads, argc, argv);
  if (n <= PER_ROW_MAX_N)
    run_variant("ikj_thread_per_row", ikj_thread_per_row, n, seed, (int)n, argc, argv);
}
