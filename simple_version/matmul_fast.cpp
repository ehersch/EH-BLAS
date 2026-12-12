// Fast i-k-j matmul variants on one contiguous row-major block, with
// vectorization and OpenMP:
//   ikj_vec          compiler auto-vectorization only (serial)
//   ikj_simd         + `#pragma omp simd` on the inner loop (serial)
//   ikj_omp          + `#pragma omp parallel for` over rows of C
//   ikj_omp_blocked  + tiling so a tile of B stays in each core's L1
//   ijkt_vec / ijkt_omp  i-j-k on a transposed B (dot product of two rows), serial / threaded
// usage: matmul_fast SIZE SEED [variant ...]
//
// Why i-k-j vectorizes well: for fixed (i, k) the inner loop is
//   c[j] += a * b[j]
// Both c and b are unit-stride, `a` is loop-invariant, and different j never
// touch the same c[j], so the compiler can do it with SIMD multiply-adds.
#include "bench_common.hpp"

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
static int num_threads() { return omp_get_max_threads(); }
#else
static int num_threads() { return 1; }
#endif

// Tile sizes: a KB x JB tile of B is 64 * 256 * 4 B = 64 KB, half of one
// Apple M-series performance core's 128 KB L1 data cache.
constexpr size_t KB = 64;
constexpr size_t JB = 256;
constexpr size_t IB = 64;

using Ptr = int *__restrict;
using CPtr = const int *__restrict;

static void ikj_vec(CPtr A, CPtr B, Ptr C, size_t n) {
  for (size_t i = 0; i < n; i++) {
    int *__restrict c = C + i * n;
    std::fill(c, c + n, 0);
    for (size_t k = 0; k < n; k++) {
      const int a = A[i * n + k];
      const int *__restrict b = B + k * n;
      for (size_t j = 0; j < n; j++)
        c[j] += a * b[j];
    }
  }
}

static void ikj_simd(CPtr A, CPtr B, Ptr C, size_t n) {
  for (size_t i = 0; i < n; i++) {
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

static void ikj_omp(CPtr A, CPtr B, Ptr C, size_t n) {
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; i++) {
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

// Same arithmetic, reordered into tiles: for each block of IB rows of C, walk
// the (k, j) tiles of B and finish every row of the block against one tile
// before moving on, so that tile is read from L1 IB times instead of from
// L2/memory.
static void ikj_omp_blocked(CPtr A, CPtr B, Ptr C, size_t n) {
#pragma omp parallel for schedule(static)
  for (size_t ib = 0; ib < n; ib += IB) {
    const size_t iend = std::min(ib + IB, n);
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


// i-j-k on a transposed B: BT[j][k] = B[k][j], then C[i][j] = dot(A row i, BT row j). Both rows are
// read sequentially. The transpose (blocked) is included in the timing.
static std::vector<int> g_bt;

static void transpose_blocked(CPtr B, int *bt, size_t n, bool parallel) {
  constexpr size_t T = 32;
  const long nb = (long)((n + T - 1) / T);
#pragma omp parallel for schedule(static) if (parallel)
  for (long kbi = 0; kbi < nb; kbi++) {
    const size_t kb = (size_t)kbi * T;
    for (size_t jb = 0; jb < n; jb += T)
      for (size_t k = kb; k < std::min(kb + T, n); k++)
        for (size_t j = jb; j < std::min(jb + T, n); j++)
          bt[j * n + k] = B[k * n + j];
  }
}

static void ijkt_vec(CPtr A, CPtr B, Ptr C, size_t n) {
  transpose_blocked(B, g_bt.data(), n, false);
  const int *__restrict bt = g_bt.data();
  for (size_t i = 0; i < n; i++) {
    const int *__restrict a = A + i * n;
    for (size_t j = 0; j < n; j++) {
      const int *__restrict b = bt + j * n;
      int sum = 0;
      for (size_t k = 0; k < n; k++)
        sum += a[k] * b[k];
      C[i * n + j] = sum;
    }
  }
}

static void ijkt_omp(CPtr A, CPtr B, Ptr C, size_t n) {
  transpose_blocked(B, g_bt.data(), n, true);
  const int *__restrict bt = g_bt.data();
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; i++) {
    const int *__restrict a = A + i * n;
    for (size_t j = 0; j < n; j++) {
      const int *__restrict b = bt + j * n;
      int sum = 0;
#pragma omp simd reduction(+ : sum)
      for (size_t k = 0; k < n; k++)
        sum += a[k] * b[k];
      C[i * n + j] = sum;
    }
  }
}

template <class K>
static void run_variant(const char *name, K kernel, size_t n, uint64_t seed,
                        int threads, int argc, char **argv) {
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
    std::fprintf(stderr, "usage: %s SIZE SEED [variant ...]\n", argv[0]);
    return 1;
  }
  size_t n = std::strtoull(argv[1], nullptr, 10);
  uint64_t seed = std::strtoull(argv[2], nullptr, 10);

  run_variant("ikj_vec", ikj_vec, n, seed, 1, argc, argv);
  run_variant("ikj_simd", ikj_simd, n, seed, 1, argc, argv);
  run_variant("ikj_omp", ikj_omp, n, seed, num_threads(), argc, argv);
  g_bt.assign(n * n, 0);
  run_variant("ijkt_vec", ijkt_vec, n, seed, 1, argc, argv);
  run_variant("ijkt_omp", ijkt_omp, n, seed, num_threads(), argc, argv);
  run_variant("ikj_omp_blocked", ikj_omp_blocked, n, seed, num_threads(), argc,
              argv);
}
