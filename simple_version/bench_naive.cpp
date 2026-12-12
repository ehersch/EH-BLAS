// Naive (no-vectorization) matmul variants at a runtime size:
//   ijk_normal, ijk_flat, ikj_normal, ikj_flat, ijkt_flat (i-j-k on a transposed B)
// usage: bench_naive SIZE SEED [variant ...]
// Build with auto-vectorization off (see Makefile) so this measures memory
// access order only.
#include "bench_common.hpp"

#include <algorithm>

// C = A * B, i-j-k order, accumulating in a local variable.
template <class Mat> void matmul_ijk(const Mat &A, const Mat &B, Mat &C) {
  const size_t n = A.n;
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      int cur = 0;
      for (size_t x = 0; x < n; x++)
        cur += A(i, x) * B(x, j); // B walks down a column: stride of n ints
      C(i, j) = cur;
    }
  }
}

// C = A * B, i-k-j order: the inner loop walks rows of B and C.
template <class Mat> void matmul_ikj(const Mat &A, const Mat &B, Mat &C) {
  const size_t n = A.n;
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < n; j++)
      C(i, j) = 0;
  for (size_t i = 0; i < n; i++) {
    for (size_t x = 0; x < n; x++) {
      const int a = A(i, x);
      for (size_t j = 0; j < n; j++)
        C(i, j) += a * B(x, j);
    }
  }
}


// i-j-k with B transposed first (BT[j][k] = B[k][j]), so the dot product reads both A's row and
// BT's row sequentially. The transpose (blocked, 32 x 32) is part of the timing.
static void matmul_ijk_transposed(const FlatMatrix &A, const FlatMatrix &B, FlatMatrix &C) {
  const size_t n = A.n;
  static std::vector<int> bt;
  if (bt.size() != n * n)
    bt.assign(n * n, 0);
  constexpr size_t T = 32;
  for (size_t kb = 0; kb < n; kb += T)
    for (size_t jb = 0; jb < n; jb += T)
      for (size_t k = kb; k < std::min(kb + T, n); k++)
        for (size_t j = jb; j < std::min(jb + T, n); j++)
          bt[j * n + k] = B(k, j);
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      int cur = 0;
      for (size_t x = 0; x < n; x++)
        cur += A(i, x) * bt[j * n + x]; // both operands walk along rows
      C(i, j) = cur;
    }
  }
}

template <class Mat, class K>
void run_variant(const char *name, K kernel, size_t n, uint64_t seed, int argc,
                 char **argv) {
  if (!wanted(name, argc, argv, 3))
    return;
  Mat A(n, n), B(n, n), C(n, n);
  fill_random(A, seed);
  fill_random(B, seed + 1000003);
  double ms = best_ms([&] { kernel(A, B, C); });
  report(name, n, seed, ms, checksum(C), 1);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s SIZE SEED [variant ...]\n", argv[0]);
    return 1;
  }
  size_t n = std::strtoull(argv[1], nullptr, 10);
  uint64_t seed = std::strtoull(argv[2], nullptr, 10);

  run_variant<NormalMatrix>("ijk_normal", matmul_ijk<NormalMatrix>, n, seed,
                            argc, argv);
  run_variant<FlatMatrix>("ijk_flat", matmul_ijk<FlatMatrix>, n, seed, argc,
                          argv);
  run_variant<NormalMatrix>("ikj_normal", matmul_ikj<NormalMatrix>, n, seed,
                            argc, argv);
  run_variant<FlatMatrix>("ikj_flat", matmul_ikj<FlatMatrix>, n, seed, argc,
                          argv);
  run_variant<FlatMatrix>("ijkt_flat", matmul_ijk_transposed, n, seed, argc, argv);
}
