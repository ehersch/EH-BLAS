// Naive (no-vectorization) matmul variants at a runtime size:
//   ijk_normal, ijk_flat, ikj_normal, ikj_flat
// usage: bench_naive SIZE SEED [variant ...]
// Build with auto-vectorization off (see Makefile) so this measures memory
// access order only.
#include "bench_common.hpp"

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
}
