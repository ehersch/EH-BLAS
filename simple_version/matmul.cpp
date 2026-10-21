#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

template <size_t N, size_t M> struct Matrix {
  static constexpr size_t rows = N;
  static constexpr size_t cols = M;

  std::vector<std::vector<int>> data =
      std::vector<std::vector<int>>(N, std::vector<int>(M));

  Matrix() = default;

  Matrix(const int (&init)[N][M]) {
    for (size_t i = 0; i < N; i++)
      for (size_t j = 0; j < M; j++)
        data[i][j] = init[i][j];
  }

  int &operator()(size_t i, size_t j) { return data[i][j]; }
  const int &operator()(size_t i, size_t j) const { return data[i][j]; }
};

template <size_t N, size_t M> struct FlatMatrix {
  static constexpr size_t rows = N;
  static constexpr size_t cols = M;

  std::vector<int> data = std::vector<int>(N * M);

  FlatMatrix() = default;

  FlatMatrix(const int (&init)[N][M]) {
    for (size_t i = 0; i < N; i++)
      for (size_t j = 0; j < M; j++)
        data[i * M + j] = init[i][j];
  }

  int &operator()(size_t i, size_t j) { return data[i * M + j]; }
  const int &operator()(size_t i, size_t j) const { return data[i * M + j]; }
};

// C = A * B, where A is (n x k) and B is (k x m).
// internal == true : accumulate directly into C(i, j) on every inner step.
// internal == false: accumulate in a local variable, write C(i, j) once.
template <bool internal, typename MatA, typename MatB, typename MatC>
void matmul(const MatA &A, const MatB &B, MatC &C) {
  static_assert(MatA::cols == MatB::rows, "inner dimensions must match");
  static_assert(MatC::rows == MatA::rows && MatC::cols == MatB::cols,
                "output dimensions must match");

  constexpr size_t n = MatA::rows;
  constexpr size_t k = MatA::cols;
  constexpr size_t m = MatB::cols;

  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < m; j++) {
      if constexpr (internal) {
        C(i, j) = 0;
        for (size_t x = 0; x < k; x++)
          C(i, j) += A(i, x) * B(x, j);
      } else {
        int cur = 0;
        for (size_t x = 0; x < k; x++)
          cur += A(i, x) * B(x, j);
        C(i, j) = cur;
      }
    }
  }
}

// C = A * B with i-k-j loop order. The inner loop walks rows of B and C, so
// both accesses are sequential in memory; A(i, x) is constant in the inner loop.
template <typename MatA, typename MatB, typename MatC>
void matmul_ikj(const MatA &A, const MatB &B, MatC &C) {
  static_assert(MatA::cols == MatB::rows, "inner dimensions must match");
  static_assert(MatC::rows == MatA::rows && MatC::cols == MatB::cols,
                "output dimensions must match");

  constexpr size_t n = MatA::rows;
  constexpr size_t k = MatA::cols;
  constexpr size_t m = MatB::cols;

  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < m; j++)
      C(i, j) = 0;

  for (size_t i = 0; i < n; i++) {
    for (size_t x = 0; x < k; x++) {
      const int a = A(i, x);
      for (size_t j = 0; j < m; j++)
        C(i, j) += a * B(x, j);
    }
  }
}

template <typename Mat> void fill(Mat &A, int seed) {
  for (size_t i = 0; i < Mat::rows; i++)
    for (size_t j = 0; j < Mat::cols; j++)
      A(i, j) = (int)((i * 31 + j * 17 + seed) % 10);
}

template <typename MatC, typename MatD> bool same(const MatC &X, const MatD &Y) {
  for (size_t i = 0; i < MatC::rows; i++)
    for (size_t j = 0; j < MatC::cols; j++)
      if (X(i, j) != Y(i, j))
        return false;
  return true;
}

// Best-of-reps wall time in milliseconds for any callable running a matmul.
template <typename F> double time_ms(F &&run, int reps) {
  double best = 1e300;
  for (int r = 0; r < reps; r++) {
    auto t0 = std::chrono::steady_clock::now();
    run();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (ms < best)
      best = ms;
  }
  return best;
}

template <size_t S> void bench(int reps) {
  Matrix<S, S> nA, nB, nC;
  FlatMatrix<S, S> fA, fB, fC, ref;
  fill(nA, 1);
  fill(fA, 1);
  fill(nB, 2);
  fill(fB, 2);

  // Reference result, used to check every variant.
  matmul<false>(fA, fB, ref);

  // i-j-k uses the local accumulator (the faster of the two earlier variants).
  double ijk_n = time_ms([&] { matmul<false>(nA, nB, nC); }, reps);
  bool ok = same(nC, ref);
  double ijk_f = time_ms([&] { matmul<false>(fA, fB, fC); }, reps);
  ok = ok && same(fC, ref);
  double ikj_n = time_ms([&] { matmul_ikj(nA, nB, nC); }, reps);
  ok = ok && same(nC, ref);
  double ikj_f = time_ms([&] { matmul_ikj(fA, fB, fC); }, reps);
  ok = ok && same(fC, ref);

  std::cout << "| " << std::setw(4) << S << " | " << std::fixed
            << std::setprecision(3) << std::setw(10) << ijk_n << " | "
            << std::setw(10) << ijk_f << " | " << std::setw(10) << ikj_n
            << " | " << std::setw(10) << ikj_f << " | " << std::setw(7)
            << std::setprecision(1) << ijk_f / ikj_f << "x | "
            << (ok ? "ok" : "MISMATCH") << " |\n";
}

int main() {
  FlatMatrix<2, 3> a({{0, 1, 2}, {3, 4, 5}});
  std::cout << a(1, 2) << "\n\n";

  // Compare i-j-k vs i-k-j loop order, for normal (vector of vectors) and
  // flat matrices of different sizes.
  std::cout << "times in ms (best of reps); speedup = ijk/flat over ikj/flat\n"
            << "| size |  ijk/norm  |  ijk/flat  |  ikj/norm  |  ikj/flat  | "
               "speedup | check |\n"
            << "|------|------------|------------|------------|------------|"
               "---------|-------|\n";

  bench<16>(200);
  bench<32>(100);
  bench<64>(50);
  bench<128>(20);
  bench<256>(5);
  bench<512>(3);
  // Past L1 (128 KB): a column walk of B touches S cache lines, so S ~ 1000+
  // overflows L1, and a few MB per matrix pressures L2.
  bench<1024>(2);
  bench<1536>(1);
  bench<2048>(1);
}
