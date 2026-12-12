// Single-thread tiled i-k-j matmul with a runtime tile size, to see where the tile stops
// fitting in L1 (and later L2).
//   usage: tile_sweep SIZE SEED
// Prints one line per configuration: tile_<KB>x<JB>,SIZE,SEED,ms,checksum,1
// A tile is KB rows x JB columns of B (4 bytes per int), reused by IB rows of C.
// "untiled" uses the whole matrix as one tile, so B is streamed once per row of C.
#include "bench_common.hpp"

#include <algorithm>
#include <string>

constexpr size_t IB = 64;
using Ptr = int *__restrict;
using CPtr = const int *__restrict;

static void tiled(CPtr A, CPtr B, Ptr C, size_t n, size_t KB, size_t JB) {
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

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s SIZE SEED\n", argv[0]);
    return 1;
  }
  const size_t n = std::strtoull(argv[1], nullptr, 10);
  const uint64_t seed = std::strtoull(argv[2], nullptr, 10);
  FlatMatrix A(n, n), B(n, n), C(n, n);
  fill_random(A, seed);
  fill_random(B, seed + 1000003);

  constexpr size_t JB = 256; // a 1 KB row segment, 8 cache lines of 128 bytes
  std::vector<size_t> kbs = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
  for (size_t KB : kbs) {
    if (KB > n)
      continue;
    double ms = best_ms([&] { tiled(A.d.data(), B.d.data(), C.d.data(), n, KB, JB); });
    report(("tile_" + std::to_string(KB) + "x" + std::to_string(JB)).c_str(), n, seed, ms,
           checksum(C), 1);
  }
  double ms = best_ms([&] { tiled(A.d.data(), B.d.data(), C.d.data(), n, n, n); });
  report("untiled", n, seed, ms, checksum(C), 1);
}
