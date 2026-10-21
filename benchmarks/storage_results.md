# Flat versus nested matrix storage — 2026-09-04

Same-session measurements: GCC 14.3.0, `-std=c++17 -O3 -march=native -fopenmp`, eight OpenMP threads, seed 42, nine samples per entry in three alternating rounds. Both implementations include `#pragma omp simd`. See [methodology](README.md) and [raw measurements](storage_results.json).

## Same-session comparison

Times are milliseconds. Speedup is nested median / flat median.

| Size | Variant | Nested median | Flat median | Speedup | Nested mean | Flat mean |
|---|---|---:|---:|---:|---:|---:|
| 256×256 | naive | 20.13 | 17.09 | 1.18× | 26.15 | 17.03 |
| 256×256 | parallel | 4.63 | 3.49 | 1.33× | 4.67 | 3.77 |
| 256×256 | blocked | 0.92 | 0.88 | 1.05× | 1.03 | 0.92 |
| 512×512 | naive | 163.03 | 143.41 | 1.14× | 173.94 | 145.82 |
| 512×512 | parallel | 37.17 | 31.36 | 1.19× | 45.90 | 32.45 |
| 512×512 | blocked | 7.59 | 6.35 | 1.20× | 9.05 | 6.41 |
| 1024×1024 | naive | 1498.89 | 1285.34 | 1.17× | 1489.80 | 1333.19 |
| 1024×1024 | parallel | 355.49 | 351.58 | 1.01× | 355.55 | 363.38 |
| 1024×1024 | blocked | 59.96 | 59.41 | 1.01× | 62.24 | 62.90 |

## Comparison with saved historical metrics

Historical values below are the post-SIMD five-run full-suite means from [the earlier report](../simd_benchmark_results.md). Current values are nine-run means. These measurements were taken in different sessions and cannot isolate an implementation effect.

| Size | Variant | Historical nested mean | Current flat mean | Historical/current ratio |
|---|---|---:|---:|---:|
| 256×256 | naive | 17.91 | 17.03 | 1.05× |
| 256×256 | parallel | 4.24 | 3.77 | 1.12× |
| 256×256 | blocked | 0.96 | 0.92 | 1.04× |
| 512×512 | naive | 156.06 | 145.82 | 1.07× |
| 512×512 | parallel | 37.04 | 32.45 | 1.14× |
| 512×512 | blocked | 7.35 | 6.41 | 1.15× |
| 1024×1024 | naive | 1465.38 | 1333.19 | 1.10× |
| 1024×1024 | parallel | 375.18 | 363.38 | 1.03× |
| 1024×1024 | blocked | 61.82 | 62.90 | 0.98× |

## Interpretation

- At 512×512, blocked multiplication improved from 7.59 to 6.35 ms median (1.20× speedup; about 16% less time).
- At 1024×1024, blocked multiplication was essentially tied: 59.96 versus 59.41 ms median. Its mean was slightly worse with flat storage, so there is no convincing gain at this size in this run.
- Naive multiplication improved by about 1.14–1.18× across sizes. The revision also removed copies and changed accumulation, so this cannot be attributed solely to storage.
- The historical focused blocked-only mean at 1024×1024 was 64.98 ms, versus 62.90 ms now (about 3.2% less time). The fresh nested mean was already 62.24 ms, illustrating why cross-session improvements are not evidence of a storage effect.
- All warmup element comparisons and cross-layout checksum checks passed.
- This is a comparison of the old revision `e54b8ce` against current flat code based on `a210bda`, including the existing formatting-only working-tree edit to `src/matrix.h`. It does not isolate the SIMD hint or flat storage alone.
