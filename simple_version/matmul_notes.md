# Matrix multiply: loop order, layout, SIMD, threads, tiling

Notes on the benchmarks in `matmul_benchmark.ipynb`. Square `n x n` matrices of `int`,
Apple M2 (4 performance + 4 efficiency cores, 128 KB L1d per P-core, 16 MB L2 per P-cluster),
3 seeds per size. Throughput is **GMAC/s** = `n^3 / time / 1e9` (higher is better).

## Files

| file | purpose |
|---|---|
| `matmul_benchmark.ipynb` | builds, runs the sweep, plots everything (results cached in `bench_results.csv`; set `RERUN = True` to remeasure) |
| `bench_naive.cpp` | `ijk_normal`, `ijk_flat`, `ikj_normal`, `ikj_flat`, built with auto-vectorization **off** |
| `matmul_fast.cpp` | `ikj_vec`, `ikj_simd`, `ikj_omp`, `ikj_omp_blocked`, built with `-O3` and OpenMP |
| `bench_common.hpp` | matrix types, deterministic fill, checksum, timer |
| `Makefile` | `make` builds both binaries (needs `brew install libomp`) |
| `thread_results.csv` | cached thread-count sweep used by Part 4 of the notebook |
| `torch_results.csv` | cached PyTorch timings used by Part 3 of the notebook |
| `machine.md` | the processor: cores, cache sizes, threading support, and what each explains in the results |
| `threads_vs_openmp.md` | why hand-written `std::thread` matches OpenMP |
| `matmul_threads.cpp` | i-k-j parallelized by hand with `std::thread` (static split, tiled, dynamic work queue, thread-per-row) |
| `std_thread_results.csv` | cached results for Part 5 of the notebook |
| `latency.cpp` | pointer-chasing memory latency by working-set size (random, random + store, sequential) |
| `latency_results.csv` | cached results for Part 0 of the notebook |
| `transpose_results.csv` | cached results for Part 7 of the notebook (transposed B) |
| `tile_sweep.cpp` | single-thread tiled i-k-j with a runtime tile size (L1 / L2 experiment) |
| `tile_sweep_results.csv` | cached results for Part 6 of the notebook |
| `matmul.cpp` | the original small templated `Matrix` / `FlatMatrix` experiment |

Every variant prints a checksum of `C`; all variants agreed for every size and seed.

## Variants

| variant | what it is |
|---|---|
| `ijk_normal`, `ijk_flat` | textbook triple loop; `B` is read down a column |
| `ikj_normal`, `ikj_flat` | `i-k-j` order; inner loop walks rows of `B` and `C` |
| `ikj_vec` | `i-k-j`, flat, compiler auto-vectorizes (serial) |
| `ikj_simd` | same plus `#pragma omp simd` (serial) |
| `ikj_omp` | plus `#pragma omp parallel for` over rows of `C` |
| `ikj_omp_blocked` | plus tiling (64 x 256 tile of `B` = 64 KB) so the tile stays in L1 |

## Results (mean GMAC/s over seeds)

| n | ijk_normal | ijk_flat | ikj_normal | ikj_flat | ikj_vec | ikj_simd | ikj_omp | ikj_omp_blocked |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2.78 | 3.15 | 2.55 | 2.94 | 12.5 | 12.5 | 15.5 | 10.3 |
| 128 | 2.28 | 2.81 | 2.66 | 2.64 | 17.3 | 17.3 | 41.5 | 26.8 |
| 256 | 1.39 | 1.57 | 2.74 | 2.74 | 13.9 | 13.9 | 56.6 | 58.7 |
| 512 | 1.47 | 1.58 | 2.77 | 2.77 | 14.2 | 14.2 | 62.7 | 61.0 |
| 1000 | 1.13 | 2.94 | 2.81 | 2.79 | 14.2 | 14.2 | 58.5 | 67.3 |
| 1024 | 1.11 | 1.18 | 2.81 | 2.80 | 14.2 | 14.1 | 61.6 | 52.0 |
| 2000 | 0.45 | 1.76 | 2.80 | 2.79 | 13.8 | 13.8 | 50.9 | 68.9 |
| 2048 | 0.43 | 0.43 | 2.82 | 2.80 | 13.7 | 13.7 | 50.9 | 47.4 |
| 3072 | | | | | 13.5 | 13.6 | 37.0 | 48.4 |
| 4096 | | | | | 13.0 | 13.1 | 30.5 | 45.5 |

(The naive variants were not run above n = 2048; they take too long.)

## Findings

1. **Loop order matters only once the data outgrows cache.** Up to n ~ 192, `i-j-k` and `i-k-j` are
   within ~10% (`i-j-k` is slightly ahead). Beyond that `i-j-k` falls to ~1.5 GMAC/s while `i-k-j`
   stays flat at ~2.8. At n = 2048 `i-k-j` is about 6.5x faster.
2. **Power-of-two sizes hurt `i-j-k`.** n = 1024 and 2048 are far slower than neighboring sizes
   (n = 2048: 0.43 vs 1.76 GMAC/s at n = 2000, flat layout). Rows are a power-of-two number of bytes
   apart, so the column walk keeps landing in the same few cache sets. `i-k-j` has no such cliff.
3. **Layout (flat vs vector-of-vectors) barely matters for `i-k-j`:** within a few percent at every
   size. For `i-j-k` the gap reaches ~4x at n = 2000 but has no consistent winner. Flat is still the
   layout to use, since SIMD and external code want one contiguous pointer.
4. **SIMD gives ~5x over naive `i-k-j`** (14 vs 2.8 GMAC/s).
5. **Threads add ~4x on top** (~60 GMAC/s), on 4 performance + 4 efficiency cores.
6. **Tiling helps only at the largest sizes** (n >= 3072: ~48 vs ~37, ~45 vs ~31). Its run-to-run
   spread is large (up to ~28%), so differences under ~20% at mid sizes are noise.
7. **Overall:** at n = 2048 the best variant is ~110x faster than the textbook `ijk_normal`.

## Versus PyTorch (`torch.matmul`, default 4 threads, 3 seeds)

| n | ikj_omp_blocked | torch int32 | torch float32 | ours / torch int32 | torch float32 / ours |
|---:|---:|---:|---:|---:|---:|
| 128 | 26.8 | 7.2 | 371.9 | 3.7x | 13.9x |
| 512 | 61.0 | 7.5 | 679.5 | 8.1x | 11.1x |
| 1024 | 52.0 | 7.5 | 695.9 | 6.9x | 13.4x |
| 2048 | 47.4 | 6.1 | 538.8 | 7.8x | 11.4x |
| 3072 | 48.4 | 5.8 | 533.7 | 8.3x | 11.0x |
| 4096 | 45.5 | 5.8 | 553.2 | 7.8x | 12.2x |

(GMAC/s; mean over seeds. Smallest size: n = 32, where PyTorch int32 is faster, 5.3 vs 3.4.)

- **Like-for-like (`int32`):** we are ~6-9x faster than PyTorch for n >= 192. PyTorch has no BLAS routine
  for integer matrices, so it falls back to a generic kernel (~7 GMAC/s, and changing its thread count
  made no difference in a quick check).
- **`float32`:** PyTorch is ~9-14x faster than us (~500-770 GMAC/s). On Apple silicon it calls Apple's BLAS,
  which can use the matrix-multiply hardware rather than only the NEON SIMD units we use. The gap is the
  micro-kernel, the data type and the hardware path, not loop order or threading.
- At n = 32 PyTorch int32 beats us: thread start-up dominates at that size.

### Why PyTorch `float32` is so much faster than PyTorch `int32`

It is not that float is a faster number format. Float matmul has an optimized path and integer matmul does not.

1. **Only float has a BLAS routine.** BLAS defines GEMM for float and complex types, with no integer GEMM.
   `torch.matmul` on `float32` calls Apple's Accelerate library (`sgemm`); this PyTorch build reports
   `BLAS_INFO=accelerate`. That routine is hand-tuned for cache blocking, register tiling and threading.
   On `int32` there is no library to call, so PyTorch runs a generic C++ loop with no tuning for this chip.
   That is the flat ~7 GMAC/s measured at every size, and it did not change with thread count.
2. **The fast path probably uses hardware that integers do not reach (not verified).** At ~500-770 GMAC/s,
   `float32` is far beyond what the NEON SIMD units can do (a 4-lane FMA on 4-8 cores gives a few tens of GMAC/s,
   which is where our kernel sits). Accelerate most likely sends float GEMM to Apple's matrix coprocessor.
   Whether that hardware handles `int32` multiplies is unknown, and PyTorch's int path would not use it anyway.
3. **At the plain SIMD level the types are about equal.** A NEON `int32` multiply-add and a `float32` FMA are both
   4 lanes with similar throughput. That is why our hand-written int kernel (45-60 GMAC/s) beats PyTorch's generic
   int path but sits ~10x below the tuned float path.

Untested: a `float` version of `ikj_omp_blocked` in our own code. It would show how much of the ~9-14x gap is the data type
versus the missing hardware path and micro-kernel, since both versions would use the same NEON code.

## Thread scaling (`OMP_NUM_THREADS` 1 to 16, median GMAC/s over 3 seeds)

| threads | ikj_omp n=1024 | ikj_omp n=4096 | ikj_omp_blocked n=1024 | ikj_omp_blocked n=4096 |
|---:|---:|---:|---:|---:|
| 1 | 10.3 | 12.1 | 10.7 | 10.2 |
| 2 | 25.6 | 15.8 | 16.2 | 17.3 |
| 4 | 38.5 | 29.1 | 31.5 | 31.1 |
| 8 | 41.6 | 27.7 | 36.7 | 42.9 |
| 12 | 49.0 | 26.3 | 40.2 | 41.5 |
| 16 | 49.0 | 21.9 | 42.4 | 39.4 |

- Scaling is near-linear to 4 threads, slower from 4 to 8 (efficiency cores), and flat beyond 8:
  the M2 has 8 cores and no hyperthreading, so extra threads are time-sliced onto the same cores.
  Peak speedup over 1 thread is ~4-4.5x.
- At n = 4096 untiled `ikj_omp` stops scaling at ~4 threads (memory-bandwidth-bound), while
  `ikj_omp_blocked` keeps scaling to 8 threads (~4.2x).
- **Throttling:** this machine is a fanless MacBook Air (`Mac14,15`). Six identical back-to-back runs
  (n = 4096, 8 threads) went 41.6, 36.7, 36.1, 33.9, 31.0, 30.3 GMAC/s. The thread sweep therefore runs
  thread counts in random order with a 1-3 s cooldown, and the earlier long sweeps are probably somewhat
  pessimistic at the largest sizes. Seed-to-seed spread in the thread sweep is still up to 25-85% at some
  points, so differences under ~20% are not meaningful.

## Hand-written `std::thread` vs OpenMP (median GMAC/s over 3 seeds, 8 threads)

| n | ikj_omp | ikj_threads | ikj_omp_blocked | ikj_threads_blocked | ikj_threads_dynamic | ikj_thread_per_row |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 9.9 | 5.5 | 8.5 | 6.1 | 6.3 | 0.7 |
| 256 | 55.9 | 49.1 | 58.4 | 59.4 | 59.8 | 9.9 |
| 1024 | 56.5 | 55.9 | 48.5 | 46.0 | 52.6 | 38.0 |
| 2048 | 46.4 | 46.4 | 46.6 | 46.2 | 47.0 | 41.4 |
| 4096 | 30.9 | 29.0 | 45.6 | 45.9 | 41.3 | not run |

- **Same algorithm, same speed:** `std::thread` with a static row split matches `omp parallel for`
  (and tiled matches tiled) within noise at n >= 256, and also across 1-16 threads. OpenMP's `parallel for` is the same
  static split, not a faster mechanism.
- **Small sizes favor OpenMP:** at n = 64 the hand-rolled version is ~2x slower because it creates and joins 8 threads on
  every multiply, while OpenMP reuses a thread pool.
- **Dynamic work queue** (threads pull 32-row blocks from an atomic counter) did not consistently beat the static split,
  even though the 4 efficiency cores are slower than the performance cores, so load imbalance is not a big factor here.
- **One thread per row** is the literal "each iteration is a thread". It is 5-14x slower at n <= 256 (thread creation costs
  more than a row of work), but nearly catches up at n = 2048 (41 vs 46 GMAC/s), where each row is millions of multiply-adds and
  the OS scheduler effectively balances the 2048 threads across cores. It was not run at n = 4096.

## Memory latency (`latency.cpp`)

A ring of 128-byte nodes (one cache line each); each node holds the address of the next, so every load depends on the
previous one and the time per step is the latency of one access. One thread, median of 3 seeds, ns per access:

| data walked | where | load (random order) | load + store | load (address order) |
|---|---|---:|---:|---:|
| 32 KB | fits L1 (128 KB) | 0.87 | 0.95 | 0.86 |
| 4 MB | fits L2 (16 MB) | 5.66 | 6.80 | 1.70 |
| 256 MB | main memory | 107.2 | 108.9 | 10.2 |

- The steps sit at the cache sizes: access time jumps between 128 and 192 KB (leaving L1) and climbs from about 8 MB to
  32 MB (leaving L2, starting a little before the nominal 16 MB). Main memory is about 120x slower than an L1 hit.
- The store adds little (about 0.1, 1.1 and 1.7 ns) because the line was just loaded. Stores to lines not already in
  cache were not measured.
- Walking the same ring in address order is 3x faster in L2 and 10x faster in memory: the hardware prefetcher follows the
  pattern. Random hops over hundreds of MB also miss the TLB (16 KB pages); that part of the ~107 ns was not separated out.
- The seed-to-seed spread is small at the plateaus and largest at the transitions between steps.

## Transposed B (`ijkt_*` variants)

Store `BT[j][k] = B[k][j]` once (blocked 32 x 32 transpose, **timed**), then i-j-k is a dot product of row `i` of A and row `j` of BT:
both operands are read along rows. Variants: `ijkt_flat` (naive build, in `bench_naive.cpp`), `ijkt_vec` and `ijkt_omp`
(SIMD / SIMD + threads, in `matmul_fast.cpp`). Best of 3 runs, GMAC/s (this sweep was noisy: single runs were sometimes 2x slower or worse):

| n | i-j-k | i-j-k, BT | i-k-j | | SIMD i-k-j | SIMD, BT | | threads i-k-j | threads, BT |
|---:|---:|---:|---:|---|---:|---:|---|---:|---:|
| 256 | 1.63 | 3.07 | 2.81 | | 13.9 | 12.6 | | 56 | 54 |
| 1024 | 1.16 | 3.18 | 2.80 | | 13.8 | 12.9 | | 58 | 63 |
| 2048 | 0.39 | 3.12 | 2.77 | | 13.4 | 13.1 | | 49 | 50 |
| 4096 | | | | | 13.1 | 12.7 | | 31 | 26 |

- Naive build: transposed i-j-k holds ~3.1 at every size, about 10% above i-k-j, probably (not tested) because the running sum stays in
  a register while i-k-j loads and stores `C` every step.
- SIMD: up to ~10% behind i-k-j. Threads: level within noise.
- It adds no cache reuse: each row of A still sweeps all of BT, so at n = 4096 the threaded version (~26) is near untiled i-k-j (~31) and
  well below the tiled kernel (~45). Costs one pass over B (about 1/n extra work) and a second copy of B.

## Tile-size sweep (single thread, `tile_sweep.cpp`)

The tiled kernel with 256 columns and a varying number of rows (a tile is 1 KB per row), n = 2000 and 3000,
median GMAC/s over 3 seeds (spread between seeds a few percent, at most 7%). Default priority, i.e. a performance core:

| tile | 1 KB | 2 KB | 4 KB | 8 KB | 16 KB | 32 KB | 64 KB | 128 KB | 256 KB | 512 KB | 1 MB | no tiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n = 2000 | 9.9 | 12.8 | 14.7 | 15.5 | 16.3 | 16.7 | 17.0 | 11.6 | 10.8 | 10.8 | 10.6 | 13.7 |
| n = 3000 | 10.2 | 12.8 | 14.6 | 15.3 | 15.8 | 16.3 | 16.5 | 11.1 | 10.6 | 10.3 | 9.9 | 13.4 |

- Throughput peaks for tiles of 16 to 64 KB, then falls by about a third at 128 KB, which is the whole L1 data cache
  of a performance core (no room left for the rows of `A` and `C` streaming past the tile).
- Tiles larger than L1 are worse than no tiling at all (about 10.5 vs 13.5). Guess (not tested): plain streaming through
  `B` is prefetch-friendly, a large strided tile is not.
- Very small tiles are slow because of loop overhead.
- The same sweep under `taskpolicy -b` (background priority, probably an efficiency core; about 5 to 6x slower, placement
  not confirmed) at n = 2000: peak ~2.6 GMAC/s at 8 to 16 KB, then 2.2 at 64 KB, 1.9 at 128 KB. Spread between seeds is
  up to 36%. Consistent with a 64 KB L1, but suggestive rather than conclusive.
- The threaded kernel's 64 KB tile is at the top of the good range for performance cores; 16 to 32 KB tiles were as fast.

## Why

### Why reordering alone does not speed up cache-resident sizes

Loop order changes *which memory is touched*, not how much arithmetic is done. When everything fits in
cache, both orders execute one scalar multiply-add per element (about one per cycle), so they cap at
~3 GMAC/s. `i-j-k` is even slightly ahead there because it keeps its running sum in a register, while
`i-k-j` reloads and stores `C(i,j)` every step. Beating the cap needs SIMD or more cores.

### Why `i-j-k` is slow for large n

The inner loop reads `B(x, j)` with `x` varying, i.e. down a column: a stride of `n` ints. Each step
touches a new cache line, uses 4 bytes of it, and the neighbors (needed on the next `j`) are evicted
before they are reused once the column no longer fits in L1. `i-k-j` reads `B` and `C` along rows, so
every cache line fetched is fully used.

### SIMD vs `omp simd` vs `omp parallel for`

These are three different things:

- **SIMD** is parallelism *inside one core*: one instruction operates on 4 ints (128-bit NEON).
- **`#pragma omp simd`** is only a *hint* that a loop is safe to vectorize. It creates no threads.
  The compiler already vectorizes this loop at `-O3` (the `__restrict` pointers prove it is safe), so
  `ikj_vec` and `ikj_simd` are identical. Both run on one core.
- **`#pragma omp parallel for`** is parallelism *across cores*: rows of `C` are split among threads.
  Each thread still runs the SIMD inner loop, so the speedups multiply: ~14 GMAC/s x ~4 ~= 60. It is
  ~4x and not 8x because only 4 of the 8 cores are performance cores.

### Why tiling (`ikj_omp_blocked`) wins only at large n

Untiled `i-k-j` streams all of `B` (`n^2` ints) for every row of `C`. Once `B` exceeds the 16 MB L2
(n >~ 2000), that is `n` full passes over `B` from main memory, shared by all threads, so the program
becomes memory-bandwidth-bound. This is why `ikj_omp` falls from ~60 to ~30 GMAC/s at n = 4096.

Tiling takes a 64 x 256 tile of `B` (64 KB, half of one core's L1) and uses it for 64 rows of `C` before
moving on, so each `B` element is fetched from L2/memory ~64x less often and mostly served from L1.
Below n ~ 2000 all of `B` already fits in L2, which is fast enough to keep the cores busy, so there is
little to save and the tiling's loop overhead cancels the gain.

## Caveats

- The main sweeps use the OpenMP default thread count (all 8 CPUs). Other counts (1-16) were tried only for n = 512-4096 in the thread-scaling section.
- Timings are best-of-N on a fanless laptop that throttles under sustained load, so the long sweeps are somewhat noisy and pessimistic at the largest sizes.
- Data type is `int`. A BLAS-style library would use `float`/`double` with FMA.

## Next steps

- Register-blocked micro-kernel (several rows of `C` held in registers).
- Pack `B` tiles into contiguous buffers.
- Try `float`/`double` with FMA, and pin the thread count to the 4 performance cores.
