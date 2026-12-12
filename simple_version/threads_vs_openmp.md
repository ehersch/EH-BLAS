# Why hand-written `std::thread` matches OpenMP

Part 5 of `matmul_benchmark.ipynb` compares hand-written `std::thread` parallelism (`matmul_threads.cpp`)
with OpenMP (`matmul_fast.cpp`) on the same i-k-j matmul. Apple M2 (4 performance + 4 efficiency cores,
no hyperthreading), `int` matrices, median of 3 seeds. See `matmul_notes.md` for the rest of the project.

## The result

Same algorithm, same thread count: the speeds are the same within noise (GMAC/s, 8 threads).

| n | `ikj_omp` | `ikj_threads` | `ikj_omp_blocked` | `ikj_threads_blocked` | `ikj_threads_dynamic` | `ikj_thread_per_row` |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 9.9 | 5.5 | 8.5 | 6.1 | 6.3 | 0.7 |
| 128 | 39.9 | 27.2 | 27.7 | 27.6 | 28.5 | 2.8 |
| 256 | 55.9 | 49.1 | 58.4 | 59.4 | 59.8 | 9.9 |
| 512 | 61.8 | 60.5 | 60.7 | 60.0 | 66.9 | 28.1 |
| 1024 | 56.5 | 55.9 | 48.5 | 46.0 | 52.6 | 38.0 |
| 2048 | 46.4 | 46.4 | 46.6 | 46.2 | 47.0 | 41.4 |
| 4096 | 30.9 | 29.0 | 45.6 | 45.9 | 41.3 | not run |

Thread-count sweeps at n = 1024 and 4096 (1 to 16 threads) show the same curves for both. Differences under about
15-20% are within run-to-run noise on this machine (a fanless MacBook Air that throttles under sustained load,
so runs were shuffled with cooldowns).

## Why they match

1. **Same OS threads.** `#pragma omp parallel for` compiles into calls to the OpenMP runtime (`libomp`), which
   uses ordinary pthreads, the same kind `std::thread` uses. In both cases macOS's scheduler decides which core runs
   each thread. Neither version pins threads (macOS does not offer real thread pinning, and it was not tried), so
   8 threads means up to 8 cores busy in both.
2. **Same work split.** `schedule(static)` hands each thread one equal contiguous slice of rows. `ikj_threads` does
   exactly that by hand. OpenMP's `parallel for` is a convenient way to write this static split, not a faster mechanism.
3. **Same kernel.** Nearly all the time is the inner loop `c[j] += a * b[j]`, vectorized with NEON. It is the same
   loop in both versions. The threading layer only decides who runs which rows and drops out of the picture once the loop
   starts.
4. **At large n the limit is the hardware.** For n >= 256 a multiply takes hundreds of microseconds to seconds, and
   the bottleneck is core count and memory bandwidth, which both versions hit equally. For example, untiled i-k-j falls to
   ~30 GMAC/s at n = 4096 in both, while the tiled versions reach ~45 in both.

The thread-count sweeps agree with this: near-linear scaling to 4 threads, slower from 4 to 8 (the efficiency
cores), and flat beyond 8 for both. The machine has 8 cores, so extra threads are time-sliced onto the same cores.

That the threads spread across all 8 cores is inferred from these speedup curves, not observed directly (no
per-thread core placement was recorded).

## Where they differ

### Small sizes: thread creation cost

`std::thread` versions create and join 8 threads on every multiply, which costs tens of microseconds. OpenMP keeps its
threads alive between parallel regions and just wakes them. At n = 64 a whole multiply takes only 30-50 microseconds,
so that overhead is a large fraction (5.5 vs 9.9 GMAC/s for the untiled version). By n = 256 it is too small to notice.
A persistent thread pool in the hand-written version would close most of this gap (not implemented).

### Dynamic work queue

`ikj_threads_dynamic` has threads pull 32-row blocks from a shared atomic counter, so faster cores take more rows. The
efficiency cores are slower than the performance cores, so a static split can leave fast cores waiting, and this was
expected to help. The dynamic version uses the tiled kernel, so the fair comparison is `ikj_threads_blocked`. It did not
help consistently: it was ahead at n = 1024 (52.6 vs 46.0) and behind at n = 4096 (41.3 vs 45.9), and about equal
elsewhere. Load imbalance is therefore not a large factor on this chip for these sizes.

### One thread per row

`ikj_thread_per_row` is the literal "each loop iteration is a thread". It is 5-14x slower for n <= 256 (n = 64: 0.7 vs
9.9 GMAC/s), because creating a thread costs more than computing one row. At n = 2048 it nearly catches up (41.4 vs 46.4):
each row is millions of multiply-adds, thread creation becomes negligible, and the OS scheduler time-slices the 2048
threads across the 8 cores, which gives some natural load balancing. It was not run at n = 4096.

## Takeaways

- OpenMP and hand-written threads give the same result because they are the same mechanism (pthreads, same static
  split, same kernel). OpenMP gets there with one pragma instead of about 20 lines of thread management.
- What changed performance in this project was the work done inside each thread (loop order, SIMD, tiling), not how
  rows were handed to threads.
- Hand-written threads would only win with a persistent thread pool and a task design that OpenMP cannot express, which was
  not needed here.

## Caveats

- Thread counts above 8 and the thread-count sweeps cover n = 1024 and 4096 only.
- Seed-to-seed spread is up to tens of percent at some points, so small differences between variants are not meaningful.
- All variants use `int`; results for `float`/`double` were not measured.
