# The machine behind the benchmarks

Everything here was read from this computer with `sysctl` / `system_profiler` unless marked **(published spec)**
or **(inferred)**. Re-read it with:

```
sysctl machdep.cpu.brand_string hw.physicalcpu hw.logicalcpu hw.cachelinesize hw.pagesize hw.memsize
sysctl hw.perflevel0 hw.perflevel1        # performance / efficiency core groups
```

## Summary

| | |
|---|---|
| Machine | MacBook Air, `Mac14,15` (fanless), Apple M2 |
| Cores | 8 = **4 performance (P)** + **4 efficiency (E)** |
| Hardware threads per core | **1** (`hw.physicalcpu` = `hw.logicalcpu` = 8): no hyperthreading / SMT |
| Memory | 16 GB, unified (shared by CPU and GPU) |
| Cache line | **128 bytes** |
| Page size | 16 KB |
| SIMD | ARM NEON, 128-bit registers = 4 `int32`/`float32` lanes per instruction |
| Cooling | passive (no fan): sustained load makes the chip throttle |

## Cores, caches and threads

| | Performance cores | Efficiency cores |
|---|---|---|
| Count | 4 | 4 |
| L1 data cache (per core) | **128 KB** | **64 KB** |
| L1 instruction cache (per core) | 192 KB | 128 KB |
| L2 cache | **16 MB**, shared by the 4 P-cores | **4 MB**, shared by the 4 E-cores |
| Speed | fast, wide out-of-order cores | slower, designed for low power |

```
 P cluster                              E cluster
 +------+ +------+ +------+ +------+    +------+ +------+ +------+ +------+
 | P0   | | P1   | | P2   | | P3   |    | E0   | | E1   | | E2   | | E3   |
 | L1d  | | L1d  | | L1d  | | L1d  |    | L1d  | | L1d  | | L1d  | | L1d  |
 | 128K | | 128K | | 128K | | 128K |    |  64K | |  64K | |  64K | |  64K |
 +------+ +------+ +------+ +------+    +------+ +------+ +------+ +------+
 |        shared L2: 16 MB           |   |        shared L2: 4 MB          |
 +-----------------------------------+   +---------------------------------+
                         \                  /
                       unified main memory (16 GB)
```

**Threading support.**
- Each core runs exactly one hardware thread. There is no hyperthreading on the M2, so the machine has 8 hardware
  threads in total.
- A program can create any number of software threads (OpenMP and `std::thread` both will), but with more than 8
  runnable threads the OS time-slices them onto the same 8 cores. Nothing runs faster. The thread sweep confirms it:
  throughput is flat from 8 to 16 threads.
- macOS decides which core runs which thread, and it does not offer real thread pinning. Code cannot demand "run on the
  P-cores". Whether a given thread landed on a P or E core was not recorded in this project.

## How big a matrix fits in cache?

Integers are 4 bytes, so an `n x n` matrix takes `4 n^2` bytes. `A`, `B` and `C` are all live during a multiply.

| cache | size | `n` where **one** matrix fills it | `n` where **A+B+C** fill it |
|---|---:|---:|---:|
| E-core L1d | 64 KB | 128 | 74 |
| P-core L1d | 128 KB | 181 | 105 |
| E-cluster L2 | 4 MB | 1024 | 591 |
| P-cluster L2 | 16 MB | 2048 | 1182 |

Main memory is where everything beyond that lives. At `n = 4096` one matrix is 64 MB, four times the P-cluster L2.
Memory bandwidth is shared by all cores and the GPU. Apple quotes about 100 GB/s for the M2 **(published spec)**; it was
not measured here.

## Measured memory latency

Pointer-chasing (`latency.cpp`, one thread, one dependent load at a time): about 0.9 ns when the data fits in L1 (128 KB),
about 5.7 ns in L2 (up to about 16 MB) and about 107 ns from main memory. That is roughly 6x from L1 to L2 and 120x from L1
to memory. Walked in address order, the prefetcher brings these down to about 1.7 ns (L2) and 10 ns (memory). Details in
`matmul_notes.md`.

## What each fact explains in the results

| hardware fact | what it explains | status |
|---|---|---|
| 128-byte cache lines (32 `int`s) | i-j-k reads `B` down a column, using 4 bytes out of every 128 fetched; i-k-j uses every byte of each line. This is the loop-order effect. | the line size is read from the machine; the cost model is standard, and the benchmark shows the resulting gap (6.5x at n = 2048) |
| 128 KB P-core L1d | the naive variants' throughput changes once the matrices stop fitting (the drop in i-j-k after n ~ 192) | consistent with the table above; exact miss behavior was not measured |
| Power-of-two row sizes | n = 1024 and 2048 are far slower than their neighbors for i-j-k: rows land on the same few cache sets | **(inferred)** from the dip at exactly those sizes |
| 16 MB P-cluster L2 | untiled i-k-j re-reads all of `B` for every row. Once `B` exceeds L2 (n >~ 2000) it streams from main memory and throughput drops (~60 to ~30 GMAC/s at n = 4096). Tiling fixes it. | consistent with the benchmarks |
| 128-bit NEON | SIMD gives ~5x over scalar code (4 lanes per instruction) | measured |
| 4 P + 4 E cores, 1 thread each | 8 threads is the useful maximum; scaling is ~linear to 4 threads then slower, flat beyond 8; peak ~4-4.5x over 1 thread | measured |
| Fanless chassis | six identical back-to-back runs went 41.6 to 30.3 GMAC/s, so benchmarks were shuffled with cooldowns and are somewhat noisy | measured |

### Tiles vs the L1 caches (tested in `tile_sweep.cpp`)

The tiled kernel uses a 64 x 256 tile of `B`, which is 64 KB. That is half of a performance core's 128 KB L1d, but the
whole L1d of an efficiency core.

A single-thread tile-size sweep (see `matmul_notes.md`) on a performance core shows throughput peaking for tiles of
16 to 64 KB and dropping by about a third at 128 KB, the size of L1. On a background-priority run, which probably lands on an
efficiency core (**inferred**: it ran 5 to 6x slower, but core placement cannot be confirmed without root-only tools), the peak
is earlier (8 to 16 KB) and throughput falls from 64 KB. That fits the 64 KB vs 128 KB L1 sizes, but the efficiency-core
curve is noisy (up to 36% between seeds). Whether the 64 KB tile explains weaker 4 to 8 thread scaling in the threaded kernel
was not tested; a smaller tile in that kernel is the obvious experiment.

## Other things on the chip that this project did not use

- **Apple's matrix coprocessor.** PyTorch's `float32` matmul (via Accelerate) reached 500-770 GMAC/s, far above what
  4-lane NEON on 8 cores can do. The likely explanation is that Accelerate uses dedicated matrix hardware that ordinary
  C++ code cannot reach directly. **(inferred; not verified.)** The M2 reports no SME support (`hw.optional.arm.FEAT_SME: 0`).
- **The GPU.** It shares the same unified memory but was not used.
- **Other NEON features reported by the CPU:** FP16, BF16, int8 matrix multiply (`FEAT_I8MM`) and dot-product
  instructions (`FEAT_DotProd`). They are not used by these kernels.
- **Clock speed.** macOS does not expose the CPU frequency through `sysctl` on Apple silicon, so no clock speed was
  measured, and GMAC/s figures are not converted to cycles per multiply-add.

## Related files

- `matmul_notes.md`: results and explanations for all the variants.
- `threads_vs_openmp.md`: why hand-written threads match OpenMP.
- `matmul_benchmark.ipynb`: the benchmarks and plots; the "Machine and build" cell prints this hardware information.
