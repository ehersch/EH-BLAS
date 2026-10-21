# Matrix storage benchmark

Run from the repository with GCC 14 and OpenMP installed:

```sh
python3 benchmarks/compare_storage.py
```

The script extracts the nested-vector implementation from commit `e54b8ce` into a temporary directory and copies the current `src/matrix.cpp` and `src/matrix.h` into a separate temporary directory. Both compile with `g++-14 -std=c++17 -O3 -march=native -fopenmp`. Both retain the SIMD pragma. No repository sources are replaced.

Each executable benchmarks naive, parallel, and blocked multiplication at 256, 512, and 1024 square dimensions. Inputs use seed 42 and are identical between implementations. OpenMP is fixed to eight threads with dynamic adjustment disabled. Three sequential rounds alternate execution order, with a warmup and three timed samples per variant/size in each round (nine samples total). Timing covers the multiplication call, including result allocation and internal copying, but excludes input construction, checking, and destruction of the returned result.

Warmup outputs are checked element by element against each implementation's naive result with absolute tolerance 1e-8 and relative tolerance 1e-5. Every timed result is consumed by a checksum outside the timed region; checksums are compared across layouts. These checks passed in the recorded run. They are not an independent reference-library validation.

`storage_results.json` contains individual measurements and build metadata. `storage_results.md` summarizes the recorded run and compares it with historical measurements. Re-running updates the JSON; the Markdown is a snapshot.

This compares two implementation revisions, not storage in isolation. The flat revision also removes input copies in naive/parallel multiplication, uses a local sum in naive multiplication, changes result construction, and uses row pointers in blocked multiplication. Results depend on CPU load, compiler, and thread scheduling; medians reduce sensitivity to individual slow samples.
