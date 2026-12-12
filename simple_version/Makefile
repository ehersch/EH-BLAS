# bench_naive : naive i-j-k / i-k-j, auto-vectorization OFF
# matmul_fast : i-k-j with vectorization + OpenMP (needs `brew install libomp`)
CXX      ?= clang++
LIBOMP   := $(shell brew --prefix libomp 2>/dev/null)
OMPFLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP)/include -L$(LIBOMP)/lib -lomp

all: bench_naive matmul_fast matmul_threads tile_sweep latency

bench_naive: bench_naive.cpp bench_common.hpp
	$(CXX) -std=c++17 -O2 -fno-vectorize -fno-slp-vectorize $< -o $@

matmul_fast: matmul_fast.cpp bench_common.hpp
	$(CXX) -std=c++17 -O3 -mcpu=native $(OMPFLAGS) $< -o $@

# matmul_threads : i-k-j parallelized by hand with std::thread (no OpenMP runtime)
matmul_threads: matmul_threads.cpp bench_common.hpp
	$(CXX) -std=c++17 -O3 -mcpu=native -fopenmp-simd -pthread $< -o $@

# tile_sweep : single-thread tiled i-k-j with a runtime tile size (L1 / L2 experiment)
tile_sweep: tile_sweep.cpp bench_common.hpp
	$(CXX) -std=c++17 -O3 -mcpu=native -fopenmp-simd $< -o $@

# latency : pointer-chasing memory latency by working-set size
latency: latency.cpp
	$(CXX) -std=c++17 -O2 $< -o $@

clean:
	rm -f bench_naive matmul_fast matmul_threads tile_sweep latency
