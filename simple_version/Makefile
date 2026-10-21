# bench_naive : naive i-j-k / i-k-j, auto-vectorization OFF
# matmul_fast : i-k-j with vectorization + OpenMP (needs `brew install libomp`)
CXX      ?= clang++
LIBOMP   := $(shell brew --prefix libomp 2>/dev/null)
OMPFLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP)/include -L$(LIBOMP)/lib -lomp

all: bench_naive matmul_fast

bench_naive: bench_naive.cpp bench_common.hpp
	$(CXX) -std=c++17 -O2 -fno-vectorize -fno-slp-vectorize $< -o $@

matmul_fast: matmul_fast.cpp bench_common.hpp
	$(CXX) -std=c++17 -O3 -mcpu=native $(OMPFLAGS) $< -o $@

clean:
	rm -f bench_naive matmul_fast
