// Memory latency by working-set size, measured by pointer chasing.
//
// A working set is a ring of 128-byte nodes (one M2 cache line each). Every node holds the
// address of the next node, so each load needs the previous load's result: the loads cannot
// overlap, and the time per step is the latency of one access.
//
//   chase_random        ring in random order  (defeats the hardware prefetcher)
//   chase_random_store  same, and every visited node is also written to (load + store)
//   chase_sequential    ring in address order (a stride the prefetcher can follow)
//
// usage: latency SEED     prints  variant,footprint_kb,seed,ns_per_access,checksum
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

struct alignas(128) Node {
  Node *next;
  uint64_t count;
  char pad[128 - sizeof(Node *) - sizeof(uint64_t)];
};
static_assert(sizeof(Node) == 128, "one node per cache line");

static Node *volatile g_sink; // keeps the compiler from deleting the chase

enum class Order { Random, Sequential };

static Node *build(size_t n, Order order, std::mt19937_64 &rng, Node *&raw) {
  raw = static_cast<Node *>(std::aligned_alloc(128, n * sizeof(Node)));
  std::vector<size_t> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  if (order == Order::Random) {
    // Sattolo's algorithm: a single cycle visiting every node exactly once.
    for (size_t i = n - 1; i > 0; i--)
      std::swap(perm[i], perm[std::uniform_int_distribution<size_t>(0, i - 1)(rng)]);
  }
  // Sequential: visit node 0, 1, 2, ... then wrap around. Random: follow the cycle in perm.
  std::vector<size_t> next(n);
  if (order == Order::Sequential) {
    for (size_t i = 0; i < n; i++)
      next[i] = (i + 1) % n;
  } else {
    for (size_t i = 0; i < n; i++)
      next[perm[i]] = perm[(i + 1) % n];
  }
  for (size_t i = 0; i < n; i++) {
    raw[i].next = &raw[next[i]];
    raw[i].count = 0;
  }
  return raw;
}

template <bool STORE> static Node *chase(Node *p, size_t steps) {
  for (size_t i = 0; i < steps; i++) {
    if (STORE)
      p->count += 1; // a store to the line we just loaded
    p = p->next;
  }
  return p;
}

// Average ns per step, repeating until about 100 ms has been spent.
template <bool STORE> static double ns_per_access(Node *start, size_t n) {
  Node *p = chase<STORE>(start, 2 * n); // warm up: touch every line twice
  size_t steps = std::max<size_t>(1000000, 2 * n);
  double total_ns = 0;
  size_t total_steps = 0;
  while (total_ns < 100e6) {
    auto t0 = std::chrono::steady_clock::now();
    p = chase<STORE>(p, steps);
    auto t1 = std::chrono::steady_clock::now();
    total_ns += std::chrono::duration<double, std::nano>(t1 - t0).count();
    total_steps += steps;
  }
  g_sink = p;
  return total_ns / (double)total_steps;
}

int main(int argc, char **argv) {
  const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1;
  std::mt19937_64 rng(seed);
  const std::vector<size_t> kbs = {4,    8,    16,   32,    64,    96,    128,   192,    256,
                                   512,  1024, 2048, 4096,  8192,  12288, 16384, 24576,  32768,
                                   65536, 131072, 262144, 524288};
  struct V { const char *name; Order order; bool store; };
  const V variants[] = {{"chase_random", Order::Random, false},
                        {"chase_random_store", Order::Random, true},
                        {"chase_sequential", Order::Sequential, false}};
  for (size_t kb : kbs) {
    const size_t n = kb * 1024 / sizeof(Node);
    for (const V &v : variants) {
      Node *raw = nullptr;
      build(n, v.order, rng, raw);
      double ns = v.store ? ns_per_access<true>(raw, n) : ns_per_access<false>(raw, n);
      std::printf("%s,%zu,%llu,%.4f,%llu\n", v.name, kb, (unsigned long long)seed, ns,
                  (unsigned long long)(uintptr_t)g_sink % 7);
      std::fflush(stdout);
      std::free(raw);
    }
  }
}
