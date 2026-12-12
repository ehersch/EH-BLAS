// Replays the memory accesses of each matmul loop order through a two-level cache model and counts
// the cache lines fetched, to get "multiply-adds per cache line fetched".
//
// Model (an idealization): 128-byte lines, 4-byte ints. L1 = 128 KB (1024 lines), L2 = 16 MB
// (131072 lines), both fully associative with LRU replacement; an access that misses L1 looks in L2,
// and a miss there is a fetch from main memory. No prefetching, no write-back traffic.
// Accesses follow the code a compiler would emit: values reused in the innermost loop (the A element
// in i-k-j, the running sum in i-j-k) are held in registers and touched in memory once.
//
// usage: cache_sim VARIANT N [ASSOC]   VARIANT in: ijk ikj ijkt ikj_tiled
//        ASSOC = ways per set for L1 (0 = fully associative; default 0). L2 is always fully associative.
// prints: variant,n,assoc,macs,l1_lines,l2_lines    for one steady-state unit of work
// (one row of C for the untiled variants, one 64-row block of C for ikj_tiled)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct LRU {
  size_t cap;
  std::unordered_map<uint64_t, int> where;
  std::vector<uint64_t> tag;
  std::vector<int> prev, next;
  int head = -1, tail = -1; // head = most recently used
  explicit LRU(size_t c) : cap(c) {
    where.reserve(c * 2);
    tag.reserve(c); prev.reserve(c); next.reserve(c);
  }
  void unlink(int i) {
    if (prev[i] >= 0) next[prev[i]] = next[i]; else head = next[i];
    if (next[i] >= 0) prev[next[i]] = prev[i]; else tail = prev[i];
  }
  void push_front(int i) {
    prev[i] = -1; next[i] = head;
    if (head >= 0) prev[head] = i;
    head = i;
    if (tail < 0) tail = i;
  }
  bool touch(uint64_t line) { // true on hit
    auto it = where.find(line);
    if (it != where.end()) {
      int i = it->second;
      if (i != head) { unlink(i); push_front(i); }
      return true;
    }
    int i;
    if (tag.size() < cap) {
      i = (int)tag.size();
      tag.push_back(line); prev.push_back(-1); next.push_back(-1);
    } else { // evict the least recently used
      i = tail;
      where.erase(tag[i]);
      unlink(i);
      tag[i] = line;
    }
    where[line] = i;
    push_front(i);
    return false;
  }
};

// Set-associative LRU cache: `ways` lines per set, set = line number mod sets.
struct SetAssoc {
  size_t sets, ways;
  std::vector<uint64_t> tag;   // sets * ways
  std::vector<uint64_t> age;   // last-use stamp, 0 = empty
  uint64_t clock = 0;
  SetAssoc(size_t lines, size_t w) : sets(lines / w), ways(w), tag(lines, 0), age(lines, 0) {}
  bool touch(uint64_t line) {
    const size_t base = (line % sets) * ways;
    size_t victim = base;
    for (size_t i = base; i < base + ways; i++) {
      if (age[i] != 0 && tag[i] == line) { age[i] = ++clock; return true; }
      if (age[i] < age[victim]) victim = i;
    }
    tag[victim] = line; age[victim] = ++clock;
    return false;
  }
};

struct Hier {
  size_t assoc;                // 0 = fully associative L1, otherwise ways per set
  LRU l1f{1024};
  SetAssoc l1s;
  LRU l2{131072};
  uint64_t l1_lines = 0, l2_lines = 0, macs = 0;
  explicit Hier(size_t a) : assoc(a), l1s(1024, a ? a : 1) {}
  bool l1_touch(uint64_t line) { return assoc ? l1s.touch(line) : l1f.touch(line); }
  void access(uint64_t byte_addr) {
    uint64_t line = byte_addr >> 7;
    if (!l1_touch(line)) {
      l1_lines++;
      if (!l2.touch(line)) l2_lines++;
    }
  }
};

// disjoint address ranges for the matrices
static const uint64_t BASE_A = 0, BASE_B = 1ull << 34, BASE_C = 2ull << 34, BASE_BT = 3ull << 34;

int main(int argc, char **argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s ijk|ikj|ijkt|ikj_tiled N\n", argv[0]); return 1; }
  const std::string v = argv[1];
  const uint64_t n = std::strtoull(argv[2], nullptr, 10);
  const size_t assoc = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 0;
  Hier h(assoc);
  auto A = [&](uint64_t i, uint64_t k) { return BASE_A + (i * n + k) * 4; };
  auto B = [&](uint64_t k, uint64_t j) { return BASE_B + (k * n + j) * 4; };
  auto BT = [&](uint64_t j, uint64_t k) { return BASE_BT + (j * n + k) * 4; };
  auto C = [&](uint64_t i, uint64_t j) { return BASE_C + (i * n + j) * 4; };

  uint64_t base_l1 = 0, base_l2 = 0, base_macs = 0;
  auto mark = [&] { base_l1 = h.l1_lines; base_l2 = h.l2_lines; base_macs = h.macs; };

  if (v == "ijk" || v == "ijkt") {
    const int rows = 3; // rows 0 and 1 warm the caches; row 2 is measured
    for (uint64_t i = 0; i < (uint64_t)rows; i++) {
      if (i == (uint64_t)rows - 1) mark();
      for (uint64_t j = 0; j < n; j++) {
        for (uint64_t k = 0; k < n; k++) {
          h.access(A(i, k));
          h.access(v == "ijk" ? B(k, j) : BT(j, k));
          h.macs++;
        }
        h.access(C(i, j));
      }
    }
  } else if (v == "ikj") {
    const int rows = 3;
    for (uint64_t i = 0; i < (uint64_t)rows; i++) {
      if (i == (uint64_t)rows - 1) mark();
      for (uint64_t k = 0; k < n; k++) {
        h.access(A(i, k));
        for (uint64_t j = 0; j < n; j++) {
          h.access(B(k, j));
          h.access(C(i, j));
          h.macs++;
        }
      }
    }
  } else if (v == "ikj_tiled") {
    const uint64_t IB = 64, KB = 64, JB = 256;
    const int blocks = 2; // block 0 warms the caches; block 1 is measured
    for (int blk = 0; blk < blocks; blk++) {
      if (blk == blocks - 1) mark();
      const uint64_t ib = (uint64_t)blk * IB, iend = std::min(ib + IB, n);
      for (uint64_t kb = 0; kb < n; kb += KB) {
        for (uint64_t jb = 0; jb < n; jb += JB) {
          for (uint64_t i = ib; i < iend; i++) {
            for (uint64_t k = kb; k < std::min(kb + KB, n); k++) {
              h.access(A(i, k));
              for (uint64_t j = jb; j < std::min(jb + JB, n); j++) {
                h.access(B(k, j));
                h.access(C(i, j));
                h.macs++;
              }
            }
          }
        }
      }
    }
  } else {
    std::fprintf(stderr, "unknown variant %s\n", v.c_str());
    return 1;
  }
  std::printf("%s,%llu,%zu,%llu,%llu,%llu\n", v.c_str(), (unsigned long long)n, assoc,
              (unsigned long long)(h.macs - base_macs), (unsigned long long)(h.l1_lines - base_l1),
              (unsigned long long)(h.l2_lines - base_l2));
}
