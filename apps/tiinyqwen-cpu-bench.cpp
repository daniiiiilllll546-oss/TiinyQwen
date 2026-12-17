#include <fstream>
#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/cpu_tail/quant_blocks.hpp"
#include "tiinyqwen/qsa/index_share_qsa_indexer.hpp"
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

using namespace tiinyqwen;
namespace {
using Clock = std::chrono::steady_clock;
#ifdef __aarch64__
constexpr bool target = true;
#else
constexpr bool target = false;
#endif

template <class T> T take(Result<T> r) {
  if (!r.ok())
    throw std::runtime_error(r.error().message);
  return std::move(r.value());
}
void check(Result<void> r) {
  if (!r.ok())
    throw std::runtime_error(r.error().message);
}

double scan_ms() {
  auto device = create_mock_cpu_backend();
  check(device->init());
  QsaIndexerConfig cfg;
  cfg.local_ring_tokens = 0; // scan all 65,536 groups (80 MiB)
  auto qsa = take(IndexShareQsaIndexer::create(*device, cfg));
  std::vector<uint16_t> keys(8 * cfg.head_dim * cfg.num_qsa_layers);
  std::vector<uint16_t> query(cfg.num_q_heads * cfg.head_dim *
                              cfg.num_qsa_layers);
  std::mt19937 gen(231);
  auto sample = [&]() {
    return to_fp16(float(int(gen() % 8193) - 4096) / 2048.f);
  };
  std::generate(query.begin(), query.end(), sample);
  std::vector<uint16_t> bank(keys.size() * 256);
  std::generate(bank.begin(), bank.end(), sample);
  for (unsigned pos = 0; pos < cfg.max_context_tokens; pos += 8) {
    std::copy_n(bank.begin() + (gen() % 256) * keys.size(), keys.size(),
                keys.begin());
    keys[0] = sample();
    qsa.stage_verify_raw_keys(keys, pos, 8);
    qsa.commit_accepted_keys(pos, 8);
  }
  check(qsa.status());
  if (qsa.committed_tokens() != cfg.max_context_tokens)
    throw std::runtime_error("incomplete QSA history");
  std::vector<double> times;
  for (int i = 0; i < (target ? 11 : 3); ++i) {
    std::generate(query.begin(), query.end(), sample);
    auto start = Clock::now();
    auto ops =
        take(qsa.run_lookahead_scan_8x_a720(query, cfg.max_context_tokens));
    times.push_back(
        std::chrono::duration<double, std::milli>(Clock::now() - start)
            .count());
    if (i == 0 && ops.empty())
      throw std::runtime_error("QSA failed to select history");
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

template <class Block, int B> double bandwidth() {
  constexpr bool moe = std::is_same_v<Block, block_q2_0x2_arm>;
  constexpr size_t blocks_per_page = moe ? 2048 : 1024;
  constexpr size_t pages = target ? 2048 : 64;
  constexpr size_t workers = 8;
  std::vector<Block> data(pages * blocks_per_page);
  std::mt19937 gen(37);
  for (auto &w : data) {
    for (auto &x : w.qs)
      x = gen();
    if constexpr (moe)
      w.d0 = w.d1 = to_fp16(.125f);
    else
      std::fill_n(w.d, 4, to_fp16(.125f));
  }
  // Shuffled expert strips retain sequential access within each matrix.
  std::array<unsigned, pages> order{};
  std::iota(order.begin(), order.end(), 0);
  if constexpr (moe)
    std::shuffle(order.begin(), order.end(), gen);
  std::array<block_q8_0_s64, 40 * B> activations{};
  for (auto &a : activations) {
    for (auto &y : a.qy)
      y = static_cast<int>(gen() % 255) - 127;
    a.sum_qy = std::accumulate(a.qy, a.qy + 64, 0);
    a.d_y = .01f;
  }
  std::array<int64_t, workers> sums{};
  std::atomic<bool> failed = false;
  std::barrier sync(workers);
  constexpr int repeats = target ? 7 : 1;
  std::array<double, repeats> seconds{};
  auto run = [&](unsigned id) {
    if (!pin_compute(id).ok())
      failed = true;
    for (int iter = 0; iter < repeats; ++iter) {
      int64_t total = 0;
      sync.arrive_and_wait();
      auto start = Clock::now();
      if (!failed) {
        for (size_t p = id; p < pages; p += workers) {
          const Block *rows = data.data() + order[p] * blocks_per_page;
          for (size_t i = 0; i < blocks_per_page; ++i) {
            std::array<std::conditional_t<moe, Dot2, Dot4>, B> dots;
            const size_t j = moe ? i : i / 2;
            auto y = std::span(activations).subspan((j % 40) * B, B);
            if constexpr (moe)
              dot_q2(rows[i], y, dots);
            else
              dot_q4(rows[i], y, dots, i % 2);
            for (auto &dot : dots)
              total += std::accumulate(dot.begin(), dot.end(), 0);
          }
        }
      }
      sums[id] = total;
      sync.arrive_and_wait();
      if (!id)
        seconds[iter] =
            std::chrono::duration<double>(Clock::now() - start).count();
    }
  };
  {
    std::vector<std::jthread> pool;
    try {
      for (unsigned id = 1; id < workers; ++id)
        pool.emplace_back(run, id);
    } catch (...) {
      failed = true;
      // Release any workers already waiting for their first trial.
      for (size_t id = pool.size(); id < workers; ++id)
        sync.arrive_and_drop();
      throw;
    }
    run(0);
  }
  if (failed)
    throw std::runtime_error("failed to pin A720 benchmark workers");
  std::sort(seconds.begin(), seconds.end());
  std::cout << (moe ? "Q2_0x2 MoE" : "Q4_0x4 dense") << " B=" << B
            << " checksum="
            << std::accumulate(sums.begin(), sums.end(), int64_t{}) << " ";
  return data.size() * sizeof(Block) / 1e9 / seconds[repeats / 2];
}
template <class Block, int B> bool gate(double threshold) {
  const auto gbps = bandwidth<Block, B>();
  std::cout << gbps << " GB/s, minimum " << threshold << " GB/s\n";
  return gbps >= threshold;
}
} // namespace
int main() try {
  std::cout << "Compiler " << __VERSION__ << " flags " << TIINY_BUILD_FLAGS << '\n';
  std::ifstream cpu("/proc/cpuinfo");
  for (std::string line; std::getline(cpu,line);)
    if (line.starts_with("flags") || line.starts_with("Features")) {
      std::cout << line << '\n';
      break;
    }
  check(enforce_host_limit());
  check(pin_compute(0));
  if (!target)
    std::cout
        << "Portable CPU diagnostics only. A720 performance gates disabled.\n";
  bool pass = gate<block_q2_0x2_arm, 4>(32.5);
  pass &= gate<block_q2_0x2_arm, 8>(32.5);
  pass &= gate<block_q4_0x4_arm, 4>(34);
  pass &= gate<block_q4_0x4_arm, 8>(34);
  double ms = scan_ms();
  std::cout << "QSA 256K, 10 layers, 80 MiB median " << ms
            << " ms, maximum 2.50 ms\n";
  return target && (!pass || ms > 2.50) ? 1 : 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 2;
}
