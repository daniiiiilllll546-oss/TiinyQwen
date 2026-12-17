// Access the exact translation-unit-local batch projection used by forward_tail_block.
// Caller supplies preallocated output, as in project_into.
#include "tiinyqwen/core/topology.hpp"
#include <cstdlib>
namespace tiinyqwen {
static Result<void> bench_affinity(unsigned i){
    if(std::getenv("BENCH_INHERIT_MASK")) return {};
    return pin_compute(i);
}
}
#define pin_compute bench_affinity
#include "src/cpu_tail/cpu_tail_executor.cpp"
#undef pin_compute
#include "tiinyqwen/core/types.hpp"
#include "tiinyqwen/qsa/index_share_qsa_indexer.hpp"
#include "tiinyqwen/spec/candidate_selector.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>

using namespace tiinyqwen;
namespace {
using Clock = std::chrono::steady_clock;
using ns = std::chrono::nanoseconds;
std::ofstream csv;
std::mt19937 gen(127);
float draw() { return (int(gen() % 8193) - 4096) / 2048.f; }
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class T> T take_checked(Result<T> r) {
    if (!r.ok())
        throw std::runtime_error(r.error().message);
    return std::move(r.value());
}
void check_ok(Result<void> r) {
    if (!r.ok())
        throw std::runtime_error(r.error().message);
}
struct Samples {
    const char *name;
    size_t bytes;
    std::vector<long long> samples{};
    void add(Clock::time_point a, Clock::time_point b) {
        auto n = std::chrono::duration_cast<ns>(b - a).count();
        require(n > 0, "timer");
        csv << name << ',' << samples.size() + 1 << ',' << n << ',' << bytes << '\n';
        samples.push_back(n);
    }
    void report() {
        csv.flush();
        auto n = samples.size();
        auto rank = [n](int q) { return (q * n + 99) / 100 - 1; };
        std::sort(samples.begin(), samples.end());
        auto lat = [&](int q) { return samples[rank(q)]; };
        auto rate = [&](int q) { return double(bytes) / samples[n - 1 - rank(q)]; };
        std::printf("%s n=%zu bytes=%zu ", name, n, bytes);
        if (!bytes)
            std::printf("median_us=%.3f p99_us=%.3f\n", lat(50) / 1e3, lat(99) / 1e3);
        else
            std::printf("median_ms=%.6f p99_ms=%.6f median_GB/s=%.9f p99_GB/s=%.9f\n", lat(50) / 1e6,
                        lat(99) / 1e6, rate(50), rate(99));
        std::fflush(stdout);
    }
};
void selector_bench() {
    constexpr unsigned vocab = 248320, rank = 256;
    auto model = [] {
        std::vector<uint16_t> pred(vocab * rank), succ(vocab * rank);
        auto init = [] { return to_bf16(draw() / 8); };
        std::generate(pred.begin(), pred.end(), init);
        std::generate(succ.begin(), succ.end(), init);
        return take_checked(CandidateSelector::create(pred, succ, vocab, rank));
    }();
    std::array<int32_t, 7 * 16> ids;
    std::array<float, 7 * 16> logits;
    std::array<uint16_t, 7 * rank> gates;
    std::array<int32_t, 7> out;
    Samples s{"CandidateSelector_v248320_rank256_top16_steps7", 0};
    for (int i = -10; i < 1001; ++i) {
        auto anchor = gen() % vocab;
        for (auto &id : ids)
            id = gen() % vocab;
        for (auto &l : logits)
            l = draw();
        for (auto &g : gates)
            g = to_fp16(draw());
        out.fill(-1);
        auto start = Clock::now();
        model.select_path(anchor, ids, logits, gates, out, true);
        auto end = Clock::now();
        for (int p = 0; p < 7; ++p) {
            auto first = ids.begin() + 16 * p;
            require(std::find(first, first + 16, out[p]) != first + 16, "invalid lattice selection");
        }
        if (i >= 0)
            s.add(start, end);
    }
    s.report();
}
void scan_bench() {
    auto dev = create_mock_cpu_backend();
    check_ok(dev->init());
    QsaIndexerConfig cfg;
    cfg.local_ring_tokens = 0;
    auto idx = take_checked(IndexShareQsaIndexer::create(*dev, cfg));
    std::vector<uint16_t> keys(8 * cfg.head_dim * cfg.num_qsa_layers);
    std::vector<uint16_t> query(cfg.num_q_heads * cfg.head_dim * cfg.num_qsa_layers);
    std::array<uint16_t, 65536> bank;
    for (auto &k : bank)
        k = to_fp16(draw());
    for (unsigned pos = 0; pos < cfg.max_context_tokens; pos += 8) {
        for (auto &k : keys)
            k = bank[gen() & 65535];
        idx.stage_verify_raw_keys(keys, pos, 8);
        idx.commit_accepted_keys(pos, 8);
    }
    check_ok(idx.status());
    require(idx.committed_tokens() == 262144, "history length");
    size_t bytes = 0;
    for (unsigned l = 0; l < cfg.num_qsa_layers; ++l)
        bytes += idx.pooled_keys(l).size_bytes();
    require(bytes == 80 * 1024 * 1024, "pooled FP8 bytes");
    Samples s{"QSA_262144_local0_FP8_scan_top512_delta_plan", bytes};
    for (int i = -3; i < 101; ++i) {
        for (auto &q : query)
            q = to_fp16(draw());
        auto start = Clock::now();
        auto ops = idx.run_lookahead_scan_8x_a720(query, cfg.max_context_tokens);
        auto end = Clock::now();
        require(ops.ok() && ops.value().size() == 5120, "QSA plan");
        if (i >= 0)
            s.add(start, end);
    }
    s.report();
}
template <class Block> void matvec() {
    constexpr bool q8=std::is_same_v<Block,Q8Weight>;
    constexpr bool q2 = std::is_same_v<Block, block_q2_0x2_arm>;
    constexpr unsigned rows = 640, cols = 2560, experts = q2 ? 512 : 1;
    constexpr size_t blocks = rows * cols / (q8?32:128), bytes = blocks * sizeof(Block);
    auto packed = std::make_shared<Arena<Block>>(blocks * experts);
    for (auto &block : *packed) {
        for (auto &q : block.qs)
            q = gen();
        if constexpr(q8) block.scale=to_fp16(.125f);
        else if constexpr (q2)
            block.d0 = block.d1 = to_fp16(.125f);
        else
            std::fill_n(block.d, 4, to_fp16(.125f));
    }
    Weights w;
    w.mapping = std::shared_ptr<void>(packed, packed->data());
    const std::string name = "ffn_shexp";
    w.tensors[name] = Entry{"ffn", q2 ? 2u : q8?8u:4u, rows, cols, experts, 0, bytes * experts};
    Workers pool;
    pool.start();
    Batch xx[]={Batch(4,Vec(cols)),Batch(8,Vec(cols))};
    Batch yy[]={Batch(4,Vec(rows)),Batch(8,Vec(rows))};
    Samples records[]={{q8?"Q8_0_shared_B4":q2?"Q2_0_routed_B4":"Q4_0_shared_B4",bytes},
                       {q8?"Q8_0_shared_B8":q2?"Q2_0_routed_B8":"Q4_0_shared_B8",bytes}};
    double sum=0;
    for(int i=-3;i<(std::getenv("Q8_CHECK")?-2:101);++i) {
      // Interleave both widths and alternate their order to avoid drift.
      for(unsigned j=0;j<2;++j) {
        auto slot=(unsigned(i)&1)^j;
        unsigned B=slot?8:4;
        auto& x=xx[slot]; auto& y=yy[slot];
        auto& s=records[slot];
            for (auto &row : x)
                std::generate(row.begin(), row.end(), draw);
            int expert = q2 ? int(gen() % experts) : -1;
            auto start = Clock::now();
            project_into(pool, w, name, x, y, rows, expert);
            auto end = Clock::now();
            require(y.size() == B && y.front().size() == rows, "projection dimensions");
            for (const auto &row : y)
                sum = std::accumulate(row.begin(), row.end(), sum);
            if (i == -3) {
                float worst = 0;
                for (unsigned r = 0; r < rows; ++r)
                    for (unsigned b = 0; b < B; ++b) {
                        float ref = 0;
                        constexpr unsigned R = q8?1:q2 ? 2 : 4, K = q8?32:128 / R;
                        for (unsigned i = 0; i < cols / K; ++i) {
                            auto act =
                                quantize_q8(std::span<const float, 64>(x[b].data() + (i * K / 64) * 64, 64));
                            auto &block = (*packed)[(q2 ? expert : 0) * blocks + (r / R) * (cols / K) + i];
                            if constexpr(q8){
                                int dot=0;
                                for(int j=0;j<32;j++)dot+=block.qs[j]*act.qy[i%2*32+j];
                                ref+=dot*act.d_y*from_fp16(block.scale);
                            }else if constexpr (q2)
                                ref += dot_q2_ref(block, act)[r % 2] * act.d_y *
                                       from_fp16(r % 2 ? block.d1 : block.d0);
                            else
                                ref += dot_q4_ref(block, act, i % 2)[r % 4] * act.d_y *
                                       from_fp16(block.d[r % 4]);
                        }
                        worst = std::max(worst, std::abs(ref - y[b][r]));
                    }
                std::printf("%s scalar max_abs_error=%.9g\n", s.name, worst);
                require(worst < 1e-5, "matvec parity");
            }
            if (i >= 0)
                s.add(start, end);
        }
    }
    require(std::isfinite(sum) && sum != 0, "projection checksum");
    if(!std::getenv("Q8_CHECK"))for(auto& record:records) record.report();
}
} // namespace
int main() try {
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(std::getenv("SAMPLES") ? std::getenv("SAMPLES") : "validation/host/samples.csv");
    csv << "name,iteration,ns,bytes\n";
    check_ok(bench_affinity(0));
    std::printf("compute CPU set:");
    for (auto id : topology().compute)
        std::printf(" %u", id);
    std::puts("\nsteady_clock ns, nearest rank, latency and rate percentiles independent");
    std::puts("warmups: selector 10, QSA 3, each matvec 3. Random inputs excluded.");
    std::puts("QSA: 10 layers x 65536 x 128 FP8. No DMA. Matvec: 640x2560, one packed matrix per call, "
              "adaptive workers. Q2 random expert of 512, Q4 same shared matrix.");
    if(std::getenv("Q8_CHECK")){matvec<Q8Weight>();return 0;}
    if (!std::getenv("TAIL_ONLY")) {
        selector_bench();
        scan_bench();
    }
    matvec<block_q2_0x2_arm>();
    matvec<block_q4_0x4_arm>();
    matvec<Q8Weight>();
} catch (const std::exception &e) {
    std::fprintf(stderr, "audit failed: %s\n", e.what());
    return 1;
}
