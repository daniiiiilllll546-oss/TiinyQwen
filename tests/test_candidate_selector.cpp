#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/core/types.hpp"
#include "tiinyqwen/spec/candidate_selector.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <unistd.h>

using namespace tiinyqwen;
namespace {
constexpr unsigned steps = 7, k = 16, rank = 256;
using Ids = std::array<int32_t, steps * k>;
using Unary = std::array<float, steps * k>;
using Gates = std::array<uint16_t, steps * rank>;
using Path = std::array<int32_t, steps>;

void test_loader() {
    char path[] = "/tmp/tiinyqwen-selector-XXXXXX";
    const auto fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    auto load = [&](std::string_view contents) {
        std::ofstream(path) << contents;
        return load_drafter_config(path);
    };
    auto cfg =
        load(R"({"dflash_config":{"mask_token_id":248077,"target_layer_ids":[5,15,25,35,45]}})");
    assert(cfg.ok() && cfg.value().mask_token_id == 248077 && cfg.value().tap_four_stream_mean);
    cfg = load(R"({"architectures":["DSpineDraftModel"], "block_size":16, "sliding_window":8192,
          "dflash_config":{"mask_token_id":248070, "target_layer_ids":[1,16,31,46,61]}})");
    assert(cfg.ok() && cfg.value().mask_token_id == 248070 && cfg.value().block_size == 8);
    assert(cfg.value().sliding_window == 8192 && cfg.value().target_layer_ids.back() == 61);
    assert(!cfg.value().tap_four_stream_mean && cfg.value().selector_rank == 0);
    cfg = load(R"({"mask_token_id":1, "dflash_config":{"mask_token_id":124}})");
    assert(cfg.ok() && cfg.value().mask_token_id == 124);
    assert(!load(R"({"dflash_config":{"mask_token_id":-2}})").ok());
    assert(!load(R"({"dflash_config":{"mask_token_id":248320}})").ok());
    assert(!load(R"({"dflash_config":{"mask_token_id":2.5}})").ok());
    assert(!load(R"({"dflash_config":{}})").ok());
    assert(!load("{").ok());
    std::remove(path);
    assert(load_drafter_config(path).error().code == ErrCode::IoError);
}

void test_nonlocal() {
    std::array<uint16_t, 4> pred{0, 0, to_bf16(10), 0};
    std::array<uint16_t, 4> succ{0, 0, 0, to_bf16(1)};
    auto selector = CandidateSelector::create(pred, succ, 4, 1);
    assert(selector.ok());
    assert(!CandidateSelector::create(pred, succ, 3, 1).ok());
    // Locally preferred token 1 has no outgoing bonus. Token 2 enables 2 -> 3.
    Ids ids{};
    ids[0] = 1;
    ids[1] = 2;
    ids[k] = 3;
    Unary logits{};
    logits[0] = 1;
    std::array<uint16_t, steps> gates{};
    gates[1] = to_fp16(0.5f);
    Path result{};
    selector.value().select_path(0, ids, logits, gates, result);
    assert((result == Path{2, 3, 0, 0, 0, 0, 0}));
    selector.value().select_path(0, ids, logits, gates, result, false);
    assert((result == Path{1, 3, 0, 0, 0, 0, 0}));
    result.fill(-1);
    ids.back() = 4;
    selector.value().select_path(0, ids, logits, gates, result);
    assert(std::all_of(result.begin(), result.end(), [](auto v) { return v == -1; }));
}

// Independent backward FP64 recurrence. Track each optimal suffix explicitly.
Path reference(int32_t anchor, const Ids &ids, const Unary &logits, const Gates &gates,
               const std::vector<double> &a, const std::vector<double> &b) {
    struct Suffix {
        Path tokens{};
        double score{};
    };
    std::array<Suffix, k> next{}, here{};
    for (int t = steps - 1; t >= 0; --t) {
        for (unsigned p = 0; p < (t ? k : 1); ++p) {
            unsigned prev = t ? ids[(t - 1) * k + p] : anchor;
            double best = -std::numeric_limits<double>::infinity();
            double gated[rank];
            for (unsigned r = 0; r < rank; ++r)
                gated[r] = a[prev * rank + r] * from_fp16(gates[t * rank + r]);
            for (unsigned c = 0; c < k; ++c) {
                unsigned i = t * k + c;
                const auto *row = b.data() + size_t(ids[i]) * rank;
                double dot = 0;
                for (unsigned r = 0; r < rank; ++r)
                    dot += gated[r] * row[r];
                const auto candidate = dot + logits[i] + next[c].score;
                if (candidate > best) {
                    best = candidate;
                    here[p] = next[c];
                    here[p].tokens[t] = ids[i];
                    here[p].score = best;
                }
            }
        }
        next = here;
    }
    return next[0].tokens;
}
} // namespace

int main() {
    assert(pin_compute(0).ok());
    test_loader();
    test_nonlocal();
#if defined(__aarch64__) && !defined(TIINY_SANITIZED)
    constexpr int vocab = 248320;
#else
    constexpr int vocab = 1024;
#endif
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal;
    auto random_token = [&]() { return std::uniform_int_distribution<int>(0, vocab - 1)(rng); };
    std::vector<uint16_t> pred(vocab * rank), succ(vocab * rank);
    std::vector<double> a(pred.size()), b(succ.size());
    for (size_t i = 0; i < a.size(); ++i) {
        pred[i] = to_bf16(normal(rng) * 0.25f);
        succ[i] = to_bf16(normal(rng) * 0.25f);
        a[i] = from_bf16(pred[i]);
        b[i] = from_bf16(succ[i]);
    }
    auto selector = CandidateSelector::create(pred, succ, vocab, rank);
    assert(selector.ok());
    std::array<double, 1000> times{};
    Ids ids;
    Unary logits;
    Gates gates;
    Path result{};
    for (double &elapsed : times) {
        const auto anchor = random_token();
        for (auto &id : ids)
            id = random_token();
        for (auto &logit : logits)
            logit = normal(rng);
        for (auto &gate : gates)
            gate = to_fp16(normal(rng));
        using clock = std::chrono::steady_clock;
        const auto start = clock::now();
        selector.value().select_path(anchor, ids, logits, gates, result);
        elapsed = std::chrono::duration<double, std::micro>(clock::now() - start).count();
        assert(result == reference(anchor, ids, logits, gates, a, b));
    }
    std::sort(times.begin(), times.end());
    const auto median = 0.5 * (times[499] + times[500]);
    std::fprintf(stderr, "CandidateSelector 1000/1000 exact, median %.3f us\n", median);
#if defined(__aarch64__) && !defined(TIINY_SANITIZED)
    assert(median < 15.0);
#endif
}
