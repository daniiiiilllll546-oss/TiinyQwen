#include "tiinyqwen/cache/hybrid_radix_cache.hpp"
#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/core/types.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <unistd.h>

namespace {
using namespace tiinyqwen;
using Clock = std::chrono::steady_clock;
using ns = std::chrono::nanoseconds;

template <class T> T check(Result<T> value) {
    if (!value.ok())
        throw std::runtime_error(value.error().message +
                                 " status=" + std::to_string(value.error().vendor_status));
    if constexpr (!std::is_void_v<T>)
        return std::move(value.value());
}
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
void summarize(const char *label, std::vector<long long> samples) {
    std::sort(samples.begin(), samples.end());
    auto q = [&](int p) { return samples.at((p * samples.size() + 99) / 100 - 1); };
    std::cout << label << " n=" << samples.size() << " median_ns=" << q(50) << " p99_ns=" << q(99)
              << " min_ns=" << samples.front() << " max_ns=" << samples.back() << '\n';
}
std::string lock_status() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line))
        if (line.starts_with("VmLck:"))
            return line;
    return "VmLck unavailable";
}
} // namespace

int main(int argc, char **argv) try {
    using namespace tiinyqwen;
    const unsigned samples = argc == 2 ? std::stoul(argv[1]) : 101;
    require(samples >= 1 && samples <= 1000, "samples out of bounds");
    const unsigned warmups = samples == 1 ? 0 : 3;
    check(pin_compute(0));
    auto d = create_mock_cpu_backend();
    check(d->init());
    auto stream = check(d->create_stream());

    // 32K prefix with Qwen4 GDN, QSA and four-stream residual sizes.
    constexpr unsigned count = 32768;
    auto ring = check(GdnRollbackRing::create(*d, {}));
    auto keys = check(IndexShareQsaIndexer::create(*d, {}));
    std::vector<uint16_t> residual(4 * 2048);
    // Radix serializes drafter KV, not the trunk's external KV archive.
    // 5 draft layers x 2048-window x K&V x 2 KV heads x 128 channels x FP16.
    constexpr size_t kv_size = 5ULL * 2048 * 2 * 2 * 128 * sizeof(uint16_t);
    auto kv = check(d->alloc_device_buffer(kv_size));
    std::vector<int32_t> tokens(count);
    std::vector<std::byte> state(ring.slot_byte_size()), draft(kv_size);
    std::mt19937 gen(1234);
    for (auto &t : tokens)
        t = gen() % 248044;
    for (auto &r : residual)
        r = to_bf16(float(int(gen() % 8193) - 4096) / 2048);
    for (auto &b : state)
        b = std::byte(gen() & 255);
    for (auto &b : draft)
        b = std::byte(gen() & 255);
    check(ring.restore_into_slot0(*d, state, stream));
    check(d->copy_h2d(kv, 0, draft));

    std::array<uint16_t, 8 * 10 * 128> projected;
    for (unsigned pos = 0; pos < count; pos += 8) {
        for (auto &k : projected)
            k = to_fp16(float(int(gen() % 8193) - 4096) / 2048);
        keys.stage_verify_raw_keys(projected, pos, 8);
        keys.commit_accepted_keys(pos, 8);
        check(keys.status());
    }
    const auto key_snapshot = check(keys.snapshot());
    const size_t data_bytes = state.size() + kv_size + residual.size() * 2 + key_snapshot.size();
    const size_t padded = (data_bytes + 4095) & ~size_t{4095};
    std::cout << "backend=" << d->backend_name() << " prefix_tokens=" << count << " blocks=" << count / 256
              << " gdn_conv_ple_B=" << state.size() << " draft_kv_B=" << kv_size
              << " residual_B=" << residual.size() * 2 << " qsa_snapshot_B=" << key_snapshot.size()
              << " raw_B=" << data_bytes << " aligned_B=" << padded << '\n'
              << "clock=steady_clock percentile=nearest-rank warmups_per_tier=" << warmups << std::endl;
    std::ofstream csv(samples == 1 ? "validation/cache/smoke.csv" : "validation/cache/samples.csv");
    require(csv.good(), "sample file");
    csv << "tier,sample,insert_ns,restore_ns,roundtrip_ns\n";
    std::vector<std::byte> state_out(state.size()), draft_out(draft.size());
    for (bool disk : {false, true}) {
        auto cache =
            check(HybridRadixCache::create(*d, {0, disk ? 0 : padded, disk ? padded : 0, "validation/cache"}));
        auto save = [&] { check(cache.insert_turn_checkpoint(*d, tokens, ring, kv, residual, keys, 12345)); };
        if (!disk) {
            save();
            std::cout << "L2 stored_B=" << cache.stats().l2_pinned_bytes << " " << lock_status() << std::endl;
        }
        std::vector<long long> restore, insert, roundtrip;
        for (unsigned i = 0; i < samples + warmups; ++i) {
            auto a = Clock::now();
            if (disk)
                save();
            auto b = Clock::now();
            // Dirty every destination outside the timed regions.
            check(d->memset_device(ring.slot_buffer(0), 0xA5, state.size()));
            check(d->memset_device(kv, 0x5A, draft.size()));
            keys.reset();
            auto c = Clock::now();
            auto hit = check(cache.match_and_restore(*d, tokens, ring, keys, kv, stream));
            auto e = Clock::now();
            require(hit.restored_ckpt_tokens == count && hit.matched_kv_tokens == count &&
                        hit.restored_anchor_token == 12345 &&
                        hit.restored_ple_prev2[0] == tokens[count - 2] &&
                        hit.restored_ple_prev2[1] == tokens.back() && ring.active_slot() == 0,
                    "prefix mismatch");
            require(cache.stats().l2_pinned_bytes == (disk ? 0 : padded) &&
                        cache.stats().l3_bytes == (disk ? padded : 0),
                    "wrong cache tier");
            check(ring.snapshot_active_slot(*d, state_out, stream));
            check(d->copy_d2h(draft_out, kv, 0));
            require(state_out == state && draft_out == draft && check(keys.snapshot()) == key_snapshot &&
                        std::ranges::equal(cache.restored_anchor_wide_residual_bf16(), residual),
                    "restore mismatch");
            if (i < warmups)
                continue;
            const auto rd = std::chrono::duration_cast<ns>(e - c).count();
            const auto wr = std::chrono::duration_cast<ns>(b - a).count();
            restore.push_back(rd);
            if (disk) {
                insert.push_back(wr);
                roundtrip.push_back(wr + rd);
                csv << "L3," << i - warmups + 1 << ',' << wr << ',' << rd << ',' << wr + rd << '\n';
            } else
                csv << "L2," << i - warmups + 1 << ",," << rd << ",\n";
        }
        summarize(disk ? "L3_restore" : "L2_restore", restore);
        if (disk) {
            summarize("L3_insert", insert);
            summarize("L3_insert_plus_restore", roundtrip);
            const auto stat = cache.stats();
            require(stat.io_uring_transfers + stat.direct_fallback_transfers == 2 * (samples + warmups),
                    "wrong transfer count");
            std::cout << "L3 O_DIRECT stored_B=" << stat.l3_bytes
                      << " io_uring_transfers=" << stat.io_uring_transfers
                      << " direct_fallback_transfers=" << stat.direct_fallback_transfers
                      << " (includes warmups)\n";
        }
        std::cout << (disk ? "L3" : "L2") << " full_restore_verifications=" << samples + warmups
                  << " mismatches=0" << std::endl;
        csv.flush();
        require(csv.good(), "writing samples");
    }
    check(d->free_buffer(kv));
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
