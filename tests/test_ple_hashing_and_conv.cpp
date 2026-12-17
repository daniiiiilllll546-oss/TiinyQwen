#include "tiinyqwen/core/types.hpp"
#include "tiinyqwen/ple/ple_table_store.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <unistd.h>

using namespace tiinyqwen;
namespace {
using Rows = std::array<uint64_t, 16>;

void test_hashes() {
    constexpr std::array<uint64_t, 3> expected{23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    assert(PleTableStore::derive_splitmix64_multipliers(1234, 0, 248320) == expected);
    auto small = PleTableStore::create_index({});
    assert(small.ok());
    assert(small.value().padded_total_rows() == 160003584);
    Rows image_eos{2367000,  16458577, 20067499,  39013874,  47593949,  55808736,  63302398,  78641587,
                   83066803, 91131648, 100025903, 111224212, 124040441, 139519072, 141671635, 154476692};
    Rows rows, other;
    small.value().compute_token_rows(248057, 248044, 42, rows);
    assert(rows == image_eos);
    small.value().compute_token_rows(248056, 248044, 248044, rows);
    assert(rows == image_eos);
    small.value().compute_token_rows(42, 248057, 248056, rows);
    small.value().compute_token_rows(42, 248056, 248057, other);
    assert(rows == other);
    small.value().compute_token_rows(42, 248056, 248044, other);
    for (size_t i = 0; i < 16; ++i)
        assert((rows[i] == other[i]) == (i < 8));

    PleConfig cfg;
    cfg.ngram_vocab_size_base = 20000000;
    cfg.pad_multiple = 128;
    cfg.head_dim = 160;
    auto large = PleTableStore::create_index(cfg);
    assert(large.ok());
    assert(large.value().padded_total_rows() == 320001536);
    Rows golden{7985738,   35934216,  49908835,  65473715,  90244035,  111834265, 124219625, 147400272,
                173653724, 196921466, 204067590, 221630969, 253266085, 264901156, 288779696, 308171771};
    large.value().compute_token_rows(42, 31, 9, rows);
    assert(golden == rows);
    cfg.num_heads = 17;
    assert(!PleTableStore::create_index(cfg).ok());
}

// Use sparse shards to exercise physical offsets beyond 4 GiB and crossing
// 4096-byte boundaries without materializing the full 11.5 GB IQ4_NL table.
void test_gather() {
    char dir[] = "/tmp/tiiny-ple-XXXXXX";
    assert(::mkdtemp(dir));
    PleConfig cfg;
    cfg.num_shards = 2;
    cfg.lru_cache_rows = 16;
    constexpr uint64_t rows_per_shard = 160003584 / 2;
    constexpr size_t row_bytes = 72;
    const auto index = PleTableStore::create_index(cfg);
    assert(index.ok());
    Rows ids;
    index.value().compute_token_rows(16, 31, 9, ids);
    assert(std::any_of(ids.begin(), ids.end(), [](auto id) {
        return ((id % rows_per_shard) * row_bytes) % 4096 + row_bytes > 4096;
    }));
    for (size_t s = 0; s < 2; ++s) {
        const auto path = std::filesystem::path(dir) / (std::to_string(s) + ".bin");
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        assert(fd >= 0);
        assert(::ftruncate(fd, rows_per_shard * row_bytes) == 0);
        for (size_t h = 0; h < 16; ++h) {
            if (ids[h] / rows_per_shard != s)
                continue;
            std::array<uint8_t, row_bytes> row;
            row.fill(0xf1);
            for (size_t b = 0; b < 4; ++b) {
                const auto scale = to_fp16(static_cast<float>(h + 1 + b));
                std::memcpy(row.data() + b * 18, &scale, sizeof(scale));
            }
            const auto offset = (ids[h] % rows_per_shard) * row_bytes;
            assert(::pwrite(fd, row.data(), row.size(), offset) == row_bytes);
        }
        assert(::close(fd) == 0);
    }
    for (bool direct : {true, false}) {
        cfg.use_direct_io = direct;
        auto store = PleTableStore::open(dir, cfg);
        assert(store.ok());
        std::array<int32_t, 1> input{16};
        std::array<uint16_t, 16 * 128> out;
        for (int rep = 0; rep < 2; ++rep) {
            out.fill(0);
            assert(store.value().gather_batch_fp16(input, {9, 31}, out).ok());
            for (size_t j = 0; j < out.size(); ++j) {
                const float scale = static_cast<float>(j / 128 + 1 + (j / 32) % 4);
                assert(out[j] == to_fp16(scale * (j % 32 < 16 ? -104 : 113)));
            }
        }
        std::array<int32_t, 2> pair{31, 16};
        std::array<uint16_t, 2 * 16 * 128> batch;
        assert(store.value().gather_batch_fp16(pair, {42, 9}, batch).ok());
        assert(std::equal(out.begin(), out.end(), batch.begin() + 16 * 128));
        assert(!store.value().gather_batch_fp16(pair, {31, 2}, out).ok());
        input[0] = -1;
        assert(!store.value().gather_batch_fp16(input, {31, 2}, out).ok());
    }
    cfg.storage_dtype = DType::Q4_0;
    std::array<float, 128> original;
    for (int i = 0; i < 128; ++i)
        original[i] = (i % 16 - 8) * .25f;
    std::array<uint8_t, 72> packed;
    assert(PleTableStore::encode_q4(original, packed).ok());
    assert(!PleTableStore::encode_q4(std::span(original).first(31), packed).ok());
    for (unsigned i = 0; i < 2; ++i) {
        auto path = std::filesystem::path(dir) / (std::to_string(i) + ".bin");
        int fd = open(path.c_str(), O_WRONLY);
        assert(fd >= 0);
        for (auto id : ids)
            if (id / rows_per_shard == i)
                assert(pwrite(fd, packed.data(), 72, (id % rows_per_shard) * 72) == 72);
        close(fd);
    }
    for (bool mapped : {false, true}) {
        cfg.use_direct_io = true;
        cfg.use_mmap = mapped;
        auto table = PleTableStore::open(dir, cfg);
        assert(table.ok());
        Rows hashed;
        table.value().compute_token_rows(16, 31, 9, hashed);
        assert(hashed == ids);
        std::array<uint16_t, 16 * 128> out;
        assert(table.value().gather_batch_fp16(std::array{16}, {9, 31}, out).ok());
        for (unsigned j = 0; j < out.size(); ++j)
            assert(from_fp16(out[j]) == original[j % 128]);
    }
    std::filesystem::remove_all(dir);
}

void test_convolution() {
    constexpr size_t width = 4 * 11;
    constexpr uint32_t B = 8;
    std::array<float, (9 + B) * width> all;
    std::array<float, 4 * width> taps;
    std::array<float, B * width> output;
    for (size_t i = 0; i < all.size(); ++i)
        all[i] = std::sin(i * 0.17f);
    for (size_t i = 0; i < taps.size(); ++i)
        taps[i] = std::cos(i * 0.053f);
    const auto current = std::span(all).last<B * width>();
    for (const bool folded : {true, false}) {
        for (uint32_t commit = 0; commit <= B; ++commit) {
            std::array<float, 9 * width> history;
            std::copy_n(all.begin(), history.size(), history.begin());
            assert(ple_conv4_silu(history, current, taps, B, output, folded, commit).ok());
            for (size_t i = 0; i < output.size(); ++i) {
                double acc = 0;
                for (int lag = 0; lag < 4; ++lag) {
                    acc += double(all[(9 - 3 * lag) * width + i]) * taps[(3 - lag) * width + i % width];
                }
                const double ref = acc / (1 + std::exp(-acc)) * (folded ? 1. / 16 : 1.);
                assert(std::abs(output[i] - ref) < 1e-6);
            }
            assert(std::equal(history.begin(), history.end(), all.begin() + commit * width));
            assert(!ple_conv4_silu(history, current, taps, B, output, folded, B + 1).ok());
        }
    }
}
} // namespace

int main() {
    test_hashes();
    test_gather();
    test_convolution();
}
