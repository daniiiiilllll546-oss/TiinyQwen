#include <utility>
#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/core/direct_queue.hpp"
#include <condition_variable>
#include <thread>
#include <cmath>
#include "tiinyqwen/ple/ple_table_store.hpp"
#include "tiinyqwen/core/types.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <list>
#include <mutex>
#include <numeric>
#include <unordered_map>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tiinyqwen {
namespace {
namespace fs = std::filesystem;
constexpr size_t kAlign = 4096;
constexpr size_t kMaxLruRows = 1U << 20;
constexpr std::array<int8_t, 16> kIQ4 = {-127, -104, -83, -65, -49, -35, -22, -10,
                                         1,    13,   25,  38,  53,  69,  89,  113};

Error io_error(std::string message, int code = errno) {
    return Error{ErrCode::IoError, code, std::move(message)};
}

constexpr uint64_t align_up(uint64_t value, uint64_t multiple) {
    return ((value + multiple - 1) / multiple) * multiple;
}

void decode_row(const uint8_t *src, DType dtype, std::span<uint16_t> dst) {
    static_assert(std::endian::native == std::endian::little);
    if (dtype == DType::FP16) {
        std::memcpy(dst.data(), src, dst.size_bytes());
    } else if (dtype == DType::Q8_0) {
        for(size_t j=0;j<dst.size();j+=32,src+=34){
            uint16_t bits;
            std::memcpy(&bits,src,2);
            const float scale=from_fp16(bits);
            for(unsigned k=0;k<32;++k) dst[j+k]=to_fp16(scale*std::bit_cast<int8_t>(src[k+2]));
        }
    } else if (dtype == DType::BF16) {
        for (auto &value : dst) {
            uint16_t bits;
            std::memcpy(&bits, src, 2);
            value = to_fp16(from_bf16(bits));
            src += 2;
        }
    } else {
        for (size_t j = 0; j < dst.size(); j += 32, src += 18) {
            uint16_t bits;
            std::memcpy(&bits, src, 2);
            const float scale = from_fp16(bits);
            for (size_t i = 0; i < 16; ++i) {
                const auto packed = src[2 + i];
                dst[j + i] = to_fp16(scale * (dtype == DType::Q4_0 ? (packed & 15) - 8 : kIQ4[packed & 15]));
                dst[j + i + 16] =
                    to_fp16(scale * (dtype == DType::Q4_0 ? (packed >> 4) - 8 : kIQ4[packed >> 4]));
            }
        }
    }
}
} // namespace

std::array<uint64_t, 3> PleTableStore::derive_splitmix64_multipliers(uint64_t seed, uint32_t layer,
                                                                     uint32_t vocab_size) noexcept {
    if (!vocab_size)
        return {};
    constexpr uint64_t gamma = 0x9E3779B97F4A7C15ULL;
    const uint64_t half_bound = (0x7FFFFFFFFFFFFFFFULL / vocab_size) / 2;
    // The initial step is the layer offset. Each subsequent step draws one odd multiplier.
    uint64_t state = seed + (uint64_t{layer} + 1) * gamma;
    std::array<uint64_t, 3> result{};
    for (auto &m : result) {
        state += gamma;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        m = 2 * ((z ^ (z >> 31)) % half_bound) + 1;
    }
    return result;
}

std::array<uint64_t, 16> PleTableStore::compute_head_primes(uint64_t base) noexcept {
    switch (base) {
    case 10000000:
        return {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    case 20000000:
        return {20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    default:
        return {};
    }
}

Result<PleTableStore> PleTableStore::create_index(const PleConfig &cfg) {
    PleTableStore store;
    store.primes_ = compute_head_primes(cfg.ngram_vocab_size_base);
    if (!store.primes_[0] || !cfg.vocab_size || !cfg.pad_multiple || cfg.num_heads != 16 ||
        (cfg.head_dim != 128 && cfg.head_dim != 160) || !cfg.num_shards || cfg.num_shards > 128 ||
        cfg.lru_cache_rows > kMaxLruRows) {
        return Error{ErrCode::InvalidArg, 0, "Invalid PLE geometry or cache capacity"};
    }
    store.cfg_ = cfg;
    store.mul_ = derive_splitmix64_multipliers(cfg.seed, cfg.ple_dense_layer_id, cfg.vocab_size);
    std::exclusive_scan(store.primes_.begin(), store.primes_.end(), store.offsets_.begin(), uint64_t{0});
    const auto sum = store.offsets_.back() + store.primes_.back();
    store.padded_total_rows_ = align_up(sum, cfg.pad_multiple);
    if (store.padded_total_rows_ % cfg.num_shards) {
        return Error{ErrCode::InvalidArg, 0, "Unequal PLE shard sizes"};
    }
    return store;
}

void PleTableStore::compute_token_rows(int32_t current, int32_t prev1, int32_t prev2,
                                       std::span<uint64_t, 16> rows) const noexcept {
    const auto normalize = [this](int32_t t) -> uint64_t {
        return t == cfg_.video_token_id ? cfg_.image_token_id : t;
    };
    if (prev1 == cfg_.eos_token_id)
        prev2 = cfg_.eos_token_id;
    const auto bi = (normalize(current) * mul_[0]) ^ (normalize(prev1) * mul_[1]);
    const auto tri = bi ^ (normalize(prev2) * mul_[2]);
    for (size_t h = 0; h < rows.size(); ++h) {
        rows[h] = offsets_[h] + ((h < 8 ? bi : tri) % primes_[h]);
    }
}

Result<void> PleTableStore::encode_q4(std::span<const float> values, std::span<uint8_t> bytes) {
    if (values.empty() || values.size() % 32 || bytes.size() != values.size() / 32 * 18)
        return Error{ErrCode::InvalidArg, 0, "PLE Q4_0 shape"};
    for (size_t j = 0; j < values.size(); j += 32) {
        float peak = 0;
        for (float x : values.subspan(j, 32)) {
            if (!std::isfinite(x) || std::abs(x) > 65504)
                return Error{ErrCode::InvalidArg, 0, "PLE Q4_0 range"};
            if (std::abs(x) > std::abs(peak))
                peak = x;
        }
        float d = peak / -8;
        uint16_t bits = to_fp16(d);
        std::memcpy(bytes.data(), &bits, 2);
        auto quant = [&](float x) { return d ? std::clamp(int(x / d + 8.5f), 0, 15) : 8; };
        for (unsigned k = 0; k < 16; ++k)
            bytes[2 + k] = quant(values[j + k]) | (quant(values[j + 16 + k]) << 4);
        bytes = bytes.subspan(18);
    }
    return {};
}

struct PleTableStore::Storage {
    struct alignas(64) Row {
        uint64_t id;
        std::array<uint16_t, 160> fp16;
    };
    std::mutex lock;
    std::list<Row> lru;
    std::unordered_map<uint64_t, std::list<Row>::iterator> lookup;
    uint64_t rows_per_shard{};
    size_t row_bytes{};
    std::vector<int> files;

    struct Mapping {
        size_t length;
        void operator()(uint8_t *addr) const { munmap(addr, length); }
    };
    std::vector<std::unique_ptr<uint8_t, Mapping>> mapped;
    struct Read {
        uint64_t id;
        std::span<uint16_t> dst;
        int error{};
    };
    std::array<Read, 128> requests;
    // Keep storage I/O on control cores. The caller decodes on a compute core.
    std::array<std::array<uint8_t, 320>,128> payload;
    unsigned count{};
    std::atomic<unsigned> next{};
    std::mutex work;
    std::condition_variable_any wake;
    std::condition_variable completed;
    unsigned generation{}, remaining{};
    std::array<std::jthread, 8> pool;

    ~Storage() {
        for (auto &thread : pool)
            thread.request_stop();
        for (auto &thread : pool)
            if (thread.joinable())
                thread.join();
        for (int fd : files)
            ::close(fd);
    }

    void worker(std::stop_token stop, unsigned id, PleConfig cfg) {
        auto pin = pin_control(id % 4);
        DirectQueue ring;
        bool use_ring = cfg.use_direct_io && cfg.prefer_uring && ring.setup();
        alignas(kAlign) std::array<uint8_t, 2 * kAlign> scratch;
        std::unique_lock guard(work);
        unsigned seen = 0;
        while (wake.wait(guard, stop, [&] { return generation != seen; })) {
            seen = generation;
            guard.unlock();
            for (unsigned i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) {
                auto &req = requests[i];
                if (!pin.ok()) {
                    req.error = EINVAL;
                    continue;
                }
                const int fd = files[req.id / rows_per_shard];
                const uint64_t offset = req.id % rows_per_shard * row_bytes;
                const size_t skip = cfg.use_direct_io ? offset % kAlign : 0;
                const size_t length = cfg.use_direct_io ? align_up(skip + row_bytes, kAlign) : row_bytes;
                ssize_t got = 0;
                if (use_ring) {
                    got = ring.transfer(fd, false, std::as_writable_bytes(std::span(scratch).first(length)),
                                        offset - skip);
                    if (got == -EPERM || got == -ENOSYS || got == -EINVAL || got == -EOPNOTSUPP)
                        use_ring = false;
                }
                if (!use_ring) {
                    do {
                        got = ::pread(fd, scratch.data(), length, offset - skip);
                    } while (got < 0 && errno == EINTR);
                    if (got < 0)
                        got = -errno;
                }
                if (got < 0)
                    req.error = -got;
                else if (size_t(got) < skip + row_bytes)
                    req.error = EIO;
                else
                    std::memcpy(payload[i].data(), scratch.data()+skip, row_bytes);
            }
            guard.lock();
            if (--remaining == 0)
                completed.notify_one();
        }
    }

    void stage(uint64_t id, std::span<uint16_t> dst) {
        if (auto it = lookup.find(id); it != lookup.end()) {
            lru.splice(lru.begin(), lru, it->second);
            std::copy_n(it->second->fp16.begin(), dst.size(), dst.begin());
        } else
            requests[count++] = {id, dst};
    }
    Result<void> flush(const PleConfig &cfg) {
        if (!count)
            return {};
        std::unique_lock guard(work);
        next = 0;
        remaining = pool.size();
        ++generation;
        wake.notify_all();
        completed.wait(guard, [&] { return remaining == 0; });
        unsigned n = std::exchange(count, 0);
        for (unsigned i = 0; i < n; ++i) {
            auto [id, dst, error] = requests[i];
            if (error)
                return io_error("PLE row read failed", error);
            decode_row(payload[i].data(),cfg.storage_dtype,dst);
            if (lookup.contains(id))
                continue;
            if (cfg.lru_cache_rows) {
                if (lru.size() == cfg.lru_cache_rows) {
                    lookup.erase(lru.back().id);
                    lru.pop_back();
                }
                auto &row = lru.emplace_front();
                row.id = id;
                std::copy(dst.begin(), dst.end(), row.fp16.begin());
                try {
                    lookup.emplace(id, lru.begin());
                } catch (...) {
                    lru.pop_front();
                    throw;
                }
            }
        }
        return {};
    }
};

Result<PleTableStore> PleTableStore::open(std::string_view path, const PleConfig &cfg) try {
    auto index = create_index(cfg);
    if (!index.ok())
        return index.error();
    if (cfg.storage_dtype != DType::Q8_0 && cfg.storage_dtype != DType::Q4_0 && cfg.storage_dtype != DType::IQ4_NL &&
        cfg.storage_dtype != DType::FP16 && cfg.storage_dtype != DType::BF16) {
        return Error{ErrCode::InvalidArg, 0, "Unsupported PLE storage format"};
    }
    auto &store = index.value();
    store.storage_ = std::make_shared<Storage>();
    auto &storage = *store.storage_;
    std::vector<fs::path> paths;
    if (fs::is_directory(path)) {
        for (const auto &entry : fs::directory_iterator(path)) {
            if (entry.is_regular_file())
                paths.push_back(entry.path());
            if (paths.size() > cfg.num_shards)
                break;
        }
        if (paths.size() != cfg.num_shards) {
            return Error{ErrCode::ModelMismatch, 0, "Unexpected number of PLE shards"};
        }
        std::sort(paths.begin(), paths.end());
    } else {
        paths.emplace_back(path);
    }
    storage.rows_per_shard = store.padded_total_rows_ / paths.size();
    storage.row_bytes = cfg.storage_dtype == DType::Q8_0 ? cfg.head_dim/32*34 : (cfg.storage_dtype == DType::IQ4_NL || cfg.storage_dtype == DType::Q4_0)
                            ? (cfg.head_dim / 32) * 18
                            : cfg.head_dim * 2;
    const uint64_t expected = storage.rows_per_shard * storage.row_bytes;
    storage.files.reserve(paths.size());
    storage.mapped.reserve(paths.size());
    const int flags = O_RDONLY | O_CLOEXEC | O_NONBLOCK | (cfg.use_direct_io && !cfg.use_mmap ? O_DIRECT : 0);
    for (const auto &file : paths) {
        const int fd = ::open(file.c_str(), flags);
        if (fd < 0)
            return io_error("Could not open PLE shard " + file.string(), errno);
        storage.files.push_back(fd);
        struct stat st{};
        if (::fstat(fd, &st) < 0)
            return io_error("Could not stat PLE shard");
        const auto size = static_cast<uint64_t>(st.st_size);
        if (!S_ISREG(st.st_mode) || (size != expected && size != align_up(expected, kAlign))) {
            return Error{ErrCode::ModelMismatch, 0, "Invalid PLE shard " + file.string()};
        }
        if (cfg.use_mmap) {
            auto addr = mmap(nullptr, expected, PROT_READ, MAP_PRIVATE, fd, 0);
            if (addr == MAP_FAILED)
                return io_error("PLE mmap");
            storage.mapped.emplace_back(static_cast<uint8_t *>(addr), Storage::Mapping{expected});
            // Hashed row accesses are nonsequential. Prevent readahead from
            // evicting touched pages on oversubscribed or sparse tables.
            if (!cfg.prefault && madvise(addr, expected, MADV_RANDOM))
                return io_error("PLE MADV_RANDOM");
            if (cfg.prefault) {
                if (madvise(addr, expected, MADV_WILLNEED))
                    return io_error("PLE madvise");
                for (size_t j = 0; j < expected; j += kAlign)
                    (void)static_cast<volatile uint8_t *>(addr)[j];
            }
        }
    }
    if (!cfg.use_mmap)
        for (unsigned i = 0; i < storage.pool.size(); ++i)
            storage.pool[i] =
                std::jthread([&storage, i, cfg](std::stop_token stop) { storage.worker(stop, i, cfg); });
    return index;
} catch (const std::system_error &ex) {
    return io_error(ex.what(), ex.code().value());

} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "Insufficient PLE index memory"};
}

Result<void> PleTableStore::gather_batch_fp16(std::span<const int32_t> tokens, std::array<int32_t, 2> prev,
                                              std::span<uint16_t> output) try {
    const size_t stride = cfg_.num_heads * cfg_.head_dim;
    if (!storage_ || output.size() / stride != tokens.size() || output.size() % stride) {
        return Error{ErrCode::InvalidArg, 0, "PLE weights missing or wrong gather output size"};
    }
    const auto valid = [this](int32_t t) { return t >= 0 && uint32_t(t) < cfg_.vocab_size; };
    if (!valid(prev[0]) || !valid(prev[1]) || !std::all_of(tokens.begin(), tokens.end(), valid)) {
        return Error{ErrCode::InvalidArg, 0, "Token outside PLE vocabulary"};
    }
    std::unique_lock guard(storage_->lock, std::defer_lock);
    if (!cfg_.use_mmap)
        guard.lock();
    std::array<uint64_t, 16> rows;
    for (auto token : tokens) {
        compute_token_rows(token, prev[1], prev[0], rows);
        for (const auto id : rows) {
            auto dst = output.first(cfg_.head_dim);
            if (cfg_.use_mmap) {
                size_t n = storage_->rows_per_shard;
                decode_row(storage_->mapped[id / n].get() + (id % n) * storage_->row_bytes,
                           cfg_.storage_dtype, dst);
            } else {
                storage_->stage(id, dst);
                if (storage_->count == storage_->requests.size()) {
                    auto r = storage_->flush(cfg_);
                    if (!r.ok())
                        return r;
                }
            }
            output = output.subspan(cfg_.head_dim);
        }
        prev = {prev[1], token};
    }
    if (!cfg_.use_mmap)
        return storage_->flush(cfg_);
    return {};
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "Insufficient PLE cache memory"};
}

Result<void> ple_conv4_silu(std::span<float> history, std::span<const float> current,
                            std::span<const float> taps, uint32_t B, std::span<float> output, bool folded,
                            uint32_t commit_tokens) try {
    if (commit_tokens == UINT32_MAX)
        commit_tokens = B;
    const size_t width = history.size() / 9;
    if (!B || B > 4096 - 9 || !width || width % 4 || width / 4 > 4096 || history.size() % 9 ||
        current.size() != B * width || taps.size() != 4 * width || output.size() != current.size() ||
        commit_tokens > B) {
        return Error{ErrCode::InvalidArg, 0, "Invalid PLE convolution shape"};
    }
    std::vector<float> joined;
    joined.reserve(history.size() + current.size());
    joined.insert(joined.end(), history.begin(), history.end());
    joined.insert(joined.end(), current.begin(), current.end());
    const std::span<const float> concat(joined);
    std::fill(output.begin(), output.end(), 0.0f);
    constexpr size_t starts[] = {0, 3, 6, 9};
    for (size_t k = 0; k < 4; ++k) {
        const auto slice = concat.subspan(starts[k] * width, B * width);
        const auto weights = taps.subspan(k * width, width);
        for (size_t b = 0; b < B; ++b) {
            for (size_t j = 0; j < width; ++j) {
                output[b * width + j] += slice[b * width + j] * weights[j];
            }
        }
    }
    const float alpha = folded ? 0.0625f : 1.0f;
    for (auto &x : output)
        x = alpha * (x / (1.0f + std::exp(-x)));
    std::copy_n(joined.begin() + commit_tokens * width, history.size(), history.begin());
    return {};
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "Insufficient PLE convolution memory"};
}

} // namespace tiinyqwen
