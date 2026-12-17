#include "tiinyqwen/qsa/index_share_qsa_indexer.hpp"
#include "tiinyqwen/core/topology.hpp"
#include "tiinyqwen/core/model_config.hpp"
#include "tiinyqwen/core/types.hpp"
#include <cstdlib>

#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <immintrin.h>
#endif

namespace tiinyqwen {
namespace {

constexpr uint32_t max_workers = 8;
constexpr uint32_t ring_mask = QsaIndexerConfig::kPendingRawRingSlots - 1;
static_assert(std::bit_ceil(4u + 8u - 1u) == ring_mask + 1);
constexpr uint32_t checkpoint_magic = 0x31515341;
using Header = std::array<uint32_t, 7>;

Error invalid(const char *msg) { return {ErrCode::InvalidArg, 0, msg}; }

// E4M3FN with finite saturation. The source mantissa retains three bits.
uint8_t compress(float x) noexcept {
    const auto sign = uint8_t(std::signbit(x) ? 128 : 0);
    const float a = std::abs(x);
    if (std::isnan(a))
        return 0;
    if (a >= 448)
        return sign | 126;
    if (a < 0x1p-6f)
        return sign | uint8_t(std::nearbyint(a * 512));
    const auto bits = std::bit_cast<uint32_t>(a) - (120u << 23);
    return sign | uint8_t((bits + 0x7ffffu + ((bits >> 20) & 1u)) >> 20);
}

// A key converted by shifting the mantissa into binary16 is scaled by
// 2^-8, even for subnormals. This positive constant cannot change ranking.
alignas(64) constexpr auto key_lut = [] {
    std::array<float, 256> values{};
    for (unsigned i = 0; i < values.size(); ++i) {
        const auto e = (i >> 3) & 15;
        const auto m = i & 7;
        values[i] = (i >= 128 ? -1.f : 1.f) * 0x1p-17f * (e ? ((8 + m) << (e - 1)) : m);
    }
    return values;
}();

struct Score {
    float dot;
    uint32_t block;
    bool operator<(const Score &other) const noexcept {
        return dot == other.dot ? block < other.block : dot > other.dot;
    }
};

// The index is shared by the query heads. Sum their rectified dot products.
float score_key(const uint8_t *key, const uint16_t *q, const float *q32, uint32_t heads,
                uint32_t dim) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
    if (heads == 4 && dim % 8 == 0) {
        float32x4_t lo[4]{}, hi[4]{};
        for (uint32_t j = 0; j < dim; j += 8) {
            const auto v = vshll_n_s8(vreinterpret_s8_u8(vld1_u8(key + j)), 7);
            const auto k = vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_s16(v), vdupq_n_u16(0x4000)));
            for (unsigned h = 0; h < 4; ++h) {
                auto a = vreinterpretq_f16_u16(vld1q_u16(q + h * dim + j));
                lo[h] = vfmlalq_low_f16(lo[h], k, a);
                hi[h] = vfmlalq_high_f16(hi[h], k, a);
            }
        }
        float total = 0;
        for (unsigned h = 0; h < 4; ++h)
            total += std::max(0.f, vaddvq_f32(vaddq_f32(lo[h], hi[h])));
        return total;
    }
#else
    (void)q;
#if defined(__AVX2__) && defined(__F16C__)
    if (heads == 4 && dim % 8 == 0) {
        __m256 dots[4]{};
        for (uint32_t j = 0; j < dim; j += 8) {
            const auto bytes = _mm_cvtepi8_epi16(_mm_loadu_si64(key + j));
            const auto half = _mm_andnot_si128(_mm_set1_epi16(0x4000), _mm_slli_epi16(bytes,7));
            const auto k = _mm256_cvtph_ps(half);
            for (unsigned h = 0; h < 4; ++h) {
                auto a = _mm256_loadu_ps(q32 + h * dim + j);
                dots[h] = _mm256_add_ps(dots[h], _mm256_mul_ps(a, k));
            }
        }
        float total = 0;
        for (auto v : dots) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
            total += std::max(0.f, _mm_cvtss_f32(sum));
        }
        return total;
    }
#elif defined(__SSE2__)
    if (heads == 4 && dim % 8 == 0) {
        __m128 dots[4][2]{};
        for (unsigned j = 0; j < dim; j += 8) {
            for (unsigned u = 0; u < 2; ++u) {
                const auto *p = key + j + 4 * u;
                auto v = _mm_setr_ps(key_lut[p[0]], key_lut[p[1]], key_lut[p[2]], key_lut[p[3]]);
                for (unsigned h = 0; h < 4; ++h)
                    dots[h][u] =
                        _mm_add_ps(dots[h][u], _mm_mul_ps(v, _mm_loadu_ps(q32 + h * dim + j + 4 * u)));
            }
        }
        float total = 0;
        for (auto &d : dots) {
            auto sum = _mm_add_ps(d[0], d[1]);
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            total += std::max(0.f, _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1))));
        }
        return total;
    }
#endif
#endif
    if (heads == 4) {
        float dots[4]{};
        for (uint32_t j = 0; j < dim; ++j) {
            const float k = key_lut[key[j]];
            for (unsigned h = 0; h < 4; ++h)
                dots[h] += q32[h * dim + j] * k;
        }
        float total = 0;
        for (auto dot : dots)
            total += std::max(0.f, dot);
        return total;
    }
    float total = 0;
    for (uint32_t h = 0; h < heads; ++h) {
        float dot = 0;
        for (uint32_t j = 0; j < dim; ++j)
            dot += q32[h * dim + j] * key_lut[key[j]];
        total += std::max(0.f, dot);
    }
    return total;
}

// A scan and a top-k pass share the same pinned compute workers.
class ScanPool {
    std::mutex mutex_;
    std::condition_variable_any wake_;
    std::condition_variable done_;
    uint64_t generation_{};
    uint32_t pending_{};
    std::array<Result<void>, max_workers> pin_{};
    void (*run_)(void *, unsigned){};
    void *context_{};
    std::array<std::jthread, max_workers> threads_;

    void worker(std::stop_token stop, unsigned id) {
        pin_[id] = pin_compute(id);
        std::unique_lock lock(mutex_);
        uint64_t observed = 0;
        while (wake_.wait(lock, stop, [&] { return observed != generation_; })) {
            observed = generation_;
            lock.unlock();
            if (pin_[id].ok())
                run_(context_, id);
            lock.lock();
            if (--pending_ == 0)
                done_.notify_one();
        }
    }

  public:
    const unsigned workers = std::clamp<unsigned>(topology().compute.size(), 1, max_workers);
    ScanPool() {
        for (unsigned i = 0; i < workers; ++i)
            threads_[i] = std::jthread([this, i](std::stop_token stop) { worker(stop, i); });
    }

    template <class F> Result<void> parallel(F job) {
        std::unique_lock lock(mutex_);
        context_ = &job;
        run_ = [](void *ctx, unsigned id) { (*static_cast<F *>(ctx))(id); };
        pending_ = workers;
        ++generation_;
        wake_.notify_all();
        done_.wait(lock, [&] { return pending_ == 0; });
        for (const auto &pin : pin_)
            if (!pin.ok())
                return pin.error();
        return {};
    }
};

} // namespace

float qsa_score(std::span<const uint8_t> key, std::span<const uint16_t> query) {
    if (key.empty() || key.size() > 4096 || query.size() != 4 * key.size())
        return NAN;
    std::array<float, 4096 * 4> q32;
    std::transform(query.begin(), query.end(), q32.begin(), from_fp16);
    return score_key(key.data(), query.data(), q32.data(), 4, key.size());
}

struct IndexShareQsaIndexer::State {
    QsaIndexerConfig cfg;
    DeviceBackend *backend{};
    BufferHandle arena{};
    uint8_t *keys{};
    uint32_t committed{}, staged{};
    bool bad_sequence{};
    std::unique_ptr<uint16_t[], decltype(&std::free)> pending_storage{nullptr, &std::free};
    std::array<std::span<uint16_t>, ring_mask + 1> pending;
    std::vector<std::array<int32_t, 512>> resident;
    std::vector<std::vector<uint32_t>> selected;
    std::vector<BufferHandle> archive;
    size_t block_bytes{};
    std::vector<Score> scores;
    std::vector<float> q32, q_weight, k_weight, pool_scratch;
    std::vector<uint16_t> q16;
    std::vector<float> frequency, cosine, sine;
    uint32_t norm_hash{};
    std::unique_ptr<ScanPool> pool;

    ~State() {
        pool.reset();
        if (arena.size)
            (void)backend->free_buffer(arena);
    }

    size_t width() const noexcept { return size_t(cfg.num_qsa_layers) * cfg.head_dim; }
    size_t blocks() const noexcept { return cfg.max_context_tokens / cfg.compress_ratio; }
    uint8_t *layer_keys(unsigned layer) const noexcept { return keys + layer * blocks() * cfg.head_dim; }

    void prepare_rope(unsigned pos) {
        for (size_t j = 0; j < frequency.size(); ++j) {
            const float angle = pos * frequency[j];
            cosine[j] = std::cos(angle);
            sine[j] = std::sin(angle);
        }
    }

    bool normalize_rotate(std::span<float> x, std::span<const float> weights, unsigned layer) const {
        const size_t start = layer * cfg.head_dim;
        if (!offset_rmsnorm(x, weights.subspan(start, cfg.head_dim), x).ok())
            return false;
        const auto half = frequency.size();
        for (size_t j = 0; j < half; ++j) {
            const auto a = x[j], b = x[j + half];
            x[j] = a * cosine[j] - b * sine[j];
            x[j + half] = b * cosine[j] + a * sine[j];
        }
        return true;
    }

    bool pool_block(unsigned block) {
        // Mean first, then K norm and the rotation of the group's first token.
        prepare_rope(block * 4);
        const auto first = (block * 4) & ring_mask;
        for (unsigned layer = 0; layer < cfg.num_qsa_layers; ++layer) {
            auto out = layer_keys(layer) + size_t(block) * cfg.head_dim;
            for (unsigned j = 0; j < cfg.head_dim; ++j) {
                const auto k = layer * cfg.head_dim + j;
                float sum = 0;
                for (unsigned r = 0; r < 4; ++r)
                    sum += from_fp16(pending[first + r][k]);
                pool_scratch[j] = from_fp16(to_fp16(sum * 0.25f));
            }
            if (!normalize_rotate(pool_scratch, k_weight, layer))
                return false;
            std::transform(pool_scratch.begin(), pool_scratch.end(), out, compress);
        }
        return true;
    }
};

IndexShareQsaIndexer::IndexShareQsaIndexer() : state_(std::make_unique<State>()) {}
IndexShareQsaIndexer::~IndexShareQsaIndexer() = default;
IndexShareQsaIndexer::IndexShareQsaIndexer(IndexShareQsaIndexer &&) noexcept = default;
IndexShareQsaIndexer &IndexShareQsaIndexer::operator=(IndexShareQsaIndexer &&) noexcept = default;

Result<IndexShareQsaIndexer> IndexShareQsaIndexer::create(DeviceBackend &backend,
                                                          const QsaIndexerConfig &cfg) try {
    if (cfg.num_qsa_layers > 64 || cfg.dnpu_qsa_layers > cfg.num_qsa_layers || !cfg.head_dim ||
        cfg.head_dim > 4096 || !cfg.num_q_heads || cfg.num_q_heads > 64 || cfg.rotary_dim > cfg.head_dim ||
        cfg.rotary_dim % 2 || cfg.compress_ratio != 4 || !cfg.block_budget || cfg.block_budget > 512 ||
        cfg.local_ring_tokens > 504 || cfg.max_context_tokens < 4 || cfg.max_context_tokens > 262144)
        return invalid("Invalid QSA shape, window or compression ratio");
    IndexShareQsaIndexer result;
    auto &s = *result.state_;
    s.cfg = cfg;
    s.backend = &backend;
    if (cfg.num_qsa_layers == 0)
        return result;
    auto allocation = backend.alloc_pinned_host_buffer(s.blocks() * s.width(), 4096);
    if (!allocation.ok())
        return allocation.error();
    s.arena = allocation.value();
    auto mapped = backend.map_host_ptr(s.arena);
    if (!mapped.ok())
        return mapped.error();
    s.keys = static_cast<uint8_t *>(mapped.value());
    if (!s.keys || reinterpret_cast<uintptr_t>(s.keys) % 64)
        return Error{ErrCode::AlignmentError, 0, "QSA keys require cache-line alignment"};
    const size_t stride = (s.width() + 31) & ~size_t(31);
    s.pending_storage.reset(static_cast<uint16_t *>(std::aligned_alloc(64, stride * 2 * s.pending.size())));
    if (!s.pending_storage)
        throw std::bad_alloc();
    for (unsigned i = 0; i < s.pending.size(); ++i)
        s.pending[i] = {s.pending_storage.get() + stride * i, s.width()};
    s.resident.resize(cfg.dnpu_qsa_layers);
    s.selected.resize(cfg.num_qsa_layers);
    for (auto &layer : s.selected)
        layer.reserve(cfg.block_budget);
    s.q32.resize(s.width() * cfg.num_q_heads);
    s.q16.resize(s.q32.size());
    s.q_weight.resize(s.width());
    s.k_weight.resize(s.width());
    s.pool_scratch.resize(cfg.head_dim);
    s.frequency.resize(cfg.rotary_dim / 2);
    s.cosine.resize(s.frequency.size());
    s.sine.resize(s.frequency.size());
    for (unsigned j = 0; j < s.frequency.size(); ++j)
        s.frequency[j] = std::pow(1e7f, -2.0f * j / cfg.rotary_dim);
    result.reset();
    return result;
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "Allocating QSA index"};
}

Result<void> IndexShareQsaIndexer::set_norm_weights(std::span<const float> q, std::span<const float> k) {
    auto &s = *state_;
    if (s.committed || s.staged || q.size() != s.width() || k.size() != s.width())
        return invalid("Set QSA weights of shape [layers, dim] before prefill");
    uint32_t hash = 0;
    for (const auto weights : {q, k}) {
        for (const auto value : weights) {
            if (!std::isfinite(value))
                return invalid("Non-finite QSA norm parameter");
            hash = (hash ^ std::bit_cast<uint32_t>(value)) * 16777619u;
        }
    }
    s.norm_hash = hash;
    std::copy(q.begin(), q.end(), s.q_weight.begin());
    std::copy(k.begin(), k.end(), s.k_weight.begin());
    return {};
}

void IndexShareQsaIndexer::stage_verify_raw_keys(std::span<const uint16_t> input, uint32_t base, uint32_t B) {
    auto &s = *state_;
    s.staged = 0;
    s.bad_sequence = base != s.committed || !B || B > 8 || B > s.cfg.max_context_tokens - s.committed ||
                     input.size() != B * s.width();
    if (s.bad_sequence)
        return;
    for (unsigned i = 0; i < B; ++i) {
        const auto row = input.subspan(i * s.width(), s.width());
        std::copy(row.begin(), row.end(), s.pending[(base + i) & ring_mask].begin());
    }
    s.staged = B;
}

void IndexShareQsaIndexer::commit_accepted_keys(uint32_t base, uint32_t count) {
    auto &s = *state_;
    if (s.bad_sequence || base != s.committed || !s.staged || count > s.staged) {
        s.bad_sequence = true;
        return;
    }
    const auto end = base + count;
    for (unsigned block = base / 4; block < end / 4; ++block) {
        if (!s.pool_block(block)) {
            s.bad_sequence = true;
            return;
        }
    }
    s.committed = end;
    s.staged = 0;
}

Result<void> IndexShareQsaIndexer::status() const {
    if (state_->bad_sequence)
        return invalid("QSA key shape, position, or commit count mismatch");
    return {};
}

std::span<const uint8_t> IndexShareQsaIndexer::pooled_keys(uint32_t layer) const noexcept {
    const auto &s = *state_;
    if (layer >= s.cfg.num_qsa_layers)
        return {};
    return {s.layer_keys(layer), size_t(s.committed / 4) * s.cfg.head_dim};
}

uint32_t IndexShareQsaIndexer::committed_tokens() const noexcept { return state_->committed; }

std::span<const uint32_t> IndexShareQsaIndexer::selected_blocks(uint32_t layer) const noexcept {
    if (layer >= state_->selected.size())
        return {};
    return state_->selected[layer];
}

Result<std::vector<DeltaDmaOp>> IndexShareQsaIndexer::run_lookahead_scan_8x_a720(std::span<const uint16_t> q,
                                                                                 uint32_t pos) try {
    auto &s = *state_;
    const auto &c = s.cfg;
    if (s.bad_sequence || (c.num_qsa_layers && pos != s.committed) || q.size() != s.q32.size())
        return invalid("QSA query shape or position mismatch");

    std::vector<DeltaDmaOp> ops;
    const auto n = (pos - std::min(pos, c.local_ring_tokens)) / c.compress_ratio;
    if (!n || !c.num_qsa_layers)
        return ops;
    if (!s.pool)
        s.pool = std::make_unique<ScanPool>();

    const auto stride = c.num_q_heads * c.head_dim;
    std::transform(q.begin(), q.end(), s.q32.begin(), from_fp16);
    s.prepare_rope(pos - 1);
    for (unsigned layer = 0; layer < c.num_qsa_layers; ++layer) {
        for (unsigned h = 0; h < c.num_q_heads; ++h) {
            const auto start = layer * stride + h * c.head_dim;
            auto x = std::span(s.q32).subspan(start, c.head_dim);
            if (!s.normalize_rotate(x, s.q_weight, layer))
                return invalid("QSA query norm failed");
        }
    }
    std::transform(s.q32.begin(), s.q32.end(), s.q16.begin(), to_fp16);
    std::transform(s.q16.begin(), s.q16.end(), s.q32.begin(), from_fp16);
    const auto k = std::min(c.block_budget, n);
    s.scores.resize(size_t(n) * c.num_qsa_layers);

    // Divide the complete matrix evenly, including models with 10 or 12 layers.
    const auto workers = s.pool->workers;
    auto scan = s.pool->parallel([&](unsigned id) {
        size_t first = id * s.scores.size() / workers;
        const size_t last = (id + 1) * s.scores.size() / workers;
        while (first < last) {
            const unsigned layer = first / n;
            const size_t begin = layer * n;
            const size_t end = std::min(last, begin + n);
            const auto *key = s.layer_keys(layer) + (first - begin) * c.head_dim;
            for (; first < end; ++first, key += c.head_dim)
                s.scores[first] = {score_key(key, s.q16.data() + layer * stride,
                                             s.q32.data() + layer * stride, c.num_q_heads, c.head_dim),
                                   uint32_t(first - begin)};
        }
    });
    if (!scan.ok())
        return scan.error();

    auto select = s.pool->parallel([&](unsigned id) {
        for (auto layer = id; layer < c.num_qsa_layers; layer += workers) {
            auto begin = s.scores.begin() + layer * n;
            if (k < n)
                std::nth_element(begin, begin + k, begin + n);
            std::sort(begin, begin + k);
            auto &out = s.selected[layer];
            out.resize(k);
            for (unsigned i = 0; i < k; ++i)
                out[i] = begin[i].block;
        }
    });
    if (!select.ok())
        return select.error();

    // Preserve all hits in their existing slots, then put the misses into
    // slots no longer in use. A proposed admission is not a residency change.
    std::vector<int32_t> location(n, -1);
    ops.reserve(c.dnpu_qsa_layers * k);
    for (unsigned layer = 0; layer < c.dnpu_qsa_layers; ++layer) {
        const auto &tags = s.resident[layer];
        std::array<bool, 512> keep{};
        for (unsigned slot = 0; slot < c.block_budget; ++slot)
            if (tags[slot] >= 0)
                location[tags[slot]] = slot;
        for (auto block : s.selected[layer])
            if (location[block] >= 0)
                keep[location[block]] = true;
        unsigned next = 0;
        for (auto block : s.selected[layer]) {
            if (location[block] >= 0)
                continue;
            while (keep[next])
                ++next;
            ops.push_back({layer, next++, block});
        }
        for (unsigned slot = 0; slot < c.block_budget; ++slot)
            if (tags[slot] >= 0)
                location[tags[slot]] = -1;
    }
    return ops;
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "QSA scan workspace"};
} catch (const std::system_error &e) {
    return Error{ErrCode::IoError, e.code().value(), e.what()};
}

Result<void> IndexShareQsaIndexer::bind_kv_archive(std::span<const BufferHandle> buffers, size_t bytes) try {
    auto &s = *state_;
    if (!bytes || buffers.size() != s.cfg.dnpu_qsa_layers)
        return invalid("Invalid QSA archive geometry");
    for (const auto &buf : buffers)
        if (buf.is_device || buf.size / bytes < s.blocks())
            return invalid("QSA archive too small");
    s.archive.assign(buffers.begin(), buffers.end());
    s.block_bytes = bytes;
    for (auto &tags : s.resident)
        tags.fill(-1);
    return {};
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "QSA archive descriptors"};
}

Result<void> IndexShareQsaIndexer::admit_delta_dma(DeviceBackend &backend, std::span<const DeltaDmaOp> ops,
                                                   std::span<const BufferHandle> buffers,
                                                   StreamHandle stream) {
    if (ops.empty())
        return {};
    auto &s = *state_;
    if (&backend != s.backend || !s.block_bytes || buffers.size() != s.cfg.dnpu_qsa_layers)
        return invalid("QSA archive or hot buffers not bound");
    std::array<const std::byte *, 64> sources{};
    for (unsigned layer = 0; layer < buffers.size(); ++layer) {
        if (!buffers[layer].is_device || buffers[layer].size / s.block_bytes < s.cfg.block_budget)
            return invalid("Invalid QSA hot buffer");
        auto ptr = backend.map_host_ptr(s.archive[layer]);
        if (!ptr.ok())
            return ptr.error();
        sources[layer] = static_cast<const std::byte *>(ptr.value());
    }
    const auto historical = (s.committed - std::min(s.committed, s.cfg.local_ring_tokens)) / 4;
    for (const auto &op : ops) {
        if (op.qsa_layer_idx >= buffers.size() || op.hot_slot_block_idx >= s.cfg.block_budget ||
            op.global_block_id >= historical)
            return invalid("QSA DMA out of range");
    }
    // A failed transfer must never leave a stale hit, even on partial writes.
    for (const auto &[layer, slot, block] : ops) {
        s.resident[layer][slot] = -1;
        const auto start = sources[layer] + s.block_bytes * block;
        auto copied = backend.copy_h2d(buffers[layer], s.block_bytes * slot, {start, s.block_bytes}, stream);
        if (!copied.ok()) {
            (void)backend.sync_stream(stream);
            return copied.error();
        }
    }
    auto synced = backend.sync_stream(stream);
    if (!synced.ok())
        return synced.error();
    for (const auto &[layer, slot, block] : ops)
        s.resident[layer][slot] = int32_t(block);
    return {};
}

Result<std::vector<std::byte>> IndexShareQsaIndexer::snapshot() const try {
    const auto &s = *state_;
    if (s.bad_sequence)
        return invalid("QSA sequence invalid");
    const Header head{checkpoint_magic, s.cfg.num_qsa_layers, s.cfg.head_dim, s.cfg.compress_ratio,
                      s.cfg.rotary_dim, s.committed,          s.norm_hash};
    const size_t bytes = s.width() * (s.committed / 4 + 2 * (s.committed % 4));
    std::vector<std::byte> data(sizeof(head) + bytes);
    auto *out = data.data();
    const auto emit = [&](auto src, size_t size) {
        if (size)
            std::memcpy(out, src, size);
        out += size;
    };
    emit(head.data(), sizeof(head));
    for (unsigned layer = 0; layer < s.cfg.num_qsa_layers; ++layer) {
        const auto keys = pooled_keys(layer);
        emit(keys.data(), keys.size());
    }
    for (auto i = s.committed & ~3u; i < s.committed; ++i)
        emit(s.pending[i & ring_mask].data(), 2 * s.width());
    return data;
} catch (const std::bad_alloc &) {
    return Error{ErrCode::OutOfMemory, 0, "QSA snapshot"};
}

Result<void> IndexShareQsaIndexer::restore(std::span<const std::byte> bytes) {
    auto &s = *state_;
    Header head;
    if (bytes.size() < sizeof(head))
        return invalid("Truncated QSA checkpoint header");
    std::memcpy(head.data(), bytes.data(), sizeof(head));
    const auto count = head[5];
    if (head[0] != checkpoint_magic || head[1] != s.cfg.num_qsa_layers || head[2] != s.cfg.head_dim ||
        head[3] != s.cfg.compress_ratio || head[4] != s.cfg.rotary_dim || head[6] != s.norm_hash ||
        count > s.cfg.max_context_tokens ||
        bytes.size() - sizeof(head) != s.width() * (count / 4 + 2 * (count % 4)))
        return Error{ErrCode::ModelMismatch, 0, "Incompatible QSA checkpoint"};
    reset();
    auto src = bytes.data() + sizeof(head);
    const auto read = [&](auto dst, size_t size) {
        if (size)
            std::memcpy(dst, src, size);
        src += size;
    };
    for (unsigned layer = 0; layer < s.cfg.num_qsa_layers; ++layer)
        read(s.layer_keys(layer), (count / 4) * s.cfg.head_dim);
    for (auto i = count & ~3u; i < count; ++i)
        read(s.pending[i & ring_mask].data(), 2 * s.width());
    s.committed = count;
    return {};
}

void IndexShareQsaIndexer::reset() noexcept {
    auto &s = *state_;
    s.committed = s.staged = 0;
    s.bad_sequence = false;
    for (auto &tags : s.resident)
        tags.fill(-1);
    for (auto &blocks : s.selected)
        blocks.clear();
}

} // namespace tiinyqwen
namespace tiinyqwen {
Result<std::vector<uint32_t>> IndexShareQsaIndexer::qwen4_positions(std::span<const uint8_t> keys,std::span<const uint16_t> q,uint32_t tokens){
 const unsigned n=tokens/4,k=std::min(n,512u);
 if(tokens>262144||keys.size()!=size_t(n)*512||q.size()!=4096)return invalid("Qwen4 QSA geometry");
 alignas(64) float a[4096];
 std::transform(q.begin(),q.end(),a,from_fp16);
 if(!std::all_of(a,a+4096,[](float x){return std::isfinite(x);}))return invalid("nonfinite query");
 std::vector<Score> s(n);
 for(unsigned i=0;i<n;++i){
  float value=0;
  for(unsigned j=0;j<4;j++)value+=score_key(keys.data()+512*i+256*(j/2),q.data()+1024*j,a+1024*j,4,256);
  s[i]={value,i};
 }
 std::partial_sort(s.begin(),s.begin()+k,s.end());
 std::vector<uint32_t> result;
 result.reserve(k*4+tokens%4);
 for(unsigned i=0;i<k;i++)for(unsigned j=0;j<4;j++)result.push_back(4*s[i].block+j);
 for(unsigned i=4*n;i<tokens;i++)result.push_back(i);
 return result;
}
}
