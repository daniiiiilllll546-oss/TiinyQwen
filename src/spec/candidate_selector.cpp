#include "tiinyqwen/spec/candidate_selector.hpp"
#include "tiinyqwen/core/types.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <immintrin.h>
#endif

namespace tiinyqwen {
namespace {
constexpr unsigned steps = 7, width = 16, max_rank = 256;

uint32_t integer(const nlohmann::json &value) {
    if (!value.is_number_integer() || value.get<uint64_t>() > UINT32_MAX)
        throw std::invalid_argument("expected nonnegative 32-bit integer");
    return value.get<uint32_t>();
}
} // namespace

Result<DrafterConfig> load_drafter_config(std::string_view path) {
    std::ifstream file{std::string(path)};
    if (!file)
        return Error{ErrCode::IoError, errno, "cannot read drafter config"};
    try {
        DrafterConfig cfg;
        const auto root = nlohmann::json::parse(file);
        const auto &d = root.at("dflash_config");
        const auto mask = integer(d.at("mask_token_id"));
        const auto vocab = root.contains("vocab_size") ? integer(root.at("vocab_size")) : 248320u;
        if (mask >= vocab || mask > INT32_MAX || root.value("use_gemma_norm", false))
            return Error{ErrCode::ModelMismatch, 0, "invalid drafter mask or normalization"};
        cfg.mask_token_id = static_cast<int32_t>(mask);
        if (root.contains("architectures"))
            cfg.arch = root.at("architectures").at(0).get<std::string>();
        const bool dspine = cfg.arch == "DSpineDraftModel";
        if (!dspine && cfg.arch != "DFlash2DraftModel")
            return Error{ErrCode::ModelMismatch, 0, "unsupported drafter architecture"};

        const auto read = [&](const char *name, uint32_t &value) {
            if (d.contains(name))
                value = integer(d.at(name));
            else if (root.contains(name))
                value = integer(root.at(name));
        };
        read("block_size", cfg.block_size);
        read("sliding_window", cfg.sliding_window);
        if (dspine) {
            // DSpine supplies its own serial code bridge, no selector codebooks.
            if (cfg.block_size == 16)
                cfg.block_size = 8;
            cfg.selector_rank = cfg.selector_top_k = 0;
            cfg.conv_kernel_size = cfg.conv_group_size = 0;
        } else {
            read("selector_rank", cfg.selector_rank);
            read("selector_top_k", cfg.selector_top_k);
            read("conv_kernel_size", cfg.conv_kernel_size);
            read("conv_group_size", cfg.conv_group_size);
            if (cfg.selector_rank != max_rank || cfg.selector_top_k != width || !cfg.conv_kernel_size ||
                !cfg.conv_group_size)
                return Error{ErrCode::ModelMismatch, 0, "unsupported DFlash2 dimensions"};
        }
        if (cfg.block_size != steps + 1 || !cfg.sliding_window)
            return Error{ErrCode::ModelMismatch, 0, "unsupported drafter block or window"};
        if (d.contains("target_layer_ids")) {
            const auto &ids = d.at("target_layer_ids");
            if (!ids.is_array() || ids.size() != cfg.target_layer_ids.size())
                return Error{ErrCode::ModelMismatch, 0, "expected five target layers"};
            for (size_t i = 0; i < ids.size(); ++i)
                cfg.target_layer_ids[i] = integer(ids[i]);
        }
        cfg.tap_four_stream_mean = cfg.target_layer_ids == std::array<uint32_t, 5>{5, 15, 25, 35, 45};
        return cfg;
    } catch (const std::bad_alloc &) {
        return Error{ErrCode::OutOfMemory, 0, "drafter config too large"};
    } catch (const std::exception &e) {
        return Error{ErrCode::ModelMismatch, 0, e.what()};
    }
}

struct CandidateSelector::Codebooks {
    uint32_t vocab_size{}, rank{};
    using Storage = std::unique_ptr<uint16_t, decltype(&std::free)>;
    Storage pred{nullptr, &std::free}, succ{nullptr, &std::free};
    std::vector<float> succ_norm2;
};

Result<CandidateSelector> CandidateSelector::create(std::span<const uint16_t> pred,
                                                    std::span<const uint16_t> succ, uint32_t vocab_size,
                                                    uint32_t rank) {
    if (!rank || rank > max_rank || !vocab_size || vocab_size > INT32_MAX ||
        pred.size() != size_t(vocab_size) * rank || succ.size() != pred.size())
        return Error{ErrCode::InvalidArg, 0, "incorrect selector codebook dimensions"};
    try {
        auto cb = std::make_shared<Codebooks>();
        const auto capacity = (pred.size_bytes() + 63) & ~size_t(63);
        cb->pred.reset(static_cast<uint16_t *>(std::aligned_alloc(64, capacity)));
        cb->succ.reset(static_cast<uint16_t *>(std::aligned_alloc(64, capacity)));
        if (!cb->pred || !cb->succ)
            return Error{ErrCode::OutOfMemory, 0, "selector codebooks"};
        std::memcpy(cb->pred.get(), pred.data(), pred.size_bytes());
        std::memcpy(cb->succ.get(), succ.data(), succ.size_bytes());
        cb->vocab_size = vocab_size;
        cb->rank = rank;
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
        cb->succ_norm2.resize(vocab_size);
        for (size_t i = 0; i < vocab_size; ++i) {
            float sum = 0;
            for (size_t j = 0; j < rank; ++j) {
                const float f = from_bf16(succ[i * rank + j]);
                sum += f * f;
            }
            cb->succ_norm2[i] = sum;
        }
#endif
        CandidateSelector selector;
        selector.tables_ = std::move(cb);
        return selector;
    } catch (const std::bad_alloc &) {
        return Error{ErrCode::OutOfMemory, 0, "selector codebooks"};
    }
}

namespace {
using Scores = double[width][width];
using Rows = const uint16_t *[width];

void exact_scores(const Rows &pred, const Rows &succ, const uint16_t *gates, unsigned rank, unsigned n,
                  Scores &scores) noexcept {
    alignas(64) double left[width][max_rank], packed[width][max_rank], gate[max_rank];
    for (unsigned k = 0; k < rank; ++k)
        gate[k] = from_fp16(gates[k]);
    for (unsigned i = 0; i < n; ++i)
        for (unsigned k = 0; k < rank; ++k)
            left[i][k] = from_bf16(pred[i][k]) * gate[k];
    for (unsigned j = 0; j < width; ++j) {
        for (unsigned k = 0; k < rank; ++k)
            packed[j][k] = from_bf16(succ[j][k]);
    }
    for (unsigned j = 0; j < width; ++j) {
        const double *right = packed[j];
        for (unsigned i = 0; i < n; ++i) {
            double dot = 0;
            unsigned k = 0;
#if defined(__AVX2__)
            __m256d sums[4]{};
            for (; k + 16 <= rank; k += 16)
                for (unsigned u = 0; u < 4; ++u)
                    sums[u] = _mm256_add_pd(sums[u], _mm256_mul_pd(_mm256_load_pd(left[i] + k + 4 * u),
                                                                   _mm256_load_pd(right + k + 4 * u)));
            auto sum = _mm256_add_pd(_mm256_add_pd(sums[0], sums[1]), _mm256_add_pd(sums[2], sums[3]));
            alignas(32) double lanes[4];
            _mm256_store_pd(lanes, sum);
            dot = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#elif defined(__SSE2__)
            __m128d sums[4]{};
            for (; k + 8 <= rank; k += 8)
                for (unsigned u = 0; u < 4; ++u)
                    sums[u] = _mm_add_pd(sums[u], _mm_mul_pd(_mm_load_pd(left[i] + k + 2 * u),
                                                             _mm_load_pd(right + k + 2 * u)));
            auto sum = _mm_add_pd(_mm_add_pd(sums[0], sums[1]), _mm_add_pd(sums[2], sums[3]));
            dot = _mm_cvtsd_f64(_mm_add_sd(sum, _mm_unpackhi_pd(sum, sum)));
#endif
            for (; k < rank; ++k)
                dot += left[i][k] * right[k];
            scores[i][j] = dot;
        }
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
constexpr unsigned groups = max_rank / 4;

struct SplitPair {
    bfloat16x8_t hi, lo;
};
using PackedLeft = SplitPair[width / 2][groups];
using PackedRight = bfloat16x8_t[width / 2][groups];

// Each BFMMLA lane holds a different (predecessor, successor) pair.
// Use two BF16 terms for each gated predecessor. Rounding just once to BF16
// can change the best path even on ordinary, well-separated logits.
template <unsigned n_pairs>
void multiply(const PackedLeft &a, const PackedRight &b, Scores &scores) noexcept {
    for (unsigned i = 0; i < width / 2; i += n_pairs) {
        for (unsigned j = 0; j < width / 2; j += 4) {
            float32x4_t acc[n_pairs][4]{};
            for (unsigned k = 0; k < groups; ++k) {
                for (unsigned r = 0; r < n_pairs; ++r) {
                    const auto p = a[i + r][k];
                    for (unsigned c = 0; c < 4; ++c) {
                        auto sum = vbfmmlaq_f32(acc[r][c], p.hi, b[j + c][k]);
                        acc[r][c] = vbfmmlaq_f32(sum, p.lo, b[j + c][k]);
                    }
                }
            }
            for (unsigned r = 0; r < n_pairs; ++r) {
                for (unsigned c = 0; c < 4; ++c) {
                    const auto v = acc[r][c];
                    vst1q_f64(&scores[2 * (i + r)][2 * (j + c)], vcvt_f64_f32(vget_low_f32(v)));
                    vst1q_f64(&scores[2 * (i + r) + 1][2 * (j + c)], vcvt_f64_f32(vget_high_f32(v)));
                }
            }
        }
        if constexpr (n_pairs == 1)
            break;
    }
}

double arm_scores(const Rows &pred, const Rows &succ, const uint16_t *gates, unsigned n, float max_succ_norm2,
                  Scores &scores) noexcept {
    alignas(64) PackedLeft a;
    alignas(64) PackedRight b;
    float max_pred_norm2 = 0;
    for (unsigned i = 0; i < n; i += 2) {
        const auto *x = pred[i];
        const auto *y = n == 1 ? pred[0] : pred[i + 1];
        auto nx = vdupq_n_f32(0), ny = nx;
        for (unsigned k = 0; k < groups; ++k) {
            const auto g = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(gates + k * 4)));
            const auto px = vmulq_f32(g, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + k * 4), 16)));
            const auto py = vmulq_f32(g, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(y + k * 4), 16)));
            nx = vfmaq_f32(nx, px, px);
            ny = vfmaq_f32(ny, py, py);
            const auto hx = vcvt_bf16_f32(px), hy = vcvt_bf16_f32(py);
            const auto lx = vcvt_bf16_f32(vsubq_f32(px, vcvt_f32_bf16(hx)));
            const auto ly = vcvt_bf16_f32(vsubq_f32(py, vcvt_f32_bf16(hy)));
            a[i / 2][k] = {vcombine_bf16(hx, hy), vcombine_bf16(lx, ly)};
        }
        max_pred_norm2 = std::max({max_pred_norm2, vaddvq_f32(nx), vaddvq_f32(ny)});
    }
    for (unsigned j = 0; j < width; j += 2)
        for (unsigned k = 0; k < groups; ++k) {
            const auto pair = vcombine_u16(vld1_u16(succ[j] + k * 4), vld1_u16(succ[j + 1] + k * 4));
            b[j / 2][k] = std::bit_cast<bfloat16x8_t>(pair);
        }
    if (n == 1)
        multiply<1>(a, b, scores);
    else
        multiply<4>(a, b, scores);
    // Cauchy-Schwarz bound on absolute dot error for normal values, including
    // two BF16 roundings (2^-16) and FP32 accumulation (256 pair additions).
    return 0x1p-13 * std::sqrt(double(max_pred_norm2) * max_succ_norm2);
}
#endif
} // namespace

void CandidateSelector::select_path(int32_t anchor, std::span<const int32_t> ids,
                                    std::span<const float> unary, std::span<const uint16_t> gates,
                                    std::span<int32_t> out, bool viterbi) const noexcept {
    if (!tables_ || static_cast<uint32_t>(anchor) >= tables_->vocab_size || ids.size() != steps * width ||
        unary.size() != ids.size() || gates.size() != steps * tables_->rank || out.size() < steps)
        return;
    const auto &cb = *tables_;
    // The drafter provides exactly 16 candidates. No vocabulary sort is required.
    for (auto id : ids) {
        if (static_cast<uint32_t>(id) >= cb.vocab_size)
            return;
#if defined(__GNUC__)
        __builtin_prefetch(cb.pred.get() + size_t(id) * cb.rank);
        __builtin_prefetch(cb.succ.get() + size_t(id) * cb.rank);
#endif
    }

    constexpr auto inf = std::numeric_limits<double>::infinity();
    const auto walk = [&](bool fast, std::array<int32_t, steps> &path) noexcept {
        struct State {
            double score, gap;
        };
        std::array<State, width> prev{}, curr{};
        prev[0] = {0, inf};
        unsigned back[steps][width]{};
        unsigned winner = 0;
        double radius = 0, gap = inf;
        for (unsigned t = 0; t < steps; ++t) {
            const auto n = t && viterbi ? width : 1u;
            const size_t base = t * width;
            Rows pred, succ;
            for (unsigned p = 0; p < n; ++p) {
                const auto token = t ? ids[base - width + (viterbi ? p : winner)] : anchor;
                pred[p] = cb.pred.get() + size_t(token) * cb.rank;
            }
            for (unsigned c = 0; c < width; ++c)
                succ[c] = cb.succ.get() + size_t(ids[base + c]) * cb.rank;
            alignas(64) Scores score;
            const auto *gate = gates.data() + t * cb.rank;
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
            if (fast) {
                float norm = 0;
                for (unsigned c = 0; c < width; ++c)
                    norm = std::max(norm, cb.succ_norm2[ids[base + c]]);
                radius += arm_scores(pred, succ, gate, n, norm, score);
            } else
#endif
            {
                exact_scores(pred, succ, gate, cb.rank, n, score);
            }

            // Keep the gap to the second-best path ending at each node, so
            // uncertain BF16 walks can be replayed in FP64. First index wins ties.
            for (unsigned c = 0; c < width; ++c) {
                double best = -inf, second = -inf;
                unsigned pivot = 0;
                for (unsigned p = 0; p < n; ++p) {
                    const auto candidate = prev[p].score + score[p][c];
                    if (candidate > best) {
                        second = best;
                        best = candidate;
                        pivot = p;
                    } else
                        second = std::max(second, candidate);
                }
                back[t][c] = pivot;
                curr[c] = {best + unary[base + c], std::min(prev[pivot].gap, best - second)};
            }
            if (viterbi)
                prev = curr;
            if (!viterbi || t == steps - 1) {
                winner = 0;
                double second = -inf;
                for (unsigned c = 1; c < width; ++c) {
                    if (curr[c].score > curr[winner].score) {
                        second = curr[winner].score;
                        winner = c;
                    } else
                        second = std::max(second, curr[c].score);
                }
                gap = std::min({gap, curr[winner].gap, curr[winner].score - second});
                path[t] = ids[base + winner];
            }
        }
        if (viterbi) {
            for (unsigned t = steps - 1; t > 0; --t) {
                winner = back[t][winner];
                path[t - 1] = ids[(t - 1) * width + winner];
            }
        }
        return !fast || gap > 2 * radius;
    };
    std::array<int32_t, steps> result;
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    if (cb.rank != max_rank || !walk(true, result))
#endif
        walk(false, result);
    std::copy(result.begin(), result.end(), out.begin());
}
} // namespace tiinyqwen
