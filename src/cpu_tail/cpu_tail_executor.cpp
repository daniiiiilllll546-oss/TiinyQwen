#include <utility>
#include <memory_resource>
#include "tiinyqwen/cpu_tail/cpu_tail_executor.hpp"
#include "tiinyqwen/core/topology.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#if defined(__SSE2__)
#include <immintrin.h>
#endif
#include <unistd.h>

namespace tiinyqwen {
namespace {
constexpr unsigned H = 2560, W = 4 * H, I = 640, D = 128, V = 48 * D, K = 16 * D,
                   C = 2 * K + V;
// A layer's temporaries never escape its frame. Persistent KV and GDN
// allocations are created before the first frame and keep their own resource.
thread_local auto *current_resource = std::pmr::new_delete_resource();
class Frame {
  std::pmr::monotonic_buffer_resource resource;
  std::pmr::memory_resource *previous;

public:
  explicit Frame(std::span<std::byte> bytes)
      : resource(bytes.data(), bytes.size(), std::pmr::null_memory_resource()),
        previous(std::exchange(current_resource, &resource)) {}
  ~Frame() { current_resource = previous; }
};
template <typename T> struct CacheLineAllocator {
  using value_type = T;
  std::pmr::memory_resource *resource = current_resource;
  CacheLineAllocator() = default;
  template <typename U>
  CacheLineAllocator(const CacheLineAllocator<U> &a) noexcept : resource(a.resource) {}
  T *allocate(size_t n) {
    if (n > SIZE_MAX / sizeof(T))
      throw std::bad_array_new_length();
    return static_cast<T *>(resource->allocate(n * sizeof(T), 64));
  }
  void deallocate(T *p, size_t n) noexcept { resource->deallocate(p, n * sizeof(T), 64); }
  bool operator==(const CacheLineAllocator &) const noexcept = default;
};
template <typename T> using Arena = std::vector<T, CacheLineAllocator<T>>;
using Name = std::basic_string<char, std::char_traits<char>, CacheLineAllocator<char>>;
using Vec = Arena<float>;
using Batch = Arena<Vec>;
using View = std::span<const float>;

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float silu(float x) { return x * sigmoid(x); }
float dot(View a, View b) {
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.f);
}
void rms(std::span<float> x, View w, float eps = 1e-6f) {
  // GGUF normalizers already include the Gemma offset.
  float s = 1 / std::sqrt(dot(x, x) / x.size() + eps);
  for (size_t j = 0; j < x.size(); ++j)
    x[j] *= s * w[j];
}
void rotate(std::span<float> x, unsigned p) {
  static const auto inv = []() {
    std::array<float, 32> a{};
    for (int i = 0; i < 32; ++i)
      a[i] = std::pow(1e7f, -i / 32.f);
    return a;
  }();
  for (unsigned i = 0; i < 32; ++i) {
    float s = std::sin(p * inv[i]), c = std::cos(p * inv[i]), v = x[i];
    x[i] = c * v - s * x[i + 32];
    x[i + 32] = c * x[i + 32] + s * v;
  }
}
class Workers {
  std::mutex m;
  std::condition_variable cv, done;
  std::vector<std::jthread> workers;
  void *job{};
  void (*invoke)(void *, unsigned){};
  std::exception_ptr failure;
  unsigned epoch = 0, waiting = 0;
  bool stop = false;
  void run(unsigned id) {
    auto result = pin_compute(id);
    unsigned seen = 0;
    std::unique_lock lock(m);
    if (!result.ok())
      failure = std::make_exception_ptr(std::runtime_error(result.error().message));
    for (;;) {
      cv.wait(lock, [&] { return stop || seen != epoch; });
      if (stop)
        return;
      seen = epoch;
      bool skip = bool(failure);
      lock.unlock();
      try {
        if (!skip)
          invoke(job, id);
      } catch (...) {
        std::lock_guard guard(m);
        failure = std::current_exception();
      }
      lock.lock();
      if (--waiting == 0)
        done.notify_one();
    }
  }

public:
  static constexpr size_t max_cols = 10240;
  std::array<block_q8_0_s64, 8 * max_cols / 64> scratch;
#if defined(__SSE2__)
  alignas(64) std::array<float, 8 * max_cols / 64> scales;
  // Every byte pair corresponds to two bit planes of the same packed byte.
  struct alignas(64) Pairs {
    alignas(16) int8_t values[32][16];
    alignas(16) int16_t bias[2][8];
  };
  std::array<Pairs, max_cols / 64> pairs;
  const bool byte_pairs = __builtin_cpu_supports("ssse3");
  struct alignas(64) Expanded {
    __m128i lanes[8];
  };
  std::array<Expanded, 8 * max_cols / 64> expanded;
#endif
  alignas(64) int16_t transposed[max_cols/2][16];
  const unsigned count = std::clamp<unsigned>(topology().compute.size(), 1, 8);
  void start() {
    for (unsigned id = 0; id < count; ++id)
      workers.emplace_back([this, id] { run(id); });
    each([](unsigned) {});
  }
  template <class F> void each(F f) {
    std::unique_lock lock(m);
    waiting = count;
    job = &f;
    invoke = [](void *p, unsigned id) { (*static_cast<F *>(p))(id); };
    ++epoch;
    cv.notify_all();
    done.wait(lock, [&] { return !waiting; });
    job = {};
    if (failure)
      std::rethrow_exception(failure);
  }
  ~Workers() {
    {
      std::lock_guard guard(m);
      stop = true;
    }
    cv.notify_all();
    workers.clear();
  }
};

// TQTAIL2 has a 64-byte header and a bounded directory of 128-byte records.
// All tensors start on cache lines and are immutable shared file views.
struct Q8Weight { uint16_t scale; int8_t qs[32]; };
static_assert(sizeof(Q8Weight)==34);
struct Entry {
  char name[96];
  uint32_t bits, rows, cols, experts;
  uint64_t offset, length;
};
static_assert(sizeof(Entry) == 128);
struct Weights {
  std::shared_ptr<void> mapping;
  std::map<std::string, Entry, std::less<>> tensors;
  const Entry &get(std::string_view name, unsigned bits, unsigned rows, unsigned cols = 1,
                   unsigned experts = 1) const {
    auto it = tensors.find(name);
    if (it == tensors.end())
      throw std::runtime_error("missing " + std::string(name));
    const auto &e = it->second;
    if(bits==4 && e.bits==8 && name.ends_with("_shexp")) bits=8;
    size_t bytes = size_t(rows) * cols * experts;
    bytes = bits == 32 ? bytes * 4 : bits==8 ? bytes/32*34 : bytes / (bits == 2 ? 64 : 32) * 18;
    if (e.bits != bits || e.rows != rows || e.cols != cols || e.experts != experts ||
        e.length != bytes)
      throw std::runtime_error("wrong shape or format for " + std::string(name));
    return e;
  }
  template <class T> const T *data(const Entry &e) const {
    return reinterpret_cast<const T *>(static_cast<const std::byte *>(mapping.get()) +
                                       e.offset);
  }
  View vec(std::string_view name, unsigned n) const {
    return {data<float>(get(name, 32, n)), n};
  }
  void parse(size_t size) {
    auto base = static_cast<const char *>(mapping.get());
    uint32_t count;
    std::memcpy(&count, base + 8, 4);
    const uint64_t end = 64 + uint64_t(count) * 128;
    if (std::memcmp(base, "TQTAIL2", 8) || count > 1024 || end > size)
      throw std::runtime_error("invalid TQTAIL2 directory");
    for (unsigned i = 0; i < count; ++i) {
      Entry e;
      std::memcpy(&e, base + 64 + i * 128, 128);
      if (e.name[95] || e.offset < end || e.offset % 64 || e.offset >= size ||
          e.length > size - e.offset || !tensors.emplace(e.name, e).second)
        throw std::runtime_error("invalid TQTAIL2 entry");
    }
    auto hc = [&](const std::string &p, bool inject) {
      get(p + "norm", 32, W);
      get(p + "down", 4, 320, W);
      get(p + "up", 4, W, 320);
      if (inject)
        get(p + "inject", 4, 4, W);
    };
    hc("output_hc_", false);
    for (unsigned l = 35; l <= 47; ++l) {
      const auto p = "blk." + std::to_string(l) + ".";
      hc(p + "hc_attn_", true);
      hc(p + "hc_ffn_", true);
      get(p + "ffn_gate_inp", 4, 512, H);
      get(p + "ffn_gate_inp_shexp", 32, H);
      for (std::string role : {"gate", "up", "down"}) {
        unsigned n = role == "down" ? H : I, m = role == "down" ? I : H;
        get(p + "ffn_" + role + "_exps", 2, n, m, 512);
        get(p + "ffn_" + role + "_shexp", 4, n, m);
      }
      if (l % 4 == 3) {
        get(p + "attn_q", 4, 2 * V, H);
        get(p + "attn_k", 4, 512, H);
        get(p + "attn_v", 4, 512, H);
        get(p + "attn_output", 4, H, V);
        get(p + "attn_q_norm", 32, 256);
        get(p + "attn_k_norm", 32, 256);
        get(p + "indexer.q_proj", 4, 512, H);
        get(p + "indexer.k_proj", 4, D, H);
        get(p + "indexer.q_norm", 32, D);
        get(p + "indexer.k_norm", 32, D);
      } else {
        get(p + "attn_qkv", 4, C, H);
        get(p + "attn_gate", 4, V, H);
        get(p + "ssm_conv1d", 32, 4 * C);
        get(p + "ssm_dt", 32, 48);
        get(p + "ssm_a", 32, 48);
        get(p + "ssm_alpha", 4, 48, H);
        get(p + "ssm_beta", 4, 48, H);
        get(p + "ssm_norm", 32, D);
        get(p + "ssm_out", 4, H, V);
      }
    }
  }
};

#if defined(__SSE2__)
// A full B=8 tile fits a single XMM register of 16-bit accumulators.
// PMADDUBSW never saturates (at most 2*15*127). Modular 16-bit adds
// followed by bias subtraction are exact: |centered Q4 dot| <= 32512,
// |centered Q2 dot| <= 16256. Sign extend only after the subtraction.
template <unsigned R>
__attribute__((target("ssse3"))) void
byte_strip(const std::conditional_t<R == 2, block_q2_0x2_arm, block_q4_0x4_arm> *weights,
           Workers &pool, unsigned id, Batch &y, unsigned rows, unsigned cols) {
  constexpr unsigned planes = R == 2 ? 2 : 1, bits = R == 2 ? 2 : 4, K = 128 / R;
  const auto mask = _mm_set1_epi8((1 << bits) - 1);
  for (unsigned r = rows / R * id / pool.count; r < rows / R * (id + 1) / pool.count;
       ++r) {
    __m128 sums[R][2]{};
    for (unsigned i = 0; i < cols / K; ++i) {
      auto &block = weights[r * (cols / K) + i];
      const unsigned slice = i * K / 64, half = R == 2 ? 0 : i % 2;
      const auto &a = pool.pairs[slice];
      for (unsigned j = 0; j < R; ++j) {
        auto total = _mm_setzero_si128();
        for (unsigned part = 0; part < 2; ++part) {
          auto v = _mm_loadu_si64(block.qs + 8 * (part * R + j));
          for (unsigned plane = 0; plane < planes; ++plane) {
            auto words = _mm_unpacklo_epi8(_mm_and_si128(v, mask),
                                           _mm_and_si128(_mm_srli_epi16(v, bits), mask));
            auto index = _mm_set1_epi16(0x0100);
            const unsigned start = 16 * half + 8 * (part * planes + plane);
#pragma GCC unroll 8
            for (unsigned k = 0; k < 8; ++k) {
              auto w = _mm_shuffle_epi8(words, index);
              auto x =
                  _mm_load_si128(reinterpret_cast<const __m128i *>(a.values[start + k]));
              total = _mm_add_epi16(total, _mm_maddubs_epi16(w, x));
              index = _mm_add_epi8(index, _mm_set1_epi8(2));
            }
            v = _mm_srli_epi16(v, 2 * bits);
          }
        }
        total = _mm_sub_epi16(
            total, _mm_load_si128(reinterpret_cast<const __m128i *>(a.bias[half])));
        auto sign = _mm_srai_epi16(total, 15);
        __m128i d[2] = {_mm_unpacklo_epi16(total, sign), _mm_unpackhi_epi16(total, sign)};
        float scale;
        if constexpr (R == 2)
          scale = from_fp16(j ? block.d1 : block.d0);
        else
          scale = from_fp16(block.d[j]);
        for (unsigned t = 0; t < 2; ++t) {
          auto x = _mm_mul_ps(_mm_cvtepi32_ps(d[t]),
                              _mm_load_ps(pool.scales.data() + slice * 8 + t * 4));
          sums[j][t] = _mm_add_ps(sums[j][t], _mm_mul_ps(x, _mm_set1_ps(scale)));
        }
      }
    }
    for (unsigned j = 0; j < R; ++j) {
      alignas(16) float out[8];
      for (unsigned t = 0; t < 2; ++t)
        _mm_store_ps(out + 4 * t, sums[j][t]);
      for (unsigned b = 0; b < 8; ++b)
        y[b][r * R + j] = out[b];
    }
  }
}

// Expand each 8-column plane once. Activations have already been widened once
// for the entire projection. PMADDWD accumulates exact signed integer pairs.
template <unsigned R, unsigned N>
inline void tile(const uint8_t *src, const Workers::Expanded *x, unsigned half,
                 int32_t (&out)[R][8], unsigned batch) {
  constexpr unsigned K = 128 / R / 8, bits = R == 2 ? 2 : 4;
  const auto mask = _mm_set1_epi16((1 << bits) - 1);
  const auto bias = _mm_set1_epi16(R == 2 ? 1 : 8);
  for (unsigned r = 0; r < R; ++r) {
    __m128i w[K];
    for (unsigned part = 0; part < 2; ++part) {
      auto bytes = _mm_loadu_si64(src + 8 * (r + R * part));
      auto words = _mm_unpacklo_epi8(bytes, _mm_setzero_si128());
      for (unsigned j = 0; j < K / 2; ++j) {
        const unsigned k = R == 2 ? part * 4 + j : part + j * 2;
        w[k] = _mm_sub_epi16(_mm_and_si128(words, mask), bias);
        words = _mm_srli_epi16(words, bits);
      }
    }
#if defined(__AVX2__)
    if constexpr (N == 8) {
      // Interleave tokens b and b+4 in the low/high halves at quantization.
      // All eight integer dots now take one pass through the weight planes.
      __m256i v[4]{};
      for (unsigned k = 0; k < K; ++k) {
        auto weight = _mm256_broadcastsi128_si256(w[k]);
        for (unsigned b = 0; b < 4; ++b) {
          auto *pair = x[(k + half * 4)].lanes + 2 * b;
          auto a = _mm256_load_si256(reinterpret_cast<const __m256i *>(pair));
          v[b] = _mm256_add_epi32(v[b], _mm256_madd_epi16(weight, a));
        }
      }
      auto ab = _mm256_add_epi32(_mm256_unpacklo_epi64(v[0], v[1]),
                                 _mm256_unpackhi_epi64(v[0], v[1]));
      auto cd = _mm256_add_epi32(_mm256_unpacklo_epi64(v[2], v[3]),
                                 _mm256_unpackhi_epi64(v[2], v[3]));
      auto even =
          _mm256_shuffle_ps(_mm256_castsi256_ps(ab), _mm256_castsi256_ps(cd), 0x88);
      auto odd =
          _mm256_shuffle_ps(_mm256_castsi256_ps(ab), _mm256_castsi256_ps(cd), 0xdd);
      _mm256_store_si256(
          reinterpret_cast<__m256i *>(out[r]),
          _mm256_add_epi32(_mm256_castps_si256(even), _mm256_castps_si256(odd)));
    } else
#endif
        if constexpr (N == 4 || N == 8) {
      // Four activations reduced together, avoiding scalar lane extracts.
      for (unsigned b = 0; b < N; b += 4) {
        __m128i v[4]{};
        for (unsigned k = 0; k < K; ++k)
          for (unsigned u = 0; u < 4; ++u)
            v[u] =
                _mm_add_epi32(v[u], _mm_madd_epi16(w[k], x[b + u].lanes[k + half * 4]));
        auto ab =
            _mm_add_epi32(_mm_unpacklo_epi64(v[0], v[1]), _mm_unpackhi_epi64(v[0], v[1]));
        auto cd =
            _mm_add_epi32(_mm_unpacklo_epi64(v[2], v[3]), _mm_unpackhi_epi64(v[2], v[3]));
        auto even = _mm_castps_si128(
            _mm_shuffle_ps(_mm_castsi128_ps(ab), _mm_castsi128_ps(cd), 0x88));
        auto odd = _mm_castps_si128(
            _mm_shuffle_ps(_mm_castsi128_ps(ab), _mm_castsi128_ps(cd), 0xdd));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out[r] + b),
                         _mm_add_epi32(even, odd));
      }
    } else
      for (unsigned b = 0; b < batch; ++b) {
        auto v = _mm_setzero_si128();
        for (unsigned k = 0; k < K; ++k)
          v = _mm_add_epi32(v, _mm_madd_epi16(w[k], x[b].lanes[k + half * 4]));
        v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
        out[r][b] = _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_srli_si128(v, 4)));
      }
  }
}
#endif

template <unsigned R, unsigned N, class Block>
void strip(const Block *weights, Workers &pool, unsigned id, Batch &y, unsigned rows,
           unsigned cols) {
#if defined(__SSE2__) && !defined(__AVX2__)
  if constexpr (N == 8)
    if (pool.byte_pairs)
      return byte_strip<R>(weights, pool, id, y, rows, cols);
#endif
  constexpr unsigned K = 128 / R;
  const unsigned n = N ? N : y.size();
  const unsigned limit = rows / R * (id + 1) / pool.count;
  for (unsigned r = rows / R * id / pool.count; r < limit; ++r) {
    alignas(64) float sums[R][8]{};
    for (unsigned i = 0; i < cols / K; ++i) {
      const auto &block = weights[r * (cols / K) + i];
      const unsigned offset = (i * K / 64) * n;
#if defined(__SSE2__)
      const auto *scales = pool.scales.data();
#else
      const auto *a = pool.scratch.data() + offset;
#endif
#if defined(__SSE2__)
      alignas(64) int32_t dots[R][8];
      tile<R, N>(block.qs, pool.expanded.data() + offset, R == 2 ? 0 : i % 2, dots, n);
#else
      std::array<std::array<int32_t, R>, 8> dots;
      if constexpr (R == 2)
        dot_q2(block, {a, n}, dots);
      else
        dot_q4(block, {a, n}, dots, i % 2);
#endif
      for (unsigned j = 0; j < R; ++j) {
        float d;
        if constexpr (R == 2)
          d = from_fp16(j ? block.d1 : block.d0);
        else
          d = from_fp16(block.d[j]);
#if defined(__SSE2__)
        for (unsigned b = 0; b < n; ++b)
          sums[j][b] += dots[j][b] * scales[offset + b] * d;
#else
        for (unsigned b = 0; b < n; ++b)
          sums[j][b] += dots[b][j] * a[b].d_y * d;
#endif
      }
    }
    for (unsigned b = 0; b < n; ++b)
      for (unsigned j = 0; j < R; ++j)
        y[b][r * R + j] = sums[j][b];
  }
}

// Caller-owned output and persistent, cache-aligned activation scratch.
// Each dispatch completes before the stack-captured work item goes out of scope.
// Pair-adjacent activation channels across batches so one broadcast serves
// all tokens. The fallback handles short final batches without padding reads.
template<unsigned B>
void shared8(const Q8Weight *matrix, Workers& pool,unsigned id,Batch &y,unsigned rows,unsigned cols){
 const unsigned n=y.size();
 for(unsigned r=id;r<rows;r+=pool.count){
  float acc[8]{};
  for(unsigned i=0;i<cols/32;i++){
   const auto &w=matrix[r*(cols/32)+i];
   auto *a=pool.scratch.data()+i/2*n;
   float scale=from_fp16(w.scale);
   alignas(32) int dots[8]{};
#if defined(__SSE2__)
   if constexpr(B){
#if defined(__AVX2__)
    if constexpr(B==8){
     auto z=_mm256_setzero_si256();
     for(unsigned j=0;j<16;j++){
      int pair=int(uint16_t(w.qs[2*j])) | (unsigned(uint16_t(w.qs[2*j+1]))<<16);
      auto x=_mm256_load_si256((const __m256i*)pool.transposed[i*16+j]);
      z=_mm256_add_epi32(z,_mm256_madd_epi16(_mm256_set1_epi32(pair),x));
     }
     _mm256_store_si256((__m256i*)dots,z);
    }else
#endif
    {
     __m128i z[2]{};
     for(unsigned j=0;j<16;j++){
      int pair=int(uint16_t(w.qs[2*j])) | (unsigned(uint16_t(w.qs[2*j+1]))<<16);
      auto v=_mm_set1_epi32(pair);
      auto x=(const __m128i*)pool.transposed[i*16+j];
      for(unsigned k=0;k<B/4;k++) z[k]=_mm_add_epi32(z[k],_mm_madd_epi16(v,x[k]));
     }
     for(unsigned k=0;k<B/4;k++) _mm_store_si128((__m128i*)dots+k,z[k]);
    }
   }else
#endif
   {
    for(unsigned j=0;j<32;j++)
     for(unsigned b=0;b<n;b++) dots[b]+=int(w.qs[j])*a[b].qy[32*(i%2)+j];
   }
   for(unsigned b=0;b<(B?B:n);b++) acc[b]+=dots[b]*a[b].d_y*scale;
  }
  for(unsigned b=0;b<n;b++) y[b][r]=acc[b];
 }
}
void project_into(Workers &pool, const Weights &w, std::string_view name, const Batch &x,
                  Batch &y, unsigned rows, int expert = -1) {
  const size_t n = x.size(), cols = x.front().size();
  if (n > 8 || cols > pool.max_cols || cols % 64 || expert >= 512 || y.size() != n)
    throw std::invalid_argument("tail projection geometry");
  const auto &e = w.get(name, expert < 0 ? 4 : 2, rows, cols, expert < 0 ? 1 : 512);
  for (size_t i = 0; i < cols / 64; ++i)
    for (size_t b = 0; b < n; ++b) {
      auto &a = pool.scratch[i * n + b];
      a = quantize_q8(std::span<const float, 64>(x[b].data() + i * 64, 64));
#if defined(__SSE2__)
      if(e.bits==8){
         for(unsigned k=0;k<64;++k)pool.transposed[i*32+k/2][2*b+k%2]=a.qy[k];
         continue;
      }
      pool.scales[i * n + b] = a.d_y;
#if !defined(__AVX2__)
      if (n == 8 && pool.byte_pairs) {
        auto &dst = pool.pairs[i];
        if (expert >= 0)
          dst.bias[0][b] = a.sum_qy;
        else
          for (unsigned h = 0; h < 2; ++h)
            dst.bias[h][b] = 8 * std::accumulate(a.qy + 32 * h, a.qy + 32 * h + 32, 0);
        for (unsigned k = 0; k < 32; ++k) {
          const unsigned stride = expert >= 0 ? 8 : 16;
          auto offset = 2 * stride * (k / stride) + k % stride;
          dst.values[k][2 * b] = a.qy[offset];
          dst.values[k][2 * b + 1] = a.qy[offset + stride];
        }
        continue;
      }
#endif
      for (int k = 0; k < 8; ++k) {
        auto q = _mm_loadu_si64(a.qy + k * 8);
        auto wide = _mm_unpacklo_epi8(q, _mm_cmpgt_epi8(_mm_setzero_si128(), q));
#if defined(__AVX2__)
        if (n == 8)
          pool.expanded[i * n + k].lanes[2 * (b % 4) + b / 4] = wide;
        else
#endif
          pool.expanded[i * n + b].lanes[k] = wide;
      }
#endif
    }
  auto dispatch = [&]<unsigned N>() {
    pool.each([&](unsigned id) {
      if(e.bits==8) shared8<N>(w.data<Q8Weight>(e),pool,id,y,rows,cols);
      else if (expert < 0)
        strip<4, N>(w.data<block_q4_0x4_arm>(e), pool, id, y, rows, cols);
      else
        strip<2, N>(w.data<block_q2_0x2_arm>(e) + expert * rows / 2 * (cols / 64), pool,
                    id, y, rows, cols);
    });
  };
  if (n == 8)
    dispatch.template operator()<8>();
  else if (n == 4)
    dispatch.template operator()<4>();
  else
    dispatch.template operator()<0>();
}
Batch project(Workers &pool, const Weights &w, std::string_view name, const Batch &x,
              unsigned rows, int expert = -1) {
  Batch y(x.size(), Vec(rows));
  project_into(pool, w, name, x, y, rows, expert);
  return y;
}

struct Mix {
  Batch x, inject;
};
Mix mix(Workers &pool, const Weights &w, const Name &p, Batch norm, bool inject = true) {
  const auto weights = w.vec(p + "norm", W);
  for (auto &row : norm)
    for (unsigned j = 0; j < W; j += H)
      rms(std::span(row).subspan(j, H), weights.subspan(j, H), 1e-6f / 256);
  auto down = project(pool, w, p + "down", norm, 320);
  for (auto &row : down)
    for (auto &x : row)
      x = silu(x);
  auto up = project(pool, w, p + "up", down, W);
  Mix out{Batch(norm.size(), Vec(H)), {}};
  for (size_t b = 0; b < norm.size(); ++b)
    for (unsigned i = 0; i < W; ++i)
      out.x[b][i % H] += .25f * sigmoid(up[b][i]) * norm[b][i];
  if (inject) {
    out.inject = project(pool, w, p + "inject", norm, 4);
    for (auto &row : out.inject)
      for (auto &x : row)
        x = 2 * sigmoid(x);
  }
  return out;
}
void add(Batch &residual, const Batch &delta, const Batch &inject) {
  for (size_t b = 0; b < residual.size(); ++b)
    for (unsigned i = 0; i < W; ++i)
      residual[b][i] += inject[b][i / H] * delta[b][i % H];
}
Batch moe(Workers &pool, const Weights &w, const Name &p, const Batch &x) {
  auto ffn = [&](const Batch &in, int expert) {
    Name suffix = expert < 0 ? "_shexp" : "_exps";
    auto gate = project(pool, w, p + "ffn_gate" + suffix, in, I, expert);
    auto up = project(pool, w, p + "ffn_up" + suffix, in, I, expert);
    for (size_t b = 0; b < in.size(); ++b)
      for (unsigned i = 0; i < I; ++i)
        up[b][i] *= silu(gate[b][i]);
    return project(pool, w, p + "ffn_down" + suffix, up, H, expert);
  };
  auto y = ffn(x, -1);
  auto logits = project(pool, w, p + "ffn_gate_inp", x, 512);
  std::array<Arena<std::pair<unsigned, float>>, 512> routes;
  for (unsigned b = 0; b < x.size(); ++b) {
    auto scale = sigmoid(dot(x[b], w.vec(p + "ffn_gate_inp_shexp", H)));
    for (auto &v : y[b])
      v *= scale;
    std::array<unsigned, 512> idx;
    std::iota(idx.begin(), idx.end(), 0);
    auto &l = logits[b];
    std::partial_sort(
        idx.begin(), idx.begin() + 10, idx.end(),
        [&](unsigned i, unsigned j) { return l[i] == l[j] ? i < j : l[i] > l[j]; });
    float sum = 0, top = l[idx[0]];
    for (int i = 0; i < 10; ++i)
      sum += (l[idx[i]] = std::exp(l[idx[i]] - top));
    for (int i = 0; i < 10; ++i)
      routes[idx[i]].emplace_back(b, l[idx[i]] / sum);
  }
  for (unsigned e = 0; e < 512; ++e)
    if (!routes[e].empty()) {
      Batch in;
      for (auto [b, prob] : routes[e])
        in.push_back(x[b]);
      auto delta = ffn(in, e);
      unsigned t = 0;
      for (auto [b, prob] : routes[e]) {
        for (unsigned j = 0; j < H; ++j)
          y[b][j] += prob * delta[t][j];
        ++t;
      }
    }
  return y;
}

struct Gdn {
  Vec conv, ssm;
  void ensure() {
    conv.resize(3 * C);
    ssm.resize(48 * D * D);
  }
};
using Snapshot = std::array<Gdn, 9>;
using Ring = std::array<Snapshot, 9>;
Batch gdn(Workers &pool, const Weights &w, const Name &p, const Batch &x, Ring &ring,
          unsigned active, unsigned layer) {
  auto qkv = project(pool, w, p + "attn_qkv", x, C);
  auto z = project(pool, w, p + "attn_gate", x, V);
  auto alpha = project(pool, w, p + "ssm_alpha", x, 48);
  auto beta = project(pool, w, p + "ssm_beta", x, 48);
  auto kernel = w.vec(p + "ssm_conv1d", 4 * C), dt = w.vec(p + "ssm_dt", 48),
       A = w.vec(p + "ssm_a", 48);
  auto norm = w.vec(p + "ssm_norm", D);
  Batch y(x.size(), Vec(V));
  ring[active][layer].ensure();
  for (unsigned b = 0; b < x.size(); ++b) {
    auto &prev = ring[(active + b) % 9][layer];
    auto &next = ring[(active + b + 1) % 9][layer];
    next.ensure();
    std::copy(prev.conv.begin() + C, prev.conv.end(), next.conv.begin());
    std::copy(qkv[b].begin(), qkv[b].end(), next.conv.begin() + 2 * C);
    auto &a = qkv[b];
    for (unsigned j = 0; j < C; ++j) {
      float v = kernel[4 * j + 3] * a[j];
      for (unsigned k = 0; k < 3; ++k)
        v += kernel[4 * j + k] * prev.conv[k * C + j];
      a[j] = silu(v);
    }
    for (unsigned j = 0; j < 2 * K; j += D) {
      auto u = std::span(a).subspan(j, D);
      float scale = 1 / std::sqrt(dot(u, u) + 1e-6f);
      if (j < K)
        scale /= std::sqrt(float(D));
      for (auto &val : u)
        val *= scale;
    }
    pool.each([&](unsigned id) {
      for (unsigned h = id; h < 48; h += pool.count) {
        // GGUF tiles value heads by key group: head h uses key h%16.
        auto q = View(a).subspan(h % 16 * D, D), k = View(a).subspan(K + h % 16 * D, D);
        auto v = View(a).subspan(2 * K + h * D, D);
        auto state = std::span(next.ssm).subspan(h * D * D, D * D);
        auto old = View(prev.ssm).subspan(h * D * D, D * D);
        auto out = std::span(y[b]).subspan(h * D, D);
        float rate = alpha[b][h] + dt[h];
        float decay = std::exp(
            A[h] * (std::max(rate, 0.f) + std::log1p(std::exp(-std::abs(rate)))));
        float gain = sigmoid(beta[b][h]);
        std::array<float, D> delta{};
        for (unsigned i = 0; i < D; ++i)
          for (unsigned j = 0; j < D; ++j) {
            state[i * D + j] = decay * old[i * D + j];
            delta[j] += k[i] * state[i * D + j];
          }
        for (unsigned j = 0; j < D; ++j)
          delta[j] = (v[j] - delta[j]) * gain;
        for (unsigned i = 0; i < D; ++i)
          for (unsigned j = 0; j < D; ++j) {
            state[i * D + j] += k[i] * delta[j];
            out[j] += q[i] * state[i * D + j];
          }
        rms(out, norm);
        for (unsigned j = 0; j < D; ++j)
          out[j] *= sigmoid(z[b][h * D + j]);
      }
    });
  }
  return project(pool, w, p + "ssm_out", y, H);
}
struct alignas(64) KV {
  std::array<uint16_t, 512> key, value;
};
struct Attention {
  // Reserve address space once. The OS commits pages on first access.
  std::unique_ptr<KV[]> rows = std::make_unique_for_overwrite<KV[]>(262144);
  Arena<std::array<float, D>> pooled;
  alignas(64) std::array<std::array<float, D>, 16> pending{};
  KV &at(unsigned pos) { return rows[pos]; }
};
Batch qsa(Workers &pool, const Weights &w, const Name &p, const Batch &x,
          Attention &cache, unsigned base) {
  auto query = project(pool, w, p + "attn_q", x, 2 * V);
  auto key = project(pool, w, p + "attn_k", x, 512);
  auto value = project(pool, w, p + "attn_v", x, 512);
  auto iq = project(pool, w, p + "indexer.q_proj", x, 512);
  auto ik = project(pool, w, p + "indexer.k_proj", x, D);
  auto qn = w.vec(p + "attn_q_norm", 256), kn = w.vec(p + "attn_k_norm", 256);
  auto iqn = w.vec(p + "indexer.q_norm", D), ikn = w.vec(p + "indexer.k_norm", D);
  Batch y(x.size(), Vec(V));
  for (unsigned b = 0; b < x.size(); ++b) {
    unsigned pos = base + b;
    auto &kv = cache.at(pos);
    for (unsigned j : {0, 256}) {
      auto k = std::span(key[b]).subspan(j, 256);
      rms(k, kn);
      rotate(k, pos);
    }
    std::transform(key[b].begin(), key[b].end(), kv.key.begin(), to_fp16);
    std::transform(value[b].begin(), value[b].end(), kv.value.begin(), to_fp16);
    std::copy(ik[b].begin(), ik[b].end(), cache.pending[pos & 15].begin());
    const unsigned groups = (pos + 1) / 4;
    if (pos % 4 == 3) {
      if (cache.pooled.size() < groups)
        cache.pooled.emplace_back();
      auto &avg = cache.pooled[groups - 1];
      avg.fill(0);
      for (unsigned t = pos - 3; t <= pos; ++t)
        for (unsigned j = 0; j < D; ++j)
          avg[j] += .25f * cache.pending[t & 15][j];
      rms(avg, ikn);
      rotate(avg, pos - 3);
    }
    Arena<unsigned> selected(groups);
    std::iota(selected.begin(), selected.end(), 0);
    if (groups > 512) {
      for (unsigned i = 0; i < 4; ++i) {
        auto q = std::span(iq[b]).subspan(i * D, D);
        rms(q, iqn);
        rotate(q, pos);
      }
      Vec scores(groups);
      pool.each([&](unsigned id) {
        for (unsigned t = id; t < groups; t += pool.count)
          for (unsigned h = 0; h < 4; ++h)
            scores[t] +=
                std::max(0.f, dot(View(iq[b]).subspan(h * D, D), cache.pooled[t]));
      });
      std::partial_sort(selected.begin(), selected.begin() + 512, selected.end(),
                        [&](unsigned i, unsigned j) {
                          return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
                        });
      selected.resize(512);
      std::sort(selected.begin(), selected.end());
    }
    Arena<unsigned> tokens;
    tokens.reserve(2052);
    for (auto g : selected)
      for (unsigned t = 4 * g; t < 4 * g + 4; ++t)
        tokens.push_back(t);
    for (unsigned t = groups * 4; t <= pos; ++t)
      tokens.push_back(t);
    pool.each([&](unsigned id) {
      alignas(64) std::array<float, 2052> buf;
      auto probs = std::span(buf).first(tokens.size());
      for (unsigned h = id; h < 24; h += pool.count) {
        auto q = std::span(query[b]).subspan(h * 512, 256);
        auto o = std::span(y[b]).subspan(h * 256, 256);
        rms(q, qn);
        rotate(q, pos);
        const unsigned k = h / 12 * 256;
        for (size_t t = 0; t < tokens.size(); ++t) {
          auto &row = cache.at(tokens[t]).key;
          float score = 0;
          for (unsigned j = 0; j < 256; ++j)
            score += q[j] * from_fp16(row[k + j]);
          probs[t] = score / 16;
        }
        const float mx = *std::max_element(probs.begin(), probs.end());
        float sum = 0;
        for (auto &val : probs)
          sum += (val = std::exp(val - mx));
        for (size_t t = 0; t < tokens.size(); ++t) {
          auto &row = cache.at(tokens[t]).value;
          for (unsigned j = 0; j < 256; ++j)
            o[j] += probs[t] * from_fp16(row[k + j]);
        }
        for (unsigned j = 0; j < 256; ++j)
          o[j] *= sigmoid(query[b][h * 512 + 256 + j]) / sum;
      }
    });
  }
  return project(pool, w, p + "attn_output", y, H);
}
} // namespace

struct CpuTailExecutor::State {
  Workers pool;
  static constexpr size_t residual_space = 2 << 20;
  std::unique_ptr<std::byte[]> work =
      std::make_unique_for_overwrite<std::byte[]>(26 << 20);
  Weights w;
  Ring ring;
  std::array<Attention, 4> attn;
  unsigned active = 0, position = 0, staged = 0;
};
Result<CpuTailExecutor> CpuTailExecutor::open(std::string_view path) try {
  auto cap = enforce_host_limit();
  if (!cap.ok())
    return cap.error();
  int fd = ::open(std::string(path).c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    return Error{ErrCode::IoError, errno, "open tail weights"};
  struct stat s{};
  if (fstat(fd, &s) || !S_ISREG(s.st_mode) || s.st_size < 64 ||
      s.st_size > (12LL << 30)) {
    close(fd);
    return Error{ErrCode::ModelMismatch, 0, "invalid tail file size"};
  }
  auto ptr = mmap(nullptr, s.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  int err = errno;
  close(fd);
  if (ptr == MAP_FAILED)
    return Error{ErrCode::IoError, err, "map tail weights"};
  std::shared_ptr<void> owner(ptr, [bytes = s.st_size](void *p) { munmap(p, bytes); });
  CpuTailExecutor out;
  out.state_ = std::make_shared<State>();
  out.state_->w.mapping = std::move(owner);
  out.state_->w.parse(s.st_size);
  for (auto &cache : out.state_->attn)
    cache.pooled.reserve(65536);
  for (auto &slot : out.state_->ring)
    for (auto &cell : slot)
      cell.ensure();
  out.state_->pool.start();
  return out;
} catch (const std::bad_alloc &) {
  return Error{ErrCode::OutOfMemory, 0, "tail allocation"};
} catch (const std::exception &e) {
  return Error{ErrCode::ModelMismatch, 0, e.what()};
}

Result<void> CpuTailExecutor::forward_tail_block(std::span<const uint16_t> in,
                                                 uint32_t base, uint32_t B,
                                                 std::span<uint16_t> out,
                                                 std::span<uint16_t> taps) try {
  if (!state_)
    return Error{ErrCode::InvalidArg, 0, "open packed tail before forward"};
  auto &s = *state_;
  if (!B || B > 8 || base != s.position || base > 262144 - B || in.size() != B * W ||
      out.size() != B * H || taps.size() != B * 2 * H)
    return Error{ErrCode::InvalidArg, 0, "tail position, width, or tensor shape"};
  auto pin = pin_compute(0);
  if (!pin.ok())
    return pin.error();
  s.staged = 0;
  auto workspace = std::span(s.work.get(), 26 << 20);
  Frame outer(workspace.first(State::residual_space));
  Batch residual(B, Vec(W));
  for (unsigned b = 0; b < B; ++b)
    std::transform(in.begin() + b * W, in.begin() + (b + 1) * W, residual[b].begin(),
                   from_fp16);
  unsigned g = 0, a = 0;
  for (unsigned layer = 35; layer <= 47; ++layer) {
    Frame layer_scratch(workspace.subspan(State::residual_space));
    Name p = "blk.";
    p += std::to_string(layer).c_str();
    p += ".";
    auto attn = mix(s.pool, s.w, p + "hc_attn_", residual);
    auto delta = layer % 4 == 3 ? qsa(s.pool, s.w, p, attn.x, s.attn[a++], base)
                                : gdn(s.pool, s.w, p, attn.x, s.ring, s.active, g++);
    add(residual, delta, attn.inject);
    auto ffn = mix(s.pool, s.w, p + "hc_ffn_", residual);
    add(residual, moe(s.pool, s.w, p, ffn.x), ffn.inject);
    if (layer == 35 || layer == 45) {
      for (unsigned b = 0; b < B; ++b)
        for (unsigned i = 0; i < H; ++i) {
          float mean = 0;
          for (unsigned c = 0; c < 4; ++c)
            mean += residual[b][i + H * c] * .25f;
          taps[(b * 2 + (layer == 45)) * H + i] = to_fp16(mean);
        }
    }
  }
  Frame final_scratch(workspace.subspan(State::residual_space));
  auto y = mix(s.pool, s.w, "output_hc_", residual, false);
  for (unsigned b = 0; b < B; ++b)
    std::transform(y.x[b].begin(), y.x[b].end(), out.begin() + b * H, to_fp16);
  s.staged = B;
  return {};
} catch (const std::bad_alloc &) {
  return Error{ErrCode::OutOfMemory, 0, "tail scratch allocation"};
} catch (const std::exception &e) {
  return Error{ErrCode::ModelMismatch, 0, e.what()};
}

void CpuTailExecutor::commit_tail_gdn_ring(uint32_t drafts) noexcept {
  if (!state_ || drafts >= state_->staged)
    return;
  auto &s = *state_;
  // Rejected KV rows and incomplete pooled keys are overwritten by the
  // next call. The preceding 3 pending keys survive an 8-wide verification.
  s.active = (s.active + drafts + 1) % 9;
  s.position += drafts + 1;
  s.staged = 0;
}
} // namespace tiinyqwen
