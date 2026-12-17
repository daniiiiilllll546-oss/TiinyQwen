#include <cmath>
#include <algorithm>
#include "tiinyqwen/cpu_tail/cpu_tail_executor.hpp"
#include <cassert>
#include <numeric>
#include <random>
using namespace tiinyqwen;
int main() {
  std::mt19937 rng(193);
  for (int round = 0; round < 1024; ++round) {
    block_q2_0_ggml a[2];
    block_q4_0_ggml b[4];
    for (auto &row : a) {
      row.d = static_cast<uint16_t>(rng());
      for (auto &q : row.qs)
        q = rng();
    }
    for (auto &row : b) {
      row.d = static_cast<uint16_t>(rng());
      for (auto &q : row.qs)
        q = rng();
    }
    const auto w2 = pack_q2(a);
    const auto w4 = pack_q4(b);
    assert(w2.d0 == a[0].d && w2.d1 == a[1].d);
    for (int r = 0; r < 4; ++r)
      assert(w4.d[r] == b[r].d);
    std::array<block_q8_0_s64, 8> y{};
    for (auto &v : y) {
      for (auto &q : v.qy)
        q = round < 2 ? (round ? 127 : -128) : int(rng() % 256) - 128;
      v.sum_qy = std::accumulate(v.qy, v.qy + 64, 0);
    }
    const size_t batch = round % 8 + 1;
    std::array<Dot2, 8> d2;
    std::array<Dot4, 8> d4;
    dot_q2(w2, std::span(y).first(batch), d2);
    for (size_t t = 0; t < batch; ++t) {
      assert(d2[t] == dot_q2_ref(w2, y[t]));
      for (int r = 0; r < 2; ++r) {
        int32_t expected = 0;
        for (int j = 0; j < 64; ++j)
          expected += (((a[r].qs[j / 4] >> (2 * (j % 4))) & 3) - 1) * y[t].qy[j];
        assert(d2[t][r] == expected);
      }
    }
    for (int h : {0, 1}) {
      dot_q4(w4, std::span(y).first(batch), d4, h);
      for (size_t t = 0; t < batch; ++t) {
        assert(d4[t] == dot_q4_ref(w4, y[t], h));
        for (int r = 0; r < 4; ++r) {
          int32_t expected = 0;
          for (int j = 0; j < 32; ++j)
            expected +=
                (((b[r].qs[j % 16] >> (4 * (j / 16))) & 15) - 8) * y[t].qy[32 * h + j];
          assert(d4[t][r] == expected);
        }
      }
    }
  }
  for (int n = 0; n < 1024; ++n) {
    float x[64];
    for (auto &v : x)
      v = (int(rng() % 1048576) - 524288) * 0x1p-10f;
    auto q = quantize_q8(x);
    int total = 0;
    for (int j = 0; j < 64; ++j) {
      int expected = std::clamp(std::round(x[j] / q.d_y), -127.f, 127.f);
      assert(q.qy[j] == expected);
      total += expected;
    }
    assert(q.sum_qy == total);
  }
  float x[64]{};
  auto zeros = quantize_q8(x);
  assert(zeros.sum_qy == 0 && zeros.d_y == 0);
  x[1] = -31.75f;
  x[63] = .5f;
  auto q = quantize_q8(x);
  assert(q.d_y == .25f && q.sum_qy == -125 && q.qy[1] == -127 && q.qy[63] == 2);
  assert(!CpuTailExecutor::open("/dev/null").ok());
  assert(!CpuTailExecutor{}.forward_tail_block({}, 0, 8, {}, {}).ok());
}
