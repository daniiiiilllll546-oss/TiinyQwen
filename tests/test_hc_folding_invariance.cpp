#include "tiinyqwen/backend/mock_cpu_backend.hpp"
#include "tiinyqwen/core/model_config.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
using namespace tiinyqwen;
int main() {
    std::array<float, 2> x{3, 4}, w{0, 1}, z{-1, 2}, y{};
    assert(rmsnorm(x, w, y).ok() && y[0] == 0);
    assert(offset_rmsnorm(x, w, y).ok() && std::abs(y[1] - 8 / std::sqrt(12.500001)) < 1e-6);
    assert(gated_norm(x, z, w, Gate::Sigmoid, y).ok() && y[0] == 0);
    float v = y[1];
    assert(gated_norm(x, z, w, Gate::Swish, y).ok() && y[1] == 2 * v);
    std::array<float, 8> streams{1, 1, 2, 2, 4, 4, 8, 8}, normalized{};
    assert(grouped_offset_rmsnorm(streams, w, normalized).ok());
    for (unsigned i = 0; i < 8; i++)
        assert(std::abs(normalized[i] - 1 - (i % 2)) < 2e-6);
    std::mt19937 rng(93);
    std::uniform_real_distribution<float> rand(-1, 1);
    for (unsigned h : {2048, 2560}) {
        std::vector<float> r(4 * h), weights(h), branch(h), conv(4 * h), out(4 * h);
        std::array<float, 4> down{.7, -.4, .8, 1}, inject{.3, -1, 1, .6};
        for (auto &a : weights)
            a = rand(rng);
        for (auto &a : branch)
            a = 300 * rand(rng);
        for (auto &a : conv)
            a = 40 * rand(rng);
        double squares[4]{};
        for (unsigned i = 0; i < 4 * h; i++) {
            // Include almost-silent streams to make an unscaled epsilon observable.
            r[i] = i % h == 0 && i < 2 * h ? 250000.f : rand(rng) * (i < 2 * h ? 1000.f : .001f);
            squares[i / h] += double(r[i]) * r[i];
        }
        std::vector<double> ref(4 * h);
        for (unsigned j = 0; j < h; j++) {
            double mix = 0;
            for (unsigned s = 0; s < 4; s++)
                mix += r[s * h + j] / std::sqrt(squares[s] / h + 1e-6) * (1. + weights[j]) * down[s] * .25;
            for (unsigned s = 0; s < 4; s++) {
                auto i = s * h + j;
                ref[i] =
                    r[i] + inject[s] * .25 * mix * branch[j] + conv[i] / (1. + std::exp(-double(conv[i])));
            }
        }
        for (bool half : {false, true}) {
            assert(mock_hc_forward(r, weights, down, inject, branch, conv, out, true, half).ok());
            double diff = 0, base = 0, max_abs = 0;
            for (unsigned i = 0; i < 4 * h; i++) {
                diff += std::pow(ref[i] - 16. * out[i], 2);
                base += ref[i] * ref[i];
                max_abs = std::max(max_abs, std::abs(double(out[i])));
            }
            std::printf("H=%u FP%d peak=%.4f rel_l2=%.8g\n", h, half ? 16 : 32, max_abs,
                        std::sqrt(diff / base));
            assert(max_abs < 20000 && std::sqrt(diff / base) < (half ? 1.5e-3 : 1e-6));
        }
    }
}
