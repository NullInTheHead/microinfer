#pragma once

#include "kernels.h"

namespace ordered {

// Parallel variance update. A group carries the sum of squared deviations,
// so merging groups needs no second pass over the source activations.
struct Moments {
    int count{};
    float mean{};
    float m2{};

    void add(float value) {
        float delta = value - mean;
        ++count;
        mean = std::fma(delta, 1.0f / count, mean);
        m2 = std::fma(delta, value - mean, m2);
    }

    void merge(const Moments &rhs, bool reduce = false) {
        if (rhs.count == 0) {
            return;
        }
        int total = count + rhs.count;
        float ratio = float(rhs.count) / total;
        float delta = rhs.mean - mean;
#ifdef ARM_PARITY_MATH
        // The vector merge rounds the product. The final scalar merge contracts it.
        mean = reduce ? std::fma(delta, ratio, mean) : mean + delta * ratio;
#else
        mean = std::fma(delta, ratio, mean);
#endif
        if (reduce) {
            m2 += rhs.m2 + delta * delta * ratio * count;
        } else {
            m2 = std::fma(delta * count, delta * ratio, m2 + rhs.m2);
        }
        count = total;
    }
};

// Match the four-lane FP32 reduction tree on the tested AArch64 CPU.
// Each leaf contains up to sixteen entries from a single lane. The loader
// bounds the model width at 768, so at most twelve leaves per lane are needed.
inline Moments row(const float *x, int width) {
    constexpr int lanes = 4, leaf = lanes * 16;
    Moments result;
    for (int lane = 0; lane < lanes; ++lane) {
        std::array<Moments, 5> partial{};
        int leaves = 0;
        for (int base = 0; base < width; base += leaf) {
            Moments group;
            for (int pos = base + lane; pos < std::min(width, base + leaf); pos += lanes) {
                group.add(x[pos]);
            }
            int level = 0;
            for (int n = ++leaves; n % 2 == 0; n /= 2) {
                partial[level].merge(group);
                group = partial[level];
                partial[level++] = {};
            }
            partial[level] = group;
        }
        Moments lane_summary;
        for (const auto &group : partial) {
            lane_summary.merge(group);
        }
        result.merge(lane_summary, true);
    }
    return result;
}

inline void normalize(Vec &x, const Norm &norm) {
    int d = int(norm.gamma.size());
    for (size_t i = 0; i < x.size(); i += d) {
        auto stats = row(x.data() + i, d);
        float inv = 1.0f / std::sqrt(stats.m2 / d + 1e-5f);
        for (int j = 0; j < d; ++j) {
            float normalized = (x[i + j] - stats.mean) * inv;
            x[i + j] = normalized * norm.gamma[j] + norm.beta[j];
        }
    }
}
// Use bias as the initial accumulator and visit the reduction dimension
// in increasing order. Vectorize over tokens, never over partial sums.
// This keeps the same arithmetic for prefill and one-token decode.
inline Vec dense(const Vec &x, const Matrix &w, const Vec &bias, Pool &pool) {
    int k = w.cols, n = w.rows, tokens = int(x.size()) / k;
    check(w.bits == 32, "ordered projections require FP32 weights");
    check(bias.empty() || int(bias.size()) == n, "invalid bias width");
    Vec out(tokens * n);
    if (tokens == 1) {
        pool.run([&](int worker) {
            for (int row = n * worker / pool.count; row < n * (worker + 1) / pool.count; ++row) {
                float total = bias.empty() ? 0.0f : bias[row];
                const float *weights = w.fp.data() + row * k;
                for (int i = 0; i < k; ++i) {
                    total = std::fma(x[i], weights[i], total);
                }
                out[row] = total;
            }
        });
        return out;
    }
    Vec columns(x.size());
    for (int i = 0; i < k; ++i) {
        for (int t = 0; t < tokens; ++t) {
            columns[i * tokens + t] = x[t * k + i];
        }
    }

    pool.run([&](int worker) {
        constexpr int tile = 32;
        std::array<float, tile> acc;
        for (int row = n * worker / pool.count; row < n * (worker + 1) / pool.count; ++row) {
            const float *weights = w.fp.data() + row * k;
            for (int t = 0; t < tokens; t += tile) {
                const int size = std::min(tile, tokens - t);
                std::fill_n(acc.begin(), size, bias.empty() ? 0.0f : bias[row]);
                for (int i = 0; i < k; ++i) {
                    const float *input = columns.data() + i * tokens + t;
                    for (int j = 0; j < size; ++j) {
                        acc[j] = std::fma(input[j], weights[i], acc[j]);
                    }
                }
                for (int j = 0; j < size; ++j) {
                    out[(t + j) * n + row] = acc[j];
                }
            }
        }
    });
    return out;
}

inline Vec linear(const Vec &x, const Affine &layer, Pool &pool) {
    return dense(x, layer.weight, layer.bias, pool);
}
} // namespace ordered
