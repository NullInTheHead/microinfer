#pragma once
#include "weights.h"
#include <arm_neon.h>
#include <limits>
#include <sleef.h>

namespace ordered {
// Range reduction and polynomial coefficients from Arm Optimized Routines
// expf, matching PyTorch's NEON attention kernel. See docs/fp32-parity.md.
inline float attention_exp(float x) {
    if (!(x > -87.3f && x < 87.3f)) {
        return std::exp(x);
    }
    float n = std::round(x * 0x1.715476p+0f);
    float r = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    float r2 = r * r;
    float high = std::fma(r, 0x1.0e4020p-7f, 0x1.573e2ep-5f);
    float low = std::fma(r, 0x1.555e66p-3f, 0x1.fffdb6p-2f);
    float p = std::fma(r2, std::fma(r2, high, low), 0x1.ffffecp-1f * r);
    return std::ldexp(1.0f + p, int(n));
}

inline void gelu(Vec &x) {
    // The feed-forward expansion has four channels per model dimension.
    check(x.size() % 4 == 0, "expected complete GELU vectors");
    for (size_t i = 0; i < x.size(); i += 4) {
        auto v = vld1q_f32(x.data() + i);
        auto cube = vmulq_f32(vmulq_f32(v, v), v);
        auto inner = vmulq_n_f32(vaddq_f32(v, vmulq_n_f32(cube, 0.044715f)), 0.7978845608f);
        auto factor = vaddq_f32(vdupq_n_f32(1), Sleef_tanhf4_u10(inner));
        vst1q_f32(x.data() + i, vmulq_f32(vmulq_n_f32(v, 0.5f), factor));
    }
}

// Accumulate the weighted values before dividing by the sum. Applying the
// reciprocal once avoids rounding every normalized attention probability.
inline void attention(const float *q, const float *key, const float *value, int len, int stride,
                      int width, float *scores, float *dest) {
    float scale = 1.0f / std::sqrt(float(width));
    float top = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < len; ++j) {
        float total = 0;
        for (int k = 0; k < width; ++k) {
            total = std::fma(q[k], key[j * stride + k], total);
        }
        scores[j] = total * scale;
        top = std::max(top, scores[j]);
    }
    // PyTorch uses a separate exponential for the partial vector at the end.
    const int full = len - len % 4;
    std::array<float, 4> sums{};
    for (int j = 0; j < len; ++j) {
        float weight = j < full ? attention_exp(scores[j] - top)
                                : vgetq_lane_f32(Sleef_expf4_u10(vdupq_n_f32(scores[j] - top)), 0);
        sums[j % 4] += weight;
        for (int k = 0; k < width; ++k) {
            dest[k] = std::fma(weight, value[j * stride + k], dest[k]);
        }
    }
    float inv = 1.0f / ((sums[0] + sums[2]) + (sums[1] + sums[3]));
    for (int k = 0; k < width; ++k) {
        dest[k] *= inv;
    }
}
} // namespace ordered
