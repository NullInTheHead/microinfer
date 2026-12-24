#pragma once

#include "kernels.h"

#ifdef QWEN_ARM_PARITY
#include "ordered.h"
#include <sleef.h>
#endif

namespace qwen::math {
#ifdef QWEN_ARM_PARITY
// These choices reproduce the rounding of the tested AArch64 CPU reference.
// Keep them out of the ordinary decoder and its performance measurements.
template <int Width = 3072>
inline Vec project(const Vec &x, const Matrix &w, const Vec &bias, Pool &pool) {
    check(w.cols <= Width, "projection exceeds expected width");
    return ordered::dense(x, w, bias, pool);
}

inline float mean_square(const float *x, int width) {
    // PyTorch's AArch64 sum reduces eight four-lane vectors at a time.
    // The only supported widths (64 and 896) span at most two groups
    // of 16 iterations. Round the squares before accumulation.
    check(width == 896 || width == 64, "unexpected RMS width");
    std::array<float, 32> first{}, second{};
    for (int i = 0; i < width; ++i) {
        auto &group = i < 512 ? first : second;
        group[i % 32] += x[i] * x[i];
    }
    std::array<float, 8> partial{};
    for (int i = 0; i < 32; ++i) {
        partial[i % 8] += first[i] + second[i];
    }
    float total = 0;
    for (float value : partial) {
        total += value;
    }
    return total / width;
}

inline float dot(const float *x, const float *y, int n) {
    float result = 0;
    for (int i = 0; i < n; ++i) {
        result = std::fma(x[i], y[i], result);
    }
    return result;
}

inline float cos(float x) {
    return vgetq_lane_f32(Sleef_cosf4_u35(vdupq_n_f32(x)), 0);
}
inline float sin(float x) {
    return vgetq_lane_f32(Sleef_sinf4_u35(vdupq_n_f32(x)), 0);
}
inline float exp(float x) {
    return vgetq_lane_f32(Sleef_expf4_u10(vdupq_n_f32(x)), 0);
}
inline float add_product(float x, float y, float z) {
    return std::fma(x, y, z);
}

inline void softmax(float *scores, int count) {
    float top = *std::max_element(scores, scores + count);
    std::array<float, 4> sums{};
    for (int i = 0; i < count; ++i) {
        scores[i] = exp(scores[i] - top);
        sums[i % 4] += scores[i];
    }
    float inv = 1.0f / ((sums[0] + sums[2]) + (sums[1] + sums[3]));
    for (int i = 0; i < count; ++i) {
        scores[i] *= inv;
    }
}
#else
using ::dot;
using ::softmax;
using std::cos;
using std::exp;
using std::sin;

template <int Width = 3072>
inline Vec project(const Vec &x, const Matrix &w, const Vec &bias, Pool &pool) {
    return ::project<Width>(x, w, bias, pool, 32);
}

inline float mean_square(const float *x, int width) {
    double squares = 0;
    for (int i = 0; i < width; ++i) {
        double value = x[i];
        squares += value * value;
    }
    return float(squares / width);
}

inline float add_product(float x, float y, float z) {
    return x * y + z;
}
#endif
} // namespace qwen::math
