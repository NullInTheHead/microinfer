// Empirical ceilings for a specific thread count. Times include worker dispatch.
#include "kernels.h"
#include <chrono>
#include <iostream>
using Clock = std::chrono::steady_clock;

template <class F> double fastest(F fn) {
    fn();
    double best = 1e20;
    for (int i = 0; i < 5; ++i) {
        auto t = Clock::now();
        fn();
        best = std::min(best, std::chrono::duration<double>(Clock::now() - t).count());
    }
    return best;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        return 1;
    }
    int threads = std::stoi(argv[1]);
    Pool pool(threads);
    constexpr int size = 16 * 1024 * 1024;
    Vec a(size, 1), b(size, 2), c(size, 3);
    double triad = fastest([&] {
        pool.run([&](int id) {
            for (int j = size * id / threads; j < size * (id + 1) / threads; ++j) {
                a[j] = b[j] + 1.125f * c[j];
            }
        });
        std::swap(a, c);
    });
    constexpr int steps = 2000000;
    Vec sums(threads);
    double fma = fastest([&] {
        pool.run([&](int id) {
#if defined(__aarch64__) && !defined(SCALAR)
            float32x4_t acc[8];
            for (int j = 0; j < 8; ++j)
                acc[j] = vdupq_n_f32(a[id] + j);
            auto scale = vdupq_n_f32(1.00000012f);
            auto x = vdupq_n_f32(b[id]);
            for (int i = 0; i < steps; ++i) {
                for (auto &v : acc)
                    v = vfmaq_f32(x, v, scale);
            }
            for (auto v : acc)
                sums[id] += vaddvq_f32(v);
#else
            float acc[32];
            for (int j = 0; j < 32; ++j)
                acc[j] = a[id] + j;
            for (int i = 0; i < steps; ++i)
                for (auto &v : acc)
                    v = std::fma(v, 1.00000012f, b[id]);
            for (float v : acc)
                sums[id] += v;
#endif
        });
    });
    std::cerr << "checksum " << sums.front() + sums.back() + c.back() << '\n';
    std::cout << threads << ' ' << 12.0 * size / triad / 1e9 << ' '
              << 2.0 * 32 * steps * threads / fma / 1e9 << '\n';
}
