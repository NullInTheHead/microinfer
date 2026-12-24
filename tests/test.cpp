#include "engine.h"
#include <random>

static void close(const Vec &a, const Vec &b, float eps = 1e-4f) {
    check(a.size() == b.size(), "shape");
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::abs(a[i] - b[i]) <= eps, "values differ");
    }
}

int main(int argc, char **argv) {
    check(argc == 2, "usage: test PATH");
    Vec a(180), b(180);
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> uniform(-1, 1);
    for (auto &v : a) {
        v = uniform(rng);
    }
    for (auto &v : b) {
        v = uniform(rng);
    }
    for (int n : {1, 7, 8, 15, 16, 17, 32, 127, 180}) {
        double expected = 0;
        for (int j = 0; j < n; ++j) {
            expected += double(a[j]) * b[j];
        }
        check(std::abs(dot(a.data(), b.data(), n) - expected) < 1e-5, "dot");
    }
    Vec logits{9000, 9000, -9000};
    softmax(logits.data(), 3);
    close(logits, {.5f, .5f, 0});
    Vec z{0, -1, 1};
    gelu(z);
    close(z, {0, -.158808f, .841192f});
    for (int i = 0; i < 16; ++i) {
        check(nibble(i) == (i < 8 ? i : i - 16), "signed nibble");
    }
    for (int bits : {4, 8}) {
        Matrix w{1, 96, bits, {}, {}};
        for (int j = 0; j < 3; ++j) {
            // Signed binary16 scales must work in both scalar and SIMD paths.
            w.codes.push_back(0);
            w.codes.push_back(j == 1 ? 0xbc : 0x3c); // -1 or +1
            w.codes.insert(w.codes.end(), 4 * bits, 0xFE);
        }
        Vec v(96);
        w.unpack(0, v.data());
        for (int j = 0; j < 96; ++j) {
            int sign = j / 32 == 1 ? -1 : 1;
            check(v[j] == sign * ((bits == 4 && j % 2) ? -1 : -2), "unpack");
        }
    }

    for (int bits : {4, 8}) {
        Matrix w{3, 768, bits, {}, {}};
        w.codes.resize(w.rows * w.stride());
        for (auto &b : w.codes) {
            b = uint8_t(rng());
        }
        for (size_t i = 0; i < w.codes.size(); i += bits * 4 + 2) {
            w.codes[i + 1] &= 0xbf;
        }
        Vec ref(w.cols), got(w.cols);
        for (int j = 0; j < w.rows; ++j) {
            w.unpack_scalar(j, ref.data());
            w.unpack(j, got.data());
            close(ref, got, 0);
        }
    }
    Reader reader(argv[1], false);
    Model m(reader);
    Vec constant(m.d, 12);
    normalize(constant, m.final_norm);
    close(constant, m.final_norm.beta);
    Engine cached(m, 2, 32), full(m, 1, 1);
    std::vector<int> prefix;
    for (int i = 0; i < m.context; ++i) {
        prefix.push_back(i % m.vocab);
        auto out = cached.forward({prefix.back()});
        if (i < 5 || i == 15 || i == 63 || i == m.context - 1) {
            full.reset();
            close(out, full.forward(prefix));
        }
    }
    try {
        cached.forward({1});
        return 1;
    } catch (const std::runtime_error &) {
    }
    cached.reset();
    try {
        cached.forward({m.vocab});
        return 1;
    } catch (const std::runtime_error &) {
    }
}
