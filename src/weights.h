#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <zlib.h>

using Vec = std::vector<float>;
using Bytes = std::vector<uint8_t>;

inline void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

inline float scale16(const uint8_t *p) {
    // Scales are nonnegative IEEE binary16 values.
    int x = p[0] | (p[1] << 8);
    int e = x >> 10;
    return std::ldexp(float((x & 1023) + (e ? 1024 : 0)), (e ? e : 1) - 25);
}

inline int nibble(int x) { return ((x & 15) ^ 8) - 8; }

struct Matrix {
    int rows, cols, bits;
    Vec fp;
    Bytes codes;

    int stride() const { return (cols / 32) * (2 + 4 * bits); }
    void unpack(int row, float *out) const {
        if (bits == 32) {
            std::copy_n(fp.data() + row * cols, cols, out);
            return;
        }
        auto p = codes.data() + row * stride();
        for (int j = 0; j < cols; j += 32, p += 2 + bits*4) {
            float s = scale16(p);
            for (int k = 0; k < 32; ++k) {
                int code = bits == 8 ? int(int8_t(p[2+k])) : nibble(p[2+k/2] >> (4*(k%2)));
                out[j+k] = s * code;
            }
        }
    }
};

class Reader {
    std::ifstream file;
    bool verbose;
public:
    explicit Reader(const char *path, bool show) : file(path, std::ios::binary), verbose(show) {
        check(bool(file), "cannot open weights");
    }
    uint32_t word() {
        uint32_t x;
        check(bool(file.read(reinterpret_cast<char*>(&x), 4)), "incomplete header");
        return x;
    }
    Matrix matrix(int rows, int cols, bool allow_quant = true) {
        int bits = int(word());
        auto bytes = word(), crc = word();
        check(bits == 32 || (allow_quant && (bits == 8 || bits == 4)), "invalid format");
        Matrix m{rows, cols, bits, {}, {}};
        size_t expected = size_t(rows) * (bits == 32 ? cols * 4 : m.stride());
        check(bytes == expected, "tensor size mismatch");
        if (bits == 32) m.fp.resize(bytes/4);
        else m.codes.resize(bytes);
        auto data = bits == 32 ? reinterpret_cast<uint8_t*>(m.fp.data()) : m.codes.data();
        check(bool(file.read(reinterpret_cast<char*>(data), bytes)), "truncated tensor");
        check(crc32(0, data, bytes) == crc, "tensor checksum mismatch");
        if (verbose) std::cout << rows << " x " << cols << "  " << bits << " bits  crc " << crc << '\n';
        return m;
    }
    Vec vec(int n) { return matrix(1, n, false).fp; }
    void finish() { check(file.peek() == EOF, "trailing data"); }
};

struct Affine {
    Matrix weight;
    Vec bias;
    Affine(Reader &r, int in, int out) : weight(r.matrix(out, in)), bias(r.vec(out)) {}
};

struct Norm {
    Vec gamma, beta;
    Norm(Reader &r, int d) : gamma(r.vec(d)), beta(r.vec(d)) {}
};

struct Layer {
    Norm ln1;
    Affine qkv, proj;
    Norm ln2;
    Affine up, down;
    Layer(Reader &r, int d) : ln1(r,d), qkv(r,d,3*d), proj(r,d,d), ln2(r,d),
                             up(r,d,4*d), down(r,4*d,d) {}
};

struct Model {
    int d, heads, layers, vocab, context;
    Matrix token, pos;
    std::vector<Layer> blocks;
    Norm final_norm;

    static int width(Reader &r) {
        check(r.word() == 0x464e494d && r.word() == 1, "expected MINF v1");
        return int(r.word());
    }
    static std::vector<Layer> load(Reader &r, int d, int count) {
        std::vector<Layer> result;
        for (int i = 0; i < count; ++i) result.emplace_back(r, d);
        return result;
    }
    static int limit(int v, int max) {
        check(v > 0 && v <= max, "invalid model dimension");
        return v;
    }
    explicit Model(Reader &r)
        : d(limit(width(r),768)), heads(limit(r.word(),12)), layers(limit(r.word(),12)),
          vocab(limit(r.word(),50257)), context(limit(r.word(),1024)),
          token(r.matrix(vocab,d)), pos(r.matrix(context,d,false)),
          blocks(load(r,d,layers)), final_norm(r,d) {
        check(d % 32 == 0 && d % heads == 0, "incompatible width");
        r.finish();
    }
};
