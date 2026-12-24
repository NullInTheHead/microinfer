#pragma once

#include "kernels.h"

namespace qwen {

// Q2MI v1 supports only the published checkpoint and a small test shape.
// Validate the complete header before allocating any weight or cache buffer.
struct Config {
    int width, heads, kv_heads, intermediate, layers, vocab, context;
    int head_dim() const { return width / heads; }
    int kv_width() const { return head_dim() * kv_heads; }

    static Config read(Reader &reader) {
        check(reader.word() == 0x494d3251 && reader.word() == 1, "expected Q2MI v1");
        std::array<uint32_t, 7> dims;
        for (auto &value : dims) {
            value = reader.word();
        }
        constexpr std::array<uint32_t, 7> full{896, 14, 2, 4864, 24, 151936, 2048};
        constexpr std::array<uint32_t, 7> tiny{64, 4, 2, 96, 2, 83, 32};
        check(dims == full || dims == tiny, "unsupported Qwen shape");
        return {int(dims[0]), int(dims[1]), int(dims[2]), int(dims[3]),
                int(dims[4]), int(dims[5]), int(dims[6])};
    }
};

struct Layer {
    Vec input_norm;
    Affine query, key, value;
    Matrix output;
    Vec post_norm;
    Matrix gate, up, down;

    Layer(Reader &r, const Config &c)
        : input_norm(r.vec(c.width)), query(r, c.width, c.width), key(r, c.width, c.kv_width()),
          value(r, c.width, c.kv_width()), output(r.matrix(c.width, c.width)),
          post_norm(r.vec(c.width)), gate(r.matrix(c.intermediate, c.width)),
          up(r.matrix(c.intermediate, c.width)), down(r.matrix(c.width, c.intermediate)) {}
};

struct Model {
    Config config;
    Matrix token;
    std::vector<Layer> blocks;
    Vec norm;

    explicit Model(Reader &r)
        : config(Config::read(r)), token(r.matrix(config.vocab, config.width)) {
        blocks.reserve(config.layers);
        for (int i = 0; i < config.layers; ++i) {
            blocks.emplace_back(r, config);
        }
        norm = r.vec(config.width);
        r.finish();
    }
};

inline Vec rms_norm(const Vec &x, const Vec &weights) {
    Vec out(x.size());
    for (size_t base = 0; base < x.size(); base += weights.size()) {
        double squares = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            const double value = x[base + i];
            squares += value * value;
        }
        float inv = 1.0f / std::sqrt(float(squares / weights.size()) + 1e-6f);
        for (size_t i = 0; i < weights.size(); ++i) {
            out[base + i] = (x[base + i] * inv) * weights[i];
        }
    }
    return out;
}

class Rotary {
    int half;
    Vec cosine, sine;

  public:
    explicit Rotary(const Config &c)
        : half(c.head_dim() / 2), cosine(c.context * half), sine(cosine.size()) {
        for (int i = 0; i < half; ++i) {
            float inv = 1.0f / std::pow(1000000.0f, float(i) / half);
            for (int pos = 0; pos < c.context; ++pos) {
                cosine[pos * half + i] = std::cos(pos * inv);
                sine[pos * half + i] = std::sin(pos * inv);
            }
        }
    }
    // Qwen pairs channel i with i + head_dim/2.
    void apply(float *row, int heads, int pos) const {
        for (int head = 0; head < heads; ++head, row += 2 * half) {
            for (int i = 0; i < half; ++i) {
                const float a = row[i], b = row[i + half];
                const float c = cosine[pos * half + i], s = sine[pos * half + i];
                row[i] = a * c - b * s;
                row[i + half] = a * s + b * c;
            }
        }
    }
};

class Decoder {
    const Model &model;
    const Config &c;
    Pool pool;
    Rotary rotary;
    struct Cache {
        Vec keys, values;
        explicit Cache(int count) : keys(count), values(count) {}
    };
    std::vector<Cache> cache;
    int used = 0;

    Vec linear(const Vec &x, const Affine &a) { return project(x, a.weight, a.bias, pool, 32); }

    Vec attention(const Vec &x, const Layer &layer, Cache &kv) {
        const int count = int(x.size()) / c.width, stride = c.kv_width(), dim = c.head_dim();
        Vec q = linear(x, layer.query);
        Vec k = linear(x, layer.key);
        Vec v = linear(x, layer.value);
        for (int t = 0; t < count; ++t) {
            rotary.apply(q.data() + t * c.width, c.heads, used + t);
            rotary.apply(k.data() + t * stride, c.kv_heads, used + t);
        }
        std::copy(k.begin(), k.end(), kv.keys.begin() + used * stride);
        std::copy(v.begin(), v.end(), kv.values.begin() + used * stride);
        Vec output(x.size());
        const float scale = 1.0f / std::sqrt(float(dim));
        pool.run([&](int id) {
            std::array<float, 2048> scores;
            for (int index = id; index < c.heads * count; index += pool.count) {
                const int length = used + index / c.heads + 1;
                // Consecutive query heads share one key/value head. Never expand the cache.
                const int group = (index % c.heads) / (c.heads / c.kv_heads);
                auto query = q.data() + index * dim;
                auto keys = kv.keys.data() + group * dim;
                auto values = kv.values.data() + group * dim;
                for (int j = 0; j < length; ++j) {
                    scores[j] = dot(query, keys + j * stride, dim) * scale;
                }
                softmax(scores.data(), length);
                float *dest = output.data() + index * dim;
                for (int j = 0; j < length; ++j) {
                    for (int i = 0; i < dim; ++i) {
                        dest[i] += scores[j] * values[j * stride + i];
                    }
                }
            }
        });
        return project(output, layer.output, {}, pool, 32);
    }

    Vec feed_forward(const Vec &x, const Layer &layer) {
        Vec gate = project(x, layer.gate, {}, pool, 32);
        Vec up = project(x, layer.up, {}, pool, 32);
        for (size_t i = 0; i < gate.size(); ++i) {
            gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
        }
        return project<4864>(gate, layer.down, {}, pool, 32);
    }

  public:
    Decoder(const Model &m, int threads) : model(m), c(m.config), pool(threads), rotary(c) {
        for (int i = 0; i < c.layers; ++i) {
            cache.emplace_back(c.context * c.kv_width());
        }
    }

    void reset() { used = 0; }
    Vec forward(const std::vector<int> &ids, std::ostream *trace = nullptr) {
        check(!ids.empty() && ids.size() <= size_t(c.context - used), "invalid sequence length");
        Vec x(ids.size() * c.width);
        for (size_t t = 0; t < ids.size(); ++t) {
            check(ids[t] >= 0 && ids[t] < c.vocab, "token outside vocabulary");
            model.token.unpack(ids[t], x.data() + t * c.width);
        }
        auto dump = [&] {
            if (trace) {
                trace->write(reinterpret_cast<const char *>(x.data()), x.size() * sizeof(float));
            }
        };
        auto add = [&](const Vec &residual) {
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] += residual[i];
            }
        };
        for (int i = 0; i < c.layers; ++i) {
            dump();
            const auto &layer = model.blocks[i];
            add(attention(rms_norm(x, layer.input_norm), layer, cache[i]));
            add(feed_forward(rms_norm(x, layer.post_norm), layer));
        }
        used += int(ids.size());
        x = rms_norm(x, model.norm);
        dump();
        return project(Vec(x.end() - c.width, x.end()), model.token, {}, pool, 32);
    }
};
} // namespace qwen
