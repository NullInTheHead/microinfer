#pragma once
#include "kernels.h"
#include "profile.h"
#ifdef ARM_PARITY_MATH
#include "arm_math.h"
#endif
#ifdef ORDERED_FP32
#include "ordered.h"
#endif

struct KV {
    Vec keys, values;
    KV(int length) : keys(length), values(length) {}
};

class Engine {
    const Model &m;
    Pool pool;
    int tile, used = 0;
    std::vector<KV> cache;

    Vec attend(const Vec &qkv, KV &kv, int count) {
        int d = m.d, h = d / m.heads;
        Vec out(count * d);
        for (int t = 0; t < count; ++t) {
            auto q = qkv.data() + t * 3 * d;
            std::copy_n(q + d, d, kv.keys.data() + (t + used) * d);
            std::copy_n(q + 2 * d, d, kv.values.data() + (t + used) * d);
        }
        pool.run([&](int id) {
            std::array<float, 1024> scores;
            for (int t = id; t < count; t += pool.count) {
                int len = used + t + 1;
                for (int start = 0; start < d; start += h) {
                    auto q = qkv.data() + t * 3 * d + start;
                    auto dest = out.data() + t * d + start;
#ifdef ARM_PARITY_MATH
                    ordered::attention(q, kv.keys.data() + start, kv.values.data() + start, len, d,
                                       h, scores.data(), dest);
#else
                    for (int j = 0; j < len; ++j) {
                        scores[j] = dot(q, kv.keys.data() + j * d + start, h) / std::sqrt(float(h));
                    }
                    softmax(scores.data(), len);
                    for (int j = 0; j < len; ++j) {
                        auto value = kv.values.data() + j * d + start;
                        for (int k = 0; k < h; ++k) {
                            dest[k] += scores[j] * value[k];
                        }
                    }
#endif
                }
            }
        });
        return out;
    }
    Vec linear(const Vec &x, const Affine &a) {
#ifdef ORDERED_FP32
        return ordered::linear(x, a, pool);
#else
        return project(x, a.weight, a.bias, pool, tile);
#endif
    }
    static void layer_norm(Vec &x, const Norm &norm) {
#ifdef ORDERED_FP32
        ordered::normalize(x, norm);
#else
        normalize(x, norm);
#endif
    }

  public:
    Engine(const Model &model, int threads, int block) : m(model), pool(threads), tile(block) {
        check(tile > 0 && tile <= 1024, "tile must be 1..1024");
        for (int i = 0; i < m.layers; ++i) {
            cache.emplace_back(m.context * m.d);
        }
    }
    void reset() { used = 0; }
    Vec forward(const std::vector<int> &ids, bool all = false, std::ostream *trace = nullptr,
                Profile *profile = nullptr) {
        if (profile) {
            profile->start();
        }
        auto mark = [&](Profile::Stage stage) {
            if (profile) {
                profile->record(stage);
            }
        };
        check(!ids.empty() && ids.size() <= size_t(m.context - used), "invalid sequence length");
        int t = int(ids.size()), d = m.d;
        Vec x(t * d);
        auto dump = [&] {
            if (trace) {
                trace->write(reinterpret_cast<char *>(x.data()), x.size() * sizeof(float));
            }
        };
        for (int i = 0; i < t; ++i) {
            check(ids[i] >= 0 && ids[i] < m.vocab, "token outside vocabulary");
            m.token.unpack(ids[i], x.data() + i * d);
            for (int j = 0; j < d; ++j) {
                x[i * d + j] += m.pos.fp[(used + i) * d + j];
            }
        }
        dump();
        for (int i = 0; i < m.layers; ++i) {
            auto &b = m.blocks[i];
            Vec z = x;
            mark(Profile::Other);
            layer_norm(z, b.ln1);
            mark(Profile::LayerNorm);
            z = linear(attend(linear(z, b.qkv), cache[i], t), b.proj);
            for (size_t j = 0; j < x.size(); ++j) {
                x[j] += z[j];
            }
            mark(Profile::Attention);
            z = x;
            mark(Profile::Other);
            layer_norm(z, b.ln2);
            mark(Profile::LayerNorm);
            z = linear(z, b.up);
#ifdef ARM_PARITY_MATH
            ordered::gelu(z);
#else
            gelu(z);
#endif
            z = linear(z, b.down);
            for (size_t j = 0; j < x.size(); ++j) {
                x[j] += z[j];
            }
            mark(Profile::MLP);
            dump();
        }
        used += t;
        if (!all) {
            x = Vec(x.end() - d, x.end());
        }
        mark(Profile::Other);
        layer_norm(x, m.final_norm);
        mark(Profile::LayerNorm);
        Vec logits = project(x, m.token, {}, pool, tile);
        mark(Profile::Vocabulary);
        return logits;
    }
};
