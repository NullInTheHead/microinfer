#pragma once
#include "weights.h"
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#if defined(__aarch64__) && !defined(SCALAR)
#include <arm_neon.h>
#endif

// A single submitter owns the pool. The calling thread handles shard zero.
class Pool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable ready, done;
    int generation = 0, pending = 0;
    bool stop = false;
    std::function<void(int)> job;

  public:
    const int count;
    explicit Pool(int n) : count(n) {
        check(n >= 1 && n <= 32, "threads must be 1..32");
        for (int id = 1; id < n; ++id) {
            workers.emplace_back([this, id] {
                int seen = 0;
                std::unique_lock lock(mu);
                while (true) {
                    ready.wait(lock, [&] { return stop || seen != generation; });
                    if (stop) {
                        return;
                    }
                    seen = generation;
                    lock.unlock();
                    job(id);
                    lock.lock();
                    if (--pending == 0) {
                        done.notify_one();
                    }
                }
            });
        }
    }
    ~Pool() {
        {
            std::lock_guard lock(mu);
            stop = true;
        }
        ready.notify_all();
        for (auto &worker : workers) {
            worker.join();
        }
    }
    template <class Op> void run(Op op) {
        if (count == 1) {
            return op(0);
        }
        std::unique_lock lock(mu);
        pending = count - 1;
        job = op;
        ++generation;
        lock.unlock();
        ready.notify_all();
        op(0);
        lock.lock();
        done.wait(lock, [&] { return pending == 0; });
    }
};

inline float dot(const float *x, const float *y, int n) {
    int k = 0;
    float out = 0;
#if defined(__aarch64__) && !defined(SCALAR)
    float32x4_t a{}, b{}, c{}, d{};
    for (; k + 16 <= n; k += 16) {
        a = vfmaq_f32(a, vld1q_f32(x + k), vld1q_f32(y + k));
        b = vfmaq_f32(b, vld1q_f32(x + k + 4), vld1q_f32(y + k + 4));
        c = vfmaq_f32(c, vld1q_f32(x + k + 8), vld1q_f32(y + k + 8));
        d = vfmaq_f32(d, vld1q_f32(x + k + 12), vld1q_f32(y + k + 12));
    }
    out = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
#endif
    for (; k < n; ++k) {
        out += x[k] * y[k];
    }
    return out;
}

inline void normalize(Vec &x, const Norm &norm) {
    int d = int(norm.gamma.size());
    for (size_t i = 0; i < x.size(); i += d) {
        double mean = 0, var = 0;
        for (int j = 0; j < d; ++j) {
            mean += x[i + j];
        }
        mean /= d;
        for (int j = 0; j < d; ++j) {
            double diff = x[i + j] - mean;
            var += diff * diff;
        }
        double inv = 1 / std::sqrt(var / d + 1e-5);
        for (int j = 0; j < d; ++j) {
            x[i + j] = (x[i + j] - mean) * inv * norm.gamma[j] + norm.beta[j];
        }
    }
}

inline void softmax(float *x, int n) {
    float top = *std::max_element(x, x + n);
    double sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += (x[i] = std::exp(x[i] - top));
    }
    for (int i = 0; i < n; ++i) {
        x[i] /= sum;
    }
}

inline void gelu(Vec &x) {
    for (auto &v : x) {
        v = .5f * v * (1 + std::tanh(.7978845608f * v * (1 + .044715f * v * v)));
    }
}

// Block along prompt positions. Each decoded row is reused within its tile.
template <int MaxWidth = 3072>
inline Vec project(const Vec &x, const Matrix &w, const Vec &bias, Pool &pool, int tile) {
    int k = w.cols, n = w.rows, t = int(x.size()) / k;
    check(k <= MaxWidth, "projection exceeds unpack buffer");
    Vec y(t * n);
    pool.run([&](int id) {
        std::array<float, MaxWidth> tmp;
        for (int base = 0; base < t; base += tile) {
            for (int i = n * id / pool.count; i < n * (id + 1) / pool.count; ++i) {
                const float *weight;
                if (w.bits == 32) {
                    weight = w.fp.data() + i * k;
                } else {
                    w.unpack(i, tmp.data());
                    weight = tmp.data();
                }
                float b = bias.empty() ? 0 : bias[i];
                for (int j = base; j < std::min(t, base + tile); ++j) {
                    y[j * n + i] = dot(x.data() + j * k, weight, k) + b;
                }
            }
        }
    });
    return y;
}
