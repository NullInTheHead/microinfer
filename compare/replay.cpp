// Replay one fixed continuation on either CPU engine. Timings exclude model load and cache reset.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>
#include <vector>
#ifdef USE_LLAMA
#include <llama.h>
#else
#include "engine.h"
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<int>;
constexpr int vocab = 50257;

double millis(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

long peak_kib() {
    rusage stats{};
    if (getrusage(RUSAGE_SELF, &stats)) {
        throw std::runtime_error("getrusage failed");
    }
#ifdef __APPLE__
    return stats.ru_maxrss / 1024;
#else
    return stats.ru_maxrss;
#endif
}

#ifdef USE_LLAMA
class Runner {
    llama_model *model;
    llama_context *ctx;

  public:
    Runner(const char *path, int threads) {
        llama_backend_init();
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.use_mmap = false;
        model = llama_model_load_from_file(path, params);
        if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != vocab) {
            throw std::runtime_error("invalid GPT-2 weights");
        }
        auto options = llama_context_default_params();
        options.n_ctx = options.n_batch = 1024;
        options.n_threads = options.n_threads_batch = threads;
        options.type_k = options.type_v = GGML_TYPE_F32;
        ctx = llama_init_from_model(model, options);
        if (!ctx) {
            throw std::runtime_error("context creation failed");
        }
    }

    void reset() { llama_kv_self_clear(ctx); }

    const float *forward(Tokens &tokens, bool all = false) {
        auto batch = llama_batch_get_one(tokens.data(), int(tokens.size()));
        std::vector<int8_t> output;
        if (all) {
            output.assign(tokens.size(), 1);
            batch.logits = output.data();
        }
        if (llama_decode(ctx, batch) != 0) {
            throw std::runtime_error("llama_decode failed");
        }
        return llama_get_logits(ctx);
    }

    ~Runner() {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    }
};
#else
class Runner {
    Reader reader;
    Model model;
    Engine engine;
    Vec logits;

  public:
    Runner(const char *path, int threads)
        : reader(path, false), model(reader), engine(model, threads, 64) {
        check(model.vocab == vocab, "expected GPT-2");
    }

    void reset() { engine.reset(); }

    const float *forward(Tokens &tokens, bool all = false) {
        logits = engine.forward(tokens, all);
        return logits.data();
    }
};
#endif

double loss(const float *row, const Tokens &ids) {
    double total = 0;
    for (size_t i = 1; i < ids.size(); ++i, row += vocab) {
        double top = *std::max_element(row, row + vocab);
        double sum = 0;
        for (int k = 0; k < vocab; ++k) {
            sum += std::exp(row[k] - top);
        }
        total += std::log(sum) + top - row[ids[i]];
    }
    return total;
}

void replay(Runner &engine, Tokens &prompt, const Tokens &continuation) {
    engine.reset();
    Tokens step(1);
    auto start = Clock::now();
    auto row = engine.forward(prompt);
    double prefill = millis(start);
    int first = int(std::max_element(row, row + vocab) - row);
    double ttft = millis(start);
    start = Clock::now();
    for (int id : continuation) {
        step[0] = id;
        row = engine.forward(step);
    }
    double decode = millis(start);
    int last = int(std::max_element(row, row + vocab) - row);
    std::cout << prefill << ' ' << ttft << ' ' << decode << ' ' << first << ' ' << last << ' '
              << peak_kib() << '\n';
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 6) {
        throw std::runtime_error("usage: replay PATH THREADS PREFIX STEPS TRIALS");
    }
    int threads = std::stoi(argv[2]), prefix = std::stoi(argv[3]);
    int steps = std::stoi(argv[4]), trials = std::stoi(argv[5]);
    if (threads < 1 || threads > 2 || prefix < 1 || prefix > 1024 || steps < 0 ||
        steps > 1024 - prefix || trials < 1 || trials > 10) {
        throw std::runtime_error("invalid benchmark dimensions");
    }
    Tokens prompt(prefix), continuation(steps);
    for (auto tokens : {&prompt, &continuation}) {
        for (int &id : *tokens) {
            if (!(std::cin >> id) || id < 0 || id >= vocab) {
                throw std::runtime_error("invalid replay tokens");
            }
        }
    }
    Runner engine(argv[1], threads);
    std::cout << std::setprecision(12);
    if (!steps) {
        std::cout << loss(engine.forward(prompt, true), prompt) << ' ' << prefix - 1 << '\n';
    } else {
        for (int i = 0; i <= trials; ++i) {
            replay(engine, prompt, continuation);
        }
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
