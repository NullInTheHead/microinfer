#include <algorithm>
#include <chrono>
#include <iostream>
#include <llama.h>
#include <sstream>
#include <vector>

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

int main(int argc, char **argv) {
    if (argc != 4) {
        return 1;
    }
    int count = std::stoi(argv[2]), threads = std::stoi(argv[3]);
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], params);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != 50257) {
        return 2;
    }
    auto options = llama_context_default_params();
    options.n_ctx = 1024;
    options.n_threads = options.n_threads_batch = threads;
    options.type_k = options.type_v = GGML_TYPE_F32;
    auto ctx = llama_init_from_model(model, options);
    if (!ctx) {
        return 3;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::vector<llama_token> ids;
        llama_token tok;
        while (in >> tok) {
            ids.push_back(tok);
        }
        llama_kv_self_clear(ctx);
        auto t = Clock::now();
        if (llama_decode(ctx, llama_batch_get_one(ids.data(), int(ids.size())))) {
            return 4;
        }
        auto logits = llama_get_logits_ith(ctx, -1);
        double prefill = elapsed(t);
        std::vector<llama_token> output(count);
        t = Clock::now();
        for (int i = 0; i < count; ++i) {
            tok = int(std::max_element(logits, logits + 50257) - logits);
            output[i] = tok;
            if (i + 1 == count) {
                break;
            }
            if (llama_decode(ctx, llama_batch_get_one(&tok, 1))) {
                return 5;
            }
            logits = llama_get_logits_ith(ctx, -1);
        }
        double decode = elapsed(t) / (count - 1);
        std::cout << prefill << ' ' << decode;
        for (auto id : output) {
            std::cout << ' ' << id;
        }
        std::cout << '\n';
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
