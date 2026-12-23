#include "ordered.h"
#include <random>

int main(int argc, char **argv) {
    check(argc == 2, "expected tiny fixture");
    Reader reader(argv[1], false);
    Model model(reader);
    std::mt19937 rng(83);
    std::normal_distribution<float> sample;
    for (int width : {32, 64, 96, 768}) {
        Vec x(width);
        for (auto &v : x) {
            v = sample(rng);
        }
        auto moments = ordered::row(x.data(), width);
        check(moments.count == width, "incorrect sample count");
        double mean = 0, sum = 0;
        for (auto v : x) {
            mean += v;
        }
        mean /= width;
        for (auto v : x) {
            sum += (v - mean) * (v - mean);
        }
        check(std::abs(moments.mean - mean) < 1e-5, "mean");
        check(std::abs(moments.m2 - sum) < 1e-5 * width, "variance sum");
    }

    const auto &layer = model.blocks.front().qkv;
    Pool pool(2);
    for (int tokens : {1, 2, 31, 32, 33, 65}) {
        Vec input(tokens * model.d);
        for (auto &v : input) {
            v = sample(rng);
        }
        auto outputs = ordered::linear(input, layer, pool);
        int n = layer.weight.rows;
        for (int token = 0; token < tokens; ++token) {
            Vec x(input.begin() + token * model.d, input.begin() + (token + 1) * model.d);
            auto single = ordered::linear(x, layer, pool);
            check(std::equal(single.begin(), single.end(), outputs.begin() + token * n),
                  "prefill and decode differ");
        }
    }
}
