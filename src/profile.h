#pragma once
#include <array>
#include <chrono>
#include <ostream>

struct Profile {
    using Clock = std::chrono::steady_clock;
    enum Stage { Other, LayerNorm, Attention, MLP, Vocabulary, Count };
    std::array<double, Count> ms{};
    Clock::time_point last;

    void start() { last = Clock::now(); }
    void record(Stage stage) {
        auto now = Clock::now();
        ms[stage] += std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
    }
    void report(std::ostream &out, int tokens) const {
        const char *names[] = {"other", "layernorm", "attention", "mlp", "vocabulary"};
        out << "{";
        for (int i = 0; i < Count; ++i) {
            out << (i ? "," : "") << '"' << names[i] << "\":" << ms[i] / tokens;
        }
        out << "}\n";
    }
};
