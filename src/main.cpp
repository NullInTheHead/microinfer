#include "engine.h"
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<int>;

double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

int integer(std::string_view text) {
    int value = 0;
    auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    check(result.ec == std::errc{} && result.ptr == end, "expected an integer");
    return value;
}

int setting(const char *name, int fallback) {
    const char *value = std::getenv(name);
    return value ? integer(value) : fallback;
}

Tokens parse_prompt(const std::string &line) {
    std::istringstream text(line);
    Tokens ids;
    std::string field;
    while (text >> field) {
        ids.push_back(integer(field));
    }
    check(!ids.empty(), "empty prompt");
    return ids;
}

double negative_log_likelihood(const Vec &logits, const Tokens &ids, int vocab) {
    double nll = 0;
    for (size_t i = 1; i < ids.size(); ++i) {
        const float *row = logits.data() + (i - 1) * vocab;
        double top = *std::max_element(row, row + vocab);
        double sum = 0;
        for (int j = 0; j < vocab; ++j) {
            sum += std::exp(row[j] - top);
        }
        nll += std::log(sum) + top - row[ids[i]];
    }
    return nll;
}

struct Options {
    std::string_view command;
    int count;
    bool cache;

    Options(int argc, char **argv)
        : command(argv[2]), count(argc > 3 ? integer(argv[3]) : 1),
          cache(setting("CACHE", 1) != 0) {
        check(command == "info" || command == "trace" || command == "ppl" ||
                  command == "generate" || command == "bench" || command == "profile",
              "unknown command");
        check(count > 0, "token count must be positive");
        if (command == "bench" || command == "profile") {
            check(count > 1, "need at least one decode step");
        }
        if (command == "profile") {
            check(cache, "profiling requires cached decode");
        }
    }
};

void run_prompt(Engine &engine, const Model &model, const Options &options, Tokens ids,
                double load) {
    auto cmd = options.command;
    engine.reset();
    if (cmd == "trace") {
        Vec logits = engine.forward(ids, false, &std::cout);
        std::cout.write(reinterpret_cast<const char *>(logits.data()),
                        logits.size() * sizeof(float));
        return;
    }
    if (cmd == "ppl") {
        check(ids.size() > 1, "need two or more tokens");
        Vec logits = engine.forward(ids, true);
        std::cout << std::setprecision(12) << negative_log_likelihood(logits, ids, model.vocab)
                  << ' ' << ids.size() - 1 << '\n';
        return;
    }
    check(ids.size() + size_t(options.count - 1) <= size_t(model.context),
          "generation exceeds context");
    auto t = Clock::now();
    Vec logits = engine.forward(ids);
    double prefill = elapsed(t);

    Profile profile;
    t = Clock::now();
    for (int i = 0; i < options.count; ++i) {
        int id = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (cmd == "generate") {
            std::cout << (i ? " " : "") << id;
        }
        if (i + 1 == options.count) {
            break;
        }
        if (options.cache) {
            logits = engine.forward({id}, false, nullptr, cmd == "profile" ? &profile : nullptr);
        } else {
            engine.reset();
            ids.push_back(id);
            logits = engine.forward(ids);
        }
    }
    if (cmd == "profile") {
        profile.report(std::cout, options.count - 1);
        return;
    }
    if (cmd == "bench") {
        double decode = elapsed(t) / (options.count - 1);
        std::cout << load << ' ' << prefill << ' ' << decode;
    }
    std::cout << '\n';
}
} // namespace

int main(int argc, char **argv) try {
    check(argc >= 3 && argc <= 4,
          "usage: microinfer WEIGHTS info|generate|trace|ppl|bench|profile [count]");
    Options options(argc, argv);
    auto t = Clock::now();
    Reader reader(argv[1], options.command == "info");
    Model model(reader);
    double load = elapsed(t);
    if (options.command == "info") {
        std::cout << model.layers << " layers, " << model.heads << " heads, width " << model.d
                  << ", vocab " << model.vocab << ", context " << model.context << ", load ms "
                  << load << '\n';
        return 0;
    }
    Engine engine(model, setting("THREADS", 1), setting("TILE", 32));
    std::string line;
    bool received = false;
    while (std::getline(std::cin, line)) {
        run_prompt(engine, model, options, parse_prompt(line), load);
        received = true;
    }
    check(received, "expected token IDs on stdin");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
