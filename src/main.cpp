#include "engine.h"
#include <chrono>
#include <iomanip>
#include <sstream>

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

int setting(const char *name, int fallback) {
    return std::getenv(name) ? std::stoi(std::getenv(name)) : fallback;
}

int main(int argc, char **argv) try {
    check(argc >= 3, "usage: microinfer WEIGHTS info|generate|trace|ppl|bench|profile [count]");
    std::string cmd = argv[2];
    int count = argc > 3 ? std::stoi(argv[3]) : 1;
    auto t = Clock::now();
    Reader r(argv[1], cmd == "info");
    Model m(r);
    double load = elapsed(t);
    if (cmd == "info") {
        std::cout << m.layers << " layers, " << m.heads << " heads, width " << m.d << ", vocab "
                  << m.vocab << ", context " << m.context << ", load ms " << load << '\n';
        return 0;
    }
    Engine engine(m, setting("THREADS", 1), setting("TILE", 32));
    bool cache = setting("CACHE", 1);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream text(line);
        std::vector<int> ids;
        int id;
        while (text >> id) {
            ids.push_back(id);
        }
        check(text.eof() && !ids.empty(), "expected integer token IDs");
        engine.reset();
        t = Clock::now();
        Vec logits = engine.forward(ids, cmd == "ppl", cmd == "trace" ? &std::cout : nullptr);
        double prefill = elapsed(t);
        if (cmd == "trace") {
            std::cout.write(reinterpret_cast<char *>(logits.data()), logits.size() * 4);
        } else if (cmd == "ppl") {
            double nll = 0;
            check(ids.size() > 1, "need two or more tokens");
            for (size_t i = 1; i < ids.size(); ++i) {
                auto row = logits.data() + (i - 1) * m.vocab;
                double top = *std::max_element(row, row + m.vocab), sum = 0;
                for (int j = 0; j < m.vocab; ++j) {
                    sum += std::exp(row[j] - top);
                }
                nll += std::log(sum) + top - row[ids[i]];
            }
            std::cout << std::setprecision(12) << nll << ' ' << ids.size() - 1 << '\n';
        } else {
            check(cmd == "generate" || cmd == "bench" || cmd == "profile", "unknown command");
            check(count > 0 && size_t(count - 1) + ids.size() <= size_t(m.context),
                  "generation exceeds context");
            Profile profile;
            if (cmd == "profile") {
                check(count > 1 && cache, "profile needs cached decode steps");
            }
            t = Clock::now();
            for (int i = 0; i < count; ++i) {
                id = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
                if (cmd == "generate") {
                    std::cout << (i ? " " : "") << id;
                }
                if (i + 1 == count) {
                    break;
                }
                if (cache) {
                    logits =
                        engine.forward({id}, false, nullptr, cmd == "profile" ? &profile : nullptr);
                } else {
                    engine.reset();
                    ids.push_back(id);
                    logits = engine.forward(ids);
                }
            }
            if (cmd == "profile") {
                profile.report(std::cout, count - 1);
                continue;
            }
            if (cmd == "bench") {
                check(count > 1, "need at least one decode step");
                std::cout << load << ' ' << prefill << ' ' << elapsed(t) / (count - 1);
            }
            std::cout << '\n';
        }
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
