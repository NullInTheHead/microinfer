#include "weights.h"
#include <chrono>
using Clock = std::chrono::steady_clock;

int main(int argc, char **argv) try {
    check(argc >= 3, "usage: microinfer WEIGHTS info");
    auto t = Clock::now();
    Reader r(argv[1], true);
    Model m(r);
    std::cout << m.layers << " layers, " << m.heads << " heads, width " << m.d
              << ", vocab " << m.vocab << ", context " << m.context
              << ", load ms " << std::chrono::duration<double,std::milli>(Clock::now()-t).count() << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
