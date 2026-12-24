#include "stream.h"
#include <sstream>

namespace {
struct Fixture {
    int pos = 0;
    int context() const { return 3; }
    void reset() { pos = 0; }
    bool eos(int token) const { return token == 3; }
    std::vector<int> encode(const std::string &s) const { return {s.begin(), s.end()}; }
    std::string decode(int token) const { return token == 1 ? "\xe2" : "\x82\xac"; }
    int next(const std::vector<int> &ids) {
        if (ids[0] == 'x') {
            pos = 42;
            throw std::runtime_error("no partial state may leak into another request");
        }
        if (pos && (ids.size() != 1 || ids[0] != pos)) {
            throw std::runtime_error("bad cache position");
        }
        return ++pos;
    }
};

void expect(bool ok) {
    if (!ok) {
        throw std::runtime_error("incorrect stream response");
    }
}
} // namespace

int main() {
    Fixture model;
    const std::string normal = "generate\t3\t41\n";
    const std::string expected = "token\t1\te2\ntoken\t2\t82ac\ndone\t1\t2\tstop\n";
    std::istringstream in(normal + "generate\t2\t41\r\n" + "generate\t3\t4142\n" +
                          "generate\t1\t78\n" + std::string(streaming::max_record_bytes + 1, 'x') +
                          "\n" + normal);
    std::ostringstream out;
    expect(streaming::serve(in, out, model) == 0);
    expect(out.str() ==
           expected +
               "token\t1\te2\ntoken\t2\t82ac\ndone\t1\t2\tlength\n"
               "error\tcontext exceeded\nerror\tinference failed\nerror\trequest too large\n" +
               expected);
    for (const char *record : {"\n", "generate\t1\t", "x\t1\t41", "generate\t-1\t41",
                               "generate\t1025\t41", "generate\t2a\t41", "generate\t2\tZ0",
                               "generate\t2\t0", "generate\t0\t41", "generate\t1\t41\t"}) {
        std::istringstream invalid(record);
        std::ostringstream error;
        expect(streaming::serve(invalid, error, model) == 0);
        expect(error.str().find("error\t") == 0);
    }
    expect(streaming::hex(streaming::unhex("00FF0A")) == "00ff0a");
}
