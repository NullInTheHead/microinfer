#include "stream.h"
#include "tokenizer.h"
#include <sstream>

int main(int argc, char **argv) try {
    if (argc != 3) {
        throw std::invalid_argument("usage: tokenize TOKENIZER encode|encode-hex|decode-hex");
    }
    const std::string mode = argv[2];
    if (mode != "encode" && mode != "encode-hex" && mode != "decode-hex") {
        throw std::invalid_argument("unknown tokenizer mode");
    }
    ByteBpe tokenizer(argv[1]);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (mode == "decode-hex") {
            std::istringstream tokens(line);
            std::string field;
            while (tokens >> field) {
                int id;
                auto end = field.data() + field.size();
                auto converted = std::from_chars(field.data(), end, id);
                if (converted.ec != std::errc{} || converted.ptr != end) {
                    throw std::invalid_argument("invalid token id");
                }
                std::cout << streaming::hex(tokenizer.decode(id));
            }
        } else {
            auto ids = tokenizer.encode(mode == "encode" ? line : streaming::unhex(line));
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) {
                    std::cout << ' ';
                }
                std::cout << ids[i];
            }
        }
        std::cout << '\n';
    }
    return std::cin.bad() || !std::cout.flush();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
