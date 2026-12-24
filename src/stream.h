#pragma once

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// One request at a time on an already-loaded model. The transport is ASCII,
// but token pieces can contain arbitrary bytes, including partial UTF-8.
namespace streaming {
constexpr size_t max_prompt_bytes = 65536;
constexpr size_t max_record_bytes = 2 * max_prompt_bytes + 32;
constexpr int max_steps = 1024;

inline std::string hex(std::string_view bytes) {
    constexpr char digits[] = "0123456789abcdef";
    std::string encoded;
    encoded.reserve(bytes.size() * 2);
    for (unsigned char byte : bytes) {
        encoded.push_back(digits[byte >> 4]);
        encoded.push_back(digits[byte & 15]);
    }
    return encoded;
}

inline int digit(char x) {
    if (x >= '0' && x <= '9') {
        return x - '0';
    }
    if (x >= 'a' && x <= 'f') {
        return x - 'a' + 10;
    }
    if (x >= 'A' && x <= 'F') {
        return x - 'A' + 10;
    }
    throw std::invalid_argument("invalid hex");
}

inline std::string unhex(std::string_view value) {
    if (value.size() % 2 || value.size() > 2 * max_prompt_bytes) {
        throw std::invalid_argument("invalid prompt size");
    }
    std::string bytes;
    bytes.reserve(value.size() / 2);
    for (size_t i = 0; i < value.size(); i += 2) {
        bytes.push_back(char((digit(value[i]) << 4) | digit(value[i + 1])));
    }
    return bytes;
}

struct Request {
    int steps;
    std::string prompt;
};

inline Request parse(std::string_view line) {
    constexpr std::string_view prefix = "generate\t";
    if (line.substr(0, prefix.size()) != prefix) {
        throw std::invalid_argument("expected generate");
    }
    line.remove_prefix(prefix.size());
    auto tab = line.find('\t');
    if (tab == std::string_view::npos) {
        throw std::invalid_argument("missing prompt");
    }
    int steps = 0;
    auto result = std::from_chars(line.data(), line.data() + tab, steps);
    if (result.ec != std::errc{} || result.ptr != line.data() + tab || steps < 1 ||
        steps > max_steps) {
        throw std::invalid_argument("invalid token limit");
    }
    return {steps, unhex(line.substr(tab + 1))};
}

template <class Backend> void respond(const Request &request, std::ostream &out, Backend &backend) {
    backend.reset();
    auto ids = backend.encode(request.prompt);
    if (ids.empty()) {
        throw std::invalid_argument("empty prompt");
    }
    const auto prompt_count = ids.size();
    // The final token is returned without being appended to the KV cache.
    if (prompt_count + request.steps - 1 > size_t(backend.context())) {
        throw std::invalid_argument("context exceeded");
    }
    int count = 0;
    for (; count < request.steps; ++count) {
        int token = backend.next(ids);
        if (backend.eos(token)) {
            break;
        }
        auto piece = hex(backend.decode(token));
        out << "token\t" << token << '\t' << piece << '\n' << std::flush;
        if (!out) {
            return;
        }
        ids.assign(1, token);
    }
    out << "done\t" << prompt_count << '\t' << count << '\t'
        << (count == request.steps ? "length" : "stop") << '\n';
}

template <class Backend> int serve(std::istream &in, std::ostream &out, Backend &backend) {
    // Drain overlong records before reading another request. Never retain the
    // rest of an oversized line, even when the input has no newline.
    std::string line;
    char c;
    for (;;) {
        line.clear();
        bool oversized = false;
        while (in.get(c) && c != '\n') {
            if (line.size() < max_record_bytes) {
                line.push_back(c);
            } else {
                oversized = true;
            }
        }
        if (in.bad() || (in.fail() && !in.eof())) {
            return 1;
        }
        if (in.eof() && line.empty()) {
            return 0;
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        try {
            if (oversized) {
                throw std::invalid_argument("request too large");
            }
            respond(parse(line), out, backend);
        } catch (const std::invalid_argument &e) {
            std::string detail = e.what();
            if (detail.size() > 100 ||
                detail.find_first_not_of(" abcdefghijklmnopqrstuvwxyz") != std::string::npos) {
                detail = "invalid request";
            }
            out << "error\t" << detail << '\n';
        } catch (const std::exception &) {
            out << "error\tinference failed\n";
        }
        if (!out.flush()) {
            return 1;
        }
    }
}
} // namespace streaming
