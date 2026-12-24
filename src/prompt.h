#pragma once
#include "weights.h"
#include <charconv>
#include <cstdlib>
#include <sstream>
#include <string_view>

namespace cli {
using Tokens = std::vector<int>;

inline int integer(std::string_view text) {
    int value = 0;
    auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    check(result.ec == std::errc{} && result.ptr == end, "expected an integer");
    return value;
}

inline int setting(const char *name, int fallback) {
    const char *value = std::getenv(name);
    return value ? integer(value) : fallback;
}

inline Tokens parse_prompt(const std::string &line) {
    std::istringstream text(line);
    Tokens ids;
    std::string field;
    while (text >> field) {
        ids.push_back(integer(field));
    }
    check(!ids.empty(), "empty prompt");
    return ids;
}

} // namespace cli
