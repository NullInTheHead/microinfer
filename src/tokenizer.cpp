#include "tokenizer.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unicode/uregex.h>
#include <unicode/utext.h>
#include <unicode/utf8.h>
#include <unordered_map>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#else
#include <unicode/normalizer2.h>
#endif

namespace {
using Json = nlohmann::json;
using Ids = std::vector<int>;
using Regex = std::unique_ptr<URegularExpression, decltype(&uregex_close)>;
namespace fs = std::filesystem;

// GPT-2 ByteLevel and the isolated Split in Qwen2.5 tokenizers.
constexpr auto gpt_pattern =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
constexpr auto qwen_pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_icu(UErrorCode status) {
    require(U_SUCCESS(status), u_errorName(status));
}

void validate_utf8(const std::string &text) {
    int32_t i = 0, size = int32_t(text.size());
    while (i < size) {
        UChar32 cp;
        U8_NEXT(text.data(), i, size, cp);
        if (cp < 0) {
            throw std::invalid_argument("invalid unicode");
        }
    }
}

std::string nfc(std::string_view text) {
#ifdef __APPLE__
    // The public macOS ICU headers do not expose Normalizer2.
    using String = std::unique_ptr<const __CFString, decltype(&CFRelease)>;
    String input(CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8 *>(text.data()),
                                         CFIndex(text.size()), kCFStringEncodingUTF8, false),
                 CFRelease);
    require(bool(input), "cannot decode text");
    std::unique_ptr<__CFString, decltype(&CFRelease)> normalized(
        CFStringCreateMutableCopy(nullptr, 0, input.get()), CFRelease);
    require(bool(normalized), "cannot allocate normalizer");
    CFStringNormalize(normalized.get(), kCFStringNormalizationFormC);
    auto n = CFStringGetLength(normalized.get());
    std::string out(size_t(CFStringGetMaximumSizeForEncoding(n, kCFStringEncodingUTF8)), '\0');
    CFIndex used = 0;
    auto count =
        CFStringGetBytes(normalized.get(), CFRangeMake(0, n), kCFStringEncodingUTF8, 0, false,
                         reinterpret_cast<UInt8 *>(out.data()), CFIndex(out.size()), &used);
    require(count == n, "cannot encode normalized text");
    out.resize(size_t(used));
    return out;
#else
    UErrorCode status = U_ZERO_ERROR;
    auto norm = icu::Normalizer2::getNFCInstance(status);
    check_icu(status);
    auto input = icu::UnicodeString::fromUTF8(icu::StringPiece(text.data(), int32_t(text.size())));
    icu::UnicodeString normalized;
    norm->normalize(input, normalized, status);
    check_icu(status);
    std::string out;
    normalized.toUTF8String(out);
    return out;
#endif
}

// GPT-2 represents each byte as a printable Unicode character in vocab.json.
std::array<int, 512> byte_alphabet() {
    std::array<int, 512> inverse{};
    inverse.fill(-1);
    int extra = 256;
    for (int byte = 0; byte < 256; ++byte) {
        bool direct = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        inverse[direct ? byte : extra++] = byte;
    }
    return inverse;
}

std::string bytes(const std::string &token) {
    static const auto alphabet = byte_alphabet();
    std::string result;
    int32_t i = 0, n = int32_t(token.size());
    while (i < n) {
        UChar32 cp;
        U8_NEXT(token.data(), i, n, cp);
        require(cp >= 0 && cp < int(alphabet.size()) && alphabet[cp] >= 0,
                "unexpected vocabulary character");
        result.push_back(char(alphabet[cp]));
    }
    return result;
}

Json load(const fs::path &path) {
    require(fs::file_size(path) <= 32 * 1024 * 1024, "tokenizer file too large");
    std::ifstream input(path);
    return Json::parse(input);
}

Json gpt_files(const fs::path &dir) {
    auto path = dir / "merges.txt";
    require(fs::file_size(path) <= 16 * 1024 * 1024, "merges file too large");
    std::ifstream stream(path);
    require(bool(stream), "missing merges.txt");
    Json merges = Json::array();
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty() && line.compare(0, 9, "#version:") != 0) {
            merges.push_back(line);
        }
    }
    Json config;
    config["normalizer"] = nullptr;
    config["pre_tokenizer"] = {{"type", "ByteLevel"}};
    config["model"]["vocab"] = load(dir / "vocab.json");
    config["model"]["merges"] = std::move(merges);
    const auto &vocab = config.at("model").at("vocab");
    if (vocab.contains("<|endoftext|>")) {
        config["added_tokens"].push_back(
            {{"content", "<|endoftext|>"}, {"id", vocab.at("<|endoftext|>")}});
    }
    return config;
}

bool is_qwen(const Json &config) {
    const auto &pre = config.at("pre_tokenizer");
    const auto &norm = config.at("normalizer");
    if (norm.is_null() && pre.at("type") == "ByteLevel") {
        require(!pre.value("add_prefix_space", false) && pre.value("use_regex", true),
                "unsupported ByteLevel configuration");
        return false;
    }
    const auto &sequence = pre.at("pretokenizers");
    require(norm.at("type") == "NFC" && pre.at("type") == "Sequence" && sequence.size() == 2 &&
                sequence.at(0).at("type") == "Split" &&
                sequence.at(0).at("pattern").at("Regex") == qwen_pattern &&
                sequence.at(0).at("behavior") == "Isolated" &&
                !sequence.at(0).value("invert", false) &&
                sequence.at(1).at("type") == "ByteLevel" &&
                !sequence.at(1).value("add_prefix_space", false) &&
                !sequence.at(1).value("use_regex", true),
            "unsupported tokenizer pipeline");
    return true;
}

uint64_t pair_key(int left, int right) {
    return uint64_t(left) << 32 | uint32_t(right);
}

struct Rule {
    int rank;
    int token;
};

struct Node {
    int token;
    int previous;
    int next;
};

struct Candidate {
    int rank;
    int left;
    int merged;
    uint64_t key;
    bool operator<(const Candidate &other) const {
        return std::tie(rank, left) > std::tie(other.rank, other.left);
    }
};
} // namespace

struct ByteBpe::Impl {
    bool normalize;
    Regex pattern{nullptr, uregex_close};
    std::array<int, 256> single;
    std::vector<std::string> pieces;
    std::unordered_map<uint64_t, Rule> rules;
    std::vector<std::pair<std::string, int>> added;

    explicit Impl(const Json &config) : normalize(is_qwen(config)) {
        const auto &model = config.at("model");
        const auto &vocab = model.at("vocab");
        const auto &merges = model.at("merges");
        require(vocab.is_object() && vocab.size() <= 200000 && merges.is_array() &&
                    merges.size() <= 200000,
                "invalid BPE size");
        pieces.resize(vocab.size());
        single.fill(-1);
        for (auto it = vocab.begin(); it != vocab.end(); ++it) {
            int id = it.value().get<int>();
            require(id >= 0 && id < int(pieces.size()) && pieces[id].empty() && !it.key().empty(),
                    "invalid vocabulary id");
            pieces[id] = bytes(it.key());
            if (pieces[id].size() == 1) {
                single[static_cast<unsigned char>(pieces[id][0])] = id;
            }
        }
        require(std::find(single.begin(), single.end(), -1) == single.end(),
                "incomplete byte alphabet");
        rules.reserve(merges.size());
        int rank = 0;
        for (const auto &merge : merges) {
            std::string a, b;
            if (merge.is_string()) {
                const auto &line = merge.get_ref<const std::string &>();
                auto space = line.find(' ');
                require(space != std::string::npos, "invalid merge");
                a = line.substr(0, space);
                b = line.substr(space + 1);
            } else {
                require(merge.is_array() && merge.size() == 2, "invalid merge");
                a = merge.at(0).get<std::string>();
                b = merge.at(1).get<std::string>();
            }
            auto key = pair_key(vocab.at(a).get<int>(), vocab.at(b).get<int>());
            Rule rule{rank++, vocab.at(a + b).get<int>()};
            require(rules.emplace(key, rule).second, "duplicate merge");
        }
        if (config.contains("added_tokens")) {
            const auto &extra = config.at("added_tokens");
            require(extra.is_array() && extra.size() <= 128, "unexpected number of special tokens");
            for (const auto &entry : extra) {
                int id = entry.at("id").get<int>();
                auto token = entry.at("content").get<std::string>();
                require(!token.empty() && token[0] == '<' && token.size() <= 128 && id >= 0 &&
                            id <= int(pieces.size()),
                        "invalid special token");
                if (id == int(pieces.size())) {
                    pieces.push_back(token);
                }
                require(pieces[id] == token, "conflicting special token");
                added.emplace_back(token, id);
            }
            std::sort(added.begin(), added.end(),
                      [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });
        }
        UErrorCode status = U_ZERO_ERROR;
        pattern.reset(uregex_openC(normalize ? qwen_pattern : gpt_pattern, 0, nullptr, &status));
        check_icu(status);
        uregex_setTimeLimit(pattern.get(), 5000, &status);
        check_icu(status);
    }

    // Merge by rank, breaking ties at the leftmost pair. A merge can only
    // change the two neighboring pairs; discard old heap entries lazily.
    void merge(std::string_view word, Ids &out) const {
        int n = int(word.size());
        if (n == 1) {
            out.push_back(single[static_cast<unsigned char>(word[0])]);
            return;
        }
        std::vector<Node> nodes;
        nodes.reserve(n);
        std::priority_queue<Candidate> heap;
        auto offer = [&](int left) {
            if (left < 0 || nodes[left].next == n) {
                return;
            }
            auto key = pair_key(nodes[left].token, nodes[nodes[left].next].token);
            auto rule = rules.find(key);
            if (rule != rules.end()) {
                heap.push({rule->second.rank, left, rule->second.token, key});
            }
        };
        for (int i = 0; i < n; ++i) {
            nodes.push_back({single[static_cast<unsigned char>(word[i])], i - 1, i + 1});
            offer(i - 1);
        }
        while (!heap.empty()) {
            auto current = heap.top();
            heap.pop();
            auto &left = nodes[current.left];
            if (left.token < 0 || left.next == n ||
                pair_key(left.token, nodes[left.next].token) != current.key) {
                continue;
            }
            auto &right = nodes[left.next];
            left.token = current.merged;
            right.token = -1;
            left.next = right.next;
            if (left.next < n) {
                nodes[left.next].previous = current.left;
            }
            offer(left.previous);
            offer(current.left);
        }
        for (int i = 0; i < n; i = nodes[i].next) {
            out.push_back(nodes[i].token);
        }
    }

    void ordinary(std::string_view text, Ids &ids) {
        if (text.empty()) {
            return;
        }
        std::string normalized;
        if (normalize) {
            normalized = nfc(text);
            text = normalized;
        }
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<UText, decltype(&utext_close)> input(
            utext_openUTF8(nullptr, text.data(), int64_t(text.size()), &status), utext_close);
        check_icu(status);
        uregex_setUText(pattern.get(), input.get(), &status);
        check_icu(status);
        int last = 0;
        while (uregex_findNext(pattern.get(), &status)) {
            int start = uregex_start(pattern.get(), 0, &status);
            int end = uregex_end(pattern.get(), 0, &status);
            check_icu(status);
            require(last == start && start < end && end <= int(text.size()),
                    "tokenizer skipped text");
            merge(text.substr(start, end - start), ids);
            last = end;
        }
        check_icu(status);
        require(last == int(text.size()), "incomplete tokenizer match");
    }

    Ids encode(const std::string &text) {
        if (text.size() > 65536) {
            throw std::invalid_argument("prompt too large");
        }
        validate_utf8(text);
        Ids result;
        size_t base = 0;
        for (size_t i = text.find('<'); i != std::string::npos; i = text.find('<', i + 1)) {
            for (const auto &[piece, id] : added) {
                if (text.compare(i, piece.size(), piece) == 0) {
                    ordinary(std::string_view(text).substr(base, i - base), result);
                    result.push_back(id);
                    base = i + piece.size();
                    i = base - 1;
                    break;
                }
            }
        }
        ordinary(std::string_view(text).substr(base), result);
        return result;
    }
};

ByteBpe::ByteBpe(const std::string &path)
    : impl(std::make_unique<Impl>(fs::is_directory(path) ? gpt_files(path) : load(path))) {
}
ByteBpe::~ByteBpe() = default;
std::vector<int> ByteBpe::encode(const std::string &text) {
    return impl->encode(text);
}
const std::string &ByteBpe::decode(int id) const {
    return impl->pieces.at(size_t(id));
}
int ByteBpe::size() const {
    return int(impl->pieces.size());
}
