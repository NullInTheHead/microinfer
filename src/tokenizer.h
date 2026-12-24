#pragma once

#include <memory>
#include <string>
#include <vector>

// Byte-level GPT-2 and Qwen2.5 BPE. One instance per serial input stream.
class ByteBpe {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit ByteBpe(const std::string &path);
    ~ByteBpe();
    std::vector<int> encode(const std::string &text);
    const std::string &decode(int id) const;
    int size() const;
};
