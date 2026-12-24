#include "prompt.h"
#include "qwen.h"
#include "stream.h"
#include "tokenizer.h"

namespace {
class Chat {
    ByteBpe tokenizer;
    Reader reader;
    qwen::Model model;
    qwen::Decoder decoder;

  public:
    Chat(const char *weights, const char *vocab)
        : tokenizer(vocab), reader(weights, false), model(reader),
          decoder(model, cli::setting("THREADS", 2)) {
        check(model.config.vocab == 151936 && tokenizer.size() == 151665 &&
                  tokenizer.decode(151643) == "<|endoftext|>" &&
                  tokenizer.decode(151644) == "<|im_start|>" &&
                  tokenizer.decode(151645) == "<|im_end|>",
              "expected Qwen2.5-0.5B-Instruct weights and tokenizer");
    }
    int context() const { return model.config.context; }
    void reset() { decoder.reset(); }
    std::vector<int> encode(const std::string &s) { return tokenizer.encode(s); }
    const std::string &decode(int token) const { return tokenizer.decode(token); }
    bool eos(int token) const { return token == 151643 || token == 151645; }
    int next(const std::vector<int> &ids) {
        const Vec scores = decoder.forward(ids);
        // The last 271 rows of this model are padding, without token strings.
        auto best = std::max_element(scores.begin(), scores.begin() + tokenizer.size());
        return int(best - scores.begin());
    }
};
} // namespace

int main(int argc, char **argv) try {
    check(argc == 3, "usage: qwen_stream WEIGHTS TOKENIZER_JSON");
    Chat backend(argv[1], argv[2]);
    return streaming::serve(std::cin, std::cout, backend);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
