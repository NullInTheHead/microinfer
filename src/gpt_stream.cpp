#include "engine.h"
#include "prompt.h"
#include "stream.h"
#include "tokenizer.h"

namespace {
class Gpt {
    ByteBpe tokenizer;
    Reader reader;
    Model model;
    Engine engine;

  public:
    Gpt(const char *weights, const char *vocab)
        : tokenizer(vocab), reader(weights, false), model(reader),
          engine(model, cli::setting("THREADS", 2), 64) {
        check(model.vocab == 50257 && tokenizer.size() == model.vocab &&
                  tokenizer.decode(50256) == "<|endoftext|>",
              "expected GPT-2 tokenizer and weights");
    }
    int context() const { return model.context; }
    void reset() { engine.reset(); }
    bool eos(int token) const { return token == 50256; }
    std::vector<int> encode(const std::string &s) { return tokenizer.encode(s); }
    const std::string &decode(int token) const { return tokenizer.decode(token); }
    int next(const std::vector<int> &ids) {
        auto logits = engine.forward(ids);
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
};
} // namespace
int main(int argc, char **argv) try {
    check(argc == 3, "usage: microinfer_stream WEIGHTS TOKENIZER");
    Gpt gpt(argv[1], argv[2]);
    return streaming::serve(std::cin, std::cout, gpt);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
