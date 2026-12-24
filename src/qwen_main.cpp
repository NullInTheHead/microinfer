#include "prompt.h"
#include "qwen.h"

// Token-ID diagnostics deliberately include padded output rows and never stop
// early at EOS. The interactive stream instead returns text and honors EOS.
int main(int argc, char **argv) try {
    check(argc >= 3, "usage: qwen WEIGHTS trace|cached|generate [count]");
    const std::string_view command(argv[2]);
    const bool generate = command == "generate";
    check((generate && argc == 4) ||
              (!generate && argc == 3 && (command == "trace" || command == "cached")),
          "expected trace, cached, or generate COUNT");
    Reader reader(argv[1], false);
    qwen::Model model(reader);
    const int count = generate ? cli::integer(argv[3]) : 1;
    check(count > 0 && count <= model.config.context, "invalid generation count");
    qwen::Decoder decoder(model, cli::setting("THREADS", 1));
    std::string line;
    bool received = false;
    while (std::getline(std::cin, line)) {
        received = true;
        decoder.reset();
        auto ids = cli::parse_prompt(line);
        check(ids.size() + count - 1 <= size_t(model.config.context), "context exceeded");
        Vec logits;
        if (command == "cached") {
            for (int token : ids) {
                logits = decoder.forward({token});
            }
        } else {
            logits = decoder.forward(ids, generate ? nullptr : &std::cout);
        }
        if (!generate) {
            std::cout.write(reinterpret_cast<const char *>(logits.data()),
                            logits.size() * sizeof(float));
            continue;
        }
        for (int i = 0; i < count; ++i) {
            int id = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
            std::cout << (i ? " " : "") << id;
            if (i + 1 < count) {
                logits = decoder.forward({id});
            }
        }
        std::cout << '\n';
    }
    check(received, "expected token IDs on stdin");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
