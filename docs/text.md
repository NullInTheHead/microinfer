# Native tokenization and token streaming

The two local C++ servers load their weights once, tokenize each UTF-8 prompt and flush one response record per generated token. They use stdin and stdout. No listener, API key, remote inference or Python model runtime is involved. Requests are independent, including in the interactive client.

## Build

Use CMake 3.18+, C++17 and zlib. On Linux install the ICU development package, for example `libicu-dev` on Ubuntu. On macOS the SDK provides ICU and Core Foundation. The first text build retrieves the checksum-pinned [nlohmann/json 3.11.3](https://github.com/nlohmann/json/tree/v3.11.3) single header under `.deps/include/nlohmann/`. The ordinary build remains offline.

```sh
cmake -S . -B build-text -DBUILD_TEXT=ON -DCMAKE_BUILD_TYPE=Release -DWARNINGS_AS_ERRORS=ON
cmake --build build-text --parallel 2
ctest --test-dir build-text --output-on-failure
python3 tests/test_text.py
```

The tests create a small, deterministic model and vocabulary locally. They cover ranked merges, Unicode boundaries, raw byte decoding, prompt limits, malformed requests, cache resets and stopping at EOS. Both servers compile in the native-text CI job. Its generated model exercises GPT-2 streaming. The separate Qwen decoder tests cover the grouped-query implementation.

## Try the terminal client

Follow the [model setup](../README.md) for the weights you want. The example uses the GPT-2 FP32 export and Qwen2.5-0.5B-Instruct INT8 export. Override either with `--weights`. The client uses the Python standard library, with all tokenization and model computations in C++.

```sh
python3 tools/chat.py --build-dir build-text --tokens 24 'Once upon a time'
python3 tools/chat.py --build-dir build-text --model qwen --tokens 48 'What is a cache?'
python3 tools/chat.py --build-dir build-text --model qwen
```

With no prompt, enter one request per line and use EOF to exit. Only newly generated text is printed. There is no conversation history. GPT-2 receives plain text. The Qwen client wraps system and user text in ChatML, then opens the assistant turn. It breaks literal role delimiters in message content. A model can still produce incorrect or unwanted output. A caller should validate any proposed structured data before using it.

## Check the tokenizer without downloading model weights

```sh
python3 -m pip install tokenizers==0.23.3 'pyarrow>=17'
python3 tools/check_tokenizers.py --fetch --check
echo 'Hello, world!' | build-text/tokenize models/tokenizer.json encode
echo '15496 11 995 0' | build-text/tokenize models/tokenizer.json decode-hex
```

The optional `--fetch` flag retrieves only two tokenizer JSON files and WikiText-2 raw test text. All three checksums are verified. The two examples above produce `15496 11 995 0` and `48656c6c6f2c20776f726c6421`. Use `encode-hex` for multiline prompts, NUL or other bytes in a valid UTF-8 string.

### Measured agreement

[Recorded checksums and counts](../results/tokenizers.json) compare C++ with Python tokenizers 0.23.3. Every token ID and decoded sequence agreed in the following checks.

| Tokenizer | WikiText-2 records | Corpus token IDs | Edge cases | Edge token IDs | Individual vocabulary entries |
|---|---:|---:|---:|---:|---:|
| GPT-2 | 4,358 | 283,287 | 1,045 | 69,586 | 50,257 |
| Qwen2.5 | 4,358 | 298,938 | 1,045 | 50,406 | 151,665 |

Each dataset row is tokenized separately, including empty rows. The [perplexity study](corpus.md) joins rows with blank lines before windowing, so its token count differs. Edge cases include Indic scripts, Arabic, emoji sequences, combining marks, whitespace runs, explicit special tokens and 1,024 seeded mixed-script strings. Qwen normalizes ordinary text to NFC, so decoded bytes can differ from the original text even when they match the reference. Individual vocabulary entries are checked as raw bytes because a token can split a UTF-8 character.

### Implementation

[ByteBpe](../src/tokenizer.cpp) builds GPT-2’s printable byte alphabet and inverse. It reads a supported Hugging Face `tokenizer.json` or a GPT-2 directory containing `vocab.json` and `merges.txt`. The parity script also verifies that both GPT-2 input forms yield identical results. Added delimiters are matched literally before processing ordinary text.

ICU applies the GPT-2 ByteLevel expression or the Qwen isolated split expression with Unicode letter, number and whitespace classes. Inside each piece, adjacent byte pairs enter a priority queue ordered by merge rank, then by leftmost position. A merge invalidates only its neighbors. Linked indices avoid copying the remainder of a long piece. The implementation relies on system Unicode tables and targets these two specific tokenizers. A new tokenizer or Unicode version warrants another parity run.

## Stdin protocol

Launch `build-text/microinfer_stream models/32.minf models/tokenizer.json` or `build-text/qwen_stream models/qwen/int8.minf models/qwen/tokenizer.json`. Choose CPU workers via `THREADS` (default 2). Use one writer per process. All fields below are separated by a literal tab and each record ends in LF.

| Direction | Record | Meaning |
|---|---|---|
| In | `generate<TAB>MAX<TAB>HEX_PROMPT` | Hex of a nonempty UTF-8 prompt. Include ChatML for Qwen. |
| Out | `token<TAB>ID<TAB>HEX_BYTES` | One raw token fragment, flushed immediately. |
| Out | `done<TAB>PROMPT_COUNT<TAB>EMITTED_COUNT<TAB>REASON` | Final record. The reason is `stop` for EOS or `length` at the limit. |
| Out | `error<TAB>MESSAGE` | Final record for a failed request. Discard any partial response. |

```sh
printf 'generate\t4\t48656c6c6f\n' | build-text/microinfer_stream models/32.minf models/tokenizer.json
```

Decode hex fragments as a byte stream using an incremental UTF-8 decoder. EOS is omitted. A request is limited to 65,536 input bytes and 1–1,024 output tokens. The prompt length plus the requested output count minus one must fit in the cache, 1,024 positions for GPT-2 or 2,048 for Qwen. The final prediction does not need to be cached. Each new request resets the cache. On an unexpected EOF, terminate the request and start a new process. A production caller should also impose a wall-clock timeout.

For full GPT-2 FP32 integration, run `THREADS=2 python3 tools/check_stream.py`. The [recorded run](../results/gpt-stream.json) matched 32 generated IDs and their decoded text against the original ID-level CLI over four prompts. The first prompt was repeated after a code prompt, a multilingual prompt and two rejected requests. It produced the same eight IDs both times.
