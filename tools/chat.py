"""Print tokens from a local MicroInfer process as they arrive. No model libraries required."""

import argparse
import codecs
import subprocess
import sys
from pathlib import Path


def chatml(system, message):
    def escape(s):
        return (
            s.replace("<|", "<\u200b|")
            .replace("<tool_call>", "<\u200btool_call>")
            .replace("</tool_call>", "<\u200b/tool_call>")
        )

    return (
        f"<|im_start|>system\n{escape(system)}<|im_end|>\n"
        f"<|im_start|>user\n{escape(message)}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def generate(proc, prompt, steps):
    """Yield (id, raw bytes). Drain the response before reusing this process."""
    data = prompt.encode()
    if not 1 <= steps <= 1024 or len(data) > 65536:
        raise ValueError("Request is larger than the stream limits")
    proc.stdin.write(f"generate\t{steps}\t{data.hex()}\n".encode("ascii"))
    proc.stdin.flush()
    for count in range(steps + 1):
        raw = proc.stdout.readline(4096)
        if not raw.endswith(b"\n"):
            raise RuntimeError("Server exited or sent an incomplete record")
        fields = raw.decode("ascii").rstrip("\r\n").split("\t")
        if fields[0] == "error" and len(fields) == 2:
            raise ValueError(fields[1])
        if fields[0] == "done" and len(fields) == 4:
            reason = "length" if count == steps else "stop"
            if int(fields[1]) > 0 and int(fields[2]) == count and fields[3] == reason:
                return
        if count == steps or len(fields) != 3 or fields[0] != "token":
            raise RuntimeError("Unexpected response from stream server")
        yield int(fields[1]), bytes.fromhex(fields[2])


def display(text):
    # Keep terminal controls out of the generated response.
    return "".join(c for c in text if c.isprintable() or c in "\n\t")


def print_response(proc, args, message):
    prompt = chatml(args.system, message) if args.model == "qwen" else message
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    for _, piece in generate(proc, prompt, args.tokens):
        print(display(decoder.decode(piece)), end="", flush=True)
    print(display(decoder.decode(b"", final=True)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="Omit for independent interactive prompts")
    parser.add_argument("--model", choices=("gpt2", "qwen"), default="gpt2")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--system", default="You are a helpful assistant.", help="Qwen only")
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 1024:
        parser.error("Choose 1 to 1024 tokens")
    qwen = args.model == "qwen"
    directory = Path("models/qwen" if qwen else "models")
    argv = [
        args.build_dir / ("qwen_stream" if qwen else "microinfer_stream"),
        args.weights or directory / ("int8.minf" if qwen else "32.minf"),
        args.tokenizer or directory / "tokenizer.json",
    ]
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if args.prompt is not None:
            print_response(proc, args, args.prompt)
            return
        while True:
            try:
                message = input("prompt> " if sys.stdin.isatty() else "")
            except EOFError:
                return
            if message:
                try:
                    print_response(proc, args, message)
                except ValueError as e:
                    print(f"Rejected prompt ({e})", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (ValueError, RuntimeError, OSError) as error:
        raise SystemExit(str(error)) from None
