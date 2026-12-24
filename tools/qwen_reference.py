"""Capture independent Transformers traces before testing either C++ export."""

import hashlib
import json
import os
from pathlib import Path

SCRATCH = Path("scratch/qwen-ref")
SOURCE = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
SYSTEM = "You are a helpful assistant."
STEPS = 12
PROMPTS = (
    "How many hours are in a day?",
    "Write one sentence about an autumn walk.",
    "What is 12 times 13? Show the calculation.",
    "Translate 'good morning' into Hindi.",
    'Return only JSON with the invoice number from "Invoice No. AB-709".',
    "Extract the date and total.\nInvoice: M-204\nDate: 2026-04-09\nTotal: INR 230.00",
    "If there is no price here, say UNKNOWN.\nItem: green pen.",
    "Complete this code:\n\ndef square(x):\n    ",
)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def chat(text):
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    )


def capture():
    import numpy as np
    import torch
    import transformers
    from qwen_export import DIRECTORY
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    if digest(DIRECTORY / "model.safetensors") != SOURCE:
        raise ValueError("Unexpected source checkpoint")
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    model = Qwen2ForCausalLM.from_pretrained(
        DIRECTORY, dtype=torch.float32, local_files_only=True, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(DIRECTORY, local_files_only=True)
    SCRATCH.mkdir(exist_ok=True, parents=True)
    results = []
    with torch.inference_mode():
        for i, prompt in enumerate(PROMPTS):
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ]
            ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
            if ids != tokenizer.encode(chat(prompt), add_special_tokens=False):
                raise ValueError("Unexpected chat template")
            x = torch.tensor([ids])
            output = model(x, use_cache=True, output_hidden_states=True, logits_to_keep=1)
            path = SCRATCH / f"prompt-{i}.npz"
            np.savez(
                path,
                hidden=torch.cat(output.hidden_states, dim=0).numpy(),
                logits=output.logits[0, -1].numpy(),
            )
            generated = []
            for step in range(STEPS):
                token = output.logits[0, -1].argmax().item()
                generated.append(token)
                if token in (151643, 151645) or step + 1 == STEPS:
                    break
                output = model(
                    torch.tensor([[token]]),
                    past_key_values=output.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
            results.append(
                dict(prompt=prompt, ids=ids, continuation=generated, digest=digest(path))
            )
            print(f"Reference {i + 1}/{len(PROMPTS)}: {len(ids)} + {len(generated)}", flush=True)

    metadata = dict(
        torch=torch.__version__,
        transformers=transformers.__version__,
        source=SOURCE,
        steps=STEPS,
        prompts=results,
    )
    (SCRATCH / "reference.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    capture()
