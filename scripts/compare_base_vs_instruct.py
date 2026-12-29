"""Phase 0, step 3: send the SAME chat-formatted prompt to the base and the instruct model.

We render the prompt once (instruct model's template, thinking off) and give both models
the identical token ids, so any difference in behaviour comes from the weights alone.
Decoding is greedy (temperature 0), so the output is reproducible.

Usage:
    python scripts/compare_base_vs_instruct.py
    python scripts/compare_base_vs_instruct.py --question "Write a haiku about rain."
"""
import argparse
import gc

import mlx.core as mx
from mlx_lm import generate, load

DEFAULT_QUESTION = "Give me three short tips for sleeping better."


def run(model_path, prompt_ids, max_tokens):
    model, tok = load(model_path)
    # No sampler passed -> greedy decoding (always the most likely next token).
    # generate() stops at the model's own EOS token(s) or at max_tokens.
    out = generate(model, tok, prompt_ids, max_tokens=max_tokens)
    n_tokens = len(tok.encode(out, add_special_tokens=False))
    eos = sorted(tok.eos_token_ids)
    del model, tok
    gc.collect()
    mx.clear_cache()  # free GPU memory before loading the next model
    return out, n_tokens, eos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="models/Qwen3-1.7B-Base")
    p.add_argument("--instruct", default="models/Qwen3-1.7B")
    p.add_argument("--question", default=DEFAULT_QUESTION)
    p.add_argument("--max-tokens", type=int, default=300)
    args = p.parse_args()

    _, tmpl_tok = load(args.instruct, lazy=True)  # lazy: we only need the tokenizer here
    messages = [{"role": "user", "content": args.question}]
    prompt_text = tmpl_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tmpl_tok.encode(prompt_text, add_special_tokens=False)
    print("PROMPT (identical for both models):\n" + prompt_text)

    for name, path in [("BASE", args.base), ("INSTRUCT", args.instruct)]:
        out, n, eos = run(path, prompt_ids, args.max_tokens)
        hit_limit = n >= args.max_tokens - 1
        print(f"\n{'=' * 25} {name}: {path} {'=' * 25}")
        print(f"(stop token ids: {eos}; generated ~{n} tokens"
              f"{' -> hit max_tokens, never stopped on its own' if hit_limit else ''})\n")
        print(out)


if __name__ == "__main__":
    main()
