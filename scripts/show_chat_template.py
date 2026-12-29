"""Phase 0, step 4: print the exact text that Qwen3's chat template produces.

A chat model never sees "messages": it sees one long string with special tokens.
The chat template (a Jinja program stored in tokenizer_config.json) builds that string.

Usage:
    python scripts/show_chat_template.py --model models/Qwen3-1.7B
"""
import argparse

from transformers import AutoTokenizer


def show(title, text):
    print(f"\n{'=' * 20} {title} {'=' * 20}")
    # Mark each newline with ⏎ so the whitespace (which the model DOES see) is visible.
    print(text.replace("\n", "⏎\n"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen3-1.7B")
    p.add_argument("--compare", default="models/Qwen3-1.7B-Base",
                   help="second tokenizer whose template we compare against")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)

    one_turn = [{"role": "user", "content": "What is 2+2?"}]

    # 1) Prompt for generation, thinking ON (Qwen3's default).
    show("generation prompt, enable_thinking=True (default)",
         tok.apply_chat_template(one_turn, tokenize=False, add_generation_prompt=True))

    # 2) Same, thinking OFF: the template pre-fills an EMPTY <think></think> block,
    #    so the model "has already thought" and goes straight to the answer.
    show("generation prompt, enable_thinking=False",
         tok.apply_chat_template(one_turn, tokenize=False, add_generation_prompt=True,
                                 enable_thinking=False))

    # 3) A full multi-turn conversation, as it will look in SFT training data (Phase 2).
    #    Look at WHICH assistant turns get a <think> block and which don't.
    convo = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "2+2 = 4."},
    ]
    show("full conversation (training-data view), enable_thinking=False",
         tok.apply_chat_template(convo, tokenize=False, enable_thinking=False))

    # 4) Special tokens are single token ids, not the characters "<", "|", "i", "m"...
    print(f"\n{'=' * 20} special tokens {'=' * 20}")
    for t in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"]:
        print(f"{t!r:18} -> ids {tok.encode(t, add_special_tokens=False)}")
    print(f"eos_token of {args.model}: {tok.eos_token!r}")

    # 5) The Base and instruct tokenizers ship slightly different templates. Do they
    #    render our prompt identically? (If not, we pick ONE template for everything.)
    other = AutoTokenizer.from_pretrained(args.compare)
    a = tok.apply_chat_template(one_turn, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    b = other.apply_chat_template(one_turn, tokenize=False, add_generation_prompt=True,
                                  enable_thinking=False)
    print(f"\nSame rendered prompt as {args.compare}? {a == b}")
    print(f"eos_token of {args.compare}: {other.eos_token!r}")


if __name__ == "__main__":
    main()
