"""Make a trained checkpoint a proper chat model: correct stop token + chat template.

    python scripts/finalize_model.py checkpoints/sft

The base model's tokenizer stops on <|endoftext|>. Our trained model ends its turns with
<|im_end|>, so we copy the tokenizer/generation files from the official Qwen3-1.7B (same
vocabulary and template; eos = <|im_end|>) and set eos_token_id in config.json. Without this,
anyone loading the published model would see it write <|im_end|> and keep going.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "Qwen3-1.7B"
FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
         "generation_config.json"]


def main(path):
    path = Path(path)
    for f in FILES:
        shutil.copy(SRC / f, path / f)
    for extra in ["chat_template.jinja", "special_tokens_map.json", "added_tokens.json"]:
        if (path / extra).exists():
            (path / extra).unlink()  # avoid a stale template overriding tokenizer_config
    cfg = json.load(open(path / "config.json"))
    cfg["eos_token_id"] = 151645
    json.dump(cfg, open(path / "config.json", "w"), indent=2)
    print(f"finalized {path}: eos=<|im_end|> (151645), official chat template")


if __name__ == "__main__":
    main(sys.argv[1])
