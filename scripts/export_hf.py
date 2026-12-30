"""Build upload-ready Hugging Face folders for the trained models (does NOT upload).

    uv run python scripts/export_hf.py [hf_user] [github_url]   # writes hf_export/<repo>/ for every model
    uv run hf upload <user>/<repo> hf_export/<repo> .    # upload, run by hand after review

Each folder gets: the fused bf16 weights (hard-linked, no copy), a transformers-ready config.json
(MLX writes a minimal one without "architectures"), tokenizer + chat template, generation config,
and a model card with this model's measured scores and the full pipeline table.
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT  # noqa: E402

OUT = ROOT / "hf_export"
JUDGE = "Gemma-3-27B-it QAT 4-bit"

# repo name -> (checkpoint dir, results name, one-line description, parent repo or None)
MODELS = {
    "Qwen3-1.7B-Base-SFT-SmolTalk": (
        "sft", "sft", "Stage 1 of 3: supervised fine-tuning of Qwen3-1.7B-Base on 50k SmolTalk "
        "conversations (full fine-tune).", None),
    "Qwen3-1.7B-Base-SFT-DPO-OnPolicy": (
        "dpo_onpolicy_b0.05", "dpo_onpolicy_b0.05", "Stage 2 of 3: DPO (β 0.05) on 10k on-policy "
        "preference pairs labelled by a local LLM judge, on top of the SFT model.",
        "Qwen3-1.7B-Base-SFT-SmolTalk"),
    "Qwen3-1.7B-Base-SFT-DPO-GRPO": (
        "grpo", "grpo", "Stage 3 of 3 (final): GRPO with verifiable rewards (GSM8K answers + "
        "IFEval-style format constraints) on top of the DPO model.",
        "Qwen3-1.7B-Base-SFT-DPO-OnPolicy"),
}
STAGES = [("Qwen3-1.7B-Base", "base"), ("+ SFT", "sft"), ("+ DPO (on-policy, β 0.05)", "dpo_onpolicy_b0.05"),
          ("+ GRPO", "grpo"), ("Qwen3-1.7B official (non-thinking)", "official")]
WEAK = {
    "sft": """- **Repetition loops:** under greedy decoding 14% of IFEval answers run to the token limit.
- **Tool-call format:** it blends two formats (`<tool_call>\\n\\n{...}]</tool_call>`), so strict
  parsers fail; the call itself is usually right (BFCL 69 with a lenient parser).
- Weak at open-ended chat (AlpacaEval 3.8): use the DPO or GRPO stage for that.""",
    "dpo_onpolicy_b0.05": """- **Tool calling regressed** (BFCL 69 → 47): it often explains how to call a function
  instead of calling it. Don't use it for function calling.
- Longer answers than SFT (+35% characters); 16% of IFEval answers hit the token limit.""",
    "grpo": """- **Tool calling degrades further** (BFCL 69 → 47 → 19 across SFT → DPO → GRPO). It still has
  the right function and arguments ~70% of the time, but duplicates the call or adds stray
  brackets. Don't use it for function calling.
- **Minimal compliance:** it sometimes satisfies a format constraint while skipping the task (asked
  to ask a question in lowercase, it echoes the given sentence in lowercase quotes).
- Ends its turn with `<|endoftext|>` about as often as `<|im_end|>` (a habit picked up during
  GRPO; SFT/DPO always use `<|im_end|>`). Both are stop tokens in `generation_config.json`, so
  `generate()` stops correctly; custom generation loops should stop on both.""",
}
KEEP = ["model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
        "generation_config.json"]


def scores(name):
    return json.load(open(ROOT / "results" / f"{name}.json"))["scores"]


def table(highlight):
    rows = ["| Model | IFEval prompt strict | GSM8K flexible / strict | tinyMMLU | BFCL AST | AlpacaEval WR* |",
            "|---|---|---|---|---|---|"]
    for label, n in STAGES:
        s = scores(n)
        cells = [f"{s['ifeval_prompt_strict']:.1f}", f"{s['gsm8k_flexible']:.1f} / {s['gsm8k_strict']:.1f}",
                 f"{s['tinymmlu_acc']:.0f}", f"{s['bfcl_ast_avg']:.1f}", f"{s['alpaca_winrate']:.1f}"]
        if n == highlight:
            label, cells = f"**{label} (this model)**", [f"**{c}**" for c in cells]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def card(repo, ckpt, res, desc, parent, user, github=None):
    base = f"{user}/{parent}" if parent else "Qwen/Qwen3-1.7B-Base"
    return f"""---
license: apache-2.0
base_model: {base}
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- qwen3
- mlx
- sft
- dpo
- grpo
- post-training
datasets:
- HuggingFaceTB/smoltalk
- HuggingFaceH4/ultrafeedback_binarized
- openai/gsm8k
- allenai/RLVR-IFeval
---

# {repo}

{desc}

Part of a from-scratch reproduction of the Tülu 3 post-training recipe (SFT → DPO → GRPO) on
Qwen3-1.7B-Base, run entirely on one Apple M5 Max laptop (64 GB) with MLX, with zero budget.
It is a **learning and measurement project**, not a model meant to replace the official
Qwen3-1.7B, which is much stronger on almost every benchmark (see the table).

## Evaluation

Every model below was scored with the same harness: same prompts, Qwen3 chat template with
thinking off, greedy decoding, identical token limits.

{table(res)}

\\* AlpacaEval 2 prompts, **local judge: {JUDGE}** (pairwise vs the GPT-4 Turbo reference
answers, both orders averaged, no length control). Not comparable to the public AlpacaEval
leaderboard; compare rows with each other only. tinyMMLU has 100 items (± ~5 points). BFCL is the
non-live AST subset (1,000 items) scored with a lenient JSON parser; none of the trained models
uses the exact `<tool_call>` format (strict format-valid rate 0%, official model 98%).

## Known weaknesses

{WEAK[res]}
- Small model, no safety tuning beyond what SmolTalk/UltraFeedback contain; hallucinates facts.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{user}/{repo}")
model = AutoModelForCausalLM.from_pretrained("{user}/{repo}", torch_dtype="auto")
msgs = [{{"role": "user", "content": "Give me three tips for writing clear emails."}}]
inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                 return_dict=True, return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=300)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

With MLX: `mlx_lm.generate --model {user}/{repo} --prompt "..."`. The model was trained and
evaluated with thinking disabled (`enable_thinking=False`, i.e. an empty `<think></think>` block).

## Training

| Stage | Data | Method | Time / peak memory (M5 Max) |
|---|---|---|---|
| SFT | 50,000 SmolTalk conversations (870 removed by 13-gram decontamination against all eval sets) | full fine-tune, loss on assistant turn only, lr 2e-5 cosine, batch 4 | 7.0 h / 23 GB |
| DPO | 10,000 on-policy pairs: the SFT model wrote 2 answers per UltraFeedback prompt, Qwen3-30B-A3B judged both orders, kept if both agree | LoRA r64 (all layers), sigmoid loss, β 0.05, 32 pairs/step, 1 epoch, lr 5e-6 | 66 min / 31 GB |
| GRPO | 2,950 GSM8K-train + 2,950 RLVR-IFeval prompts (decontaminated vs IFEval) | LoRA r64, 8 prompts × 8 samples/step, 200 steps, KL 0.04, binary verifiable rewards | 2.75 h / 35 GB |

Seed 42 throughout. SFT updates all weights; the DPO and GRPO LoRA adapters were merged into\nthe weights before the next stage. Full
configs, logs of every run (including failed ones), ablations (on-policy vs UltraFeedback pairs,
a DPO β sweep) and error analysis are in the project repository{": " + github if github else "."}
"""


def export(repo, ckpt, res, desc, parent, user, github=None):
    src, dst = ROOT / "checkpoints" / ckpt, OUT / repo
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in KEEP:
        if f == "model.safetensors":
            os.link(src / f, dst / f)  # hard link: same 3.4 GB file, no copy
        else:
            shutil.copy(src / f, dst / f)
    # transformers-ready config: architecture fields from the base model's config, our eos
    cfg = json.load(open(ROOT / "models" / "Qwen3-1.7B-Base" / "config.json"))
    mlx_cfg = json.load(open(src / "config.json"))
    for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
              "intermediate_size", "vocab_size", "tie_word_embeddings"):
        assert cfg[k] == mlx_cfg[k], k
    cfg["eos_token_id"] = 151645  # <|im_end|>, the chat turn end
    cfg["torch_dtype"] = "bfloat16"
    json.dump(cfg, open(dst / "config.json", "w"), indent=2)
    (dst / "README.md").write_text(card(repo, ckpt, res, desc, parent, user, github))
    print(f"wrote {dst}")


if __name__ == "__main__":
    user = sys.argv[1] if len(sys.argv) > 1 else "Deham15"
    github = sys.argv[2] if len(sys.argv) > 2 else None
    for repo, spec in MODELS.items():
        export(repo, *spec, user, github)
