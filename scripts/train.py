"""Launch mlx_lm_lora training with three fixes. Use for every run from DPO on:

    python scripts/train.py -c configs/dpo_onpolicy_b0.1.yaml

1. YAML values that were silently ignored. mlx_lm_lora only copies a YAML key if the
   matching CLI flag is None, but some flags have non-None argparse defaults
   (gradient_accumulation_steps=1, group_size=4, temperature=1.0, max_completion_length=512,
   epsilon=1e-4, ...). So `gradient_accumulation_steps: 8` in a YAML did nothing. We set
   those defaults to None for every key the YAML sets, so the YAML wins (an explicit CLI
   flag still wins over both). Our SFT run was hit by this: see experiments.md.
2. Sampling with replacement in DPO. train_dpo calls next(iterate_dpo_batches(...)) every
   iteration, which builds a fresh shuffled iterator each time and takes its first batch,
   so batches are drawn with replacement (about 37% of pairs never seen in "1 epoch").
   We hand back one persistent iterator per dataset, giving real epochs.
3. GRPO prompts (only used by train_mode grpo). GRPODataset always renders prompts itself,
   adding a default "Think ... <answer>" system prompt and no empty think block. We point it
   at our pre-rendered `prompt_text` field (exact eval template, thinking off) via
   text_completion_key. Importing rewards registers our "posttrain_reward" function.
"""
import functools
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
import rewards  # noqa: E402,F401  (registers "posttrain_reward")
from mlx_lm_lora import train  # noqa: E402
from mlx_lm_lora.trainer import datasets, dpo_trainer  # noqa: E402

# --- fix 1: YAML beats argparse defaults ---
_build_parser = train.build_parser


def build_parser():
    parser = _build_parser()
    if "-c" in sys.argv or "--config" in sys.argv:
        i = sys.argv.index("-c" if "-c" in sys.argv else "--config")
        cfg = yaml.safe_load(open(sys.argv[i + 1])) or {}
        parser.set_defaults(**{k: None for k in cfg})
    return parser


train.build_parser = build_parser

# --- fix 2: one persistent DPO batch iterator per dataset (epochs, no replacement) ---
_iterate_dpo = dpo_trainer.iterate_dpo_batches
_live = {}


def iterate_dpo_batches(dataset, batch_size, max_seq_length, train=False):
    if not train:  # validation: fresh, ordered pass each time (unchanged behaviour)
        return _iterate_dpo(dataset, batch_size, max_seq_length, train=False)
    key = id(dataset)
    if key not in _live:
        _live[key] = _iterate_dpo(dataset, batch_size, max_seq_length, train=True)
    return _live[key]


dpo_trainer.iterate_dpo_batches = iterate_dpo_batches

# --- fix 3: GRPO prompts rendered by us ---
datasets.GRPODataset = functools.partial(datasets.GRPODataset, text_completion_key="prompt_text")

if __name__ == "__main__":
    train.main()
