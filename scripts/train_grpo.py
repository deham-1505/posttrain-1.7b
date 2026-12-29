"""Launch mlx-lm-lora GRPO with our prompts and rewards.

    python scripts/train_grpo.py -c configs/grpo.yaml

Why a wrapper: mlx-lm-lora's GRPODataset always renders prompts itself, adding a default
system prompt ("Think ... <think> ... <answer>") and no empty think block. That would make
GRPO rollouts look different from evaluation prompts. GRPODataset can instead take an
already-rendered prompt (text_completion_key), but the CLI doesn't expose it, so we set it
here to our `prompt_text` field: rendered with the exact eval template, thinking off.
Our reward function is registered by importing scripts/rewards.py.
"""
import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rewards  # noqa: E402,F401  (registers "posttrain_reward")
from mlx_lm_lora import train  # noqa: E402
from mlx_lm_lora.trainer import datasets  # noqa: E402

datasets.GRPODataset = functools.partial(datasets.GRPODataset, text_completion_key="prompt_text")

if __name__ == "__main__":
    train.main()
