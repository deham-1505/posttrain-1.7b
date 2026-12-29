"""Shared helpers: load a model, build chat prompts (thinking off), batched greedy generation.

Every evaluated model goes through exactly these functions, so prompts, template, stop
tokens and decoding are identical across Base / SFT / DPO / GRPO / official.
"""
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parent.parent
# One template for everyone: the official instruct tokenizer's chat template. (Base and
# instruct render identical prompts; we checked in Phase 0.)
TEMPLATE_TOKENIZER = ROOT / "models" / "Qwen3-1.7B"
# Identical stop rule for every model: end of chat turn OR end of document.
STOP_IDS = [151645, 151643]  # <|im_end|>, <|endoftext|>


def load_model(path):
    model, tok = load(str(path))
    tok.eos_token_ids = STOP_IDS
    return model, tok


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    mx.clear_cache()


_template_tok = None


def chat_prompt(messages, tools=None):
    """Render messages with Qwen3's template, thinking disabled, ready for the assistant."""
    global _template_tok
    if _template_tok is None:
        from transformers import AutoTokenizer
        _template_tok = AutoTokenizer.from_pretrained(TEMPLATE_TOKENIZER)
    return _template_tok.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)


def generate_batch(model, tok, prompts, max_tokens, temp=0.0, batch_size=64, seed=0,
                   verbose=True):
    """Generate for a list of prompt strings. Greedy by default (temp=0).

    Returns list of dicts: text, n_tokens, hit_limit.
    """
    mx.random.seed(seed)
    ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
    # Sort by prompt length so each batch has similar lengths (less padding work),
    # then restore the original order.
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = [None] * len(ids)
    t0, n_tok = time.time(), 0
    chunk = batch_size * 4  # hand the continuous batcher a few batches at a time
    for s in range(0, len(order), chunk):
        idx = order[s:s + chunk]
        r = batch_generate(model, tok, [ids[i] for i in idx], max_tokens=max_tokens,
                           return_token_ids=True, sampler=make_sampler(temp=temp),
                           completion_batch_size=batch_size, prefill_batch_size=8)
        for i, text, toks in zip(idx, r.texts, r.token_ids):
            out[i] = {"text": text, "n_tokens": len(toks), "hit_limit": len(toks) >= max_tokens}
            n_tok += len(toks)
        if verbose:
            el = time.time() - t0
            print(f"  generated {min(s + chunk, len(ids))}/{len(ids)} | {n_tok} tok | "
                  f"{n_tok / el:.0f} tok/s | {el / 60:.1f} min", flush=True)
    return out


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
