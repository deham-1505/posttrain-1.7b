"""Build the SFT set: 50k SmolTalk conversations (+500 validation), decontaminated.

    python scripts/prepare_sft.py

Steps
1. Load SmolTalk ("all" mix, ~1M conversations); drop the `longalign` subset
   (very long documents we can't fit in 2048 tokens anyway).
2. Shuffle with a fixed seed.
3. Walk the shuffled list, keeping a conversation if
   - it ends with an assistant turn,
   - it has no 13-gram overlap with any eval set (scripts/decontaminate.py),
   - its rendered chat-template length is <= 2048 tokens,
   until we have 50,000 train + 500 validation examples.
4. Write data/processed/sft/{train,valid}.jsonl as {"messages": [...]} and a stats file.

Rendering note: the chat template puts an empty <think></think> block in front of the
final assistant turn (exactly what the model sees at inference with thinking off).
"""
import glob
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from decontaminate import Decontaminator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "sft"
N_TRAIN, N_VALID, MAX_TOKENS, SEED = 50_000, 500, 2048, 42


def main():
    files = sorted(glob.glob(str(ROOT / "data/raw/smoltalk/data/all/train-*.parquet")))
    rows = []
    for f in files:
        t = pq.read_table(f).to_pylist()
        rows.extend(r for r in t if r["source"] != "longalign")
    print(f"loaded {len(rows):,} conversations")
    random.Random(SEED).shuffle(rows)

    tok = AutoTokenizer.from_pretrained(ROOT / "models" / "Qwen3-1.7B-Base")
    dc = Decontaminator()
    kept, removed, too_long, bad = [], Counter(), 0, 0
    for r in rows:
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        if not msgs or msgs[-1]["role"] != "assistant":
            bad += 1
            continue
        hit = dc.hit(" ".join(m["content"] for m in msgs))
        if hit:
            removed[(r["source"], hit)] += 1
            continue
        text = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        n = len(tok.encode(text))
        if n > MAX_TOKENS:
            too_long += 1
            continue
        kept.append({"messages": msgs, "source": r["source"], "n_tokens": n})
        if len(kept) == N_TRAIN + N_VALID:
            break

    scanned = len(kept) + sum(removed.values()) + too_long + bad
    train, valid = kept[:N_TRAIN], kept[N_TRAIN:]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [("train", train), ("valid", valid)]:
        with open(OUT / f"{name}.jsonl", "w") as f:
            for k in data:
                f.write(json.dumps({"messages": k["messages"]}, ensure_ascii=False) + "\n")
    stats = {
        "scanned": scanned, "kept_train": len(train), "kept_valid": len(valid),
        "removed_contamination_total": sum(removed.values()),
        "removed_contamination": {f"{s} x {e}": c for (s, e), c in removed.most_common()},
        "removed_too_long": too_long, "removed_no_final_assistant": bad,
        "train_tokens_total": sum(k["n_tokens"] for k in train),
        "train_tokens_mean": sum(k["n_tokens"] for k in train) / len(train),
        "train_sources": dict(Counter(k["source"] for k in train).most_common()),
        "multi_turn_pct": 100 * sum(sum(m["role"] == "assistant" for m in k["messages"]) > 1
                                    for k in train) / len(train),
    }
    json.dump(stats, open(OUT / "stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
