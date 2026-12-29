"""Step 1 of DPO data: build the shared prompt pool and the off-the-shelf UltraFeedback pairs.

    python scripts/make_pairs_ultrafeedback.py

UltraFeedback (binarized) gives, per prompt, a "chosen" answer (highest GPT-4 rating among 4
models' answers) and a "rejected" one (a random lower-rated answer).

Filters, in order (seeded shuffle first):
  - single-turn prompts only, score_chosen > score_rejected (no ties), chosen != rejected
  - prompt <= 512 tokens, chosen/rejected <= 1024 tokens (they must fit DPO's 2048 context)
  - no 13-gram overlap of prompt or answers with any eval set
Output: data/processed/dpo_pool.jsonl  ({id, prompt, uf_chosen, uf_rejected})
The on-policy script later uses the SAME prompts, so both DPO datasets share prompts.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from decontaminate import Decontaminator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POOL_SIZE, SEED = 16_000, 42


def main():
    df = pd.read_parquet(ROOT / "data/raw/ultrafeedback/data/train_prefs-00000-of-00001.parquet")
    rows = df.to_dict("records")
    random.Random(SEED).shuffle(rows)
    tok = AutoTokenizer.from_pretrained(ROOT / "models" / "Qwen3-1.7B-Base")
    dc = Decontaminator()
    n_tok = lambda s: len(tok.encode(s))  # noqa: E731
    stats = {"scanned": 0, "multi_turn_or_bad": 0, "tie_or_identical": 0, "too_long": 0,
             "contaminated": {}, "duplicate_prompt": 0}
    pool, seen = [], set()
    for r in rows:
        stats["scanned"] += 1
        ch, rj = list(r["chosen"]), list(r["rejected"])
        if len(ch) != 2 or len(rj) != 2 or ch[1]["role"] != "assistant":
            stats["multi_turn_or_bad"] += 1
            continue
        prompt, c, j = r["prompt"].strip(), ch[1]["content"].strip(), rj[1]["content"].strip()
        if r["score_chosen"] <= r["score_rejected"] or c == j or not c or not j:
            stats["tie_or_identical"] += 1
            continue
        if prompt in seen:
            stats["duplicate_prompt"] += 1
            continue
        if n_tok(prompt) > 512 or n_tok(c) > 1024 or n_tok(j) > 1024:
            stats["too_long"] += 1
            continue
        hit = dc.hit(prompt + "\n" + c + "\n" + j)
        if hit:
            stats["contaminated"][hit] = stats["contaminated"].get(hit, 0) + 1
            continue
        seen.add(prompt)
        pool.append({"id": r["prompt_id"], "prompt": prompt, "uf_chosen": c, "uf_rejected": j})
        if len(pool) == POOL_SIZE:
            break
    out = ROOT / "data" / "processed" / "dpo_pool.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for p in pool:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    stats["pool_size"] = len(pool)
    json.dump(stats, open(out.with_suffix(".stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
