"""Build GRPO prompts: GSM8K train (math) + RLVR-IFeval (format constraints).

    python scripts/prepare_grpo.py

- GSM8K train: question + the same answer-format instruction used at eval time; reward =
  marked final answer equals the gold number. Decontaminated (13-gram) against all evals.
- RLVR-IFeval: keep constraint types our checkers support with realistic counts
  (rewards.supported). Decontamination: each prompt = <task text> + <constraint sentence>.
  The constraint sentences are, by design, the same templates IFEval uses (that is the
  skill being trained), so we check the TASK TEXT against every eval set. For transparency
  we also record how many prompts the strict full-text rule would have flagged.
Output: data/processed/grpo/{train,valid}.jsonl with
  {prompt, prompt_text (chat template, thinking off), answer, type}
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import chat_prompt  # noqa: E402
from decontaminate import Decontaminator  # noqa: E402
from rewards import supported  # noqa: E402
from run_evals import GSM8K_SUFFIX  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
N_PER_TYPE, N_VALID, SEED = 3000, 100, 42


def main():
    dc = Decontaminator()
    stats = Counter()
    gsm = pd.read_parquet(ROOT / "data/raw/gsm8k/main/train-00000-of-00001.parquet")
    math = []
    for q, a in zip(gsm.question, gsm.answer):
        if dc.hit(q + " " + a):
            stats["gsm8k_removed_contamination"] += 1
            continue
        math.append({"prompt": q + GSM8K_SUFFIX, "answer": a.split("####")[-1].strip(), "type": "gsm8k"})

    rl = pd.read_parquet(ROOT / "data/raw/rlvr_ifeval/data/train-00000-of-00001.parquet")
    ifs, kept_types = [], Counter()
    for msgs, g in zip(rl.messages, rl.ground_truth):
        gt = json.loads(g)
        if not supported(gt):
            stats["ifeval_unsupported_or_extreme_N"] += 1
            continue
        content = msgs[0]["content"]
        task = content.rsplit("\n\n", 1)[0]  # task text without the appended constraint
        if dc.hit(content):
            stats["ifeval_would_be_removed_by_full_text_rule"] += 1
        if dc.hit(task):
            stats["ifeval_removed_contamination_task_text"] += 1
            continue
        ifs.append({"prompt": content, "answer": json.dumps(gt), "type": "ifeval"})
        kept_types[gt["func_name"]] += 1

    rng = random.Random(SEED)
    rng.shuffle(math)
    rng.shuffle(ifs)
    data = math[:N_PER_TYPE] + ifs[:N_PER_TYPE]
    rng.shuffle(data)
    for d in data:
        d["prompt_text"] = chat_prompt([{"role": "user", "content": d["prompt"]}])
    out = ROOT / "data/processed/grpo"
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in [("valid", data[:N_VALID]), ("train", data[N_VALID:])]:
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats.update({"gsm8k_available": len(math), "ifeval_available": len(ifs),
                  "train": len(data) - N_VALID, "valid": N_VALID})
    res = {**stats, "ifeval_constraint_types_available": dict(kept_types.most_common())}
    json.dump(res, open(out / "stats.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
