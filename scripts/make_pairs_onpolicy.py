"""Step 2 of DPO data: on-policy pairs from our own SFT model, labelled by the local judge.

    python scripts/make_pairs_onpolicy.py --model checkpoints/sft --stage generate
    python scripts/make_pairs_onpolicy.py --stage judge
    python scripts/make_pairs_onpolicy.py --stage build --n-pairs 10000

generate: the SFT model writes 2 answers per pool prompt (temperature 0.8, different
          random streams), max 1024 tokens.
judge:    the judge compares the two answers twice, order swapped (scripts/judge.py).
build:    keep a pair only if (a) neither answer was cut off at max tokens, (b) the answers
          differ, (c) both judge orders agree. chosen = winner. Then take the first N kept
          prompts and write BOTH datasets on exactly those prompts:
            data/processed/dpo_onpolicy/{train,valid}.jsonl
            data/processed/dpo_ultrafeedback/{train,valid}.jsonl
Every stage is resumable (appends to its jsonl and skips done ids).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, chat_prompt, free, generate_batch, load_model, read_jsonl  # noqa: E402

P = ROOT / "data" / "processed"
GEN, JUDGED = P / "onpolicy_generations.jsonl", P / "onpolicy_judged.jsonl"
PAIR_JUDGE = "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"
MAX_TOKENS, TEMP, N_VALID = 1024, 0.8, 200


def done_ids(path):
    return {r["id"] for r in read_jsonl(path)} if path.exists() else set()


def stage_generate(model_path, chunk=1024, limit=None):
    pool = read_jsonl(P / "dpo_pool.jsonl")[:limit]
    done = done_ids(GEN)
    todo = [p for p in pool if p["id"] not in done]
    model, tok = load_model(model_path)
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        prompts = [chat_prompt([{"role": "user", "content": p["prompt"]}]) for p in part]
        # Two independent samples per prompt: same prompts, different seeds.
        a = generate_batch(model, tok, prompts, MAX_TOKENS, temp=TEMP, seed=1000 + s, verbose=False)
        b = generate_batch(model, tok, prompts, MAX_TOKENS, temp=TEMP, seed=2000 + s, verbose=False)
        with open(GEN, "a") as f:
            for p, x, y in zip(part, a, b):
                f.write(json.dumps({"id": p["id"], "a": x, "b": y}, ensure_ascii=False) + "\n")
        print(f"generated {len(done) + s + len(part)}/{len(pool)}", flush=True)
    free(model, tok)


def stage_judge(limit=None):
    from judge import Judge
    pool = {p["id"]: p for p in read_jsonl(P / "dpo_pool.jsonl")[:limit]}
    gens = read_jsonl(GEN)
    done = done_ids(JUDGED)
    j = Judge(PAIR_JUDGE)
    t0, n = time.time(), 0
    with open(JUDGED, "a") as f:
        for g in gens:
            if g["id"] in done or g["id"] not in pool:
                continue
            if g["a"]["hit_limit"] or g["b"]["hit_limit"] or g["a"]["text"].strip() == g["b"]["text"].strip():
                r = {"skipped": True}  # unusable pair; no need to spend judge time
            else:
                r = j.compare(pool[g["id"]]["prompt"], g["a"]["text"], g["b"]["text"])
            r["id"] = g["id"]
            f.write(json.dumps(r) + "\n")
            n += 1
            if n % 500 == 0:
                el = time.time() - t0
                print(f"judged {n} | {el / 60:.1f} min | {el / n:.2f} s/pair", flush=True)


def stage_build(n_pairs):
    pool = read_jsonl(P / "dpo_pool.jsonl")  # pool order = the seeded shuffle order
    gens = {g["id"]: g for g in read_jsonl(GEN)}
    judged = {r["id"]: r for r in read_jsonl(JUDGED)}
    kept, counts = [], {"judged": 0, "skipped_truncated_or_identical": 0, "orders_disagree": 0}
    for p in pool:
        r = judged.get(p["id"])
        if r is None:
            continue
        counts["judged"] += 1
        if r.get("skipped"):
            counts["skipped_truncated_or_identical"] += 1
            continue
        if not r["agree"]:
            counts["orders_disagree"] += 1
            continue
        g = gens[p["id"]]
        a_wins = r["p_x"] > 0.5
        kept.append({"prompt": p["prompt"],
                     "op_chosen": (g["a"] if a_wins else g["b"])["text"],
                     "op_rejected": (g["b"] if a_wins else g["a"])["text"],
                     "uf_chosen": p["uf_chosen"], "uf_rejected": p["uf_rejected"],
                     "judge_confidence": max(r["p_x"], 1 - r["p_x"])})
    counts["kept_agreeing"] = len(kept)
    if len(kept) < n_pairs + N_VALID:
        print(f"WARNING: only {len(kept)} usable pairs; using all of them")
    sel = kept[: n_pairs + N_VALID]
    random.Random(0).shuffle(sel)
    valid, train = sel[:N_VALID], sel[N_VALID:]
    for name, ck, rk in [("dpo_onpolicy", "op_chosen", "op_rejected"),
                         ("dpo_ultrafeedback", "uf_chosen", "uf_rejected")]:
        d = P / name
        d.mkdir(parents=True, exist_ok=True)
        for split, rows in [("train", train), ("valid", valid)]:
            with open(d / f"{split}.jsonl", "w") as f:
                for x in rows:
                    f.write(json.dumps({"prompt": x["prompt"], "chosen": x[ck],
                                        "rejected": x[rk]}, ensure_ascii=False) + "\n")
    avg = lambda rows, k: sum(len(x[k]) for x in rows) / len(rows)  # noqa: E731
    counts.update({"train_pairs": len(train), "valid_pairs": len(valid),
                   "agreement_rate_pct": 100 * len(kept) / max(1, len(kept) + counts["orders_disagree"]),
                   "onpolicy_avg_chars_chosen": avg(train, "op_chosen"),
                   "onpolicy_avg_chars_rejected": avg(train, "op_rejected"),
                   "uf_avg_chars_chosen": avg(train, "uf_chosen"),
                   "uf_avg_chars_rejected": avg(train, "uf_rejected"),
                   "onpolicy_chosen_longer_pct": 100 * sum(len(x["op_chosen"]) > len(x["op_rejected"]) for x in train) / len(train),
                   "uf_chosen_longer_pct": 100 * sum(len(x["uf_chosen"]) > len(x["uf_rejected"]) for x in train) / len(train)})
    json.dump(counts, open(P / "dpo_pairs.stats.json", "w"), indent=2)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["generate", "judge", "build"], required=True)
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "sft"))
    ap.add_argument("--n-pairs", type=int, default=10_000)
    ap.add_argument("--limit", type=int, help="smoke run: first N pool prompts, *_smoke files")
    a = ap.parse_args()
    if a.limit:
        GEN, JUDGED = P / "onpolicy_generations_smoke.jsonl", P / "onpolicy_judged_smoke.jsonl"
    {"generate": lambda: stage_generate(a.model, limit=a.limit),
     "judge": lambda: stage_judge(a.limit),
     "build": lambda: stage_build(a.n_pairs)}[a.stage]()
