"""Run the fixed evaluation suite on one model and write results/<name>.json.

    python scripts/run_evals.py --model models/Qwen3-1.7B --name official
    python scripts/run_evals.py --model checkpoints/sft --name sft --limit 20   # smoke run

Suite (identical settings for every model; see SETTINGS):
  ifeval    541 prompts, scored with lm-evaluation-harness's IFEval checker
  gsm8k     1319 test problems, zero-shot, final number extracted from the answer
  tinymmlu  100 MMLU questions, zero-shot, letter chosen by next-token probability
  alpaca    805 AlpacaEval 2 instructions vs GPT-4 Turbo reference answers, LOCAL judge
  bfcl      BFCL non-live AST (simple_python, multiple, parallel, parallel_multiple),
            scored with BFCL's own ast_checker (run in .venv-bfcl)

Generations are cached in results/outputs/<name>/; re-running skips finished tasks.
"""
import argparse
import datetime
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import (ROOT, STOP_IDS, chat_prompt, free, generate_batch, load_model,  # noqa: E402
                    read_jsonl, write_jsonl)

RAW = ROOT / "data" / "raw"
BFCL_PY = ROOT / ".venv-bfcl" / "bin" / "python"
EVAL_JUDGE = "mlx-community/gemma-3-27b-it-qat-4bit"
SETTINGS = {
    "chat_template": "Qwen3-1.7B (official) template, enable_thinking=False",
    "stop_token_ids": STOP_IDS,
    "temperature": 0.0,
    "batch_size": 64,
    "max_tokens": {"ifeval": 1280, "gsm8k": 512, "alpaca": 1536, "bfcl": 512},
}
GSM8K_SUFFIX = "\nPlease reason step by step, and put your final answer after \"####\"."
BFCL_CATS = ["simple_python", "multiple", "parallel", "parallel_multiple"]


# ---------------------------------------------------------------- task data + prompts
def ifeval_docs():
    return read_jsonl(RAW / "ifeval" / "ifeval_input_data.jsonl")


def gsm8k_docs():
    df = pd.read_parquet(RAW / "gsm8k" / "main" / "test-00000-of-00001.parquet")
    return [{"question": q, "gold": a.split("####")[-1].strip().replace(",", "")}
            for q, a in zip(df.question, df.answer)]


def tinymmlu_docs():
    df = pd.read_parquet(RAW / "tinymmlu" / "all" / "test-00000-of-00001.parquet")
    return [{"question": r.question, "subject": r.subject, "choices": list(r.choices),
             "answer": int(r.answer)} for r in df.itertuples()]


def alpaca_docs():
    return json.load(open(RAW / "alpaca_eval" / "alpaca_eval_gpt4_baseline.json"))


def bfcl_docs():
    base = Path(subprocess.check_output(
        [BFCL_PY, "-c", "import bfcl_eval,os;print(os.path.dirname(bfcl_eval.__file__))"],
        text=True).strip()) / "data"
    docs = []
    for cat in BFCL_CATS:
        for d in read_jsonl(base / f"BFCL_v4_{cat}.json"):
            d["category"] = cat
            docs.append(d)
    return docs


def to_json_schema(x):
    """BFCL uses Python-ish type names; the chat template expects JSON-schema names."""
    m = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
    if isinstance(x, dict):
        return {k: (m.get(v, v) if k == "type" and isinstance(v, str) else to_json_schema(v))
                for k, v in x.items()}
    if isinstance(x, list):
        return [to_json_schema(v) for v in x]
    return x


def build_prompts(task, docs):
    if task == "ifeval":
        return [chat_prompt([{"role": "user", "content": d["prompt"]}]) for d in docs]
    if task == "gsm8k":
        return [chat_prompt([{"role": "user", "content": d["question"] + GSM8K_SUFFIX}])
                for d in docs]
    if task == "alpaca":
        return [chat_prompt([{"role": "user", "content": d["instruction"]}]) for d in docs]
    if task == "bfcl":
        return [chat_prompt(d["question"][0],
                            tools=[{"type": "function", "function": to_json_schema(f)}
                                   for f in d["function"]]) for d in docs]
    raise ValueError(task)


# ---------------------------------------------------------------- scoring
def score_ifeval(docs, outs):
    from lm_eval.tasks.ifeval.utils import process_results
    # 2 letter_frequency prompts name a non-letter ('#', '!'); IFEval's checker then picks a
    # random letter. Seed so re-scoring the same outputs always gives the same number.
    random.seed(0)
    rows = [process_results(d, [o["text"]]) for d, o in zip(docs, outs)]
    n_inst = sum(len(r["inst_level_strict_acc"]) for r in rows)
    return {
        "ifeval_prompt_strict": 100 * sum(r["prompt_level_strict_acc"] for r in rows) / len(rows),
        "ifeval_inst_strict": 100 * sum(sum(r["inst_level_strict_acc"]) for r in rows) / n_inst,
        "ifeval_prompt_loose": 100 * sum(r["prompt_level_loose_acc"] for r in rows) / len(rows),
        "ifeval_inst_loose": 100 * sum(sum(r["inst_level_loose_acc"]) for r in rows) / n_inst,
    }


NUM = r"-?\d[\d,]*(?:\.\d+)?"


def gsm8k_extract(text):
    """strict: an explicitly marked final answer ('#### N' as asked, or '\\boxed{N}').
    flexible (primary metric): the last number anywhere in the response."""
    strict = re.findall(r"(?:####\s*\$?\s*|\\boxed\{\s*\$?)(" + NUM + ")", text)
    nums = re.findall(NUM, text)
    norm = lambda s: s.replace(",", "").rstrip(".") if s else None  # noqa: E731
    return norm(strict[-1] if strict else None), norm(nums[-1] if nums else None)


def same_number(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def score_gsm8k(docs, outs):
    strict = flex = 0
    for d, o in zip(docs, outs):
        s, f = gsm8k_extract(o["text"])
        o["pred_strict"], o["pred_flexible"] = s, f
        strict += same_number(s, d["gold"])
        flex += same_number(f, d["gold"])
    return {"gsm8k_flexible": 100 * flex / len(docs), "gsm8k_strict": 100 * strict / len(docs)}


def run_tinymmlu(model, tok, docs):
    """Zero-shot; the model's answer is whichever of A/B/C/D gets the highest probability
    as the first answer token. (No generation, so no parsing failures.)"""
    from mlx_lm import stream_generate
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
    correct, rows = 0, []
    for d in docs:
        opts = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(d["choices"]))
        subj = d["subject"].replace("_", " ")
        msg = (f"The following is a multiple choice question about {subj}.\n\n"
               f"{d['question']}\n{opts}\n\n"
               "Answer with only the letter (A, B, C, or D) of the correct option.")
        ids = tok.encode(chat_prompt([{"role": "user", "content": msg}]), add_special_tokens=False)
        r = next(stream_generate(model, tok, ids, max_tokens=1))
        lp = [r.logprobs[i].item() for i in letter_ids]
        pred = max(range(4), key=lambda i: lp[i])
        correct += pred == d["answer"]
        rows.append({"pred": pred, "answer": d["answer"], "correct": int(pred == d["answer"])})
    return {"tinymmlu_acc": 100 * correct / len(docs)}, rows


def score_bfcl(out_path):
    res = subprocess.run([BFCL_PY, str(ROOT / "scripts" / "bfcl_score.py"), str(out_path)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-3000:])
    return json.loads(res.stdout.strip().splitlines()[-1])


def score_alpaca(docs, outs, judge_path, ann_path):
    """Win rate of the model vs the GPT-4 Turbo reference, judged locally, both orders."""
    from judge import Judge
    done = {r["i"]: r for r in read_jsonl(ann_path)} if Path(ann_path).exists() else {}
    j = Judge(judge_path)
    t0 = time.time()
    with open(ann_path, "a") as f:
        for i, (d, o) in enumerate(zip(docs, outs)):
            if i in done:
                continue
            r = j.compare(d["instruction"], o["text"], d["output"])
            r["i"] = i
            done[i] = r
            f.write(json.dumps(r) + "\n")
            if (i + 1) % 100 == 0:
                print(f"  judged {i + 1}/{len(docs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    free(j.model)
    rows = [done[i] for i in range(len(docs))]
    return {
        # mean probability that the judge prefers the model over the reference
        "alpaca_winrate": 100 * sum(r["p_x"] for r in rows) / len(rows),
        # hard wins: both orders prefer the model; disagreement between orders = tie (0.5)
        "alpaca_winrate_discrete": 100 * sum(
            1.0 if (r["p_x_first"] > .5 and r["p_x_second"] > .5) else
            0.0 if (r["p_x_first"] < .5 and r["p_x_second"] < .5) else 0.5
            for r in rows) / len(rows),
        "alpaca_order_agreement": 100 * sum(r["agree"] for r in rows) / len(rows),
        "alpaca_avg_chars": sum(len(o["text"]) for o in outs) / len(outs),
        "alpaca_ref_avg_chars": sum(len(d["output"]) for d in docs) / len(docs),
    }


# ---------------------------------------------------------------- main
def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--tasks", default="ifeval,gsm8k,tinymmlu,bfcl,alpaca")
    p.add_argument("--limit", type=int, default=None, help="first N items per task (smoke run)")
    p.add_argument("--judge", default=EVAL_JUDGE)
    args = p.parse_args()

    tasks = args.tasks.split(",")
    name = args.name + (f"_limit{args.limit}" if args.limit else "")
    out_dir = ROOT / "results" / "outputs" / name
    res_path = ROOT / "results" / f"{name}.json"
    result = json.load(open(res_path)) if res_path.exists() else {"scores": {}, "stats": {}}
    result.update({"name": name, "model": args.model, "git_commit": git_commit(),
                   "date": datetime.date.today().isoformat(),
                   "settings": {**SETTINGS, "alpaca_judge": args.judge}})

    loaders = {"ifeval": ifeval_docs, "gsm8k": gsm8k_docs, "tinymmlu": tinymmlu_docs,
               "alpaca": alpaca_docs, "bfcl": bfcl_docs}
    docs = {t: loaders[t]()[: args.limit] for t in tasks}

    # 1) everything that needs the evaluated model
    model = tok = None
    for t in tasks:
        path = out_dir / f"{t}.jsonl"
        if path.exists() and t != "tinymmlu":
            continue
        if model is None:
            model, tok = load_model(args.model)
        t0 = time.time()
        print(f"[{name}] {t}: {len(docs[t])} items", flush=True)
        if t == "tinymmlu":
            scores, rows = run_tinymmlu(model, tok, docs[t])
            write_jsonl(path, rows)
            result["scores"].update(scores)
        else:
            outs = generate_batch(model, tok, build_prompts(t, docs[t]),
                                  max_tokens=SETTINGS["max_tokens"][t],
                                  batch_size=SETTINGS["batch_size"])
            for d, o in zip(docs[t], outs):
                if t == "bfcl":
                    o.update({"id": d["id"], "category": d["category"]})
            write_jsonl(path, outs)
            result["stats"][t] = {
                "avg_output_tokens": sum(o["n_tokens"] for o in outs) / len(outs),
                "hit_max_tokens_pct": 100 * sum(o["hit_limit"] for o in outs) / len(outs)}
        result["stats"].setdefault(t, {})["gen_minutes"] = round((time.time() - t0) / 60, 1)
    if model is not None:
        free(model, tok)

    # 2) scoring (alpaca needs the judge model, loaded after the evaluated model is freed)
    for t in tasks:
        path = out_dir / f"{t}.jsonl"
        if t == "ifeval":
            result["scores"].update(score_ifeval(docs[t], read_jsonl(path)))
        elif t == "gsm8k":
            outs = read_jsonl(path)
            result["scores"].update(score_gsm8k(docs[t], outs))
            write_jsonl(path, outs)  # now with extracted predictions, for error analysis
        elif t == "bfcl":
            result["scores"].update(score_bfcl(path))
        elif t == "alpaca":
            t0 = time.time()
            result["scores"].update(score_alpaca(docs[t], read_jsonl(path), args.judge,
                                                 out_dir / "alpaca_judgments.jsonl"))
            result["stats"].setdefault("alpaca", {})["judge_minutes"] = round((time.time() - t0) / 60, 1)

    res_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(res_path, "w"), indent=2)
    print(json.dumps(result["scores"], indent=2))


if __name__ == "__main__":
    main()
