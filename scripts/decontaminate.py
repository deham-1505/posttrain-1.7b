"""13-gram decontamination against every evaluation set.

A training example is dropped if ANY 13-word sequence in it also appears in ANY eval item
(IFEval prompts, GSM8K test questions+answers, tinyMMLU questions+choices, AlpacaEval
instructions, BFCL questions). Words = lowercase alphanumeric runs, so punctuation and
case differences don't hide a copy.

Limitation (documented): eval items shorter than 13 words contribute no 13-grams, so an
exact copy of a very short eval prompt would not be caught by this rule.

Usage as a module:
    dc = Decontaminator()            # builds the eval n-gram index once
    hit = dc.hit("some training text")   # name of the eval set it overlaps, or None
"""
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
N = 13
WORD = re.compile(r"[a-z0-9]+")


def ngrams(text, n=N):
    w = WORD.findall(text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def eval_texts():
    """Yield (eval_set_name, text) for every eval item."""
    for l in open(RAW / "ifeval" / "ifeval_input_data.jsonl"):
        if l.strip():
            yield "ifeval", json.loads(l)["prompt"]
    g = pd.read_parquet(RAW / "gsm8k" / "main" / "test-00000-of-00001.parquet")
    for q, a in zip(g.question, g.answer):
        yield "gsm8k", q
        yield "gsm8k", a
    t = pd.read_parquet(RAW / "tinymmlu" / "all" / "test-00000-of-00001.parquet")
    for q, ch in zip(t.question, t.choices):
        yield "tinymmlu", q + " " + " ".join(ch)
    for d in json.load(open(RAW / "alpaca_eval" / "alpaca_eval_gpt4_baseline.json")):
        yield "alpaca_eval", d["instruction"]
    bfcl_py = ROOT / ".venv-bfcl" / "bin" / "python"
    base = Path(subprocess.check_output(
        [bfcl_py, "-c", "import bfcl_eval,os;print(os.path.dirname(bfcl_eval.__file__))"],
        text=True).strip()) / "data"
    for cat in ["simple_python", "multiple", "parallel", "parallel_multiple"]:
        for l in open(base / f"BFCL_v4_{cat}.json"):
            if l.strip():
                d = json.loads(l)
                yield "bfcl", " ".join(m["content"] for turn in d["question"] for m in turn)


class Decontaminator:
    def __init__(self):
        self.index = {}  # n-gram -> eval set name
        for name, text in eval_texts():
            for g in ngrams(text):
                self.index.setdefault(g, name)

    def hit(self, text):
        for g in ngrams(text):
            if g in self.index:
                return self.index[g]
        return None


if __name__ == "__main__":
    dc = Decontaminator()
    print(f"{len(dc.index):,} eval 13-grams")
    # Sanity checks: an eval item must hit itself; unrelated text must not.
    q = pd.read_parquet(RAW / "gsm8k" / "main" / "test-00000-of-00001.parquet").question[0]
    assert dc.hit("Please solve: " + q.upper()) == "gsm8k"
    assert dc.hit("The quick brown fox jumps over the lazy dog " * 3) is None
    print("sanity checks passed")
