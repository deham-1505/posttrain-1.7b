"""Score BFCL generations with BFCL's own AST checker. Runs in .venv-bfcl:

    .venv-bfcl/bin/python scripts/bfcl_score.py results/outputs/<name>/bfcl.jsonl

Adapter: our models answer in text. We accept both tool-call styles a model might use:
  Qwen:      <tool_call>{"name": ..., "arguments": {...}}</tool_call>   (one per call)
  SmolTalk:  <tool_call>[{"name": ..., "arguments": {...}}, ...]</tool_call>
and, if no tags are present, a bare JSON object/list of the same shape.
Lenient fallback (applied identically to every model): if a block is not valid JSON, we pull
out every complete top-level {...} object inside it (json raw_decode). This rescues calls with
mismatched brackets, e.g. our SFT model mixes the two conventions above and writes
`<tool_call>\n\n{"name": ...}]</tool_call>`. The share of answers that parse strictly is
reported separately as bfcl_format_valid, so the rescue stays visible.
Anything still unparseable counts as wrong. Prints a JSON line of scores; writes per-item
verdicts next to the input file.
"""
import json
import os
import re
import sys

import bfcl_eval
from bfcl_eval.constants.enums import Language
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

DATA = os.path.join(os.path.dirname(bfcl_eval.__file__), "data")
CATS = ["simple_python", "multiple", "parallel", "parallel_multiple"]
MODEL_NAME = "Qwen_Qwen3-1.7B-FC"  # only used by BFCL to look up name-mangling rules


def load(path):
    with open(path) as f:
        return {d["id"]: d for d in map(json.loads, f) if d}


def json_objects(s):
    """Every complete top-level JSON object in s, ignoring stray characters around them."""
    dec, i, objs = json.JSONDecoder(), 0, []
    while (i := s.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(s, i)
            objs.append(obj)
            i = end
        except json.JSONDecodeError:
            i += 1
    return objs


def decode(text, lenient=False):
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.S)
    if not blocks:
        blocks = [text.strip()]
    calls = []
    for b in blocks:
        try:
            obj = json.loads(b.strip())
        except json.JSONDecodeError:
            if not lenient:
                raise
            obj = json_objects(b)
        calls.extend(obj if isinstance(obj, list) else [obj])
    if lenient:
        # Keep only call-shaped objects. Without this, an echoed tool schema or a stray
        # nested {...} (no "name"/"arguments") raises KeyError and fails the whole answer
        # even when the real call is present. Applied identically to every model.
        calls = [c for c in calls if isinstance(c, dict) and "name" in c and "arguments" in c]
    out = []
    for c in calls:
        args = c["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        out.append({c["name"]: args})
    return out


def main(path):
    outs = [json.loads(l) for l in open(path) if l.strip()]
    per_cat, verdicts = {}, []
    n_strict = n_all = 0
    for cat in CATS:
        items = [o for o in outs if o["category"] == cat]
        if not items:
            continue
        qs = load(f"{DATA}/BFCL_v4_{cat}.json")
        ans = load(f"{DATA}/possible_answer/BFCL_v4_{cat}.json")
        ok = 0
        for o in items:
            try:
                decode(o["text"])
                strict_ok = True
            except Exception:
                strict_ok = False
            n_strict += strict_ok
            n_all += 1
            try:
                decoded = decode(o["text"], lenient=True)
                r = ast_checker(qs[o["id"]]["function"], decoded, ans[o["id"]]["ground_truth"],
                                Language.PYTHON, cat, MODEL_NAME)
                valid, err = r["valid"], r.get("error_type")
            except Exception as e:  # unparseable output
                valid, err = False, f"decode_error:{type(e).__name__}"
            ok += valid
            verdicts.append({"id": o["id"], "valid": valid, "error_type": err,
                             "strict_format": strict_ok})
        per_cat[cat] = 100 * ok / len(items)
    with open(path.replace(".jsonl", "_verdicts.jsonl"), "w") as f:
        for v in verdicts:
            f.write(json.dumps(v) + "\n")
    scores = {f"bfcl_{c}": v for c, v in per_cat.items()}
    scores["bfcl_ast_avg"] = sum(per_cat.values()) / len(per_cat)
    scores["bfcl_format_valid"] = 100 * n_strict / n_all
    print(json.dumps(scores))


if __name__ == "__main__":
    main(sys.argv[1])
