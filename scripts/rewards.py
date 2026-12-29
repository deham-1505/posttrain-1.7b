"""Verifiable rewards for GRPO: GSM8K answers and IFEval-style format constraints.

Each reward is 0.0 or 1.0, computed by a program, no model involved. These checkers are our
own implementations of the constraint semantics in AI2's RLVR-IFeval data (not the IFEval
evaluation code), so a model that learns to game *our* checker gains nothing on IFEval.

Entry point for mlx-lm-lora:  grpo_reward(prompts, completions, answer, types)
  types[i] == "gsm8k":  answer[i] is the gold number
  types[i] == "ifeval": answer[i] is the RLVR-IFeval ground_truth JSON
"""
import json
import re

from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function

NUM = r"-?\d[\d,]*(?:\.\d+)?"


# ------------------------------------------------------------------ GSM8K
def gsm8k_marked_answers(text):
    """All explicitly marked final answers: '#### N' or '\\boxed{N}'."""
    found = re.findall(r"(?:####\s*\$?\s*|\\boxed\{\s*\$?)(" + NUM + ")", text)
    return [f.replace(",", "").rstrip(".") for f in found]


def gsm8k_reward(text, gold):
    """1.0 iff the response marks exactly one distinct final answer and it equals gold.
    Hedging (several different marked answers) gets 0, so listing guesses can't win."""
    marked = {float(a) for a in gsm8k_marked_answers(text)}
    if len(marked) != 1:
        return 0.0
    return 1.0 if abs(marked.pop() - float(gold.replace(",", ""))) < 1e-6 else 0.0


# ------------------------------------------------------------------ IFEval-style constraints
def words(t):
    return re.findall(r"\b\w+\b", t)


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if re.search(r"\w", s)]


def compare(count, n, quantifier):
    if quantifier == "at least":
        return count >= n
    if quantifier == "at most":
        return count <= n
    if quantifier == "around":  # within 10% (at least +-1)
        return abs(count - n) <= max(1, round(0.1 * n))
    return count == n


def has_letters(t):
    return re.search(r"[A-Za-z]", t) is not None


def strip_code_fence(t):
    t = t.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, flags=re.S)
    return m.group(1) if m else t


def check_json(t):
    try:
        json.loads(strip_code_fence(t))
        return True
    except (ValueError, TypeError):
        return False


def check_two_responses(t):
    parts = [p.strip() for p in t.split("******")]
    return len(parts) == 2 and all(parts) and parts[0] != parts[1]


def check_choice(t, options):
    opts = [o.strip() for o in options.split(",") if o.strip()]
    present = [o for o in opts if o in t]
    return len(present) == 1  # exactly one option: listing all of them doesn't count


def check_paragraphs(t, n, i, first_word):
    paras = [p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]
    if len(paras) != n or i > n:
        return False
    first = words(paras[i - 1])
    return bool(first) and first[0].lower() == first_word.lower()


CHECKERS = {
    "validate_lowercase": lambda t, g: has_letters(t) and t == t.lower(),
    "validate_uppercase": lambda t, g: has_letters(t) and t == t.upper(),
    "validate_no_commas": lambda t, g: "," not in t and "，" not in t,
    "validate_json_format": lambda t, g: check_json(t),
    "validate_quotation": lambda t, g: len(t.strip()) > 2 and t.strip()[0] == '"' and t.strip()[-1] == '"',
    "validate_title": lambda t, g: re.search(r"<<[^\n<>]*\w[^\n<>]*>>", t) is not None,
    "validate_end": lambda t, g: t.strip().endswith(g["end_phrase"].strip()),
    "verify_postscript": lambda t, g: re.search(r"^\s*" + re.escape(g["postscript_marker"]), t, re.M) is not None,
    "validate_two_responses": lambda t, g: check_two_responses(t),
    "validate_choice": lambda t, g: check_choice(t, g["options"]),
    "verify_keywords": lambda t, g: all(re.search(r"\b" + re.escape(k) + r"\b", t, re.I) for k in g["keyword_list"]),
    "validate_forbidden_words": lambda t, g: not any(re.search(r"\b" + re.escape(k) + r"\b", t, re.I) for k in g["forbidden_words"]),
    "verify_keyword_frequency": lambda t, g: len(re.findall(r"\b" + re.escape(g["word"]) + r"\b", t, re.I)) == g["N"],
    "validate_word_constraint": lambda t, g: compare(len(words(t)), g["N"], g["quantifier"]),
    "verify_sentence_constraint": lambda t, g: compare(len(sentences(t)), g["N"], g["quantifier"]),
    "validate_frequency_capital_words": lambda t, g: compare(
        sum(1 for w in words(t) if len(w) > 1 and w.isupper()), g["N"], g["quantifier"]),
    "verify_bullet_points": lambda t, g: len(re.findall(r"^\s*[*-]\s+\S", t, re.M)) == g["N"],
    "validate_placeholders": lambda t, g: len(re.findall(r"\[[^\[\]\n]*\w[^\[\]\n]*\]", t)) >= g["N"],
    "validate_highlighted_sections": lambda t, g: len(re.findall(r"(?<!\*)\*[^\n*]+\*(?!\*)", t)) >= g["N"],
    "verify_paragraph_count": lambda t, g: len([p for p in re.split(r"\n\s*\*\s*\*\s*\*\s*\n", t.strip()) if p.strip()]) == g["N"],
    "validate_sections": lambda t, g: len(re.findall(r"^\s*" + re.escape(g["section_splitter"].strip()) + r"\s*\d+", t, re.M)) == g["N"],
    "validate_paragraphs": lambda t, g: check_paragraphs(t, g["N"], g["i"], g["first_word"]),
}
# Counts above these make the constraint unrealistic for a 1.7B model in 512 tokens:
# every rollout would fail, the group advantage would be 0, and the step would be wasted.
MAX_N = {"verify_bullet_points": 10, "validate_placeholders": 8, "validate_highlighted_sections": 8,
         "verify_paragraph_count": 8, "validate_sections": 8, "validate_paragraphs": 8,
         "verify_keyword_frequency": 5, "validate_frequency_capital_words": 15,
         "verify_sentence_constraint": 25, "validate_word_constraint": 400}


def supported(gt):
    fn = gt["func_name"]
    return fn in CHECKERS and (fn not in MAX_N or (gt.get("N") or 0) <= MAX_N[fn])


def ifeval_reward(text, gt):
    if isinstance(gt, str):
        gt = json.loads(gt)
    try:
        return 1.0 if CHECKERS[gt["func_name"]](text, gt) else 0.0
    except Exception:
        return 0.0


@register_reward_function("posttrain_reward")
def grpo_reward(prompts, completions, answer, types=None):
    out = []
    for i, c in enumerate(completions):
        t = types[i] if types else "gsm8k"
        out.append(gsm8k_reward(c, answer[i]) if t == "gsm8k" else ifeval_reward(c, answer[i]))
    return out
