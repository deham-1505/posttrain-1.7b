"""Build the results table and plots from results/*.json and the GRPO training log.

    python scripts/make_report.py

Writes results/summary.md (every evaluated model, every metric) and results/plots/*.png:
  stages.png       one panel per benchmark: Base -> SFT -> DPO -> GRPO, official as a reference line
  dpo_tradeoff.png AlpacaEval vs BFCL for SFT and every DPO run (the alignment-tax frontier)
  grpo_curves.png  GRPO training reward, completion length and KL per step
  ifeval_types.png IFEval accuracy per instruction type: DPO (GRPO's start) vs GRPO vs official
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT  # noqa: E402

RES, PLOTS = ROOT / "results", ROOT / "results" / "plots"
JUDGE = "Gemma-3-27B-it QAT 4-bit"

# Reference palette (dataviz skill, light mode): one series -> slot 1; text and grid in neutral inks.
BLUE, TEXT, TEXT2, GRID, REF = "#257de0", "#191919", "#666666", "#e5e5e5", "#666666"

ORDER = ["base", "sft", "dpo_ultrafeedback_b0.1", "dpo_onpolicy_b0.05", "dpo_onpolicy_b0.1",
         "dpo_onpolicy_b0.3", "grpo", "official"]
LABEL = {"base": "Base", "sft": "SFT", "dpo_ultrafeedback_b0.1": "DPO UltraFeedback β0.1",
         "dpo_onpolicy_b0.05": "DPO on-policy β0.05", "dpo_onpolicy_b0.1": "DPO on-policy β0.1",
         "dpo_onpolicy_b0.3": "DPO on-policy β0.3", "grpo": "GRPO", "official": "Qwen3-1.7B (official)"}
STAGES = ["base", "sft", "dpo_onpolicy_b0.05", "grpo"]  # the main pipeline
METRICS = [("ifeval_prompt_strict", "IFEval\nprompt strict"), ("gsm8k_flexible", "GSM8K\n(flexible)"),
           ("tinymmlu_acc", "tinyMMLU"), ("bfcl_ast_avg", "BFCL AST\n(lenient parse)"),
           ("alpaca_winrate", "AlpacaEval 2 prompts\nlocal judge")]
COLS = [("ifeval_prompt_strict", "IFEval prompt strict"), ("ifeval_inst_strict", "IFEval inst strict"),
        ("gsm8k_flexible", "GSM8K flex"), ("gsm8k_strict", "GSM8K strict"), ("tinymmlu_acc", "tinyMMLU"),
        ("bfcl_ast_avg", "BFCL AST avg"), ("bfcl_format_valid", "BFCL format valid %"),
        ("alpaca_winrate", "AlpacaEval WR"), ("alpaca_avg_chars", "Avg chars")]


def load():
    return {n: json.load(open(RES / f"{n}.json")) for n in ORDER if (RES / f"{n}.json").exists()}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def summary(R):
    lines = [f"# Results\n", f"All models: same prompts, Qwen3 chat template with thinking off, greedy "
             f"decoding, identical token limits. AlpacaEval = **AlpacaEval 2 prompts, local judge: "
             f"{JUDGE}**, pairwise vs GPT-4 Turbo reference, both orders, no length control; compare "
             f"stages with each other, not with the public leaderboard. BFCL = non-live AST subset "
             f"(1000 items), lenient JSON parse; strict format-valid rate shown separately.\n",
             "| Model | " + " | ".join(c for _, c in COLS) + " |",
             "|---|" + "---|" * len(COLS)]
    for n, r in R.items():
        s = r["scores"]
        lines.append(f"| {LABEL[n]} | " + " | ".join(
            f"{s[k]:.0f}" if k == "alpaca_avg_chars" else f"{s[k]:.1f}" if k in s else "–"
            for k, _ in COLS) + " |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot_stages(R):
    stages = [n for n in STAGES if n in R]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(15, 3.8))
    for ax, (k, title) in zip(axes, METRICS):
        vals = [R[n]["scores"][k] for n in stages]
        x = range(len(stages))
        ax.bar(x, vals, width=0.6, color=BLUE, edgecolor="white", linewidth=2)
        for i, v in zip(x, vals):
            ax.text(i, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=TEXT)
        sub = ""
        if "official" in R:  # official model = dashed reference line, value named in the subtitle
            ref = R["official"]["scores"][k]
            ax.axhline(ref, color=REF, linestyle="--", linewidth=1.2)
            sub = f"\n- - official Qwen3-1.7B: {ref:.1f}"
        ax.set_xticks(list(x), [LABEL[n].replace("DPO on-policy β0.05", "DPO") for n in stages],
                      fontsize=9, color=TEXT)
        ax.set_ylim(0, 100)
        ax.set_title(title.replace("\n", " ") + sub, fontsize=10, color=TEXT)
        style(ax)
    fig.suptitle("Qwen3-1.7B-Base through each post-training stage (higher is better)",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "stages.png", dpi=160)


def plot_tradeoff(R):
    runs = [n for n in ["sft", "dpo_ultrafeedback_b0.1", "dpo_onpolicy_b0.3", "dpo_onpolicy_b0.1",
                        "dpo_onpolicy_b0.05", "grpo"] if n in R]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    xs = [R[n]["scores"]["alpaca_winrate"] for n in runs]
    ys = [R[n]["scores"]["bfcl_ast_avg"] for n in runs]
    ax.scatter(xs, ys, s=70, color=BLUE, edgecolors="white", linewidths=2, zorder=3)
    offset = {"dpo_ultrafeedback_b0.1": (7, 6), "dpo_onpolicy_b0.3": (7, -13)}  # these two nearly coincide
    for n, x, y in zip(runs, xs, ys):
        ax.annotate(LABEL[n], (x, y), xytext=offset.get(n, (7, 4)), textcoords="offset points", fontsize=9,
                    color=TEXT)
    ax.set_xlabel("AlpacaEval win rate, local judge (%)", color=TEXT2, fontsize=9)
    ax.set_ylabel("BFCL AST accuracy (%)", color=TEXT2, fontsize=9)
    ax.set_xlim(0, max(xs) * 1.5)
    ax.set_ylim(0, 80)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_title("Alignment tax: preference win rate vs tool calling", fontsize=11, color=TEXT,
                 loc="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "dpo_tradeoff.png", dpi=160)


def parse_grpo_log(path):
    text = re.sub(r"\x1b\[[0-9;]*m", "", path.read_bytes().decode("utf-8", "replace"))
    text = text.replace("\r", "\n")
    rows = []
    for m in re.finditer(r"\nIter (\d+):\n(.*?)(?=\n={20,})", text, flags=re.S):
        b = m.group(2)
        get = lambda pat: (float(x.group(1)) if (x := re.search(pat, b)) else None)  # noqa: E731
        rows.append({"it": int(m.group(1)), "reward": get(r"Total Rewards:\s+μ=([\d.]+)"),
                     "tokens": get(r"Avg tokens: ([\d.]+)"), "kl": get(r"KL Divergence: ([\d.eE+-]+)"),
                     "hit": get(r"Hit limit: ([\d.]+)%")})
    return [r for r in rows if r["reward"] is not None]


def plot_grpo(rows):
    def smooth(v, w=5):  # rolling mean over 5 reports = 50 optimizer steps
        return [sum(v[max(0, i - w + 1):i + 1]) / len(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]

    it = [r["it"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, (k, title) in zip(axes, [("reward", "Training reward (batch mean, 0–1)"),
                                      ("tokens", "Completion length (avg tokens)"),
                                      ("kl", "KL to DPO reference (per token)")]):
        v = [r[k] for r in rows]
        ax.plot(it, v, color=BLUE, alpha=0.25, linewidth=1)
        ax.plot(it, smooth(v), color=BLUE, linewidth=2)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("optimizer step", color=TEXT2, fontsize=9)
        style(ax)
    axes[0].text(0.98, 0.04, "faint: logged every 10 steps · bold: rolling mean of 5 logs (50 steps)", transform=axes[0].transAxes,
                 ha="right", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(PLOTS / "grpo_curves.png", dpi=160)


# IFEval instruction types with no counterpart among the GRPO reward checkers (scripts/rewards.py)
UNTRAINED = {"language:response_language", "keywords:letter_frequency", "combination:repeat_prompt"}


def ifeval_by_type(name):
    import random
    from lm_eval.tasks.ifeval.utils import process_results
    random.seed(0)  # same reason as score_ifeval in run_evals.py
    docs = [json.loads(l) for l in open(ROOT / "data/raw/ifeval/ifeval_input_data.jsonl")]
    outs = [json.loads(l) for l in open(RES / "outputs" / name / "ifeval.jsonl")]
    per = {}
    for d, o in zip(docs, outs):
        r = process_results(d, [o["text"]])
        for iid, ok in zip(d["instruction_id_list"], r["inst_level_strict_acc"]):
            per.setdefault(iid, []).append(ok)
    return {k: (100 * sum(v) / len(v), len(v)) for k, v in per.items()}


def plot_ifeval_types(before="dpo_onpolicy_b0.05", after="grpo", ref="official"):
    A, B, O = ifeval_by_type(before), ifeval_by_type(after), ifeval_by_type(ref)
    keys = sorted(A, key=lambda k: B[k][0] - A[k][0])  # biggest GRPO gain at the top
    json.dump({k: {before: A[k][0], after: B[k][0], ref: O[k][0], "n": A[k][1],
                   "in_grpo_data": k not in UNTRAINED} for k in keys},
              open(RES / "ifeval_by_type.json", "w"), indent=1)
    fig, ax = plt.subplots(figsize=(8, 8))
    for y, k in enumerate(keys):
        ax.plot([A[k][0], B[k][0]], [y, y], color=GRID, linewidth=2, zorder=1)
    y = range(len(keys))
    ax.scatter([A[k][0] for k in keys], y, s=45, color="#a0a0a0", zorder=2, label="DPO β0.05 (GRPO start)")
    ax.scatter([B[k][0] for k in keys], y, s=60, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3,
               label="GRPO")
    ax.scatter([O[k][0] for k in keys], y, s=45, facecolors="none", edgecolors=TEXT, linewidths=1.2, zorder=2,
               label="Official Qwen3-1.7B")
    ax.set_yticks(list(y), [f"{k.split(':')[1]}  (n={A[k][1]})" + ("  · not in GRPO data" if k in UNTRAINED else "")
                            for k in keys], fontsize=8, color=TEXT)
    ax.set_xlim(-2, 102)
    ax.set_xlabel("instruction-level strict accuracy (%)", color=TEXT2, fontsize=9)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8, frameon=False,
              borderaxespad=0.3)
    fig.suptitle("IFEval per instruction type, before vs after GRPO (sorted by gain)", fontsize=11,
                 color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Grey dot hidden behind blue = unchanged. Small n: a 1-prompt change moves a row by 2–10 points.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(PLOTS / "ifeval_types.png", dpi=160)


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True)
    R = load()
    summary(R)
    plot_stages(R)
    plot_tradeoff(R)
    if all((RES / "outputs" / n / "ifeval.jsonl").exists() for n in ["dpo_onpolicy_b0.05", "grpo", "official"]):
        plot_ifeval_types()
    log = ROOT / "logs" / "train_grpo.log"
    if log.exists() and (rows := parse_grpo_log(log)):
        plot_grpo(rows)
        json.dump(rows, open(RES / "grpo_training_curve.json", "w"))
        print(f"grpo log: {len(rows)} steps")
