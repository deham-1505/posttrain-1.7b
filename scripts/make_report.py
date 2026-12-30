"""Build the results table and plots from results/*.json and the GRPO training log.

    python scripts/make_report.py

Writes results/summary.md (every evaluated model, every metric) and results/plots/*.png:
  stages.png       one panel per benchmark: Base -> SFT -> DPO -> GRPO, official as a reference line
  dpo_tradeoff.png AlpacaEval vs BFCL for SFT and every DPO run (the alignment-tax frontier)
  grpo_curves.png  GRPO training reward, completion length and KL per step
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
    for n, x, y in zip(runs, xs, ys):
        ax.annotate(LABEL[n], (x, y), xytext=(7, 4), textcoords="offset points", fontsize=9,
                    color=TEXT)
    ax.set_xlabel("AlpacaEval win rate, local judge (%)", color=TEXT2, fontsize=9)
    ax.set_ylabel("BFCL AST accuracy (%)", color=TEXT2, fontsize=9)
    ax.set_xlim(0, max(xs) * 1.5)
    ax.set_ylim(0, 80)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_title("DPO alignment tax: preference gains vs tool calling", fontsize=11, color=TEXT,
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
    def smooth(v, w=10):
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
    axes[0].text(0.98, 0.04, "faint: per step · bold: 10-step mean", transform=axes[0].transAxes,
                 ha="right", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(PLOTS / "grpo_curves.png", dpi=160)


if __name__ == "__main__":
    PLOTS.mkdir(parents=True, exist_ok=True)
    R = load()
    summary(R)
    plot_stages(R)
    plot_tradeoff(R)
    log = ROOT / "logs" / "train_grpo.log"
    if log.exists() and (rows := parse_grpo_log(log)):
        plot_grpo(rows)
        json.dump(rows, open(RES / "grpo_training_curve.json", "w"))
        print(f"grpo log: {len(rows)} steps")
