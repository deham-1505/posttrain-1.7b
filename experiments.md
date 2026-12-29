# Experiment log

Every run: date, git commit, stage, base checkpoint, data and size, hyperparameters, wall time,
peak memory, eval scores. Failed runs are kept.

Machine: Apple M5 Max (40-core GPU), 64 GB RAM. Framework: MLX (mlx-lm 0.32.2, mlx-lm-lora 5.10.2).

## Phase 0: judge selection (2026-12-29)

Benchmark: `scripts/bench_judge.py` (one clearly better vs clearly worse answer, both orders, greedy).

| Judge (4-bit MLX) | Prefill tok/s | Gen tok/s | Peak mem | Correct (both orders) | Logprob verdict, ~1.4k-token prompt |
|---|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 (MoE, ~3B active) | 3805 | 176 | 17.7 GB | 4/4 | 0.28 s/call |
| Gemma-3-27B-it QAT (dense) | 897 | 43 | 16.7 GB | 4/4 | 1.41 s/call |

Decision:
- **AlpacaEval judge: Gemma-3-27B-it (QAT 4-bit)**. It's from a different model family than the judged
  Qwen models, so it avoids self-preference toward Qwen-style answers (especially the official
  Qwen3-1.7B, which was distilled from larger Qwen3 models). Cost: ~40 min per evaluated model.
- **DPO pair labelling judge: Qwen3-30B-A3B-Instruct-2507**: ~5x faster (≈2 h vs ≈11 h for ~28k
  calls). Both candidates in a pair come from our own SFT model, so family preference cannot favour
  either side.
- Verdicts are read from next-token probabilities of "A"/"B" (one forward pass), each comparison
  in both orders; P(x better) = mean of the two orders. Identical answers → strong first-position
  bias (0.999) that averaging cancels exactly (0.5).

## Phase 1: reference evaluations (2026-12-29, commit 1d112e5 + eval fixes)

Settings for every model (`scripts/run_evals.py`): Qwen3 official chat template, thinking off,
greedy (temperature 0), batch 64, stop on `<|im_end|>`/`<|endoftext|>`. Max new tokens: IFEval 1280,
GSM8K 512, AlpacaEval 1536, BFCL 512. GSM8K zero-shot with a "put your final answer after ####"
instruction; flexible = last number in the answer (primary), strict = `#### N` or `\boxed{N}`.
tinyMMLU: zero-shot, highest-log-prob answer letter over 100 items. BFCL: non-live AST categories
simple_python / multiple / parallel / parallel_multiple (1000 items), tools given via the chat
template's `tools=` field, AST-checked with bfcl-eval 2026.3.23.
**AlpacaEval 2 prompts, local judge: Gemma-3-27B-it QAT 4-bit**, pairwise vs the GPT-4 Turbo
reference outputs, both orders averaged, no length control.

| Model | IFEval prompt strict | IFEval inst strict | GSM8K flex | GSM8K strict | tinyMMLU | BFCL AST avg | AlpacaEval WR (local judge) | Avg chars |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Base | 17.2 | 30.7 | 73.5 | 27.4 | 39.0 | 0.0 | 2.7 | 4152 |
| Qwen3-1.7B (official, non-thinking) | 67.7 | 75.9 | 79.9 | 77.3 | 46.0 | 85.2 | 46.0 | 2593 |

BFCL per category (official): simple_python 91.8, multiple 90.5, parallel 80.0, parallel_multiple 78.5.
Base: 0 in every category (no tool-call format; 53% of BFCL answers hit max tokens).

Observations:
- The base model already solves most GSM8K problems (73.5 flexible): the math ability comes from
  pre-training. What it lacks is the format: only 27% end with a clean `####` answer, and 66% of its
  AlpacaEval answers run to the token limit (it never emits an end-of-turn token).
- Judge order agreement: 97% on the base (its answers are clearly worse), 82% on the official model
  (closer calls). The judge's decisive cases dominate the base score.
- Wall time: base AlpacaEval judging 66 min (long runaway answers make long judge prompts); official
  46 min. Generation for the full suite ≈ 15–20 min per model.
- Failed run kept for the record: the first base/official eval attempt crashed with a Metal OOM
  because an SFT smoke run was started on the GPU at the same time. Cached generations survived;
  rule since then: one GPU job at a time.
