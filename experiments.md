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
