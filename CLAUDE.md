# Project: Post-Training Pipeline — Qwen3-1.7B-Base to Chat Model (Tülu 3 recipe, on a Mac)

## Goal
Turn the raw base model Qwen3-1.7B-Base into a chat model in three stages, as in AI2's open
Tülu 3 recipe, and measure what every stage adds and costs:

1. **SFT** on 50k SmolTalk examples
2. **DPO** on preference pairs. Main run: on-policy pairs (the SFT model writes two answers,
   an LLM judge picks the better one). Ablations: on-policy vs off-the-shelf UltraFeedback
   pairs at equal data size, and a DPO β sweep.
3. **GRPO** with verifiable rewards: math answers (GSM8K train) and IFEval-style format constraints.

Every stage is scored on one fixed suite: IFEval, GSM8K, tinyMMLU, AlpacaEval 2 and BFCL. The
official Qwen3-1.7B (instruct) is scored too, as the ceiling.

This project backs a line on my resume, and I want to understand every part well enough to
explain it in an interview. Results must be real, reproducible and honestly reported. If a
result comes out different from what I expected, we report what we got.

## Hard constraints
- Machine: Apple M5 Max (40-core GPU, Metal), RAM: 64 GB. No CUDA.
- **No sudo.** Everything goes in a project-local virtual env made with
  `uv`. Never suggest sudo, admin-level Homebrew installs or global installs.
- **Zero budget.** No paid GPUs or paid APIs. The LLM judge runs locally too. If something
  truly can't run on the Mac (most likely GRPO if it's too slow), the fallback is free Kaggle
  GPU hours with TRL. Ask me before switching.
- Tools (versions change: check `--help`, the docs or the installed source for exact
  flags and data formats instead of guessing):
  - `mlx-lm`: model download/conversion, generation, `mlx_lm.server` (OpenAI-compatible), fusing
  - `mlx-lm-lora`: SFT, DPO and GRPO training on MLX (`mlx_lm_lora.train`)
  - `lm-evaluation-harness`: IFEval, GSM8K, tinyMMLU (can use the Hugging Face backend on
    PyTorch MPS, or the local server)
  - `alpaca_eval`: AlpacaEval 2 with a **local judge model** served by `mlx_lm.server`
  - BFCL's eval code (may need a small adapter for the local OpenAI-compatible server)
  - TRL: only for the Kaggle fallback

## How I want to work: teaching mode (important)
- I'm learning this hands-on. Before each new step, explain in a few sentences what we're
  doing and why, then do it.
- When a new concept comes up (chat templates, loss masking, LoRA vs full fine-tuning, the
  DPO loss, β, the GRPO advantage, clipping, KL, reward hacking), explain it simply with a
  **small worked numerical example**, step by step.
- For the core algorithms, I write a small version myself before we use the library:
  masked cross-entropy, the DPO loss, GRPO advantages plus the clipped objective, and the
  reward functions. Give me the function signature, a toy input and the expected output,
  let me try, then review my code. Afterwards, check that the library computes the same
  number on the same toy input.
- One phase at a time. Don't scaffold the whole project at once.
- Before anything that runs longer than ~15 minutes (training, generation, judging, full
  evals), give me a time estimate and ask. Always do a tiny smoke run first (e.g. 20 steps,
  or `--limit 20` on evals).
- At the end of each phase:
  - add a short section to `LEARNING.md` in my own words (draft it, I'll edit it)
  - give me 5 interview-style questions on that phase, and check my answers
- Small, readable scripts. Comment the non-obvious parts.

## Phases
0. **Setup:** uv env, install the tools, download Qwen3-1.7B-Base and Qwen3-1.7B. Show me how
   the base model fails at chat, and pick the local judge model by measuring speed vs RAM.
1. **Evaluation harness first:** one script, `scripts/run_evals.py --model <path> --name <stage>`,
   that runs the whole suite and writes `results/<stage>.json`. Score the base model and the
   official instruct model.
2. **SFT:** prepare 50k SmolTalk examples with Qwen3's chat template (thinking disabled),
   decontaminate them against the eval sets, train, fuse, evaluate.
3. **DPO:**
   - Build off-the-shelf pairs from UltraFeedback (binarized).
   - Build on-policy pairs: the SFT model writes 2 answers per prompt (temperature ~0.8),
     and the local judge compares them twice with the order swapped. Keep a pair only if
     both verdicts agree.
   - Use the same prompts and the same number of pairs for both datasets.
   - Train both with identical settings, then sweep β (e.g. 0.05 / 0.1 / 0.3) on the better data.
   - Evaluate.
4. **GRPO:** reward functions with unit tests (GSM8K answer extraction; constraint checkers
   such as word counts, bullet counts, forbidden characters, JSON format), including test
   cases that try to game them. Training data: GSM8K train plus IFEval-style constraint
   prompts (e.g. AI2's RLVR-IFeval), decontaminated against the IFEval test set. Train on
   top of the best DPO model. Monitor reward, response length and KL. Evaluate.
5. **Wrap-up:**
   - results table (Base → SFT → DPO → GRPO vs official), plots and error analysis
   - README write-up
   - publish the models on Hugging Face
   - list which resume numbers need updating to match the real results

## Rules for credible results
- Never train on test data. Decontaminate every training set against every eval set
  (13-gram overlap) and record how many examples were removed.
- Identical eval settings for every model: same prompts, chat template (thinking off),
  temperature 0, max tokens, judge model and judge prompt.
- The official Qwen3-1.7B is evaluated in non-thinking mode too, so the comparison is fair.
- AlpacaEval uses a local judge, not the official GPT-4 Turbo annotator. Label it clearly
  in all results ("AlpacaEval 2 prompts, local judge: <model>"). Compare the stages with
  each other, not with public leaderboard numbers.
- Fix and record random seeds. Same hyperparameters across compared runs except the one
  being ablated.
- Log every run in `experiments.md`: date, git commit, stage, base checkpoint, data and its
  size, hyperparameters, wall time, peak memory, all eval scores. Keep failed runs too.
- Commit code (not weights or data) after each working step.

## Layout
```
configs/          training YAMLs (sft.yaml, dpo_*.yaml, grpo.yaml)
data/             raw/ and processed/ (gitignored)
scripts/          prepare_sft.py, decontaminate.py, make_pairs_ultrafeedback.py,
                  make_pairs_onpolicy.py, judge.py, rewards.py, run_evals.py, ...
exercises/        my from-scratch implementations (masked CE, DPO loss, GRPO step)
tests/            unit tests (especially for rewards.py)
checkpoints/      adapters and fused models (gitignored)
results/          one JSON per evaluated model
experiments.md    run log
LEARNING.md       my notes, one section per phase
```
