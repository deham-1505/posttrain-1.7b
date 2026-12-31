# Post-training Qwen3-1.7B-Base into a chat model, on a laptop

I took the raw pre-trained **Qwen3-1.7B-Base** and ran the three post-training stages of AI2's
open [Tülu 3](https://arxiv.org/abs/2411.15124) recipe on it:

1. **SFT** (supervised fine-tuning) on 50k SmolTalk conversations;
2. **DPO** (direct preference optimization) on 10k preference pairs that the model generated itself
   and a local LLM judge labelled;
3. **GRPO** (group relative policy optimization), an RL step with *verifiable* rewards: correct
   GSM8K answers and IFEval-style format constraints checked by code.

Everything ran on one Apple M5 Max (64 GB) with [MLX](https://github.com/ml-explore/mlx), with no
paid GPUs or APIs, including the LLM judges. After every stage the model was scored on the same
five benchmarks, next to the official Qwen3-1.7B (the instruct model Qwen built from the same base)
as a ceiling. The goal was to measure what each stage adds **and what it costs**, and to report it
honestly, including the results I didn't expect.

## Results

![Benchmarks after each stage](results/plots/stages.png)

| Model | IFEval prompt strict | GSM8K flexible / strict | tinyMMLU | BFCL AST | AlpacaEval WR* | Avg answer chars |
|---|---|---|---|---|---|---|
| Qwen3-1.7B-Base | 17.2 | 73.5 / 27.4 | 39 | 22.0 | 2.7 | 4,152 |
| + SFT | 37.2 | 68.7 / 51.1 | 51 | **69.2** | 3.8 | 1,394 |
| + DPO (on-policy pairs, β 0.05) | 33.6 | 69.8 / 51.7 | 56 | 46.9 | **15.7** | 1,877 |
| + GRPO (final) | **44.7** | **73.2 / 73.5** | 54 | 19.1 | 14.8 | 1,667 |
| Qwen3-1.7B official, thinking off | 67.7 | 79.9 / 77.3 | 46 | 85.2 | 46.0 | 2,593 |

\* *AlpacaEval 2 prompts, local judge: Gemma-3-27B-it QAT 4-bit*, pairwise against the GPT-4 Turbo
reference answers, both orders averaged, no length control. These numbers are comparable between
the rows of this table, **not** with the public AlpacaEval leaderboard. Full table with every run:
[results/summary.md](results/summary.md).

**In one paragraph:** the pipeline turns a model that can't hold a conversation into a usable
assistant. IFEval goes from 17 to 45, which closes 54% of the gap to the official model.
AlpacaEval win rate goes from 2.7 to 14.8, and GSM8K answers with a clean final-answer format go
from 27% to 74%. It stays well below the official Qwen3-1.7B, whose post-training used far more
data, larger teacher models and many more stages. It also comes with a real cost: function
calling first rises to 69 after SFT and then falls to 19 after DPO and GRPO. Most of this
README is about where these gains and losses come from.

## What each stage did

| Stage | Data | Method | Wall time / peak memory |
|---|---|---|---|
| SFT | 50,000 SmolTalk conversations (870 removed by decontamination) | full fine-tune, loss on the assistant turn only, thinking-off chat template | 7.0 h / 23 GB |
| DPO pairs | 16,000 UltraFeedback prompts → SFT model writes 2 answers each → Qwen3-30B-A3B judges both orders → 11,113 pairs where both orders agree | on-policy preference data | 3.0 h |
| DPO | 10,000 pairs | LoRA rank 64 on all layers, sigmoid loss, β 0.05, 1 epoch | 66 min / 31 GB |
| GRPO | 2,950 GSM8K-train + 2,950 RLVR-IFeval prompts | LoRA rank 64, 8 prompts × 8 samples per step, 200 steps, KL 0.04, binary rewards | 2.75 h / 35 GB |
| Eval | 5 benchmarks × 8 models | greedy decoding, same template and limits for every model | ~1 h per model |

About 25 hours of compute on the laptop in total. Every training set was decontaminated against
every eval set with 13-gram overlap, and the number of removed examples is logged. All runs,
including failed ones, are in [experiments.md](experiments.md) with commit, data, hyperparameters,
wall time, memory and scores.

## Findings

### 1. SFT teaches the format, not the knowledge

The base model already solves 73.5% of GSM8K. Only 27% of its answers end in a clean `#### N`,
though, and two thirds of its AlpacaEval answers run to the token limit because it never emits
an end-of-turn token. SFT fixed the format: GSM8K strict 27 → 51, answers 3× shorter, BFCL 22 → 69.
It didn't add math ability: GSM8K flexible even dropped 73.5 → 68.7. What pre-training put in the
weights, post-training mostly makes reachable.

### 2. On-policy preference pairs beat off-the-shelf pairs

Same 10,000 prompts, same settings (β 0.1), only the answers differ:

| DPO data | AlpacaEval WR* | BFCL | IFEval | Avg chars |
|---|---|---|---|---|
| none (SFT) | 3.8 | 69.2 | 37.2 | 1,394 |
| UltraFeedback (answers from GPT-4, Llama, …, rated by GPT-4) | 7.6 | 70.2 | 37.3 | 1,665 |
| **On-policy** (my SFT model's own answers, rated by a local judge) | **12.9** | 49.1 | 33.8 | 2,064 |

On-policy pairs contrast two answers the model itself would give, so the gradient targets
mistakes this model actually makes. Part of the gain is length: the judge has no length control,
on-policy chosen answers are longer than rejected ones in 62% of pairs, and answers grew 48%.
Length doesn't explain all of it, though (see β below).

### 3. β is a dial between preference gain and alignment tax

![AlpacaEval vs BFCL](results/plots/dpo_tradeoff.png)

| On-policy DPO | AlpacaEval WR* | BFCL | IFEval | Avg chars |
|---|---|---|---|---|
| β 0.3 | 7.4 | 70.0 | 37.3 | 1,598 |
| β 0.1 | 12.9 | 49.1 | 33.8 | 2,064 |
| β 0.05 | **15.7** | 46.9 | 33.6 | 1,877 |

β sets how strongly DPO keeps the model close to the SFT reference. Lower β gives more
preference gain and more damage to skills the pairs don't cover. β 0.05 wins AlpacaEval with
*shorter* answers than β 0.1, so it's not only length. β 0.3 is the balanced point: it doubles
AlpacaEval at no cost to BFCL or IFEval. I continued from β 0.05 because it is best on what DPO
is meant to improve, and I report the tool-calling cost it carries.

### 4. GRPO improves exactly what its rewards check

![GRPO training curves](results/plots/grpo_curves.png)

Reward rose from 0.31 to ~0.68 in 40 steps and then plateaued. Completion length stayed around
200 tokens (no runaway-length failure), and KL to the starting model stayed bounded at ~0.4.
On the benchmarks:

- **IFEval 33.6 → 44.7.** The gains are concentrated in the constraint types the reward checked:
  quotation 22 → 78, JSON 24 → 71, lowercase 21 → 59, all-caps 0 → 24. Repetition loops also
  dropped (answers hitting the token limit 15.7% → 9.6%).
- **GSM8K strict 51.7 → 73.5, but flexible only 69.8 → 73.2.** The reward pays only when the answer
  marks exactly one final number, so most of the jump is format. Actual problem solving improved
  by about 3 points.

![IFEval per instruction type](results/plots/ifeval_types.png)

### 5. Reward hacking, even with simple checkers

A format checker verifies the constraint, not the task. Asked *"can you ask a question about this
sentence? … all lowercase letters"*, the GRPO model answered `"two young boys with toy guns and
horns"`: lowercase, in quotes, reward 1, and no question. Very short IFEval answers (under 15
words) went from 14 to 53. The behaviour also leaks into prompts with no constraint: 15 of 805
AlpacaEval answers are wrapped entirely in quotes, against 2 before GRPO. A production version
would pair format rewards with a task-completion check (a judge, or tests).

### 6. The tool-calling alignment tax, and what it really is

BFCL went 69 (SFT) → 47 (DPO) → 19 (GRPO). None of the DPO or GRPO data contains tool use. After
DPO the model often *explains* how to call a function ("Here's how you can call…") instead of
calling it. After GRPO it writes the call twice and adds stray brackets (`}}]}}`).

To check whether the knowledge was lost or only the format, I removed exact-duplicate calls and
re-checked. This is a diagnostic only, not a reported score. The right function with the right
arguments is present in 75% (SFT), 75% (DPO) and 71% (GRPO) of answers, against 87% for the
official model. **The knowledge survives; the output discipline erodes** when nothing in the
training mix rewards it. The fix is the Tülu 3 one: keep tool-use prompts in the DPO and RL mixes,
since tool calls are verifiable too.

### 7. Most of the bugs were in the plumbing

Finding these changed the results as much as any hyperparameter:

- **The trainer ignored YAML settings.** mlx-lm-lora copies a YAML key only if the matching
  CLI flag's default is `None`. `gradient_accumulation_steps` defaults to 1, so my configured 16
  was ignored. I noticed because the logged learning rate changed every micro-batch. The same
  loop also samples batches *with replacement*, so about 37% of the examples are never seen in
  "one epoch". SFT had already run that way, and it is reported as run. From DPO on,
  [scripts/train.py](scripts/train.py) patches both issues; this was verified on the learning-rate
  schedule and by replaying the config merge.
- **BFCL scoring.** The SFT model mixed two tool-call formats, so a strict parser gave it 0.0.
  I switched to a lenient parser for every model and report the strict format rate separately.
  A second bug showed up later: any non-call JSON in the answer failed the whole item. I fixed it,
  re-scored all models, and kept both versions in the log, because the change was made after
  seeing results. The ordering of the models didn't change.
- **IFEval scores were not exactly reproducible:** two prompts ask about a non-letter
  character, and the checker then picks a random letter. Scoring is now seeded.

## How it was evaluated

- **Identical settings for all 8 models:** the official Qwen3 chat template with thinking off,
  greedy decoding, identical prompts and token limits ([scripts/run_evals.py](scripts/run_evals.py)).
- **IFEval** (541 prompts, lm-evaluation-harness's checker); **GSM8K** test (1,319, zero-shot;
  flexible = last number, strict = a marked `#### N` / `\boxed{N}`); **tinyMMLU** (100 items,
  answer-letter log-probs); **BFCL** non-live AST (1,000 items in 4 categories, BFCL's own AST
  checker); **AlpacaEval 2** (805 prompts, local judge, see below).
- **Judges.** Picked in Phase 0 by measuring speed, memory and agreement.
  - Gemma-3-27B judges AlpacaEval. It's a different model family from the judged Qwen models,
    so it can't favour Qwen-style answers.
  - Qwen3-30B-A3B, about 5× faster, labels the DPO pairs. Both answers in a pair come from the
    same model, so family bias can't favour either side.
  - Each verdict is read from the next-token probability of "A" vs "B" and averaged over both
    answer orders, which cancels position bias.

### Limitations

- **AlpacaEval uses a 4-bit local judge without length control.** It agrees with itself across
  answer orders 82–97% of the time, but it is not the official GPT-4 Turbo annotator.
- **One seed per configuration.** tinyMMLU has 100 items, so differences under ~5 points are noise;
  IFEval per-type rows have 10–66 items each.
- **SFT ran with unintended hyperparameters** (effective batch 4 instead of 64, see finding 7). A
  re-run would take about 11 hours including regenerating the DPO pairs.
- **SFT is a full fine-tune; DPO and GRPO are LoRA** (rank 64, 4% of parameters), as memory and
  time allowed. GRPO saw 1,600 prompts (27% of one epoch).
- **BFCL uses a lenient JSON parser.** No trained model uses the exact `<tool_call>` format
  (strict format-valid rate 0%; official model 98%).

## Models

On Hugging Face (bf16, loads with `transformers` or `mlx-lm`, thinking off):

- [Deham15/Qwen3-1.7B-Base-SFT-SmolTalk](https://huggingface.co/Deham15/Qwen3-1.7B-Base-SFT-SmolTalk): after SFT
- [Deham15/Qwen3-1.7B-Base-SFT-DPO-OnPolicy](https://huggingface.co/Deham15/Qwen3-1.7B-Base-SFT-DPO-OnPolicy): after DPO
- [Deham15/Qwen3-1.7B-Base-SFT-DPO-GRPO](https://huggingface.co/Deham15/Qwen3-1.7B-Base-SFT-DPO-GRPO): final

## Reproduce

Needs macOS on Apple silicon with ≥ 48 GB of unified memory, and [uv](https://docs.astral.sh/uv/).
No sudo.

```bash
uv sync                                    # Python 3.12 env: mlx-lm, mlx-lm-lora, lm-eval, alpaca-eval
uv venv -p 3.12 .venv-bfcl && VIRTUAL_ENV=$PWD/.venv-bfcl uv pip install bfcl-eval==2026.3.23   # BFCL checker, separate env

# models and judges
uv run hf download Qwen/Qwen3-1.7B-Base --local-dir models/Qwen3-1.7B-Base
uv run hf download Qwen/Qwen3-1.7B      --local-dir models/Qwen3-1.7B
uv run hf download mlx-community/gemma-3-27b-it-qat-4bit
uv run hf download mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit

# data (eval sets + training sets) into data/raw/
D=data/raw
uv run hf download google/IFEval --repo-type dataset --local-dir $D/ifeval
uv run hf download openai/gsm8k --repo-type dataset --include "main/*" --local-dir $D/gsm8k
uv run hf download tinyBenchmarks/tinyMMLU --repo-type dataset --include "all/*" --local-dir $D/tinymmlu
uv run hf download tatsu-lab/alpaca_eval --repo-type dataset --include alpaca_eval.json alpaca_eval_gpt4_baseline.json --local-dir $D/alpaca_eval
uv run hf download allenai/RLVR-IFeval --repo-type dataset --include "data/*" --local-dir $D/rlvr_ifeval
uv run hf download HuggingFaceH4/ultrafeedback_binarized --repo-type dataset --include "data/train_prefs*" --local-dir $D/ultrafeedback
uv run hf download HuggingFaceTB/smoltalk --repo-type dataset --include "data/all/train-*" --local-dir $D/smoltalk

# Phase 1: reference scores
uv run python scripts/run_evals.py --model models/Qwen3-1.7B-Base --name base
uv run python scripts/run_evals.py --model models/Qwen3-1.7B --name official

# Phase 2: SFT (exactly as run, i.e. with the upstream trainer and its ignored accumulation setting)
uv run python scripts/prepare_sft.py
uv run mlx_lm_lora.train -c configs/sft.yaml
uv run python scripts/finalize_model.py checkpoints/sft
uv run python scripts/run_evals.py --model checkpoints/sft --name sft

# Phase 3: DPO data, then the 4 DPO runs (train + finalize + eval each)
uv run python scripts/make_pairs_ultrafeedback.py
uv run python scripts/make_pairs_onpolicy.py --stage generate   # SFT model writes 2 answers per prompt
uv run python scripts/make_pairs_onpolicy.py --stage judge      # local judge, both orders
uv run python scripts/make_pairs_onpolicy.py --stage build --n-pairs 10000
zsh scripts/queue_dpo.sh ultrafeedback_b0.1 onpolicy_b0.1 onpolicy_b0.05 onpolicy_b0.3

# Phase 4: GRPO
uv run pytest tests                                 # reward-function unit tests
uv run python scripts/prepare_grpo.py
zsh scripts/queue_grpo.sh

# Phase 5: tables, plots, Hugging Face folders
uv run python scripts/make_report.py
uv run python scripts/export_hf.py
```

Seeds are fixed (42 for training and data sampling; fixed per-chunk seeds for on-policy generation).

## Repository layout

```
configs/      training YAMLs exactly as run (sft, 4 × dpo, grpo)
scripts/      data prep, decontamination, judge, pair building, rewards, training wrapper,
              evaluation, report and export
tests/        unit tests for the GRPO reward functions, including attempts to game them
exercises/    write-it-yourself exercises (signature, toy input, expected output) for masked
              cross-entropy, the DPO loss and a GRPO step, plus a checker
results/      one JSON per evaluated model, summary.md, plots/
experiments.md   every run, including failed ones and scorer revisions
LEARNING.md      notes per phase
```
