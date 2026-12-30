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

| Model | IFEval prompt strict | IFEval inst strict | GSM8K flex | GSM8K strict | tinyMMLU | BFCL AST avg (lenient parse) | BFCL format valid % | AlpacaEval WR (local judge) | Avg chars |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Base | 17.2 | 30.7 | 73.5 | 27.4 | 39.0 | 20.9 | 0.0 | 2.7 | 4152 |
| Qwen3-1.7B (official, non-thinking) | 67.7 | 75.9 | 79.9 | 77.3 | 46.0 | 85.2 | 98.2 | 46.0 | 2593 |

BFCL per category (official): simple_python 91.8, multiple 90.5, parallel 80.0, parallel_multiple 78.5.
Base: 0 under strict parsing; 20.9 with the lenient parser (commit cb48f7e, see Phase 2 notes): it
sometimes writes a correct `{"name", "arguments"}` object after junk such as `工具调用:`, never inside
`<tool_call>` tags. 53% of base BFCL answers hit max tokens.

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

## Phase 2: SFT (2026-12-29, commit e84e50c)

- Base checkpoint: models/Qwen3-1.7B-Base. Output: checkpoints/sft (full weights, finalized with
  the official tokenizer/chat template, eos `<|im_end|>`).
- Data: data/processed/sft, 50,000 train / 500 valid SmolTalk (all subsets except longalign),
  seed 42, ≤2048 tokens, thinking-off chat template. Decontamination (13-gram, all 5 eval sets)
  removed 870 (smol-constraints×IFEval 852, apigen×BFCL 12, magpie×BFCL 3, others 3). 38.1M tokens,
  of which 14.2M are trained (last assistant turn only, mask_prompt).
- Hyperparameters **as actually run** (configs/sft.yaml via `mlx_lm_lora.train -c`): full fine-tune,
  AdamW (wd 0), batch 4, **gradient accumulation 1** (not the configured 16, see correction below),
  12,500 optimizer steps, lr warmup 25 steps → 2e-5, cosine to 2e-6 by step 781, then constant
  2e-6 for the remaining ~11.7k steps; batches drawn at random with replacement; max_seq_length
  2048, grad checkpointing, seed 42.
- **Correction (found 2026-12-30, during the DPO smoke run):** mlx_lm_lora only applies a YAML key
  when its CLI flag is None, and `--gradient-accumulation-steps` defaults to 1, so
  `gradient_accumulation_steps: 16` was silently ignored. Evidence: the logged lr changes every
  micro-batch (step 640 shows 3.54e-6, exactly the schedule value at step 640). Also, its
  SFT/DPO loops call `next(iterate_batches(...))` each step, re-shuffling every time, so batches are
  sampled with replacement (~37% of examples unseen in "1 epoch"). The SFT run is still a valid,
  reproducible run, just with different hyperparameters than intended; rerunning it would cost
  ~11 h (SFT + regenerating on-policy pairs), so it is kept and reported as run. From DPO on, all
  training goes through scripts/train.py, which fixes both issues (verified: lr now changes only
  every N micro-batches).
- Wall time 6 h 59 min (25,126 s; ~0.5 it/s, ~700 tok/s). Peak memory 23.1 GB (MLX).
- Loss: train 0.78 (step 160) → 0.64 (final); val 0.757 (1k) → 0.688 (final), noisy in between
  (0.69–0.78; only 100 validation sequences).
- Failed attempt kept: smoke run at batch 8 × accum 8 → Metal OOM (float32 logits over the 152k
  vocabulary); batch 4 × accum 16 fits.

| Model | IFEval prompt strict | IFEval inst strict | GSM8K flex | GSM8K strict | tinyMMLU | BFCL AST avg | BFCL format valid % | AlpacaEval WR (local judge) | Avg chars |
|---|---|---|---|---|---|---|---|---|---|
| SFT | 37.2 | 49.2 | 68.7 | 51.1 | 51.0 | 66.3 | 0.0 | 3.8 | 1394 |

BFCL per category (SFT, lenient): simple 87.0, multiple 82.5, parallel 51.0, parallel_multiple 44.5.

Notes / error analysis:
- **BFCL format mismatch.** SmolTalk's apigen data lists tools in the system prompt and answers
  `<tool_call>[{...}]</tool_call>`; our eval passes tools through Qwen's official `tools=` template,
  which instructs `<tool_call>\n{...}\n</tool_call>`. The SFT model blends both and writes
  `<tool_call>\n\n{...}]</tool_call>` (opening `[` missing), so strict parsing gives 0.0 on every
  item. The calls themselves are mostly right. Fix (commit cb48f7e): a lenient fallback that
  extracts complete JSON objects, applied to every model, with the strict format-valid rate
  reported next to it. Base/official were re-scored from cached generations (official unchanged).
- **GSM8K flexible dropped 73.5 → 68.7.** SFT answers are much shorter (182 tokens avg) and the
  model loses some of the base model's math. Strict format rose 27.4 → 51.1.
- **Repetition.** 14% of IFEval and 9% of AlpacaEval answers hit max tokens, mostly greedy
  repetition loops (e.g. a list repeating the same item). Hallucinated facts are common in
  AlpacaEval answers, which explains the low win rate vs GPT-4 Turbo references.
- tinyMMLU 39 → 51 (above the official 46) is within noise for 100 items (SE ≈ 5 points).

## Phase 3: DPO data (2026-12-30, commit 53c99d5)

Prompt pool: data/processed/dpo_pool.jsonl, 16,000 UltraFeedback (binarized, train_prefs) prompts,
seed 42. Filters: ties/identical removed 2,519; too long (prompt >512 or answer >1024 tokens)
1,208; contaminated (13-gram vs all eval sets) 9 (AlpacaEval 6, BFCL 3).

On-policy pairs (scripts/make_pairs_onpolicy.py):
- generate: checkpoints/sft writes 2 answers per prompt, temperature 0.8, max 1024 tokens, seeds
  1000+chunk / 2000+chunk. 16,000 × 2 answers in 98 min.
- judge: Qwen3-30B-A3B-Instruct-2507 (4-bit), next-token A/B log-probs, both orders. 16,000 pairs
  in 82.5 min (0.31 s/pair).
- build: 1,288 skipped (truncated or identical), 3,599 dropped (judge orders disagree), 11,113
  kept (75.5% agreement among judged). First 10,000 → train, next 200 → valid.
- The UltraFeedback dataset uses exactly the same 10,200 prompts with UltraFeedback's own
  chosen/rejected answers.
- Length: on-policy chosen 1,135 vs rejected 915 chars (chosen longer in 61.9%); UltraFeedback
  chosen 1,299 vs rejected 1,095 (56.7%). Both have a length bias, on-policy slightly more.

## Phase 3: DPO main comparison (2026-12-30, commit 7b05e9f, launched via scripts/train.py)

Shared settings (configs/dpo_*_b0.1.yaml, identical except data): base = checkpoints/sft, frozen
SFT reference; LoRA rank 64, scale 2.0, dropout 0, all linear layers of all 28 blocks (69.7M
trainable, 4.05%); sigmoid DPO loss, β 0.1; batch 4 pairs × grad-accum 8 = 32 pairs/step; 1 epoch
over 10,000 pairs = 2,500 micro-batches / 312 optimizer steps (no replacement); AdamW wd 0,
lr warmup 30 steps → 5e-6, cosine to 5e-7; max_seq_length 1600; grad checkpointing; seed 42.

| Run | Wall | Peak mem | Final val loss | Val acc* | Val margin | Val chosen / rejected reward |
|---|---|---|---|---|---|---|
| UltraFeedback β0.1 | 75.5 min | 33.8 GB | 0.578 | 0.875 | 0.78 | -0.37 / -1.15 |
| On-policy β0.1 | 66.3 min | 31.3 GB | 0.521 | 0.878 | 0.83 | -1.35 / -2.19 |

*mlx-lm-lora's "accuracy" compares batch-mean rewards (per batch of 4), not per pair.

| Model | IFEval prompt strict | IFEval inst strict | GSM8K flex | GSM8K strict | tinyMMLU | BFCL AST avg | BFCL fmt % | AlpacaEval WR (local judge) | Avg chars |
|---|---|---|---|---|---|---|---|---|---|
| SFT | 37.2 | 49.2 | 68.7 | 51.1 | 51.0 | 66.3 | 0.0 | 3.8 | 1394 |
| DPO UltraFeedback β0.1 | 37.3 | 49.4 | 69.4 | 43.4 | 53.0 | 62.3 | 0.0 | 7.6 | 1665 |
| DPO on-policy β0.1 | 33.8 | 45.9 | 71.0 | 50.0 | 55.0 | 26.6 | 0.0 | 12.9 | 2064 |

Observations:
- On-policy pairs win on the metric DPO targets (AlpacaEval 12.9 vs 7.6) and on GSM8K, at equal
  data size and identical settings. Part of the gain is length: answers grew 48% (1394 → 2064
  chars) vs 19% for UltraFeedback; the judge prompt has no length control.
- **Alignment tax on BFCL (on-policy):** 66.3 → 26.6. The model now explains instead of calling:
  "Here's how you can call the `calculate_triangle_area` function…" followed by an echoed
  `<tools>` schema; 508/1000 answers have no parseable call. The DPO prompts contain no tool use,
  and the judge preferred long explanatory prose, which generalised to tool prompts.
- **Repetition got worse (on-policy):** 25% of IFEval answers hit the 1280-token limit (SFT 14%),
  mostly loops (a poem repeating its last stanza, a Kannada sentence repeated). IFEval prompt
  strict fell 37.2 → 33.8; loose scores are flat (52.4 both), so part of the loss is format.
- Both chosen and rejected log-probs fall during training (rewards negative), the usual DPO
  pattern; on-policy moves them much more (its pairs are closer to the policy).
- Decision: β sweep on the **on-policy** data (better on the preference metric).

## Phase 3: DPO β sweep on on-policy data (2026-12-30, configs/dpo_onpolicy_b{0.05,0.3}.yaml)

Identical to the on-policy β0.1 run except β.

| β | Wall | Peak mem | Final val loss | Val margin | Val chosen / rejected reward |
|---|---|---|---|---|---|
| 0.05 | 65.9 min | 31.3 GB | 0.524 | 0.74 | -1.39 / -2.13 |
| 0.1 | 66.3 min | 31.3 GB | 0.521 | 0.83 | -1.35 / -2.19 |
| 0.3 | 63.7 min | 33.0 GB | 0.530 | 0.83 | -0.08 / -0.90 |

| Model | IFEval prompt strict | IFEval inst strict | GSM8K flex | GSM8K strict | tinyMMLU | BFCL AST avg | AlpacaEval WR (local judge) | Avg chars | IFEval hit max % |
|---|---|---|---|---|---|---|---|---|---|
| SFT | 37.2 | 49.2 | 68.7 | 51.1 | 51.0 | 66.3 | 3.8 | 1394 | 14.2 |
| on-policy β0.05 | 33.6 | 46.3 | 69.8 | 51.7 | 56.0 | 22.1 | **15.7** | 1877 | 15.7 |
| on-policy β0.1 | 33.8 | 45.9 | 71.0 | 50.0 | 55.0 | 26.6 | 12.9 | 2064 | 25.3 |
| on-policy β0.3 | 37.3 | 49.8 | 71.5 | 48.4 | 51.0 | 58.2 | 7.4 | 1598 | 13.5 |

(Rewards are β-scaled, so their magnitudes are not comparable across β.)

Observations:
- Clear trade-off: lower β = further from the SFT reference = larger preference gain (AlpacaEval
  7.4 → 12.9 → 15.7) and larger alignment tax (BFCL 58 → 27 → 22; IFEval 37 → 34).
- Not just length: β0.05 writes shorter answers than β0.1 (1877 vs 2064 chars) and wins more.
- β0.3 is the balanced point: SFT-level IFEval, BFCL −8, GSM8K +2.8, AlpacaEval roughly doubled.
- **Decision:** GRPO starts from **on-policy β0.05**, the best DPO model on DPO's target metric
  (AlpacaEval). The BFCL regression is carried forward and reported; β0.3 is the documented
  balanced alternative.
