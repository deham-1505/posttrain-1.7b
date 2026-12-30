# What I learned, phase by phase

*(Drafted by Claude from our sessions; edit into your own words.)*

## Phase 0: Setup, chat templates, and why a base model can't chat

**Base vs instruct.** Qwen3-1.7B-Base and Qwen3-1.7B have *identical* architectures (28 layers,
hidden size 2048, 16 attention heads with 8 KV heads, vocab 151,936, ≈1.72B parameters). The
config files differ in only two fields: the stop token (`<|endoftext|>` vs `<|im_end|>`) and the
max context. Post-training changes the *values* of the weights, never the structure.

**What a language model does.** It predicts one next token from the whole sequence so far. A
loop around it appends the token and repeats. "Stopping" is the loop noticing a stop token.

**Chat templates.** A chat model never sees "messages". It sees one string:
```
<|im_start|>user
What is 17 * 23?<|im_end|>
<|im_start|>assistant
<think>

</think>

17 * 23 = 391.<|im_end|>
```
Our code writes everything up to and including the empty think block; the model writes the
answer and must itself emit `<|im_end|>`. Special tokens are single token ids (`<|im_end|>` =
151645).

**Thinking mode off.** Qwen3's template switches thinking off by pre-filling an *empty*
`<think></think>` block, so the model "has already thought". We keep it off everywhere:
our SFT data has no reasoning traces, every model must see the identical prompt, and thinking
can cost thousands of tokens per answer.

**The base model in chat format.** Given the chat template, Qwen3-1.7B-Base produced 300 copies
of one junk token ("umably", "תשובת") and never stopped. Why: (1) the special-token layout,
especially the empty think block, is unfamiliar, so its next-token guess is junk; (2) greedy
decoding locks into repetition, because each repeat makes the next repeat more likely; (3) its
only stop token is `<|endoftext|>`, so `<|im_end|>` means nothing to it. In plain document
formats (`Question: ... Answer:`, few-shot), the same model answered 17×23 = 391 and stopped.
**The knowledge is there; the chat interface and the stopping behaviour are missing.** That's
what SFT teaches.

**Dense vs Mixture-of-Experts.** Qwen3-30B-A3B has 128 small MLP "experts" per layer, and a
router picks 8 per token, so ≈3.3B of its 30.5B parameters are used per token. Generating each
token means reading the active weights from memory, so the MoE writes about 4× faster than the
dense Gemma-3-27B (176 vs 43 tok/s here), although all 30B parameters must fit in RAM.

**Choosing the judge.** Both candidates picked the clearly better answer in both orders (4/4).
For *identical* answers the judge put 99.9% on whichever came first: that's position bias, and it's
why every comparison is run in both orders and averaged. Decision: the neutral-family Gemma-3-27B
judges AlpacaEval (where a Qwen judge might favour Qwen-style answers); the 5× faster Qwen MoE
labels DPO pairs (both answers come from our own model, so family preference can't favour either).

## Phase 1: Evaluation harness first

**Why evaluate before training.** If I can't measure a stage, I can't claim it helped. So the first
thing built was one script (`scripts/run_evals.py`) that scores any model on the same five
benchmarks with identical settings: same chat template (thinking off), greedy decoding, same token
limits, same judge. Base and official instruct models were scored first, so every later stage sits
between a floor and a ceiling.

**What each benchmark measures.**
- *IFEval*: can the model follow verifiable format instructions ("use exactly 3 bullets", "no
  commas")? Checked by code, no judge. Prompt-strict = every instruction in the prompt satisfied.
- *GSM8K*: grade-school math word problems. "Flexible" takes the last number; "strict" needs the
  answer in the requested `####` format. The gap between them measures format-following.
- *tinyMMLU*: 100-question subset of MMLU (knowledge). Scored by which answer letter gets the
  highest probability, so it measures knowledge, not chat ability. It barely moves in post-training.
- *AlpacaEval 2 prompts*: open-ended helpfulness. A judge model compares our answer to a GPT-4 Turbo
  reference. We use a **local** judge (Gemma-3-27B), so numbers are only comparable between our
  own stages, never with the public leaderboard.
- *BFCL*: function calling. The model sees tool schemas and must emit a correct call; checked by
  parsing the call (AST), not by a judge.

**Base vs official, the headline lesson.** The base model scored 73.5 on GSM8K but only 2.7% on
AlpacaEval and 0 on BFCL. It *knows* math; it doesn't know how to *behave*: it never stops (66% of
answers hit the token limit), ignores the requested format, and has no tool-call format. Post-training
mostly teaches format, turn-taking and stopping, plus preferences. Knowledge (tinyMMLU 39 → 46)
moves much less.

**Judge biases I had to handle.** Position bias: for two identical answers, the judge prefers
whichever comes first (P = 0.999). Fix: judge every pair in both orders and average, which turns
the identical case into exactly 0.5. Length bias exists too; I report average answer length next to
every win rate instead of hiding it.

## Phase 2: Supervised fine-tuning (SFT)

**What SFT does.** Show the model 50k example conversations and train it with plain next-token
cross-entropy, but only on the assistant's tokens (loss masking). The prompt tokens are context;
the model isn't graded on predicting the user's words. This teaches the *format*: the chat
template, answering the question that was asked, and, crucially, emitting `<|im_end|>` to stop.

**Full fine-tune, not LoRA.** At 1.7B parameters, full fine-tuning fits in 64 GB (peak 23 GB with
gradient checkpointing and batch 4). The memory hog was the logits: 4 × 2048 tokens × 152k vocab
in float32 is ~5 GB alone, which is why batch 8 ran out of memory. Gradient accumulation (16
micro-batches per optimizer step) gives an effective batch of 64 without the memory.

**Decontamination.** Every training example was checked for 13-word overlaps with every eval set;
870 were removed, 852 of them from SmolTalk's constraint-following subset, which is built from
IFEval-style templates. That's honest but costs us IFEval points.

**What it bought (and cost).** Base → SFT: IFEval 17 → 37, BFCL calls 0 → 66, the model now stops
and follows the format. But GSM8K went *down* (73.5 → 68.7): the SFT answers are shorter, and
imitating SmolTalk's style cost some of the base model's math reasoning. AlpacaEval barely moved
(2.7 → 3.8): the answers are fluent but hallucinate, and greedy decoding sometimes loops.

**Lesson about evaluation.** BFCL first came out as 0.0 for the SFT model. The calls were right,
but the model mixed two tool-call formats (SmolTalk's training format and Qwen's template), so the
brackets didn't match. A score of zero was a *format* failure, not a capability failure. I fixed the
parser for every model and report the strict format rate separately, so the issue stays visible.

## Phase 3: Direct Preference Optimization (DPO)

**The idea.** SFT teaches "imitate these answers". DPO teaches "prefer this answer over that one".
For each prompt we have a chosen and a rejected answer. The loss pushes the model's log-probability
of the chosen answer up *relative to a frozen copy of the SFT model* (the reference), and the
rejected one down: loss = −log σ(β · [(log π(chosen) − log π_ref(chosen)) − (log π(rejected) −
log π_ref(rejected))]). β controls how far the model may drift from the reference: small β, more
drift.

**Where the pairs came from.** Two datasets on the *same* 10,000 prompts. UltraFeedback: answers
written by other models (GPT-4, Llama, ...), rated by GPT-4. On-policy: our SFT model wrote two
answers per prompt at temperature 0.8; a local judge (Qwen3-30B) compared them twice with the order
swapped, and we kept only the 75% of pairs where both verdicts agreed.

**On-policy won.** AlpacaEval 3.8 → 12.9 (on-policy) vs 7.6 (UltraFeedback), same settings. My
explanation: on-policy pairs are mistakes *this model actually makes*, so the gradient fixes its
real weaknesses; UltraFeedback's answers come from very different models, so the model is pushed
toward text it would never produce.

**The β sweep shows the trade-off.** β 0.05 / 0.1 / 0.3 → AlpacaEval 15.7 / 12.9 / 7.4, BFCL 47 / 49 /
70 (revised scorer). Less anchoring to the reference = more preference gain, but more damage elsewhere.

**Alignment tax.** BFCL fell from 69 to 47–49 (revised scorer; 66 → 22–27 with the first one): the model learned that the judge likes long,
explanatory answers, and started explaining tool calls instead of making them ("Here's how you can
call..."). None of the DPO prompts involved tools. A preference dataset only protects the skills it
covers. A fix would be mixing tool-use prompts into the DPO prompt pool.

**Bug I found on the way.** mlx-lm-lora silently ignored `gradient_accumulation_steps` from the YAML
(a CLI default of 1 overrode it) and sampled batches with replacement. I noticed because the
logged learning rate changed every micro-batch. SFT had already run that way, so it's documented
as-run; everything from DPO on uses a wrapper that fixes both.

## Phase 4: GRPO with verifiable rewards

**The idea.** No judge and no preference pairs: a program checks the answer. For each prompt the
model samples a *group* of 8 answers; each gets a reward (1 if the GSM8K answer is right or the
format constraint is met, else 0). The advantage of an answer is how much better it did than its
own group: A = (r − mean) / std. Worked example: rewards [1, 0, 0, 1, 0, 0, 0, 0] → mean 0.25,
std 0.43 → the two correct answers get A = +1.73, the six wrong ones −0.58. Their tokens' log-probs
are pushed up or down by that amount. If all 8 get the same reward, every A is 0 and the prompt
teaches nothing, so the task must be neither too easy nor too hard for the model.

**The other two terms.** *KL penalty* (β = 0.04): a cost for drifting from the starting model, so it
can't wander into gibberish that happens to pass a checker. *Clipping* (ε = 0.2): limits how far one
update can move a token's probability ratio π_new/π_old. In my run the clip fraction was exactly 0,
and that is correct: I took one gradient step per batch of rollouts, so π_new = π_old when the loss
is computed, the ratio is always 1, and clipping never triggers. It only matters when you reuse the
same rollouts for several updates.

**What I watched.** Reward rose from 0.31 to ~0.68 in 40 steps, then plateaued. Length stayed
around 200 tokens (no runaway length, a common RL failure). KL rose to ~0.4 and stayed bounded.

**Results.** IFEval 33.6 → 44.7, GSM8K strict 51.7 → 73.5 (flexible 69.8 → 73.2), AlpacaEval flat.
The IFEval gains are concentrated in the constraint types I trained on (quotation 22 → 78, JSON
24 → 71, lowercase 21 → 59), which is what RL with verifiable rewards should do. The GSM8K strict
jump is mostly *format*: the reward only pays when there is exactly one marked final answer, so
the model learned to always mark it. Real accuracy (flexible) rose by 3.4.

**Reward hacking I found.** The checker verifies the constraint, not the task. Asked to "ask a
question about this sentence, in all lowercase", the model just repeated the sentence in
lowercase quotes: the reward is 1, the task is not done. Very short IFEval answers went 14 → 53. A
fix would be to combine the format reward with a judge or a task-completion check.

**BFCL got worse (47 → 19).** Not because the model forgot how to call tools: after removing
duplicate calls, it has the right function and arguments 71% of the time (SFT: 75%). It writes the
call twice and adds stray brackets. Format skills that no stage rewards drift away. Tool calls
should be in the RL mix (they are verifiable too).

**Measurement lessons.** (1) My first BFCL parser failed an answer as soon as it saw any non-call
JSON; fixing it changed some conclusions (UltraFeedback and β0.3 actually cost nothing on BFCL). I
kept both versions in the log because I changed the scorer after seeing results. (2) IFEval has 2
prompts whose checker picks a random letter, so scoring is now seeded.
