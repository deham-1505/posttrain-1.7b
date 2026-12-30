# Interview questions, Phases 2–4

Answer each in 3–5 sentences, out loud or written, using numbers from this project where you can.
Then send me your answers and I'll check them.

## Phase 2: SFT

1. Why do we compute the loss only on the assistant tokens? What would the model learn if we
   also trained on the user's prompt? (Use the toy example: 0.6018 vs 0.4543.)
2. The base model scored 73.5 on GSM8K (flexible) and the SFT model 68.7. Did SFT make the model
   worse at math? What does the strict score (27.4 → 51.1) tell you?
3. What is a chat template, and what goes wrong if training and evaluation use different ones?
   Use the BFCL `<tool_call>` format mismatch as your example.
4. Your SFT config said gradient accumulation 16, but the run used 1. How did you find out, what
   did it change (effective batch, number of steps, learning-rate schedule), and why did you keep
   the run instead of redoing it?
5. What is 13-gram decontamination, why does it matter for credible results, and what did it
   remove here (870 SFT examples, mostly from which subset and which eval set)?

## Phase 3: DPO

1. Write the DPO loss and explain every term. What exactly does β control? What happens to the
   loss when the policy equals the reference?
2. On-policy pairs beat UltraFeedback pairs (AlpacaEval 12.9 vs 7.6) at the same size and
   settings. Give two reasons, and one confound you checked (length).
3. Why does the judge compare each pair twice with the order swapped, and why do you keep only
   pairs where both verdicts agree? What fraction survived (75.5%)?
4. Lower β gave a higher AlpacaEval score and a lower BFCL score. Explain the trade-off. If you
   could only ship one DPO model, which β would you pick, and why?
5. In both chosen and rejected answers, log-probabilities *fell* during DPO training. Is that a
   bug? What does the DPO loss actually constrain?

## Phase 4: GRPO

1. Walk through computing the group advantages for rewards [1, 0, 0, 1, 0, 0, 0, 0]. What happens
   when all 8 samples get the same reward, and what does that imply for choosing the task
   difficulty?
2. The clip fraction was exactly 0 for the whole run. Is the clipping broken? When does the
   clipped objective actually matter?
3. What does the KL term do in GRPO, and what would you expect to see in the curves if β_KL were
   0 or much larger?
4. GSM8K strict went 51.7 → 73.5 but flexible only 69.8 → 73.2. What did GRPO actually teach?
   How would you change the reward to push accuracy rather than format?
5. Give a concrete example of reward hacking from this run and two ways to prevent it. Then
   explain why BFCL fell to 19 even though the model still knows the right call ~71% of the
   time.
