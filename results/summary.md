# Results

All models: same prompts, Qwen3 chat template with thinking off, greedy decoding, identical token limits. AlpacaEval = **AlpacaEval 2 prompts, local judge: Gemma-3-27B-it QAT 4-bit**, pairwise vs GPT-4 Turbo reference, both orders, no length control; compare stages with each other, not with the public leaderboard. BFCL = non-live AST subset (1000 items), lenient JSON parse; strict format-valid rate shown separately.

| Model | IFEval prompt strict | IFEval inst strict | GSM8K flex | GSM8K strict | tinyMMLU | BFCL AST avg | BFCL format valid % | AlpacaEval WR | Avg chars |
|---|---|---|---|---|---|---|---|---|---|
| Base | 17.2 | 30.7 | 73.5 | 27.4 | 39.0 | 20.9 | 0.0 | 2.7 | 4152 |
| SFT | 37.2 | 49.2 | 68.7 | 51.1 | 51.0 | 66.2 | 0.0 | 3.8 | 1394 |
| DPO UltraFeedback β0.1 | 37.3 | 49.4 | 69.4 | 43.4 | 53.0 | 62.3 | 0.0 | 7.6 | 1665 |
| DPO on-policy β0.05 | 33.6 | 46.3 | 69.8 | 51.7 | 56.0 | 22.1 | 0.0 | 15.7 | 1877 |
| DPO on-policy β0.1 | 33.8 | 45.9 | 71.0 | 50.0 | 55.0 | 26.6 | 0.0 | 12.9 | 2064 |
| DPO on-policy β0.3 | 37.3 | 49.8 | 71.5 | 48.4 | 51.0 | 58.2 | 0.0 | 7.4 | 1598 |
| Qwen3-1.7B (official) | 67.7 | 75.9 | 79.9 | 77.3 | 46.0 | 85.2 | 98.2 | 46.0 | 2593 |
