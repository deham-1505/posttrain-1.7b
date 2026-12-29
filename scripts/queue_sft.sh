#!/bin/zsh
# Phase 2 queue: wait for the GPU, train SFT, finalize, evaluate. One GPU job at a time.
cd "$(dirname "$0")/.."
while pgrep -f "scripts/run_evals.py" > /dev/null; do sleep 60; done
echo "$(date) SFT start" >> logs/queue.log
/usr/bin/time -l caffeinate -i uv run mlx_lm_lora.train -c configs/sft.yaml > logs/train_sft.log 2>&1 || { echo "$(date) SFT FAILED" >> logs/queue.log; exit 1; }
echo "$(date) SFT done" >> logs/queue.log
uv run python scripts/finalize_model.py checkpoints/sft >> logs/queue.log 2>&1
caffeinate -i uv run python scripts/run_evals.py --model checkpoints/sft --name sft > logs/eval_sft.log 2>&1 || { echo "$(date) SFT eval FAILED" >> logs/queue.log; exit 1; }
echo "$(date) SFT eval done" >> logs/queue.log
