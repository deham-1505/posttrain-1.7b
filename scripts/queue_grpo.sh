#!/bin/zsh
# Phase 4 queue: GRPO train, fuse/finalize, evaluate. One GPU job at a time.
cd "$(dirname "$0")/.."
echo "$(date) grpo start" >> logs/queue.log
/usr/bin/time -l caffeinate -i uv run python scripts/train.py -c configs/grpo.yaml > logs/train_grpo.log 2>&1 \
  || { echo "$(date) grpo FAILED" >> logs/queue.log; exit 1; }
uv run python scripts/finalize_model.py checkpoints/grpo >> logs/queue.log 2>&1
caffeinate -i uv run python scripts/run_evals.py --model checkpoints/grpo --name grpo > logs/eval_grpo.log 2>&1 \
  || { echo "$(date) grpo eval FAILED" >> logs/queue.log; exit 1; }
echo "$(date) grpo eval done" >> logs/queue.log
