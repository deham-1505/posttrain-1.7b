#!/bin/zsh
# Phase 3 queue: train, fuse/finalize and evaluate each DPO config given as an argument.
# One GPU job at a time. Usage: scripts/queue_dpo.sh onpolicy_b0.1 ultrafeedback_b0.1
cd "$(dirname "$0")/.."
for run in "$@"; do
  echo "$(date) dpo_$run start" >> logs/queue.log
  /usr/bin/time -l caffeinate -i uv run python scripts/train.py -c configs/dpo_$run.yaml > logs/train_dpo_$run.log 2>&1 \
    || { echo "$(date) dpo_$run FAILED" >> logs/queue.log; exit 1; }
  uv run python scripts/finalize_model.py checkpoints/dpo_$run >> logs/queue.log 2>&1
  caffeinate -i uv run python scripts/run_evals.py --model checkpoints/dpo_$run --name dpo_$run > logs/eval_dpo_$run.log 2>&1 \
    || { echo "$(date) dpo_$run eval FAILED" >> logs/queue.log; exit 1; }
  echo "$(date) dpo_$run eval done" >> logs/queue.log
done
