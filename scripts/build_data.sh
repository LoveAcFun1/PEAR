#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
python -m pear.score --input "${INPUT:-data/HotpotQA.train.jsonl}" \
  --teacher "${TEACHER_MODEL:-Qwen/Qwen2.5-7B-Instruct}" \
  --output "${STATES:-outputs/states.jsonl}"
python -m pear.build --input "${STATES:-outputs/states.jsonl}" \
  --output "${TRAIN_DATA:-outputs/train.jsonl}"
