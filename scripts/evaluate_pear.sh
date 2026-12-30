#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export TOKENIZERS_PARALLELISM=false
for task in HotpotQA 2WikiMultiHopQA WebQuestions SQuAD; do
  dir="${OUTPUT_DIR:-outputs/eval}/$task"
  python -m pear.select --model "${SELECTOR_MODEL:-outputs/selector}" \
    --input "${DATA_DIR:-data}/$task.jsonl" --output "$dir/selected.jsonl"
  for generator in "${QWEN25:-Qwen/Qwen2.5-7B-Instruct}" \
                   "${LLAMA31:-meta-llama/Llama-3.1-8B-Instruct}" \
                   "${QWEN3:-Qwen/Qwen3-4B-Instruct-2507}"; do
    python -m pear.evaluate --task "$task" --input "$dir/selected.jsonl" \
      --model "$generator" --output "$dir/${generator##*/}"
  done
done
