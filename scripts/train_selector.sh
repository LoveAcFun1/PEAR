#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPUS:-0,1,2,3}"
export TOKENIZERS_PARALLELISM=false
torchrun --standalone --nproc_per_node=4 -m pear.train \
  --input "${TRAIN_DATA:-outputs/train.jsonl}" \
  --output "${SELECTOR_MODEL:-outputs/selector}" \
  --model "${BASE_MODEL:-Alibaba-NLP/gte-multilingual-reranker-base}"
