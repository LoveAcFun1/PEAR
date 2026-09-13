#!/usr/bin/env bash
set -euo pipefail

: "${SELECTOR_MODEL:?Set SELECTOR_MODEL to the trained PEAR selector}"
: "${CANDIDATES:?Set CANDIDATES to a JSON/JSONL candidate pool}"
: "${GENERATOR_MODEL:?Set GENERATOR_MODEL to a local path or HF identifier}"

TASK="${TASK:-HotpotQA}"
LM_TYPE="${LM_TYPE:-Qwen2.5-7B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${TASK}}"
GPU="${GPU:-0}"
MAX_DOCUMENTS="${MAX_DOCUMENTS:-5}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "${OUTPUT_DIR}" != /* ]]; then
  OUTPUT_DIR="${REPO_ROOT}/${OUTPUT_DIR}"
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${OUTPUT_DIR}"

cd "${REPO_ROOT}/pear"
python -m selector_engine.selector_conditional_greedy_fixed_top5_gte \
  --model_name_or_path "${SELECTOR_MODEL}" \
  --data_path "${CANDIDATES}" \
  --output_path "${OUTPUT_DIR}/fixed_top5.jsonl" \
  --task "${TASK}" \
  --candidate_pool_size 100 \
  --max_documents "${MAX_DOCUMENTS}" \
  --query_max_length 1024 \
  --passage_max_length 2048 \
  --batch_size 4 \
  --device cuda:0

python -m selector_engine.selector_conditional_greedy_stop_forced_min1_gte \
  --model_name_or_path "${SELECTOR_MODEL}" \
  --data_path "${CANDIDATES}" \
  --output_path "${OUTPUT_DIR}/dynamic_stop.jsonl" \
  --task "${TASK}" \
  --candidate_pool_size 100 \
  --max_documents "${MAX_DOCUMENTS}" \
  --query_max_length 1024 \
  --passage_max_length 2048 \
  --batch_size 4 \
  --device cuda:0

python -m rag_workflow.rag_generation \
  --data_path "${OUTPUT_DIR}/dynamic_stop.jsonl" \
  --task "${TASK}" \
  --lm_type "${LM_TYPE}" \
  --model_name_or_path "${GENERATOR_MODEL}" \
  --K_docs "${MAX_DOCUMENTS}"
