#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_DATA:?Set TRAIN_DATA to the final PEAR JSONL training file}"
: "${BASE_MODEL:?Set BASE_MODEL to gte-multilingual-reranker-base}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR for selector checkpoints}"

DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-configs/ds_z0_config.json}"
GPUS="${GPUS:-0,1,2,3}"
MASTER_PORT="${MASTER_PORT:-29658}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "${DEEPSPEED_CONFIG}" != /* ]]; then
  DEEPSPEED_CONFIG="${REPO_ROOT}/${DEEPSPEED_CONFIG}"
fi

export CUDA_VISIBLE_DEVICES="${GPUS}"
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true

cd "${REPO_ROOT}/pear"
torchrun --nproc_per_node 4 --master_port "${MASTER_PORT}" \
  -m selector_finetune \
  --model_name_or_path "${BASE_MODEL}" \
  --trust_remote_code True \
  --train_data "${TRAIN_DATA}" \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --seed 44 \
  --overwrite_output_dir \
  --train_group_size 25 \
  --knowledge_distillation True \
  --query_max_len 1024 \
  --passage_max_len 2048 \
  --pad_to_multiple_of 8 \
  --learning_rate 1e-5 \
  --fp16 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --dataloader_drop_last True \
  --warmup_ratio 0.1 \
  --gradient_checkpointing \
  --weight_decay 0.01 \
  --logging_steps 1 \
  --save_strategy epoch \
  --report_to none
