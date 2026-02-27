#!/usr/bin/env bash
set -euo pipefail

PYTHON_MODULE="train.main"
NUM_GPUS=4

EPOCHS=1
BATCH_SIZE=8
EVAL_STEPS=1000
LR=2e-5

TRAIN_DATA_PATH="/mnt/osmanthus/zelin/train_llm_reranker_10_0.3.parquet"
CLAIM_DB_PATH="/mnt/osmanthus/zelin/rich"
VAL_AX="/mnt/osmanthus/zelin/val_ax.parquet"
VAL_AY="/mnt/osmanthus/zelin/val_ay.parquet"
VAL_DATA_PATH="/mnt/osmanthus/zelin/gt_val.jsonl"

BASE_MODEL="BAAI/bge-reranker-v2-gemma"
# OUTPUT_MODEL_DIR="/mnt/osmanthus/zelin/models/bge-reranker-ft-pn100-bs${BATCH_SIZE}-lr${LR}"
OUTPUT_MODEL_DIR="/mnt/osmanthus/zelin/models/reranker-gemma-lr${LR}"

WANDB_PROJECT="geniac-reranker"
WANDB_RUN="bge-reranker-ft"

torchrun --nproc_per_node=${NUM_GPUS} \
    -m ${PYTHON_MODULE} \
    train_reranker \
    --model_name "${BASE_MODEL}" \
    --train_parquet "${TRAIN_DATA_PATH}" \
    --val_gt_jsonl "${VAL_GT_PATH}" \
    --val_ax "${VAL_AX}" \
    --val_ay "${VAL_AY}" \
    --claim_db_path "${CLAIM_DB_PATH}" \
    --output_path "${OUTPUT_MODEL_DIR}" \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name "${WANDB_RUN}" \
    --batch_size ${BATCH_SIZE} \
    --epochs ${EPOCHS} \
    --eval_steps ${EVAL_STEPS} \
    --lr ${LR}
