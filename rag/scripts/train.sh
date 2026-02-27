#!/usr/bin/env bash
set -euo pipefail

PYTHON_MODULE="train.main"
NUM_GPUS=4
TRIPLET_MARGIN=0.3

EPOCHS=1
BATCH_SIZE=4
EVAL_STEPS=2000

# TYPE="MNR"
# TRAIN_DATA_PATH="/mnt/osmanthus/zelin/train_mnr_j.parquet"
# BASE_MODEL="BAAI/bge-multilingual-gemma2" 

TYPE="HSM"
TRAIN_DATA_PATH="/mnt/osmanthus/zelin/train_llm_hsm_10_0.3.parquet"
BASE_MODEL="/mnt/osmanthus/zelin/models/bge-llm-ft-MNR/checkpoint-17000"
# BASE_MODEL="BAAI/bge-m3" 

VAL_DATA_PATH="/mnt/osmanthus/zelin/gt_val.jsonl"
CLAIM_DB_PATH="/mnt/osmanthus/zelin/rich"
VAL_AX="/mnt/osmanthus/zelin/val_ax.parquet"
VAL_AY="/mnt/osmanthus/zelin/val_ay.parquet"
OUTPUT_MODEL_DIR="/mnt/osmanthus/zelin/models/bge-llm-ft-${TYPE}"

WANDB_PROJECT="geniac"
WANDB_RUN="bge-llm-ft-${TYPE}"

torchrun --nproc_per_node=${NUM_GPUS} \
    -m ${PYTHON_MODULE} \
    train \
    --model_name "${BASE_MODEL}" \
    --train_parquet "${TRAIN_DATA_PATH}" \
    --val_gt_jsonl "${VAL_DATA_PATH}" \
    --val_ax "${VAL_AX}" \
    --val_ay "${VAL_AY}" \
    --claim_db_path "${CLAIM_DB_PATH}" \
    --output_path "${OUTPUT_MODEL_DIR}" \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name "${WANDB_RUN}" \
    --batch_size ${BATCH_SIZE} \
    --epochs ${EPOCHS} \
    --triplet_margin ${TRIPLET_MARGIN} \
    --type ${TYPE} \
    --eval_steps ${EVAL_STEPS}
