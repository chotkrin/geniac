#!/usr/bin/env bash
set -euo pipefail

PYTHON_MODULE="train.main"

MODEL_PATH="/mnt/osmanthus/zelin/models/bge-reranker-ft-bs8-lr2e-5/checkpoint-33000"
# MODEL_PATH="BAAI/bge-reranker-v2-m3"

TEST_GT_PATH="/home/zelin/geniac/geniac/scoring/gt_test.jsonl"
CLAIM_DB_PATH="/mnt/osmanthus/zelin/richclaims"
RETRIEVAL_RESULT_PATH="/mnt/osmanthus/zelin/train_retrieval_100_test.parquet"

MODEL_NAME=$(basename "${MODEL_PATH}")
# OUTPUT_PATH="/home/zelin/geniac/state/reranker_eval_${MODEL_NAME}.jsonl"
OUTPUT_PATH="/home/zelin/geniac/state/reranker_eval_${MODEL_NAME}_e2e.jsonl"

BATCH_SIZE=32
THRESHOLD=0.02
TOP_K=10

python -m ${PYTHON_MODULE} test_reranker \
    --model_path "${MODEL_PATH}" \
    --test_gt_path "${TEST_GT_PATH}" \
    --claim_db_path "${CLAIM_DB_PATH}" \
    --retrieval_result_path "${RETRIEVAL_RESULT_PATH}" \
    --output_path "${OUTPUT_PATH}" \
    --batch_size ${BATCH_SIZE} \
    --score_threshold ${THRESHOLD} \
    --top_k ${TOP_K} \
    --end_to_end

# Baseline N E2E
# E2E
# Trained N E2E
# Trained E2E
# Trained N E2E
# Trained E2E
