#!/usr/bin/env bash
set -euo pipefail

PYTHON_MODULE="train.main"
# MODEL_V1_PATH="/mnt/osmanthus/zelin/models/bge-m3-ft-MNR-8/checkpoint_step_5254"
MODEL_V1_PATH="/mnt/osmanthus/zelin/models/bge-llm-ft-MNR/checkpoint-17000"
QDRANT_URL="10.228.147.146:6333"
QDRANT_COLLECTION="patent_corpus_large_llm"

# GT_TRAIN_PATH="/home/zelin/geniac/geniac/scoring/gt_train.jsonl"
# GT_TRAIN_PATH="/home/zelin/geniac/geniac/scoring/gt_test.jsonl"
GT_TRAIN_PATH="/home/zelin/geniac/geniac/scoring/gt_val.jsonl"
CLAIM_DB_PATH="/mnt/osmanthus/zelin/rich"

# MINING_TOP_K=1000
# SAMPLING_RATE=1
# TYPE="hsm"
# OUTPUT_TRIPLETS_PATH="/mnt/osmanthus/zelin/val_${TYPE}_${MINING_TOP_K}_${SAMPLING_RATE}.parquet"

# MINING_TOP_K=100
# SAMPLING_RATE=0.3
# TYPE="reranker"
# OUTPUT_TRIPLETS_PATH="/mnt/osmanthus/zelin/train_${TYPE}_${MINING_TOP_K}_${SAMPLING_RATE}.parquet"

MINING_TOP_K=1000
SAMPLING_RATE=1
TYPE="retrieval"
OUTPUT_TRIPLETS_PATH="/mnt/osmanthus/zelin/val_${TYPE}_${MINING_TOP_K}_${SAMPLING_RATE}.parquet"

python -m ${PYTHON_MODULE} build_triplets \
    --model_path "${MODEL_V1_PATH}" \
    --qdrant_url "${QDRANT_URL}" \
    --qdrant_collection "${QDRANT_COLLECTION}" \
    --gt_train_path "${GT_TRAIN_PATH}" \
    --claim_db_path "${CLAIM_DB_PATH}" \
    --output_parquet_path "${OUTPUT_TRIPLETS_PATH}" \
    --mining_top_k ${MINING_TOP_K} \
    --sampling_rate ${SAMPLING_RATE} \
    --type ${TYPE}
