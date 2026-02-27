#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="/mnt/osmanthus/zelin/models/bge-llm-ft-MNR/checkpoint-17000"
# BASE_MODEL="BAAI/bge-multilingual-gemma2"

python -m train.main index \
    --model_path "${BASE_MODEL}" \
    --claim_db_path "/mnt/osmanthus/zelin/rich" \
    --qdrant_url "10.228.147.146:6333" \
    --qdrant_collection "patent_corpus_large_llm_hnsw" \
    --doc_batch_size 64
