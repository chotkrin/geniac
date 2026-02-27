#!/usr/bin/env bash
set -euo pipefail
python -m train.main test \
    --gt_path "/home/zelin/geniac/geniac/scoring/gt_test.jsonl" \
    --pred_path "/mnt/osmanthus/zelin/test_retrieval_1000_1.parquet" \
    --jsonl_path "/mnt/osmanthus/zelin/j"
