from collections import defaultdict
import logging
from typing import Literal
import diskcache
import json
import numpy
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from sentence_transformers import CrossEncoder, SentenceTransformer

from ingest.types import Y
from train.utils import get_dict_from_db, get_claim_from_db
from train.train import build_evaluator
from train.data_preprocess import load_gt
from train.types import GT_DATA_TYPE, task_to_prompt

logger = logging.getLogger(__name__)

METADATA = list[tuple[str, Literal["Ax", "Ay"], str]]

def load_jsonl_preds(jsonl_path: Path) -> dict[str, list[str]]:
    preds = {}
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                
                syutugan = data.get("syutugan", "")
                claim_num = data.get("claim_num", "")
                qid_key = f"{syutugan}-{claim_num}"
                
                predicted_list = data.get("Predicted", [])
                ids = [item["patent_id"] for item in predicted_list if "patent_id" in item]
                
                preds[qid_key] = ids
                
            except json.JSONDecodeError as e:
                logger.warning(f"[Skip Bad Line] Line {i+1} decoding error: {e}")
                logger.warning(f"  Content snippet: {line}...")
                continue
                
    return preds

def run_evaluation(
    val_parquet_path: Path,
    test_gt_path: Path,
    jsonl_pred_path: Path,
    mode: int = 1,
):
    logger.info(f"Loading test GT data from: {test_gt_path}")
    gt_test: GT_DATA_TYPE = load_gt(test_gt_path)
    
    logger.info(f"Loading test parquet data from: {val_parquet_path}")

    df = pd.read_parquet(val_parquet_path)
    print(df.loc[0])
    result_dict: dict[str, list[str]] = dict(zip(df['qid'], df['hit_ids']))

    # logger.info(f"Loading JSONL predictions from: {jsonl_pred_path}")
    # result_dict_jsonl = load_jsonl_preds(jsonl_pred_path)
    
    # logger.info(f"Loaded {len(result_dict_jsonl)} valid queries from JSONL.")

    combined_result_dict = defaultdict(list)
    # all_qids = set(result_dict.keys()) & set(result_dict_jsonl.keys())
    all_qids = set(result_dict.keys())

    for qid in all_qids:
        ids_a = result_dict.get(qid, [])
        # ids_b = result_dict_jsonl.get(qid, [])
        # if mode == 0:
        #     combined_ids = list(set(ids_a).union(set(ids_b)))
        #     combined_result_dict[qid] = combined_ids
        # elif mode == 1:
        #     combined_result_dict[qid] = ids_a
        # else:
        #     combined_result_dict[qid] = ids_b
        combined_result_dict[qid] = ids_a

    recall_X = 0.0
    recall_Y = 0.0
    valid_X = 0
    valid_Y = 0
    for qid_cid, pred in combined_result_dict.items():
        qid, cid_or_task = qid_cid.split("-")
        gt = gt_test.get(qid)
        if not gt:
            logger.warning(f"lack {qid} in gt file")
            continue
        if gt.Ax and (cid_or_task == "Ax" or cid_or_task == "1"): 
            # assert len(pred) == 100
            recall_X += len(set(pred).intersection(gt.Ax)) / len(gt.Ax)
            valid_X += 1
        if gt.Ay and (cid_or_task != "1" and cid_or_task != "Ax"):
            # assert len(pred) == 100
            recall_Y += len(set(pred).intersection(gt.Ay)) / len(gt.Ay)
            valid_Y += 1
    
    logger.info("--- Evaluation Complete ---")
    logger.info(f"Final Test Scores ({valid_X}:{valid_Y}):")
    logger.info(f"  recall_Ax: {recall_X / valid_X:.4f}")
    logger.info(f"  recall_Ay: {recall_Y / valid_Y:.4f}")

def run_reranker_evaluation(
    model_path: str,
    gt_path: Path,   # gt_test.jsonl
    claim_db_path: Path,
    retrieval_result_path: Path,
    output_path: Path,
    end_to_end: bool = False,
    score_threshold: float = 0.05,
    batch_size: int = 32,
    top_k: int = 10
):
    logger.info(f"--- Starting Inference ---")
    logger.info(f"Model: {model_path}")
    logger.info(f"Threshold: {score_threshold} | Top-K: {top_k}")

    model = CrossEncoder(model_path, num_labels=1, max_length=2048, model_kwargs={"dtype": "bfloat16"})

    logger.info(f"Loading target query IDs from {gt_path}...")
    gt_data = load_gt(gt_path)
    sample_num = 600
    logger.info(f"Sampling {sample_num} target query IDs...")
    all_query_pids = list(gt_data.keys())
    
    # random.seed(seed)
    # selected_pids = set(random.sample(all_query_pids, sample_queries))
    selected_pids = all_query_pids[:sample_num]
    
    gt_data = {k: v for k, v in gt_data.items() if k in selected_pids}

    logger.info(f"Connecting to Claim DB: {claim_db_path}")
    claim_db = diskcache.Cache(claim_db_path, readonly=True)

    logger.info(f"Loading Retrieval Results form {retrieval_result_path}...")
    df = pd.read_parquet(retrieval_result_path)
    retrieval_dict = dict(zip(df['qid'], df['hit_ids']))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Generating predictions for {len(gt_data)} queries...")

    
    all_pairs: list[tuple[str, str]] = []
    # (query_pid, task_type, candidate_pid)
    # task_type: 'Ax' or 'Ay'
    pair_metadata: METADATA = [] 

    model_name = Path(model_path).name
    predict_result_path = output_path.parent / f"{model_name}{'_e2e' if end_to_end else ''}_raw_prediction.csv"
    if predict_result_path.exists():
        pair_metadata, all_scores  = load_prediction_from_csv(predict_result_path)
        logger.info("Skipping Phase 1&2...")
    else:
        logger.info("Phase 1: Collecting all pairs...")
        for query_pid, gt in tqdm(gt_data.items(), desc="Collecting"):
            
            # --- Task Ax ---
            ax_qid = f"{query_pid}-1"
            query_c1_text = get_claim_from_db(claim_db, query_pid, 1)
            assert query_c1_text
            query_c1_text = f"{task_to_prompt['Ax']}:{query_c1_text}"
            
            candidates = retrieval_dict.get(ax_qid)
            assert candidates is not None, f"Retrival results doens't contains {ax_qid}."
            assert isinstance(candidates, numpy.ndarray), f"{type(candidates)}:{candidates}"
            candidates = candidates.tolist()
            assert isinstance(candidates, list), f"{type(candidates)}:{candidates}"

            if not end_to_end and gt.Ax:
                candidates.extend(gt.Ax)
            
            for cand_pid in candidates:
                cand_text = get_claim_from_db(claim_db, cand_pid, 1)
                if cand_text:
                    all_pairs.append((query_c1_text, cand_text))
                    pair_metadata.append((query_pid, 'Ax', cand_pid))

            # --- Task Ay ---
            claims_dict = get_dict_from_db(claim_db, query_pid)
            
            assert claims_dict and isinstance(claims_dict, dict)
            sub_claim_nums = [k for k in claims_dict.keys() if k != 1]
            
            for c_num in sub_claim_nums:
                ay_qid = f"{query_pid}-{c_num}"
                query_ci_text = get_claim_from_db(claim_db, query_pid, c_num)
                
                assert query_ci_text
                query_ci_text = f"{task_to_prompt['Ay']}:{query_ci_text}"
                
                candidates = retrieval_dict.get(ay_qid)
                assert candidates is not None, f"Retrival results doens't contains {ax_qid}."
                assert isinstance(candidates, numpy.ndarray), f"{type(candidates)}:{candidates}"
                candidates = candidates.tolist()
                assert isinstance(candidates, list), f"{type(candidates)}:{candidates}"
                if not end_to_end and gt.Ay:
                    candidates.extend(gt.Ay)
                        
                for cand_pid in candidates:
                    cand_text = get_claim_from_db(claim_db, cand_pid, 1)
                    if cand_text:
                        all_pairs.append((query_ci_text, cand_text))
                        pair_metadata.append((query_pid, 'Ay', cand_pid))

        logger.info(f"Collected {len(all_pairs)} pairs in total.")
        assert len(all_pairs) != 0

        logger.info("Phase 2: Running batched prediction on GPU...")
        
        all_scores = model.predict(
            all_pairs, 
            batch_size=batch_size, 
            show_progress_bar=True,
        )
        save_prediction_to_csv(predict_result_path, pair_metadata, all_scores)
        logger.info(f"all_scores: {len(all_scores)}")

    logger.info("Phase 3: Aggregating results...")
    
    # { query_pid: { 'Ax': {cand_pid: score}, 'Ay': {cand_pid: max_score} } }
    results_container = defaultdict(lambda: {'Ax': defaultdict(float), 'Ay': defaultdict(float)})

    for score, (q_pid, task, cand_pid) in zip(all_scores, pair_metadata):
        score = float(score)
        
        if task == 'Ax':
            results_container[q_pid]['Ax'][cand_pid] = score
        else: # Ay
            if score > results_container[q_pid]['Ay'][cand_pid]:
                results_container[q_pid]['Ay'][cand_pid] = score

    logger.info(f"Phase 4: Saving results to {output_path}...")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    reject_counts = 0

    with open(output_path, 'w', encoding='utf-8') as f_out:
        for query_pid in gt_data.keys():
            
            res = results_container.get(query_pid)
            
            result_row = {
                "syutugan": query_pid,
                "Ax": [],
                "Ay": []
            }
            
            if res:
                # --- Process Ax ---
                ax_scores = list(res['Ax'].items()) # [(pid, score), ...]
                ax_scores.sort(key=lambda x: x[1], reverse=True)
                assert ax_scores[0][1] >= ax_scores[1][1], f"{ax_scores[0][1]}<{ax_scores[1][1]}"
                for pid, s in ax_scores[:top_k]:
                    if s > score_threshold:
                        result_row["Ax"].append(pid)
                    else:
                        reject_counts += 1
                        
                # --- Process Ay ---
                ay_scores = list(res['Ay'].items())
                ay_scores.sort(key=lambda x: x[1], reverse=True)
                assert ax_scores[0][1] >= ax_scores[1][1], f"{ax_scores[0][1]}<{ax_scores[1][1]}"
                for pid, s in ay_scores[:top_k]:
                    if s > score_threshold:
                        result_row["Ay"].append(pid)
                    else:
                        reject_counts += 1
            f_out.write(json.dumps(result_row) + "\n")
    
    logger.info(f"Reject {reject_counts}.")

def save_prediction_to_csv(
    csv_path: Path,
    pair_metadata: METADATA,
    all_scores: numpy.ndarray,
):
    logger.info(f"Saving raw predictions to {csv_path}...")

    # pair_metadata: [(q_pid, task, cand_pid), ...]
    # zip(*...) : (q_pids...), (tasks...), (cand_pids...)
    if len(pair_metadata) > 0:
        q_pids, tasks, c_pids = zip(*pair_metadata)
        
        df_raw = pd.DataFrame({
            'query_pid': q_pids,
            'task_type': tasks,
            'cand_pid': c_pids,
            'score': all_scores
        })
        
        df_raw.to_csv(csv_path, index=False)
        logger.info("Raw predictions saved successfully.")
    else:
        logger.warning("No pairs to save!")

def load_prediction_from_csv(
    csv_path: Path,
) -> tuple[METADATA, list[float]]:
    df_raw = pd.read_csv(csv_path, dtype={
        'query_pid': str,
        'task_type': str,
        'cand_pid': str,
        'score': float
    })
    
    all_scores = df_raw['score'].tolist()
    pair_metadata = list(zip(df_raw['query_pid'], df_raw['task_type'], df_raw['cand_pid']))
    
    logger.info(f"Successfully loaded {len(all_scores)} predictions.")
    return pair_metadata, all_scores
    
