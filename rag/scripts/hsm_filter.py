from pathlib import Path
import torch
import pandas as pd
import numpy as np
import diskcache
from tqdm import tqdm
import torch.multiprocessing as mp
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from train.data_preprocess import load_gt
from train.utils import get_claim_from_db

import pandas as pd
import diskcache
import torch
from sentence_transformers import CrossEncoder

# MarginMSELoss
SCHEMA_MARGIN = pa.schema([
    pa.field('query', pa.string()),
    pa.field('positive', pa.string()),
    pa.field('negative', pa.string()),
    pa.field('label', pa.float64())
])

def _write_chunk(writer: pq.ParquetWriter, chunk: list):
    if not chunk: return
    data_dict = {
        'query': [t[0] for t in chunk],
        'positive': [t[1] for t in chunk],
        'negative': [t[2] for t in chunk],
        'label': [t[3] for t in chunk]
    }
    table = pa.Table.from_pydict(data_dict, schema=SCHEMA_MARGIN)
    writer.write_table(table)
    chunk.clear()

def build_margin_dataset(
    negative_parquet: Path,
    gt_jsonl: Path,
    claim_db_path: Path,
    output_path: str
):
    qid_to_pos_id = load_gt(gt_jsonl)

    print(f"Loading negatives from {negative_parquet}...")
    df = pd.read_parquet(negative_parquet)
    
    df_exploded = df.set_index('qid').apply(pd.Series.explode).reset_index()
    
    df_exploded['scores'] = pd.to_numeric(df_exploded['scores'])     # Teacher Score
    df_exploded['hit_scores'] = pd.to_numeric(df_exploded['hit_scores']) # Student Score

    claim_db = diskcache.Cache(str(claim_db_path), size_limit=0, readonly=True)
    writer = pq.ParquetWriter(output_path, SCHEMA_MARGIN)
    triplets_chunk = []
    
    grouped = df_exploded.groupby('qid')

    stats = {'processed_q': 0, 'skipped_no_gt': 0, 'triplets_generated': 0}

    for qid, group in tqdm(grouped, desc="Generating Triplets"):
        qid = str(qid)
        stats['processed_q'] += 1

        pid_and_cid = qid.split('-')
        pid = pid_and_cid[0]
        cid = pid_and_cid[1]
        
        gt = qid_to_pos_id.get(pid)
        if not gt:
            stats['skipped_no_gt'] += 1
            continue

        if cid == '1':
            pos_ids = gt.Ax
        else:
            pos_ids = gt.Ay
            
        q_text = fetch_text(claim_db, qid)
        p_texts = [fetch_text(claim_db, pos_id) for pos_id in pos_ids]
        
        if not q_text or not p_texts:
            continue

        for _, row in group.iterrows():
            neg_id = str(row['hit_ids'])
            teacher_score = row['scores']      # Reranker 
            student_score = row['hit_scores']
            distance = student_score - teacher_score

            # Student High & Teacher Low
            if teacher_score > 0.8: 
                continue
            if distance > 0.6 or distance < 0.2:
                continue

            n_text = fetch_text(claim_db, neg_id)
            if not n_text: continue

            # Label = Score(P) - Score(N)
            margin_label = 1.0 - teacher_score
            margin_label = float(margin_label)

            for p_text in p_texts:
                triplets_chunk.append((q_text, p_text, n_text, margin_label))

            if len(triplets_chunk) >= 5000:
                _write_chunk(writer, triplets_chunk)
                
    _write_chunk(writer, triplets_chunk)
    writer.close()
    claim_db.close()
    
    stats['triplets_generated'] = len(pd.read_parquet(output_path, columns=['label']))
    print(f"Done. Stats: {stats}")


def parse_id(id_str: str) -> tuple[str, int]:
    """
    - "JP2013224028A-5" -> ("JP2013224028A", 5)
    - "JP2013086509A"   -> ("JP2013086509A", 1)
    """
    if '-' in id_str:
        parts = id_str.rsplit('-', 1)
        if parts[1].isdigit():
            return parts[0], int(parts[1])
    return id_str, 1

def fetch_text(db: diskcache.Cache, id_str: str) -> str:
    pid, cnum = parse_id(id_str)
    doc = get_claim_from_db(db, pid, cnum)
    if doc and doc.text:
        return doc.text
    return ""

def append_crossencoder_scores(
    parquet_path: Path, 
    output_path: Path, 
    db_path: Path, 
    model_name: str = "BAAI/bge-reranker-v2-m3",
    # threshold: float = 3,
    default_score: float = -10000.0,
    batch_size: int = 128,
    proc_batch_size: int = 100,
):
    print(f"Processing {parquet_path}")
    
    df = pd.read_parquet(parquet_path)
    # df = df[:1000]

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No GPUs available!")

    print(f"Distributing work across {num_gpus} GPUs...")

    # Split dataframe into chunks
    chunks = np.array_split(df, num_gpus)

    # Prepare arguments for each worker
    process_args = []
    for rank, chunk in enumerate(chunks):
        process_args.append((
            rank,              # rank for tqdm positioning
            rank,              # gpu_id
            chunk,             # dataframe shard
            db_path,
            model_name,
            batch_size,
            proc_batch_size,
            default_score
        ))

    # Use 'spawn' context for PyTorch/CUDA compatibility
    ctx = mp.get_context('spawn')
    
    with ctx.Pool(num_gpus) as pool:
        # starmap unpacks the tuple arguments
        results = pool.starmap(_process_gpu_shard, process_args)

    print("Merging results...")
    final_df = pd.concat(results)
    
    print(f"Saving to {output_path}...")
    final_df.to_parquet(output_path)
    print("Done.")

def _process_gpu_shard(
    rank: int,
    gpu_id: int,
    df_shard: pd.DataFrame,
    db_path: Path,
    model_name: str,
    batch_size: int,
    proc_batch_size: int,
    default_score: float
) -> pd.DataFrame:

    device = f"cuda:{gpu_id}"
    print(f"[GPU {gpu_id}] Initializing model on {device}...")

    print(f"Loading DB: {db_path}")
    claim_db = diskcache.Cache(db_path, size_limit=0, cull_limit=0, readonly=True)
    
    print(f"Loading CrossEncoder: {model_name}")
    model = CrossEncoder(model_name, device=device, model_kwargs={"torch_dtype": torch.bfloat16}, trust_remote_code=True, max_length=2048)

    # Create a local copy to work with
    df = df_shard.copy()
    original_index = df.index
    df = df.reset_index(drop=True)
    total_rows = len(df)

    all_scores = []
    for _, row in df.iterrows():
        all_scores.append([default_score] * len(row['hit_ids']))

    for i in tqdm(range(0, total_rows, proc_batch_size), desc=f"GPU {gpu_id}", position=rank):
        batch_end = min(i + proc_batch_size, total_rows)
        batch_indices = range(i, batch_end)
        
        batch_pairs: list[tuple[str, str]] = []
        batch_coords: list[tuple[int, int]] = [] # (relative_row_idx, hit_idx)
        
        for row_idx in batch_indices:
            row = df.iloc[row_idx]
            qid = str(row['qid'])
            hits = list(row['hit_ids'])
            
            q_text = fetch_text(claim_db, qid)
            if not q_text: continue
            
            for h_idx, hid in enumerate(hits):
                h_text = fetch_text(claim_db, hid)
                if h_text:
                    batch_pairs.append((q_text, h_text))
                    batch_coords.append((row_idx, h_idx))
        
        if batch_pairs:
            preds = model.predict(batch_pairs, batch_size=batch_size, show_progress_bar=False)
            
            for (r_idx, h_idx), score in zip(batch_coords, preds):
                all_scores[r_idx][h_idx] = float(score)

    # Assign the full column at once
    df['scores'] = all_scores
    
    # Restore original index
    df.index = original_index
    return df

if __name__ == "__main__":

    build_margin_dataset(
        negative_parquet=Path("/mnt/osmanthus/zelin/train_retrieval_20_scores.parquet"),
        gt_jsonl=Path("/home/zelin/geniac/geniac/scoring/gt_train.jsonl"),
        claim_db_path=Path("/mnt/osmanthus/zelin/rich"),
        output_path="/mnt/osmanthus/zelin/train_hsm_margin_0.2_0.6.parquet"
    )

    # try:
    #     mp.set_start_method('spawn', force=True)
    # except RuntimeError:
    #     pass
    # append_crossencoder_scores(
    #     parquet_path=Path("/mnt/osmanthus/zelin/train_retrieval_20_1.parquet"),
    #     output_path=Path("/mnt/osmanthus/zelin/train_retrieval_20_scores.parquet"),
    #     db_path=Path("/mnt/osmanthus/zelin/rich"),
    #     batch_size=256,
    # )
