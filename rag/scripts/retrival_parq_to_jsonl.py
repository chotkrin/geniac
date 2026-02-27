import json
import pandas as pd
from collections import defaultdict
from pathlib import Path
from ingest.types import Y

VAL_PARQUET_PATH = Path("/mnt/osmanthus/zelin/train_retrieval_100.parquet")
JSONL_PATH = Path("/mnt/osmanthus/zelin/train_retrieval_100.jsonl")
BM25_JSONL_PATH = Path("")
COMBINED_JSONL_PATH = Path("/mnt/osmanthus/zelin/train_retrieval_100_bm25.jsonl")


def rewrite_parq_to_jsonl():
    df = pd.read_parquet(VAL_PARQUET_PATH)
    result_dict: dict[str, list[str]] = dict(zip(df['qid'], df['hit_ids']))
    score_dict: dict[str, list[float]] = dict(zip(df['qid'], df['hit_scores']))

    final_dict: dict[str, Y] = defaultdict(Y)
    for k, v in result_dict.items():
        qid, cid = k.split("-")
        if cid == "1":
            final_dict[qid].Ax = v
            continue
        scores = result_dict[k]
        final_dict[qid].Ay.extend(v)
        final_dict[qid].Ay = list(set(final_dict[qid].Ay))


    with Path(JSONL_PATH).open(mode='w', encoding="utf-8") as fp:
        for k, v in final_dict.items():
            line = json.dumps({
                "syutugan": k,
                "Ax": v.Ax,
                "Ay": v.Ay,
            })
            fp.write(line+'\n')

def combine_with_other_json():
    final_dict: dict[str, Y] = defaultdict(Y)
    with Path(JSONL_PATH).open(mode='r', encoding="utf-8") as fp:
        for line in fp.readlines():
            gt = json.loads(line)
            final_dict[gt["syutugan"]] = Y(Ax=gt["Ax"], Ay=gt["Ay"])

    with Path(BM25_JSONL_PATH).open(mode='r', encoding="utf-8") as fp:
        for line in fp.readlines():
            gt = json.loads(line)
            ax = final_dict[gt["syutugan"]].Ax
            ay = final_dict[gt["syutugan"]].Ay
            ax.extend(gt["Ax"])
            ay.extend(gt["Ay"])
            final_dict[gt["syutugan"]].Ax = list(set(ax))
            final_dict[gt["syutugan"]].Ay = list(set(ay))

    with Path(COMBINED_JSONL_PATH).open(mode='w', encoding="utf-8") as fp:
        for k, v in final_dict.items():
            line = json.dumps({
                "syutugan": k,
                "Ax": v.Ax,
                "Ay": v.Ay,
            })
            fp.write(line+'\n')

    

    
