import csv
import logging
from pathlib import Path
import random
import json
import networkx as nx

from ingest.utils import read_gt_from_csv
from train.types import GT_DATA_TYPE
from ingest.types import Y

logger = logging.getLogger(__name__)

def split_raw_csv(gt_path: Path, patent_to_path: Path, strict: bool):
    full_gt_data = read_gt_from_csv(gt_path)
    with patent_to_path.open(mode='r', encoding='utf-8') as f:
        p2p = json.load(f)

    if strict:
        train_gt, val_gt, test_gt = strictly_split_gt_data(
            full_gt=full_gt_data,
            patent_to_path=p2p,
            train_ratio=0.8,
            val_ratio=0.05,
            test_ratio=0.15,
            # sampling_rate=0.3,
        )
    else:
        train_gt, val_gt, test_gt = split_gt_data(
            full_gt=full_gt_data,
            patent_to_path=p2p,
            train_ratio=0.8,
            val_ratio=0.05,
            test_ratio=0.15,
            # sampling_rate=0.3,
        )

    parent_dir = gt_path.parent
    name = gt_path.name

    save_gt(parent_dir / f"gt_train_{name}.jsonl", train_gt)
    save_gt(parent_dir / f"gt_val_{name}.jsonl", val_gt)
    save_gt(parent_dir / f"gt_test_{name}.jsonl", test_gt)

def strictly_split_gt_data(
    full_gt: GT_DATA_TYPE,
    patent_to_path: dict[str, str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
    sampling_rate: float = 1,
) -> tuple[GT_DATA_TYPE, GT_DATA_TYPE, GT_DATA_TYPE]:
    if train_ratio + val_ratio + test_ratio != 1.0:
        raise ValueError("Ratios must sum to 1.0")
        
    query_patent_ids = [
        k for k, v in full_gt.items() 
        if (
            k in patent_to_path and
            v.Ax and
            all(p in patent_to_path for p in v.Ax) and
            all(p in patent_to_path for p in v.Ay)
        )
    ]
    random.seed(random_seed)
    if sampling_rate < 1 and sampling_rate > 0:
        query_patent_ids = random.sample(query_patent_ids, int(len(query_patent_ids) * sampling_rate))
    
    G = nx.Graph()
    
    query_id_set = set(query_patent_ids)
    
    for qid in query_patent_ids:
        related = full_gt[qid]
        G.add_node(qid)
        
        all_targets = set(related.Ax) | set(related.Ay)
        
        for tid in all_targets:
            G.add_node(tid)
            G.add_edge(qid, tid)
            
    logger.info(f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    components = list(nx.connected_components(G))
    logger.info(f"{len(components)} clusters")
    
    random.shuffle(components)
    
    train_gt = {}
    val_gt = {}
    test_gt = {}
    
    counts = [0, 0, 0] # train, val, test
    target_total = len(query_patent_ids)
    
    target_counts = [target_total * r for r in [train_ratio, val_ratio, test_ratio]]
    
    for comp in components:
        valid_queries_in_comp = [pid for pid in comp if pid in query_id_set]
        num_queries = len(valid_queries_in_comp)
        
        if num_queries == 0:
            continue
            
        if counts[1] < target_counts[1]: # Fill Val
            dest_dict = val_gt
            counts[1] += num_queries
        elif counts[2] < target_counts[2]: # Fill Test
            dest_dict = test_gt
            counts[2] += num_queries
        else: # Fill Train
            dest_dict = train_gt
            counts[0] += num_queries
            
        for qid in valid_queries_in_comp:
            dest_dict[qid] = full_gt[qid]

    total_actual = sum(counts)
    logger.info(f"  Train: {len(train_gt)} queries ({counts[0]/total_actual:.2%})")
    logger.info(f"  Val:   {len(val_gt)} queries ({counts[1]/total_actual:.2%})")
    logger.info(f"  Test:  {len(test_gt)} queries ({counts[2]/total_actual:.2%})")
    
    _verify_disjoint(train_gt, val_gt, test_gt)
    
    return train_gt, val_gt, test_gt

def _verify_disjoint(train_gt: GT_DATA_TYPE, val_gt: GT_DATA_TYPE, test_gt: GT_DATA_TYPE):
    def get_all_ids(gt):
        ids = set()
        for qid, related in gt.items():
            ids.add(qid)
            ids.update(related.Ax)
            ids.update(related.Ay)
        return ids

    train_ids = get_all_ids(train_gt)
    val_ids = get_all_ids(val_gt)
    test_ids = get_all_ids(test_gt)

    tv_inter = train_ids.intersection(val_ids)
    vt_inter = val_ids.intersection(test_ids)
    tt_inter = train_ids.intersection(test_ids)

    if not tv_inter and not vt_inter and not tt_inter:
        logger.info("Pass validatioin")
    else:
        logger.error(f"Failed:")
        logger.error(f"  Train-Val : {len(tv_inter)}")
        logger.error(f"  Val-Test  : {len(vt_inter)}")
        logger.error(f"  Train-Test : {len(tt_inter)}")

def split_gt_data(
    full_gt: GT_DATA_TYPE,
    patent_to_path: dict[str, str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
    sampling_rate: float = 1,
) -> tuple[GT_DATA_TYPE, GT_DATA_TYPE, GT_DATA_TYPE]:
    if train_ratio + val_ratio + test_ratio != 1.0:
        raise ValueError("Ratios must sum to 1.0")
        
    query_patent_ids = [
        k for k, v in full_gt.items() 
        if (
            k in patent_to_path and
            v.Ax and
            all(p in patent_to_path for p in v.Ax) and
            all(p in patent_to_path for p in v.Ay)
        )
    ]

    org_total_size = len(query_patent_ids)
    print(f"Total unique query patents: {org_total_size}")

    random.seed(random_seed)
    if sampling_rate < 1 and sampling_rate > 0:
        query_patent_ids = random.sample(query_patent_ids, int(len(query_patent_ids) * sampling_rate))
    random.shuffle(query_patent_ids)

    total_size = len(query_patent_ids)

    train_end = int(total_size * train_ratio)
    val_end = train_end + int(total_size * val_ratio)

    train_ids = set(query_patent_ids[:train_end])
    val_ids = set(query_patent_ids[train_end:val_end])
    test_ids = set(query_patent_ids[val_end:]) 

    train_gt = {pid: data for pid, data in full_gt.items() if pid in train_ids}
    val_gt = {pid: data for pid, data in full_gt.items() if pid in val_ids}
    test_gt = {pid: data for pid, data in full_gt.items() if pid in test_ids}

    print(f"Split complete:")
    print(f"  Train set: {len(train_gt)} queries")
    print(f"  Val set:   {len(val_gt)} queries")
    print(f"  Test set:  {len(test_gt)} queries")
    
    return train_gt, val_gt, test_gt


def load_gt(jsonl_path: Path) -> GT_DATA_TYPE:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"GT file not found: {jsonl_path}")

    full_gt: GT_DATA_TYPE = {}
    
    with jsonl_path.open(mode='r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            
            data = json.loads(line)
            query_patent_id = data['syutugan']
            
            y_instance = Y(
                Ax=data.get('Ax', []),
                Ay=data.get('Ay', [])
            )
            
            if query_patent_id in full_gt:
                logger.warning(f"line {i+1} found duplicated ID '{query_patent_id}'")
            
            full_gt[query_patent_id] = y_instance

    return full_gt

def save_gt(jsonl_path: Path, data: GT_DATA_TYPE):
    with jsonl_path.open(mode='w', encoding='utf-8') as f:
        for patent_id, y_instance in data.items():
            output_dict = {
                "syutugan": patent_id,
                "Ax": y_instance.Ax,
                "Ay": y_instance.Ay
            }
            
            json_line_string = json.dumps(output_dict, ensure_ascii=False)
            
            f.write(json_line_string + '\n')
