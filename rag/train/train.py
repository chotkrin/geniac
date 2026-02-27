import csv
from datetime import timedelta
import logging
import os
import random
import pandas as pd
import numpy as np
from typing import Any, Callable
import diskcache
from pathlib import Path
from sentence_transformers.losses.TripletLoss import TripletDistanceMetric
from tqdm import tqdm
import wandb
# from qdrant_client import QdrantClient, models

from peft import LoraConfig, TaskType
import torch
import torch.distributed as dist
from torch.utils.data import Dataset as TorchDataset

from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from sentence_transformers import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments, SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses, InputExample
from sentence_transformers.cross_encoder.losses.BinaryCrossEntropyLoss import BinaryCrossEntropyLoss 
from sentence_transformers.evaluation import InformationRetrievalEvaluator, SequentialEvaluator, SentenceEvaluator
from sentence_transformers.cross_encoder.evaluation import CrossEncoderClassificationEvaluator, CrossEncoderRerankingEvaluator
from train.utils import format_claim_to_str, get_dict_from_db, get_claim_from_db
from train.data_preprocess import load_gt 
from train.types import GT_DATA_TYPE, task_to_prompt

logger = logging.getLogger(__name__)


query_instruction = "Given a patent claim, retrieve relevant claims that describe similar technical inventions: "

def process_batch(batch):
    return {
        "anchor": [query_instruction + t for t in batch["text_1"]],
        "positive": batch["text_2"]
    }

def process_batch_hsm(batch):
    return {
        "anchor": [query_instruction + t for t in batch["query"]],
        "positive": batch["positive"],
        "negative": batch["negative"]
    }

class HFIterableWrapper(TorchDataset):
    def __init__(self, hf_dataset: Dataset, transform_func: Callable):
        self.hf_dataset = hf_dataset
        self.transform_func = transform_func

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, idx: int):
        row = self.hf_dataset[idx]
        return self.transform_func(row)

class SaveEveryEvalStepWrapper(SentenceEvaluator):
    def __init__(
        self, 
        wrapped_evaluator: SentenceEvaluator,
        output_path: str
    ):
        self.wrapped_evaluator = wrapped_evaluator
        self.output_path = Path(output_path)
        
        self.output_path.mkdir(parents=True, exist_ok=True)
        
    def __call__(self, model: SentenceTransformer, output_path: str | None = None, epoch: int = -1, steps: int = -1) -> float | dict[str, float]:
        
        scores_dict = self.wrapped_evaluator(model, output_path=None, epoch=epoch, steps=steps)
        save_path = self.output_path / f"checkpoint_step_{steps}"
        
        assert isinstance(scores_dict, dict)
        key = "Ax_C1_to_C1_cosine_recall@100"
        assert key in scores_dict, f"keys: {scores_dict.keys()}"
        if scores_dict[key] > 0.7:
            try:
                model.save(str(save_path))
                logger.info(f"Save to {save_path}")
            except Exception as e:
                logger.info(f"Save to {save_path} failed: {e}")
        else:
            logger.info(f"{key} is smaller than 0.7:{scores_dict[key]}")

        return scores_dict

class CrossEncoderRecallEvaluator(CrossEncoderRerankingEvaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.csv_headers.append(f"Recall@{self.at_k}")
        self.primary_metric = f"recall@{self.at_k}"

    def __call__(
        self, model: CrossEncoder, output_path: str | None = None, epoch: int = -1, steps: int = -1
    ) -> dict[str, float]:
        if epoch != -1:
            if steps == -1:
                out_txt = f" after epoch {epoch}"
            else:
                out_txt = f" in epoch {epoch} after {steps} steps"
        else:
            out_txt = ""

        logger.info(f"CrossEncoderRerankingEvaluator: Evaluating the model on the {self.name} dataset{out_txt}:")

        all_mrr_scores = []
        all_ndcg_scores = []
        all_ap_scores = []
        all_recall_scores = []

        num_queries = 0
        num_positives = []
        num_negatives = []
        for instance in tqdm(self.samples, desc="Evaluating samples", disable=not self.show_progress_bar, leave=False):
            if "query" not in instance:
                raise ValueError("CrossEncoderRerankingEvaluator requires a 'query' key in each sample.")
            if "positive" not in instance:
                raise ValueError("CrossEncoderRerankingEvaluator requires a 'positive' key in each sample.")
            if ("negative" in instance and "documents" in instance) or (
                "negative" not in instance and "documents" not in instance
            ):
                raise ValueError(
                    "CrossEncoderRerankingEvaluator requires exactly one of 'negative' and 'documents' in each sample."
                )

            query = instance["query"]
            positive = instance["positive"]
            if isinstance(positive, str):
                positive = [positive]

            negative = instance.get("negative", None)

            assert isinstance(negative, list)
            docs = positive + negative
            is_relevant = [1] * len(positive) + [0] * len(negative)

            num_queries += 1

            num_positives.append(len(positive))
            num_negatives.append(len(is_relevant) - sum(is_relevant))

            if sum(is_relevant) == 0:
                all_mrr_scores.append(0)
                all_ndcg_scores.append(0)
                all_ap_scores.append(0)
                all_recall_scores.append(0)
                continue

            model_input = [[query, doc] for doc in docs]
            pred_scores = model.predict(
                model_input, batch_size=self.batch_size, convert_to_numpy=True, show_progress_bar=False
            )

            # Add the ignored positives at the end
            if num_ignored_positives := len(is_relevant) - len(pred_scores):
                pred_scores = np.concatenate([pred_scores, np.zeros(num_ignored_positives)])

            mrr, ndcg, ap = self.compute_metrics(is_relevant, pred_scores)

            ranking = np.argsort(pred_scores)[::-1]
            top_k_indices = ranking[:self.at_k]
            num_relevant_retrieved = sum(is_relevant[i] for i in top_k_indices)
            total_relevant = sum(is_relevant)
            recall = num_relevant_retrieved / total_relevant if total_relevant > 0 else 0.0

            all_recall_scores.append(recall)
            all_mrr_scores.append(mrr)
            all_ndcg_scores.append(ndcg)
            all_ap_scores.append(ap)

        mean_mrr = np.mean(all_mrr_scores)
        mean_ndcg = np.mean(all_ndcg_scores)
        mean_ap = np.mean(all_ap_scores)
        mean_recall = np.mean(all_recall_scores)
        metrics = {
            "map": mean_ap,
            f"mrr@{self.at_k}": mean_mrr,
            f"ndcg@{self.at_k}": mean_ndcg,
            f"recall@{self.at_k}": mean_recall
        }

        logger.info(
            f"Queries: {num_queries}\t"
            f"Positives: Min {np.min(num_positives):.1f}, Mean {np.mean(num_positives):.1f}, Max {np.max(num_positives):.1f}\t"
            f"Negatives: Min {np.min(num_negatives):.1f}, Mean {np.mean(num_negatives):.1f}, Max {np.max(num_negatives):.1f}\t"
        )
        logger.info(f"MAP:{' ' * len(str(self.at_k))}   {mean_ap * 100:.2f}")
        logger.info(f"MRR@{self.at_k}:  {mean_mrr * 100:.2f}")
        logger.info(f"NDCG@{self.at_k}: {mean_ndcg * 100:.2f}")
        logger.info(f"Recall@{self.at_k}: {mean_recall * 100:.2f}")

        metrics = self.prefix_name_to_metrics(metrics, self.name) # type: ignore
        self.store_metrics_in_model_card_data(model, metrics, epoch, steps) # type: ignore

        if output_path is not None and self.write_csv:
            os.makedirs(output_path, exist_ok=True)
            csv_path = os.path.join(output_path, self.csv_file)
            output_file_exists = os.path.isfile(csv_path)
            with open(csv_path, mode="a" if output_file_exists else "w", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not output_file_exists:
                    writer.writerow(self.csv_headers)

                writer.writerow([epoch, steps, mean_ap, mean_mrr, mean_ndcg, mean_recall])

        return metrics

def build_evaluator_hard(
    gt_val: GT_DATA_TYPE,
    ax_val: dict[str, list[str]],
    ay_val: dict[str, list[str]],
    claim_db: diskcache.Cache
) -> SentenceEvaluator:
    logger.info("Building Information Retrieval Evaluator for validation set...")
    
    CORPUS_SAMPLE_SIZE = 10000

    # --- C1-to-C1 ---
    ax_queries: dict[str, str] = {}
    ax_corpus: dict[str, str] = {}
    ax_relevant_docs: dict[str, set[str]] = {}

    for qid, related_ax in ax_val.items():
        rdocs = gt_val[qid].Ax
        ax_relevant_docs[qid] = set(rdocs)
        for ax_gt in rdocs:
            ax_gt_p = get_claim_from_db(claim_db, ax_gt, 1)
            assert ax_gt_p is not None
            ax_corpus[ax_gt] = format_claim_to_str(ax_gt_p)
        
        q = get_claim_from_db(claim_db, qid, 1)
        assert q is not None
        ax_queries[qid] = query_instruction + format_claim_to_str(q)

        for ax in related_ax[:1000]:
            if ax in ax_corpus.keys():
                continue
            ax_p = get_claim_from_db(claim_db, ax, 1)
            assert ax_p is not None
            ax_corpus[ax] = format_claim_to_str(ax_p)
        
        if len(ax_corpus) >= CORPUS_SAMPLE_SIZE * 2:
            break

    logger.info(f"Built Ax corpus with {len(ax_corpus)} Claim-1 documents.")

    ax_evaluator = InformationRetrievalEvaluator(
        ax_queries, ax_corpus, ax_relevant_docs, name="Ax_C1_to_C1",
        precision_recall_at_k=[5, 10, 20, 50, 100],
    )

    # --- Ci-to-C1 ---
    ay_queries: dict[str, str] = {}
    ay_corpus: dict[str, str] = {}
    ay_relevant_docs: dict[str, set[str]] = {}

    for qid, related_ay in ay_val.items():
        rdocs = gt_val[qid].Ay
        
        anchor_claims_dict = get_dict_from_db(claim_db, qid)
        if not anchor_claims_dict:
            logger.warning(f"{qid} is not found.")
            continue

        for claim_num, claim in anchor_claims_dict.items():
            assert claim is not None
            if claim_num == 1:
                continue

            unique_query_id = f"{qid}-{claim_num}"
            ay_queries[unique_query_id] = query_instruction + format_claim_to_str(claim)
            ay_relevant_docs[unique_query_id] = set(rdocs)
            for ay_gt in rdocs:
                ay_gt_p = get_claim_from_db(claim_db, ay_gt, 1)
                assert ay_gt_p is not None
                ay_corpus[ay_gt] = format_claim_to_str(ay_gt_p)

        for ay in related_ay[:1000]:
            if ay in ay_corpus.keys():
                continue
            ay_p = get_claim_from_db(claim_db, ay, 1)
            assert ay_p is not None
            ay_corpus[ay] = format_claim_to_str(ay_p)
        
        if len(ay_corpus) >= CORPUS_SAMPLE_SIZE:
            break

    ay_evaluator = InformationRetrievalEvaluator(
        ay_queries, ay_corpus, ay_relevant_docs, name="Ay_Ci_to_C1",
        precision_recall_at_k=[5, 10, 20, 50, 100],
    )

    logger.info(f"Built Ax Evaluator ({len(ax_queries)} queries) and Ay Evaluator ({len(ay_queries)} queries).")
    return SequentialEvaluator([ax_evaluator, ay_evaluator])

def build_evaluator(
    gt_val: GT_DATA_TYPE, 
    claim_db: diskcache.Cache
) -> SentenceEvaluator:
    logger.info("Building Information Retrieval Evaluator for validation set...")
    
    CORPUS_SAMPLE_SIZE = 10000

    # --- C1-to-C1 ---
    ax_queries: dict[str, str] = {}
    ax_corpus: dict[str, str] = {}
    ax_relevant_docs: dict[str, set[str]] = {}

    all_val_patent_ids = set(gt_val.keys())
    for related in gt_val.values():
        all_val_patent_ids.update(related.Ax)
        all_val_patent_ids.update(related.Ay)

    for pid in all_val_patent_ids:
        c1 = get_claim_from_db(claim_db, pid, 1)
        if c1:
            assert c1 is not None
            ax_corpus[pid] = format_claim_to_str(c1)

    val_size = len(ax_corpus)

    added_negatives = 0
    all_db_keys = list(claim_db.iterkeys())

    for pid in all_db_keys:
        if added_negatives + val_size >= CORPUS_SAMPLE_SIZE:
            break
        if pid not in all_val_patent_ids and pid not in ax_corpus:
            if not isinstance(pid, str):
                pid = str(pid)
            c1 = get_claim_from_db(claim_db, pid, 1)
            if c1:
                assert c1 is not None
                ax_corpus[pid] = format_claim_to_str(c1)
                added_negatives += 1

    logger.info(f"Built Ax corpus with {len(ax_corpus)} Claim-1 documents.")

    for query_id, related in gt_val.items():
        query_text = ax_corpus.get(query_id)
        if query_text and related.Ax:
            ax_queries[query_id] = query_instruction + query_text
            relevant_set = {doc_id for doc_id in related.Ax if doc_id in ax_corpus}
            if relevant_set:
                ax_relevant_docs[query_id] = relevant_set

    ax_evaluator = InformationRetrievalEvaluator(
        ax_queries, ax_corpus, ax_relevant_docs, name="Ax_C1_to_C1",
        precision_recall_at_k=[5, 10, 20, 50, 100],
    )

    # --- Ci-to-C1 ---
    ay_queries: dict[str, str] = {}
    ay_corpus: dict[str, str] = ax_corpus
    ay_relevant_docs: dict[str, set[str]] = {}

    for query_id, related in gt_val.items():
        if not related.Ay:
            continue
        anchor_claims_dict = get_dict_from_db(claim_db, query_id)
        if not anchor_claims_dict:
            logger.warning(f"{query_id} is not found.")
            continue
        relevant_set = {doc_id for doc_id in related.Ay if doc_id in ay_corpus}
        if not relevant_set:
            continue

        for claim_num, claim in anchor_claims_dict.items():
            assert claim is not None
            
            if claim_num == 1:
                continue

            unique_query_id = f"{query_id}-{claim_num}"
            ay_queries[unique_query_id] = query_instruction + format_claim_to_str(claim)
            ay_relevant_docs[unique_query_id] = relevant_set

    ay_evaluator = InformationRetrievalEvaluator(
        ay_queries, ay_corpus, ay_relevant_docs, name="Ay_Ci_to_C1",
        precision_recall_at_k=[5, 10, 20, 50, 100],
    )

    logger.info(f"Built Ax Evaluator ({len(ax_queries)} queries) and Ay Evaluator ({len(ay_queries)} queries).")
    return SequentialEvaluator([ax_evaluator, ay_evaluator])

def train_retriever(
    train_parquet: Path,
    val_gt_jsonl: Path,
    val_ax: Path,
    val_ay: Path,
    claim_db_path: Path,
    wandb_project: str,
    wandb_run_name: str,
    model_name: str,
    output_path: str,
    batch_size: int,
    epochs: int,
    eval_steps: int,
    triplet_margin: float,
    is_hsm: bool,
    lr: float = 2e-6,
):
    if is_hsm:
        logger.info(f"Running HSM...")
    
    if not torch.cuda.is_available():
        logger.warning("CUDA not detected.")
        return

    is_master_process = os.environ.get('LOCAL_RANK', '0') == '0'

    # model = SentenceTransformer(model_name, model_kwargs={"torch_dtype": torch.bfloat16})
    if is_hsm:
        model = SentenceTransformer(
            model_name,
            model_kwargs={
                "torch_dtype": torch.bfloat16,
                "attn_implementation": "flash_attention_2"
            },
            trust_remote_code=True
        )
        # peft_config = LoraConfig(
        #     task_type=TaskType.FEATURE_EXTRACTION,
        #     r=16,
        #     lora_alpha=32,
        #     lora_dropout=0.05,
        #     bias="none",
        #     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        # )
        # model.add_adapter(peft_config)
    else:
        model = SentenceTransformer(
            model_name, 
            model_kwargs={
                "torch_dtype": torch.bfloat16,
                "attn_implementation": "flash_attention_2"
            },
            trust_remote_code=True
        )
        peft_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model.add_adapter(peft_config)
    model.max_seq_length = 2048
    if is_master_process:
        logger.info(f"Loading base model: {model_name}")
        
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "model_name": model_name,
                "train_parquet": str(train_parquet),
                "val_gt_jsonl": str(val_gt_jsonl),
                "batch_size": batch_size,
                "epochs": epochs,
                "eval_steps": eval_steps,
                "triplet_margin": triplet_margin,
            }
        )

    if is_hsm:
        # train_loss = losses.MarginMSELoss(model)
        train_loss = losses.TripletLoss(
            model=model, 
            distance_metric=TripletDistanceMetric.COSINE,
            triplet_margin=triplet_margin
        )

    else:
        train_loss = losses.MultipleNegativesRankingLoss(model)

    if is_master_process:
        logger.info(f"Loading training data from {train_parquet}...")

    train_dataset = load_dataset(
        "parquet", 
        data_files=str(train_parquet), 
        split="train",
    )
    assert isinstance(train_dataset, Dataset)

    if is_hsm:
        train_dataset = train_dataset.map(
            process_batch_hsm,
            batched=True,
            remove_columns=["query"] 
        )
        train_dataset = train_dataset.select_columns(["anchor", "positive", "negative"])
    else:
        train_dataset = train_dataset.map(
            process_batch,
            batched=True,
            remove_columns=["text_1", "text_2"] 
        )

    if is_master_process:
        logger.info(f"Sample data: {train_dataset[0]}")

    evaluator: SentenceEvaluator | None = None
    if is_master_process:
        logger.info("Loading validation data...")
        gt_val: GT_DATA_TYPE = load_gt(val_gt_jsonl)
        claim_db: diskcache.Cache = diskcache.Cache(
            claim_db_path,
            size_limit=0,
            cull_limit=0,
            readonly=True
        )
        val_ax_df = pd.read_parquet(val_ax)
        val_ax_dict = {
            str(q): list(h)
            for q, h in zip(val_ax_df['qid'], val_ax_df['hit_ids'])
        }
        val_ay_df = pd.read_parquet(val_ay)
        val_ay_dict = {
            str(q): list(h)
            for q, h in zip(val_ay_df['qid'], val_ay_df['hit_ids'])
        }
        evaluator = build_evaluator_hard(gt_val, val_ax_dict, val_ay_dict, claim_db)
        evaluator.primary_metric = "Ax_C1_to_C1_cosine_recall@100"

        claim_db.close()

    args = SentenceTransformerTrainingArguments(
        output_dir=output_path,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        # gradient_accumulation_steps=4,
        learning_rate=lr,

        warmup_ratio=0.1,
        gradient_checkpointing=True,
        ddp_timeout=60 * 60,
        
        eval_strategy="steps" if evaluator else "no",
        eval_steps=eval_steps if evaluator else None,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=10,
        bf16=True,

        ddp_find_unused_parameters=False,
        
        # WandB
        report_to="wandb",
        
        load_best_model_at_end=False 
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        evaluator=evaluator,
        loss=train_loss,
    )

    # if is_master_process:
    #     logger.info(evaluator(model)) # type: ignore

    trainer.train()
    model.save(output_path)

def build_val_reranking_samples(
    queries: dict[str, str],
    relevant_docs: dict[str, set[str]],
    retrieved_pids: dict[str, list[str]], 
    claim_db: diskcache.Cache,
    sample_ratio: float = 0.1
) -> list[dict]:
    
    all_valid_queries = [qid for qid, txt in queries.items() if txt]
    num_samples = max(int(len(all_valid_queries) * sample_ratio), 1)
    selected_queries = set(random.sample(all_valid_queries, num_samples))
    logger.info(f"Val Reranking Sampling: {len(selected_queries)} queries.")

    samples = []
    
    for query_id in selected_queries:
        query_text = queries[query_id]
        
        qid = query_id.split("-")[0]
        gt_pids = relevant_docs[qid]
        positive_texts: list[str] = []
        positive_pids_set = set()

        for pid in gt_pids:
            claim = get_claim_from_db(claim_db, pid, 1)
            if claim: 
                positive_texts.append(format_claim_to_str(claim))
                positive_pids_set.add(pid)
            
        if not positive_texts: 
            continue

        retrieved = retrieved_pids.get(qid)
        if retrieved is None:
            logger.warning(f"Could not find qid {qid}")
            continue
        negative_texts: list[str] = []
        
        for pid in retrieved[:100]:
            if pid in positive_pids_set:
                continue
                
            claim = get_claim_from_db(claim_db, pid, 1)
            if claim: 
                negative_texts.append(format_claim_to_str(claim))
        
        if not negative_texts:
            continue

        samples.append({
            "query": query_text,
            "positive": positive_texts,
            "negative": negative_texts
        })

    return samples

def build_reranker_evaluator(
    gt_val: GT_DATA_TYPE,
    ax_val: dict[str, list[str]],
    ay_val: dict[str, list[str]],
    claim_db: diskcache.Cache,
) -> SequentialEvaluator:
    logger.info("Building Val Evaluator (Positive + Hard Negatives)...")

    # --- Ax ---
    ax_queries: dict[str, str] = {}
    ax_relevant_docs: dict[str, set[str]] = {}
    for query_id, related in gt_val.items():
        claim = get_claim_from_db(claim_db, query_id, 1)
        if not claim: continue
        unique_qid = f"{query_id}-1"
        if related.Ax:
            ax_queries[unique_qid] = query_instruction + format_claim_to_str(claim)
            ax_relevant_docs[query_id] = set(related.Ax)

    logger.info("Processing Ax samples...")
    ax_samples = build_val_reranking_samples(
        queries=ax_queries,
        relevant_docs=ax_relevant_docs,
        retrieved_pids=ax_val,
        claim_db=claim_db,
        sample_ratio=0.1
    )
    
    ax_evaluator = CrossEncoderRecallEvaluator(
        samples=ax_samples,
        batch_size=8,
        name="Ax_Val",
        at_k=10,
        show_progress_bar=True,
    )

    # --- Ay ---
    ay_queries: dict[str, str] = {}
    ay_relevant_docs: dict[str, set[str]] = {}
    for query_id, related in gt_val.items():
        if not related.Ay: continue
        ay_relevant_docs[query_id] = set(related.Ay)
        claims = get_dict_from_db(claim_db, query_id)
        if not claims: continue
        for claim_num, claim in claims.items():
            if claim_num == 1: continue
            unique_qid = f"{query_id}-{claim_num}"
            ay_queries[unique_qid] = query_instruction + format_claim_to_str(claim)

    logger.info("Processing Ay samples...")
    ay_samples = build_val_reranking_samples(
        queries=ay_queries,
        relevant_docs=ay_relevant_docs,
        retrieved_pids=ay_val,
        claim_db=claim_db,
        sample_ratio=0.1
    )

    ay_evaluator = CrossEncoderRecallEvaluator(
        samples=ay_samples,
        batch_size=8,
        name="Ay_Val",
        at_k=10,
        show_progress_bar=True,
        always_rerank_positives=True
    )

    return SequentialEvaluator([ax_evaluator, ay_evaluator])

# def build_reranker_evaluator(
#     gt_val: GT_DATA_TYPE,
#     claim_db: diskcache.Cache,
#     qdrant_retrieved_pids: dict[str, list[str]]
# ) -> SequentialEvaluator:
#     logger.info("Building Binary Classification Evaluator...")
#
#     ax_queries = {}
#     ax_relevant_docs = {}
#
#     for query_id, related in gt_val.items():
#         claim_text = get_formatted_text_from_db(claim_db, query_id, 1)
#         if not claim_text: continue
#
#         unique_qid = f"{query_id}-1"
#
#         if related.Ax:
#             ax_queries[unique_qid] = claim_text
#             ax_relevant_docs[unique_qid] = set(related.Ax)
#
#     logger.info("Processing Ax samples...")
#     ax_s1, ax_s2, ax_labels = build_reranker_eval_lists(
#         task_to_prompt["Ax"],
#         queries=ax_queries,
#         relevant_docs=ax_relevant_docs,
#         retrieved_pids=qdrant_retrieved_pids,
#         claim_db=claim_db,
#     )
#
#     ax_evaluator = CrossEncoderClassificationEvaluator(
#         sentence_pairs=[[s1, s2] for s1, s2 in zip(ax_s1, ax_s2)],
#         labels=ax_labels,
#         name="Ax_Reranker",
#         show_progress_bar=True,
#         write_csv=True
#     )
#
#     ay_queries = {}
#     ay_relevant_docs = {}
#
#     for query_id, related in gt_val.items():
#         if not related.Ay: continue
#
#         claims = get_dict_from_db(claim_db, query_id)
#         if not claims: continue
#
#         for claim_num, claim_text in claims.items():
#             if claim_num == 1: continue
#
#             unique_qid = f"{query_id}-{claim_num}"
#
#             ay_queries[unique_qid] = claim_text
#             ay_relevant_docs[unique_qid] = set(related.Ay)
#
#     logger.info("Processing Ay samples...")
#     ay_s1, ay_s2, ay_labels = build_reranker_eval_lists(
#         task_to_prompt["Ay"],
#         queries=ay_queries,
#         relevant_docs=ay_relevant_docs,
#         retrieved_pids=qdrant_retrieved_pids,
#         claim_db=claim_db,
#     )
#
#     ay_evaluator = CrossEncoderClassificationEvaluator(
#         sentence_pairs=[[s1, s2] for s1, s2 in zip(ay_s1, ay_s2)],
#         labels=ay_labels,
#         name="Ay_Reranker",
#         show_progress_bar=True,
#         write_csv=True,
#     )
#
#     logger.info("Reranker evaluators built successfully.")
#     return SequentialEvaluator([ax_evaluator, ay_evaluator])

def train_reranker(
    train_parquet: Path,
    val_gt_jsonl: Path,
    val_ax: Path,
    val_ay: Path,
    claim_db_path: Path,
    wandb_project: str,
    wandb_run_name: str,
    model_name: str,
    output_path: str,
    batch_size: int,
    epochs: int,
    eval_steps: int,
    lr: float
):
    max_length = 2048
    model = CrossEncoder(model_name, num_labels=1, max_length=max_length)

    is_master_process = os.environ.get('LOCAL_RANK', '0') == '0'
    if is_master_process:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "model_name": model_name,
                "train_data": str(train_parquet),
                "batch_size": batch_size,
                "epochs": epochs,
                "learning_rate": lr,
            }
        )

    dataset = load_dataset(
        "parquet",
        data_files=str(train_parquet),
        split="train",
    )
    assert isinstance(dataset, Dataset)
    
    evaluator = None
    if is_master_process:
        gt_val = load_gt(val_gt_jsonl)
        claim_db = diskcache.Cache(claim_db_path, readonly=True)
        
        val_ax_df = pd.read_parquet(val_ax)
        val_ax_dict = {
            str(q): list(h)
            for q, h in zip(val_ax_df['qid'], val_ax_df['hit_ids'])
        }
        val_ay_df = pd.read_parquet(val_ay)
        val_ay_dict = {
            str(q): list(h)
            for q, h in zip(val_ay_df['qid'], val_ay_df['hit_ids'])
        }
        evaluator = build_reranker_evaluator(
            gt_val=gt_val,
            ax_val=val_ax_dict,
            ay_val=val_ay_dict,
            claim_db=claim_db,
        )
        claim_db.close()
    
    args = CrossEncoderTrainingArguments(
        output_dir=output_path,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 4,
        learning_rate=lr,
        warmup_ratio=0.1,
        ddp_timeout=60 * 60,
        
        eval_strategy="steps" if evaluator else "no",
        eval_steps=eval_steps if evaluator else None,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=10,
        
        bf16=True,
        
        ddp_find_unused_parameters=False,
        
        # WandB
        report_to="wandb",
        
        load_best_model_at_end=False 
    )

    loss = BinaryCrossEntropyLoss(model=model, pos_weight=torch.tensor(10))
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        evaluator=evaluator,
        loss=loss,
    )
    if is_master_process:
        logger.info(evaluator(model)) # type: ignore
    trainer.train()
    
    model.save(output_path)
