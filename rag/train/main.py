import json
import logging
import argparse

from logging.handlers import RotatingFileHandler
from pathlib import Path

from train.claim_builder import build_claim_database
from train.data_preprocess import load_gt, save_gt, split_gt_data, split_raw_csv
from train.eval import run_evaluation, run_reranker_evaluation
from train.generate_train import generate_train_datapair, mine_and_save_reranker_data, mine_and_save_retrieval, mine_and_save_hsm
from train.index import index_claims_to_qdrant, index_claims_to_qdrant_v2
from train.train import train_retriever, train_reranker

logger = logging.getLogger(__name__)

def init_logger(log_dir: Path):
    class UnpickleableWarningFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return "Removing unpickleable private attribute" not in record.getMessage() and "200" not in record.getMessage()

    log_dir.mkdir(exist_ok=True)
    console_handler = logging.StreamHandler()
    file_handler = RotatingFileHandler(
        log_dir / "train.log", 
        maxBytes=1024*1024*500,
        backupCount=5, 
        encoding='utf-8'
    )

    unpickleable_filter = UnpickleableWarningFilter()
    console_handler.addFilter(unpickleable_filter)
    file_handler.addFilter(unpickleable_filter)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(filename)s:%(lineno)d: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            file_handler,
            console_handler
        ]
    )
    return

def build_doc_claims(
        output_db_path: Path,
        gt_path: str, 
        patent_to_path: Path):
    if gt_path:
        gt = load_gt(Path(gt_path))
    else:
        gt = None

    p2p: dict[str, str] = dict()
    with patent_to_path.open(mode='r', encoding='utf-8') as f:
        p2p = json.load(f)

    build_claim_database(
        gt,
        p2p,
        output_db_path,
    )


def main():
    init_logger(Path("./log"))
    parser = argparse.ArgumentParser(
        description="Data preprocessing pipeline for patent embedding training."
    )
    subparsers = parser.add_subparsers(
        dest="command", 
        required=True, 
        help="Available actions"
    )

    split_parser = subparsers.add_parser(
        "split",
        help="Split the raw GT JSONL file into train/val/test sets."
    )
    split_parser.add_argument(
        "--gt_path",
        type=Path,
        required=True,
        help="Path to the complete raw GT JSONL file to split."
    )
    split_parser.add_argument(
        "--patent_to_path",
        type=Path,
        required=True,
        help="Path to the JSON file mapping patent IDs to XML paths."
    )
    split_parser.add_argument(
        "--strict",
        type=bool,
        default=False,
    )

    build_docs_parser = subparsers.add_parser(
        "build_docs",
        help="Build the docs database from patent XMLs."
    )
    build_docs_parser.add_argument(
        "--output_db_path",
        type=Path,
        required=True,
        help="Path to store the output claim database."
    )
    build_docs_parser.add_argument(
        "--gt_path",
        type=str,
        default="",
        help="Path to the training GT split used to build the DB."
    )
    build_docs_parser.add_argument(
        "--patent_to_path",
        type=Path,
        required=True,
        help="Path to the JSON file mapping patent IDs to XML paths."
    )

    build_pairs_parser = subparsers.add_parser(
        "build_pairs",
        help="Generate training pairs and save them to a Parquet file."
    )
    build_pairs_parser.add_argument(
        "--db_path",
        type=Path,
        required=True,
        help="Path to the existing claim database."
    )
    build_pairs_parser.add_argument(
        "--gt_path",
        type=Path,
        required=True,
        help="Path to the training GT split."
    )
    build_pairs_parser.add_argument(
        "--output_path",
        type=Path,
        required=True,
        help="Output path for the final Parquet file."
    )


    train_parser = subparsers.add_parser(
        "train",
        help="Finetune an embedding model from a Parquet file."
    )
    train_parser.add_argument(
        "--model_name",
        type=str,
        default="BAAI/bge-m3",
        help="Base model to finetune"
    )
    train_parser.add_argument(
        "--train_parquet",
        type=Path,
        required=True,
        help="Path to the `train.parquet` file"
    )
    train_parser.add_argument(
        "--val_gt_jsonl",
        type=Path,
        required=True,
        help="Path to the `gt.jsonl` file"
    )
    train_parser.add_argument(
        "--val_ax",
        type=Path,
        required=True,
    )
    train_parser.add_argument(
        "--val_ay",
        type=Path,
        required=True,
    )
    train_parser.add_argument(
        "--claim_db_path",
        type=Path,
        required=True,
        help="Path to the DiskCache claim database"
    )
    train_parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save the finetuned model"
    )
    train_parser.add_argument(
        "--wandb_project",
        type=str,
        required=True,
        help="W&B project name"
    )
    train_parser.add_argument(
        "--wandb_run_name",
        type=str,
        required=True,
        help="W&B run name"
    )
    train_parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Training batch size"
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs"
    )
    train_parser.add_argument(
        "--eval_steps",
        type=int,
        default=5000,
        help="Run validation and W&B upload every N steps"
    )
    train_parser.add_argument(
        "--triplet_margin",
        type=float,
        default=0.3,
        help="Margin for TripletLoss (default: 0.3)"
    )
    train_parser.add_argument(
        "--type",
        type=str,
        help="HSM or MNR"
    )

    reranker_parser = subparsers.add_parser(
        "train_reranker",
        help="Finetune a Cross-Encoder reranker model."
    )
    reranker_parser.add_argument(
        "--train_parquet",
        type=Path,
        required=True,
        help="Path to the reranker training data (parquet)"
    )
    reranker_parser.add_argument(
        "--val_gt_jsonl",
        type=Path,
        required=True,
        help="Path to the validation ground truth (jsonl)"
    )
    reranker_parser.add_argument(
        "--val_ax",
        type=Path,
        required=True,
    )
    reranker_parser.add_argument(
        "--val_ay",
        type=Path,
        required=True,
    )
    reranker_parser.add_argument(
        "--claim_db_path",
        type=Path,
        required=True,
        help="Path to the DiskCache claim database"
    )
    reranker_parser.add_argument(
        "--wandb_project",
        type=str,
        required=True,
        help="W&B project name"
    )
    reranker_parser.add_argument(
        "--wandb_run_name",
        type=str,
        required=True,
        help="W&B run name"
    )
    reranker_parser.add_argument(
        "--model_name",
        type=str,
        default="BAAI/bge-reranker-v2-m3",
        help="Base Cross-Encoder model to finetune"
    )
    reranker_parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save the finetuned model"
    )
    reranker_parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Training batch size"
    )
    reranker_parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    reranker_parser.add_argument(
        "--eval_steps",
        type=int,
        default=500,
        help="Run validation every N steps"
    )
    reranker_parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Learning rate"
    )

    index_parser = subparsers.add_parser(
        "index",
        help="Embed all claims from claim_db into a Qdrant collection for HNM."
    )
    index_parser.add_argument(
        "--model_path",
        type=Path,
        required=True,
        help="Path to the finetuned sentence model to use for embedding."
    )
    index_parser.add_argument(
        "--claim_db_path",
        type=Path,
        required=True,
        help="Path to the claim database to index."
    )
    index_parser.add_argument(
        "--qdrant_url",
        type=str,
        required=True,
        help="URL of the Qdrant instance."
    )
    index_parser.add_argument(
        "--qdrant_collection",
        type=str,
        required=True,
        help="Name of the Qdrant collection to create/use for the corpus."
    )
    index_parser.add_argument(
        "--force_recreate",
        action="store_true",
        help="If set, delete the collection if it already exists before indexing."
    )
    index_parser.add_argument(
        "--doc_batch_size",
        type=int,
        default=2048,
        help="Batch size for embedding and uploading."
    )

    test_parser = subparsers.add_parser(
        "test",
        help="Run final evaluation on the test set using a finetuned model."
    )
    # test_parser.add_argument(
    #     "--model_path", type=str, required=True,
    #     help="Path to the *finetuned* model folder to evaluate (e.g., ./model-v2)."
    # )
    test_parser.add_argument(
        "--gt_path", type=Path, required=True,
        help="Path to the test GT split (gt_test.jsonl)."
    )
    test_parser.add_argument(
        "--pred_path", type=Path, required=True,
        help="Path to the pred."
    )
    test_parser.add_argument(
        "--jsonl_path", type=Path, default=None,
        help="Path to the bm25 pred."
    )
    # test_parser.add_argument(
    #     "--output_path", type=Path, required=True,
    #     help="Path to save the final test_scores.json file."
    # )

    test_reranker_parser = subparsers.add_parser(
        "test_reranker",
        help="Run final evaluation on the test set using a finetuned CrossEncoder reranker."
    )
    test_reranker_parser.add_argument(
        "--model_path", 
        type=str, 
        required=True,
        help="Path to the finetuned CrossEncoder model folder."
    )
    test_reranker_parser.add_argument(
        "--test_gt_path", 
        type=Path, 
        required=True,
        help="Path to the test Ground Truth (gt_test.jsonl)."
    )
    test_reranker_parser.add_argument(
        "--claim_db_path", 
        type=Path, 
        required=True,
        help="Path to the claim database (DiskCache)."
    )
    test_reranker_parser.add_argument(
        "--retrieval_result_path", 
        type=Path, 
        required=True,
        help="Path to the pre-computed retrieval results parquet (qid, hits)."
    )
    test_reranker_parser.add_argument(
        "--output_path", 
        type=Path, 
        required=True,
        help="Path to save the evaluation results json."
    )
    test_reranker_parser.add_argument(
        "--batch_size", 
        type=int, 
        default=32,
        help="Inference batch size."
    )
    test_reranker_parser.add_argument(
        "--score_threshold", 
        type=float, 
        default=0.05,
        help="Threshold for filtering negative predictions."
    )
    test_reranker_parser.add_argument(
        "--top_k", 
        type=int, 
        default=10,
        help="Top K results to keep for business scoring."
    )
    test_reranker_parser.add_argument(
        "--end_to_end", 
        action="store_true",
        help="If set, strictly use retrieval results (production mode). If not set, inject GT (analysis mode)."
    )

    build_parquet_parser = subparsers.add_parser(
        "build_triplets",
        help="Mine hard negatives and generate triplets (for TripletLoss)."
    )
    build_parquet_parser.add_argument(
        "--type", type=str, required=True,
        help="reranker, hsm, or retrieval."
    )
    build_parquet_parser.add_argument(
        "--model_path", type=str, required=True, 
        help="Path to the finetuned (v1) embedding model for mining."
    )
    build_parquet_parser.add_argument(
        "--qdrant_url", type=str, required=True, 
        help="URL of the Qdrant instance."
    )
    build_parquet_parser.add_argument(
        "--qdrant_collection", type=str, required=True, 
        help="Qdrant collection name of the evaluation corpus."
    )
    build_parquet_parser.add_argument(
        "--gt_train_path", type=Path, required=True, 
        help="Path to 'gt_train.jsonl'."
    )
    build_parquet_parser.add_argument(
        "--claim_db_path", type=Path, required=True, 
        help="Path to the claim database (DiskCache)."
    )
    build_parquet_parser.add_argument(
        "--output_parquet_path", type=Path, required=True, 
        help="Path to save the final 'train_triplets.parquet'."
    )
    build_parquet_parser.add_argument(
        "--mining_top_k", type=int, default=100, 
        help="Top K to retrieve from Qdrant for mining (default: 100)."
    )
    build_parquet_parser.add_argument(
        "--sampling_rate", type=float, required=True
    )
    build_parquet_parser.add_argument(
        "--chunk_size", type=int, default=100_000, 
        help="Chunk size for writing to Parquet (default: 100000)."
    )

    args = parser.parse_args()

    if args.command == "split":
        logger.info(f"Running action 'split' on file: {args.gt_path}")
        split_raw_csv(
            gt_path=args.gt_path,
            patent_to_path=args.patent_to_path,
            strict=args.strict
        )
        logger.info("Split complete.")

    elif args.command == "build_docs":
        logger.info(f"Running action 'build_docs' using GT: {args.gt_path}")
        build_doc_claims(
            output_db_path=args.output_db_path,
            gt_path=args.gt_path,
            patent_to_path=args.patent_to_path
        )
        logger.info("Docs database build complete.")

    elif args.command == "build_pairs":
        logger.info(f"Running action 'build_pairs' using DB: {args.db_path} and GT: {args.gt_path}")
        generate_train_datapair(
            db_path=args.db_path,
            gt_path=args.gt_path,
            output_parquet_path=args.output_path,
        )
        logger.info("Training pairs generation complete.")

    elif args.command == "build_triplets":
        logger.info(f"Running action 'build_triplets' using model: {args.model_path}")

        if args.type == "hsm":
            mine_and_save_hsm(
                model_path=args.model_path,
                qdrant_url=args.qdrant_url,
                qdrant_collection=args.qdrant_collection,
                gt_path=args.gt_train_path,
                claim_db_path=args.claim_db_path,
                output_parquet_path=args.output_parquet_path,
                mining_top_k=args.mining_top_k,
                sampling_rate=args.sampling_rate,
                chunk_size=args.chunk_size
            )
        elif args.type == "reranker":
            mine_and_save_reranker_data(
                model_path=args.model_path,
                qdrant_url=args.qdrant_url,
                qdrant_collection=args.qdrant_collection,
                gt_path=args.gt_train_path,
                claim_db_path=args.claim_db_path,
                output_parquet_path=args.output_parquet_path,
                mining_top_k=args.mining_top_k,
                sampling_rate=args.sampling_rate,
                chunk_size=args.chunk_size
            )
        elif args.type == "retrieval":
            mine_and_save_retrieval(
                model_path=args.model_path,
                qdrant_url=args.qdrant_url,
                qdrant_collection=args.qdrant_collection,
                gt_path=args.gt_train_path,
                claim_db_path=args.claim_db_path,
                output_parquet_path=args.output_parquet_path,
                mining_top_k=args.mining_top_k,
                sampling_rate=args.sampling_rate,
                chunk_size=args.chunk_size
            )

        logger.info("Triplet generation complete.")

    elif args.command == "train":
        train_retriever(
            train_parquet=args.train_parquet,
            val_gt_jsonl=args.val_gt_jsonl,
            val_ax=args.val_ax,
            val_ay=args.val_ay,
            claim_db_path=args.claim_db_path,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
            model_name=args.model_name,
            output_path=args.output_path,
            batch_size=args.batch_size,
            epochs=args.epochs,
            is_hsm=args.type == "HSM",
            triplet_margin=args.triplet_margin,
            eval_steps=args.eval_steps
        )

    elif args.command == "train_reranker":
        train_reranker(
            train_parquet=args.train_parquet,
            val_gt_jsonl=args.val_gt_jsonl,
            val_ax=args.val_ax,
            val_ay=args.val_ay,
            claim_db_path=args.claim_db_path,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
            model_name=args.model_name,
            output_path=args.output_path,
            batch_size=args.batch_size,
            epochs=args.epochs,
            eval_steps=args.eval_steps,
            lr=args.lr
        )

    elif args.command == "index":
        logger.info(f"Running action 'index' on DB: {args.claim_db_path}")
        index_claims_to_qdrant_v2(
            model_path=str(args.model_path),
            claim_db_path=args.claim_db_path,
            qdrant_url=args.qdrant_url,
            qdrant_collection=args.qdrant_collection,
            force_recreate=args.force_recreate,
            doc_batch_size=args.doc_batch_size
        )
        logger.info("Indexing complete.")

    elif args.command == "test":
        
        run_evaluation(
            test_gt_path=args.gt_path,
            val_parquet_path=args.pred_path,
            jsonl_pred_path=args.jsonl_path,
        )

    elif args.command == "test_reranker":
        logger.info(f"Running action 'test_reranker' on model: {args.model_path}")
        
        run_reranker_evaluation(
            model_path=args.model_path,
            gt_path=args.test_gt_path,
            claim_db_path=args.claim_db_path,
            retrieval_result_path=args.retrieval_result_path,
            output_path=args.output_path,
            end_to_end=args.end_to_end,
            score_threshold=args.score_threshold,
            batch_size=args.batch_size,
            top_k=args.top_k
        )
        logger.info(f"Reranker test complete. Results saved to {args.output_path}")

    else:
        logger.error(f"Unknown command: {args.command}")
        parser.print_help()

if __name__ == "__main__":
    main()
