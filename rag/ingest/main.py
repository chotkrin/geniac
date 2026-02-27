import asyncio
import argparse
import logging

from pathlib import Path
from dotenv import load_dotenv
from logging.handlers import RotatingFileHandler
from pprint import pprint

from llama_index.core import Settings
from llama_index.llms.huggingface import HuggingFaceLLM

from ingest.embedding import MultiGPUEmbedding
from ingest.types import AppSettings
from ingest.embedding_patents import embedding_patents
from ingest.eval import eval_pred

logger = logging.getLogger(__name__)

def init_logger(log_dir: Path):
    class UnpickleableWarningFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return "Removing unpickleable private attribute" not in record.getMessage() and "200" not in record.getMessage()
    
    log_dir.mkdir(exist_ok=True)
    console_handler = logging.StreamHandler()
    file_handler = RotatingFileHandler(
        log_dir / "app.log", 
        maxBytes=1024*1024*5,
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


def init_llamaindex(
    hf_model: str,
    hf_embedding_model: str,
    hf_token: str,
    max_new_tokens: int,
    context_window: int,
):
    # Hugging Face LLM/Embedding (env-configurable)
    Settings.num_output = max_new_tokens
    Settings.context_window = context_window
    Settings.llm = HuggingFaceLLM(
        model_name=hf_model,
        tokenizer_name=hf_model,
        tokenizer_kwargs={"token": hf_token} if hf_token else {},
        model_kwargs={"token": hf_token} if hf_token else {},
        generate_kwargs = {
         "do_sample": False,
         "temperature": 1.0,
         "top_p": 1.0,
        },
        context_window=context_window,
    )
    Settings.embed_model = MultiGPUEmbedding(
        hf_embedding_model,
    )

def main() -> None:
    load_dotenv()
    settings = AppSettings()
    pprint(settings)

    init_llamaindex(
        hf_model=settings.hf_model,
        hf_embedding_model=settings.hf_embedding_model,
        hf_token=settings.hf_token,
        max_new_tokens=settings.max_new_tokens,
        context_window=Settings.context_window,
    )

    parser = argparse.ArgumentParser(description="RAG")
    parser.add_argument("--log_dir", default=Path(__file__).parent)

    sub_parsesrs = parser.add_subparsers(dest="command", required=True)
    parser_embedding = sub_parsesrs.add_parser("emb", help="embedding patents")
    parser_embedding.add_argument("--base_dir", required=True, type=Path)
    # parser_embedding.add_argument("--csv_path", default=None, type=Path)
    # parser_embedding.add_argument("--max_patent_num", default=None, type=int)
    # parser_embedding.add_argument("--max_clsf_num", default=20, type=int)

    parser_pred = sub_parsesrs.add_parser("pred", help="test pure vector recall based on ground truth")
    parser_pred.add_argument("--gt_csv", required=True, type=Path)
    parser_pred.add_argument("--base_dir", required=True, type=Path)
    parser_pred.add_argument("--result_path", required=True, type=Path)
    parser_pred.add_argument("--top_k", default=10, type=int)
    parser_pred.add_argument("--max_clsf_num", default=20, type=int)

    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    init_logger(log_dir)

    url = settings.qdrant_api
    embed_model_name = settings.hf_embedding_model
    collection_name = settings.collection

    if args.command == 'emb':
        embedding_patents(
            base_dir=args.base_dir,
            # csv_path=args.csv_path,
            # max_clsf_num=args.max_clsf_num,
            # max_patent_num=args.max_patent_num,
            url=url,
            embed_model_name=embed_model_name,
            collection_name=collection_name
        )
    elif args.command == 'pred':
        asyncio.run(eval_pred(
            gt_csv=args.gt_csv,
            base_dir=args.base_dir,
            url=url,
            collection_name=collection_name,
            max_clsf_num=args.max_clsf_num, 
            result_path=args.result_path,
            top_k=args.top_k
        ))
    else:
        raise NotImplementedError(f"invalid command {args.command}")

if __name__ == "__main__":
    main()
