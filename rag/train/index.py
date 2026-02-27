import logging
from typing import Iterable
import diskcache
from ingest.types import ClaimDoc
import train.utils as ut
from pathlib import Path
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from llama_index.core.schema import Document 

from ingest.stage import MultiVectorIngestionStage, SimpleIngestionStage
from train.utils import get_dict_from_db

logger = logging.getLogger(__name__)

def load_docs_from_cache(claim_db_path: Path) -> Iterable[Document]:
    logger.info(f"Opening claim cache at {claim_db_path} for streaming nodes...")
    
    show = True
    with diskcache.Cache(claim_db_path, size_limit=0, readonly=True) as cache:
        for pid in cache.iterkeys():
            patent_id = str(pid)

            claims_dict = get_dict_from_db(cache, patent_id)
            if not claims_dict:
                continue

            if show:
                logger.info(f"Sample:{patent_id}: {claims_dict}")
                show = False
            
            for d in claims_dict.values():
                raw_id = f"{patent_id}"
                uuid = ut.generate_deterministic_uuid(raw_id)
                
                yield d.to_llamaindx_doc(uuid)


def index_claims_to_qdrant(
    model_path: str,
    claim_db_path: Path,
    qdrant_url: str,
    qdrant_collection: str,
    force_recreate: bool = False,
    doc_batch_size: int = 2048,
):

    client = QdrantClient(url=qdrant_url, timeout=120, prefer_grpc=True)
    existing_ids: set[str] = set()
    if force_recreate:
        logger.warning(f"Forcing recreation of collection: {qdrant_collection}")
        client.delete_collection(collection_name=qdrant_collection)
        client.close()
        logger.info(f"Successfully deleted collection {qdrant_collection}")
    else:
        existing_ids = ut.fetch_existing_ids(client, qdrant_collection)

    logger.info(f"Initializing user's IngestionStage with model: {model_path}...")
    ig = SimpleIngestionStage(
        url=qdrant_url,
        collection_name=qdrant_collection,
        embed_model_name=model_path,
        max_seq_length=4096
    )

    docs_generator = load_docs_from_cache(claim_db_path)

    logger.info("Initializing separate Qdrant client for existence checks...")
    
    logger.info(f"Running pipeline...")
    
    batch_docs = []
    for doc in docs_generator:

        if doc.doc_id in existing_ids:
            continue

        batch_docs.append(doc)
        if len(batch_docs) >= doc_batch_size:
            logger.info(f"Embedding {len(batch_docs)} patents.")
            ig.build_index(batch_docs=batch_docs)
            batch_docs = []

    if batch_docs:
        logger.info(f"Embedding final {len(batch_docs)} patents.")
        ig.build_index(batch_docs=batch_docs)

    ig.stop()
    client.create_payload_index(
        collection_name=qdrant_collection,
        field_name="publication_date",
        field_schema=models.PayloadSchemaType.DATETIME
    )
    client.close()

def load_patent_dicts_from_cache(claim_db_path: Path) -> Iterable[tuple[str, dict[int, ClaimDoc]]]:
    logger.info(f"Opening claim cache at {claim_db_path}...")
    
    with diskcache.Cache(claim_db_path, size_limit=0, readonly=True) as cache:
        for pid in cache.iterkeys(reverse=True):
            patent_id = str(pid)
            claims_dict = get_dict_from_db(cache, patent_id)
            
            if claims_dict:
                yield (patent_id, claims_dict)

def index_claims_to_qdrant_v2(
    model_path: str,
    claim_db_path: Path,
    qdrant_url: str,
    qdrant_collection: str,
    force_recreate: bool = False,
    doc_batch_size: int = 64,
    vector_dim: int = 3584
):
    
    logger.info(f"Initializing MultiVectorIngestionStage with model: {model_path}...")
    ig = MultiVectorIngestionStage(
        url=qdrant_url,
        collection_name=qdrant_collection,
        embed_model_name=model_path,
        force_recreate=force_recreate,
        vector_dim=vector_dim,
        batch_size=doc_batch_size
    )

    existing_ids: set[str] = set()
    if not force_recreate:
        try:
            logger.info("Fetching existing IDs to skip duplicates...")
            existing_ids = ut.fetch_existing_ids(ig.client, qdrant_collection)
            logger.info(f"Found {len(existing_ids)} existing documents.")
        except Exception as e:
            logger.warning(f"Could not fetch existing IDs (collection might be empty): {e}")

    patent_generator = load_patent_dicts_from_cache(claim_db_path)

    logger.info(f"Starting ingestion pipeline...")
    
    batch_patents = []
    for pid, claims_dict in patent_generator:
        if not claims_dict:
            continue

        check_uuid = ut.generate_deterministic_uuid(pid)
            
        if check_uuid in existing_ids:
            continue

        batch_patents.append(claims_dict)

        if len(batch_patents) >= doc_batch_size:
            logger.info(f"Encoding and indexing batch of {len(batch_patents)} patents...")
            ig.build_index(batch_patents=batch_patents)
            batch_patents = []

    if batch_patents:
        logger.info(f"Encoding and indexing final {len(batch_patents)} patents...")
        ig.build_index(batch_patents=batch_patents)

    ig.stop()
    logger.info("Ingestion stage finished & resources released.")
