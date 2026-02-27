import json
import logging
import qdrant_client

from pathlib import Path
from qdrant_client import models

from ingest.types import ClaimDoc, PatentInfo, patent_templates
from ingest.stage import ClaimParserStage, SimpleIngestionStage
from train.utils import fetch_existing_ids, generate_deterministic_uuid

logger = logging.getLogger(__name__)

def embedding_patents(
    base_dir: Path,
    # max_clsf_num: int,
    # csv_path: Path | None,
    # max_patent_num: int | None,
    url: str,
    embed_model_name: str,
    collection_name: str,
    doc_batch_size: int = 2048,
):
    logger.info("Start embedding patents.")
    client = qdrant_client.QdrantClient(url=url, timeout=120)
    existing_ids = fetch_existing_ids(client, collection_name)
    # result_dir = base_dir / "result"
    patent_file = base_dir / "state" / "patent.json"
    with patent_file.open(mode='r', encoding='utf-8') as f:
        p2p: dict[str, str] = json.load(f)
    
    # sm = EmbeddingStateManager(
    #     state_dir=state_dir,
    #     result_dir=result_dir,
    #     patent_filter=filter_condition(csv_path=csv_path, max_patent_num=max_patent_num),
    # )
    ig = SimpleIngestionStage(
        url=url,
        collection_name=collection_name,
        embed_model_name=embed_model_name,
        max_seq_length=4096
    )
    cp = ClaimParserStage(
        # max_clsf_num=max_clsf_num,
        templates=patent_templates,
    )

    # patents = sm.load_state()
    batch_docs = []
    skip_count = 0
    for pid, ppath in p2p.items():
        if generate_deterministic_uuid(pid) in existing_ids:
            skip_count += 1
            continue

        claims = cp.parse_single_patent(
            patent_info=PatentInfo(text_src=Path(ppath) / "text.txt", patent_id=pid),
        )
        if not claims:
            logger.warning(f"Missing claims for {pid}, skipping.")
            continue

        # docs = [Document(text=c.text, metadata=c.metadata) for c in claims]
        claim1: ClaimDoc | None = None
        for claim in claims:
            claim_num = claim.metadata.claim_num
            if claim_num == 1:
                claim1 = claim
                break
        if claim1 is None:
            logger.warning(f"{pid} doesn't have claim1.")
            continue

        deterministic_uuid = generate_deterministic_uuid(pid)
        
        doc = claim1.to_llamaindx_doc(deterministic_uuid)
        batch_docs.append(doc)
        if len(batch_docs) < doc_batch_size:
            continue

        logger.info(f"Embedding {len(batch_docs)} patents.")
        ig.build_index(batch_docs=batch_docs)
        batch_docs = []

    logger.info(f"Skip {skip_count} docs.")

    if batch_docs:
        logger.info(f"Embedding final {len(batch_docs)} patents.")
        ig.build_index(batch_docs=batch_docs)
    ig.stop()

    client.create_payload_index(
        collection_name=collection_name,
        field_name="publication_date",
        field_schema=models.PayloadSchemaType.DATETIME
    )
    client.close()
    
