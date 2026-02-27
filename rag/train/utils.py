import uuid
import logging
import torch
import diskcache
import torch
import torch.distributed as dist

from llama_index.core.schema import MetadataMode

from qdrant_client import QdrantClient, models
from sentence_transformers.evaluation import SentenceEvaluator

from ingest.types import ClaimDoc

logger = logging.getLogger(__name__)

def get_dict_from_db(claim_db: diskcache.Cache, key: str) -> dict[int, ClaimDoc]:
    claims_dict = claim_db.get(key)
    if claims_dict is None:
        logger.warning(f"{key} cannot be found")
        return dict()
    assert isinstance(claims_dict, dict)
    return claims_dict

def get_claim_from_db(
    claim_db: diskcache.Cache, 
    patent_id: str, 
    claim_num: int
) -> ClaimDoc | None:
    claims_dict = get_dict_from_db(claim_db, patent_id)
    if not claims_dict:
        return None
    
    claim_data = claims_dict.get(claim_num)
    if not claim_data or not isinstance(claim_data, ClaimDoc):
        logger.warning(f"Cannot find {claim_num} in {patent_id}: {claim_data}")
        return None
    
    return claim_data

# def parse_claims_to_dict(claims: list[ClaimDoc], patent_id: str) -> dict[int, str]:
#     claim_dict: dict[int, str] = {}
#     for claim in claims:
#         claim_num = claim.metadata.get("claim_num") 
#         if isinstance(claim_num, int) and claim_num > 0:
#             claim_dict[claim_num] = claim.text
#         else:
#             logger.warning(f"Invalid claim number {claim_num} in patent {patent_id}.")
#     return claim_dict

def format_claim_to_str(claim: ClaimDoc) -> str:
    doc = claim.to_llamaindx_doc("")
    return doc.get_content(metadata_mode=MetadataMode.EMBED)

def generate_deterministic_uuid(text_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, text_id))

def fetch_existing_ids(client: QdrantClient, collection_name: str) -> set[str]:
    logger.info(f"Fetching all existing point IDs from collection '{collection_name}'...")
    existing_ids: set[str] = set()
    next_offset = None

    if not client.collection_exists(collection_name):
        return existing_ids
    
    while True:
        response, next_offset = client.scroll(
            collection_name=collection_name,
            limit=10000,
            offset=next_offset,
            with_payload=False,
            with_vectors=False,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="publication_date",
                        is_null=False
                    ),
                ]
            ),
        )
        if not response: break
        for point in response:
            existing_ids.add(str(point.id))
        if next_offset is None: break
            
    logger.info(f"Found {len(existing_ids)} existing IDs in Qdrant.")
    return existing_ids

class DDPMetricSyncEvaluator(SentenceEvaluator):
    def __init__(self, local_evaluator: SentenceEvaluator):
        self.local_evaluator = local_evaluator

    def __call__(self, model, output_path: str | None = None, epoch: int = -1, steps: int = -1) -> dict:
        local_metrics = self.local_evaluator(model, output_path, epoch, steps)
        assert isinstance(local_metrics, dict)

        if not dist.is_initialized():
            return local_metrics

        world_size = dist.get_world_size()
        combined_metrics = {}

        for key, value in local_metrics.items():
            if isinstance(value, (int, float)):
                val_tensor = torch.tensor(float(value)).cuda()

                dist.all_reduce(val_tensor, op=dist.ReduceOp.SUM)

                combined_metrics[key] = val_tensor.item() / world_size
            else:
                combined_metrics[key] = value

        return combined_metrics


def maxsim_operator(query_embeddings: torch.Tensor, doc_embeddings: torch.Tensor):
    """
    Args:
        query_embeddings: (Batch_Size, Q_Len, Dim)
        doc_embeddings:   (Batch_Size, D_Len, Dim)
    Returns:
        scores: (Batch_Size, )
    """
    sim_matrix = query_embeddings @ doc_embeddings.transpose(-2, -1)
    
    max_scores_per_query_token = torch.max(sim_matrix, dim=-1).values
    
    total_score = torch.sum(max_scores_per_query_token, dim=-1)
    
    return total_score
