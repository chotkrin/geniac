from datetime import datetime
import logging
import random
from typing import Iterable, Literal, cast
import diskcache
import pyarrow as pa
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path

from qdrant_client import QdrantClient, models 
from sentence_transformers import SentenceTransformer
from train.utils import format_claim_to_str, generate_deterministic_uuid, get_dict_from_db, get_claim_from_db
from train.data_preprocess import load_gt
from train.types import FORMAT_FN, GT_DATA_TYPE, MULTI_FORMAT_FN, MiningConfigV1, MiningConfigV2, MultiVecQueryContext, QueryContext, task_to_prompt

logger = logging.getLogger(__name__)

# MultipleNegativesRankingLoss doesn't need label
SCHEMA = pa.schema([
    pa.field('text_1', pa.string()),
    pa.field('text_2', pa.string())
])
SCHEMA_HSM = pa.schema([
    pa.field('query', pa.string()),
    pa.field('positive', pa.string()),
    pa.field('negative', pa.string())
])
SCHEMA_RERANK = pa.schema([
    pa.field('query', pa.string()),
    pa.field('document', pa.string()),
    pa.field('label', pa.float32())
])
SCHEMA_RETRIEVAL_V1 = pa.schema([
    pa.field('qid', pa.string()),             # Query ID: "PatentID-ClaimNum"
    pa.field('hit_ids', pa.list_(pa.string())),   # hit_ids: ["Patent1-1", "Patent2-1", ...]
    pa.field('hit_scores', pa.list_(pa.float64())),   # hit_ids: ["Patent1-1", "Patent2-1", ...]
    pa.field('similarity', pa.list_(pa.list_(pa.float64())))
])
SCHEMA_RETRIEVAL_V2 = pa.schema([
    pa.field('qid', pa.string()),             # Query ID: "PatentID-ClaimNum"
    pa.field('hit_ids', pa.list_(pa.string())),   # hit_ids: ["Patent1-1", "Patent2-1", ...]
    pa.field('hit_scores', pa.list_(pa.float64())),   # hit_ids: ["Patent1-1", "Patent2-1", ...]
])

def _generate_query_contexts(
    gt_train: GT_DATA_TYPE, 
    claim_db: diskcache.Cache,
) -> Iterable[QueryContext]:
    logger.info("Starting query context generator...")
    logger.info(f"Train {len(gt_train)}")
    valid = 0
    total = 0

    for query_pid, related in gt_train.items():
        anchor_claims_dict = get_dict_from_db(claim_db, query_pid)
        if not anchor_claims_dict:
            logger.warning(f"miss dict {query_pid}")
            continue

        ax_positive_pids: set[str] = set(related.Ax)
        ay_positive_pids: set[str] = set(related.Ay)


        valid_claim = 0
        for anchor_claim_num in anchor_claims_dict.keys():
            total += 1
            # if total % 100 == 0:
            #     logger.info(f"total {total}")
            #     logger.info(f"valid {valid}")
            anchor_doc = get_claim_from_db(
                claim_db, query_pid, anchor_claim_num
            )
            if not anchor_doc:
                logger.warning(f"miss doc {query_pid}-{anchor_claim_num}")
                continue

            positive_pids: set[str]
            task_type: Literal["Ax", "Ay"]

            if anchor_claim_num == 1:
                positive_pids = ax_positive_pids
                task_type = "Ax"
            else:
                positive_pids = ay_positive_pids
                task_type = "Ay"

            date = anchor_doc.metadata.publication_date
            if not date:
                logger.warning(f"{query_pid}'s publication_date is empty")
                continue

            valid_claim += 1
            if valid_claim == 100:
                break
            valid += 1
            yield QueryContext(
                task_type=task_type,
                anchor_text=format_claim_to_str(anchor_doc),
                positive_pids=positive_pids,
                query_pid=query_pid,
                query_date=datetime.strptime(date, "%Y-%m-%d"),
                query_claim_num=anchor_claim_num
            )

def _generate_multivec_query_contexts(
    gt_train: GT_DATA_TYPE, 
    claim_db: diskcache.Cache,
) -> Iterable[MultiVecQueryContext]:
    logger.info("Starting multivec query context generator...")
    
    for query_pid, related in gt_train.items():
        anchor_claims_dict = get_dict_from_db(claim_db, query_pid)
        if not anchor_claims_dict:
            continue

        ax_positive_pids: set[str] = set(related.Ax)
        ay_positive_pids: set[str] = set(related.Ay)

        anchor_doc = get_claim_from_db(
            claim_db, query_pid, 1
        )
        if not anchor_doc:
            continue

        date = anchor_doc.metadata.publication_date
        if not date:
            logger.warning(f"{query_pid}'s publication_date is empty")
            continue
        query_date=datetime.strptime(date, "%Y-%m-%d")

        positive_pids: set[str]
        task_type: Literal["Ax", "Ay"]
        
        if ax_positive_pids:
            positive_pids = ax_positive_pids
            task_type = "Ax"
            yield MultiVecQueryContext(
                task_type=task_type,
                anchor_texts=[format_claim_to_str(anchor_doc)],
                positive_pids=positive_pids,
                query_pid=query_pid,
                query_date=query_date
            )
        if ay_positive_pids:
            positive_pids = ay_positive_pids
            task_type = "Ay"
            sorted_claim_nums = sorted([k for k in anchor_claims_dict.keys() if k > 1])

            ay_claim_texts = []
            for c_num in sorted_claim_nums:
                doc = anchor_claims_dict[c_num]
                text = format_claim_to_str(doc)
                if text:
                    ay_claim_texts.append(text)

            if ay_claim_texts:
                yield MultiVecQueryContext(
                    task_type="Ay",
                    anchor_texts=ay_claim_texts, # [C2, C3, ...]
                    positive_pids=set(related.Ay),
                    query_pid=query_pid,
                    query_date=query_date,
                )



def _write_chunk(writer: pq.ParquetWriter, pairs_chunk: list[tuple[str, str]]):
    if not pairs_chunk:
        return
        
    data_dict = {
        'text_1': [p[0] for p in pairs_chunk],
        'text_2': [p[1] for p in pairs_chunk]
    }
    table = pa.Table.from_pydict(data_dict, schema=SCHEMA)
    writer.write_table(table)
    pairs_chunk.clear()

def _write_chunk_hsm(writer: pq.ParquetWriter, triplets_chunk: list[tuple[str, str, str]]):
    if not triplets_chunk:
        return
    data_dict: dict[str, list[str]] = {
        'query': [t[0] for t in triplets_chunk],
        'positive': [t[1] for t in triplets_chunk],
        'negative': [t[2] for t in triplets_chunk]
    }
    table: pa.Table = pa.Table.from_pydict(data_dict, schema=SCHEMA_HSM)
    writer.write_table(table)
    triplets_chunk.clear()

def _write_chunk_rerank(writer: pq.ParquetWriter, triplets_chunk: list[tuple[str, str, float]]):
    if not triplets_chunk:
        return
    data_dict: dict[str, list[str | float]] = {
        'query': [t[0] for t in triplets_chunk],
        'document': [t[1] for t in triplets_chunk],
        'label': [t[2] for t in triplets_chunk]
    }
    table: pa.Table = pa.Table.from_pydict(data_dict, schema=SCHEMA_RERANK)
    writer.write_table(table)
    triplets_chunk.clear()

def _write_chunk_retrieval_v1(writer: pq.ParquetWriter, data_chunk: list[tuple]):
    if not data_chunk:
        return
    data_dict: dict[str, list[str | float]] = {
        'qid': [t[0] for t in data_chunk],
        'hit_ids': [t[1] for t in data_chunk],
        'hit_scores': [t[2] for t in data_chunk],
        'similarity': [t[3] for t in data_chunk],
    }
    table: pa.Table = pa.Table.from_pydict(data_dict, schema=SCHEMA_RETRIEVAL_V1)
    writer.write_table(table)
    data_chunk.clear()

def _write_chunk_retrieval_v2(writer: pq.ParquetWriter, data_chunk: list[tuple]):
    if not data_chunk:
        return
    data_dict: dict[str, list[str | float]] = {
        'qid': [t[0] for t in data_chunk],
        'hit_ids': [t[1] for t in data_chunk],
        'hit_scores': [t[2] for t in data_chunk],
    }
    table: pa.Table = pa.Table.from_pydict(data_dict, schema=SCHEMA_RETRIEVAL_V2)
    writer.write_table(table)
    data_chunk.clear()

def _format_results_hsm(
    context: QueryContext,
    claim_db: diskcache.Cache, 
    pos_pid_vector: dict[str, np.ndarray],
    neg_examples: list[tuple[str, float, np.ndarray]]
) -> list[tuple[str, str, str]]:
    results: list[tuple[str, str, str]] = []

    for p_pid in context.positive_pids:
        p_vec = pos_pid_vector.get(p_pid)
        if p_vec is None:
            logger.warning(f"{context.query_pid} missing positive pid: {p_pid}")
            continue
        positive_claim = get_claim_from_db(claim_db, p_pid, 1)
        if positive_claim:
            for n_pid, n_score, n_vector in neg_examples:
                sim_score = np.dot(n_vector, p_vec)
                if n_score < 0.3 or sim_score > 0.8:
                    continue
                n_doc = get_claim_from_db(claim_db, n_pid, 1)
                if n_doc:
                    results.append((context.anchor_text, format_claim_to_str(positive_claim), format_claim_to_str(n_doc)))
    
    return results

def _format_results_reranker(
    context: QueryContext, 
    claim_db: diskcache.Cache, 
    pos_pid_vector: dict[str, np.ndarray],
    top_examples: list[tuple[str, float, np.ndarray]]
) -> list[tuple[str, str, float]]:
    results: list[tuple[str, str, float]]= []

    prompt = task_to_prompt[context.task_type]
    anchor_text = f"{prompt}:{context.anchor_text}"

    valid_positives: list[str] = []
    for p_pid in context.positive_pids:
        positive_claim = get_claim_from_db(claim_db, p_pid, 1)
        if not positive_claim:
            logger.warning(f"Can't get positive claim {p_pid}")
            continue
        valid_positives.append(format_claim_to_str(positive_claim))
    
    for pos_text in valid_positives:
        results.append((anchor_text, pos_text, 1.0))
        # logger.info(f"insert positive {context.query_pid}")
    
    if not valid_positives:
        # logger.warning(f"Empty positives {context.query_pid}-{context.query_claim_num}")
        return []

    for n_pid, n_score, n_vec in top_examples:
        n_doc = get_claim_from_db(claim_db, n_pid, 1)
        if not n_doc: continue
        results.append((anchor_text,format_claim_to_str(n_doc), 0.0))
            
    return results

def _format_results_retrieval_v2(
    context: MultiVecQueryContext, 
    _ : diskcache.Cache, 
    top_examples: list[tuple[str, float]]
) -> list[tuple]:
    qid = f"{context.query_pid}-{context.task_type}"
    return [(qid, [h[0] for h in top_examples], [h[1] for h in top_examples])]

def _format_results_retrieval(
    context: QueryContext, 
    _ : diskcache.Cache, 
    pos_pid_vector: dict[str, np.ndarray],
    top_examples: list[tuple[str, float, np.ndarray]]
) -> list[tuple]:
    if not pos_pid_vector:
        return []

    qid = f"{context.query_pid}-{context.query_claim_num}"
    neg_matrix = np.stack([h[2] for h in top_examples])

    valid_pos_pids = []
    pos_vec_list = []

    for pid in context.positive_pids:
        if pid in pos_pid_vector:
            valid_pos_pids.append(pid)
            pos_vec_list.append(pos_pid_vector[pid])

    # Stack positive vectors -> Shape: (N_pos, Dim)
    pos_matrix = np.stack(pos_vec_list)
    pos_neg_sim_matrix = np.dot(pos_matrix, neg_matrix.T)

    return [(qid, [h[0] for h in top_examples], [h[1] for h in top_examples], pos_neg_sim_matrix.tolist())]
    # return [(qid, [h[0] for h in top_examples], [h[1] for h in top_examples])]

def _process_batch(
    batch_of_contexts: list[QueryContext],
    model: SentenceTransformer,
    pool: dict,
    filter_positive: bool,
    client: QdrantClient,
    qdrant_collection: str,
    mining_top_k: int,
    claim_db: diskcache.Cache,
    output_buffer: list[tuple],
    formatter_fn: FORMAT_FN
):
    texts_to_embed = [ctx.anchor_text for ctx in batch_of_contexts]
    query_vectors = model.encode(
        texts_to_embed,
        show_progress_bar=False,
        normalize_embeddings=True,
        batch_size=200,
        pool=pool,
    )

    # all_positive_pids = set()
    # for ctx in batch_of_contexts:
    #     all_positive_pids.update([generate_deterministic_uuid(pid) for pid in ctx.positive_pids])
    
    # pos_uuid_to_vec: dict[str, np.ndarray] = {}
    # if all_positive_pids:
    #     try:
    #         pos_points = client.retrieve(
    #             collection_name=qdrant_collection,
    #             ids=list(all_positive_pids),
    #             with_vectors=["c1"],
    #             with_payload=False
    #         )
    #
    #         for p in pos_points:
    #             if p.vector:
    #                 assert isinstance(p.vector, dict) and "c1" in p.vector
    #                 pos_uuid_to_vec[str(p.id)] = np.array(p.vector["c1"], dtype=np.float64)
    #     except Exception as e:
    #         logger.error(f"Failed to retrieve positive vectors: {e}")

    query_requests: list[models.QueryRequest] = []
    for context, q_vec in zip(batch_of_contexts, query_vectors):
        must_not_pids = {context.query_pid}
        if filter_positive:
            must_not_pids = context.positive_pids | must_not_pids
        sr = models.QueryRequest(
            query=q_vec.tolist(),
            limit=mining_top_k,
            using="c1",
            filter=models.Filter(
                must_not=[
                    models.FieldCondition(key="patent", match=models.MatchAny(any=list(must_not_pids))),
                ],
                must=[
                    models.FieldCondition(
                        key="publication_date", 
                        range=models.DatetimeRange(
                            lte=context.query_date,
                        )
                    )
                ]
            ),
            with_payload=["patent"],
            # with_vector=["c1"]
        )
        query_requests.append(sr)

    logger.info(f"Searching for {len(query_requests)} requests...")
    try:
        batch_query_results = client.query_batch_points(
            collection_name=qdrant_collection,
            requests=query_requests
        )
    except Exception as e:
        logger.error(f"Qdrant batch search failed for {len(batch_of_contexts)} queries: {e}")
        return

    assert len(batch_of_contexts) == len(batch_query_results)

    # for context, query_resp, query_vector in zip(batch_of_contexts, batch_query_results, query_vectors):
    for context, query_resp in zip(batch_of_contexts, batch_query_results):
        top_examples: list[tuple[str, float, np.ndarray]] = []
        for hit in query_resp.points:
            if hit.payload:
            # if (hit.payload and 
            #     hit.vector and 
            #     isinstance(hit.vector, dict) and 
            #     "c1" in hit.vector):
                
                # target_vec = hit.vector["c1"]
                # vec_np = np.array(target_vec, dtype=np.float64)
                vec_np = np.array([], dtype=np.float64)
                
                # if vec_np.ndim == 1 and vec_np.size > 0:
                    # top_examples.append((hit.payload["patent"], hit.score, vec_np))
                # else:
                #     logger.warning(f"Hit {hit.id} has invalid vector shape: {vec_np.shape}")
                top_examples.append((hit.payload["patent"], hit.score, vec_np))
            else:
                if not hit.payload:
                     logger.warning(f"Hit with empty payload for {context.query_pid}")

        if not top_examples:
            logger.warning(f"{context.query_pid}-{context.query_claim_num} doesn't have negative examples.")
            continue 
        if len(top_examples) != mining_top_k:
            logger.warning(f"{context.query_pid}-{context.query_claim_num} want to mine {mining_top_k} but actually {len(top_examples)}.")
            continue 

        current_pos_vectors: dict[str, np.ndarray] = {}
        # for pid in context.positive_pids:
        #     uuid = generate_deterministic_uuid(pid)
        #     if uuid in pos_uuid_to_vec:
        #         current_pos_vectors[pid] = pos_uuid_to_vec[uuid]

        new_rows = formatter_fn(context, claim_db, current_pos_vectors, top_examples)
        output_buffer.extend(new_rows)

def _process_batch_multivec(
    batch_of_contexts: list[MultiVecQueryContext],
    model: SentenceTransformer,
    pool: dict,
    filter_positive: bool,
    client: QdrantClient,
    qdrant_collection: str,
    mining_top_k: int,
    claim_db: diskcache.Cache,
    output_buffer: list[tuple],
    formatter_fn: MULTI_FORMAT_FN,
    gate_field_name: str = "c1",
    multi_vector_field: str = "claims_multi"
):
    # --- Flatten Encoding ---
    all_texts = []
    query_lengths = []

    for ctx in batch_of_contexts:
        claims = ctx.anchor_texts
        all_texts.extend(claims)
        query_lengths.append(len(claims))

    if not all_texts:
        return

    # shape: (Total_Claims, 1024)
    all_embeddings = model.encode(
        all_texts,
        show_progress_bar=False,
        normalize_embeddings=True,
        batch_size=256,
        pool=pool,
    )

    query_requests: list[models.QueryRequest] = []
    current_idx = 0
    for i, context in enumerate(batch_of_contexts):
        length = query_lengths[i]
        # Unflatten
        # shape: (N_claims, 1024)
        q_vecs = all_embeddings[current_idx : current_idx + length]
        current_idx += length

        # Qdrant Multi-Vector: List[List[float]]
        if context.task_type == 'Ax':
            assert len(q_vecs) == 1, f"{context.query_pid} Ax task encodes more than 1 vector"
            gate_query_vec = q_vecs[0].tolist()
        else:
            gate_query_vec = np.mean(q_vecs, axis=0).tolist()

        rerank_query_vecs = q_vecs.tolist()

        must_not_pids = {context.query_pid}
        if filter_positive:
            must_not_pids = must_not_pids | set(context.positive_pids)

        filter_conditions = models.Filter(
            must_not=[
                models.FieldCondition(
                    key="patent", 
                    match=models.MatchAny(any=list(must_not_pids))
                ),
            ],
            must=[
                models.FieldCondition(
                    key="publication_date", 
                    range=models.DatetimeRange(
                        lte=context.query_date,
                    )
                )
            ]
        )

        prefetch_req = models.Prefetch(
            query=gate_query_vec,
            using=gate_field_name,
            limit=mining_top_k * 1,
            filter=filter_conditions 
        )

        sr = models.QueryRequest(
            prefetch=[prefetch_req],
            query=rerank_query_vecs,
            using=multi_vector_field,
            limit=mining_top_k,
            with_payload=["patent"],
        )
        query_requests.append(sr)

    logger.info(f"Searching for {len(query_requests)} requests (Multi-Vector)...")
    try:
        batch_query_results = client.query_batch_points(
            collection_name=qdrant_collection,
            requests=query_requests
        ) 
    except Exception as e:
        logger.error(f"Qdrant batch search failed: {e}")
        return

    for context, query_resp in zip(batch_of_contexts, batch_query_results):
        top_examples: list[tuple[str, float]] = []
        
        for hit in query_resp.points:
            if hit.payload and "patent" in hit.payload:
                top_examples.append((hit.payload["patent"], hit.score))
            else:
                # Fallback to ID if payload missing
                top_examples.append((str(hit.id), hit.score))

        if not top_examples:
            continue

        new_rows = formatter_fn(context, claim_db, top_examples)
        output_buffer.extend(new_rows)

def _mine_and_save(
    config: MiningConfigV1 | MiningConfigV2,
    model_path: str,
    qdrant_url: str,
    qdrant_collection: str,
    gt_path: Path,
    claim_db_path: Path,
    output_parquet_path: Path,
    mining_top_k: int,
    chunk_size: int,
    sampling_rate: float,
    search_batch_size: int = 1024,
):
    logger.info(f"Loading Model from {model_path}...")
    # model = SentenceTransformer(model_path)
    model = SentenceTransformer(model_path, device='cpu')
    pool = model.start_multi_process_pool()
    
    logger.info(f"Connecting to Qdrant at {qdrant_url}...")
    client = QdrantClient(url=qdrant_url, timeout=300)
    
    logger.info(f"Loading Claim DB from {claim_db_path}...")
    claim_db = diskcache.Cache(
            claim_db_path,
            size_limit=0,
            cull_limit=0,
            sqlite_cache_size=2**32,
            sqlite_mmap_size=2**34,
            readonly=True)
    
    logger.info(f"Loading Train GT from {gt_path}...")
    gt_train = load_gt(gt_path)
    all_query_pids = list(gt_train.keys())
    
    random.seed(search_batch_size)
    selected_pids = set(random.sample(all_query_pids, int(sampling_rate * len(all_query_pids))))
    # selected_pids = all_query_pids[:sample_num]
    gt_train = {k: v for k, v in gt_train.items() if k in selected_pids}

    data_buffer: list[tuple] = []
    total_records = 0
    
    batch_of_contexts: list[MultiVecQueryContext | QueryContext] = []
    v2 = isinstance(config, MiningConfigV2)
    if v2:
        query_generator = _generate_multivec_query_contexts
    else:
        query_generator = _generate_query_contexts

    logger.info(f"Starting mining loop. Output: {output_parquet_path}")

    with pq.ParquetWriter(output_parquet_path, config.schema, compression='snappy') as writer:
        
        for context in query_generator(gt_train, claim_db):
            # if len(batch_of_contexts) % 100 == 0:
            #     logger.info(f"batch {len(batch_of_contexts)} {search_batch_size}")
            batch_of_contexts.append(context)
            
            if len(batch_of_contexts) >= search_batch_size:
                logger.info(f"Processing batch of {len(batch_of_contexts)} queries...")
                if v2:
                    _process_batch_multivec(
                        batch_of_contexts=cast(list[MultiVecQueryContext], batch_of_contexts),
                        model=model,
                        pool=pool,
                        filter_positive=config.filter_positive,
                        client=client,
                        qdrant_collection=qdrant_collection,
                        mining_top_k=mining_top_k,
                        claim_db=claim_db,
                        output_buffer=data_buffer,
                        formatter_fn=config.result_formatter_fn
                    )
                else:
                    _process_batch(
                        batch_of_contexts=cast(list[QueryContext], batch_of_contexts),
                        model=model,
                        pool=pool,
                        filter_positive=config.filter_positive,
                        client=client,
                        qdrant_collection=qdrant_collection,
                        mining_top_k=mining_top_k,
                        claim_db=claim_db,
                        output_buffer=data_buffer,
                        formatter_fn=config.result_formatter_fn
                    )
                batch_of_contexts.clear()

            if len(data_buffer) >= chunk_size:
                total_records += len(data_buffer)
                config.writer_fn(writer, data_buffer)
                data_buffer.clear()

        if batch_of_contexts:
            logger.info(f"Processing final batch of {len(batch_of_contexts)} queries...")
            if v2:
                _process_batch_multivec(
                    batch_of_contexts=cast(list[MultiVecQueryContext], batch_of_contexts),
                    model=model,
                    pool=pool,
                    filter_positive=config.filter_positive,
                    client=client,
                    qdrant_collection=qdrant_collection,
                    mining_top_k=mining_top_k,
                    claim_db=claim_db,
                    output_buffer=data_buffer,
                    formatter_fn=config.result_formatter_fn
                )
            else:
                _process_batch(
                    batch_of_contexts=cast(list[QueryContext], batch_of_contexts),
                    model=model,
                    pool=pool,
                    filter_positive=config.filter_positive,
                    client=client,
                    qdrant_collection=qdrant_collection,
                    mining_top_k=mining_top_k,
                    claim_db=claim_db,
                    output_buffer=data_buffer,
                    formatter_fn=config.result_formatter_fn
                )
        
        if data_buffer:
            total_records += len(data_buffer)
            config.writer_fn(writer, data_buffer)
            data_buffer.clear()

    claim_db.close()
    model.stop_multi_process_pool(pool)
    logger.info(f"--- Mining complete ---")
    logger.info(f"Total {total_records} records written to {output_parquet_path}")

def mine_and_save_hsm(
    model_path: str,
    qdrant_url: str,
    qdrant_collection: str,
    gt_path: Path,
    claim_db_path: Path,
    output_parquet_path: Path,
    mining_top_k: int,
    chunk_size: int,
    sampling_rate: float,
    search_batch_size: int = 256,
):
    config = MiningConfigV1(
        schema=SCHEMA_HSM,
        writer_fn=_write_chunk_hsm,
        result_formatter_fn=_format_results_hsm,
        filter_positive=True,
    )
    
    _mine_and_save(
        config=config,
        model_path=model_path,
        qdrant_url=qdrant_url,
        qdrant_collection=qdrant_collection,
        gt_path=gt_path,
        claim_db_path=claim_db_path,
        output_parquet_path=output_parquet_path,
        mining_top_k=mining_top_k,
        chunk_size=chunk_size,
        sampling_rate=sampling_rate,
        search_batch_size=search_batch_size
    )

def mine_and_save_reranker_data(
    model_path: str,
    qdrant_url: str,
    qdrant_collection: str,
    gt_path: Path,
    claim_db_path: Path,
    output_parquet_path: Path,
    mining_top_k: int,
    chunk_size: int,
    sampling_rate: float,
    search_batch_size: int = 256,
):
    config = MiningConfigV1(
        schema=SCHEMA_RERANK,
        filter_positive=True,
        writer_fn=_write_chunk_rerank,
        result_formatter_fn=_format_results_reranker
    )
    
    _mine_and_save(
        config=config,
        model_path=model_path,
        qdrant_url=qdrant_url,
        qdrant_collection=qdrant_collection,
        gt_path=gt_path,
        claim_db_path=claim_db_path,
        output_parquet_path=output_parquet_path,
        mining_top_k=mining_top_k,
        chunk_size=chunk_size,
        sampling_rate=sampling_rate,
        search_batch_size=search_batch_size
    )


def mine_and_save_retrieval(
    model_path: str,
    qdrant_url: str,
    qdrant_collection: str,
    gt_path: Path,
    claim_db_path: Path,
    output_parquet_path: Path,
    mining_top_k: int,
    chunk_size: int,
    sampling_rate: float,
    search_batch_size: int = 128,
):
    config = MiningConfigV2(
        schema=SCHEMA_RETRIEVAL_V2,
        filter_positive=True,
        writer_fn=_write_chunk_retrieval_v2,
        result_formatter_fn=_format_results_retrieval_v2
    )
    # config = MiningConfigV1(
    #     schema=SCHEMA_RETRIEVAL_V1,
    #     filter_positive=False,
    #     writer_fn=_write_chunk_retrieval,
    #     result_formatter_fn=_format_results_retrieval
    # )
    
    _mine_and_save(
        config=config,
        model_path=model_path,
        qdrant_url=qdrant_url,
        qdrant_collection=qdrant_collection,
        gt_path=gt_path,
        claim_db_path=claim_db_path,
        output_parquet_path=output_parquet_path,
        mining_top_k=mining_top_k,
        chunk_size=chunk_size,
        sampling_rate=sampling_rate,
        search_batch_size=search_batch_size
    )

def generate_train_datapair(
        db_path: Path,
        gt_path: Path, 
        output_parquet_path: Path, 
        chunk_size: int = 10000,
    ):
    logger.info(f"Opening claim_db cache from {db_path}...")
    claim_db = diskcache.Cache(db_path)

    gt_train: GT_DATA_TYPE = load_gt(gt_path)
    
    pairs_chunk: list[tuple[str, str]] = []
    total_pairs = 0

    with pq.ParquetWriter(output_parquet_path, SCHEMA, compression='snappy') as writer:
        
        for patent_id, related in gt_train.items():
            
            anchor_claims_dict = get_dict_from_db(claim_db, patent_id)
            if not anchor_claims_dict:
                continue

            anchor_c1 = anchor_claims_dict.get(1)
            if anchor_c1 is None:
                logger.error(f"{patent_id}'s claim 1 is missed.")
                continue

            # --- C1 -> Cj ---
            for ax_patent_id in related.Ax:
                positive_dict = get_dict_from_db(claim_db, ax_patent_id)
                if not positive_dict:
                    continue
                for positive_cj in positive_dict.values():
                    pairs_chunk.append((format_claim_to_str(anchor_c1), format_claim_to_str(positive_cj)))

            # --- Ci -> Cj ---
            for ay_patent_id in related.Ay:
                positive_dict = get_dict_from_db(claim_db, ay_patent_id)
                if not positive_dict:
                    continue
                for v in anchor_claims_dict.values():
                    for positive_cj in positive_dict.values():
                        pairs_chunk.append((format_claim_to_str(v), format_claim_to_str(positive_cj)))
            # # --- C1 -> C1 ---
            # for ax_patent_id in related.Ax:
            #     positive_c1 = get_claim_from_db(claim_db, ax_patent_id, 1)
            #     if not positive_c1:
            #         continue
            #     pairs_chunk.append((format_claim_to_str(anchor_c1), format_claim_to_str(positive_c1)))

            # # --- Ci -> C1 ---
            # for ay_patent_id in related.Ay:
            #     positive_c1 = get_claim_from_db(claim_db, ay_patent_id, 1)
            #     if not positive_c1:
            #         continue
            #     for k, v in anchor_claims_dict.items():
            #         if k != 1:
            #             pairs_chunk.append((format_claim_to_str(v), format_claim_to_str(positive_c1)))
            #
            # # --- C1 -> Ci ---
            # for k, v in anchor_claims_dict.items():
            #     if k != 1:
            #         pairs_chunk.append((format_claim_to_str(anchor_c1), format_claim_to_str(v)))
            
            if len(pairs_chunk) >= chunk_size:
                total_pairs += len(pairs_chunk)
                _write_chunk(writer, pairs_chunk)
        
        if pairs_chunk:
            total_pairs += len(pairs_chunk)
            _write_chunk(writer, pairs_chunk)

    claim_db.close()
    logger.info(f"{total_pairs} pairs insert into {output_parquet_path}")

