import logging
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import NodeWithScore
import qdrant_client
import asyncio

from collections import defaultdict

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
# from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker

from qdrant_client.http.models import Filter, FieldCondition, MatchValue

from ingest.stage import ClaimParserStage
from ingest.types import Y, PatentInfo, patent_templates

logger = logging.getLogger(__name__)

class QdrantQueryEngine:
    def __init__(
        self,
        url: str,
        collection_name: str,
        patent_top_k: int,
        max_clsf_num: int,
        # rerank_score_threshold: float,
    ) -> None:
        client = qdrant_client.AsyncQdrantClient(url=url, timeout=120)
        vector_store = QdrantVectorStore(aclient=client, collection_name=collection_name)
        self.index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
        
        self.patent_top_k = patent_top_k
        self.claim_top_k = patent_top_k * 10
        # self.rerank_score_threshold = rerank_score_threshold

        self.query_engine = self.index.as_query_engine()
        # self.reranker = FlagEmbeddingReranker(
        #     model="BAAI/bge-reranker-v2-m3",
        #     top_n=self.claim_top_k # Rerank all cliams
        # )

        self.cp = ClaimParserStage(
            max_clsf_num=max_clsf_num,
            templates=patent_templates,
        )

    async def query(self, question: str) -> str:
        resp = await self.query_engine.aquery(question)
        return str(resp)

    async def _retrieve_and_rerank_claim(self, retriever: BaseRetriever, query: str) -> list[NodeWithScore]:
        retrieved_nodes = await retriever.aretrieve(query)
            
        if not retrieved_nodes:
            return []
            
        # reranked_nodes = await self.reranker.apostprocess_nodes(
        #     retrieved_nodes, 
        #     query_str=query
        # )
        # return reranked_nodes
        return retrieved_nodes

    async def retrieve_similar_patent(self, patent_info: PatentInfo) -> Y:
        input_patent_id: str = patent_info.patent_id

        ## -- do not retrieve itself --
        qdrant_filter = Filter(
            must_not=[
                FieldCondition(key="patent", match=MatchValue(value=input_patent_id))
            ]
        )

        retriever = self.index.as_retriever(
            similarity_top_k=self.claim_top_k,
            vector_store_kwargs={
                "qdrant_filters": qdrant_filter,
                "search_params": {
                    "ef": self.claim_top_k,
                }
            }
        )

        # -- parse patent into claims --
        claims = self.cp.parse_single_patent(patent_info=patent_info)
        claim1_index = -1
        for i, c in enumerate(claims):
            claim_num:int = c.metadata["claim_num"]
            if claim_num == 1:
                claim1_index = i
        if claim1_index == -1:
            logger.error(f"patent {patent_info} doesn't contain claim1")
            return Y()

        # -- find the most similar patents for Ax --
        claim1 = claims.pop(claim1_index)

        claim1_task = self._retrieve_and_rerank_claim(retriever, claim1.text)
        ay_tasks = [self._retrieve_and_rerank_claim(retriever, claim.text) for claim in claims]

        logging.info(f"Searching for {patent_info.patent_id} with {len(ay_tasks) + 1} claims...")
        results = await asyncio.gather(claim1_task, *ay_tasks)
        logging.info(f"All searching for {patent_info.patent_id} are done.")

        claim1_nodes = results[0]
        # -- find the most similar patents for Ax --
        Ax_patent_to_scores : dict[str, float] = defaultdict(float)
        for node in claim1_nodes:
            score = node.get_score(raise_error=True)
            ## -- filter with threshold --
            # if score < self.rerank_score_threshold:
            #     break
            metadata = node.metadata
            patent: str = metadata['patent']
            Ax_patent_to_scores[patent] += score

        # -- find the most similar patents for Ay --
        Ay_patent_to_scores : dict[str, float] = defaultdict(float)

        ay_node_lists = results[1:]

        for nodes in ay_node_lists:
            for node in nodes:
                score = node.get_score(raise_error=True)
                ## -- filter with threshold --
                # if score < self.rerank_score_threshold:
                #     break
                metadata = node.metadata
                patent: str = metadata['patent']
                Ay_patent_to_scores[patent] += score
        
        # -- rank top-K --        
        Ax_sorted_items_desc = sorted(Ax_patent_to_scores.items(), key=lambda item: item[1], reverse=True)
        Ax_top_k_items = Ax_sorted_items_desc[:self.patent_top_k]
        
        Ay_sorted_items_desc = sorted(Ay_patent_to_scores.items(), key=lambda item: item[1], reverse=True)
        Ay_top_k_items = Ay_sorted_items_desc[:self.patent_top_k]

        return Y( 
            Ax=[kv[0] for kv in Ax_top_k_items],
            Ay=[kv[0] for kv in Ay_top_k_items]
        )
                
