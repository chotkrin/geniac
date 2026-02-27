import logging
import asyncio
from typing import Any, List, Literal
from llama_index.core.base.embeddings.base import BaseEmbedding, Embedding
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class MultiGPUEmbedding(BaseEmbedding):
    pool: dict[Literal['input', 'output', 'processes'], Any]| None = None
    def __init__(
        self,
        model_name: str,
        embed_batch_size: int = 2048,
        max_seq_length: int = 4096,
        **kwargs: Any,
    ):
        super().__init__(
            model_name=model_name,
            embed_batch_size=embed_batch_size,
            **kwargs
        )
        self._model = SentenceTransformer(model_name)
        self._model.max_seq_length = max_seq_length
        
        self.pool = self._model.start_multi_process_pool()
        logger.info(f"Started multi-process pool for '{self.model_name}' on {self.pool} devices.")

    def _get_text_embeddings(self, texts: List[str]) -> List[Embedding]:
        embeddings = self._model.encode(
            texts,
            pool=self.pool,
            batch_size=self.embed_batch_size
        )
        return [embedding.tolist() for embedding in embeddings]

    def _get_text_embedding(self, text: str) -> Embedding:
        return self._get_text_embeddings([text])[0]

    def _get_query_embedding(self, query: str) -> Embedding:
        embedding = self._model.encode(query)
        return embedding.tolist()
        
    async def _aget_query_embedding(self, query: str) -> Embedding:
        return await asyncio.to_thread(self._get_query_embedding, query)

    async def _aget_text_embeddings(self, texts: List[str]) -> List[Embedding]:
        return await asyncio.to_thread(self._get_text_embeddings, texts)

    def stop_workers(self):
        if self.pool:
            logger.info("Stopping multi-process pool...")
            self._model.stop_multi_process_pool(self.pool)
            self.pool = None
