from dataclasses import asdict
import logging
import csv
import lxml.etree as ET
from numpy import ndarray
import qdrant_client

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import Document 
from llama_index.vector_stores.qdrant import QdrantVectorStore

from pathlib import Path
from typing import Callable

import torch

from ingest.state_manager import EmbeddingStateManager
from ingest.types import ClaimDoc, ClaimMetadata, PatentInfo, PatentTemplate
from ingest.utils import standardize_date
from ingest.embedding import MultiGPUEmbedding

from train.utils import generate_deterministic_uuid, format_claim_to_str

logger = logging.getLogger(__name__)

class SimpleIngestionStage:
    def __init__(
        self,
        url: str,
        collection_name: str,
        embed_model_name: str,
        # chunk_size: int = 8192,
        # chunk_overlap: int = 800,
        batch_size: int = 512,
        max_seq_length: int = 4096
    ):
        super().__init__()
        client = qdrant_client.QdrantClient(url=url)
        info = client.info()
        logger.info(info)

        vector_store = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
        )
        self.embed_model = MultiGPUEmbedding(
                model_name=embed_model_name,
                embed_batch_size=batch_size,
                max_seq_length=max_seq_length
        )
        self.pipeline = IngestionPipeline(
            transformations=[
                # SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
                self.embed_model,
            ],
            vector_store=vector_store
        )

        logger.info(f"Ingestion initialized for Qdrant collection '{collection_name}' at {url}")

    def build_index(self, batch_docs: list[Document]):
        self.pipeline.run(documents=batch_docs, show_progress=True)

    def stop(self):
        self.embed_model.stop_workers()


class MultiVectorIngestionStage:
    def __init__(
        self,
        url: str,
        collection_name: str,
        embed_model_name: str,
        batch_size: int = 48, # Embedding batch size
        max_seq_length: int = 1024,
        force_recreate: bool = False,
        vector_dim: int = 1024, # BGE-M3
        max_claims_per_patent = 256
    ):
        self.collection_name = collection_name
        self.batch_size = batch_size
        self.max_claims_per_patent = max_claims_per_patent
        
        self.client = QdrantClient(url=url, timeout=300, prefer_grpc=True)
        
        if force_recreate or not self.client.collection_exists(collection_name):
            self._create_colbert_collection(vector_dim)
            
        logger.info(f"Loading model: {embed_model_name}...")
        self.model = SentenceTransformer(
            embed_model_name, 
            model_kwargs={
                "torch_dtype": torch.bfloat16,
                "attn_implementation": "flash_attention_2"
            },
            trust_remote_code=True,
            device="cpu"
        )
        self.model.max_seq_length = max_seq_length
        
        self.pool = self.model.start_multi_process_pool()

        logger.info(f"MultiVector Ingestion initialized for '{collection_name}'")

    def _create_colbert_collection(self, vector_dim: int):
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "c1": models.VectorParams(
                    size=vector_dim,
                    distance=models.Distance.COSINE
                ),
                # All Claims or Rest Claims (Multi-Vector)
                "claims_multi": models.VectorParams(
                    size=vector_dim,
                    distance=models.Distance.DOT,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    )
                )
            },
            hnsw_config=models.HnswConfigDiff(
                m=48,
                ef_construct=300,
                full_scan_threshold=10000,
                max_indexing_threads=0,
            )
        )
            
        self.client.create_payload_index(self.collection_name, "publication_date", models.PayloadSchemaType.DATETIME)
        self.client.create_payload_index(self.collection_name, "patent", models.PayloadSchemaType.KEYWORD)
        logger.info(f"Created Multi-Vector collection: {self.collection_name}")

    def build_index(self, batch_patents: list[dict[int, ClaimDoc]]):
        if not batch_patents:
            return

        # -- flatten --
        all_texts = []
        doc_lengths = []
        
        for p in batch_patents:
            claim_texts = [format_claim_to_str(c) for _, c in sorted(p.items())]
            if len(claim_texts) > self.max_claims_per_patent:
                logger.warning(f"Patent {p[1].metadata} has {len(p)} claims. Truncating to {self.max_claims_per_patent}.")
                claim_texts = claim_texts[:self.max_claims_per_patent]
            all_texts.extend(claim_texts)
            doc_lengths.append(len(claim_texts))
            
        # -- embedding --
        embeddings = self.model.encode(
            all_texts, 
            pool=self.pool, 
            batch_size=self.batch_size, 
            normalize_embeddings=True
        )
        
        points: list[models.PointStruct] = []
        current_idx = 0
        
        for i, p_data in enumerate(batch_patents):
            length = doc_lengths[i]
            # shape: (N_claims, 1024)
            doc_vectors = embeddings[current_idx : current_idx + length]
            current_idx += length

            
            metadata = p_data[1].metadata

            unique_id = f"{metadata.patent}"
            uuid = generate_deterministic_uuid(unique_id)

            payload = metadata.to_patent_payload()
            point = models.PointStruct(
                id=uuid,
                vector={
                    "c1": doc_vectors[0].tolist(),
                    "claims_multi": doc_vectors.tolist()
                },
                payload=payload
            )
            points.append(point)
            
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=False 
        )
        

    def stop(self):
        if hasattr(self, 'model') and hasattr(self, 'pool'):
            self.model.stop_multi_process_pool(self.pool)
        if hasattr(self, 'client'):
            self.client.close()
        logger.info("Ingestion stage stopped.")

class ClaimParserStage:
    def __init__(
        self,
        templates: list[PatentTemplate],
        max_overview_len: int = 512,
        # max_clsf_num: int = 10,
    ) -> None:
        # self.max_clsf_num = max_clsf_num
        self.templates = templates
        self.max_overview_len = max_overview_len

    # emulate find with xpath
    def _xpath_find_one(self, element: ET.Element, path: str) -> ET.Element | None:
        results = element.xpath(path)
        return results[0] if results else None

    def _detect_template(self, root: ET.Element) -> PatentTemplate | None:
        for template in self.templates:
            if root.xpath(template.probe_path):
                return template
        return None

    def parse_single_patent(self, patent_info: PatentInfo) -> list[ClaimDoc]:
        # logger.info(f"Parsing patent {patent_info}.")
        claim_docs: list[ClaimDoc] = list()
        patent_id = patent_info.patent_id
        patent_src = patent_info.text_src
        # max_clsf_num = self.max_clsf_num

        if isinstance(patent_src, Path):
            tree = ET.parse(patent_src)
            root = tree.getroot()
        else:
            root = ET.fromstring(patent_src.encode('utf-8'))
        
        ## -- detect template --
        template = self._detect_template(root)
        if template is None:
            logger.warning(f"No matching template found for {patent_id}. Skipping.")
            return claim_docs

        title_text = ""
        abstract_text = ""
        
        title_elem = self._xpath_find_one(root, template.invention_title_label)
        if title_elem is not None:
            title_text = "".join(title_elem.itertext()).strip()
        
        abstract_elem = self._xpath_find_one(root, template.abstract_label)
        if abstract_elem is not None:
            abstract_text = "".join(abstract_elem.itertext()).strip()

        ## -- find clsf info --
        # main_clsf: str | None = None
        # further_clsfs: list[str] = []
        #
        # ipc_root = self._xpath_find_one(root, template.ipc_classification_root)
        # if ipc_root is not None:
        #     main_clsf_tag: ET.Element | None = self._xpath_find_one(ipc_root, template.main_clsf_label)
        #     if main_clsf_tag is not None and isinstance(main_clsf_tag.text,str):
        #         main_clsf = main_clsf_tag.text.strip()
        #
        #     for cls_tag in ipc_root.xpath(template.further_clsf_label):
        #         cls_text = cls_tag.text
        #         if cls_text:
        #             cls_text = cls_text.strip()
        #             further_clsfs.append(cls_text)
        #
        # # make sure matadata size is smaller than chunk size
        # further_clsfs = further_clsfs[:max_clsf_num]

        # -- find bib info --
        # pub_doc_number = ""
        pub_date = ""
        biblio = self._xpath_find_one(root, template.bibliographic_data_label)
        if biblio is None:
            logger.warning(f"parse {patent_id}: empty biblio section using template")
            return claim_docs

        pub_ref = self._xpath_find_one(biblio, template.publication_reference_label)
        if pub_ref is None:
            logger.warning(f"parse {patent_id}: empty pub_ref section using template")
            return claim_docs

        # elem = self._xpath_find_one(pub_ref, template.doc_num_label)
        # assert elem is not None, f"parse {patent_id}: empty doc number"
        # pub_doc_number = "".join(elem.itertext()).strip()

        elem = self._xpath_find_one(pub_ref, template.date_label)
        if elem is None:
            logger.warning(f"parse {patent_id}: empty date section using template")
            return claim_docs
        pub_date = "".join(elem.itertext()).strip()

        # -- find claims info --
        claims_root = self._xpath_find_one(root, template.claims_root_label)
        if claims_root is None:
            logger.warning(f"parse {patent_id}: empty claims section using template")
            return claim_docs

        claim_infos: dict[int, str] = {}
        for claim in claims_root.xpath(template.claim_item_label):
            claim_num = ""
            if template.claim_num_is_attribute:
                claim_num = claim.get(template.claim_num_label)
                if claim_num is None:
                    logger.warning(f"parse {patent_id}, claim num label [{template.claim_num_label}] is not found")

            else:
                claim_num_elem = self._xpath_find_one(claim, template.claim_num_label)
                if claim_num_elem is not None:
                    claim_num = "".join(claim_num_elem.itertext()).strip()

            if not claim_num.isnumeric():
                logger.warning(f"parse {patent_id}, claim number [{claim_num}] is invalid")
                continue

            assert isinstance(claim_num, str)

            claim_num = int(claim_num)

            claim_text_elem = self._xpath_find_one(claim, template.claim_text_label)
            if claim_text_elem is None:
                logger.warning(f"parse {patent_id}, claim {claim_num or '?'}: empty claim-text elem")
                continue

            claim_text = "".join(claim_text_elem.itertext()).strip()
            if not claim_text:
                logger.warning(f"parse {patent_id}, claim {claim_num or '?'}: empty claim-text")
                continue

            claim_infos[claim_num] = claim_text
        
        if 1 not in claim_infos.keys():
            logger.warning(f"parse {patent_id}, claim 1 is empty")
            return claim_docs

        claim1_text = claim_infos[1]
        for claim_num, claim_text in claim_infos.items():
            patent_overview = abstract_text if claim_num == 1 else claim1_text
            if len(patent_overview) > self.max_overview_len:
                patent_overview = patent_overview[:self.max_overview_len] + "..."
            claim_docs.append(ClaimDoc(
                metadata = ClaimMetadata(
                    patent=patent_id,
                    publication_date=standardize_date(pub_date),
                    claim_num=claim_num,
                    title=title_text,
                    patent_overview=patent_overview
                ),
                text = claim_text,
            ))

        return claim_docs

def parse_ground_truth_labels(gt_csv: Path, sm: EmbeddingStateManager) -> list[Path]:
    text_paths: list[Path] = []
    with gt_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            patent = row['syutugan']
            path = sm.find_path(patent)
            if path is None:
                logger.warning(f"Patent {patent} is not on the disk.")
                continue
            text_path = Path(path) / "text.txt"
            if not text_path.exists() or not text_path.is_file():
                logger.warning(f"invalid {text_path}")
                continue
            text_paths.append(text_path)
    return text_paths

def filter_condition(
        csv_path: Path | None,
        max_patent_num: int | None,
    ) -> Callable[[str], bool]:
    f = lambda _: False
    if csv_path is None:
        return f
    if not csv_path.exists():
        raise ValueError(f"{csv_path} not exists")
    if not csv_path.is_file(): 
        raise ValueError(f"{csv_path} should be a file")

    targets: set[str] = set()
    with csv_path.open(mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if max_patent_num and len(targets) >= max_patent_num: 
                 logger.warning(f"Reached approx target limit ({max_patent_num}) while reading CSV. Stopping early.")
                 break
            targets.add(row['syutugan'])
            targets.add(row['himotuki'])
    return lambda x: x not in targets
