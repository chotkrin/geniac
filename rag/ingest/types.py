from dataclasses import asdict, dataclass, field
from datetime import datetime
import logging
from pathlib import Path
from typing import Any
from llama_index.core import Document
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)

class AppSettings(BaseSettings):
    # HF_MODEL
    hf_model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    # HF_EMBEDDING_MODEL
    hf_embedding_model: str = "BAAI/bge-m3" 
    # HUGGING_FACE_TOKEN
    hf_token: str = ""
    # HF_MAX_NEW_TOKENS
    max_new_tokens: int = 4096
    # HF_CONTEXT_WINDOW
    context_window: int = 131072
    
    # QDRANT_API
    qdrant_api: str = "10.228.147.146:6333"
    # COLLECTION
    collection: str = "default_collection"

@dataclass(frozen=True)
class ClaimMetadata:
    patent: str
    publication_date: str
    claim_num: int
    title: str
    patent_overview: str

    def to_patent_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        del payload["claim_num"]
        del payload["title"]
        del payload["patent_overview"]
        return payload

@dataclass(frozen=True)
class ClaimDoc:
    metadata: ClaimMetadata
    text: str

    def to_llamaindx_doc(self, uuid: str) -> Document:
        return Document(
            text=self.text, 
            metadata=asdict(self.metadata),
            doc_id=uuid,
            excluded_embed_metadata_keys=["patent", "publication_date", "claim_num"],
            excluded_llm_metadata_keys=["publication_date"]
        )


@dataclass(frozen=True)
class PatentInfo:
    text_src: Path | str
    patent_id: str

@dataclass
class Y:
    Ax: list[str] = field(default_factory=list)
    Ay: list[str] = field(default_factory=list)

@dataclass(frozen=True)
class PatentTemplate:
    probe_path: str

    bibliographic_data_label: str
    publication_reference_label: str
    # doc_num_label: str 
    date_label: str   

    invention_title_label: str
    abstract_label: str
    
    ipc_classification_root: str
    # main_clsf_label: str
    # further_clsf_label: str
    
    claims_root_label: str
    claim_item_label: str 

    claim_text_label: str 

    claim_num_is_attribute: bool = False # `num=` or sublabel
    claim_num_label: str = "" # if sublabel, path 

patent_templates = [
    PatentTemplate(
        probe_path=".//claims",

        bibliographic_data_label=".//bibliographic-data",
        publication_reference_label=".//publication-reference",
        # doc_num_label=".//document-id/doc-number",
        date_label=".//document-id/date",

        invention_title_label=".//bibliographic-data/invention-title",
        abstract_label="(.//abstract)[last()]/p",
        
        ipc_classification_root=".//classification-ipc",
        # main_clsf_label="main-clsf",
        # further_clsf_label="further-clsf",
        
        claims_root_label="(.//claims)[last()]",
        claim_item_label="claim",
        
        claim_num_is_attribute=True, # <claim num="...">
        claim_num_label="num",
        
        claim_text_label="claim-text"
    ),
    PatentTemplate(
        # probe_path=".//*[local-name()='UnexaminedPatentPublication']",
        probe_path=".//*[local-name()='Claims']",

        # bibliographic_data_label=".//*[local-name()='UnexaminedPatentPublicationBibliographicData']",
        bibliographic_data_label = ".//*[contains(local-name(), 'BibliographicData')]",
        publication_reference_label=".//*[contains(local-name(), 'PublicationIdentification')]",
        # doc_num_label=".//*[local-name()='PublicationNumber']",
        date_label=".//*[local-name()='PublicationDate']",
        
        invention_title_label=".//*[local-name()='InventionTitle']",
        abstract_label="(.//*[local-name()='Abstract'])[last()]/*[local-name()='P']",

        ipc_classification_root=".//*[local-name()='IPCClassification']",
        # main_clsf_label="*[local-name()='MainClassification']",
        # further_clsf_label="*[local-name()='FurtherClassification']",
        
        claims_root_label="(.//*[local-name()='Claims'])[last()]",
        claim_item_label="*[local-name()='Claim']",
        
        claim_num_is_attribute=False,
        claim_num_label="*[local-name()='ClaimNumber']",
        
        claim_text_label="*[local-name()='ClaimText']"
    )
]
