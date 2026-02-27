from datetime import datetime
import diskcache
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np

from dataclasses import dataclass
from typing import Callable, Literal
from ingest.types import Y

# {'P_A': {'Ax': ['P_B'], 'Ay': ['P_C']}, ...}
GT_DATA_TYPE = dict[str, Y]
task_to_prompt: dict[str, str] = {
    "Ax": "Retrieve patent documents that share the core inventive concept.\nQuery",
    "Ay": "Retrieve patent documents that disclose the specific embodiments and detailed technical features.\nQuery",
}

@dataclass(frozen=True)
class QueryContext:
    task_type: Literal["Ax", "Ay"]
    anchor_text: str
    positive_pids: set[str]
    query_pid: str
    query_claim_num: int
    query_date: datetime
    
@dataclass(frozen=True)
class MultiVecQueryContext:
    task_type: Literal["Ax", "Ay"]
    anchor_texts: list[str]
    positive_pids: set[str]
    query_pid: str
    query_date: datetime

FORMAT_FN = Callable[[QueryContext, diskcache.Cache, dict[str, np.ndarray], list[tuple[str, float, np.ndarray]]], list[tuple]]
# FORMAT_FN = Callable[[QueryContext, diskcache.Cache, list[tuple[str, float]]], list[tuple]]
MULTI_FORMAT_FN = Callable[[MultiVecQueryContext, diskcache.Cache, list[tuple[str, float]]], list[tuple]]
WRITER_FN = Callable[[pq.ParquetWriter, list[tuple]], None]

@dataclass(frozen=True)
class MiningConfigV2:
    schema: pa.Schema 
    writer_fn: WRITER_FN
    result_formatter_fn: MULTI_FORMAT_FN
    filter_positive: bool

@dataclass(frozen=True)
class MiningConfigV1:
    schema: pa.Schema 
    writer_fn: WRITER_FN
    result_formatter_fn: FORMAT_FN
    filter_positive: bool

