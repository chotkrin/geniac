import asyncio
import aiofiles
import csv
import json
import logging

from collections import defaultdict
from pathlib import Path

from ingest.query import QdrantQueryEngine
from ingest.types import Y, PatentInfo
from ingest.utils import read_gt_from_csv

logger = logging.getLogger(__name__)

def _create_batches(data: list[str], batch_size: int):
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]

def _load_patent_file(patent_file: Path) -> dict[str, str]:
    with patent_file.open(mode='r', encoding='utf-8') as f:
        data: dict[str, str] = json.load(f)
    return data


def save_result(result: dict[str, Y], save_path: Path):
    with save_path.open(mode='w', encoding='utf-8') as f:
        for syutugan_key, y_object in result.items():
            
            output_line_dict = {
                "syutugan": syutugan_key,
                "Ax": y_object.Ax,
                "Ay": y_object.Ay
            }
            
            json_line_string = json.dumps(output_line_dict, ensure_ascii=False)
            
            f.write(json_line_string + '\n')

async def eval_pred(
        gt_csv: Path,
        base_dir: Path,
        url: str,
        collection_name: str,
        max_clsf_num: int,
        result_path: Path,
        top_k: int,
    ):
    logger.info("Start evaluating recall.")
    patent_file = base_dir / "state" / "patent.json"

    ## -- control the cocurrent threads --
    concurrent_patent_limit = 1

    # -- read all input patents --
    gt = read_gt_from_csv(gt_csv)
    patents = gt.keys()

    # -- read patent to path map --
    p2p = _load_patent_file(patent_file)

    # -- create retriver --
    rt = QdrantQueryEngine(
        url=url,
        collection_name=collection_name,
        patent_top_k=top_k,
        max_clsf_num=max_clsf_num,
        # rerank_score_threshold=0.5
    )
    processed_patents = set()
    if result_path.exists():
        with result_path.open(mode='r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                if 'syutugan' in data:
                    processed_patents.add(data['syutugan'])
                else:
                    logger.warning(f"'syutugan' lacks: {line.strip()}")

    logger.info(f"Skipped {len(processed_patents)}.")
    patents = list(set(patents) - processed_patents)

    async with aiofiles.open(result_path, mode='a', encoding='utf-8') as f:
        for batch in _create_batches(patents, concurrent_patent_limit):
            tasks = []
            valid_patents_in_batch = []
            for p in batch:
                patent_path = p2p.get(p)
                if patent_path is None:
                    logger.error(f"patent path of {p} doesn't exist.")
                    continue

                patent_info = PatentInfo(
                    text_src=Path(patent_path) / "text.txt",
                    patent_id=p,
                )
                tasks.append(rt.retrieve_similar_patent(patent_info))
                valid_patents_in_batch.append(p)

            if not tasks:
                continue

            logging.info(f"Processing a batch of {len(tasks)} patents concurrently...")
            batch_results = await asyncio.gather(*tasks)

            assert len(valid_patents_in_batch) == len(batch_results), f"batch shift while handling {batch}"

            lines_to_write = []
            for p, y in zip(valid_patents_in_batch, batch_results):
                output_line_dict = {
                    "syutugan": p,
                    "Ax": y.AxPatents,
                    "Ay": y.AyPatents
                }
                
                json_line_string = json.dumps(output_line_dict, ensure_ascii=False)
                
                lines_to_write.append(json_line_string + '\n')
            await f.write("".join(lines_to_write))
            await f.flush()
