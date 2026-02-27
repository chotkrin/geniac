from importlib.metadata import metadata
import logging
from typing import Any, Callable
import diskcache

from pathlib import Path

from ingest.stage import ClaimParserStage
from ingest.types import ClaimDoc, PatentInfo, patent_templates
from train.types import GT_DATA_TYPE

logger = logging.getLogger(__name__)

def build_claim_database(
        gt_data: GT_DATA_TYPE | None,
        patent_xml_paths: dict[str, str],
        output_db_path: Path,
    ):
    
    cp_stage = ClaimParserStage(
        # max_clsf_num=0,
        templates=patent_templates
    )
    
    if gt_data:
        patents_to_parse = set(gt_data.keys())
        for related in gt_data.values():
            patents_to_parse.update(related.Ax)
            patents_to_parse.update(related.Ay)
    else:
        patents_to_parse = set(patent_xml_paths.keys())

    logger.info(f"Building Claim DB for {len(patents_to_parse)} patents...")

    show = True
    skipped = 0
    handled = 0
    with diskcache.Cache(
        output_db_path,
        size_limit=0,
        cull_limit=0
    ) as claim_db_cache:
        for patent_id in patents_to_parse:

            if patent_id in claim_db_cache:
                skipped += 1
                continue

            xml_path = patent_xml_paths.get(patent_id)
            if not xml_path or not Path(xml_path).exists():
                logger.warning(f"Missing XML for {patent_id}, skipping.")
                continue

            info = PatentInfo(patent_id=patent_id, text_src=Path(xml_path)/"text.txt")
            
            claims: list[ClaimDoc] = cp_stage.parse_single_patent(info)
            
            if not claims:
                logger.warning(f"Missing claims for {patent_id}, skipping.")
                continue
            
            claims_to_store: dict[int, ClaimDoc] = {}
            
            for claim in claims:
                claim_num = claim.metadata.claim_num
                claim_text = claim.text
                
                if not (claim_num > 0 and claim_text):
                    logger.warning(f"Invalid claim {claim_num} in {patent_id}")
                    continue

                if show:
                    logger.info(f"Sample:{claim}")
                    show = False
                
                claims_to_store[claim_num] = claim

            handled += 1
            claim_db_cache[patent_id] = claims_to_store
        
    with diskcache.Cache(output_db_path, readonly=True) as final_cache:
        final_count = final_cache.__len__()
        logger.info(f"Skipping {skipped} patents. Handling {handled} patents.")
        logger.info(f"Claim DB build complete. Total items in cache: {final_count}")
    return
