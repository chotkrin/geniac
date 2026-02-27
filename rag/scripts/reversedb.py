from multiprocessing import Pool
import diskcache
from tqdm import tqdm
import hashlib
from train.utils import get_dict_from_db, format_claim_to_str
from ingest.types import ClaimDoc

def process_batch(patent_ids_batch):
    results = []
    
    source_db = diskcache.Cache(
        "/mnt/osmanthus/zelin/rich",
        size_limit=0,
        cull_limit=0,
        sqlite_cache_size=2**30,
        sqlite_mmap_size=2**34,
        readonly=True)
    
    for patent_id in patent_ids_batch:
        claims_dict = get_dict_from_db(source_db, patent_id)
        
        if not claims_dict:
            continue
            
        for claim_num, claim_doc in claims_dict.items():
            assert isinstance(claim_doc, ClaimDoc)
            
            content_str = format_claim_to_str(claim_doc) 
            str_hash = hashlib.md5(content_str.encode('utf-8')).hexdigest()
            
            results.append((str_hash, patent_id, claim_num))
        
    return results

def build_reverse_db_multiprocess(
    num_processes: int = 18,
    batch_size: int = 100
):
    print(f"Starting multiprocessing with {num_processes} cores...")
    
    source_db = diskcache.Cache(
        "/mnt/osmanthus/zelin/rich",
        size_limit=0,
        cull_limit=0,
        sqlite_cache_size=2**32,
        sqlite_mmap_size=2**35,
        readonly=True)
    all_patent_ids = list(source_db)
    source_db.close()
    
    print(f"Total patents to process: {len(all_patent_ids)}")
    
    batches = [
        all_patent_ids[i : i + batch_size] 
        for i in range(0, len(all_patent_ids), batch_size)
    ]
    
    reverse_db = diskcache.Cache(
        "/mnt/osmanthus/zelin/reverse",
        size_limit=0,
        cull_limit=0,
        sqlite_cache_size=2**32,
        sqlite_mmap_size=2**35)
    
    with Pool(processes=num_processes) as pool:
        for batch_results in tqdm(
            pool.imap_unordered(process_batch, batches), 
            total=len(batches),
            desc="Building Index"
        ):
            for str_hash, pid, cnum in batch_results:
                reverse_db[str_hash] = {
                    'patent_id': pid, 
                    'claim_num': cnum
                }
    
    print(f"Done!")
    reverse_db.close()


if __name__ == "__main__":
    build_reverse_db_multiprocess()
