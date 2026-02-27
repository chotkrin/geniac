from collections import defaultdict
import csv
from datetime import datetime
from pathlib import Path

from ingest.types import Y
from train.types import GT_DATA_TYPE

def standardize_date(date_str: str) -> str:
    """
    '20100107'  '2022-12-22' to 'YYYY-MM-DD'
    """
    if not date_str:
        raise ValueError(f"invalid date [{date_str}]")
    
    date_str = date_str.strip()
    
    # '20100107'
    if len(date_str) == 8 and date_str.isdigit():
        dt = datetime.strptime(date_str, "%Y%m%d")
        return dt.strftime("%Y-%m-%d")
        
    # '2022-12-22'
    elif len(date_str) == 10 and '-' in date_str:
        # dt = datetime.strptime(date_str, "%Y-%m-%d")
        # return dt.strftime("%Y-%m-%d")
        return date_str
    else:
        raise ValueError(f"invalid date [{date_str}]")
    
def read_gt_from_csv(gt_csv: Path) -> GT_DATA_TYPE:
    gt: dict[str, Y] = defaultdict(Y)
    with gt_csv.open(mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            X = row['syutugan']
            y = row['himotuki']
            category = row['category']
            if category == 'Ax':
                gt[X].Ax.append(y)
            elif category == 'Ay':
                gt[X].Ay.append(y)
            else:
                raise ValueError(f"invalid category of {X}/{y}: {category}")
    return gt
