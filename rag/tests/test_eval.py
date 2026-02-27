import json

from ingest.types import Y 
from ingest.eval import save_result

def test_save_result_writes_correct_jsonl(tmp_path):
    test_data = {
        "JP2012239158A": Y(
            Ax=["JP1998304410A"],
            Ay=["JP2002291046A", "JP2005109784A"]
        ),
        "JP2010000111A": Y(
            Ax=["JP1999300000A"],
            Ay=[] 
        )
    }
    
    expected_data = [
        {"syutugan": "JP2012239158A", "Ax": ["JP1998304410A"], "Ay": ["JP2002291046A", "JP2005109784A"]},
        {"syutugan": "JP2010000111A", "Ax": ["JP1999300000A"], "Ay": []}
    ]

    save_file_path = tmp_path / "test_output.jsonl"

    save_result(test_data, save_file_path)

    assert save_file_path.exists()

    lines_read = []
    with save_file_path.open('r', encoding='utf-8') as f:
        for line in f:
            lines_read.append(json.loads(line.strip()))

    assert len(lines_read) == len(expected_data)
    
    assert lines_read == expected_data
