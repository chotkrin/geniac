import pytest
import logging
import os
from pathlib import Path


from ingest.types import ClaimDoc, PatentInfo, patent_templates
from ingest.stage import ClaimParserStage

@pytest.fixture
def mock_claims_scrambled() -> list[ClaimDoc]:
    return [
        ClaimDoc(metadata={"claim_num": 3}, text="Text of claim 3"),
        ClaimDoc(metadata={"claim_num": "abc"}, text="Invalid string"),
        ClaimDoc(metadata={"claim_num": 1}, text="Text of claim 1"),
        ClaimDoc(metadata={"claim_num": -1}, text="Invalid negative"),
        ClaimDoc(metadata={"claim_num": 5}, text="Text of claim 5"),
        ClaimDoc(metadata={"claim_num": None}, text="Invalid None"),
    ]

# def test_parse_claim_list_padding_and_indexing(mock_claims_scrambled):
#     patent_id = "test_patent_1"
#
#     padded_list = parse_claim_list(mock_claims_scrambled, patent_id)
#
#     assert len(padded_list) == 6
#     assert padded_list[0] == ""
#     assert padded_list[1] == "Text of claim 1"
#     assert padded_list[2] == ""
#     assert padded_list[3] == "Text of claim 3"
#     assert padded_list[4] == ""
#     assert padded_list[5] == "Text of claim 5"
#
# def test_parse_claim_list_empty():
#     patent_id = "test_empty"
#     claims = []
#
#     padded_list = parse_claim_list(claims, patent_id)
#
#     assert len(padded_list) == 1
#     assert padded_list[0] == ""
#
# def test_parse_claim_list_all_invalid():
#     patent_id = "test_all_invalid"
#     claims = [
#         ClaimDoc(metadata={"claim_num": "abc"}, text="Invalid"),
#         ClaimDoc(metadata={"claim_num": None}, text="Invalid"),
#     ]
#
#     padded_list = parse_claim_list(claims, patent_id)
#
#     assert len(padded_list) == 1
#     assert padded_list[0] == ""
#
# def test_parse_claim_list_logs_warning(mock_claims_scrambled, caplog):
#     patent_id = "test_logging"
#
#     with caplog.at_level(logging.WARNING):
#         parse_claim_list(mock_claims_scrambled, patent_id)
#
#     assert "Invalid claim number abc" in caplog.text
#     assert "Invalid claim number -1" in caplog.text
#     assert "Invalid claim number None" in caplog.text
#
#
# REAL_PATENT_FILE_PATH = "/home/zelin/geniac/result/result_12/7/JP2021528108A/text.txt"
#
# @pytest.mark.skipif(
#     not os.path.exists(REAL_PATENT_FILE_PATH),
#     reason=f"test file not found ({REAL_PATENT_FILE_PATH})"
# )
# def test_parse_claim_list_with_real_file():
#     patent_id = "JP2025030218A"
#
#     cp_stage = ClaimParserStage(templates=patent_templates)
#     info = PatentInfo(patent_id=patent_id, text_src=Path(REAL_PATENT_FILE_PATH))
#
#     claims_list_doc = cp_stage.parse_single_patent(info)
#
#     assert len(claims_list_doc) > 0, f"ClaimParserStage cannot parse any claims in {REAL_PATENT_FILE_PATH}"
#
#     padded_list = parse_claim_list(claims_list_doc, patent_id)
#
#     assert len(padded_list) > 2
#
#     assert padded_list[0] == ""
#
#     assert padded_list[1] is not None
#     assert padded_list[1] != "", "Claim 1 should not be empty"
