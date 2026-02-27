import logging
import os
from pathlib import Path
import pytest

from ingest.stage import ClaimParserStage 
from ingest.types import patent_templates, PatentInfo

# T1 XML
XML_T1 = """<?xml version="1.0" encoding="UTF-8"?>
<patent-document>
    <bibliographic-data>
        <publication-reference>
            <document-id>
                <doc-number>US-12345</doc-number>
                <date>2024-01-01</date>
            </document-id>
        </publication-reference>
        <classification-ipc>
            <main-clsf>A01B 1/00</main-clsf>
            <further-clsf>C01D 2/00</further-clsf>
        </classification-ipc>
    </bibliographic-data>
    <claims>
        <claim num="1">
            <claim-text>This is claim one.</claim-text>
        </claim>
        <claim num="2">
            <claim-text>This is claim two.</claim-text>
        </claim>
    </claims>
</patent-document>
"""

# T2 XML
XML_T2 = """<?xml version="1.0" encoding="UTF-8"?>
<jppat:UnexaminedPatentPublication xmlns:jppat="http://www.jpo.go.jp/standards/XMLSchema/ST96/JPPatent"
                                   xmlns:pat="http://www.wipo.int/standards/XMLSchema/ST96/Patent"
                                   xmlns:com="http://www.wipo.int/standards/XMLSchema/ST96/Common">
    <jppat:UnexaminedPatentPublicationBibliographicData>
        <jppat:PatentPublicationIdentification>
            <pat:PublicationNumber>2025030218</pat:PublicationNumber>
            <com:PublicationDate>2025-03-07</com:PublicationDate>
        </jppat:PatentPublicationIdentification>
        <jppat:IPCClassification>
            <pat:MainClassification>B66B   5/00         20060101AFI20250228BHJP</pat:MainClassification>
            <pat:FurtherClassification>B66B  11/02         20060101ALI20250228BHJP</pat:FurtherClassification>
        </jppat:IPCClassification>
    </jppat:UnexaminedPatentPublicationBibliographicData>
    <pat:Claims>
        <pat:Claim>
            <pat:ClaimNumber>1</pat:ClaimNumber>
            <pat:ClaimText>かごに設けられたかご上手摺と、<com:Br/>前記かご上手摺が下方へ押されていることを検出する外力検出装置と、<com:Br/>を備えているエレベーターのかご上手摺装置。</pat:ClaimText>
        </pat:Claim>
        <pat:Claim>
            <pat:ClaimNumber>2</pat:ClaimNumber>
            <pat:ClaimText>Claim text 2...</pat:ClaimText>
        </pat:Claim>
    </pat:Claims>
</jppat:UnexaminedPatentPublication>
"""

XML_NO_MATCH = "<root><nothing-to-see/></root>"



@pytest.fixture
def parser():
    return ClaimParserStage(templates=patent_templates)

def test_parse_t2_japanese_patent(parser):
    patent_id = "JP2025030218A"
    info = PatentInfo(patent_id=patent_id, text_src=XML_T2)
    
    results = parser.parse_single_patent(info)
    
    assert results is not None
    assert len(results) == 2
    
    claim1 = results[0]
    assert claim1.text.startswith("かごに設けられたかご上手摺と")
    assert claim1.metadata["patent"] == patent_id
    assert claim1.metadata["claim_num"] == 1
    
    assert claim1.metadata["publication_date"] == "2025-03-07"
    
    # assert claim1.metadata["main_clsf"].startswith("B66B   5/00")
    # assert len(claim1.metadata["further_clsfs"]) == 1
    # assert claim1.metadata["further_clsfs"][0].startswith("B66B  11/02")

    claim2 = results[1]
    assert claim2.text == "Claim text 2..."
    assert claim2.metadata["claim_num"] == 2


def test_parse_t1_simple_patent(parser):
    patent_id = "US-12345"
    info = PatentInfo(patent_id=patent_id, text_src=XML_T1)
    
    results = parser.parse_single_patent(info)
    
    assert results is not None
    assert len(results) == 2
    
    claim1 = results[0]
    assert claim1.text == "This is claim one."
    assert claim1.metadata["patent"] == patent_id
    assert claim1.metadata["claim_num"] == 1
    
    assert claim1.metadata["publication_date"] == "2024-01-01"
    
    # assert claim1.metadata["main_clsf"] == "A01B 1/00"
    # assert len(claim1.metadata["further_clsfs"]) == 1
    # assert claim1.metadata["further_clsfs"][0] == "C01D 2/00"

    claim2 = results[1]
    assert claim2.text == "This is claim two."
    assert claim2.metadata["claim_num"] == 2


def test_no_template_match(parser, caplog):
    patent_id = "NO_MATCH_ID"
    info = PatentInfo(patent_id=patent_id, text_src=XML_NO_MATCH)
    
    with caplog.at_level(logging.WARNING):
        results = parser.parse_single_patent(info)
    
    assert results == []
    
    assert "No matching template found" in caplog.text
    assert patent_id in caplog.text
    assert "Skipping" in caplog.text

REAL_PATENT_FILE_PATH = "/home/zelin/geniac/result/result_15/2/JP2023508875A/text.txt"
@pytest.mark.skipif(
    not os.path.exists(REAL_PATENT_FILE_PATH),
    reason=f"test file not found ({REAL_PATENT_FILE_PATH})"
)
def test_parse_claim_list_with_real_file():
    patent_id = "JP2023508875A"

    cp_stage = ClaimParserStage(templates=patent_templates)
    info = PatentInfo(patent_id=patent_id, text_src=Path(REAL_PATENT_FILE_PATH))

    claims_list_doc = cp_stage.parse_single_patent(info)

    assert len(claims_list_doc) > 0, f"ClaimParserStage cannot parse any claims in {REAL_PATENT_FILE_PATH}"

    doc = claims_list_doc[0]
    assert doc.metadata.get("publication_date") is not None

