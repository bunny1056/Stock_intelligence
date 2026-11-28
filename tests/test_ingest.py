from pathlib import Path

import ingest
from tests.fakes import doc  # noqa: F401


def test_parse_filename_structured():
    assert ingest.parse_filename("TCS_annual_report_FY24.pdf") == {"doc_type": "annual_report", "period": "FY24"}
    assert ingest.parse_filename("INFY_concall_q3fy25.pdf") == {"doc_type": "concall", "period": "Q3FY25"}


def test_parse_filename_unknown_falls_back():
    assert ingest.parse_filename("random.pdf") == {"doc_type": "other", "period": ""}


def test_tag_topics_needs_min_hits():
    text = "Revenue growth was strong and sales growth continued."
    flags = ingest.tag_topics(text)
    assert flags["topic_growth"] is True
    assert flags["topic_risk"] is False


def test_tag_topics_empty():
    assert not any(ingest.tag_topics("").values())


class _Page:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


def test_load_pdf_skips_blank_pages_and_sets_metadata(monkeypatch):
    long = "Operating margin improved and revenue growth was healthy. " * 3
    reader = type("R", (), {"pages": [_Page(long), _Page("  "), _Page(long)]})()
    monkeypatch.setattr(ingest, "PdfReader", lambda p: reader)
    docs = ingest.load_pdf(Path("TCS_concall_Q1FY25.pdf"), "TCS")
    assert [d.metadata["page"] for d in docs] == [1, 3]
    meta = docs[0].metadata
    assert meta["company"] == "TCS" and meta["doc_type"] == "concall" and meta["period"] == "Q1FY25"
    assert meta["sector"] == "IT"


def test_load_pdf_unreadable_returns_empty(monkeypatch):
    def boom(_):
        raise ValueError("bad pdf")

    monkeypatch.setattr(ingest, "PdfReader", boom)
    assert ingest.load_pdf(Path("x.pdf"), "TCS") == []


def test_chunk_documents_keeps_metadata_and_tags():
    text = ("Revenue growth and sales growth drove demand. " * 80)
    chunks = ingest.chunk_documents([doc("TCS", 1, text)])
    assert len(chunks) > 1
    assert all(c.metadata["company"] == "TCS" and c.metadata["page"] == 1 for c in chunks)
    assert all("topic_growth" in c.metadata for c in chunks)


def test_compute_stats_counts():
    chunks = ingest.chunk_documents([doc("TCS", 1, "Revenue growth, sales growth. " * 5), doc("INFY", 2)])
    stats = ingest.compute_stats([doc("TCS", 1)], chunks, {"TCS/a.pdf": 1})
    assert stats["documents"] == 1 and stats["chunks"] == len(chunks)
    assert set(stats["chunks_per_company"]) == {"TCS", "INFY"}
