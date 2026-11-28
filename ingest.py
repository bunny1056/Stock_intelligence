"""Build the FAISS index from the PDF reports in ``data/reports/<TICKER>/``.

Usage:
    python ingest.py             # build the index (needs OPENAI_API_KEY)
    python ingest.py --dry-run   # parse PDFs and print statistics only, no API calls
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

import config

# <TICKER>_<doc_type>_<period>.pdf  (doc_type = annual_report | concall | presentation)
FILENAME_RE = re.compile(
    r"^(?P<ticker>[A-Za-z0-9&-]+?)_(?P<doc_type>annual_report|concall|presentation)_(?P<period>[A-Za-z0-9]+)\.pdf$",
    re.IGNORECASE,
)


def parse_filename(name: str) -> dict[str, str]:
    """Return ``doc_type`` and ``period`` parsed from a report file name (``other`` if it doesn't match)."""
    match = FILENAME_RE.match(name)
    if not match:
        return {"doc_type": "other", "period": ""}
    return {"doc_type": match["doc_type"].lower(), "period": match["period"].upper()}


def tag_topics(text: str) -> dict[str, bool]:
    """Flag which topics (growth / margin / risk) a chunk of text is about."""
    lowered = text.lower()
    flags = {}
    for topic, spec in config.TOPIC_KEYWORDS.items():
        hits = sum(lowered.count(keyword) for keyword in spec["keywords"])
        flags[f"topic_{topic}"] = hits >= spec["min_hits"]
    return flags


def load_pdf(pdf_path: Path, company: str) -> list[Document]:
    """Read one PDF into one ``Document`` per non-blank page. Unreadable files are skipped with a warning."""
    try:
        reader = PdfReader(str(pdf_path))
        pages = list(reader.pages)
    except (PyPdfError, OSError, ValueError) as exc:
        print(f"  ! Skipping {pdf_path.name}: {exc}", file=sys.stderr)
        return []

    file_meta = parse_filename(pdf_path.name)
    sector = config.COMPANIES.get(company, {}).get("sector", "")
    documents = []
    for page_number, page in enumerate(pages, start=1):
        try:
            text = (page.extract_text() or "").replace("\x00", "").strip()
        except Exception as exc:  # noqa: BLE001 - one bad page should not stop the run
            print(f"  ! {pdf_path.name} p.{page_number}: {exc}", file=sys.stderr)
            continue
        if len(text) < config.MIN_PAGE_CHARS:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "company": company,
                    "sector": sector,
                    "source": pdf_path.name,
                    "doc_type": file_meta["doc_type"],
                    "period": file_meta["period"],
                    "page": page_number,
                },
            )
        )
    return documents


def load_all_reports(report_dir: Path | None = None) -> tuple[list[Document], dict[str, int]]:
    """Load every PDF for every configured company. Returns the pages and a ``{file: pages}`` map."""
    report_dir = report_dir or config.REPORT_DIR
    documents: list[Document] = []
    pages_per_document: dict[str, int] = {}
    for company in config.TICKERS:
        company_dir = report_dir / company
        if not company_dir.exists():
            continue
        for pdf_file in sorted(company_dir.glob("*.pdf")):
            print(f"Processing {company}: {pdf_file.name}")
            pages = load_pdf(pdf_file, company)
            pages_per_document[f"{company}/{pdf_file.name}"] = len(pages)
            documents.extend(pages)
    return documents, pages_per_document


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split pages into overlapping chunks and tag each chunk with its topics."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        chunk.metadata.update(tag_topics(chunk.page_content))
    return chunks


def compute_stats(
    documents: list[Document], chunks: list[Document], pages_per_document: dict[str, int]
) -> dict:
    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "documents": len(pages_per_document),
        "pages": len(documents),
        "chunks": len(chunks),
        "embedding_model": config.EMBEDDING_MODEL,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "chunks_per_company": dict(Counter(c.metadata["company"] for c in chunks)),
        "chunks_per_doc_type": dict(Counter(c.metadata["doc_type"] for c in chunks)),
        "chunks_per_topic": {
            topic: sum(1 for c in chunks if c.metadata.get(f"topic_{topic}")) for topic in config.TOPICS
        },
        "pages_per_document": pages_per_document,
    }


def build_vectorstore(dry_run: bool = False, report_dir: Path | None = None) -> dict:
    documents, pages_per_document = load_all_reports(report_dir)
    if not documents:
        raise SystemExit(
            f"No readable PDF pages found under {report_dir or config.REPORT_DIR}. "
            "Add reports as data/reports/<TICKER>/<file>.pdf (see README)."
        )
    print(f"\nLoaded {len(documents)} pages from {len(pages_per_document)} documents")

    chunks = chunk_documents(documents)
    print(f"Created {len(chunks)} chunks")
    stats = compute_stats(documents, chunks, pages_per_document)

    if dry_run:
        print("Dry run: skipping embeddings and index creation.")
        return stats

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")

    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL)
    store = None
    batch = config.EMBED_BATCH_SIZE
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        if store is None:
            store = FAISS.from_documents(part, embeddings)
        else:
            store.add_documents(part)
        print(f"  embedded {min(start + batch, len(chunks))}/{len(chunks)} chunks")

    config.VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(config.VECTORSTORE_DIR))
    config.INDEX_STATS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"FAISS index saved to {config.VECTORSTORE_DIR}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="parse and chunk only; no embeddings, no index")
    parser.add_argument("--reports-dir", type=Path, default=None, help="override the reports folder")
    args = parser.parse_args()

    stats = build_vectorstore(dry_run=args.dry_run, report_dir=args.reports_dir)
    print(
        f"\nDocuments: {stats['documents']}  Pages: {stats['pages']}  Chunks: {stats['chunks']}\n"
        f"Chunks per company: {stats['chunks_per_company']}"
    )


if __name__ == "__main__":
    main()
