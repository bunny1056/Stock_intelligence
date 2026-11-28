"""Central configuration: companies, paths, model names and topic keywords.

Everything that used to be duplicated across ``app.py`` and ``ingest.py`` lives here.
Paths and model names can be overridden with environment variables (see ``.env.example``).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent

REPORT_DIR = Path(os.getenv("REPORT_DIR", ROOT / "data" / "reports"))
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", ROOT / "vectorstore"))
INDEX_STATS_FILE = VECTORSTORE_DIR / "index_stats.json"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "500"))
MIN_PAGE_CHARS = 40  # pages with less text than this are treated as blank

# ticker -> display name, sector, Yahoo Finance symbol
COMPANIES: dict[str, dict[str, str]] = {
    "RELIANCE": {"name": "Reliance Industries", "sector": "Conglomerate", "yf": "RELIANCE.NS"},
    "TCS": {"name": "Tata Consultancy Services", "sector": "IT", "yf": "TCS.NS"},
    "INFY": {"name": "Infosys", "sector": "IT", "yf": "INFY.NS"},
    "HDFCBANK": {"name": "HDFC Bank", "sector": "Banking", "yf": "HDFCBANK.NS"},
    "ICICIBANK": {"name": "ICICI Bank", "sector": "Banking", "yf": "ICICIBANK.NS"},
    "ITC": {"name": "ITC", "sector": "FMCG", "yf": "ITC.NS"},
    "HINDUNILVR": {"name": "Hindustan Unilever", "sector": "FMCG", "yf": "HINDUNILVR.NS"},
    "MARUTI": {"name": "Maruti Suzuki", "sector": "Automobile", "yf": "MARUTI.NS"},
    "SUNPHARMA": {"name": "Sun Pharmaceutical Industries", "sector": "Pharma", "yf": "SUNPHARMA.NS"},
    "BHARTIARTL": {"name": "Bharti Airtel", "sector": "Telecom", "yf": "BHARTIARTL.NS"},
}
TICKERS = list(COMPANIES)
SECTORS = sorted({c["sector"] for c in COMPANIES.values()})

# Optional file naming convention: <TICKER>_<doc_type>_<period>.pdf, e.g. TCS_annual_report_FY25.pdf
DOC_TYPE_LABELS = {
    "annual_report": "Annual report",
    "concall": "Earnings call",
    "presentation": "Investor presentation",
    "other": "Other",
}

# A chunk is tagged with a topic when it contains at least ``min_hits`` of these keywords.
TOPIC_KEYWORDS: dict[str, dict] = {
    "growth": {
        "min_hits": 2,
        "keywords": ["revenue growth", "growth", "expansion", "order book", "volume", "demand", "market share"],
    },
    "margin": {
        "min_hits": 2,
        "keywords": ["margin", "ebitda", "operating profit", "profitability", "cost of", "input cost", "pricing"],
    },
    "risk": {
        "min_hits": 2,
        "keywords": ["risk", "uncertain", "regulatory", "litigation", "adverse", "volatil", "cyber", "competition"],
    },
}
TOPICS = list(TOPIC_KEYWORDS)
