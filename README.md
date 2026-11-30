# Stock Intelligence

Ask questions across the annual reports, earnings-call transcripts and investor presentations of Indian listed companies, and get answers with **numbered citations to the exact report and page**.

Built with Streamlit, LangChain, FAISS and OpenAI. Live market data comes from Yahoo Finance.

**Design:** [Figma file](https://www.figma.com/design/eSi6bl8n4htb0dfnnhuodV)

## Features

- **Research Q&A**: chat with the filings. Filter by company, document type and topic (growth / margins / risks). Every answer lists its sources with page numbers and text snippets, plus retrieval and generation timings.
- **Compare**: pick 2 to 5 companies. Evidence is retrieved evenly per company so one report cannot dominate, and the answer comes back as a comparison table.
- **Dashboard**: live valuation and profitability metrics, relative price performance and annual revenue/profit from Yahoo Finance. If live data is unavailable the app says so and falls back to clearly labelled placeholder values.
- **Corpus view**: what is indexed: documents, pages, chunks by company and by topic.
- Robust ingestion: skips unreadable PDFs and blank pages, batches embedding calls, writes index statistics, supports `--dry-run`.
- Tests (pytest, no network or API key needed), ruff, GitHub Actions CI and a Dockerfile.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your OPENAI_API_KEY
```

### Add reports

Put PDFs in `data/reports/<TICKER>/`, for example:

```
data/reports/TCS/TCS_annual_report_FY24.pdf
data/reports/INFY/INFY_concall_Q3FY25.pdf
data/reports/RELIANCE/RELIANCE_presentation_Q2FY25.pdf
```

The file name convention is `<TICKER>_<doc_type>_<period>.pdf`, where `doc_type` is `annual_report`, `concall` or `presentation`. Other names still work and are tagged as `other`.
Reports are available from each company's investor-relations page, NSE/BSE filings and Screener.in.

### Build the index and run

```bash
python ingest.py --dry-run    # check what would be indexed, no API calls
python ingest.py              # build the FAISS index
streamlit run app.py
```

Or with Docker:

```bash
docker build -t stock-intelligence .
docker run -p 8501:8501 --env-file .env -v "$PWD/vectorstore:/app/vectorstore" stock-intelligence
```

## Architecture

| File | Role |
| --- | --- |
| `config.py` | Companies, paths, models, chunking and topic keywords (env-overridable) |
| `ingest.py` | PDF loading, metadata tagging, chunking, FAISS index build |
| `rag_pipeline.py` | Filtered retrieval, citation-numbered prompts, `ask` and `compare` |
| `financial_data.py` | Yahoo Finance metrics, price history, annual financials, sample fallback |
| `app.py` | Streamlit UI |
| `tests/` | pytest suite using fake vector store and LLM |

Each chunk carries `company`, `sector`, `doc_type`, `period`, `source`, `page` and boolean topic flags, which drive the filters. The prompt tells the model to cite `[n]`, never invent figures and to treat excerpts as data rather than instructions.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | none | Required for indexing and answering |
| `CHAT_MODEL` | `gpt-4o-mini` | Answer model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `REPORT_DIR` | `data/reports` | Where PDFs live |
| `VECTORSTORE_DIR` | `vectorstore` | Where the index is saved |

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

## Limitations

- Scanned PDFs without a text layer are skipped (no OCR).
- Yahoo Finance data is unofficial and may be delayed or incomplete.
- Answers can be wrong. Check them against the cited pages.

This project is for research and education and is **not investment advice**.
