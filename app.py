"""Stock Research Intelligence - Streamlit app.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

import config
import financial_data
from rag_pipeline import IndexNotFoundError, StockResearchRAG

st.set_page_config(page_title="Stock Research Intelligence", page_icon="📈", layout="wide")

LABEL = {t: f"{c['name']} ({t})" for t, c in config.COMPANIES.items()}
TOPIC_OPTIONS = {"All topics": None, "Growth": "growth", "Margins": "margin", "Risks": "risk"}
EXAMPLES = [
    "What are the main risks the company flags in its latest annual report?",
    "How did management describe demand and growth outlook?",
    "What drove changes in operating margin?",
]
DISCLAIMER = (
    "AI-generated from company filings; it can contain errors, so check answers against the cited pages. "
    "Market data comes from Yahoo Finance and may be delayed. Not investment advice."
)


# ----------------------------------------------------------------------------- cached resources


@st.cache_resource(show_spinner="Loading index…")
def load_rag() -> StockResearchRAG:
    return StockResearchRAG()


def get_rag() -> tuple[StockResearchRAG | None, str | None]:
    """Return ``(rag, None)`` or ``(None, reason)`` so the UI can explain what is missing."""
    try:
        return load_rag(), None
    except IndexNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001
        return None, f"Could not load the index: {type(exc).__name__}: {exc}"


@st.cache_data(ttl=3600, show_spinner="Fetching market data…")
def cached_metrics(tickers: tuple[str, ...]):
    return financial_data.dashboard_metrics(list(tickers))


@st.cache_data(ttl=3600, show_spinner=False)
def cached_prices(tickers: tuple[str, ...], period: str):
    return financial_data.price_history(list(tickers), period)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_financials(ticker: str):
    return financial_data.annual_financials(ticker)


def load_stats() -> dict | None:
    if config.INDEX_STATS_FILE.exists():
        try:
            return json.loads(config.INDEX_STATS_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


# ----------------------------------------------------------------------------- rendering helpers


def render_sources(sources) -> None:
    with st.expander(f"📎 {len(sources)} sources"):
        for s in sources:
            topics = f" · _{', '.join(s.topics)}_" if s.topics else ""
            st.markdown(f"**[{s.n}] {config.COMPANIES.get(s.company, {}).get('name', s.company)}** — "
                        f"{s.document}, p.{s.page}{topics}")
            st.caption(s.snippet)


def render_answer(answer) -> None:
    st.markdown(answer.text)
    if answer.sources:
        st.caption(
            f"⏱ {answer.total_ms / 1000:.2f}s total · retrieval {answer.retrieval_ms} ms · "
            f"generation {answer.generation_ms / 1000:.2f}s"
        )
        render_sources(answer.sources)


def show_failure(exc: Exception) -> None:
    message = f"{type(exc).__name__}: {exc}"
    st.error(f"The request failed. {message}")
    if "api_key" in message.lower() or "authentication" in message.lower():
        st.info("Check that OPENAI_API_KEY is set in your .env file.")
    elif "rate" in message.lower() or "429" in message:
        st.info("The model provider is rate-limiting requests. Wait a moment and try again.")


# ----------------------------------------------------------------------------- sidebar

rag, rag_error = get_rag()
stats = load_stats()

with st.sidebar:
    st.title("📈 Stock Research")
    st.caption("Ask questions across annual reports, earnings calls and investor decks.")
    st.divider()
    if rag_error:
        st.warning(rag_error)
    elif stats:
        c1, c2 = st.columns(2)
        c1.metric("Documents", stats["documents"])
        c2.metric("Chunks", f"{stats['chunks']:,}")
        st.caption(f"Index built {stats['built_at'].replace('T', ' ')} UTC")
    else:
        st.success("Index loaded.")
    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY is not set. Copy `.env.example` to `.env` and add your key.")
    st.divider()
    st.caption(DISCLAIMER)

st.title("Stock Research Intelligence")

tab_qa, tab_cmp, tab_dash, tab_corpus = st.tabs(
    ["💬 Research Q&A", "⚖️ Compare companies", "📊 Dashboard", "📚 Corpus"]
)

# ----------------------------------------------------------------------------- Q&A

with tab_qa:
    st.subheader("Ask anything across the filings")
    f1, f2, f3 = st.columns([2, 1, 2])
    qa_companies = f1.multiselect("Companies (blank = all)", config.TICKERS, format_func=LABEL.get, key="qa_co")
    qa_topic = TOPIC_OPTIONS[f2.selectbox("Focus", list(TOPIC_OPTIONS), key="qa_topic")]
    qa_docs = f3.multiselect(
        "Document types (blank = all)", list(config.DOC_TYPE_LABELS),
        format_func=config.DOC_TYPE_LABELS.get, key="qa_docs",
    )
    qa_k = st.slider("Passages to retrieve", 3, 12, 6, key="qa_k")

    history = st.session_state.setdefault("history", [])
    for role, payload in history:
        with st.chat_message(role):
            render_answer(payload) if role == "assistant" else st.markdown(payload)
    if not history:
        st.caption("Try: " + " · ".join(f"_{e}_" for e in EXAMPLES))

    question = st.chat_input("Ask about growth, margins, risks…", disabled=rag is None)
    if question:
        history.append(("user", question))
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching filings…"):
                    answer = rag.ask(
                        question, companies=qa_companies or None, doc_types=qa_docs or None,
                        topic=qa_topic, k=qa_k,
                    )
            except Exception as exc:  # noqa: BLE001 - surface any provider error to the user
                history.pop()  # drop the unanswered question so a retry starts clean
                show_failure(exc)
            else:
                render_answer(answer)
                history.append(("assistant", answer))
    if history and st.button("Clear conversation"):
        st.session_state["history"] = []
        st.rerun()

# ----------------------------------------------------------------------------- Compare

with tab_cmp:
    st.subheader("Cross-company analysis")
    c1, c2 = st.columns([1, 2])
    preset = c1.selectbox("Sector preset", ["Custom"] + config.SECTORS)
    if preset == "Custom":
        default = config.TICKERS[:2]
    else:
        default = [t for t in config.TICKERS if config.COMPANIES[t]["sector"] == preset]
    cmp_companies = c2.multiselect(
        "Companies (2–5)", config.TICKERS, default=default[:5], format_func=LABEL.get,
        max_selections=5, key=f"cmp_co_{preset}",
    )
    c3, c4 = st.columns(2)
    cmp_topic = TOPIC_OPTIONS[c3.selectbox("Focus", list(TOPIC_OPTIONS), key="cmp_topic")]
    cmp_k = c4.slider("Passages per company", 2, 8, 4)
    cmp_question = st.text_area(
        "Comparison question",
        "Compare revenue growth, operating margin trends and the main risks flagged.",
    )
    ready = rag is not None and len(cmp_companies) >= 2
    if st.button("Run comparison", type="primary", disabled=not ready):
        try:
            with st.spinner("Retrieving evidence for each company…"):
                result = rag.compare(cmp_question, cmp_companies, k_per_company=cmp_k, topic=cmp_topic)
        except Exception as exc:  # noqa: BLE001
            show_failure(exc)
        else:
            render_answer(result)
    elif len(cmp_companies) < 2:
        st.info("Pick at least two companies to compare.")

# ----------------------------------------------------------------------------- Dashboard

with tab_dash:
    st.subheader("Financial metrics")
    d1, d2 = st.columns([2, 1])
    sectors = d1.multiselect("Sectors", config.SECTORS, default=config.SECTORS)
    period = d2.selectbox("Price period", ["6mo", "1y", "2y", "5y"], index=1)
    tickers = tuple(t for t in config.TICKERS if config.COMPANIES[t]["sector"] in sectors)

    if not tickers:
        st.info("Select at least one sector.")
    else:
        table, source = cached_metrics(tickers)
        if source == "sample":
            st.warning(
                "Live market data could not be fetched, so the table below shows **illustrative placeholder "
                "values that are not sourced from company filings**. Do not rely on them."
            )
        st.dataframe(table, hide_index=True, width="stretch")

        numeric = [c for c in table.columns if c not in financial_data.ID_COLUMNS and table[c].notna().any()]
        if numeric:
            default_metric = numeric.index("ROE (%)") if "ROE (%)" in numeric else 0
            metric = st.selectbox("Compare metric", numeric, index=default_metric)
            chart_data = table.dropna(subset=[metric]).sort_values(metric, ascending=False)
            fig = px.bar(chart_data, x="Ticker", y=metric, color="Sector", text_auto=".1f", hover_data=["Company"])
            fig.update_layout(height=380, margin={"t": 20, "b": 10})
            st.plotly_chart(fig, width="stretch")

        if source == "live":
            prices = cached_prices(tickers, period)
            if prices.empty:
                st.info("Price history is unavailable right now.")
            else:
                st.markdown("**Relative price performance** (rebased to 100)")
                fig = px.line(prices, labels={"value": "Index (start = 100)", "variable": "Ticker"})
                fig.update_layout(height=380, margin={"t": 10, "b": 10})
                st.plotly_chart(fig, width="stretch")

            st.markdown("**Annual revenue & profit**")
            fin_ticker = st.selectbox("Company", list(tickers), format_func=LABEL.get)
            fin = cached_financials(fin_ticker)
            if fin.empty:
                st.info("No annual statements available for this company.")
            else:
                left, right = st.columns([2, 1])
                fig = px.bar(fin.reset_index(names="Year"), x="Year",
                             y=["Revenue (₹ Cr)", "Net Income (₹ Cr)"], barmode="group")
                fig.update_layout(height=340, margin={"t": 10, "b": 10}, legend_title=None)
                left.plotly_chart(fig, width="stretch")
                right.dataframe(fin, width="stretch")
        st.caption("Market data: Yahoo Finance via yfinance (may be delayed). Cross-check headline numbers "
                   "with the filings in the Q&A tab.")

# ----------------------------------------------------------------------------- Corpus

with tab_corpus:
    st.subheader("Document corpus")
    if not stats:
        st.info("No index statistics yet. Run `python ingest.py` after adding reports to `data/reports/`.")
    else:
        a, b, c = st.columns(3)
        a.metric("Documents", stats["documents"])
        b.metric("Indexed pages", f"{stats['pages']:,}")
        c.metric("Chunks", f"{stats['chunks']:,}")

        x, y = st.columns(2)
        per_company = pd.Series(stats["chunks_per_company"], name="Chunks").rename_axis("Company").reset_index()
        x.plotly_chart(px.bar(per_company, x="Company", y="Chunks", title="Chunks by company")
                       .update_layout(height=300, margin={"t": 40, "b": 10}), width="stretch")
        per_topic = pd.Series(stats["chunks_per_topic"], name="Chunks").rename_axis("Topic").reset_index()
        y.plotly_chart(px.bar(per_topic, x="Topic", y="Chunks", title="Chunks by topic tag")
                       .update_layout(height=300, margin={"t": 40, "b": 10}), width="stretch")

        rows = [
            {"Company": key.split("/")[0], "File": key.split("/", 1)[1], "Indexed pages": pages}
            for key, pages in sorted(stats["pages_per_document"].items())
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
