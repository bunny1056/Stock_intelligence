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
DISCLAIMER = "AI answers can be wrong. Check the cited pages. Not investment advice."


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
            st.markdown(f"**[{s.n}] {config.COMPANIES.get(s.company, {}).get('name', s.company)}**: "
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
    if rag_error:
        st.warning(rag_error)
    elif stats:
        c1, c2 = st.columns(2)
        c1.metric("Documents", stats["documents"])
        c2.metric("Chunks", f"{stats['chunks']:,}")
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Set OPENAI_API_KEY in your .env file.")
    st.caption(DISCLAIMER)

st.title("Stock Research")

tab_qa, tab_cmp, tab_dash, tab_corpus = st.tabs(["💬 Ask", "⚖️ Compare", "📊 Dashboard", "📚 Corpus"])

# ----------------------------------------------------------------------------- Ask

with tab_qa:
    f1, f2, f3 = st.columns(3)
    qa_companies = f1.multiselect(
        "Company", config.TICKERS, format_func=LABEL.get, placeholder="Select a company", key="qa_co"
    )
    qa_topic = TOPIC_OPTIONS[f2.selectbox("Focus", list(TOPIC_OPTIONS), key="qa_topic")]
    qa_docs = f3.multiselect(
        "Document", list(config.DOC_TYPE_LABELS), format_func=config.DOC_TYPE_LABELS.get,
        placeholder="Select a type", key="qa_docs",
    )
    qa_k = 6
    with st.expander("More options"):
        qa_k = st.slider("Passages to retrieve", 3, 12, 6, key="qa_k")

    history = st.session_state.setdefault("history", [])
    for role, payload in history:
        with st.chat_message(role):
            render_answer(payload) if role == "assistant" else st.markdown(payload)

    question = st.chat_input("Ask about growth, margins or risks", disabled=rag is None)
    if question:
        history.append(("user", question))
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching filings"):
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
    if history and st.button("Clear chat"):
        st.session_state["history"] = []
        st.rerun()

# ----------------------------------------------------------------------------- Compare

with tab_cmp:
    cmp_companies = st.multiselect(
        "Companies", config.TICKERS, format_func=LABEL.get, max_selections=5,
        placeholder="Select 2 to 5 companies", key="cmp_co",
    )
    c1, c2 = st.columns(2)
    cmp_topic = TOPIC_OPTIONS[c1.selectbox("Focus", list(TOPIC_OPTIONS), key="cmp_topic")]
    cmp_k = c2.select_slider("Depth", options=[2, 4, 6, 8], value=4, help="Passages per company")
    cmp_question = st.text_input("Question", placeholder="Compare growth, margins and risks")
    ready = rag is not None and len(cmp_companies) >= 2
    if st.button("Compare", type="primary", disabled=not ready):
        try:
            with st.spinner("Comparing"):
                result = rag.compare(
                    cmp_question or "Compare growth, margins and risks.",
                    cmp_companies, k_per_company=cmp_k, topic=cmp_topic,
                )
        except Exception as exc:  # noqa: BLE001
            show_failure(exc)
        else:
            render_answer(result)

# ----------------------------------------------------------------------------- Dashboard

with tab_dash:
    d1, d2 = st.columns([3, 1])
    picked = d1.multiselect(
        "Companies", config.TICKERS, format_func=LABEL.get, placeholder="Select a company", key="dash_co"
    )
    period = d2.selectbox("Period", ["6mo", "1y", "2y", "5y"], index=1)
    tickers = tuple(picked)

    if tickers:
        table, source = cached_metrics(tickers)
        if source == "sample":
            st.warning("Live data unavailable. Showing unsourced placeholder values.")
        st.dataframe(table, hide_index=True, width="stretch")

        numeric = [c for c in table.columns if c not in financial_data.ID_COLUMNS and table[c].notna().any()]
        if numeric:
            default_metric = numeric.index("ROE (%)") if "ROE (%)" in numeric else 0
            metric = st.selectbox("Metric", numeric, index=default_metric)
            chart_data = table.dropna(subset=[metric]).sort_values(metric, ascending=False)
            fig = px.bar(chart_data, x="Ticker", y=metric, color="Sector", text_auto=".1f", hover_data=["Company"])
            fig.update_layout(height=340, margin={"t": 20, "b": 10})
            st.plotly_chart(fig, width="stretch")

        if source == "live":
            prices = cached_prices(tickers, period)
            if not prices.empty:
                fig = px.line(prices, labels={"value": "Price index", "variable": "Ticker"})
                fig.update_layout(height=340, margin={"t": 10, "b": 10})
                st.plotly_chart(fig, width="stretch")
            with st.expander("Annual revenue and profit"):
                fin_ticker = st.selectbox("Company", list(tickers), format_func=LABEL.get, key="fin_co")
                fin = cached_financials(fin_ticker)
                if fin.empty:
                    st.caption("No annual data available.")
                else:
                    fig = px.bar(fin.reset_index(names="Year"), x="Year",
                                 y=["Revenue (₹ Cr)", "Net Income (₹ Cr)"], barmode="group")
                    fig.update_layout(height=300, margin={"t": 10, "b": 10}, legend_title=None)
                    st.plotly_chart(fig, width="stretch")
    else:
        st.caption("Select a company to see its metrics.")

# ----------------------------------------------------------------------------- Corpus

with tab_corpus:
    if not stats:
        st.caption("Nothing indexed yet. Run `python ingest.py`.")
    else:
        a, b, c = st.columns(3)
        a.metric("Documents", stats["documents"])
        b.metric("Pages", f"{stats['pages']:,}")
        c.metric("Chunks", f"{stats['chunks']:,}")

        indexed = sorted(stats["chunks_per_company"])
        company = st.selectbox(
            "Company", indexed, index=None, format_func=lambda t: LABEL.get(t, t), placeholder="Select a company"
        )
        if company:
            rows = [
                {"File": key.split("/", 1)[1], "Pages": pages}
                for key, pages in sorted(stats["pages_per_document"].items())
                if key.split("/")[0] == company
            ]
            st.metric("Chunks", f"{stats['chunks_per_company'][company]:,}")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
