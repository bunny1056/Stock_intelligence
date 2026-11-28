import pytest

import config
from rag_pipeline import IndexNotFoundError, StockResearchRAG
from tests.fakes import FakeLLM, FakeStore, doc


def make(docs_scores, text="Answer [1]."):
    store, llm = FakeStore(docs_scores), FakeLLM(text)
    return StockResearchRAG(vectorstore=store, llm=llm), store, llm


def test_missing_index_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VECTORSTORE_DIR", tmp_path)
    with pytest.raises(IndexNotFoundError):
        StockResearchRAG()


def test_ask_numbers_sources_and_prompts_llm():
    rag, _, llm = make([(doc("TCS", 1), 0.1), (doc("TCS", 2), 0.2)])
    ans = rag.ask("growth?", k=2)
    assert [s.n for s in ans.sources] == [1, 2]
    assert "[1] Company: TCS" in llm.prompts[0] and "[2] Company: TCS" in llm.prompts[0]
    assert ans.text == "Answer [1]."


def test_no_docs_skips_llm():
    rag, _, llm = make([])
    ans = rag.ask("anything")
    assert ans.sources == [] and "No relevant passages" in ans.text
    assert llm.prompts == []


def test_company_and_topic_filters_applied():
    rag, store, _ = make([(doc("TCS", 1, topic_risk=True), 0.1), (doc("INFY", 1, topic_risk=True), 0.1),
                          (doc("TCS", 2), 0.05)])
    ans = rag.ask("risks", companies=["TCS"], topic="risk", k=3)
    assert [s.company for s in ans.sources] == ["TCS"] and ans.sources[0].page == 1
    assert store.calls[0]["filter"] == {"company": "TCS", "topic_risk": True}


def test_doc_type_merge_sorted_by_distance():
    rag, _, _ = make([(doc("TCS", 1, doc_type="annual_report"), 0.5), (doc("TCS", 2, doc_type="concall"), 0.1)])
    docs = rag.retrieve("q", doc_types=["annual_report", "concall"], k=2)
    assert [d.metadata["doc_type"] for d in docs] == ["concall", "annual_report"]


def test_duplicates_removed():
    d = doc("TCS", 1)
    rag, _, _ = make([(d, 0.1), (d, 0.1)])
    assert len(rag.retrieve("q", k=5)) == 1


def test_multi_company_retrieval_is_balanced():
    rows = [(doc("TCS", i), 0.01 * i) for i in range(1, 6)] + [(doc("INFY", i), 0.5 + i) for i in range(1, 6)]
    rag, _, _ = make(rows)
    docs = rag.retrieve("q", companies=["TCS", "INFY"], k=4)
    assert sorted({d.metadata["company"] for d in docs}) == ["INFY", "TCS"]


def test_compare_uses_comparison_prompt_and_each_company():
    rows = [(doc("TCS", 1), 0.1), (doc("INFY", 1), 0.2)]
    rag, _, llm = make(rows)
    ans = rag.compare("compare", ["TCS", "INFY"], k_per_company=2)
    assert {s.company for s in ans.sources} == {"TCS", "INFY"}
    assert "table" in llm.prompts[0].lower()


def test_generate_answer_backwards_compatible():
    rag, _, _ = make([(doc("TCS", 1), 0.1)])
    assert rag.generate_answer("q") == "Answer [1]."
