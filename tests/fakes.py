"""Small test doubles so the suite needs no network, API key or FAISS index."""
from dataclasses import dataclass

from langchain_core.documents import Document


class FakeStore:
    """Mimics ``similarity_search_with_score`` with dict-equality filters."""

    def __init__(self, scored_docs):
        self.scored_docs = scored_docs  # list of (Document, distance)
        self.calls = []

    def similarity_search_with_score(self, query, k=4, filter=None, fetch_k=20):
        self.calls.append({"query": query, "k": k, "filter": filter})
        hits = [
            (d, s) for d, s in self.scored_docs
            if all(d.metadata.get(key) == val for key, val in (filter or {}).items())
        ]
        return sorted(hits, key=lambda h: h[1])[:k]


@dataclass
class FakeResponse:
    content: str


class FakeLLM:
    def __init__(self, text="Answer [1]."):
        self.text = text
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return FakeResponse(self.text)


def doc(company, page, text="Revenue grew strongly.", doc_type="annual_report", **extra):
    meta = {"company": company, "source": f"{company}_{doc_type}_FY24.pdf", "doc_type": doc_type,
            "period": "FY24", "page": page, **extra}
    return Document(page_content=f"{text} {company} p{page}", metadata=meta)
