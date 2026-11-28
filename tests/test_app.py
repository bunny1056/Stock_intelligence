"""Smoke test: the Streamlit app renders without an index or API key."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_renders_without_index(monkeypatch, tmp_path):
    import config

    monkeypatch.setattr(config, "VECTORSTORE_DIR", tmp_path)
    monkeypatch.setattr(config, "INDEX_STATS_FILE", tmp_path / "index_stats.json")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert any("No index found" in w.value for w in at.sidebar.warning)
