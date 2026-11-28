import pandas as pd

import financial_data as fd


class FakeYF:
    def __init__(self, info=None, fail=False):
        self.info, self.fail = info or {}, fail

    def Ticker(self, symbol):  # noqa: N802 - mirrors yfinance
        if self.fail:
            raise RuntimeError("network down")
        return type("T", (), {"info": self.info})()

    def download(self, symbols, **kwargs):
        if self.fail:
            raise RuntimeError("network down")
        idx = pd.date_range("2025-01-01", periods=3)
        cols = pd.MultiIndex.from_product([["Close"], symbols])
        return pd.DataFrame([[100.0] * len(symbols), [110.0] * len(symbols), [120.0] * len(symbols)],
                            index=idx, columns=cols)


def test_sample_metrics_has_requested_tickers():
    df = fd.sample_metrics(["TCS", "INFY"])
    assert list(df["Ticker"]) == ["TCS", "INFY"]


def test_dashboard_falls_back_to_sample_when_yf_fails(monkeypatch):
    monkeypatch.setattr(fd, "_yf", lambda: FakeYF(fail=True))
    df, source = fd.dashboard_metrics(["TCS"])
    assert source == "sample" and not df.empty


def test_dashboard_falls_back_when_yf_missing(monkeypatch):
    def missing():
        raise ImportError("no yfinance")

    monkeypatch.setattr(fd, "_yf", missing)
    assert fd.dashboard_metrics(["TCS"])[1] == "sample"


def test_price_history_rebased_to_100(monkeypatch):
    monkeypatch.setattr(fd, "_yf", lambda: FakeYF())
    df = fd.price_history(["TCS", "INFY"], "6mo")
    assert list(df.columns) == ["TCS", "INFY"]
    assert df.iloc[0].tolist() == [100.0, 100.0] and df.iloc[-1].tolist() == [120.0, 120.0]


def test_price_history_failure_returns_empty(monkeypatch):
    monkeypatch.setattr(fd, "_yf", lambda: FakeYF(fail=True))
    assert fd.price_history(["TCS"]).empty
