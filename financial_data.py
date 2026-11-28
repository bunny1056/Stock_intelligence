"""Market and fundamental data for the dashboard.

Live data comes from Yahoo Finance (via ``yfinance``). If it cannot be fetched, the dashboard
falls back to ``SAMPLE_FINANCIALS``: illustrative placeholder values that are NOT sourced from
company filings and must not be relied on. The caller is told which of the two it received.
"""
from __future__ import annotations

import pandas as pd

import config

SAMPLE_FINANCIALS = {
    "RELIANCE": {"revenue_growth": 12.4, "operating_margin": 17.8, "net_margin": 8.9},
    "TCS": {"revenue_growth": 6.8, "operating_margin": 26.4, "net_margin": 19.2},
    "INFY": {"revenue_growth": 4.2, "operating_margin": 24.1, "net_margin": 18.3},
    "HDFCBANK": {"revenue_growth": 15.1, "operating_margin": 31.2, "net_margin": 18.7},
    "ICICIBANK": {"revenue_growth": 17.3, "operating_margin": 32.1, "net_margin": 19.1},
    "ITC": {"revenue_growth": 8.1, "operating_margin": 35.7, "net_margin": 27.4},
    "HINDUNILVR": {"revenue_growth": 5.6, "operating_margin": 23.8, "net_margin": 17.2},
    "MARUTI": {"revenue_growth": 12.8, "operating_margin": 11.9, "net_margin": 8.4},
    "SUNPHARMA": {"revenue_growth": 10.7, "operating_margin": 26.8, "net_margin": 20.1},
    "BHARTIARTL": {"revenue_growth": 13.5, "operating_margin": 51.4, "net_margin": 11.7},
}

# Yahoo Finance field -> (column name, kind). pct: ratio shown as %, cr: rupees shown in ₹ crore.
LIVE_FIELDS = {
    "marketCap": ("Market Cap (₹ Cr)", "cr"),
    "trailingPE": ("P/E", "x"),
    "priceToBook": ("P/B", "x"),
    "returnOnEquity": ("ROE (%)", "pct"),
    "operatingMargins": ("Operating Margin (%)", "pct"),
    "profitMargins": ("Net Margin (%)", "pct"),
    "revenueGrowth": ("Revenue Growth (%)", "pct"),
    "debtToEquity": ("Debt/Equity", "de"),
}
ID_COLUMNS = ["Ticker", "Company", "Sector"]


def _yf():
    import yfinance as yf

    return yf


def _selected(tickers):
    return [t for t in (tickers or config.TICKERS) if t in config.COMPANIES]


def sample_metrics(tickers=None) -> pd.DataFrame:
    """Illustrative placeholder metrics (not sourced)."""
    rows = []
    for ticker in _selected(tickers):
        info, sample = config.COMPANIES[ticker], SAMPLE_FINANCIALS[ticker]
        rows.append(
            {
                "Ticker": ticker,
                "Company": info["name"],
                "Sector": info["sector"],
                "Revenue Growth (%)": sample["revenue_growth"],
                "Operating Margin (%)": sample["operating_margin"],
                "Net Margin (%)": sample["net_margin"],
            }
        )
    return pd.DataFrame(rows)


def get_metrics() -> pd.DataFrame:
    """Backwards-compatible alias for the placeholder metrics table."""
    return sample_metrics()


def _convert(key, kind, value):
    if value is None:
        return None
    if kind == "pct":
        return round(value * 100, 2)
    if kind == "cr":
        return round(value / 1e7)
    if kind == "de":  # Yahoo reports debt/equity as a percentage
        return round(value / 100, 2)
    return round(value, 2)


def live_snapshot(tickers=None) -> pd.DataFrame:
    """One row per company from Yahoo Finance. Missing values are ``None``."""
    yf = _yf()
    rows = []
    for ticker in _selected(tickers):
        info_meta = config.COMPANIES[ticker]
        row = {"Ticker": ticker, "Company": info_meta["name"], "Sector": info_meta["sector"]}
        try:
            info = yf.Ticker(info_meta["yf"]).info or {}
        except Exception:  # noqa: BLE001 - network/parsing errors just mean "no data"
            info = {}
        row["Price (₹)"] = info.get("currentPrice") or info.get("regularMarketPrice")
        for key, (column, kind) in LIVE_FIELDS.items():
            row[column] = _convert(key, kind, info.get(key))
        rows.append(row)
    return pd.DataFrame(rows)


def dashboard_metrics(tickers=None) -> tuple[pd.DataFrame, str]:
    """Return ``(table, source)`` where source is ``"live"`` or ``"sample"``."""
    try:
        live = live_snapshot(tickers)
    except Exception:  # noqa: BLE001
        live = pd.DataFrame()
    metric_columns = [c for c in live.columns if c not in ID_COLUMNS]
    if not live.empty and live[metric_columns].notna().any().any():
        return live, "live"
    return sample_metrics(tickers), "sample"


def price_history(tickers, period: str = "1y") -> pd.DataFrame:
    """Daily closing prices rebased to 100 at the start of the period (one column per ticker)."""
    tickers = _selected(tickers)
    if not tickers:
        return pd.DataFrame()
    symbols = [config.COMPANIES[t]["yf"] for t in tickers]
    try:
        data = _yf().download(symbols, period=period, auto_adjust=True, progress=False)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()
    if data is None or data.empty:
        return pd.DataFrame()
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(symbols[0])
    close = close.rename(columns={config.COMPANIES[t]["yf"]: t for t in tickers}).dropna(how="all")
    if close.empty:
        return pd.DataFrame()
    return close / close.bfill().iloc[0] * 100


def annual_financials(ticker: str) -> pd.DataFrame:
    """Revenue, net income and net margin by fiscal year, in ₹ crore."""
    if ticker not in config.COMPANIES:
        return pd.DataFrame()
    try:
        income = _yf().Ticker(config.COMPANIES[ticker]["yf"]).income_stmt
    except Exception:  # noqa: BLE001
        return pd.DataFrame()
    if income is None or income.empty:
        return pd.DataFrame()

    def row(*names):
        for name in names:
            if name in income.index:
                return income.loc[name]
        return None

    revenue, profit = row("Total Revenue", "Operating Revenue"), row("Net Income")
    if revenue is None or profit is None:
        return pd.DataFrame()
    frame = pd.DataFrame({"Revenue (₹ Cr)": revenue / 1e7, "Net Income (₹ Cr)": profit / 1e7}).dropna()
    frame["Net Margin (%)"] = (frame["Net Income (₹ Cr)"] / frame["Revenue (₹ Cr)"] * 100).round(1)
    frame.index = [f"FY{pd.Timestamp(i).year}" for i in frame.index]
    for column in ("Revenue (₹ Cr)", "Net Income (₹ Cr)"):
        frame[column] = frame[column].round().astype("int64")
    return frame.sort_index()
