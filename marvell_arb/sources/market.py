"""Daily prices via yfinance (free, unofficial Yahoo data; NOT exchange-certified).

Limitations (documented, not hidden)
* Yahoo `Close` is split-adjusted but NOT dividend-adjusted; `Adj Close` is dividend+split
  adjusted as of RETRIEVAL time. The level of adj_close therefore embeds dividends paid
  after each date: use it for returns, never as a point-in-time price level.
  We store both: `close` (split-adjusted raw) and `adj_close`.
* Delisted/renamed tickers frequently return no data (survivorship bias): these are
  logged in price_coverage.csv with status=no_data, never silently dropped.
* No forward-filling or interpolation. Missing values stay blank.
* Every row carries `date` and `asof_date` (== trading date, i.e. the earliest moment the
  EOD bar existed) plus `retrieved_at` and `source`.
"""
from __future__ import annotations
import logging
import pandas as pd
import yfinance as yf

from ..io_utils import utcnow_iso
from ..schemas import columns

log = logging.getLogger("marvell_arb.market")
SOURCE = "yfinance(Yahoo Finance, auto_adjust=False)"


def fetch_daily(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Return daily bars in the `daily_prices` schema ([] rows if provider has nothing)."""
    cols = columns("daily_prices")
    raw = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=False, actions=True, raise_errors=False)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols)
    raw = raw.reset_index()
    raw["Date"] = pd.to_datetime(raw["Date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
    out = pd.DataFrame({
        "provider_symbol": symbol, "date": raw["Date"], "asof_date": raw["Date"],
        "open": raw["Open"], "high": raw["High"], "low": raw["Low"], "close": raw["Close"],
        "adj_close": raw.get("Adj Close"), "volume": raw["Volume"],
        "dividends": raw.get("Dividends"), "stock_splits": raw.get("Stock Splits"),
        "source": SOURCE, "retrieved_at": utcnow_iso()})
    # Yahoo reports 0 for no-dividend / no-split days; those are true "no action" zeros and are
    # kept as 0. Volume==0 on a bar with price is kept (provider value), flagged downstream.
    # Yahoo returns float32-derived noise (21.049999237...): round to 6 dp (no information lost).
    for c in ("open", "high", "low", "close", "adj_close"):
        out[c] = out[c].round(6)
    out = out.drop_duplicates(subset=["provider_symbol", "date"]).dropna(subset=["close"])
    return out[cols].reset_index(drop=True)
