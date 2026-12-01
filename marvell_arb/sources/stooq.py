"""Stooq daily-price provider (fallback for delisted US tickers Yahoo no longer serves).

Endpoint: https://stooq.com/q/d/l/?s={symbol}.us&i=d  -> CSV Date,Open,High,Low,Close,Volume.

Behaviour notes (documented, not hidden)
* Throttled + cached through io_utils.ThrottledSession; only genuine CSV bodies stay cached.
* Stooq currently fronts the endpoint with a JavaScript proof-of-work bot challenge for
  non-browser clients (observed 2026-12-01). We do NOT solve/bypass it: that would circumvent the
  site's access control. `StooqBlocked` is raised, the failed body is purged from cache, and the
  caller records status=provider_blocked in the coverage ledger. Prices are never fabricated.
* Stooq has no dividend-adjusted close, volume-only extras or corporate-action fields: adj_close,
  dividends, stock_splits are left blank (missing != 0).
"""
from __future__ import annotations
import io
import pandas as pd

from .. import config
from ..io_utils import ThrottledSession, utcnow_iso
from ..schemas import columns

SOURCE = "stooq.com daily CSV (unadjusted-for-dividends; free, unofficial)"
URL = "https://stooq.com/q/d/l/?s={sym}.us&i=d"
STOOQ_MAX_RPS = 0.5


class StooqBlocked(RuntimeError):
    """Stooq returned a bot challenge / non-CSV page instead of data."""


_session: ThrottledSession | None = None


def session() -> ThrottledSession:
    global _session
    if _session is None:
        _session = ThrottledSession(None, STOOQ_MAX_RPS, config.CACHE / "stooq")
    return _session


def parse_csv(body: bytes, symbol: str) -> pd.DataFrame:
    """Parse a Stooq CSV body into the daily_prices schema. Raises StooqBlocked on HTML."""
    cols = columns("daily_prices")
    text = body.decode("utf-8", errors="replace").strip()
    low = text[:200].lower()
    if "<html" in low or "<!doctype" in low or "__verify" in text[:2000]:
        raise StooqBlocked("bot-challenge/HTML page instead of CSV")
    if not text or low.startswith("no data") or not low.startswith("date"):
        return pd.DataFrame(columns=cols)
    raw = pd.read_csv(io.StringIO(text))
    raw = raw.rename(columns=str.lower)
    d = pd.to_datetime(raw["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = pd.DataFrame({
        "provider_symbol": symbol, "date": d, "asof_date": d,
        "open": raw["open"], "high": raw["high"], "low": raw["low"], "close": raw["close"],
        "adj_close": None, "volume": raw.get("volume"), "dividends": None, "stock_splits": None,
        "source": SOURCE, "retrieved_at": utcnow_iso()})
    out = out.dropna(subset=["date", "close"]).drop_duplicates(subset=["provider_symbol", "date"])
    return out.sort_values("date")[cols].reset_index(drop=True)


def fetch_daily(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    s = session()
    url = URL.format(sym=symbol.lower())
    body, meta = s.get(url)
    try:
        df = parse_csv(body, symbol)
    except StooqBlocked:
        for p in s._cache_paths(url):      # never keep a challenge page in the cache
            p.unlink(missing_ok=True)
        raise
    if meta.get("status") != 200:
        raise RuntimeError(f"Stooq HTTP {meta.get('status')}")
    df = df[df.date >= start]
    if end:
        df = df[df.date < end]
    return df.reset_index(drop=True)
