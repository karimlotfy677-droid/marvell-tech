"""Alpha Vantage TIME_SERIES_DAILY provider (fallback for delisted tickers Yahoo no longer serves).

Endpoint: https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol=SYM&outputsize=...&datatype=csv

Behaviour notes (documented, not hidden; probed 2026-12-01 with a free key)
* `outputsize=full` is a PREMIUM feature (returns a JSON "Information" body). The free tier serves
  `outputsize=compact` = the most recent 100 trading bars. For a delisted ticker "most recent" means the
  100 sessions ending at delisting, i.e. real but PARTIAL (tail-only) history. Default is compact;
  set ALPHAVANTAGE_OUTPUTSIZE=full if the key is premium.
* Free tier ~5 requests/min and ~25/day. We sleep >=15s between calls and stop at the first
  rate-limit message (`AlphaVantageRateLimited`); callers mark remaining symbols `provider_rate_limited`.
* Prices are split-adjusted-only raw OHLCV (TIME_SERIES_DAILY, not _ADJUSTED): adj_close/dividends/
  stock_splits left blank (missing != 0).
* Key: env ALPHAVANTAGE_API_KEY, else the gitignored file .secrets/alphavantage.key. NEVER committed and
  never written to cache/logs (cache is keyed by symbol+outputsize, not by URL).
"""
from __future__ import annotations
import io, os
import pandas as pd

from .. import config
from ..io_utils import ThrottledSession, utcnow_iso
from ..schemas import columns

SOURCE = "alphavantage.co TIME_SERIES_DAILY (free tier; raw, no dividend adjustment)"
URL = "https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={sym}&outputsize={size}&apikey={key}&datatype=csv"
AV_MAX_RPS = 1 / 15.0          # <= 4/min, safely under the 5/min free limit
KEY_FILE = config.ROOT / ".secrets" / "alphavantage.key"
CACHE_DIR = config.CACHE / "alphavantage"


class AlphaVantageError(RuntimeError):
    pass


class AlphaVantageRateLimited(AlphaVantageError):
    """Per-minute/per-day quota hit: stop calling, mark remaining symbols provider_rate_limited."""


class AlphaVantagePremium(AlphaVantageError):
    """Endpoint/parameter requires a premium key."""


def api_key() -> str:
    k = os.environ.get("ALPHAVANTAGE_API_KEY") or (KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")
    if not k:
        raise AlphaVantageError("no API key: set ALPHAVANTAGE_API_KEY or create .secrets/alphavantage.key")
    return k


def redact(msg: str) -> str:
    """Provider messages can echo the API key (the rate-limit notice does). Never let it into ledgers/logs."""
    import re
    msg = re.sub(r"[A-Z0-9]{16}", "***REDACTED***", msg)      # AV keys are 16 upper-alnum chars
    for k in (os.environ.get("ALPHAVANTAGE_API_KEY"), KEY_FILE.read_text().strip() if KEY_FILE.exists() else None):
        if k:
            msg = msg.replace(k, "***REDACTED***")
    return msg


def outputsize() -> str:
    return os.environ.get("ALPHAVANTAGE_OUTPUTSIZE", "compact")


_session: ThrottledSession | None = None


def session() -> ThrottledSession:
    global _session
    if _session is None:
        _session = ThrottledSession(None, AV_MAX_RPS, None)    # we cache by symbol ourselves (URL holds the key)
    return _session


def parse_csv(body: bytes, symbol: str) -> pd.DataFrame:
    """Parse body into the daily_prices schema. Raises on rate-limit/premium/error JSON; empty df if no rows."""
    cols = columns("daily_prices")
    text = body.decode("utf-8", errors="replace").strip()
    if text == "{}":
        return pd.DataFrame(columns=cols)                  # empty JSON object: provider has nothing for the symbol
    if text.startswith("{") or "<html" in text[:200].lower():
        low = text.lower()
        text = redact(text)
        if "premium" in low and "rate limit" not in low and "per day" not in low:
            raise AlphaVantagePremium(text[:200].replace("\n", " "))
        if any(s in low for s in ("rate limit", "per day", "per minute", "call frequency", "spreading out")):
            raise AlphaVantageRateLimited(text[:200].replace("\n", " "))
        if "error message" in low or "invalid api call" in low:
            return pd.DataFrame(columns=cols)             # unknown symbol: genuinely no data
        raise AlphaVantageError("unrecognised JSON body: " + text[:200].replace("\n", " "))
    if not text.lower().startswith("timestamp"):
        raise AlphaVantageError("unrecognised body: " + text[:120])
    raw = pd.read_csv(io.StringIO(text)).rename(columns=str.lower)
    d = pd.to_datetime(raw["timestamp"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = pd.DataFrame({
        "provider_symbol": symbol, "date": d, "asof_date": d,
        "open": raw["open"], "high": raw["high"], "low": raw["low"], "close": raw["close"],
        "adj_close": None, "volume": raw.get("volume"), "dividends": None, "stock_splits": None,
        "source": SOURCE, "retrieved_at": utcnow_iso()})
    out = out.dropna(subset=["date", "close"]).drop_duplicates(subset=["provider_symbol", "date"])
    # OHLC sanity: drop (never repair) impossible bars; callers can see the count in `dropped_bad_ohlc`
    ok = (out.high >= out.low) & (out.close > 0) & (out.open > 0) & (out.low > 0) & \
         (out.close <= out.high * 1.0000001) & (out.close >= out.low * 0.9999999)
    out.attrs["dropped_bad_ohlc"] = int((~ok).sum())
    out = out[ok]
    return out.sort_values("date")[cols].reset_index(drop=True)


def fetch_daily(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    size = outputsize()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cf = CACHE_DIR / f"{symbol}_{size}.csv"
    if cf.exists():
        body = cf.read_bytes()
    else:
        resp, meta = session().get(URL.format(sym=symbol, size=size, key=api_key()), use_cache=False)
        if meta.get("status") != 200:
            raise AlphaVantageError(f"HTTP {meta.get('status')}")
        body = resp
    df = parse_csv(body, symbol)           # raises on rate limit/premium BEFORE anything is cached
    if not cf.exists() and body.lstrip().lower().startswith(b"timestamp"):
        cf.write_bytes(body)               # cache only genuine CSV bodies
    dropped = df.attrs.get("dropped_bad_ohlc", 0)
    df = df[df.date >= start]
    if end:
        df = df[df.date < end]
    df = df.reset_index(drop=True)
    df.attrs["dropped_bad_ohlc"] = dropped
    df.attrs["outputsize"] = size
    return df
