"""FRED macro series.

Vintage handling (be explicit about what we do NOT have)
--------------------------------------------------------
* Keyless mode (default): `fredgraph.csv` returns only the LATEST-REVISED history. This is
  NOT point-in-time for revised series (CPI, payrolls, GDP, M2, INDPRO...). We therefore
  attach a CONSERVATIVE `available_date = observation_date + lag_days(series)` and label
  rows `availability_basis=conservative_lag_rule`, `vintage_date` blank. Revisions made after
  the original release are still baked into the VALUES (mild look-ahead on values, none on
  timing). Daily market series (yields, VIX, spreads) are essentially unrevised.
  Keyless ALFRED endpoints returned HTTP errors when tested, so true vintages are unavailable here.
* Keyed mode: if env FRED_API_KEY is set, `fetch_series_alfred` downloads the full vintage
  history (realtime_start=1776-07-04..9999-12-31) so that value-as-first-published is
  available with `available_date = realtime_start` (basis alfred_realtime_start).
  This path is implemented but NOT exercised in this build (no key provided).
* `available_date` is always strictly after `observation_date` (no same-day availability).
"""
from __future__ import annotations
import io
import pandas as pd
from datetime import timedelta

from .. import config
from ..io_utils import ThrottledSession, utcnow_iso
from ..schemas import columns


def fred_session() -> ThrottledSession:
    return ThrottledSession(None, 2.0,
                             config.CACHE / "fred")


def fetch_series_latest(http: ThrottledSession, series_id: str, start: str) -> tuple[pd.DataFrame, dict]:
    url = f"{config.FRED_CSV_URL}?id={series_id}&cosd={start}"
    body, meta = http.get(url)
    if meta["status"] != 200:
        raise RuntimeError(f"FRED {series_id}: HTTP {meta['status']}")
    df = pd.read_csv(io.BytesIO(body), dtype=str)
    df.columns = ["observation_date", "raw"]
    return df, meta


def to_observations(df: pd.DataFrame, series_id: str, lag_days: int, retrieved_at: str) -> pd.DataFrame:
    """FRED marks missing as '.' or blank: keep as blank value (NOT zero, NOT dropped silently:
    counted in master n_missing). Rows with missing values are retained."""
    v = pd.to_numeric(df["raw"].replace(".", None), errors="coerce")
    obs = pd.to_datetime(df["observation_date"])
    out = pd.DataFrame({
        "series_id": series_id, "observation_date": obs.dt.strftime("%Y-%m-%d"), "value": v,
        "available_date": (obs + pd.to_timedelta(lag_days, unit="D")).dt.strftime("%Y-%m-%d"),
        "availability_basis": "conservative_lag_rule", "vintage_date": None, "retrieved_at": retrieved_at})
    return out[columns("macro_observations")]


def fetch_series_alfred(http: ThrottledSession, series_id: str, api_key: str) -> pd.DataFrame:
    """True vintage download (requires FRED_API_KEY). UNTESTED in this build."""
    import json
    url = ("https://api.stlouisfed.org/fred/series/observations?series_id=%s&api_key=%s&file_type=json"
           "&realtime_start=1776-07-04&realtime_end=9999-12-31&limit=100000" % (series_id, api_key))
    body, meta = http.get(url, use_cache=False)   # never cache URLs containing the key
    d = json.loads(body)
    ra = utcnow_iso()
    rows = [dict(series_id=series_id, observation_date=o["date"],
                 value=None if o["value"] == "." else float(o["value"]),
                 available_date=o["realtime_start"], availability_basis="alfred_realtime_start",
                 vintage_date=o["realtime_start"], retrieved_at=ra) for o in d.get("observations", [])]
    return pd.DataFrame(rows, columns=columns("macro_observations"))
