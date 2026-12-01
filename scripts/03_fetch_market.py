#!/usr/bin/env python3
"""Pull daily prices for every deal ticker + benchmarks -> data/prices/*.csv.

Usage: 03_fetch_market.py [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--limit N]
Writes data/prices/<SYMBOL>.csv per series and data/prices/price_coverage.csv (ledger
of every attempted series, including failures/no-data).
"""
import argparse, sys, re; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from marvell_arb import config, universe
from marvell_arb.io_utils import write_csv, utcnow_iso
from marvell_arb.sources import market, stooq, alphavantage as av

ap = argparse.ArgumentParser()
ap.add_argument("--start", default=config.PRICE_START)
ap.add_argument("--end", default=None, help="exclusive; default = through latest available")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--missing-only", action="store_true",
                help="re-try only securities not `ok` in the existing ledger (merges into it); this is the "
                     "'top-up' mode for Alpha Vantage's daily quota")
ap.add_argument("--max-av-calls", type=int, default=25, help="stop after this many live Alpha Vantage requests")
a = ap.parse_args()

u = universe.load_universe()
jobs = {}  # symbol -> (series_id, kind)
for _, d in u.iterrows():
    for role in ("target", "acquirer"):
        t = d[f"{role}_ticker"]
        if pd.isna(t):
            continue
        if role == "target" and d.target_public == "false":
            continue
        jobs.setdefault(t, (t, role))
        if jobs[t][1] != role and jobs[t][1] != "target":   # a ticker used as both: label by first role seen
            pass
for bid, (sym, desc, kind) in config.BENCHMARKS.items():
    jobs[sym] = (bid, "benchmark")
items = list(jobs.items())
prev = None
if a.missing_only:
    prev = pd.read_csv(config.PRICE_COVERAGE_CSV, dtype=str, keep_default_na=False, na_values=[""]).set_index("series_id")
    keep = {s for s in prev.index if prev.loc[s, "status"] != "ok" and prev.loc[s, "kind"] != "benchmark"}
    items = [(k, v) for k, v in items if k in keep]
    # completed deals first (they gate the return model), then terminated/withdrawn/active
    prio = {"completed": 0, "terminated": 1, "withdrawn": 2, "active": 3}
    def _p(sym):
        o = u.loc[(u.target_ticker == sym) | (u.acquirer_ticker == sym), "outcome"]
        return min([prio.get(x, 9) for x in o] or [9])
    items.sort(key=lambda kv: _p(kv[0]))
if a.limit:
    items = items[: a.limit]

cov = []
stooq_blocked = False   # circuit breaker: once Stooq serves a bot challenge, stop hitting it this run
stooq_reason = None
# Control probe: a live ticker (AAPL) must return data, otherwise Stooq is unavailable to scripts and a
# per-ticker "no rows" would be misleading (we would be mislabelling provider failure as delisting).
try:
    _c = stooq.fetch_daily("AAPL", "2024-01-01", "2024-02-01")
    if _c.empty:
        raise RuntimeError("control ticker AAPL returned no rows")
    print(f"stooq control probe OK ({len(_c)} rows)")
except Exception as _e:
    stooq_blocked = True
    stooq_reason = f"control probe AAPL failed: {_e!r}"[:150]
    print(f"STOOQ UNAVAILABLE to scripted clients: {stooq_reason}  (not bypassed)")


av_limited = None       # set to the provider message once Alpha Vantage rate-limits us: STOP calling
av_calls = 0
TODAY = utcnow_iso()[:10]


def try_providers(sym, skip_primary=False):
    """Yahoo -> Stooq -> Alpha Vantage. Returns (df, provider, notes[list]); never raises for provider gaps.
    `skip_primary` (re-try of a suspect_ticker_reuse series): Yahoo/Stooq would just return the same series."""
    global stooq_blocked, av_limited, av_calls
    notes = []
    if not skip_primary:
        try:
            df = market.fetch_daily(sym, a.start, a.end)
            if not df.empty:
                return df, "yahoo", notes
            notes.append("yahoo: no rows")
        except Exception as e:
            notes.append(f"yahoo error: {e!r}"[:120])
        if stooq_blocked:
            notes.append(f"stooq: BLOCKED/unavailable ({stooq_reason or 'bot challenge earlier this run'}); not bypassed")
        else:
            try:
                df = stooq.fetch_daily(sym, a.start, a.end)
                if not df.empty:
                    return df, "stooq", notes
                notes.append("stooq: no rows")
            except stooq.StooqBlocked as e:
                stooq_blocked = True
                notes.append(f"stooq: BLOCKED ({e}); not bypassed")
            except Exception as e:
                notes.append(f"stooq error: {e!r}"[:120])
    # Alpha Vantage fallback (free tier: compact = last 100 bars; full is premium)
    cached = (av.CACHE_DIR / f"{sym}_{av.outputsize()}.csv").exists()
    if av_limited and not cached:
        notes.append(f"alphavantage: RATE_LIMITED earlier this run ({av_limited}); not called")
        return None, None, notes
    if not cached and av_calls >= a.max_av_calls:
        av_limited = f"local cap --max-av-calls={a.max_av_calls} reached"
        notes.append(f"alphavantage: RATE_LIMITED ({av_limited}); not called")
        return None, None, notes
    try:
        if not cached:
            av_calls += 1
        df = av.fetch_daily(sym, a.start, a.end)
        if not df.empty:
            nb = df.attrs.get("dropped_bad_ohlc", 0)
            notes.append(f"alphavantage {df.attrs.get('outputsize')}" + (f"; dropped {nb} bad-OHLC bars" if nb else ""))
            return df, "alphavantage", notes
        notes.append("alphavantage: no rows")
    except av.AlphaVantageRateLimited as e:
        av_limited = av.redact(str(e))[:120]
        notes.append(f"alphavantage: RATE_LIMITED ({av_limited})")
    except av.AlphaVantagePremium as e:
        notes.append(f"alphavantage: PREMIUM_REQUIRED ({av.redact(str(e))[:100]})")
    except Exception as e:
        notes.append(av.redact(f"alphavantage error: {e!r}")[:120])
    return None, None, notes


def tail_guard(sym, df):
    """Alpha Vantage free tier serves only the last 100 bars, so the start-date reuse test cannot be applied
    (the series legitimately starts after announce). Substitute test: a delisted target's series must END at its
    delisting, i.e. not be live today; and for COMPLETED deals the last bar must sit within 10 days of the
    resolution (closing) date. A recycled ticker (a different, later issuer) would run to the present.
    Returns a reason string if the series must be rejected, else None."""
    last = df.date.max()
    if last >= (pd.Timestamp(TODAY) - pd.Timedelta(days=14)).strftime("%Y-%m-%d"):
        return f"tail series is still live (last bar {last}); cannot verify it is the deal target vs a recycled ticker"
    for _, d in u.loc[u.target_ticker == sym].iterrows():
        if d.outcome == "completed" and isinstance(d.resolution_date, str):
            gap = (pd.Timestamp(d.resolution_date) - pd.Timestamp(last)).days
            if abs(gap) > 10:
                return f"last bar {last} is {gap}d from {d.deal_id} closing {d.resolution_date} (>10d): not the same security"
    return None


for sym, (sid, kind) in items:
    ts = utcnow_iso()
    row = dict(series_id=sid, kind=kind, provider_symbol=sym, n_rows=0, first_date=None, last_date=None,
               retrieved_at=ts, provider=None)
    try:
        skip_primary = bool(prev is not None and sym in prev.index and prev.loc[sym, "status"] == "suspect_ticker_reuse")
        df, prov, notes = try_providers(sym, skip_primary)
        if df is None:
            blocked = any("BLOCKED" in n or "skipped (blocked" in n for n in notes)
            limited = any("RATE_LIMITED" in n for n in notes)
            row.update(status="provider_rate_limited" if limited else ("provider_blocked" if blocked else "no_data"),
                       detail="; ".join(notes))
            cov.append(row); print(f"NO DATA  {sym}  [{'; '.join(notes)}]", flush=True); continue
        # Ticker-reuse guard: a series that STARTS after the earliest announcement of a deal using this
        # ticker cannot be that deal's security (tickers are recycled after delisting).
        first_ann = None if kind == "benchmark" else min(
            u.loc[(u.target_ticker == sym) | (u.acquirer_ticker == sym), "announce_date"])
        if prov == "alphavantage" and kind == "target":
            why = tail_guard(sym, df)
            if why:
                row.update(status="suspect_ticker_reuse", n_rows=len(df), first_date=df.date.min(),
                           last_date=df.date.max(), provider=prov, detail=f"alphavantage: {why}; NOT saved")
                cov.append(row); print(f"REUSE?   {sym} {why}", flush=True); continue
        elif first_ann is not None and df.date.min() > first_ann:
            row.update(status="suspect_ticker_reuse", n_rows=len(df), first_date=df.date.min(),
                       last_date=df.date.max(), provider=prov,
                       detail=f"{prov}: series starts {df.date.min()} after deal announce {first_ann}; likely a different, "
                              "later issuer using a recycled ticker; NOT saved")
            cov.append(row); print(f"REUSE?   {sym} starts {df.date.min()} > {first_ann}", flush=True); continue
        fn = config.PRICES_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "_", sym) + ".csv")
        write_csv(df, fn, "daily_prices")
        row.update(status="ok", n_rows=len(df), first_date=df.date.min(), last_date=df.date.max(), provider=prov,
                   detail="; ".join(notes) or None)
        cov.append(row)
        print(f"ok       {sym:8s} {len(df):6d} {df.date.min()}..{df.date.max()} [{prov}]", flush=True)
    except Exception as e:  # log + ledger, never silently drop
        row.update(status="error", detail=repr(e)[:300]); cov.append(row)
        print(f"ERROR    {sym}: {e!r}", flush=True)
c = pd.DataFrame(cov)
if prev is not None:      # merge: re-tried rows replace their old ledger rows; everything else is kept as is
    old = prev.reset_index()
    old = old[~old.series_id.isin(c.series_id)]
    c = pd.concat([old, c], ignore_index=True)
write_csv(c, config.PRICE_COVERAGE_CSV, "price_coverage")
print(f"alphavantage live calls this run: {av_calls}")
print(c.status.value_counts().to_string())
