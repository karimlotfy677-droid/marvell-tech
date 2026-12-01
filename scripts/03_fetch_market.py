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
from marvell_arb.sources import market, stooq

ap = argparse.ArgumentParser()
ap.add_argument("--start", default=config.PRICE_START)
ap.add_argument("--end", default=None, help="exclusive; default = through latest available")
ap.add_argument("--limit", type=int, default=None)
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
items = list(jobs.items())[: a.limit] if a.limit else list(jobs.items())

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


def try_providers(sym):
    """Yahoo first, then Stooq. Returns (df, provider, notes[list]); never raises for provider gaps."""
    global stooq_blocked
    notes = []
    try:
        df = market.fetch_daily(sym, a.start, a.end)
        if not df.empty:
            return df, "yahoo", notes
        notes.append("yahoo: no rows")
    except Exception as e:
        notes.append(f"yahoo error: {e!r}"[:120])
    if stooq_blocked:
        notes.append(f"stooq: BLOCKED/unavailable ({stooq_reason or 'bot challenge earlier this run'}); not bypassed")
        return None, None, notes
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
    return None, None, notes


for sym, (sid, kind) in items:
    ts = utcnow_iso()
    row = dict(series_id=sid, kind=kind, provider_symbol=sym, n_rows=0, first_date=None, last_date=None,
               retrieved_at=ts, provider=None)
    try:
        df, prov, notes = try_providers(sym)
        if df is None:
            blocked = any("BLOCKED" in n or "skipped (blocked" in n for n in notes)
            row.update(status="provider_blocked" if blocked else "no_data",
                       detail="; ".join(notes))
            cov.append(row); print(f"NO DATA  {sym}  [{'; '.join(notes)}]", flush=True); continue
        # Ticker-reuse guard: a series that STARTS after the earliest announcement of a deal using this
        # ticker cannot be that deal's security (tickers are recycled after delisting).
        first_ann = None if kind == "benchmark" else min(
            u.loc[(u.target_ticker == sym) | (u.acquirer_ticker == sym), "announce_date"])
        if first_ann is not None and df.date.min() > first_ann:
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
write_csv(pd.DataFrame(cov), config.PRICE_COVERAGE_CSV, "price_coverage")
c = pd.DataFrame(cov)
print(c.status.value_counts().to_string())
