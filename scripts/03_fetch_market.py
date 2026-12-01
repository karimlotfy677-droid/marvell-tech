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
from marvell_arb.sources import market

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
for sym, (sid, kind) in items:
    ts = utcnow_iso()
    try:
        df = market.fetch_daily(sym, a.start, a.end)
        if df.empty:
            cov.append(dict(series_id=sid, kind=kind, provider_symbol=sym, status="no_data", n_rows=0,
                            first_date=None, last_date=None, retrieved_at=ts,
                            detail="provider returned no rows (delisted/renamed/unknown symbol?)"))
            print(f"NO DATA  {sym}", flush=True); continue
        # Ticker-reuse guard: a series that STARTS after the earliest announcement of a deal using this
        # ticker cannot be that deal's security (tickers are recycled after delisting).
        first_ann = None if kind == "benchmark" else min(
            u.loc[(u.target_ticker == sym) | (u.acquirer_ticker == sym), "announce_date"])
        if first_ann is not None and df.date.min() > first_ann:
            cov.append(dict(series_id=sid, kind=kind, provider_symbol=sym, status="suspect_ticker_reuse",
                            n_rows=len(df), first_date=df.date.min(), last_date=df.date.max(), retrieved_at=ts,
                            detail=f"series starts {df.date.min()} after deal announce {first_ann}; likely a different, "
                                   "later issuer using a recycled ticker; NOT saved"))
            print(f"REUSE?   {sym} starts {df.date.min()} > {first_ann}", flush=True); continue
        fn = config.PRICES_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "_", sym) + ".csv")
        write_csv(df, fn, "daily_prices")
        cov.append(dict(series_id=sid, kind=kind, provider_symbol=sym, status="ok", n_rows=len(df),
                        first_date=df.date.min(), last_date=df.date.max(), retrieved_at=ts, detail=None))
        print(f"ok       {sym:8s} {len(df):6d} {df.date.min()}..{df.date.max()}", flush=True)
    except Exception as e:  # log + ledger, never silently drop
        cov.append(dict(series_id=sid, kind=kind, provider_symbol=sym, status="error", n_rows=0,
                        first_date=None, last_date=None, retrieved_at=ts, detail=repr(e)[:300]))
        print(f"ERROR    {sym}: {e!r}", flush=True)
write_csv(pd.DataFrame(cov), config.PRICE_COVERAGE_CSV, "price_coverage")
c = pd.DataFrame(cov)
print(c.status.value_counts().to_string())
