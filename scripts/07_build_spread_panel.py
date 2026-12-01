#!/usr/bin/env python3
"""Build data/processed/deal_spread_daily.csv (+ post-event paths + exclusion ledger).

Rules (SPEC 9 / 9.1 / 8)
* Window: first trading day STRICTLY AFTER announce_date (announcement timing within the day is unknown;
  conservative next-session convention) through the last trading day BEFORE resolution_date (the
  closing/termination day and later are post-event and excluded). Active deals run to the latest date.
* Prices: unadjusted-for-dividend trading-currency `close` (Yahoo Close is split-adjusted only).
* A row exists only if every REQUIRED leg has a real close that date. No forward-fill.
* Expected close: resolved deals use the realized resolution_date (EX-POST: valid for retrospective
  spread/return labelling, NOT a live feature); active deals use config.EXPECTED_CLOSE.
"""
import sys, re; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from marvell_arb import config, universe
from marvell_arb.io_utils import write_csv

u = universe.load_universe()
cov = pd.read_csv(config.PRICE_COVERAGE_CSV, dtype=str, keep_default_na=False, na_values=[""]).set_index("series_id")
fl = lambda x: None if pd.isna(x) else float(x)


def load(sym):
    """-> (Series close indexed by date str, provider) or (None, reason)"""
    if pd.isna(sym) or sym not in cov.index:
        return None, "no_ticker_or_not_fetched"
    r = cov.loc[sym]
    if r.status != "ok":
        return None, r.status
    f = config.PRICES_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "_", sym) + ".csv")
    df = pd.read_csv(f, dtype={"date": str}).dropna(subset=["close"]).drop_duplicates("date")
    return df.set_index("date").close.astype(float), r.provider


def terms(d):
    ct = d.consideration_type
    cash = fl(d.cash_per_share) if pd.notna(d.cash_per_share) else fl(d.offer_price_per_share)
    ratio = fl(d.exchange_ratio)
    if ct == "cash":
        return (cash, None) if cash is not None else None
    if ct == "stock":
        return (0.0, ratio) if ratio is not None else None   # fixed ratio, no cash leg
    if ct == "mixed":
        return (cash, ratio) if cash is not None and ratio is not None else None
    return None


panel, post, excl = [], [], []
for _, d in u.iterrows():
    base = dict(deal_id=d.deal_id, outcome=d.outcome, consideration_type=d.consideration_type)
    def skip(reason, **kw):
        excl.append({**base, "n_rows": 0, "n_window_days": None, "n_dropped_missing_leg": None, "reason": reason, **kw})
    if d.target_public != "true" and d.target_public is not True:
        skip("target_not_public"); continue
    if d.currency != "USD":
        skip("non_usd_currency"); continue
    t = terms(d)
    if t is None:
        skip("contract_terms_incomplete (cash/ratio component null in universe; not guessed)"); continue
    cash, ratio = t
    tgt, tprov = load(d.target_ticker)
    if tgt is None:
        skip(f"target_price_unavailable:{tprov}"); continue
    need_acq = d.consideration_type in ("stock", "mixed")
    acq, aprov = (load(d.acquirer_ticker) if need_acq else (None, None))
    if need_acq and acq is None:
        skip(f"acquirer_price_unavailable:{aprov}"); continue
    active = d.outcome == "active"
    if active:
        ec, basis = config.EXPECTED_CLOSE[d.deal_id]
        if pd.isna(ec): skip("no expected close"); continue
    else:
        ec, basis = d.resolution_date, "realized_resolution_date_EX_POST"
    dates = [x for x in tgt.index if x > d.announce_date and (active or x < d.resolution_date)]
    kept = 0
    for i, dt in enumerate(dates):
        if need_acq and dt not in acq.index:
            continue                      # missing required leg that day: dropped, counted, not filled
        tc = tgt[dt]; ac = acq[dt] if need_acq else None
        implied = cash + (ratio * ac if need_acq else 0.0)
        gs = implied - tc; sp = gs / tc
        days = (pd.Timestamp(ec) - pd.Timestamp(dt)).days
        ann = sp * 365 / days if days > 0 else None
        comp = (1 + sp) ** (365 / days) - 1 if days > 0 and sp > -1 else None
        if comp is not None and not np.isfinite(comp): comp = None
        panel.append(dict(deal_id=d.deal_id, date=dt, consideration_type=d.consideration_type,
                          target_close=tc, acquirer_close=ac,
                          cash_per_share=(cash if d.consideration_type != "stock" else None), exchange_ratio=ratio,
                          implied_consideration=implied, gross_spread=gs, spread_pct=sp,
                          expected_close_date=ec, expected_close_basis=basis,
                          days_to_expected_close=days, annualized_spread=ann, annualized_spread_compound=comp,
                          hedge_ratio=(ratio if need_acq else 0.0),
                          trading_days_since_announcement=None,  # filled below
                          target_provider=tprov, acquirer_provider=aprov,
                          deal_status_asof="pending"))
        kept += 1
    excl.append({**base, "n_rows": kept, "n_window_days": len(dates), "n_dropped_missing_leg": len(dates) - kept,
                 "reason": "included" if kept else "no_overlapping_window_rows"})
    # post-event path stored SEPARATELY (never in the active panel)
    if not active:
        pe = [x for x in tgt.index if x >= d.resolution_date][: config.POST_EVENT_DAYS]
        for j, dt in enumerate(pe):
            post.append(dict(deal_id=d.deal_id, date=dt, trading_days_since_resolution=j,
                             target_close=tgt[dt], acquirer_close=(acq[dt] if need_acq and dt in acq.index else None)))

p = pd.DataFrame(panel)
if not p.empty:
    p["trading_days_since_announcement"] = p.groupby("deal_id").cumcount() + 1
    for c in ("target_close", "acquirer_close", "cash_per_share", "exchange_ratio", "implied_consideration",
              "gross_spread", "spread_pct", "annualized_spread", "annualized_spread_compound", "hedge_ratio"):
        p[c] = p[c].astype(float).round(6)
    p["days_to_expected_close"] = p.days_to_expected_close.astype(int)
    p["trading_days_since_announcement"] = p.trading_days_since_announcement.astype(int)
    write_csv(p, config.SPREAD_DAILY_CSV, "deal_spread_daily")
config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
pd.DataFrame(post).to_csv(config.POST_EVENT_CSV, index=False)
e = pd.DataFrame(excl); e.to_csv(config.SPREAD_EXCLUSIONS_CSV, index=False)
print(e.reason.value_counts().to_string())
print(f"deals with panel: {p.deal_id.nunique() if len(p) else 0}  rows: {len(p)}")
print(p.groupby('deal_id').size().to_string())
