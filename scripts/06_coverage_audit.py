#!/usr/bin/env python3
"""Survivorship / coverage ledger. Reads price_coverage.csv + price files + deal_universe.

Writes
  data/prices/coverage_audit.csv       one row per deal (never drops a deal)
  data/prices/coverage_summary.csv     counts by outcome
  data/prices/price_failure_ledger.csv one row per security that failed / was rejected, with deals affected
A deal is `usable` only if every price leg REQUIRED for its spread has real rows inside its
active window [announce, resolution or cutoff] and its contract terms are sufficient.
"""
import sys, re; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from marvell_arb import config, universe

u = universe.load_universe()
cov = pd.read_csv(config.PRICE_COVERAGE_CSV, dtype=str, keep_default_na=False, na_values=[""]).set_index("series_id")


def series(sym):
    f = config.PRICES_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "_", sym) + ".csv")
    return pd.read_csv(f, dtype={"date": str}) if f.exists() else None


def leg(sym, ann, end, is_public=True):
    """-> (status, provider, n_rows_in_window, detail)"""
    if not is_public:
        return "not_public", None, 0, "private/subsidiary target"
    if pd.isna(sym) or sym == "":
        return "no_ticker", None, 0, "no ticker in universe"
    if sym not in cov.index:
        return "not_fetched", None, 0, ""
    r = cov.loc[sym]
    if r.status != "ok":
        return r.status, r.get("provider"), 0, r.detail
    df = series(sym)
    n = int(((df.date >= ann) & (df.date <= end)).sum()) if df is not None else 0
    return ("ok" if n > 0 else "no_rows_in_window"), r.get("provider"), n, ""


rows = []
for _, d in u.iterrows():
    end = d.resolution_date if isinstance(d.resolution_date, str) and d.resolution_date else config.DATA_CUTOFF
    ts, tp, tn, td = leg(d.target_ticker, d.announce_date, end, d.target_public == "true" or d.target_public is True)
    need_acq = d.consideration_type in ("stock", "mixed")
    as_, ap, an, ad = leg(d.acquirer_ticker, d.announce_date, end) if need_acq else ("not_required", None, 0, "")
    usd = (d.currency == "USD")
    has_ratio = pd.notna(d.exchange_ratio)
    has_cash = pd.notna(d.cash_per_share) or pd.notna(d.offer_price_per_share)
    ct = d.consideration_type
    if ct == "cash": terms_ok = has_cash
    elif ct == "stock": terms_ok = has_ratio
    else: terms_ok = has_ratio and has_cash
    target_usable = ts == "ok"
    acq_ok = (as_ in ("ok", "not_required"))
    reasons = []
    if not target_usable: reasons.append(f"target_price:{ts}")
    if not acq_ok: reasons.append(f"acquirer_price:{as_}")
    if not terms_ok: reasons.append("contract_terms_incomplete")
    if not usd: reasons.append("non_usd_currency")
    # share of the deal's active-window weekdays that have a real target bar (weekday count ignores holidays, so
    # slightly conservative). Alpha Vantage free tier gives only the last 100 bars => partial windows are visible.
    nbd = len(pd.bdate_range(d.announce_date, end)) if ts == "ok" else 0
    wcov = round(min(100.0, 100.0 * tn / nbd), 1) if nbd else None
    rows.append(dict(deal_id=d.deal_id, outcome=d.outcome, consideration_type=ct,
                     target_ticker=d.target_ticker, target_status=ts, target_provider=tp, target_rows_in_window=tn, target_window_coverage_pct=wcov,
                     acquirer_ticker=d.acquirer_ticker, acquirer_status=as_, acquirer_provider=ap, acquirer_rows_in_window=an,
                     target_price_usable=target_usable, terms_complete=bool(terms_ok),
                     usable_for_spread=bool(target_usable and acq_ok and terms_ok and usd),
                     exclusion_reasons="; ".join(reasons), target_detail=td))
a = pd.DataFrame(rows)
a.to_csv(config.PRICES_DIR / "coverage_audit.csv", index=False)

summ = a.groupby("outcome").agg(n_deals=("deal_id", "count"),
                                target_price_usable=("target_price_usable", "sum"),
                                usable_for_spread=("usable_for_spread", "sum")).reset_index()
summ["target_price_missing"] = summ.n_deals - summ.target_price_usable
summ["not_usable_for_spread"] = summ.n_deals - summ.usable_for_spread
tot = summ.drop(columns="outcome").sum(); tot["outcome"] = "ALL"
summ = pd.concat([summ, pd.DataFrame([tot])], ignore_index=True)
summ["pct_usable_for_spread"] = (100 * summ.usable_for_spread / summ.n_deals).round(1)
summ.to_csv(config.PRICES_DIR / "coverage_summary.csv", index=False)

bad = cov[cov.status != "ok"].reset_index()
bad = bad[bad.kind != "benchmark"]
bad["deals_affected"] = bad.provider_symbol.map(lambda s: ";".join(
    u.loc[(u.target_ticker == s) | (u.acquirer_ticker == s), "deal_id"]))
bad[["series_id", "kind", "provider_symbol", "status", "detail", "deals_affected"]].to_csv(
    config.PRICES_DIR / "price_failure_ledger.csv", index=False)
print(summ.to_string(index=False)); print(a.exclusion_reasons.value_counts().to_string())
