"""Leakage-safe deal-level feature engineering (Phase 4).

Prediction timestamp ("eval_date") = the 3rd SPY trading day STRICTLY AFTER announce_date.
Every feature is computed from information dated <= eval_date. The builder receives price/macro
LOADERS so tests can truncate data after eval_date and prove features do not change.
Labels live in LABEL_COLS and are never in FEATURE_REGISTRY.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from . import config

EVAL_LAG_TRADING_DAYS = 3

# Objective party attributes at announcement (business sector; legal domicile). Hand-coded from public
# record, independent of the deal outcome. Residual risk: coder knew outcomes (documented in FEATURES.md).
# deal_id: (acq_sector, tgt_sector, acq_domicile, tgt_domicile, unsolicited_public_proposal)
PARTY = {
 "T_TMUS_2011": ("telecom","telecom","US","US",0), "CMCSA_TWC_2014": ("telecom","telecom","US","US",0),
 "HAL_BHI_2014": ("energy","energy","US","US",0), "SPLS_ODP_2015": ("retail","retail","US","US",0),
 "PFE_AGN_2015": ("health","health","US","IE",0), "MSFT_LNKD_2016": ("tech","tech","US","US",0),
 "ORCL_N_2016": ("tech","tech","US","US",0), "QCOM_NXPI_2016": ("tech","tech","US","NL",0),
 "AMZN_WFM_2017": ("tech","retail","US","US",0), "AVGO_QCOM_2017": ("tech","tech","SG","US",1),
 "LITE_OCLR_2018": ("tech","tech","US","US",0), "AVGO_CA_2018": ("tech","tech","US","US",0),
 "V_PLAID_2020": ("tech","tech","US","US",0), "AON_WLTW_2020": ("financial","financial","GB","IE",0),
 "NVDA_ARM_2020": ("tech","tech","US","GB",0), "AMD_XLNX_2020": ("tech","tech","US","US",0),
 "MRVL_IPHI_2020": ("tech","tech","BM","US",0), "CRM_WORK_2020": ("tech","tech","US","US",0),
 "LMT_AJRD_2020": ("industrial","industrial","US","US",0), "MSFT_NUAN_2021": ("tech","tech","US","US",0),
 "MSFT_ATVI_2022": ("tech","media","US","US",0), "INTC_TSEM_2022": ("tech","tech","US","IL",0),
 "MUSK_TWTR_2022": ("individual","media","US","US",0), "AVGO_VMW_2022": ("tech","tech","US","US",0),
 "JBLU_SAVE_2022": ("industrial","industrial","US","US",0), "ADBE_FIGMA_2022": ("tech","tech","US","US",0),
 "KR_ACI_2022": ("retail","retail","US","US",0), "AMGN_HZNP_2022": ("health","health","US","IE",0),
 "PFE_SGEN_2023": ("health","health","US","US",0), "TPR_CPRI_2023": ("retail","retail","US","VG",0),
 "CSCO_SPLK_2023": ("tech","tech","US","US",0), "XOM_PXD_2023": ("energy","energy","US","US",0),
 "CVX_HES_2023": ("energy","energy","US","US",0), "NIPPON_X_2023": ("materials","materials","JP","US",0),
 "SNPS_ANSS_2024": ("tech","tech","US","US",0), "COF_DFS_2024": ("financial","financial","US","US",0),
 "MRVL_LITE_2026": ("tech","tech","US","US",0),
}

LABEL_COLS = ["outcome", "outcome_label", "resolution_date", "time_to_resolution_days", "event_observed"]
META_COLS = ["deal_id", "announce_date", "eval_date", "acquirer_ticker", "target_ticker"]

# name -> (group, source, as_of_rule, note)
R = {}
def _reg(name, group, source, asof, note=""):
    R[name] = (group, source, asof, note)

S, M, A, T = "deal_structure", "acquirer_market", "macro", "target_market_EXCLUDED"
for n, note in [("cons_cash", "one-hot"), ("cons_stock", "one-hot"), ("cons_mixed", "one-hot"),
                ("has_cash_component", "cash/mixed"), ("has_stock_component", "stock/mixed")]:
    _reg(n, S, "deal_universe.consideration_type (announcement terms)", "announce", note)
_reg("exchange_ratio", S, "deal_universe.exchange_ratio", "announce", "missing when not parsed/applicable")
_reg("target_public", S, "deal_universe.target_public", "announce")
_reg("same_sector", S, "PARTY table (coded sectors)", "announce")
_reg("acquirer_is_tech", S, "PARTY table", "announce")
_reg("cross_border", S, "PARTY table (domicile differs)", "announce")
_reg("acquirer_foreign", S, "PARTY table (acquirer domicile != US)", "announce")
_reg("target_foreign", S, "PARTY table (target domicile != US)", "announce")
_reg("unsolicited_proposal", S, "PARTY table (public unsolicited bid at announcement)", "announce",
     "known at announcement; only AVGO_QCOM_2017")
_reg("acquirer_is_individual", S, "PARTY table", "announce")
for w in (5, 10, 20, 60, 120):
    _reg(f"acq_vol_{w}d", M, "data/prices/<acq>.csv close", "<=eval_date", f"annualised std of daily log ret, {w}d")
for w in (20, 50, 100, 200):
    _reg(f"acq_px_vs_ma{w}", M, "data/prices/<acq>.csv close", "<=eval_date", f"close/MA{w}-1")
_reg("acq_rsi14", M, "acquirer close", "<=eval_date")
_reg("acq_ret_20d", M, "acquirer close", "<=eval_date")
_reg("acq_ret_60d", M, "acquirer close", "<=eval_date")
_reg("acq_ret_252d", M, "acquirer close", "<=eval_date")
_reg("acq_ret_since_announce", M, "acquirer close", "<=eval_date",
     "eval close / last close strictly before announce_date -1 (reaction over first 3 sessions)")
_reg("acq_dd_252d", M, "acquirer close", "<=eval_date", "distance from 252d high")
_reg("acq_beta_120d", M, "acquirer & SPY daily returns", "<=eval_date", "NaN for non-US listing (calendar mismatch)")
_reg("acq_log_adv_usd_60d", M, "acquirer close*volume", "<=eval_date", "size/liquidity proxy; NaN for non-USD")
_reg("mkt_spy_ret_60d", M, "SPY close", "<=eval_date")
_reg("mkt_spy_px_vs_ma200", M, "SPY close", "<=eval_date", "equity-market trend")
_reg("mkt_spy_vol_20d", M, "SPY close", "<=eval_date")
for sid, desc in [("DFF", "fed funds"), ("DGS3MO", "3m T-bill"), ("DGS2", "2y"), ("DGS10", "10y"),
                  ("T10Y2Y", "10y-2y"), ("VIXCLS", "VIX"), ("BAMLH0A0HYM2", "HY OAS (FRED only serves 2023-12+; missing earlier)"),
                  ("BAMLC0A0CM", "IG OAS (FRED only serves 2023-12+; missing earlier)")]:
    _reg(f"macro_{sid}", A, f"macro_observations.csv {sid}", "latest obs with available_date <= eval_date", desc)
_reg("macro_VIX_chg_20d", A, "macro_observations VIXCLS", "available_date <= eval_date", "level - level 20 sessions earlier")
_reg("tgt_premium_pre", T, "target close strictly before announce vs implied offer", "announce-1",
     "ONLY for targets with a surviving price series -> availability encodes outcome (survivorship)")
_reg("tgt_vol_60d_pre", T, "target close", "< announce_date", "same survivorship caveat")
_reg("tgt_ret_60d_pre", T, "target close", "< announce_date", "same survivorship caveat")
FEATURE_REGISTRY = R
MODEL_EXCLUDED_GROUPS = {T}

def feature_cols(include_excluded=True):
    return [c for c, v in R.items() if include_excluded or v[0] not in MODEL_EXCLUDED_GROUPS]


# ---------------------------------------------------------------- loaders
def price_file_loader(sym):
    """-> DataFrame indexed by date(Timestamp) with close, volume; or None."""
    if sym is None or (isinstance(sym, float) and np.isnan(sym)) or sym == "":
        return None
    f = config.PRICES_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "_", sym) + ".csv")
    if not f.exists():
        return None
    cov = _coverage()
    if sym in cov.index and cov.loc[sym, "status"] != "ok":
        return None
    df = pd.read_csv(f, usecols=["date", "close", "volume"], parse_dates=["date"]).dropna(subset=["close"])
    return df.drop_duplicates("date").set_index("date").sort_index()

_COV = None
def _coverage():
    global _COV
    if _COV is None:
        _COV = pd.read_csv(config.PRICE_COVERAGE_CSV, dtype=str, keep_default_na=False).set_index("series_id")
    return _COV

def macro_loader():
    m = pd.read_csv(config.MACRO_OBS_CSV, parse_dates=["observation_date", "available_date"])
    return m.dropna(subset=["value"])


# ---------------------------------------------------------------- helpers
def _rsi(c, n=14):
    d = c.diff().dropna().iloc[-n:]
    if len(d) < n: return np.nan
    up, dn = d.clip(lower=0).mean(), (-d.clip(upper=0)).mean()
    return 100.0 if dn == 0 else 100 - 100 / (1 + up / dn)

def _vol(lr, w):
    x = lr.iloc[-w:]
    return float(x.std(ddof=1) * np.sqrt(252)) if len(x) == w else np.nan

def stock_feats(px, spy, eval_date, prefix, announce_date=None):
    """Acquirer features from data dated <= eval_date only."""
    out = {}
    if px is None:
        return out
    c = px.close[px.index <= eval_date]
    v = px.volume[px.index <= eval_date]
    if len(c) < 30 or (eval_date - c.index[-1]).days > 7:
        return out
    lr = np.log(c).diff().dropna()
    for w in (5, 10, 20, 60, 120):
        out[f"{prefix}_vol_{w}d"] = _vol(lr, w)
    for w in (20, 50, 100, 200):
        out[f"{prefix}_px_vs_ma{w}"] = c.iloc[-1] / c.iloc[-w:].mean() - 1 if len(c) >= w else np.nan
    out[f"{prefix}_rsi14"] = _rsi(c)
    for w in (20, 60, 252):
        out[f"{prefix}_ret_{w}d"] = c.iloc[-1] / c.iloc[-w - 1] - 1 if len(c) > w else np.nan
    pre = c[c.index < announce_date]
    out[f"{prefix}_ret_since_announce"] = c.iloc[-1] / pre.iloc[-1] - 1 if len(pre) else np.nan
    out[f"{prefix}_dd_252d"] = c.iloc[-1] / c.iloc[-252:].max() - 1 if len(c) >= 60 else np.nan
    if spy is not None and prefix == "acq":
        j = pd.concat([c.pct_change(), spy.close[spy.index <= eval_date].pct_change()], axis=1, join="inner").dropna().iloc[-120:]
        j.columns = ["a", "m"]
        out["acq_beta_120d"] = j.a.cov(j.m) / j.m.var() if len(j) >= 100 else np.nan
        vv = (c * v).iloc[-60:]
        out["acq_log_adv_usd_60d"] = float(np.log(vv.mean())) if len(vv) == 60 and vv.mean() > 0 else np.nan
    return out

def macro_feats(mac, eval_date):
    out = {}
    for sid in ("DFF", "DGS3MO", "DGS2", "DGS10", "T10Y2Y", "VIXCLS", "BAMLH0A0HYM2", "BAMLC0A0CM"):
        g = mac[(mac.series_id == sid) & (mac.available_date <= eval_date)].sort_values("observation_date")
        if len(g) and (eval_date - g.available_date.iloc[-1]).days <= 10:
            out[f"macro_{sid}"] = float(g.value.iloc[-1])
            if sid == "VIXCLS" and len(g) > 20:
                out["macro_VIX_chg_20d"] = float(g.value.iloc[-1] - g.value.iloc[-21])
    return out

def eval_date_for(announce, spy_index):
    nxt = spy_index[spy_index > announce]
    return nxt[EVAL_LAG_TRADING_DAYS - 1] if len(nxt) >= EVAL_LAG_TRADING_DAYS else None


def build_features(universe, load_price=price_file_loader, load_macro=macro_loader):
    mac = load_macro()
    spy = load_price("SPY")
    rows = []
    universe = universe.copy()
    for c in ("offer_price_per_share", "exchange_ratio", "cash_per_share"):
        universe[c] = pd.to_numeric(universe[c], errors="coerce")
    for _, d in universe.iterrows():
        ann = pd.Timestamp(d.announce_date)
        ev = eval_date_for(ann, spy.index)
        if ev is None:
            continue
        r = dict(deal_id=d.deal_id, announce_date=d.announce_date, eval_date=ev.strftime("%Y-%m-%d"),
                 acquirer_ticker=d.acquirer_ticker, target_ticker=d.target_ticker)
        ct = d.consideration_type
        r.update(cons_cash=int(ct == "cash"), cons_stock=int(ct == "stock"), cons_mixed=int(ct == "mixed"),
                 has_cash_component=int(ct in ("cash", "mixed")), has_stock_component=int(ct in ("stock", "mixed")),
                 exchange_ratio=d.exchange_ratio if pd.notna(d.exchange_ratio) else np.nan,
                 target_public=int(str(d.target_public).lower() == "true"))
        a_s, t_s, a_d, t_d, hostile = PARTY[d.deal_id]
        r.update(same_sector=int(a_s == t_s), acquirer_is_tech=int(a_s == "tech"), cross_border=int(a_d != t_d),
                 acquirer_foreign=int(a_d != "US"), target_foreign=int(t_d != "US"),
                 unsolicited_proposal=hostile, acquirer_is_individual=int(a_s == "individual"))
        acq = load_price(d.acquirer_ticker)
        r.update(stock_feats(acq, spy, ev, "acq", ann))
        if d.acquirer_ticker and str(d.acquirer_ticker).endswith(".T"):
            r["acq_beta_120d"] = np.nan; r["acq_log_adv_usd_60d"] = np.nan
        sp = spy.close[spy.index <= ev]
        r["mkt_spy_ret_60d"] = sp.iloc[-1] / sp.iloc[-61] - 1
        r["mkt_spy_px_vs_ma200"] = sp.iloc[-1] / sp.iloc[-200:].mean() - 1
        r["mkt_spy_vol_20d"] = _vol(np.log(sp).diff().dropna(), 20)
        r.update(macro_feats(mac, ev))
        # target (survivorship-biased group; excluded from models)
        tgt = load_price(d.target_ticker) if str(d.target_public).lower() == "true" else None
        if tgt is not None:
            pre = tgt.close[tgt.index < ann]
            if len(pre) >= 61:
                lr = np.log(pre).diff().dropna()
                r["tgt_vol_60d_pre"] = _vol(lr, 60)
                r["tgt_ret_60d_pre"] = pre.iloc[-1] / pre.iloc[-61] - 1
                cash = d.cash_per_share if pd.notna(d.cash_per_share) else d.offer_price_per_share
                ratio = d.exchange_ratio if pd.notna(d.exchange_ratio) else None
                apre = acq.close[acq.index < ann] if acq is not None else None
                if d.consideration_type == "cash" and pd.notna(cash):
                    r["tgt_premium_pre"] = cash / pre.iloc[-1] - 1
                elif d.consideration_type == "stock" and ratio and apre is not None and len(apre):
                    r["tgt_premium_pre"] = ratio * apre.iloc[-1] / pre.iloc[-1] - 1
                elif pd.notna(cash) and ratio and apre is not None and len(apre):
                    r["tgt_premium_pre"] = (cash + ratio * apre.iloc[-1]) / pre.iloc[-1] - 1
        # labels (kept separate; never features)
        resolved = d.outcome in ("completed", "terminated", "withdrawn")
        r["outcome"] = d.outcome
        r["outcome_label"] = (1 if d.outcome == "completed" else 0) if resolved else np.nan
        r["resolution_date"] = d.resolution_date if resolved else np.nan
        end = pd.Timestamp(d.resolution_date) if resolved else pd.Timestamp(config.DATA_CUTOFF)
        r["time_to_resolution_days"] = (end - ann).days
        r["event_observed"] = int(resolved)
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in feature_cols():
        if c not in df.columns:
            df[c] = np.nan
    return df[META_COLS + feature_cols() + LABEL_COLS]
