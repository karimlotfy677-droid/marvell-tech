"""Phase 6: merger-arb trade economics, return/downside, opportunity engine with explicit NO-TRADE logic.

Transparent economic formulas are the PRIMARY engine (see docs/OPPORTUNITY_ENGINE.md). The Phase-5 outcome model only
enters as a shrunk probability input and is compared against the market-implied probability. Nothing here uses the
realised outcome or resolution date to decide anything.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from . import config, models as M

ECON, ENGINE = config.ECON, config.ENGINE
EPS = 1e-9


# ------------------------------------------------------------------ inputs
def load_universe() -> pd.DataFrame:
    u = pd.read_csv(config.DATA / "deal_universe.csv", parse_dates=["announce_date", "resolution_date"])
    return u.set_index("deal_id")


def rf_series() -> pd.Series:
    """Point-in-time fed funds rate (decimal), indexed by availability date."""
    o = pd.read_csv(config.MACRO_OBS_CSV, parse_dates=["observation_date", "available_date"])
    o = o[o.series_id == "DFF"].sort_values("available_date")
    return pd.Series(o.value.values / 100.0, index=o.available_date.values)


def rf_asof(dates, rf: pd.Series) -> np.ndarray:
    idx = np.searchsorted(rf.index.values, np.asarray(dates, dtype="datetime64[ns]"), side="right") - 1
    out = np.where(idx >= 0, rf.values[np.clip(idx, 0, None)], np.nan)
    return out


def model_probability_table(pred: pd.DataFrame) -> pd.DataFrame:
    """One P(complete) per deal. Resolved deals: purged WALK-FORWARD logit (the only time-honest out-of-sample number;
    NaN for the first 9 deals). Active deal: live logit forecast. Never the LOO/LOAO numbers (they train on the future)."""
    p = pred.set_index("deal_id")
    out = p["p_complete_logit_walkfwd"].copy()
    live = p["outcome"] == "active"
    out[live] = p.loc[live, "p_complete_logit_live"]
    return out.rename("p_model")


# ------------------------------------------------------------------ point-in-time remaining-time estimate
def pit_remaining_days(panel: pd.DataFrame, feats: pd.DataFrame, uni: pd.DataFrame) -> pd.Series:
    """Expected REMAINING calendar days, conditional on elapsed time, from a Weibull AFT fit ONLY on deals whose
    resolution date is strictly before the decision date. Index-aligned with `panel`. NaN if < min_tte_train deals."""
    f = feats.set_index("deal_id")
    res_dt = pd.to_datetime(f["resolution_date"])
    out = pd.Series(np.nan, index=panel.index, dtype=float)
    dates = pd.to_datetime(panel["date"])
    # training set only changes at resolution dates -> fit once per distinct set
    sets = {}
    for i, d in dates.items():
        key = tuple(sorted(f.index[(f.event_observed == 1) & (res_dt < d)]))
        sets.setdefault(key, []).append(i)
    for key, idxs in sets.items():
        if len(key) < ECON["min_tte_train"]:
            continue
        tr = f.loc[list(key)].reset_index()
        fit = M._tte_fit(tr[["deal_id", "time_to_resolution_days", "event_observed"] + M.TTE_FEATS], M.TTE_FEATS)
        sub = panel.loc[idxs]
        rows = f.loc[sub.deal_id, M.TTE_FEATS].reset_index(drop=True)
        elapsed = (pd.to_datetime(sub["date"]).values - uni.loc[sub.deal_id, "announce_date"].values) / np.timedelta64(1, "D")
        elapsed = elapsed.astype(int)
        with np.errstate(invalid='ignore', divide='ignore'):  # s0==0 (elapsed beyond fitted support) -> NaN -> DATA flag
            pr = M._tte_predict(fit, rows, elapsed=list(elapsed))
        out.loc[idxs] = pr.expected_days.values - elapsed
    return out


# ------------------------------------------------------------------ economics (vectorised, per target share)
def implied_probability(price, V, B, rf, T_days):
    """P such that price = exp(-rf*T/365) * (P*V + (1-P)*B)  =>  P = (price/d - B) / (V - B). Raw (unclipped)."""
    d = np.exp(-np.asarray(rf) * np.asarray(T_days) / 365.0)
    return (price / d - B) / np.where(np.abs(V - B) < EPS, np.nan, V - B)


def economics(df: pd.DataFrame, p_used=None, econ=ECON) -> pd.DataFrame:
    """df needs: target_close, implied_consideration (V), acquirer_close, hedge_ratio, rf, T_days (expected remaining
    calendar days). Adds break price, implied prob, scenario returns (gross + net), expected return, downside, score.
    `p_used` (Series/array) is the completion probability used for the expectation; default = implied."""
    d = df.copy()
    Pt, V = d.target_close.astype(float), d.implied_consideration.astype(float)
    T = np.maximum(d["T_days"].astype(float), econ["min_horizon_days"])
    d["T_days_used"] = T
    # Break price: ASSUMED (unaffected prices of delisted targets are unavailable). Capped below the current price so a
    # target already trading near/below the assumed break level (market pricing in failure) is never treated as riskless.
    d["break_price"] = np.minimum(V / (1.0 + econ["break_premium"]), Pt * (1.0 - econ["min_break_drop"]))
    d["break_price_basis"] = "assumed min(V/(1+break_premium), price*(1-min_break_drop))"
    d["p_implied_raw"] = implied_probability(Pt, V, d.break_price, d.rf, T)
    d["p_implied"] = d.p_implied_raw.clip(0, 1)
    short_notional = d.hedge_ratio.fillna(0.0) * d.acquirer_close.fillna(0.0)
    d["short_to_long"] = short_notional / Pt
    d["gross_spread_pct"] = (V - Pt) / Pt
    d["gross_break_loss_pct"] = (d.break_price - Pt) / Pt  # acquirer leg assumed unchanged in failure => hedge P&L 0
    cost = 2 * (econ["slippage_bps_per_side"] + econ["commission_bps_per_side"]) / 1e4 * (1 + d.short_to_long)
    d["round_trip_cost_pct"] = cost
    carry = lambda days: (d.rf + econ["financing_spread"] + econ["borrow_fee"] * d.short_to_long) * days / 365.0
    d["net_success_pct"] = d.gross_spread_pct - cost - carry(T)
    d["net_delay_pct"] = d.gross_spread_pct - cost - carry(T * econ["delay_multiplier"])
    d["net_fail_pct"] = d.gross_break_loss_pct - cost - carry(T)
    w = econ["delay_weight"]
    d["net_success_blend_pct"] = (1 - w) * d.net_success_pct + w * d.net_delay_pct
    d["ann_net_success"] = d.net_success_pct * 365.0 / T
    d["ann_net_delay"] = d.net_delay_pct * 365.0 / (T * econ["delay_multiplier"])
    p_u = d.p_implied if p_used is None else pd.Series(np.asarray(p_used, dtype=float), index=d.index)
    d["p_used"] = p_u
    for name, p in [("market", d.p_implied), ("used", p_u)]:
        en = p * d.net_success_blend_pct + (1 - p) * d.net_fail_pct
        t_eff = T * (1 + p * w * (econ["delay_multiplier"] - 1))
        d[f"exp_net_return_{name}"] = en
        d[f"exp_net_ann_{name}"] = en * 365.0 / t_eff
    d["break_loss_pct"] = -d.net_fail_pct
    d["exp_loss_pct"] = (1 - p_u) * d.break_loss_pct
    d["downside_payoff_ratio"] = np.where(d.net_success_pct > EPS, d.break_loss_pct / np.maximum(d.net_success_pct, EPS), np.inf)
    sd = np.sqrt(p_u * (1 - p_u)) * (d.net_success_blend_pct - d.net_fail_pct)
    d["score"] = d.exp_net_return_used / np.where(sd < EPS, np.nan, sd)  # per-trade Sharpe-like (2-point payoff std)
    return d


# ------------------------------------------------------------------ engine
def decide(d: pd.DataFrame, engine=ENGINE, need_model=True) -> pd.DataFrame:
    """Adds `verdict` (TRADE / NO-TRADE) and `no_trade_reasons` (all triggered criteria, ';'-joined)."""
    reasons = [[] for _ in range(len(d))]
    def flag(mask, text):
        for k, m in enumerate(np.asarray(mask)):
            if m: reasons[k].append(text)
    dq_cols = ["target_close", "implied_consideration", "rf", "T_days"]
    flag(d[dq_cols].isna().any(axis=1), "DATA:missing_price_terms_rate_or_horizon")
    if need_model:
        flag(d.p_model.isna(), "DATA:no_point_in_time_model_probability")
    flag((d.p_implied_raw < -engine["implied_tol"]) | (d.p_implied_raw > 1 + engine["implied_tol"]),
         "DATA:spread_inconsistent_with_break_model(implied_prob_outside_0-1)")
    flag(d.gross_spread_pct <= 0, "ECON:non_positive_gross_spread")
    flag(d.exp_net_return_used < engine["min_exp_net_return"], "ECON:expected_net_return_below_min")
    flag(d.exp_net_ann_used < engine["min_exp_net_ann"], "ECON:annualised_net_return_below_min")
    flag(d.downside_payoff_ratio > engine["max_downside_payoff"], "RISK:downside_payoff_ratio_too_high")
    flag(d.break_loss_pct > engine["max_break_loss"], "RISK:break_loss_too_large")
    if engine["require_model_edge"] and need_model:
        flag(d.p_model.notna() & ((d.p_model - d.p_implied_raw) < engine["min_raw_edge"]), "EDGE:model_prob_not_above_market_implied")
    d = d.copy()
    d["no_trade_reasons"] = [";".join(r) for r in reasons]
    d["verdict"] = np.where(d.no_trade_reasons == "", "TRADE", "NO-TRADE")
    return d


def run_engine(panel: pd.DataFrame, p_model: pd.Series, T_days: pd.Series, rf: np.ndarray,
               model_weight=None, engine=ENGINE, econ=ECON, need_model=True, model_ready=None) -> pd.DataFrame:
    """Apply the full engine to panel rows. model_weight=0 / need_model=False => market-only economics engine."""
    w = engine["model_weight"] if model_weight is None else model_weight
    d = panel.copy()
    d["rf"] = rf
    d["T_days"] = np.asarray(T_days, dtype=float)
    d["p_model"] = d.deal_id.map(p_model).values
    if model_ready is not None:  # the model probability only exists from its feature eval date onward (no look-back use)
        d.loc[pd.to_datetime(d.date) <= d.deal_id.map(model_ready).values, "p_model"] = np.nan
    d = economics(d, econ=econ)  # pass 1 -> market-implied probability
    p_used = np.where(d.p_model.notna(), w * d.p_model + (1 - w) * d.p_implied, d.p_implied)
    d = economics(d.drop(columns=["p_used"]), p_used=p_used, econ=econ)
    d["prob_edge_raw"] = d.p_model - d.p_implied_raw
    return decide(d, engine, need_model)
