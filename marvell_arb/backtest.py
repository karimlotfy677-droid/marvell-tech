"""Phase 7: walk-forward backtest of the opportunity engine vs simple baselines, WITHIN each deal's covered price window.

Timing: decision on the close of row t (information available at t only: price, PIT fed funds, PIT time-to-event fit,
walk-forward model probability computed at announcement+3 sessions); execution at the close of t+1. One entry per deal;
hold to resolution. The realised outcome / resolution date is used ONLY to settle the P&L (exit leg), never to decide.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from . import config, opportunity as O

ECON, BT = config.ECON, config.BACKTEST


def decisions(panel: pd.DataFrame, rf, T, p_model, model_ready=None) -> dict[str, pd.Series]:
    """Boolean 'enter on this decision row' signal per strategy (index = panel index)."""
    eng = O.run_engine(panel, p_model, T, rf, model_ready=model_ready)                          # primary: blended p (w=0.25)
    raw = O.run_engine(panel, p_model, T, rf, model_weight=1.0, model_ready=model_ready)        # raw model probability, same gates
    base = eng.copy()                                                  # economics incl. market-implied prob (no model needed)
    sig = {
        "engine_primary_w0.25": eng.verdict.eq("TRADE"),
        "engine_raw_model_w1.0": raw.verdict.eq("TRADE"),
        "baseline_a_every_deal": pd.Series(True, index=panel.index),
        "baseline_b_spread>=%d%%" % round(100 * BT["baseline_spread_threshold"]): (base.gross_spread_pct >= BT["baseline_spread_threshold"]),
        "baseline_c_implied_p>=%.2f" % BT["baseline_implied_prob_threshold"]: (base.p_implied_raw >= BT["baseline_implied_prob_threshold"]) & base.T_days.notna(),
    }
    return sig, eng


def _settle(deal, entry, panel_d, post, uni_row, rf_entry):
    """Realised per-share P&L path for one trade. entry = panel row (Series). Returns (summary dict, list of (date, increment))."""
    er = float(entry.hedge_ratio) if pd.notna(entry.hedge_ratio) else 0.0
    cash = float(entry.cash_per_share) if pd.notna(entry.cash_per_share) else 0.0
    Pt_e = float(entry.target_close); Pa_e = float(entry.acquirer_close) if pd.notna(entry.acquirer_close) else 0.0
    if er > 0 and Pa_e == 0.0:
        return None, None
    day0 = post[post.trading_days_since_resolution == 0]
    if day0.empty:
        return None, None
    day0 = day0.iloc[0]
    Pa_x = float(day0.acquirer_close) if pd.notna(day0.acquirer_close) else 0.0
    if er > 0 and Pa_x == 0.0:
        return None, None
    completed = uni_row.outcome == "completed"
    # contractual settlement on completion (spec 9.1); post-break market price on failure. Hedge closed at day-0 acquirer close.
    Pt_x = cash + er * Pa_x if completed else float(day0.target_close)
    exit_date = pd.Timestamp(uni_row.resolution_date)
    s2l = er * Pa_e / Pt_e
    cost = 2 * (ECON["slippage_bps_per_side"] + ECON["commission_bps_per_side"]) / 1e4 * (1 + s2l)
    carry_rate = rf_entry + ECON["financing_spread"] + ECON["borrow_fee"] * s2l      # annual, on long notional
    path = panel_d[panel_d.date >= entry.date].sort_values("date")
    inc, prev_date, prev_pnl = [(entry.date, -cost)], entry.date, 0.0
    for _, r in path.iloc[1:].iterrows():
        pnl = (r.target_close - Pt_e) - er * ((r.acquirer_close if pd.notna(r.acquirer_close) else 0.0) - Pa_e)
        inc.append((r.date, (pnl - prev_pnl) / Pt_e - carry_rate * (r.date - prev_date).days / 365.0)); prev_pnl, prev_date = pnl, r.date
    pnl_x = (Pt_x - Pt_e) - er * (Pa_x - Pa_e)
    inc.append((exit_date, (pnl_x - prev_pnl) / Pt_e - carry_rate * max((exit_date - prev_date).days, 0) / 365.0))
    hold = (exit_date - entry.date).days
    gross = pnl_x / Pt_e
    net = gross - cost - carry_rate * hold / 365.0
    return dict(entry_date=entry.date, exit_date=exit_date, hold_days=hold, entry_target=Pt_e, entry_acquirer=Pa_e or np.nan,
                hedge_ratio=er, exit_target=Pt_x, exit_acquirer=Pa_x or np.nan, gross_return=gross, cost_pct=cost,
                carry_pct=carry_rate * hold / 365.0, net_return=net, outcome=uni_row.outcome,
                exit_basis="contractual_settlement(cash+ER*acq_day0)" if completed else "post_break_target_close_day0"), inc


def run_backtest(panel, post, uni, rf, T, p_model, eligible_model: set, model_ready=None):
    panel = panel.reset_index(drop=True)
    sig, eng = decisions(panel, rf, T, p_model, model_ready)
    rf_s = pd.Series(rf, index=panel.index)
    ledger, paths = [], []
    lag = BT["entry_lag_sessions"]
    for strat, s in sig.items():
        for deal, g in panel.groupby("deal_id"):
            if deal == "MRVL_LITE_2026":
                continue  # active: no realised outcome, never settled
            g = g.sort_values("date")
            hit = g[s.loc[g.index].values]
            hit = hit[g.index.get_indexer(hit.index) + lag < len(g)]  # entry row must exist inside the covered window
            if hit.empty:
                ledger.append(dict(strategy=strat, deal_id=deal, entered=False, model_eligible=deal in eligible_model)); continue
            dec = hit.iloc[0]
            entry = g.iloc[g.index.get_loc(hit.index[0]) + lag]
            res, inc = _settle(deal, entry, g, post[post.deal_id == deal], uni.loc[deal], float(rf_s.loc[entry.name]))
            if res is None:
                ledger.append(dict(strategy=strat, deal_id=deal, entered=False, model_eligible=deal in eligible_model, note="settlement_data_missing")); continue
            res.update(strategy=strat, deal_id=deal, entered=True, decision_date=dec.date, model_eligible=deal in eligible_model,
                       sessions_in_window_before_entry=int(g.index.get_loc(entry.name)), window_sessions=len(g),
                       decision_p_implied=dec.get("p_implied", np.nan))
            ledger.append(res)
            paths += [dict(strategy=strat, deal_id=deal, date=d, increment=v) for d, v in inc]
    led = pd.DataFrame(ledger)
    paths = pd.DataFrame(paths)
    return led, paths, eng


def _boot_ci(x, n, seed):
    x = np.asarray(x, dtype=float)
    if len(x) < 2: return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(m, [5, 95]))


def metrics(led: pd.DataFrame, paths: pd.DataFrame, universe_deals: set, label: str) -> pd.DataFrame:
    rows = []
    for strat in led.strategy.unique():
        l = led[(led.strategy == strat) & led.deal_id.isin(universe_deals)]
        t = l[l.entered == True]  # noqa: E712
        p = paths[(paths.strategy == strat) & paths.deal_id.isin(t.deal_id)]
        row = dict(universe=label, strategy=strat, deals_in_universe=len(l), trades=len(t), no_trade_deals=len(l) - len(t))
        if len(t):
            r = t.net_return.astype(float)
            ci = _boot_ci(r, BT["bootstrap_n"], BT["seed"])
            daily = p.groupby("date").increment.mean().sort_index()
            eq = (1 + daily).cumprod()
            dd = (eq / np.maximum.accumulate(np.r_[1.0, eq.values])[1:] - 1).min()
            row.update(completed_traded=int((t.outcome == "completed").sum()), terminated_traded=int((t.outcome != "completed").sum()),
                       hit_rate=float((r > 0).mean()), mean_net_return=float(r.mean()), median_net_return=float(r.median()),
                       mean_net_return_ci90_lo=ci[0], mean_net_return_ci90_hi=ci[1], worst_trade=float(r.min()), best_trade=float(r.max()),
                       avg_hold_days=float(t.hold_days.mean()), return_per_year_held_capital_weighted=float(r.sum() / t.hold_days.sum() * 365),
                       trade_sharpe_like=float(r.mean() / r.std(ddof=1)) if len(r) > 2 and r.std(ddof=1) > 0 else np.nan,
                       daily_sharpe_like_ann=float(daily.mean() / daily.std(ddof=1) * np.sqrt(252)) if len(daily) > 5 and daily.std(ddof=1) > 0 else np.nan,
                       max_drawdown=float(dd), cumulative_return_equal_weight=float(eq.iloc[-1] - 1))
        rows.append(row)
    return pd.DataFrame(rows)
