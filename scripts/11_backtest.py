#!/usr/bin/env python3
"""Phase 7: walk-forward backtest (engine vs baselines) -> data/processed/backtest_*.csv"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from marvell_arb import config, opportunity as O, backtest as B

pd.set_option("display.width", 280, "display.max_columns", 40)
panel = pd.read_csv(config.SPREAD_DAILY_CSV, parse_dates=["date"]).drop(
    columns=["expected_close_date", "expected_close_basis", "days_to_expected_close", "annualized_spread", "annualized_spread_compound"])
post = pd.read_csv(config.POST_EVENT_CSV, parse_dates=["date"])
feats = pd.read_csv(config.PROCESSED_DIR / "deal_features.csv")
pred = pd.read_csv(config.PROCESSED_DIR / "model_predictions.csv")
uni = O.load_universe()
panel = panel.reset_index(drop=True)
rf = O.rf_asof(panel.date, O.rf_series())
T = O.pit_remaining_days(panel, feats, uni)
pm = O.model_probability_table(pred)
# no-leakage guard: a model probability is only usable on/after its feature eval date
ev = pd.to_datetime(feats.set_index("deal_id").eval_date)
eligible = set(pm.dropna().index)
led, paths, eng = B.run_backtest(panel, post, uni, rf, T, pm, eligible, model_ready=ev)
resolved = set(panel.deal_id) - {"MRVL_LITE_2026"}
res = pd.concat([B.metrics(led, paths, resolved, "all_%d_resolved_priced_deals" % len(resolved)),
                 B.metrics(led, paths, resolved & eligible, "model_eligible_%d_deals" % len(resolved & eligible))])
res.round(5).to_csv(config.BACKTEST_RESULTS_CSV, index=False)
led.round(6).to_csv(config.BACKTEST_LEDGER_CSV, index=False)
# deal-level pivot: net return per strategy per deal
dl = led.pivot_table(index="deal_id", columns="strategy", values="net_return", aggfunc="first")
dl.insert(0, "outcome", uni.loc[dl.index, "outcome"]); dl.insert(1, "model_eligible", [d in eligible for d in dl.index])
dl.round(5).to_csv(config.BACKTEST_DEALS_CSV)
daily = paths.groupby(["strategy", "date"]).increment.mean().reset_index()
daily["equity"] = (1 + daily.increment).groupby(daily.strategy).cumprod()
daily.round(6).to_csv(config.BACKTEST_EQUITY_CSV, index=False)
cols = ["universe", "strategy", "trades", "deals_in_universe", "completed_traded", "terminated_traded", "hit_rate", "mean_net_return",
        "mean_net_return_ci90_lo", "mean_net_return_ci90_hi", "worst_trade", "avg_hold_days", "return_per_year_held_capital_weighted",
        "trade_sharpe_like", "daily_sharpe_like_ann", "max_drawdown", "cumulative_return_equal_weight"]
print(res[[c for c in cols if c in res]].round(3).to_string(index=False))
print("\nDeal-level net return (NaN = no entry):"); print(dl.round(3).to_string())
print("\nLedger (entered):")
print(led[led.entered == True][["strategy", "deal_id", "outcome", "decision_date", "entry_date", "hold_days", "sessions_in_window_before_entry", "window_sessions",
      "gross_return", "net_return"]].round(3).to_string(index=False))

# ---- sensitivity of the PRIMARY engine to its a-priori assumptions (reported, not used to pick parameters)
orig = dict(config.ECON)
rows = []
for name, upd in [("base", {}), ("break_premium=0.15", dict(break_premium=0.15)), ("break_premium=0.50", dict(break_premium=0.50)),
                  ("min_break_drop=0.05", dict(min_break_drop=0.05)), ("min_break_drop=0.20", dict(min_break_drop=0.20)),
                  ("slippage x3 (30bps/side)", dict(slippage_bps_per_side=30.0)), ("borrow 3%", dict(borrow_fee=0.03))]:
    config.ECON.update(orig); config.ECON.update(upd)
    l2, p2, _ = B.run_backtest(panel, post, uni, rf, T, pm, eligible, model_ready=ev)
    m = B.metrics(l2, p2, resolved, "all")
    m = m[m.strategy.isin(["engine_primary_w0.25", "baseline_a_every_deal"])]
    for _, r in m.iterrows():
        rows.append(dict(scenario=name, strategy=r.strategy, trades=r.trades, hit_rate=r.get("hit_rate"), mean_net_return=r.get("mean_net_return"),
                         max_drawdown=r.get("max_drawdown")))
config.ECON.update(orig)
sens = pd.DataFrame(rows)
sens.round(4).to_csv(config.PROCESSED_DIR / "backtest_sensitivity.csv", index=False)
print("\nSensitivity (decision rule + cost assumptions; all 16 deals):"); print(sens.round(3).to_string(index=False))
