#!/usr/bin/env python3
"""Phase 6: opportunity engine -> data/processed/opportunity_daily.csv + opportunity_rankings.csv (+ live readout)."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from marvell_arb import config, opportunity as O

pd.set_option("display.width", 250, "display.max_columns", 40)
panel = pd.read_csv(config.SPREAD_DAILY_CSV, parse_dates=["date"])
panel = panel.drop(columns=["expected_close_date", "expected_close_basis", "days_to_expected_close", "annualized_spread",
                            "annualized_spread_compound"])  # ex-post / upper-bound horizons are NEVER decision inputs
feats = pd.read_csv(config.PROCESSED_DIR / "deal_features.csv")
pred = pd.read_csv(config.PROCESSED_DIR / "model_predictions.csv")
uni = O.load_universe()
panel = panel.reset_index(drop=True)
rf = O.rf_asof(panel.date, O.rf_series())
T = O.pit_remaining_days(panel, feats, uni)
pm = O.model_probability_table(pred)
ev = pd.to_datetime(feats.set_index('deal_id').eval_date)  # model prob usable only after its feature eval date
d = O.run_engine(panel, pm, T, rf, model_ready=ev)
d["rf_is_fallback"] = False
d["days_since_announce"] = (d.date - d.deal_id.map(uni.announce_date)).dt.days
d["is_live"] = d.deal_status_asof.eq("pending") & d.deal_id.eq("MRVL_LITE_2026")
d["asof_status"] = "unresolved_as_of_date"
# Rank order: (1) TRADE verdicts, (2) valid NO-TRADE rows, (3) rows with DATA flags (score meaningless). Within tier: by score.
tier = np.where(d.verdict == "TRADE", 0, np.where(d.no_trade_reasons.str.contains("DATA:"), 2, 1))
d["rank_tier"] = tier
d["_k"] = d.score.fillna(-1e9)
d["rank_in_date_by_score"] = d.assign(_t=-tier).sort_values(["date", "_t", "_k"], ascending=[True, False, False]).groupby("date").cumcount().add(1).reindex(d.index)
d = d.drop(columns=["_k"])
d.round(6).to_csv(config.OPPORTUNITY_DAILY_CSV, index=False)

keep = ["date", "rank_in_date_by_score", "rank_tier", "deal_id", "verdict", "score", "target_close", "implied_consideration", "gross_spread_pct",
        "p_implied_raw", "p_model", "prob_edge_raw", "p_used", "T_days_used", "exp_net_return_used", "exp_net_ann_used",
        "net_success_pct", "net_fail_pct", "break_loss_pct", "downside_payoff_ratio", "no_trade_reasons", "is_live"]
rk = d.sort_values(["date", "rank_in_date_by_score"])[keep]
rk.round(6).to_csv(config.OPPORTUNITY_RANKINGS_CSV, index=False)

print("verdict counts (all deal-dates):\n", d.verdict.value_counts().to_string())
print("\nNO-TRADE reason frequency:")
print(d.no_trade_reasons[d.verdict == "NO-TRADE"].str.split(";").explode().value_counts().to_string())
print("\nTop 10 deal-dates (TRADE first, then valid NO-TRADE by score; DATA-flagged rows excluded):")
print(rk[rk.rank_tier < 2].sort_values(["rank_tier", "score"], ascending=[True, False]).head(10).drop(columns=["no_trade_reasons"]).round(3).to_string())
print("\nTRADE deal-dates by deal:\n", d[d.verdict == "TRADE"].groupby("deal_id").size().to_string())
live = d[d.is_live].sort_values("date").iloc[-1]
print("\n=== LIVE Marvell-Lumentum readout (as of %s) ===" % live.date.date())
for c in ["target_close", "acquirer_close", "exchange_ratio", "implied_consideration", "gross_spread_pct", "break_price", "p_implied_raw",
          "p_implied", "p_model", "prob_edge_raw", "p_used", "T_days_used", "rf", "net_success_pct", "net_delay_pct", "net_fail_pct",
          "exp_net_return_market", "exp_net_return_used", "exp_net_ann_used", "break_loss_pct", "exp_loss_pct", "downside_payoff_ratio",
          "score", "verdict", "no_trade_reasons"]:
    print(f"  {c:26s} {live[c]}")
# sensitivity of live readout to the break-price assumption and to the model weight
print("\nLive sensitivity (break_premium x model_weight):")
rows = []
for prem in [0.15, 0.30, 0.50, 0.80]:
    for w in [0.0, 0.25, 1.0]:
        e = dict(config.ECON, break_premium=prem)
        x = O.run_engine(panel[panel.deal_id == "MRVL_LITE_2026"].tail(1), pm, T[panel.deal_id == "MRVL_LITE_2026"].tail(1),
                         rf[(panel.deal_id == "MRVL_LITE_2026").values][-1:], model_weight=w, econ=e).iloc[0]
        rows.append(dict(break_premium=prem, model_weight=w, p_implied_raw=x.p_implied_raw, p_used=x.p_used, exp_net_return=x.exp_net_return_used,
                         exp_net_ann=x.exp_net_ann_used, break_loss=x.break_loss_pct, verdict=x.verdict))
print(pd.DataFrame(rows).round(3).to_string(index=False))
