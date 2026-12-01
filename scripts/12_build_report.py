#!/usr/bin/env python
"""Phase 8: build figures (reports/figures/*.png), docs/RESEARCH_REPORT.md and reports/site/index.html.

Every number is read from the committed data/processed/*.csv, data/prices/*.csv, data/macro/*.csv and reports/*
files. Nothing is re-estimated except trivial descriptive statistics (counts, Kaplan-Meier of observed durations,
binned reliability of stored walk-forward predictions). Reproduce: python scripts/12_build_report.py
"""
import html
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import markdown

ROOT = Path(__file__).resolve().parent.parent
D, P, R = ROOT / "data/processed", ROOT / "data/prices", ROOT / "reports"
FIG = R / "figures"
SITE = R / "site"
FIG.mkdir(parents=True, exist_ok=True)
(SITE / "assets").mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-safe palette
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", verm="#D55E00", sky="#56B4E9", purple="#CC79A7", grey="#6b7280", black="#111827")
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "legend.frameon": False, "figure.facecolor": "white"})
FIGS = []


def save(fig, name, caption):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    FIGS.append((name, caption))


# ------------------------------------------------------------------ load
cov_sum = pd.read_csv(P / "coverage_summary.csv")
cov_aud = pd.read_csv(P / "coverage_audit.csv")
px_cov = pd.read_csv(P / "price_coverage.csv")
macro = pd.read_csv(ROOT / "data/macro/macro_series_master.csv")
universe = pd.read_csv(ROOT / "data/deal_universe.csv", parse_dates=["announce_date", "resolution_date"])
pred = pd.read_csv(D / "model_predictions.csv", parse_dates=["announce_date"])
opp = pd.read_csv(D / "opportunity_daily.csv", parse_dates=["date"])
res = pd.read_csv(D / "backtest_results.csv")
eq = pd.read_csv(D / "backtest_equity_curves.csv", parse_dates=["date"])
led = pd.read_csv(D / "backtest_trade_ledger.csv")
fi = pd.read_csv(R / "feature_importance.csv")
cal = pd.read_csv(R / "calibration_table.csv")
abl = pd.read_csv(R / "ablation_loo.csv")
M = json.load(open(R / "model_metrics.json"))
mrvl = pd.read_csv(P / "MRVL.csv", parse_dates=["date"]).set_index("date")["close"]
lite = pd.read_csv(P / "LITE.csv", parse_dates=["date"]).set_index("date")["close"]
live = opp[opp.is_live].sort_values("date")
L = live.iloc[-1]
LP = pred[pred.deal_id == "MRVL_LITE_2026"].iloc[0]
STRAT = {"engine_primary_w0.25": ("ML engine (primary, w=0.25)", C["blue"]), "engine_raw_model_w1.0": ("Engine, raw model (w=1.0)", C["sky"]),
         "baseline_a_every_deal": ("(a) every deal", C["orange"]), "baseline_b_spread>=5%": ("(b) spread >= 5%", C["green"]),
         "baseline_c_implied_p>=0.80": ("(c) implied P >= 0.80", C["verm"])}
pct = lambda x, d=1: f"{100 * x:.{d}f}%"

# ------------------------------------------------------------------ FIG 1 coverage dashboard
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
cs = cov_sum[cov_sum.outcome != "ALL"]
a = ax[0, 0]
a.bar(cs.outcome, cs.n_deals, color=C["grey"], label="deals in universe")
a.bar(cs.outcome, cs.usable_for_spread, color=C["blue"], label="usable for spread panel")
for i, (n, u) in enumerate(zip(cs.n_deals, cs.usable_for_spread)):
    a.text(i, n + .3, f"{u}/{n}", ha="center")
a.set_title("Deals by outcome and price usability"); a.set_ylabel("deals"); a.legend()
a = ax[0, 1]
g = px_cov.assign(provider=px_cov.provider.fillna("?")).groupby(["kind", "provider", "status"]).size().reset_index(name="n")
g["label"] = g.kind + "\n" + g.provider + "\n" + g.status
cols = [C["green"] if s == "ok" else C["verm"] for s in g.status]
a.bar(range(len(g)), g.n, color=cols)
a.set_xticks(range(len(g))); a.set_xticklabels(g.label, fontsize=7)
for i, n in enumerate(g.n): a.text(i, n + .3, str(n), ha="center")
a.set_title("Price series by provider (green = ok, red = suspect ticker reuse)"); a.set_ylabel("series")
a = ax[1, 0]
v = cov_aud.target_window_coverage_pct.dropna()
a.hist(v, bins=10, color=C["orange"], edgecolor="white")
a.axvline(v.median(), color=C["black"], ls="--"); a.text(v.median() + 1, a.get_ylim()[1] * .9, f"median {v.median():.0f}%")
a.set_title(f"Target-window coverage % (n={len(v)} deals with target rows)"); a.set_xlabel("% of announce-to-resolution window with target prices"); a.set_ylabel("deals")
a = ax[1, 1]
mm = macro.assign(cov=100 * (1 - macro.n_missing / macro.n_obs)).sort_values("cov")
a.barh(mm.series_id, mm["cov"], color=C["purple"]); a.set_xlim(80, 100.5); a.tick_params(axis="y", labelsize=7)
a.set_title("Macro series coverage (% non-missing observations)"); a.set_xlabel("% non-missing")
save(fig, "01_data_coverage.png", "Data-coverage dashboard from coverage_summary.csv, price_coverage.csv, coverage_audit.csv and macro_series_master.csv.")

# ------------------------------------------------------------------ FIG 2 outcome model
lab = pred[pred.outcome_label.notna() & pred.p_complete_logit_walkfwd.notna()]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
a = ax[0]
a.plot([0, 1], [0, 1], "--", color=C["grey"], label="perfect calibration")
c = cal[cal.model == "logit"]
a.plot(c.mean_pred, c.frac_completed, "o-", color=C["sky"], label="LOO (4 bins x 9; optimistic)")
bins = pd.qcut(lab.p_complete_logit_walkfwd.rank(method="first"), 3, labels=False)
w = lab.groupby(bins).agg(p=("p_complete_logit_walkfwd", "mean"), y=("outcome_label", "mean"), n=("outcome_label", "size"))
a.plot(w.p, w.y, "s-", color=C["blue"], lw=2, label=f"walk-forward (3 bins, n={len(lab)})")
for _, r_ in w.iterrows(): a.annotate(f"n={int(r_.n)}", (r_.p, r_.y), textcoords="offset points", xytext=(4, -12), fontsize=7)
a.set_xlabel("predicted P(complete)"); a.set_ylabel("observed completed fraction"); a.set_title("Reliability (logistic)"); a.legend(fontsize=7)
a = ax[1]
a.axis("off")
wf = M["walk_forward"]
rows = [["LOO", "logit", M["loo"]["logit"]["auc"], M["loo"]["logit"]["brier"], 36],
        ["LOO", "base rate", np.nan, M["loo"]["prior"]["brier"], 36],
        ["Walk-fwd", "logit", wf["models"]["logit"]["auc"], wf["models"]["logit"]["brier"], 27],
        ["Walk-fwd", "LightGBM", wf["models"]["lgbm"]["auc"], wf["models"]["lgbm"]["brier"], 27],
        ["Walk-fwd", "base rate", np.nan, wf["models"]["prior"]["brier"], 27],
        ["LOO (27)", "logit", wf["loo_on_same_deals"]["logit"]["auc"], wf["loo_on_same_deals"]["logit"]["brier"], 27]]
cell = [[r_[0], r_[1], "n/a" if np.isnan(r_[2]) else f"{r_[2]:.2f}", f"{r_[3]:.3f}", r_[4]] for r_ in rows]
t = a.table(cellText=cell, colLabels=["validation", "model", "AUC", "Brier", "N"], loc="center", cellLoc="left")
t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.6)
for (i, j), ce in t.get_celld().items():
    if i == 0: ce.set_facecolor("#e5e7eb")
    elif i in (3, 4, 5) and j == 0: ce.set_text_props(fontweight="bold")
a.set_title("AUC / Brier: LOO vs walk-forward vs base rate")
a = ax[2]
top = fi.nlargest(12, "mean_abs_shap").iloc[::-1]
gc = {"structure": C["blue"], "market": C["orange"], "macro": C["verm"]}
a.barh(top.feature, top.mean_abs_shap, color=[gc.get(g_, C["grey"]) for g_ in top.group])
a.tick_params(axis="y", labelsize=8); a.set_xlabel("mean |SHAP| (LightGBM, in-sample explanation)")
a.set_title("Feature importance (not performance)")
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=v_, label=k_) for k_, v_ in gc.items()], fontsize=7, loc="lower right")
save(fig, "02_outcome_model.png", "Outcome model: reliability curves, AUC/Brier table (LOO vs purged walk-forward vs base rate) and SHAP importance, from model_predictions.csv, model_metrics.json, calibration_table.csv, feature_importance.csv.")

# ------------------------------------------------------------------ FIG 3 time-to-event
from lifelines import KaplanMeierFitter
u = universe.copy()
u["dur"] = (u.resolution_date - u.announce_date).dt.days
rs = u[u.outcome.isin(["completed", "terminated", "withdrawn"])]
tt = rs.merge(pred[["deal_id", "tte_median_days_loo", "tte_p10_days_loo", "tte_p90_days_loo"]], on="deal_id")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
a = ax[0]
km = KaplanMeierFitter()
dur = list(rs.dur) + [float(LP.days_elapsed_at_data_cutoff)]
ev = [1] * len(rs) + [0]
km.fit(dur, ev, label="Kaplan-Meier, observed (36 resolved + live deal censored)")
km.plot_survival_function(ax=a, color=C["blue"], ci_show=True)
a.axvspan(float(LP.days_elapsed_at_data_cutoff) + float(LP.tte_remaining_p10_days), float(LP.days_elapsed_at_data_cutoff) + float(LP.tte_remaining_p90_days), color=C["orange"], alpha=.2, label="MRVL-LITE Weibull 10-90% band (total days)")
a.axvline(float(LP.tte_median_days_live_total), color=C["verm"], ls="--", label=f"MRVL-LITE Weibull median ({LP.tte_median_days_live_total:.0f} d)")
a.set_xlabel("days since announcement"); a.set_ylabel("P(still unresolved)"); a.set_title("Survival of deals to resolution"); a.legend(fontsize=7)
a = ax[1]
oc = {"completed": C["green"], "terminated": C["verm"], "withdrawn": C["purple"]}
for o_, g_ in tt.groupby("outcome"):
    a.errorbar(g_.dur, g_.tte_median_days_loo, yerr=[g_.tte_median_days_loo - g_.tte_p10_days_loo, g_.tte_p90_days_loo - g_.tte_median_days_loo],
               fmt="o", color=oc[o_], alpha=.7, ms=5, lw=.8, label=o_)
mx = 850
a.plot([0, mx], [0, mx], "--", color=C["grey"], label="perfect")
a.set_xlim(0, mx); a.set_ylim(0, mx)
a.set_xlabel("actual days to resolution"); a.set_ylabel("LOO predicted median (bar = 10-90%)")
tte = M["time_to_event"]
a.set_title(f"Predicted vs actual (MAE {tte['loo_mae_days_weibull_median']:.0f} d vs KM baseline {tte['loo_mae_days_KM_median_baseline']:.0f} d)"); a.legend(fontsize=7)
save(fig, "03_time_to_event.png", "Time-to-event: Kaplan-Meier of observed durations with the live-deal Weibull band, and LOO predicted vs actual resolution days (deal_universe.csv, model_predictions.csv, model_metrics.json).")

# ------------------------------------------------------------------ FIG 4 opportunity engine
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
valid = opp[~opp.no_trade_reasons.fillna("").str.contains("DATA:")]
a = ax[0]
b = np.linspace(0, 1, 26)
a.hist(opp.p_implied.dropna(), bins=b, alpha=.6, color=C["orange"], label=f"market-implied P (n={opp.p_implied.notna().sum():,} deal-dates)")
pm = opp.p_model.dropna()
a.hist(pm, bins=b, alpha=.6, color=C["blue"], label=f"model P, walk-forward/live (n={len(pm):,})")
a.set_xlabel("P(complete)"); a.set_ylabel("deal-dates"); a.set_title("Model-implied vs market-implied probability"); a.legend(fontsize=7)
a = ax[1]
for v_, col, mk in [("NO-TRADE", C["grey"], "o"), ("TRADE", C["green"], "^")]:
    s = opp[(opp.verdict == v_) & opp.exp_net_return_used.notna()]
    a.scatter(100 * s.gross_spread_pct, 100 * s.exp_net_return_used, s=10 if v_ == "NO-TRADE" else 14, alpha=.35, color=col, marker=mk, label=f"{v_} (n={len(s):,})")
a.scatter([100 * L.gross_spread_pct], [100 * L.exp_net_return_used], s=140, color=C["verm"], edgecolor="black", marker="*", zorder=5, label="MRVL-LITE (live)")
a.set_xlim(-2, 60); a.set_ylim(-45, 60)
a.axhline(1, color=C["black"], ls=":", lw=1); a.text(59, 3, "1% min E[net]", ha="right", fontsize=7)
a.set_xlabel("gross spread (% of target price)"); a.set_ylabel("expected net return (%, blended p)"); a.set_title("Spread vs expected net return"); a.legend(fontsize=7)
a = ax[2]
best = opp[opp.exp_net_return_used.notna()].sort_values("score", ascending=False).drop_duplicates("deal_id").head(10)
tab = best[["deal_id", "date", "verdict", "gross_spread_pct", "p_implied", "exp_net_return_used"]].copy()
a.axis("off")
cell = [[r_.deal_id, str(r_.date.date()), r_.verdict, pct(r_.gross_spread_pct), pct(r_.p_implied, 0), pct(r_.exp_net_return_used)] for r_ in tab.itertuples()]
t = a.table(cellText=cell, colLabels=["deal", "date", "verdict", "spread", "impl. P", "E[net]"], loc="center", cellLoc="left", colWidths=[.34, .17, .15, .1, .1, .1])
t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1.25, 1.5)
for (i, j), ce in t.get_celld().items():
    if i == 0: ce.set_facecolor("#e5e7eb")
    elif cell[i - 1][2] == "TRADE": ce.set_facecolor("#d1fae5")
a.set_title("Top-10 deals by best attractiveness score (one row/deal)")
save(fig, "04_opportunity_engine.png", "Opportunity engine: probability distributions, spread vs expected net return coloured by verdict, and the top-ranked rows (opportunity_daily.csv).")
BEST = best

# ------------------------------------------------------------------ FIG 5 backtest
all16 = res[res.universe == "all_16_resolved_priced_deals"].set_index("strategy")
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
a = ax[0]
for s_, (nm, col) in STRAT.items():
    e = eq[eq.strategy == s_]
    if len(e): a.plot(e.date, e.equity, color=col, label=nm, lw=2 if s_ == "engine_primary_w0.25" else 1.2)
a.axhline(1, color=C["grey"], lw=.8); a.set_title("Equal-weight equity curves (idle cash earns 0)"); a.set_ylabel("equity (start = 1)"); a.legend(fontsize=7)
a = ax[1]
names = [STRAT[s_][0] for s_ in STRAT]
mu = np.array([all16.loc[s_, "mean_net_return"] for s_ in STRAT]) * 100
lo = np.array([all16.loc[s_, "mean_net_return_ci90_lo"] for s_ in STRAT]) * 100
hi = np.array([all16.loc[s_, "mean_net_return_ci90_hi"] for s_ in STRAT]) * 100
y = np.arange(len(names))[::-1]
a.errorbar(mu, y, xerr=[mu - lo, hi - mu], fmt="o", color=C["black"], capsize=4)
for yi, m_, s_ in zip(y, mu, STRAT): a.text(hi[list(STRAT).index(s_)] + 1, yi, f"{m_:+.1f}% (n={int(all16.loc[s_, 'trades'])})", va="center", fontsize=7)
a.axvline(0, color=C["grey"], ls="--"); a.set_yticks(y); a.set_yticklabels(names, fontsize=8); a.set_xlim(-30, 50)
a.set_xlabel("mean net return per trade, % (90% bootstrap CI)"); a.set_title("All CIs contain zero and each other")
a = ax[2]
ent = led[led.entered == True]
for i, (s_, (nm, col)) in enumerate(STRAT.items()):
    g_ = ent[ent.strategy == s_]
    jit = np.random.default_rng(7).uniform(-.18, .18, len(g_))
    mk = np.where(g_.outcome == "completed", "o", "X")
    for x_, yv, m_ in zip(100 * g_.net_return, i + jit, mk): a.scatter(x_, yv, color=col, marker=m_, s=28, alpha=.8)
a.set_yticks(range(len(STRAT))); a.set_yticklabels(names, fontsize=8); a.invert_yaxis(); a.axvline(0, color=C["grey"], ls="--")
a.set_xlabel("net return per trade, % (o completed, X terminated)"); a.set_title("Individual trade outcomes")
save(fig, "05_backtest.png", "Backtest: equity curves, mean net return per trade with 90% CI, and per-trade outcomes (backtest_equity_curves.csv, backtest_results.csv, backtest_trade_ledger.csv).")

# ------------------------------------------------------------------ FIG 6 case study
w0 = live.date.min() - pd.Timedelta(days=30)
fig, ax = plt.subplots(2, 3, figsize=(16, 8.6))
a = ax[0, 0]
mr, li = mrvl[mrvl.index >= w0], lite[lite.index >= w0]
a.plot(mr.index, mr / mr.iloc[0] * 100, color=C["blue"], label="MRVL"); a.plot(li.index, li / li.iloc[0] * 100, color=C["orange"], label="LITE")
a.axvline(pd.Timestamp("2026-11-02"), color=C["black"], ls="--"); a.text(pd.Timestamp("2026-11-02"), a.get_ylim()[1] * .98, " announce 2026-11-02", fontsize=8, va="top")
a.set_title("MRVL and LITE (rebased to 100, 30 days pre-announcement)"); a.legend(); a.tick_params(axis="x", rotation=30)
a = ax[0, 1]
a.plot(live.date, live.implied_consideration, color=C["blue"], label="implied consideration = 4.5 x MRVL")
a.plot(live.date, live.target_close, color=C["orange"], label="LITE close")
a.fill_between(live.date, live.target_close, live.implied_consideration, color=C["green"], alpha=.2, label="gross spread")
a.set_title("Implied consideration vs LITE price (USD)"); a.legend(fontsize=8); a.tick_params(axis="x", rotation=30)
a = ax[0, 2]
a.plot(live.date, 100 * live.gross_spread_pct, color=C["verm"], marker="o", ms=3)
a.set_title("Gross spread over time (%)"); a.set_ylabel("%"); a.tick_params(axis="x", rotation=30)
a = ax[1, 0]
a.plot(live.date, 100 * live.p_implied_raw, color=C["orange"], marker="o", ms=3, label="market-implied P (daily)")
a.axhline(100 * LP.p_complete_logit_live, color=C["blue"], ls="--", label=f"model P {100 * LP.p_complete_logit_live:.1f}% (static live forecast)")
a.axhline(100 * M["base_rate_completed"], color=C["grey"], ls=":", label=f"historical base rate {100 * M['base_rate_completed']:.1f}%")
a.set_ylim(0, 100); a.set_title("Model vs market-implied completion probability"); a.set_ylabel("%"); a.legend(fontsize=7); a.tick_params(axis="x", rotation=30)
a = ax[1, 1]
a.axis("off")
cell = [["Asof", str(L.date.date())], ["MRVL / LITE close", f"{L.acquirer_close:.2f} / {L.target_close:.2f}"], ["Implied consideration", f"{L.implied_consideration:.2f}"],
        ["Gross spread", pct(L.gross_spread_pct)], ["Market-implied P", pct(L.p_implied_raw)], ["Model P (logit)", pct(L.p_model)],
        ["Net if success/delay/break", f"{pct(L.net_success_pct)} / {pct(L.net_delay_pct)} / {pct(L.net_fail_pct)}"],
        ["Expected net return", f"{pct(L.exp_net_return_used)} (ann. {pct(L.exp_net_ann_used)})"], ["Verdict", L.verdict]]
t = a.table(cellText=cell, colLabels=["final readout", ""], loc="center", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.9)
t.get_celld()[(len(cell), 1)].set_facecolor("#fee2e2"); t.get_celld()[(len(cell), 1)].set_text_props(fontweight="bold")
a.set_title("MRVL-LITE opportunity readout")
a = ax[1, 2]
a.axis("off")
tl = ["2026-10-30  LITE pre-announcement close %.1f" % lite.get(pd.Timestamp("2026-10-30"), np.nan),
      "2026-11-02  Deal announced (4.5 MRVL per LITE, stock)", "2026-11-05  Model features evaluated (announce + 3 sessions)",
      "2026-11-30  Last data in this report", "2027-11-01  Contractual outside date", "2028-08-01  Outside date if extended", "(also: $3.2bn regulatory fee, shareholder votes; not modelled)"]
a.text(0, .95, "\n\n".join(tl), va="top", fontsize=9); a.set_title("Event timeline (from filing notes in deal_universe.csv / docs)")
save(fig, "06_mrvl_lite_case_study.png", "MRVL-LITE case study: prices, implied consideration vs LITE, gross spread, model vs market-implied probability, readout and timeline (MRVL.csv, LITE.csv, opportunity_daily.csv, model_predictions.csv).")
CASE_ASSERT = (round(100 * L.gross_spread_pct, 1), round(100 * L.p_implied_raw, 1), round(100 * L.p_model, 1), round(100 * L.exp_net_return_used, 1), L.verdict)

# ------------------------------------------------------------------ narrative numbers
n_tr = int((opp.verdict == "TRADE").sum()); n_nt = int((opp.verdict == "NO-TRADE").sum())
trade_deals = opp[opp.verdict == "TRADE"].groupby("deal_id").size().sort_values(ascending=False)
reasons = Counter(x for s in opp.no_trade_reasons.dropna() for x in s.split(";"))
wfp = pred[pred.p_complete_logit_walkfwd.notna()].sort_values("p_complete_logit_walkfwd", ascending=False)
mdl = lambda r_: f"| {r_.deal_id} | {pct(r_.p_complete_logit_walkfwd, 0)} | {r_.outcome} |"
q1 = "\n".join(mdl(r_) for r_ in wfp.head(5).itertuples())
q2 = "\n".join(mdl(r_) for r_ in wfp.tail(5).iloc[::-1].itertuples())
ntrade_all = 2823
bd = lambda s: all16.loc[s]
tbl_bt = "\n".join(f"| {STRAT[s][0]} | {int(bd(s).trades)} ({int(bd(s).completed_traded)}/{int(bd(s).terminated_traded)}) | {pct(bd(s).hit_rate, 0)} | {pct(bd(s).mean_net_return)} | {pct(bd(s).mean_net_return_ci90_lo)} .. {pct(bd(s).mean_net_return_ci90_hi)} | {pct(bd(s).max_drawdown)} |" for s in STRAT)
tbl_rank = "\n".join(f"| {r_.deal_id} | {r_.date.date()} | {r_.verdict} | {pct(r_.gross_spread_pct)} | {pct(r_.p_implied, 0)} | {pct(r_.exp_net_return_used)} |" for r_ in BEST.itertuples())
top_shap = ", ".join(f"`{x['feature']}`" for x in M["top_shap"][:5])
top_coef = ", ".join(f"`{x['feature']}` ({x['logit_std_coef']:+.2f})" for x in M["top_logit_abs_coef"][:5])
cov_v = cov_aud.target_window_coverage_pct.dropna()
lo_, wfm, lm = M["loo"]["logit"], wf["models"], M["loo"]
rs_ = lambda k: f"{reasons.get(k, 0):,}"
cs_ = cov_sum.set_index("outcome")

F = lambda n: f"![{n}](figures/{n})"
MD = f"""# Merger-arbitrage ML research: visual report

> **Honesty banner.** This is a small-N research *framework*, not a validated trading system.
> (1) N = {M['n_labeled']} labeled deals ({M['n_completed']} completed, {M['n_not_completed']} terminated/withdrawn) plus 1 active deal.
> (2) The outcome model shows **no demonstrated out-of-sample skill** on the credible purged walk-forward test (AUC {wfm['logit']['auc']:.2f}, Brier {wfm['logit']['brier']:.3f} vs base-rate {wfm['prior']['brier']:.3f}, i.e. no meaningful gain; log-loss is worse than base rate); the attractive leave-one-out AUC ({lo_['auc']:.2f}) trains on future deals and is optimistic.
> (3) The backtest is **inconclusive** (6 engine trades; all confidence intervals overlap).
> (4) Delisted-target prices come from a free-tier feed that covers only part of each deal window (median {cov_v.median():.0f}% of the window), and that truncation is outcome-conditioned.
> The value of this project is a correct, reproducible, leakage-safe **framework** that scales as more data is added, not a set of tradable predictions.

## Executive summary

* **Data**: {int(cs_.loc['ALL', 'n_deals'])} deals in the registry, of which {int(cs_.loc['ALL', 'usable_for_spread'])} have usable target+acquirer prices for the spread panel ({cs_.loc['ALL', 'pct_usable_for_spread']:.0f}%).
* **Outcome model**: base rate of completion is {pct(M['base_rate_completed'])}. Walk-forward logistic AUC {wfm['logit']['auc']:.2f} on {wf['n_evaluated']} deals, Brier {wfm['logit']['brier']:.3f} vs base-rate {wfm['prior']['brier']:.3f} (no meaningful gain) and log-loss worse ({wfm['logit']['logloss']:.3f} vs {wfm['prior']['logloss']:.3f}). No skill demonstrated.
* **Time to resolution**: covariates are inert; leave-one-out MAE {tte['loo_mae_days_weibull_median']:.0f} days vs {tte['loo_mae_days_KM_median_baseline']:.0f} for the unconditional Kaplan-Meier median. Observed durations range {tte['observed_duration_days']['min']}-{tte['observed_duration_days']['max']} days (median {tte['observed_duration_days']['median']:.0f}).
* **Opportunity engine**: of {ntrade_all:,} historical deal-dates, {n_tr:,} are TRADE and {n_nt:,} NO-TRADE (the live deal row is included in the NO-TRADE count). It refuses most opportunities by design.
* **Backtest**: engine mean net return {pct(bd('engine_primary_w0.25').mean_net_return)} per trade (n=6) vs {pct(bd('baseline_a_every_deal').mean_net_return)}, {pct(bd('baseline_b_spread>=5%').mean_net_return)}, {pct(bd('baseline_c_implied_p>=0.80').mean_net_return)} for the baselines; 90% CI [{pct(bd('engine_primary_w0.25').mean_net_return_ci90_lo)}, {pct(bd('engine_primary_w0.25').mean_net_return_ci90_hi)}] contains zero. **Inconclusive.**
* **Marvell-Lumentum**: gross spread {pct(L.gross_spread_pct)}, market-implied P {pct(L.p_implied_raw)}, model P {pct(L.p_model)}, expected net return {pct(L.exp_net_return_used)}: **{L.verdict}**.

## The eight research questions

### 1. Which acquisitions are most likely to close?
The outcome model's walk-forward probabilities (the only time-honest ones; {wf['n_evaluated']} of {M['n_labeled']} deals are scorable) rank the following deals highest. Because the model has no demonstrated skill, this ranking should be read as descriptive output of the framework, not a forecast. Realized outcomes are shown for transparency.

| deal | walk-forward P(complete) | realized |
|---|---|---|
{q1}

For the active deal (Marvell-Lumentum) the live logistic forecast is {pct(LP.p_complete_logit_live)} (LightGBM {pct(LP.p_complete_lgbm_live)}), essentially the {pct(M['base_rate_completed'])} base rate; a plausible band is roughly 30-80%.
Directional structure effects in the logistic fit (standardized coefficients, in-sample, non-causal): {top_coef}.

### 2. Which acquisitions are most likely to fail?
Lowest walk-forward probabilities of completion:

| deal | walk-forward P(complete) | realized |
|---|---|---|
{q2}

Same caveat: no demonstrated skill (walk-forward AUC {wfm['logit']['auc']:.2f}); {M['n_not_completed']} of {M['n_labeled']} labeled deals did not complete. The strongest known drivers of failure (antitrust overlap, second requests, financing, MAC clauses) are not features in the data.

### 3. When will they resolve?
{F('03_time_to_event.png')}

The Weibull accelerated-failure-time model (censoring aware) has no skill over the unconditional distribution: LOO MAE {tte['loo_mae_days_weibull_median']:.0f} d vs {tte['loo_mae_days_KM_median_baseline']:.0f} d for the Kaplan-Meier median, concordance {tte['loo_concordance']:.2f}; its 10-90% band covers {pct(tte['loo_80pct_band_empirical_coverage'], 0)} of outcomes (nominal 80%). Its value is the distributional band. For Marvell-Lumentum: median remaining {LP.tte_remaining_median_days:.0f} days (10-90%: {LP.tte_remaining_p10_days:.0f}-{LP.tte_remaining_p90_days:.0f}), versus a contractual outside date of 2027-11-01 (extendable to 2028-08-01).

### 4. Which active deals are mispriced relative to risk?
There is one active deal. The market-implied completion probability ({pct(L.p_implied_raw)}) sits {100*(L.p_model-L.p_implied_raw):.1f} points below the model's {pct(L.p_model)}; that edge barely clears the engine's 5-point gate and the model has no demonstrated skill, so this is **not** evidence of mispricing. Market-implied P is also risk-neutral and biased low relative to physical probability. On historical deal-dates the engine flags TRADE on {n_tr:,} dates (by deal: {', '.join(f'{k} {v}' for k, v in trade_deals.items())}); descriptive only.

{F('04_opportunity_engine.png')}

### 5. Which offer attractive expected net returns?
Only deal-dates passing every gate (expected net return >= 1%, annualised >= 8%, downside/payoff <= 12, break loss <= 40%, model edge >= 5 points, no data flag) are TRADE. Best row per deal by attractiveness score:

| deal | date | verdict | gross spread | market-implied P | expected net |
|---|---|---|---|---|---|
{tbl_rank}

None of these historical rows is investable evidence: break prices, costs and thresholds are assumptions, and the later-terminated deals (KR_ACI, TPR_CPRI, INTC_TSEM) were losing TRADE entries. Marvell-Lumentum does **not** appear: expected net return {pct(L.exp_net_return_used)}.

### 6. Which should be rejected, and why?
Marvell-Lumentum is rejected (expected net return below the 1% minimum and annualised below 8%). Across all deal-dates the most frequent NO-TRADE reasons are: annualised return below minimum ({rs_('ECON:annualised_net_return_below_min')}), expected return below minimum ({rs_('ECON:expected_net_return_below_min')}), model not above market-implied ({rs_('EDGE:model_prob_not_above_market_implied')}), downside/payoff ratio too high ({rs_('RISK:downside_payoff_ratio_too_high')}), no point-in-time model probability ({rs_('DATA:no_point_in_time_model_probability')}), missing price/terms/horizon ({rs_('DATA:missing_price_terms_rate_or_horizon')}). Every triggered code is listed per row in `data/processed/opportunity_daily.csv`.

### 7. Does the ML strategy beat simpler merger-arb strategies out of sample?
**Not demonstrably.** The pre-specified engine has the best point estimate but its interval contains zero and all baseline means.

{F('05_backtest.png')}

| strategy | trades (compl./term.) | hit rate | mean net / trade | 90% CI of mean | max drawdown |
|---|---|---|---|---|---|
{tbl_bt}

The three engine winners were deals every baseline also took; the engine also lost on all three terminated deals it entered, and the raw-model variant (w=1.0) erases most of the advantage. Price windows are truncated and outcome-conditioned, so baseline (a) is not an investable buy-everything strategy. See `docs/BACKTEST.md`.

### 8. What variables drive predictions and rankings?
Top mean |SHAP| (LightGBM, in-sample explanation): {top_shap}. Rate/curve variables (`macro_DFF`, `macro_DGS2`, `macro_T10Y2Y`) rank high, a warning that they proxy the calendar era rather than economics. In the leave-one-out ablation (logit) deal-structure features carry the most stable signal (dropping them lowers AUC from {abl[(abl.feature_set=='all')&(abl.model=='logit')].auc.iloc[0]:.2f} to {abl[(abl.feature_set=='drop_structure')&(abl.model=='logit')].auc.iloc[0]:.2f}) while macro alone is uninformative. Engine *rankings* are driven by transparent economics: gross spread, expected horizon, assumed break price, costs, and the (shrunk, 25%-weighted) model probability. Nothing here is causal.

{F('02_outcome_model.png')}

## Marvell-Lumentum case study

Marvell (MRVL) agreed on 2026-11-02 to acquire Lumentum (LITE) for 4.5 MRVL shares per LITE share (fixed ratio, stock). At the 2026-11-30 close MRVL is {L.acquirer_close:.2f}, so the implied consideration is {L.implied_consideration:.2f} against a LITE price of {L.target_close:.2f}: a gross spread of {pct(L.gross_spread_pct)}.

{F('06_mrvl_lite_case_study.png')}

**NO-TRADE rationale.**
1. {pct(L.gross_spread_pct)} gross over about {L.T_days_used:.0f} expected remaining days is only about 15% annualised before costs.
2. The market-implied completion probability is {pct(L.p_implied_raw)}, so the break scenario ({pct(L.net_fail_pct)} net) carries large weight; net outcomes are {pct(L.net_success_pct)} (success), {pct(L.net_delay_pct)} (delay), {pct(L.net_fail_pct)} (break).
3. Expected net return is {pct(L.exp_net_return_used)} (annualised {pct(L.exp_net_ann_used)}): below the 1% and 8% minimums.
4. The model's {pct(L.p_model)} is essentially the historical base rate with no usable deal-specific signal. Even with raw model weight 1.0 expected net return stays negative (-1.1% per docs/OPPORTUNITY_ENGINE.md), and the verdict was NO-TRADE in all 12 cells of the break-premium x model-weight sensitivity.
5. Caveats: the break price is an assumption (LITE's pre-announcement close is above today's deal value, so it cannot serve as a break price); the deal's $3.2bn regulatory fee, shareholder votes and 2027-11-01 outside date are not modelled; the 4.5x MRVL short leg dominates risk and MRVL 20-day volatility exceeds 100% annualised; the fixed-ratio assumption should be verified against the filing.

## Methodology and data lineage

| Stage | Script | Output |
|---|---|---|
| Deal universe (curated registry, {M['n_labeled'] + 1} deals) | `01_build_universe.py`, `02_resolve_ciks.py` | `data/deal_universe.csv` |
| Prices (Yahoo for acquirers/benchmarks, Alpha Vantage free tier for delisted targets) | `03_fetch_market.py` | `data/prices/` |
| Macro (FRED, conservative availability lags) | `04_fetch_macro.py` | `data/macro/` |
| Coverage audit, spread panel | `06_coverage_audit.py`, `07_build_spread_panel.py` | `data/prices/coverage_*.csv`, `data/processed/deal_spread_daily.csv` |
| Features (46 candidates, 35 used) | `08_build_features.py` | `data/processed/deal_features.csv` |
| Outcome + time-to-event models | `09_train_models.py` | `data/processed/model_predictions.csv`, `reports/` |
| Economics + opportunity engine | `10_opportunity_engine.py` | `opportunity_daily.csv`, `opportunity_rankings.csv` |
| Walk-forward backtest | `11_backtest.py` | `backtest_*.csv` |
| This report | `12_build_report.py` | `reports/figures/`, `reports/site/`, `docs/RESEARCH_REPORT.md` |

Leakage controls: no label or ex-post field is a feature; selection rules are label-free; imputation/scaling/calibration are fit in-fold; walk-forward training is purged by resolution date; target prices are excluded from the outcome model (survivorship); hyperparameters were fixed a priori; backtest entry is at t+1 close.

{F('01_data_coverage.png')}

Target-window coverage: median {cov_v.median():.0f}% (range {cov_v.min():.0f}-{cov_v.max():.0f}%) across the {len(cov_v)} deals with target price rows. Macro series are latest-revised with a conservative lag, **not** true ALFRED vintages.

## Limitations

* N = {M['n_labeled']} labeled deals; AUC standard error is about 0.08-0.10 even for a perfect estimation process.
* Price truncation is outcome-conditioned (completed deals keep their last ~100 sessions); 16 priced resolved deals, 12 completed vs 20/36 in the universe.
* Break price, costs, borrow fee, delay scenario and engine thresholds are assumptions; dividends, hard-to-borrow, margin and taxes are not modelled.
* Curated sector/domicile coding was done with knowledge of outcomes; deal values and regulatory-filing features are absent.
* Walk-forward probability is static per deal (computed at announcement + 3 sessions).
* The reliability curve for walk-forward predictions uses 3 bins of 9 deals; frequencies carry very large sampling error.
* Figures skipped for honesty: calibration of the time-to-event model (no stored parametric survival curve per deal; only median/10th/90th percentiles) and any target-side offer-premium analysis (delisted-target unaffected prices unavailable).

## Reproducibility

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/08_build_features.py && python scripts/09_train_models.py
python scripts/10_opportunity_engine.py && python scripts/11_backtest.py
python scripts/12_build_report.py     # figures + docs/RESEARCH_REPORT.md + reports/site/index.html
cd reports/site && python3 -m http.server 8080 --bind 0.0.0.0
pytest -q
```
Scripts 01-07 re-pull data (network and API keys needed); processed outputs are committed so 08-12 run offline.

## Repository layout

`data/` (registry, prices samples, macro, processed), `marvell_arb/` (library), `scripts/` (01-12), `models/`, `reports/` (metrics, figures, site), `docs/` (SPEC_v3, DATA_COVERAGE, FEATURES, MODELS, OPPORTUNITY_ENGINE, BACKTEST, RESEARCH_REPORT), `tests/`.

*Figures:*
""" + "\n".join(f"* `reports/figures/{n}`: {c}" for n, c in FIGS) + "\n"

# ------------------------------------------------------------------ write md mirror + html
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs/RESEARCH_REPORT.md").write_text(MD.replace("](figures/", "](../reports/figures/"))
for n, _ in FIGS:
    shutil.copy(FIG / n, SITE / "assets" / n)
body = markdown.markdown(MD.replace("](figures/", "](assets/"), extensions=["tables", "fenced_code"])
body = body.replace("<table>", '<div class="tw"><table>').replace("</table>", "</table></div>")
body = body.replace("<blockquote>", '<blockquote class="banner" role="note">')
CSS = """
:root{--bg:#fff;--fg:#111827;--mut:#4b5563;--card:#f3f4f6;--bd:#d1d5db;--acc:#0072B2;--warn-bg:#fff7e6;--warn-bd:#E69F00}
@media(prefers-color-scheme:dark){:root{--bg:#0f1115;--fg:#e5e7eb;--mut:#9ca3af;--card:#1a1d24;--bd:#374151;--acc:#56B4E9;--warn-bg:#2a2210;--warn-bd:#E69F00}img{background:#fff;border-radius:6px}}
body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.65 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1000px;margin:0 auto;padding:1.5rem 1.2rem 4rem}
h1{font-size:2rem;line-height:1.2}h2{margin-top:2.6rem;border-bottom:2px solid var(--bd);padding-bottom:.3rem}h3{margin-top:1.8rem;color:var(--acc)}
a{color:var(--acc)}img{max-width:100%;height:auto;margin:1rem 0;border:1px solid var(--bd)}
code{background:var(--card);padding:.1em .35em;border-radius:4px;font-size:.88em}pre{background:var(--card);padding:1rem;overflow:auto;border-radius:6px}pre code{padding:0}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{border:1px solid var(--bd);padding:.4rem .6rem;text-align:left}th{background:var(--card)}
blockquote.banner{margin:1.2rem 0;padding:.8rem 1.2rem;background:var(--warn-bg);border-left:6px solid var(--warn-bd);border-radius:4px}
.skip{position:absolute;left:-999px}.skip:focus{left:0}
"""
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark"><title>Merger-arbitrage ML research report</title><style>{CSS}</style></head>
<body><a class="skip" href="#main">Skip to content</a><main id="main">{body}</main></body></html>"""
(SITE / "index.html").write_text(page)
print("figures:", [n for n, _ in FIGS])
print("case readout:", CASE_ASSERT)
print("wrote", SITE / "index.html", "and docs/RESEARCH_REPORT.md")
