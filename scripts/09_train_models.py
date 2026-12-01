#!/usr/bin/env python3
"""Phase 5: Objective-A models. Reproduces models/, reports/, data/processed/model_predictions.csv."""
import sys, json, pickle; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
from marvell_arb import config, features as F, models as M

ROOT = config.ROOT; REP = ROOT / "reports"; MOD = ROOT / "models"
REP.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
OUT = config.PROCESSED_DIR / "model_predictions.csv"
FEAT_CSV = config.PROCESSED_DIR / "deal_features.csv"

df = pd.read_csv(FEAT_CSV)
feats, dropped = M.select_model_features(df)
print(f"model features: {len(feats)}  dropped: {dropped}")
lab = df[df.event_observed == 1].copy()
live = df[df.outcome == "active"].copy()
y = lab.outcome_label.astype(int)
res = {"n_labeled": len(lab), "n_completed": int(y.sum()), "n_not_completed": int((1 - y).sum()),
       "n_live": len(live), "features_used": feats, "features_dropped": dropped,
       "base_rate_completed": float(y.mean())}

# ---------------- LOO (all labeled deals)
pred = lab[["deal_id", "announce_date", "outcome", "outcome_label"]].copy()
oof = {}
for name in M.MODELS:
    oof[name] = M.loo_predict(name, lab[feats].values, y)
    pred[f"p_complete_{name}_loo"] = oof[name]
oof["prior"] = M.prior_loo(y)
res["loo"] = {}
for k, p in oof.items():
    res["loo"][k] = {**M.metrics(y, p), **(M.bootstrap_ci(y, p) if k != "prior" else {})}
res["loo"]["prior"]["auc"] = None
res["loo"]["prior"]["auc_note"] = "AUC of a leave-one-out base rate is degenerate (0.0 by construction: removing a positive lowers the prior); not a model score"

# ---------------- leave-one-ACQUIRER-out (stricter: removes same-acquirer repeat deals, e.g. AVGO x3, MSFT x4)
grp = lab.acquirer_ticker.fillna(lab.deal_id).values
res["leave_one_acquirer_out"] = {}
goo = {}
for name in M.MODELS:
    goo[name] = M.loo_predict(name, lab[feats].values, y, groups=grp)
    pred[f"p_complete_{name}_loao"] = goo[name]
    res["leave_one_acquirer_out"][name] = {**M.metrics(y, goo[name]), **M.bootstrap_ci(y, goo[name])}
pg_ = M.prior_loo(y, groups=grp)
res["leave_one_acquirer_out"]["prior"] = {**M.metrics(y, pg_), "auc": None}

# ---------------- purged walk-forward
wf = {}
for name in M.MODELS:
    w = M.walk_forward_predict(name, lab, feats)
    wf[name] = w; pred[f"p_complete_{name}_walkfwd"] = w
ok = wf["logit"].notna() & wf["lgbm"].notna()
res["walk_forward"] = {"n_evaluated": int(ok.sum()), "note": "expanding window ordered by announce_date; training set purged to deals whose resolution_date <= test eval_date; min 8 train deals, >=2 per class"}
if ok.sum() >= 5:
    yw = y[ok]
    prior_w = []
    for i in lab.index[ok]:
        trn = lab[pd.to_datetime(lab.resolution_date) <= pd.Timestamp(lab.loc[i, "eval_date"])]
        prior_w.append(trn.outcome_label.mean())
    res["walk_forward"]["models"] = {n: M.metrics(yw, wf[n][ok]) for n in M.MODELS}
    res["walk_forward"]["models"]["prior"] = {**M.metrics(yw, np.array(prior_w)), "auc": None}
    pos = [lab.index.get_loc(i) for i in lab.index[ok]]
    res["walk_forward"]["loo_on_same_deals"] = {n: M.metrics(yw, np.asarray(oof[n])[pos]) for n in ["logit", "lgbm"]}
    res["walk_forward"]["class_counts_evaluated"] = {"completed": int(yw.sum()), "not_completed": int((1 - yw).sum())}

# ---------------- calibration (on LOO OOS predictions)
cal = {}
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for j, name in enumerate(["logit", "lgbm"]):
    p = np.asarray(oof[name]); platt, iso = M.calibrate_loo(y.values, p)
    cal[name] = {"raw": M.metrics(y, p), "platt_loo": M.metrics(y, platt), "isotonic_loo": M.metrics(y, iso),
                 "reliability_4bins": M.reliability(y.values, p).round(4).to_dict("records")}
    pred[f"p_complete_{name}_loo_platt"] = platt; pred[f"p_complete_{name}_loo_isotonic"] = iso
    r = M.reliability(y.values, p)
    ax[j].plot([0, 1], [0, 1], "k--", lw=1); ax[j].plot(r.mean_pred, r.frac_completed, "o-")
    for _, q in r.iterrows(): ax[j].annotate(f"n={int(q.n)}", (q.mean_pred, q.frac_completed))
    ax[j].set_title(f"{name}: LOO reliability (4 quantile bins, N={len(y)})"); ax[j].set_xlabel("mean predicted P(complete)"); ax[j].set_ylabel("observed fraction completed")
plt.tight_layout(); plt.savefig(REP / "calibration_reliability.png", dpi=110); plt.close()
res["calibration"] = cal
pd.DataFrame([{"model": n, **q} for n in cal for q in cal[n]["reliability_4bins"]]).to_csv(REP / "calibration_table.csv", index=False)

# ---------------- ablation (LOO)
groups = {g: [c for c in feats if M.group_of(c) == g] for g in ["structure", "market", "macro"]}
res["feature_groups"] = {g: v for g, v in groups.items()}
abl = []
sets = {"all": feats, **{f"drop_{g}": [c for c in feats if c not in groups[g]] for g in groups},
        **{f"only_{g}": groups[g] for g in groups}}
for sname, cols in sets.items():
    for name in M.MODELS:
        p = M.loo_predict(name, lab[cols].values, y)
        abl.append({"feature_set": sname, "model": name, "n_features": len(cols), **M.metrics(y, p)})
abl.append({"feature_set": "prior_only", "model": "base_rate", "n_features": 0, **M.metrics(y, oof["prior"])})
pd.DataFrame(abl).round(4).to_csv(REP / "ablation_loo.csv", index=False)

# ---------------- final fits, SHAP, coefficients
import shap
fin_lgbm = M.make_lgbm().fit(lab[feats], y)
fin_logit = M.make_logit().fit(lab[feats].values, y)
sv = shap.TreeExplainer(fin_lgbm).shap_values(lab[feats])
sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if getattr(sv, "ndim", 2) == 3 else sv)
imp = pd.DataFrame({"feature": feats, "group": [M.group_of(c) for c in feats], "mean_abs_shap": np.abs(sv).mean(0),
                    "logit_std_coef": fin_logit[-1].coef_[0]}).sort_values("mean_abs_shap", ascending=False)
imp.round(5).to_csv(REP / "feature_importance.csv", index=False)
plt.figure(); shap.summary_plot(sv, lab[feats], show=False, max_display=15)
plt.title("SHAP (LightGBM, fit on all 36 labeled deals; IN-SAMPLE explanation, not performance)", fontsize=8)
plt.tight_layout(); plt.savefig(REP / "shap_summary.png", dpi=110); plt.close()
res["top_shap"] = imp.head(8)[["feature", "mean_abs_shap", "logit_std_coef"]].round(4).to_dict("records")
res["top_logit_abs_coef"] = imp.reindex(imp.logit_std_coef.abs().sort_values(ascending=False).index).head(8)[["feature", "logit_std_coef"]].round(4).to_dict("records")
pickle.dump({"model": fin_lgbm, "features": feats}, open(MOD / "outcome_lgbm.pkl", "wb"))
pickle.dump({"model": fin_logit, "features": feats}, open(MOD / "outcome_logit.pkl", "wb"))

# ---------------- time to event
tdf = df.reset_index(drop=True)
tdf_use = tdf[["deal_id", "time_to_resolution_days", "event_observed"] + M.TTE_FEATS]
loo_t = M.tte_loo(tdf_use)
rs = tdf.loc[loo_t.index]
actual = rs.time_to_resolution_days.values
mae_model = float(np.mean(np.abs(loo_t.median_days.values - actual)))
# baselines (LOO): train-set Kaplan-Meier median
bl = []
for i in loo_t.index:
    tr = tdf.drop(index=i); km = KaplanMeierFitter().fit(tr.time_to_resolution_days, tr.event_observed)
    bl.append(km.median_survival_time_)
mae_km = float(np.mean(np.abs(np.array(bl) - actual)))
cidx = float(concordance_index(actual, loo_t.median_days.values, rs.event_observed.values))
cover = float(np.mean((actual >= loo_t.p10_days.values) & (actual <= loo_t.p90_days.values)))
res["time_to_event"] = {"model": "Weibull AFT (lifelines, L2 penalizer 0.5), standardized covariates, in-fold imputation",
    "covariates": M.TTE_FEATS, "n_resolved_loo": int(len(rs)), "n_censored_in_training": int((tdf.event_observed == 0).sum()),
    "loo_mae_days_weibull_median": mae_model, "loo_mae_days_KM_median_baseline": mae_km,
    "loo_concordance": cidx, "loo_80pct_band_empirical_coverage": cover,
    "observed_duration_days": {"median": float(rs.time_to_resolution_days.median()), "min": int(actual.min()), "max": int(actual.max())},
    "note": "event = any resolution (completion OR termination); the model is not conditioned on outcome"}
fit_all = M._tte_fit(tdf_use, M.TTE_FEATS)
pickle.dump(fit_all, open(MOD / "tte_weibull_aft.pkl", "wb"))
tdf_ev = tdf_use.copy()
tot = pd.concat([loo_t, ])
pred = pred.merge(loo_t.join(tdf[["deal_id"]]).rename(columns={"expected_days": "tte_expected_days_loo", "median_days": "tte_median_days_loo",
      "p10_days": "tte_p10_days_loo", "p90_days": "tte_p90_days_loo"}), on="deal_id", how="left")

# ---------------- live deal
rows = []
for _, r in live.iterrows():
    Xl = pd.DataFrame([r[feats]]).astype(float)
    pl, pg = float(fin_logit.predict_proba(Xl.values)[0, 1]), float(fin_lgbm.predict_proba(Xl)[0, 1])
    elapsed = int(r.time_to_resolution_days)
    row_t = tdf.loc[tdf.deal_id == r.deal_id]
    tot_ = M._tte_predict(fit_all, row_t).iloc[0]; cond = M._tte_predict(fit_all, row_t, elapsed=[elapsed]).iloc[0]
    kmf = KaplanMeierFitter().fit(tdf.time_to_resolution_days, tdf.event_observed)
    sf = kmf.survival_function_.iloc[:, 0]; s0 = sf[sf.index <= elapsed].iloc[-1]
    km_rem = sf[sf.index > elapsed] / s0
    km_cond_med = float(km_rem.index[np.argmax(km_rem.values <= 0.5)] - elapsed) if (km_rem.values <= 0.5).any() else np.nan
    rows.append({"deal_id": r.deal_id, "km_baseline_remaining_median_days": km_cond_med, "km_baseline_total_median_days": float(kmf.median_survival_time_), "announce_date": r.announce_date, "outcome": "active", "outcome_label": np.nan,
                 "p_complete_logit_live": pl, "p_complete_lgbm_live": pg, "p_complete_mean_live": (pl + pg) / 2,
                 "tte_expected_days_live_total": tot_.expected_days, "tte_median_days_live_total": tot_.median_days,
                 "tte_expected_days_live_conditional_remaining": cond.expected_days - elapsed,
                 "tte_remaining_median_days": cond.median_days - elapsed, "tte_remaining_p10_days": cond.p10_days - elapsed,
                 "tte_remaining_p90_days": cond.p90_days - elapsed, "days_elapsed_at_data_cutoff": elapsed})
    res["live"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}
pred = pd.concat([pred, pd.DataFrame(rows)], ignore_index=True)
pred["prediction_type"] = np.where(pred.outcome == "active", "LIVE_fit_on_all_labeled_deals", "out_of_sample_LOO_and_purged_walkforward")
pred.round(5).to_csv(OUT, index=False)
res["time_to_event"]["tte_full_fit_coefs"] = {str(k): round(float(v), 4) for k, v in fit_all["model"].params_["lambda_"].items()}
json.dump(res, open(REP / "model_metrics.json", "w"), indent=2, default=float)
print(json.dumps({k: res[k] for k in ["loo", "walk_forward", "time_to_event", "live", "top_shap"]}, indent=1, default=float))
print(json.dumps(res["leave_one_acquirer_out"], indent=1, default=float)); print(pd.DataFrame(abl).round(3).to_string())
print(imp.head(10).round(4).to_string())
for n in cal: print(n, {k: cal[n][k] for k in ["raw", "platt_loo", "isotonic_loo"]})
