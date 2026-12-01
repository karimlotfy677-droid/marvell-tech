# Phase 5 - Objective-A models (outcome + time-to-event)

Reproduce: `python scripts/08_build_features.py && python scripts/09_train_models.py` (deterministic, seed 7).
Artifacts: `data/processed/model_predictions.csv`, `reports/` (metrics JSON, ablation, calibration, SHAP, importance), `models/` (small pickles).

## Status in one paragraph
This is a **research framework**, not a validated predictor. N = 36 labeled deals (20 completed, 16 terminated/withdrawn) plus 1 active deal.
The only result that survives an honest time-ordered test is "**no demonstrated skill over the base rate**". Leave-one-out results for the logistic model look
good (AUC 0.86) but the purged walk-forward test, which is the closest to real use, does not support them (AUC 0.64 with Brier worse than the base rate).
Treat all point estimates as having very wide uncertainty. The code is built so that the same pipeline re-runs unchanged when more deals/prices are added.

## Data and features
`data/processed/deal_features.csv`: 46 registry features in 4 groups (see `docs/FEATURES.md`). The model uses **35**: it drops (label-free rule) the survivorship-biased target-price
group (5, availability encodes outcome), redundant one-hots (3), columns >50% missing (`exchange_ratio`, HY/IG OAS), and binary columns with <3 minority cases (`unsolicited_proposal`, `acquirer_is_individual`).
Groups used: deal structure 8, acquirer/market 20, macro 7. Imputation (median) and scaling happen inside each training fold; LightGBM handles NaN natively. Hyperparameters were fixed a priori (not tuned on outcomes).
Macro features are conservative-lag latest-revised data, **not** true ALFRED vintages (no API key); only unrevised daily series are used.

## Outcome model (P[complete]; label = completed vs terminated/withdrawn)
Models: L2 logistic regression (C=0.3; standardized) and a deliberately tiny LightGBM (80 trees, depth 2, 4 leaves, strong regularization).
Baseline: base rate of the training set. 95% CIs are bootstrap over the 36 out-of-sample predictions (they ignore refit variance, so they are if anything too narrow).

| Validation (all OUT-OF-SAMPLE predictions) | model | N | AUC | Brier | log-loss |
|---|---|---|---|---|---|
| Leave-one-deal-out (LOO) | logit | 36 | 0.86 (CI 0.72-0.96) | 0.146 (0.096-0.201) | 0.438 |
| LOO | LightGBM | 36 | 0.34 (CI 0.17-0.55) | 0.310 | 0.824 |
| LOO | base rate | 36 | n/a (degenerate) | 0.261 | 0.716 |
| Leave-one-ACQUIRER-out (drops repeat acquirers: AVGO, MSFT, PFE, ...) | logit | 36 | 0.86 (CI 0.72-0.96) | 0.146 | 0.437 |
| Leave-one-acquirer-out | LightGBM | 36 | 0.31 (CI 0.14-0.52) | 0.315 | 0.833 |
| **Purged walk-forward** (time-ordered, train only on deals already resolved at test eval date) | logit | 27 | 0.64 | 0.256 | 0.731 |
| Purged walk-forward | LightGBM | 27 | 0.44 | 0.313 | 0.831 |
| Purged walk-forward | base rate | 27 | n/a | 0.263 | 0.720 |
| (same 27 deals under LOO, for comparison) | logit / LightGBM | 27 | 0.79 / 0.35 | 0.170 / 0.298 | 0.49 / 0.80 |

Walk-forward: expanding window by announce date; the first 9 deals cannot be scored (need >=8 resolved training deals with >=2 per class at the test deal's eval date). 17 completed / 10 not.
LOO/LOAO train on *future* deals and on deals whose outcome was not yet known; they are reported but labeled optimistic. The gap between LOO (logit 0.79 AUC on the same 27 deals) and walk-forward (0.64) is consistent with
era leakage (macro/market features act as time identifiers; neighbouring-in-time deals share regimes) - this is a hypothesis, not proven. The LightGBM AUC < 0.5 under LOO is the known
anti-learning artefact of leave-one-out with tiny N and a model that mostly fits noise; it means LightGBM should not be used here.

**Calibration** (reliability on LOO predictions, 4 quantile bins of 9 deals, `reports/calibration_reliability.png`, `calibration_table.csv`): logit bins (mean pred -> observed completed) 0.15->0.00, 0.47->0.67, 0.67->0.67, 0.91->0.89: ordered and roughly calibrated in-sample-LOO.
LightGBM is anti-calibrated (0.38->0.67 ... 0.74->0.33). Leave-one-out Platt / isotonic recalibration (calibrator fit on the other deals' OOS predictions) did **not** improve the logit (Brier 0.146 -> 0.166 Platt / 0.174 isotonic) and only partly repairs LightGBM (Brier 0.310 -> 0.251 Platt, i.e. only marginally better than the 0.261 base-rate Brier). With 9 deals per bin, bin frequencies have +-0.15 or larger error.

**Ablation** (LOO; `reports/ablation_loo.csv`), logit AUC/Brier: all 0.86/0.146; drop structure 0.66/0.244; drop market 0.78/0.184; drop macro 0.80/0.180; only structure 0.76/0.201; only market 0.59/0.264; only macro 0.41/0.281 (no information).
Reading: deal-structure features carry the most stable signal; macro alone is useless; the all-feature result is the highest but is also where era leakage can hide. LightGBM ablations are all near or below chance.

**Explainability** (`reports/feature_importance.csv`, `reports/shap_summary.png`; LightGBM fit on all 36 deals - *in-sample explanation, not performance*): top mean|SHAP|: `acq_ret_252d`, `acq_rsi14`, `acq_vol_5d`, `acq_log_adv_usd_60d`, `macro_DFF`, `macro_DGS2`, `macro_T10Y2Y`.
Largest standardized logit coefficients: `target_public` (+0.64), `acquirer_is_tech` (+0.56), `acq_rsi14` (-0.46), `target_foreign` (-0.45), `acq_log_adv_usd_60d` (+0.38), `cross_border` (-0.34). Policy-rate/curve features appearing as top SHAP drivers
is a warning sign (they identify the calendar era), not an economic finding. Do not interpret any of these causally.

## Time-to-event model
Weibull accelerated-failure-time (lifelines, L2 penalizer 0.5), event = any resolution (close or termination), duration = resolution - announce (days). Covariates fixed a priori:
`has_stock_component, same_sector, cross_border, target_public, acq_vol_60d, macro_VIXCLS`. The active deal enters training as a **right-censored** record (29 days observed at the 2026-12-01 cutoff).
LOO on the 36 resolved deals: MAE of predicted median = **185 days** vs **169 days** for the Kaplan-Meier-median baseline; concordance 0.41 (<0.5); empirical coverage of the 10th-90th percentile band = 81% (nominal 80%).
**Conclusion: no skill over the unconditional distribution** (observed durations 73-788 days, median 428). The covariates are essentially inert (coefficients ~0.0-0.08 on log time). The model's value here is
the censoring-aware distributional band, not covariate-driven discrimination. The time model does not condition on the outcome (terminated deals tend to take longer; the outcome is unknown at prediction time).

## LIVE prediction: Marvell - Lumentum (announced 2026-11-02, features as of 2026-11-05)
Fit on all 36 labeled deals; this row in `model_predictions.csv` is a genuine out-of-sample forecast for an unresolved deal but is **not validated** (see above).
* P(complete): logit **0.58**, LightGBM 0.56, mean 0.57. Given the evidence above, regard this as "near the historical base rate (0.56) with no usable deal-specific signal"; any band should span roughly 0.3-0.8.
* Time to resolution (Weibull, conditional on 29 days elapsed): expected remaining ~436 days, median ~397 days, 10th-90th percentile 124-802 days. Total-time median 425 days (expected 462) from announcement. Kaplan-Meier baseline: remaining median 391 days (total 420). Contractual outside date 2027-11-01 is 364 days from announcement, extendable to 2028-08-01.
* Caveat: the live deal is a very large stock-for-stock deal with MRVL 20-day vol >1.0 annualized (outside the training range of most features), a $3.2bn regulatory fee and shareholder votes; none of these structure details beyond the listed features are modeled.

## Leakage controls
No label/resolution/ex-post field is a feature (`tests/test_features.py`); selection rules are label-free; imputation/scaling/calibration are fit in-fold; walk-forward training is purged by resolution date; target prices excluded (survivorship); hyperparameters not tuned on outcomes.
Remaining risks: hand-coded sector/domicile (coder knew outcomes); LOO/LOAO use future deals; the 3-session eval lag includes the acquirer's announcement reaction (allowed, it is observable then).

## Limitations and how it scales
* N=36 (16 minority class): AUC standard error is ~0.08-0.10 even for a perfect-process estimate; model selection on this sample would itself overfit. Nothing here supports trading decisions.
* Delisted-target prices are unavailable (Phase 2), so target-side features (offer premium, target vol, spread at eval date) and Objective-B models cannot be used without survivorship bias.
* No deal value / shares outstanding / regulatory-filing events in the data; the strongest known drivers of deal failure (antitrust overlap, HSR second request, financing, MAC) are largely absent as features.
* Scaling: add rows to `data/deal_universe.csv` (+`PARTY` entry), re-run scripts 03, 08, 09. Walk-forward becomes meaningful at roughly >=150-200 resolved deals; LightGBM should only be reconsidered then (hyperparameters then tuned by nested time-ordered CV).
  Replace macro with true ALFRED vintages via `FRED_API_KEY`; add SEC-filing-derived features (spec section 10) for regulatory complexity.
