# Merger-arbitrage ML research: visual report

> **Honesty banner.** This is a small-N research *framework*, not a validated trading system.
> (1) N = 36 labeled deals (20 completed, 16 terminated/withdrawn) plus 1 active deal.
> (2) The outcome model shows **no demonstrated out-of-sample skill** on the credible purged walk-forward test (AUC 0.64, Brier 0.256 vs base-rate 0.263, i.e. no meaningful gain; log-loss is worse than base rate); the attractive leave-one-out AUC (0.86) trains on future deals and is optimistic.
> (3) The backtest is **inconclusive** (6 engine trades; all confidence intervals overlap).
> (4) Delisted-target prices come from a free-tier feed that covers only part of each deal window (median 70% of the window), and that truncation is outcome-conditioned.
> The value of this project is a correct, reproducible, leakage-safe **framework** that scales as more data is added, not a set of tradable predictions.

## Executive summary

* **Data**: 37 deals in the registry, of which 17 have usable target+acquirer prices for the spread panel (46%).
* **Outcome model**: base rate of completion is 55.6%. Walk-forward logistic AUC 0.64 on 27 deals, Brier 0.256 vs base-rate 0.263 (no meaningful gain) and log-loss worse (0.731 vs 0.720). No skill demonstrated.
* **Time to resolution**: covariates are inert; leave-one-out MAE 185 days vs 169 for the unconditional Kaplan-Meier median. Observed durations range 73-788 days (median 428).
* **Opportunity engine**: of 2,823 historical deal-dates, 651 are TRADE and 2,172 NO-TRADE (the live deal row is included in the NO-TRADE count). It refuses most opportunities by design.
* **Backtest**: engine mean net return 11.1% per trade (n=6) vs -0.7%, -0.8%, -3.9% for the baselines; 90% CI [-6.4%, 28.3%] contains zero. **Inconclusive.**
* **Marvell-Lumentum**: gross spread 18.4%, market-implied P 52.4%, model P 57.8%, expected net return -2.2%: **NO-TRADE**.

## The eight research questions

### 1. Which acquisitions are most likely to close?
The outcome model's walk-forward probabilities (the only time-honest ones; 27 of 36 deals are scorable) rank the following deals highest. Because the model has no demonstrated skill, this ranking should be read as descriptive output of the framework, not a forecast. Realized outcomes are shown for transparency.

| deal | walk-forward P(complete) | realized |
|---|---|---|
| SNPS_ANSS_2024 | 94% | completed |
| CSCO_SPLK_2023 | 92% | completed |
| XOM_PXD_2023 | 90% | completed |
| COF_DFS_2024 | 90% | completed |
| V_PLAID_2020 | 88% | terminated |

For the active deal (Marvell-Lumentum) the live logistic forecast is 57.8% (LightGBM 56.3%), essentially the 55.6% base rate; a plausible band is roughly 30-80%.
Directional structure effects in the logistic fit (standardized coefficients, in-sample, non-causal): `target_public` (+0.64), `acquirer_is_tech` (+0.56), `acq_rsi14` (-0.46), `target_foreign` (-0.45), `acq_log_adv_usd_60d` (+0.38).

### 2. Which acquisitions are most likely to fail?
Lowest walk-forward probabilities of completion:

| deal | walk-forward P(complete) | realized |
|---|---|---|
| AON_WLTW_2020 | 0% | terminated |
| LITE_OCLR_2018 | 6% | completed |
| NVDA_ARM_2020 | 16% | terminated |
| MRVL_IPHI_2020 | 17% | completed |
| AVGO_CA_2018 | 22% | completed |

Same caveat: no demonstrated skill (walk-forward AUC 0.64); 16 of 36 labeled deals did not complete. The strongest known drivers of failure (antitrust overlap, second requests, financing, MAC clauses) are not features in the data.

### 3. When will they resolve?
![03_time_to_event.png](../reports/figures/03_time_to_event.png)

The Weibull accelerated-failure-time model (censoring aware) has no skill over the unconditional distribution: LOO MAE 185 d vs 169 d for the Kaplan-Meier median, concordance 0.41; its 10-90% band covers 81% of outcomes (nominal 80%). Its value is the distributional band. For Marvell-Lumentum: median remaining 397 days (10-90%: 124-802), versus a contractual outside date of 2027-11-01 (extendable to 2028-08-01).

### 4. Which active deals are mispriced relative to risk?
There is one active deal. The market-implied completion probability (52.4%) sits 5.4 points below the model's 57.8%; that edge barely clears the engine's 5-point gate and the model has no demonstrated skill, so this is **not** evidence of mispricing. Market-implied P is also risk-neutral and biased low relative to physical probability. On historical deal-dates the engine flags TRADE on 651 dates (by deal: KR_ACI_2022 436, NIPPON_X_2023 82, MUSK_TWTR_2022 81, MSFT_ATVI_2022 32, TPR_CPRI_2023 16, INTC_TSEM_2022 4); descriptive only.

![04_opportunity_engine.png](../reports/figures/04_opportunity_engine.png)

### 5. Which offer attractive expected net returns?
Only deal-dates passing every gate (expected net return >= 1%, annualised >= 8%, downside/payoff <= 12, break loss <= 40%, model edge >= 5 points, no data flag) are TRADE. Best row per deal by attractiveness score:

| deal | date | verdict | gross spread | market-implied P | expected net |
|---|---|---|---|---|---|
| NIPPON_X_2023 | 2025-03-10 | TRADE | 56.5% | 17% | 10.6% |
| MUSK_TWTR_2022 | 2022-07-11 | TRADE | 66.0% | 13% | 8.4% |
| MSFT_ATVI_2022 | 2023-05-25 | TRADE | 23.2% | 31% | 4.2% |
| KR_ACI_2022 | 2024-10-29 | TRADE | 89.3% | 12% | 9.1% |
| TPR_CPRI_2023 | 2024-11-12 | TRADE | 194.0% | 6% | 10.1% |
| INTC_TSEM_2022 | 2023-08-15 | TRADE | 56.9% | 18% | 3.3% |
| COF_DFS_2024 | 2025-03-27 | NO-TRADE | 11.7% | 60% | 0.9% |
| CVX_HES_2023 | 2025-04-08 | NO-TRADE | 10.1% | 65% | 0.5% |
| AMGN_HZNP_2022 | 2023-05-16 | NO-TRADE | 20.9% | 42% | 0.0% |
| QCOM_NXPI_2016 | 2017-01-23 | NO-TRADE | 14.6% | 45% | -0.3% |

None of these historical rows is investable evidence: break prices, costs and thresholds are assumptions, and the later-terminated deals (KR_ACI, TPR_CPRI, INTC_TSEM) were losing TRADE entries. Marvell-Lumentum does **not** appear: expected net return -2.2%.

### 6. Which should be rejected, and why?
Marvell-Lumentum is rejected (expected net return below the 1% minimum and annualised below 8%). Across all deal-dates the most frequent NO-TRADE reasons are: annualised return below minimum (1,769), expected return below minimum (1,557), model not above market-implied (1,100), downside/payoff ratio too high (848), no point-in-time model probability (591), missing price/terms/horizon (403). Every triggered code is listed per row in `data/processed/opportunity_daily.csv`.

### 7. Does the ML strategy beat simpler merger-arb strategies out of sample?
**Not demonstrably.** The pre-specified engine has the best point estimate but its interval contains zero and all baseline means.

![05_backtest.png](../reports/figures/05_backtest.png)

| strategy | trades (compl./term.) | hit rate | mean net / trade | 90% CI of mean | max drawdown |
|---|---|---|---|---|---|
| ML engine (primary, w=0.25) | 6 (3/3) | 50% | 11.1% | -6.4% .. 28.3% | -31.4% |
| Engine, raw model (w=1.0) | 7 (4/3) | 57% | 2.9% | -17.5% .. 22.6% | -45.2% |
| (a) every deal | 15 (11/4) | 67% | -0.7% | -13.3% .. 10.9% | -45.4% |
| (b) spread >= 5% | 11 (7/4) | 64% | -0.8% | -18.1% .. 15.2% | -48.7% |
| (c) implied P >= 0.80 | 11 (10/1) | 91% | -3.9% | -16.7% .. 3.1% | -49.1% |

The three engine winners were deals every baseline also took; the engine also lost on all three terminated deals it entered, and the raw-model variant (w=1.0) erases most of the advantage. Price windows are truncated and outcome-conditioned, so baseline (a) is not an investable buy-everything strategy. See `docs/BACKTEST.md`.

### 8. What variables drive predictions and rankings?
Top mean |SHAP| (LightGBM, in-sample explanation): `acq_ret_252d`, `acq_rsi14`, `acq_vol_5d`, `acq_log_adv_usd_60d`, `macro_DFF`. Rate/curve variables (`macro_DFF`, `macro_DGS2`, `macro_T10Y2Y`) rank high, a warning that they proxy the calendar era rather than economics. In the leave-one-out ablation (logit) deal-structure features carry the most stable signal (dropping them lowers AUC from 0.86 to 0.66) while macro alone is uninformative. Engine *rankings* are driven by transparent economics: gross spread, expected horizon, assumed break price, costs, and the (shrunk, 25%-weighted) model probability. Nothing here is causal.

![02_outcome_model.png](../reports/figures/02_outcome_model.png)

## Marvell-Lumentum case study

Marvell (MRVL) agreed on 2026-11-02 to acquire Lumentum (LITE) for 4.5 MRVL shares per LITE share (fixed ratio, stock). At the 2026-11-30 close MRVL is 144.93, so the implied consideration is 652.18 against a LITE price of 550.74: a gross spread of 18.4%.

![06_mrvl_lite_case_study.png](../reports/figures/06_mrvl_lite_case_study.png)

**NO-TRADE rationale.**
1. 18.4% gross over about 450 expected remaining days is only about 15% annualised before costs.
2. The market-implied completion probability is 52.4%, so the break scenario (-17.0% net) carries large weight; net outcomes are 11.4% (success), 8.1% (delay), -17.0% (break).
3. Expected net return is -2.2% (annualised -1.7%): below the 1% and 8% minimums.
4. The model's 57.8% is essentially the historical base rate with no usable deal-specific signal. Even with raw model weight 1.0 expected net return stays negative (-1.1% per docs/OPPORTUNITY_ENGINE.md), and the verdict was NO-TRADE in all 12 cells of the break-premium x model-weight sensitivity.
5. Caveats: the break price is an assumption (LITE's pre-announcement close is above today's deal value, so it cannot serve as a break price); the deal's $3.2bn regulatory fee, shareholder votes and 2027-11-01 outside date are not modelled; the 4.5x MRVL short leg dominates risk and MRVL 20-day volatility exceeds 100% annualised; the fixed-ratio assumption should be verified against the filing.

## Methodology and data lineage

| Stage | Script | Output |
|---|---|---|
| Deal universe (curated registry, 37 deals) | `01_build_universe.py`, `02_resolve_ciks.py` | `data/deal_universe.csv` |
| Prices (Yahoo for acquirers/benchmarks, Alpha Vantage free tier for delisted targets) | `03_fetch_market.py` | `data/prices/` |
| Macro (FRED, conservative availability lags) | `04_fetch_macro.py` | `data/macro/` |
| Coverage audit, spread panel | `06_coverage_audit.py`, `07_build_spread_panel.py` | `data/prices/coverage_*.csv`, `data/processed/deal_spread_daily.csv` |
| Features (46 candidates, 35 used) | `08_build_features.py` | `data/processed/deal_features.csv` |
| Outcome + time-to-event models | `09_train_models.py` | `data/processed/model_predictions.csv`, `reports/` |
| Economics + opportunity engine | `10_opportunity_engine.py` | `opportunity_daily.csv`, `opportunity_rankings.csv` |
| Walk-forward backtest | `11_backtest.py` | `backtest_*.csv` |
| This report | `12_build_report.py` | `reports/figures/`, `reports/site/`, `docs/RESEARCH_REPORT.md` |

Leakage controls: no label or ex-post field is a feature; selection rules are label-free; imputation/scaling/calibration are fit in-fold; walk-forward training is purged by resolution date; target prices are excluded from the outcome model (survivorship); hyperparameters were fixed a priori; backtest entry is at t+1 close.

![01_data_coverage.png](../reports/figures/01_data_coverage.png)

Target-window coverage: median 70% (range 22-98%) across the 20 deals with target price rows. Macro series are latest-revised with a conservative lag, **not** true ALFRED vintages.

## Limitations

* N = 36 labeled deals; AUC standard error is about 0.08-0.10 even for a perfect estimation process.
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
* `reports/figures/01_data_coverage.png`: Data-coverage dashboard from coverage_summary.csv, price_coverage.csv, coverage_audit.csv and macro_series_master.csv.
* `reports/figures/02_outcome_model.png`: Outcome model: reliability curves, AUC/Brier table (LOO vs purged walk-forward vs base rate) and SHAP importance, from model_predictions.csv, model_metrics.json, calibration_table.csv, feature_importance.csv.
* `reports/figures/03_time_to_event.png`: Time-to-event: Kaplan-Meier of observed durations with the live-deal Weibull band, and LOO predicted vs actual resolution days (deal_universe.csv, model_predictions.csv, model_metrics.json).
* `reports/figures/04_opportunity_engine.png`: Opportunity engine: probability distributions, spread vs expected net return coloured by verdict, and the top-ranked rows (opportunity_daily.csv).
* `reports/figures/05_backtest.png`: Backtest: equity curves, mean net return per trade with 90% CI, and per-trade outcomes (backtest_equity_curves.csv, backtest_results.csv, backtest_trade_ledger.csv).
* `reports/figures/06_mrvl_lite_case_study.png`: MRVL-LITE case study: prices, implied consideration vs LITE, gross spread, model vs market-implied probability, readout and timeline (MRVL.csv, LITE.csv, opportunity_daily.csv, model_predictions.csv).
