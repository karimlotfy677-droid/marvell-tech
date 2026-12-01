# Merger-arbitrage ML research framework (Marvell-Lumentum case study)

A small-N, leakage-safe research pipeline: deal registry, market/macro data, features, outcome and time-to-event models, merger-arb economics with an explicit NO-TRADE engine, a walk-forward backtest against simple baselines, and a visual report.

**Read this first.** N = 36 labeled deals. The outcome model shows no demonstrated out-of-sample skill on the purged walk-forward test (AUC 0.64, Brier 0.256 vs base rate 0.263); the backtest is inconclusive (6 engine trades, overlapping CIs); free-tier delisted-target prices are truncated. The deliverable is a correct, reproducible framework that scales with more data, not a trading signal. The live MRVL-LITE verdict is NO-TRADE.

**Report**: `reports/site/index.html` (static, self-contained with `assets/`), markdown mirror in `docs/RESEARCH_REPORT.md`, figures in `reports/figures/`.

## Pipeline

| Phase | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_build_universe.py`, `02_resolve_ciks.py` | curated deal registry, SEC CIK resolution | `data/deal_universe.csv` |
| 1 | `03_fetch_market.py` | acquirer/benchmark prices (Yahoo), delisted targets (Alpha Vantage free tier) | `data/prices/` |
| 1 | `04_fetch_macro.py` | FRED macro with conservative availability lags | `data/macro/` |
| 1 | `05_edgar_index_demo.py` | EDGAR filing-index demo | - |
| 2/2b | `06_coverage_audit.py`, `07_build_spread_panel.py` | coverage audit, daily spread panel | `data/prices/coverage_*.csv`, `data/processed/deal_spread_daily.csv` |
| 3 | `08_build_features.py` | point-in-time features (46 candidates, 35 used) | `data/processed/deal_features.csv` |
| 4/5 | `09_train_models.py` | logistic/LightGBM outcome model, Weibull AFT time-to-event, LOO/LOAO/walk-forward, SHAP | `model_predictions.csv`, `reports/` |
| 6 | `10_opportunity_engine.py` | economics, implied probability, NO-TRADE logic, ranking | `opportunity_daily.csv`, `opportunity_rankings.csv` |
| 7 | `11_backtest.py` | walk-forward backtest vs 3 baselines | `backtest_*.csv` |
| 8 | `12_build_report.py` | figures, report site, markdown mirror | `reports/figures/`, `reports/site/`, `docs/RESEARCH_REPORT.md` |

Detailed write-ups: `docs/SPEC_v3.md`, `DATA_COVERAGE.md`, `FEATURES.md`, `MODELS.md`, `OPPORTUNITY_ENGINE.md`, `BACKTEST.md`.

## Run

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/08_build_features.py && python scripts/09_train_models.py
python scripts/10_opportunity_engine.py && python scripts/11_backtest.py
python scripts/12_build_report.py
cd reports/site && python3 -m http.server 8080 --bind 0.0.0.0   # preview
pytest -q
```
Scripts 01-07 re-download data (network; `ALPHAVANTAGE_API_KEY` / `FRED_API_KEY` in a gitignored `.env`); processed outputs are committed so 08-12 run offline.

## Expanding the universe (SEC EDGAR crawler)
The curated `data/deal_universe.csv` is a small seed set. `scripts/20_edgar_crawl.py` discovers candidate M&A deals across EDGAR (quarterly `master.idx` crawl + full-text search, 2001+), extracts parties/terms conservatively, infers outcome *signals* (Form 25/15-12B, 8-K Item 1.02) and writes `data/processed/edgar_candidate_deals.csv` in the `deal_universe` schema plus provenance, with a filing ledger and an exclusion/failure ledger. It is resumable, cache-backed and SEC fair-access compliant (declared User-Agent required, <= 4 req/s default, backoff on 403/429).

```
export SEC_USER_AGENT="MyFirm/Research jane.doe@myfirm.com"   # REQUIRED: your real contact
python scripts/20_edgar_crawl.py --start 2001-01-01 --end $(date +%F)   # re-run the same command to resume
python scripts/21_merge_candidates_into_universe.py --summary           # triage, then review + accept rows
python scripts/21_merge_candidates_into_universe.py --attest-verified   # writes a STAGING file only
```
All crawler labels are `inferred_unverified`; nothing is merged into `deal_universe.csv` automatically. See `docs/EDGAR_CRAWLER.md` for architecture, outputs, the verify-then-merge workflow and limitations.

## Data sources
SEC EDGAR (deal terms), Yahoo Finance via yfinance (acquirer, MRVL, LITE, benchmarks), Alpha Vantage free tier (delisted targets), FRED (macro, latest-revised with lag, not ALFRED vintages).

## Limitations
Small N; outcome-conditioned price truncation; assumed break price, costs and thresholds; no dividends/borrow/margin/tax; no regulatory-filing features; static per-deal model probability. See the report and `docs/` for details. Nothing here is investment advice.
