MARVELL–LUMENTUMMERGER-ARBITRAGE RESEARCH SYSTEM
CODING AGENT EXECUTION SPECIFICATION
Build and execute the complete SEC-to-data-to-features-to-LightGBM research pipeline
| Control | Mandatory instruction |
| Universe | All discoverable SEC EDGAR filings relevant to U.S. public-company M&A from 2001-01-01 onward, resolved into unique transactions. |
| Case study | Marvell Technology (MRVL) acquisition of Lumentum (LITE); predictions strictly point-in-time. |
| Implementation | Python; CSV-first canonical data layer; local reproducible execution. DuckDB/SQLite may accelerate joins. |
| Data | Free/public sources only; no paid terminals, paid APIs or proprietary deal databases. |
| Primary ML | LightGBM. Logistic regression is the required baseline. |
| Execution | Write code, run it, inspect failures, repair, rerun and report actual completion. Empty folders/unexecuted scripts are not completion. |

Version 3.0 | 1 December 2026
This is an implementation contract. Missing data must be classified; never fabricate, silently drop, or silently impute source facts.
# 0. Agent mandate and non-negotiable rules
Inspect the existing repository, code, schemas, CSVs, logs and previous extraction results before modifying anything. Preserve valid work and back up before destructive changes.
Create docs/implementation_inventory.md listing current assets, defects, coverage, gaps and next actions.
Implement an end-to-end pipeline, not merely a plan, pseudocode, notebook mock-up or paper narrative.
SEC EDGAR is the factual authority for filings/contract terms; FRED/ALFRED is the preferred macro source; use free market data only after coverage audit.
Do not assume one SEC API contains all M&A deals or all historical filings. Use EDGAR indexes/archives for broad discovery, then retrieve and parse actual filings and exhibits.
Candidate discovery is broad; not every 8-K, 14A, S-4 or 13D is an acquisition. Classification requires evidence.
Do not use third-party deal summaries as the factual source for contract terms. Extract from merger agreements, proxies, registration statements, tender documents and amendments.
No look-ahead: each feature must have available_at <= snapshot_cutoff. Store event date, filing acceptance time, publication time and ingestion time separately.
Never replace missing with zero. Distinguish true zero, not applicable, not disclosed, not found, source unavailable, extraction failure and not-yet-public.
Never silently drop failed deals, delisted securities, unresolved CIKs, ticker changes or price gaps. Maintain exclusion and failure ledgers.
Every raw source, normalized row, feature, prediction and chart must be traceable to source IDs, transformation version, run_id and code version.
Use deterministic seeds, pinned dependencies, config files, structured logs, caching, bounded retries and resumable checkpoints.
Do not report model metrics until labels, chronological splits, leakage tests and sample counts pass.
# 1. Research objective and scope
## 1.1 Main objective
Build a historical U.S. public-company M&A universe from SEC EDGAR filings from 2001-01-01 through configured data cutoff.
Include completed, terminated/withdrawn and pending deals. Pending deals are right-censored, not failed.
Train LightGBM models on historical transactions and apply them to Marvell–Lumentum using only information public at each date.
Create a daily observation per active deal per trading date combining contract terms, events, fundamentals, stock data, spreads and macro factors.
Estimate completion probability, near-term completion/termination hazard, time-to-event, strategy-specific net arbitrage return and downside risk.
Distinguish deal success from trade profitability: a deal may close while a spread trade loses money, or fail and generate a large loss.
## 1.2 Population and inclusion rules
Geography: U.S. public-company M&A; at least one party must be an SEC reporting issuer or have relevant U.S. public securities/filings. Record foreign-incorporated issuers separately.
Include mergers, tender/exchange offers, acquisitions of control, acquisitions of substantially all assets, going-private transactions and business combinations.
Include cash, stock, mixed, fixed/floating exchange ratio, negotiated and hostile transactions.
Maintain broad completion/survival universe and separate tradable stock-for-stock/mixed backtest subset.
Exclude ordinary commercial contracts, internal reorganizations without meaningful control transfer, and unannounced rumors that never become formal transactions. Keep exclusion ledger.
Do not use current index constituents to define historical universe. Do not silently exclude private counterparties or delisted issuers when transaction otherwise eligible.
| Task | Unit | Target / treatment |
| Completion | Deal-level | Completed vs terminated/withdrawn; resolved deals only for binary label. |
| Hazard | Deal-date snapshot | Event within predeclared 5/20/60 trading-day horizons; at-risk rows only. |
| Time-to-event | Deal/daily snapshot | Days to completion or termination; pending deals censored. |
| Net return | Deal-entry + strategy | Realized net return to completion, failure or explicit exit. |
| Downside | Deal-date/trade | Loss probability, lower return quantile, max adverse excursion or failure loss. |
| Case study | MRVL-LITE as-of date | Probability, hazard, spread, expected return and risk; no future information. |

# 2. Repository layout, CSV schemas and orchestration
## 2.1 Initial actions
Inventory repository and preserve useful files. Identify invalid CIK mappings, duplicate deals, incomplete source records and extraction defects.
Create config/project.yaml, sources.yaml, universe.yaml, macro_series.yaml, feature_definitions.yaml, model.yaml and validation.yaml. Do not hard-code dates, tickers, API settings or thresholds.
Create one orchestrator for full runs; allow stages independently with resume/checkpoint support.
Log run_id, stage, timestamp, entity/deal key, source, request status, retry count, row count, warning and error category.
Create stage manifests: path, row count, date range, checksum, schema version, source and generation time.
| Folder | Contents |
| data/raw/sec/ | Unmodified filing docs/exhibits, submission metadata, index files, companyfacts. |
| data/raw/market/ | Original OHLCV downloads and corporate-action files by provider/security. |
| data/raw/macro/ | FRED/ALFRED observations, metadata, vintages and release information. |
| data/raw/reference/ | CIK/ticker/security mappings, calendars, classifications and provider metadata. |
| data/interim/ | Parsed text, candidate filings, extraction queues and intermediate panels. |
| data/processed/ | Canonical deals, parties, filings, terms, events, prices, fundamentals and macro tables. |
| data/features/ | Daily deal panel, feature dictionary, lineage and model matrices. |
| data/labels/ | Outcomes, censoring, hazard labels and trade outcomes. |
| models/ | LightGBM artifacts, calibration objects, feature lists and model cards. |
| predictions/ | Historical out-of-fold and MRVL-LITE as-of predictions. |
| reports/figures/ | PNG and SVG/PDF charts plus underlying chart CSVs. |
| reports/tables/ | Paper-ready CSV/LaTeX/Markdown tables. |
| reports/diagnostics/ | Coverage, missingness, leakage, extraction QA, evaluation and backtest diagnostics. |
| logs/ | Run logs, API logs, failures and manifests. |
| src/ | Ingestion, parsing, entity resolution, feature engineering, ML, backtest and visualization modules. |
| tests/ | Unit, integration, regression, data-quality and leakage tests. |

## 2.2 CSV conventions
UTF-8, comma-delimited, header row, ISO-8601 dates/timestamps and decimal numeric values.
Stable keys: deal_id, party_id, filing_id/accession_number, security_id, observation_date, feature_snapshot_id and prediction_id.
One row per defined entity/date or entity/event. Never put multiple dates, tickers, filings or feature values in one cell.
Unavailable values are blank plus explicit status/reason; never encode missing as 0, N/A or -999.
Raw files immutable; processed CSVs regenerable. Large tables may be partitioned by year/provider with documented reconstruction rules.
Maintain feature_dictionary.csv and feature_lineage.csv with formula, unit, source, availability, lookback, missing policy and version.
# 3. SEC EDGAR discovery: all relevant M&A filings from 2001
## 3.1 Source hierarchy
Use SEC full/quarterly/daily filing indexes and EDGAR archives as broad historical discovery mechanism from 2001 onward.
Use data.sec.gov submissions API for issuer filing histories and identity metadata. Follow older-file references where current JSON does not contain full history.
Use companyfacts API/bulk archive for structured XBRL facts, not narrative merger agreements.
Download actual primary filing document and relevant exhibits. Index metadata identifies a filing; it does not establish deal terms.
Use broad full-text and filing-form candidate discovery. Do not restrict universe to current company lists or S&P constituents.
Cache downloads, preserve accession numbers/hashes, throttle requests, use descriptive User-Agent and exponential backoff.
## 3.2 Candidate filing forms
| Form family | Use / extraction target |
| 8-K | Announcement, material agreement, amendment, closing or termination; inspect Items 1.01, 2.01, 5.02, 8.01 and exhibits. |
| S-4 / F-4 | Stock consideration registration; deal description, pro forma financials, risks, approvals and attached agreement. |
| PREM14A / DEFM14A / PRE 14A / DEF 14A | Proxy; background, fairness opinion, board recommendation, vote, conditions and agreement. |
| SC 14D-9 | Target recommendation in tender/exchange offer; terms, conditions, amendments and fairness. |
| SC TO-T / SC TO-I / SC TO-C | Tender/issuer tender/communications; price, commencement, expiration, conditions and amendments. |
| 425 | Business-combination communications linked to transaction. |
| 13E-3 | Going-private transaction, financing, parties and fairness materials. |
| 13D / 13G amendments | Ownership/control context only if linked to a specific transaction. |
| 10-K / 10-Q / 20-F / 6-K / 8-K | Fundamentals, material subsequent events and XBRL facts. |
| Other forms/exhibits | Search beyond fixed list; amendments, opinions, consents and transaction documents may appear elsewhere. |

## 3.3 Exact discovery workflow
Build year-by-year index inventory from 2001-01-01 to cutoff; record each quarter/day index processed.
Enumerate filings for all registrants. Store CIK, form, filing date, acceptance timestamp, report date, accession, primary document and exhibit list.
Nominate candidates using forms and terms: merger, acquisition, acquire, business combination, tender offer, exchange offer, merger agreement, agreement and plan of merger, purchase agreement, going private, consideration and termination fee.
Download candidate filing packages and parse text. Keyword match nominates; it does not classify.
Classify included/excluded/needs_review with evidence, confidence, rationale and reviewer flag.
Link related filings into unique deal records using parties, announcement date, agreement references and transaction description.
Search later filings for amendments, shareholder votes, regulatory developments, closing and termination. Track to resolution or censoring.
Produce annual coverage reports: filings by form/year, candidate counts, unique deals, included/excluded, missing index periods and parse failures.
## 3.4 CIK and security identity resolution
CIK is a 10-digit zero-padded string; never infer CIK from ticker or company name alone.
Maintain separate party_id, issuer_id and security_id. Issuers may change ticker, legal name, domicile, parent/subsidiary or listing.
Build effective-dated mappings from SEC submissions metadata, filing headers, former names, exchange/ticker metadata and transaction documents.
Store valid_from, valid_to, source_date, confidence, mapping_method and evidence accession/document.
Validate high-impact mappings with at least two attributes: legal name, filing header, business description, historical ticker/date or agreement.
Detect ticker reuse, CIK collisions, subsidiaries, parents and successor registrants. Flag conflicts for review.
Add regression tests for previously observed incorrect CIK/ticker pairs. Validate historical identity at event date, not just current identity.
# 4. Filing parsing and contractual intelligence
## 4.1 Documents
Merger agreement and every amendment, waiver, consent and side letter.
Registration statements and preliminary/definitive proxy statements.
Tender/exchange offer documents, target recommendation and amendments/extensions.
Announcement, material agreement, completion and termination 8-Ks.
Filed fairness opinions/banker presentations where available.
Financial statements and pro forma financial statements.
Public regulatory decisions/agency documents where available, with separate provenance.
## 4.2 Extraction rules
Preserve original HTML/TXT/PDF/XBRL artifacts. Extract text while retaining document boundaries, exhibit labels, section headings, page/paragraph locators and tables.
Identify actual merger agreement before extracting contractual terms. Do not substitute press-release summaries for agreement clauses.
Use deterministic parsing for dates, currency, ratios, fees, percentages and defined terms. NLP/LLM extraction may propose values but must output structured candidates and evidence.
Every extracted fact includes filing_id, accession_number, document_name, exhibit_id, section_heading, page_or_paragraph, evidence_snippet, extraction_method, confidence, review_status, filed_at and effective date.
Store raw source wording separately from normalized values. Cross-check repeated values and conflicts across versions.
Low-confidence, contradictory or economically material terms enter review queue; model confidence is not evidence.
| Feature family | Required fields |
| Identity/structure | Deal form; merger type; one/two-step; tender/exchange offer; asset/stock purchase; public/private parties; domicile; hostile/friendly. |
| Consideration | Cash/share; stock ratio; fixed/floating ratio; collar/floor/cap; cash-stock mix; election/proration; CVR; earn-out; escrow; assumed debt. |
| Valuation | Equity/enterprise value; implied target value; unaffected price/date; premium; diluted shares; valuation source/basis. |
| Conditions | Target/acquirer vote; regulatory approvals; HSR; CFIUS; foreign approvals; listing; financing; minimum tender; injunction; MAE. |
| Termination | Outside date/extensions; termination rights; specific performance; target/reverse fees; fee triggers; ticking fee; matching/go-shop/no-shop; fiduciary out. |
| Financing | Committed financing; debt/equity commitments; financing sources; bridge loans; financing condition; leverage. |
| Process dates | Announcement, signing, filing, vote, tender commencement/expiry, expected/revised close, actual close/termination. |
| Regulatory | Agencies/jurisdictions; overlap; remedies/divestitures; second request; review milestones; challenge/clearance/litigation. |

## 4.3 Event-sourced term history
Never overwrite a deal term with latest value. Store every observed version in deal_terms_history.csv.
Each version includes deal_id, term_name, old/new value, unit, currency, valid_from/to, filed_at, available_at, source filing, clause evidence and confidence.
Create deal_events.csv with one row per material event: announcement, agreement, proxy, registration effective, vote, HSR expiry, second request, lawsuit, extension, amendment, clearance, termination and close.
Keep event_at separate from disclosed_at/available_at. A past event disclosed later is usable only after disclosure timestamp.
Reconstruct contract/event state known at each snapshot; never expose later outside-date amendments, fees or ratios to earlier rows.
# 5. Company fundamentals from SEC XBRL
Collect annual and quarterly fundamentals for acquirer and target from 10-K, 10-Q, 20-F, 40-F and relevant 8-Ks.
Use SEC companyfacts API/bulk archive for structured facts; verify important fields against source filing contexts/statements.
Capture taxonomy, tag, unit, value, start/end, instant/duration, fiscal period, form, accession, filed date, frame and dimensions.
Build concept mapping with preferred tags, fallbacks, taxonomy and calculation rules; no assumption one tag is consistent across issuers/years.
Preserve reported and normalized values separately, including currency, scale, unit and sign convention.
Expose fact only after filing acceptance/publication time. Fiscal quarter end is not publication date.
Construct TTM from latest four eligible quarters with fiscal-period consistency and amendment handling.
| Group | Raw/derived features |
| Scale | Revenue, assets, liabilities, cash, debt, market cap, enterprise value, employees where disclosed. |
| Growth | Revenue YoY/QoQ, asset/debt/cash growth, EPS growth, TTM growth and acceleration. |
| Profitability | Gross/operating/net income and margins; EBITDA only if consistently derivable; ROA, ROE, ROIC with formula. |
| Cash generation | Operating cash flow, capex, free cash flow, FCF margin, cash conversion, FCF volatility. |
| Leverage/liquidity | Debt/equity, net debt/EBITDA, current/quick ratio, cash/assets, interest coverage, short-term debt share. |
| Valuation | P/E, EV/sales, EV/EBITDA, price/book; flag invalid/negative denominators. |
| Innovation/intensity | R&D, R&D/revenue, capex/revenue, intangibles, goodwill, acquisition costs where disclosed. |
| Reporting quality | Filing delay, late filing, amendment/restatement, auditor change and validated going-concern text feature. |

| File | Grain/key |
| company_fundamentals_raw.csv | Issuer + XBRL fact/context + accession. |
| company_fundamentals_quarterly.csv | Issuer + fiscal quarter; normalized values and filing_available_at. |
| company_fundamentals_ttm.csv | Issuer + as_of_date; TTM metrics from facts public by date. |
| company_fundamentals_annual.csv | Issuer + fiscal year; normalized annual values. |
| company_fundamentals_features.csv | Issuer + trading date; latest point-in-time values and derived ratios. |

# 6. Daily equity, ETF, index and security data
## 6.1 Securities to collect
Every public target/acquirer in historical M&A universe, including delisted securities and ticker changes wherever free sources permit.
Both legs of every stock-for-stock/mixed deal. For MRVL and LITE, collect all available pre-announcement and post-announcement daily history.
Broad benchmarks: SPY/S&P 500 proxy, QQQ/Nasdaq-100 proxy, IWM/Russell 2000 proxy and VIX. Label ETF proxies distinctly from official indexes.
Industry/sector ETF/index benchmarks based on historical issuer industry; include semiconductor/technology benchmarks and documented MRVL/LITE peer basket.
FX/commodity series where relevant: broad USD, oil, copper and industry-input proxies.
| Field | Definition |
| date | Exchange trading date using documented calendar. |
| open/high/low/close | Unadjusted daily OHLC in trading currency. |
| adjusted_close | Provider-adjusted close; retain provider definition. |
| volume | Daily share volume; missing differs from zero. |
| dividends/splits | Corporate action amount/ratio, ex-date, pay date and source. |
| security_id | Stable internal identifier; ticker is not permanent key. |
| ticker/provider_symbol | Historical/current symbols with effective dates. |
| currency/exchange | Trading currency and listing venue. |
| source/retrieved_at | Provider, endpoint/file, retrieval time and raw file reference. |

## 6.2 Provider controls
Test free providers (e.g. Yahoo Finance/yfinance or another free source) before selection. Audit historical depth, delisted coverage, corporate actions, symbol changes, rate limits and data-use terms.
Run coverage audit on at least 100 securities across years, exchanges, large/small caps, completed/failed deals and delisted cases.
Do not call free provider data exchange-certified/institutional-grade. Record limitations.
If free delisted history is incomplete, quantify affected deals, flag survivorship bias, and run complete-case and broader sensitivity samples.
Cache raw data; incremental updates fetch only dates beyond last successful observation. Make downloads resumable.
Never forward-fill missing daily equity prices or interpolate OHLCV. Classify holiday, suspension, delisting, provider gap or unknown.
Use effective-dated ticker/security mapping and validate historical symbols against issuer identity.
| Feature group | Required calculations |
| Returns | Simple/log returns over 1/2/5/10/20/60/120/252 sessions; cumulative since announcement; overnight/intraday. |
| Volatility | Rolling std dev 5/10/20/60/120; annualized/downside volatility; realized variance; OHLC estimators only if quality permits. |
| Momentum/reversal | Price vs 20/50/100/200-day averages; slopes; RSI; 5/20/60/120/252-day momentum; short reversal. |
| Liquidity | Volume, dollar volume, rolling ADV, turnover if shares outstanding available, Amihud illiquidity, zero-return days. |
| Market sensitivity | Rolling beta/correlation/residual volatility vs broad and sector benchmarks using trailing data. |
| Risk/drawdown | Rolling max drawdown; distance from 52-week high/low; gap frequency; downside semivariance; jump days. |
| Relative performance | Target/acquirer return minus market/sector; relative strength; acquirer/target performance ratio. |
| Event-time | Trading days since announcement; days to expected close/outside date; days since latest material filing. |
| Quality flags | Missing/stale price, split warning, suspension/delisting, outlier and provider disagreement. |

| File | Grain/key |
| security_master.csv | security_id; issuer, exchange, currency, security type. |
| security_ticker_history.csv | security_id + ticker validity interval. |
| daily_prices_raw.csv | security_id + date + provider; original OHLCV. |
| corporate_actions.csv | security_id + action_id; splits/dividends. |
| daily_prices_clean.csv | security_id + date; selected prices and quality flags. |
| daily_stock_features.csv | security_id + date; trailing stock features. |
| market_benchmarks.csv | benchmark_id + date; benchmark prices/returns. |
| peer_membership_history.csv | issuer + peer + valid interval and rationale. |

# 7. Macroeconomic and financial-condition data
Use FRED API and ALFRED vintage functionality for U.S. macro/financial series. API keys must be environment variables, never hard-coded.
Store series metadata, units, frequency, seasonal adjustment, source, release name, observation date, release/publication date and vintage date.
Keep latest-revised history for descriptive charts separate from vintage-aware values for historical model inputs.
Do not treat reference month/quarter as public release date. Join only after release time or conservative next-trading-day availability.
Where exact release timestamps unavailable, use conservative next-trading-day availability and document.
Retain initial releases and revisions where accessible. Historical model snapshots use only values known at cutoff.
Document coverage; not all series begin in 2001.
| Family | Variables / examples |
| Policy rates | Effective Federal Funds, target bounds if available, SOFR, discount rate, prime rate. |
| Treasury curve | 1M/3M/6M/1Y/2Y/5Y/10Y/20Y/30Y yields; 10Y-2Y, 10Y-3M, 5Y-2Y slopes; curvature. |
| Inflation | Headline/core CPI, headline/core PCE, PPI, breakevens/expectations where available. |
| Growth | Real GDP, GDP growth, industrial production, capacity utilization, retail sales, durable goods, housing starts. |
| Labor | Unemployment, initial/continuing claims, payrolls, participation, wage growth. |
| Credit/stress | IG/HY spreads where free, St Louis Fed Financial Stress Index, NFCI, lending standards. |
| Risk appetite | VIX, market drawdowns, credit spread changes, volatility regimes. |
| Liquidity | M2, Fed balance sheet, reserves, Treasury cash balance and financial-condition proxies. |
| FX/commodities | Broad trade-weighted USD, EUR/USD if relevant, WTI/Brent, natural gas, copper. |
| Regimes | NBER recession indicator for descriptive use; live signals only from contemporaneously known values. |

Create level, daily/weekly/monthly change, 1/3/6/12-month change, YoY change, trailing z-score and rolling volatility.
Create yield-curve slope/curvature from yields available on that date.
Create macro regime flags using trailing data and thresholds/models fitted only on training data.
Forward-fill only latest already-released macro observation; include age_since_release and stale_value flags.
Never forward-fill before publication or use revised GDP/CPI as historical live features when vintage data exists.
| File | Grain/key |
| macro_series_master.csv | series_id; description, unit, frequency, release and coverage. |
| macro_observations_vintage.csv | series_id + observation_date + vintage_date; value known in vintage. |
| macro_release_calendar.csv | series/release event; reference period, release timestamp and availability. |
| macro_features_daily.csv | trading date; latest known values, changes, z-scores, curve features and release ages. |
| macro_latest_revised.csv | series + observation date; descriptive-only latest revised data. |

# 8. Unified daily deal panel
Create one row per eligible deal_id × trading_date from first public announcement/eligible information date until completion, termination or cutoff.
Define cutoff timestamp and next-trading-session convention. After-close announcement cannot be traded at same close.
Join contract terms as-of date; disclosed event history; target/acquirer fundamentals; daily market features; benchmark/peer features; macro features.
Include deal_id, snapshot_date, snapshot_cutoff_timestamp, deal_status_asof, days_since_announcement, trading_days_since_announcement, source_max_public_timestamp and feature_snapshot_id.
Build separate broad completion/survival panel and tradable stock/mixed-consideration panel.
Do not include post-close/termination active rows. Store post-event price paths separately for trade outcomes.
Keep provenance IDs out of model predictors but retain them in lineage tables.
| Feature family | Examples |
| Static deal terms | Consideration, ratio, cash component, premium, value, deal form, fees, outside date, financing condition. |
| Time-varying contract | Current ratio/price/fees, amendments, extensions, expected close, days remaining. |
| Regulatory/process | Agency/jurisdiction count, HSR/CFIUS status, second request, litigation, remedies, vote, milestones, days since event. |
| Target market | Returns, volatility, volume, liquidity, drawdown, market/sector residual returns. |
| Acquirer market | Returns, volatility, volume, liquidity, valuation and sector residual returns. |
| Spread/trade | Gross/annualized spread, implied consideration, hedge ratio, hedge P&L, borrow fee if observed. |
| Fundamentals | Latest public growth, profitability, leverage, liquidity, cash, debt, valuation and reporting features. |
| Macro | Rates, curve, inflation, growth, labor, credit, volatility, liquidity, FX and regime indicators. |
| Text/contract | Validated clause flags and contract/regulatory/financing risk language. |
| Interactions | Deal value × volatility; stock consideration × acquirer volatility; spread × time to outside date; regulatory exposure × industry overlap. |

Primary model input: deal_daily_panel.csv. Key: deal_id + snapshot_date + model_cutoff_id. One feature per column. Include feature_dictionary.csv and feature_lineage.csv.
# 9. Spread calculations, trade mechanics and labels
Cash: gross spread/share = cash consideration/share − target price. Percentage spread relative to target price; annualize using explicit expected close horizon.
Fixed-ratio stock: implied consideration/share = exchange ratio × acquirer price + cash component; gross spread = implied consideration − target price.
Mixed: implied consideration = cash component + exchange ratio × acquirer price. Model election/proration where present.
Floating ratio, collar, CVR or complex consideration needs contract-specific valuation; otherwise keep in completion universe but exclude from primary trade backtest.
For MRVL-LITE verify ratio and amendments against filed agreement; do not hard-code a permanent ratio.
Calculate spread at first executable session after disclosure, not pre-announcement close.
Annualized spread = (1 + gross_spread_pct)^(365/calendar_days_to_expected_close) − 1 where valid; also report simple annualization.
## 9.1 Hedge and P&L rules
Baseline fixed-ratio hedge per target share: long one target share and short exchange_ratio acquirer shares.
Calculate P&L from actual target/acquirer price paths with split/dividend/corporate-action treatment on both legs.
Include short-leg dividend liability, borrow fee, financing interest, commissions/slippage where data exists. Label estimated vs observed costs.
Do not invent historical borrow availability. If no free borrow data, use transparent cost scenarios and mark assumptions.
At close, settle consideration and close hedge per contract. At failure, use post-break target price and close acquirer short.
Report unhedged target-only, fixed-ratio hedge and beta-adjusted hedge separately. Never combine strategies in headline results.
| File | Required content |
| deal_spread_daily.csv | Deal/date, prices, cash, ratio, implied consideration, gross spread, spread %, annualized spread, hedge ratio. |
| deal_outcomes.csv | Outcome, announcement, close/termination/censor date, source filing, reason, verified flag. |
| daily_hazard_labels.csv | Deal/date, event type, 5/20/60-day labels, days-to-event, at-risk and censor flags. |
| trade_outcomes.csv | Deal/entry/strategy, prices, exit/reason, gross/net return, costs, max drawdown, adverse excursion, holding days. |

Pending deals are censored, not failures. Binary labels use resolved deals only.
Features remain as-of snapshot date even when later outcome is attached for training.
Exclude closing/termination language, final fee payments, final outside-date extension and post-event prices from pre-event features.
Fit imputation, encoding, feature selection, calibration and threshold selection on training folds only.
# 10. LightGBM modelling specification
| Model | Task |
| LGBM-COMP | Binary completion probability on resolved deals. |
| LGBM-HAZARD | Deal-date probability of completion/termination within fixed future horizons. |
| LGBM-TIME | Remaining time or discrete-time event hazard; compare survival baseline. |
| LGBM-RETURN | Expected net return for defined strategy and exit rule. |
| LGBM-DOWNSIDE | Quantile regression or probability of loss beyond thresholds. |
| LGBM-VOL | Expected realized volatility over defined forward horizon. |

## 10.1 Training rules
LightGBM is primary learner. Logistic regression is required interpretable baseline; RF/XGBoost optional.
Do not include deal_id, CIK, ticker, accession number or identifiers as predictors.
Keep numeric variables numeric; encode categorical variables consistently and preserve unknown categories.
Use class weights based on training-fold distribution only. Do not tune on test outcomes.
Consider deal-level weights so long-duration deals with many daily rows do not dominate; report weighted and unweighted evaluations.
Use early stopping on chronological validation. Save trials, seeds, hyperparameters, data manifest and feature list.
Calibrate with Platt or isotonic methods fitted only on validation predictions.
Save model, ordered feature list, label definition, training cutoff, hyperparameters, calibration, package versions and model card.
| Ablation | Feature set |
| M0 | Deal structure and static contractual terms. |
| M1 | M0 + regulatory/process/event history. |
| M2 | M1 + target/acquirer point-in-time fundamentals. |
| M3 | M2 + daily target/acquirer market, volatility, liquidity and momentum. |
| M4 | M3 + spread, hedge and market-relative features. |
| M5 | M4 + macroeconomic and financial-condition variables. |
| M6 | M5 + validated contract/text features. |
| M7 | M6 + pre-specified interactions. |
| M8 | Full model with feature selection/regularization fitted only in training folds. |

## 10.2 Validation and metrics
Use chronological train/validation/test splits; freeze boundaries after coverage audit. Final test remains untouched.
Use grouped-by-deal validation for daily panels: all snapshots of a deal stay in one fold for unseen-deal generalization.
Add rolling-origin announcement-cohort backtests. Never randomly split daily deal rows.
Purge overlapping labels and apply embargo where outcome windows overlap validation/test.
Completion: ROC-AUC, PR-AUC, Brier, log loss, calibration slope/intercept, reliability and confusion matrix.
Hazard/time: time-dependent AUC, integrated Brier, concordance where appropriate, horizon calibration and competing-risk cumulative incidence where feasible.
Return: MAE, RMSE, rank correlation, directional accuracy, R² and simple strategy baselines.
Downside: pinball loss, quantile coverage, expected-shortfall calibration and loss-threshold precision/recall.
Backtest: annualized return, volatility, Sharpe, Sortino, max drawdown, hit rate, average win/loss, turnover, holding period, capital use and tail loss.
Use deal-level bootstrap confidence intervals, not row-level bootstrap.
Compare against unconditional completion rate, logistic model, spread-only heuristic and market-implied spread signal.
## 10.3 Explainability
Generate SHAP global importance, beeswarm, dependence and per-deal waterfall plots.
Use held-out permutation importance as robustness check; split gain alone is insufficient.
Group contributions by contract, regulatory, fundamentals, stock, spread, macro and text feature families.
Explain MRVL-LITE predictions at selected dates using only that date’s available features. SHAP is association, not causation.
# 11. Visualization and research reporting
SEC coverage dashboard: filings/deals by year/form, included/excluded, missing quarters, parse and retrieval success.
Entity dashboard: unresolved CIKs, ticker conflicts, historical ticker changes, duplicate parties and mapping confidence.
Market dashboard: security coverage by year, missing days, delisted coverage, corporate actions and provider gaps.
Macro dashboard: series availability, release lag, vintage coverage, missingness and revision magnitude.
Feature QA dashboard: distributions, outliers, missingness by year/deal type and availability checks.
Descriptive figures: annual M&A counts, outcomes, deal value, consideration mix, time-to-close, survival curves, spread distributions and spread paths.
Model figures: ROC/PR, calibration, confusion matrices, ablation comparisons, SHAP and subgroup performance.
Backtest figures: cumulative equity, drawdown, return distribution, tail losses, cost sensitivity and results by deal type/year.
Case study figures: MRVL/LITE prices, implied consideration, spread, hedge P&L, event timeline, model probability/hazard and SHAP.
Every plot must have title, axis labels, units, legend, source note and underlying CSV. Save high-res PNG and vector SVG/PDF.
Never create charts from fabricated data. Incomplete stage: diagnostic label or omit.
# 12. Data quality, integrity and leakage tests
## 12.1 SEC/deal tests
Every included deal has primary SEC evidence and documented announcement date; every resolved outcome has source evidence/date.
Party/CIK/security mappings valid on historical dates; accession numbers unique.
Amendments link to original deal; duplicate filings/documents detected.
Contract values include unit/currency/evidence; implausible values flagged.
Every candidate has include/exclude/review status and reason.
## 12.2 Market/macro tests
OHLC constraints checked; volume non-negative; duplicates/impossible jumps flagged.
Corporate-action discontinuities, ticker changes, stale prices and provider gaps detected.
Returns reconcile to cleaned adjusted-price series.
Macro release dates cannot precede publication; vintage values match requested as-of vintage.
Assert feature_available_at <= snapshot_cutoff_timestamp for every feature.
No forward-fill of equity prices; macro forward-fill only after release with age/staleness flag.
## 12.3 Model tests
Assert deal grouping and chronology for all folds.
Assert no post-cutoff outcome/future feature enters model inputs.
Fit preprocessing/calibration/selection only on permitted folds.
Shuffled-label tests should destroy predictive power; deliberate future-feature injection must trigger leakage checks.
Save training data manifest and exact feature list. Predictions reproduce from same manifest/artifact.
# 13. Canonical data files and primary keys
| File | Grain/key | Core content |
| deals.csv | deal_id | Canonical transaction, dates, status, structure and value. |
| deal_parties.csv | deal_id + party_id | Party role, CIK, legal name, domicile and identifiers. |
| filings.csv | filing_id/accession | Form, filer, dates, URL, primary doc and exhibit inventory. |
| deal_filing_links.csv | deal_id + filing_id | Filing role and linkage confidence. |
| deal_terms_history.csv | deal_id + term + version | Contract term versions with evidence and effective/available dates. |
| deal_events.csv | event_id | Event type/date/public availability/source/confidence. |
| deal_outcomes.csv | deal_id | Resolved outcome or censoring evidence. |
| security_master.csv | security_id | Issuer-security relationship, exchange, currency and type. |
| security_ticker_history.csv | security_id + interval | Historical ticker/provider mapping. |
| daily_prices_raw.csv | security_id + date + provider | Original OHLCV. |
| daily_prices_clean.csv | security_id + date | Clean prices and quality flags. |
| daily_stock_features.csv | security_id + date | Trailing returns, volatility, liquidity, momentum and relative features. |
| company_fundamentals_raw.csv | issuer + fact + accession | XBRL facts and contexts. |
| company_fundamentals_features.csv | issuer + date | Point-in-time fundamentals and ratios. |
| macro_observations_vintage.csv | series + observation + vintage | Vintage-aware macro observations. |
| macro_features_daily.csv | date | Latest known macro values and transformations. |
| deal_spread_daily.csv | deal_id + date | Consideration, implied value, spread and hedge. |
| deal_daily_panel.csv | deal_id + snapshot_date | Unified daily model features. |
| feature_dictionary.csv | feature_name | Definition, formula, unit, source, availability and missing policy. |
| feature_lineage.csv | snapshot + feature | Source records and transformations. |
| model_predictions.csv | prediction_id | Model/deal/date/probabilities/returns/risks/version. |
| trade_outcomes.csv | deal + entry + strategy | Realized trade returns and costs. |

Dates YYYY-MM-DD; timestamps ISO-8601 with timezone. Keep original timezone if supplied.
Currency in separate ISO 4217 field; never embed symbols in numeric columns.
Percentages stored as decimal fractions (0.05 = 5%); units documented.
Ratios numeric with explicit numerator/denominator definition. Booleans true/false; unknown blank plus status.
Controlled categorical vocabularies in config; preserve raw source wording.
Every source-backed record carries source name, URL, accession/series/provider ID, retrieved_at and evidence locator.
# 14. Free sources and operating constraints
| Data | Preferred free source | Rules |
| SEC discovery | EDGAR indexes, daily/quarterly/full indexes and archives | Broad historical discovery 2001 onward; issuer API alone is insufficient. |
| SEC submissions | data.sec.gov submissions API | CIK padded to 10 digits; follow historical file references. |
| SEC XBRL | data.sec.gov companyfacts/bulk archive | Structured facts only; preserve context and filed dates. |
| Macroeconomics | FRED/ALFRED API | Metadata, observations, releases and vintages. |
| Daily equities | Free provider such as Yahoo Finance/yfinance after audit | No paid API; quantify delisted/survivorship limitations and terms. |
| Benchmarks | Free ETF/index series and selected FRED financial series | Distinguish ETF proxies from official index values. |
| Industry/peers | SEC SIC/industry metadata, issuer disclosures and public ETF data | Effective-dated membership; do not apply today’s peers to all years. |

SEC fair-access guidance states a maximum 10 requests/second. Configure lower throttle, descriptive User-Agent, caching and backoff.
FRED/ALFRED real-time periods and vintage dates are mandatory for point-in-time macro reconstruction where series are revised.
API keys are environment variables/local ignored secrets only. Never commit or log credentials.
Cache request URL, response status/headers, retrieval time and content hash. Retry transient errors; permanent failures enter review queue.
Free access does not imply unrestricted redistribution. Record provider terms and limitations.
# 15. Execution phases and completion gates
| Phase | Implementation + execution | Gate |
| 0 Repository audit | Inventory current code/data; config and run manifest. | Preserve assets; gaps documented. |
| 1 SEC discovery | Indexes 2001-present, forms/text search, filing metadata. | Yearly index coverage report; candidate ledger. |
| 2 Deal/entity resolution | Classify candidates, link deals/parties, CIK/security map. | Mapping regression tests; review queue. |
| 3 Filing extraction | Download packages; parse agreements/proxies/tender materials. | Evidence-backed terms, amendments and events. |
| 4 Fundamentals | XBRL facts, normalized quarterly/annual/TTM point-in-time data. | Coverage and availability tests. |
| 5 Market data | Security master, OHLCV, corporate actions, benchmarks, stock features. | Coverage, ticker and corporate-action report. |
| 6 Macro | FRED/ALFRED vintages, release calendar, daily macro features. | Vintage/release timing tests. |
| 7 Panel/labels | Daily deal panel, outcomes, spreads and trade P&L. | Leakage and censoring tests. |
| 8 LightGBM | Train, tune, calibrate, validate, explain. | Chronological/grouped validation and diagnostics. |
| 9 Visualizations | QA, descriptive, model and backtest figures/tables. | All outputs reproducible from scripts/CSVs. |
| 10 Case study | MRVL-LITE event timeline and daily as-of predictions. | No future facts; every output traceable. |

Run smoke tests first, then full universe. Support resume after interruption.
Run full pipeline from clean processed data without deleting raw cache. Rerun and compare checksums/row counts for idempotency.
Create reports/run_summary.md with run_id, times, completed phases, row counts, date coverage, warnings, failures, exclusions, metrics and output paths.
A phase is complete only after code execution, validation and saved report.
If free source cannot supply a field, report exact gap and implement a clearly labelled proxy/sensitivity only if scientifically defensible.
# 16. Marvell–Lumentum case study
Resolve MRVL/LITE issuer, party and security records; confirm legal names, CIKs, listing venue and ticker validity using SEC filings/provider evidence.
Retrieve announcement 8-K, merger agreement exhibit, registration/proxy filings, amendments, regulatory disclosures, vote documents, closing/termination filings and later relevant 8-Ks.
Extract/version exchange ratio, cash component, conditions, outside date, termination fees, regulatory covenants, shareholder approvals, expected close and amendments.
Download daily MRVL and LITE OHLCV, corporate actions, market and semiconductor/technology benchmarks for longest reliable free history; target at least five years pre-announcement where available.
Calculate implied consideration, gross spread, spread percentage, annualized spread, target/acquirer returns, fixed-ratio hedge P&L, volatility, liquidity, relative returns and cost scenarios.
Join only point-in-time MRVL/LITE fundamentals and macro data public by each snapshot cutoff.
Generate daily predictions after eligibility: completion probability, event hazard, expected return and downside; store model version and feature snapshot ID.
Create event timeline with event_at and filed_at separately; explain spread/prediction changes using source-backed events.
If unresolved at cutoff, treat as right-censored. Never describe expected outcome as completed.
# 17. Required deliverables
Working Python repository and documented environment with one-command full pipeline.
Config files for dates, universe, filing forms, sources, macro series, features, model and validation.
Raw source archives/manifests for SEC, market and macro inputs.
Normalized CSV datasets in Section 13, with data dictionaries and schemas.
Complete SEC M&A candidate ledger and included deal universe 2001 onward, with explicit exclusions/unresolved candidates.
Evidence-backed contract terms and amendment history.
Daily market data and engineered features for every eligible target/acquirer plus benchmarks/peer-relative data.
Vintage-aware macro dataset and daily macro features.
Daily deal-level panel, labels and strategy-specific trade outcomes.
Trained LightGBM models, calibration objects, feature lists, model cards, validation predictions and SHAP outputs.
Publication-quality figures/tables, underlying CSVs and generation scripts.
MRVL-LITE case-study panel, event timeline, as-of predictions and explanations.
Methods/results draft populated only with computed results; no fabricated sample sizes, metrics, returns or conclusions.
Run summary with successful/failed stages, source limitations, warnings and next actions.
# 18. Definition of done
☐ SEC index coverage from 2001 to cutoff audited year by year.
☐ Every candidate filing has include/exclude/review status and rationale.
☐ Included deals linked to primary SEC documents and parties with evidence-backed identity mapping.
☐ Completed, terminated and pending/censored deals handled correctly.
☐ Amendments and terms stored as versions, not overwritten.
☐ Daily prices collected for both sides of eligible deals; ticker history and corporate actions controlled.
☐ Delisted coverage and survivorship limitations quantified.
☐ Fundamentals use filing availability timestamps.
☐ Macro data uses vintage/release timing and point-in-time joins.
☐ Unified daily deal panel has feature dictionary and lineage.
☐ Labels, spread mechanics and hedge P&L independently tested.
☐ LightGBM models evaluated chronologically and by deal groups.
☐ Calibration, ablation, SHAP and leakage diagnostics produced.
☐ Backtests include both stock legs, dividends and transparent cost assumptions.
☐ Charts/tables use actual data and have underlying CSVs.
☐ MRVL-LITE predictions use only information available at cutoff.
☐ Pipeline rerun is idempotent and produces run summary.
# 19. Ambiguity resolution and reporting rules
“All M&A filings” means all discoverable SEC filings relevant to U.S. public-company M&A from 2001 onward, linked into unique transactions. It does not mean every SEC filing is itself an acquisition.
Do not reduce the universe because extraction is difficult. Keep candidates and document exclusions.
Do not assume stable tickers/CIKs. Use effective-dated identity mapping.
Do not claim free daily data provides complete delisted coverage. Measure and disclose survivorship limitations.
Do not use revised macro series as though available historically. Use ALFRED vintages or conservative release-lag rules.
Do not claim SHAP/feature importance is causal.
Do not overstate novelty; review merger forecasting, survival analysis, event risk and merger-arbitrage literature before claiming contribution.
Always distinguish observed data, calculated features, model estimates and researcher assumptions.
# 20. Official technical references
SEC EDGAR APIs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
SEC developer resources/fair access: https://www.sec.gov/about/developer-resources
SEC accessing EDGAR data/indexes: https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data
SEC API documentation: https://www.sec.gov/edgar/sec-api-documentation
FRED API: https://fred.stlouisfed.org/docs/api/fred/
FRED real-time periods / ALFRED: https://fred.stlouisfed.org/docs/api/fred/realtime_period.html
FRED observations/vintage options: https://fred.stlouisfed.org/docs/api/fred/series_observations.html
LightGBM documentation: https://lightgbm.readthedocs.io/
# 21. First response required from Codex
Before implementation, return a concise execution plan containing:
Repository inventory and existing components to reuse.
Exact SEC indexes/endpoints and historical discovery strategy for 2001 onward.
Canonical schemas, keys and deduplication strategy.
Free market-data provider coverage audit, especially delisted securities.
Macro series catalogue and release/vintage timing plan.
Feature groups and exact model targets/labels.
Chronological/grouped validation and leakage-prevention design.
Execution phases, likely bottlenecks and genuinely blocking credentials.
After this plan, proceed with implementation. Do not wait for approval for routine engineering choices. Stop only for a genuinely blocking credential or material research decision.
# Appendix A. Feature metadata contract
| Field | Meaning |
| feature_name | Stable snake_case model feature. |
| feature_group | Deal terms, regulatory, fundamentals, market, spread, macro, text or interaction. |
| definition/formula | Plain-language definition and exact calculation. |
| unit | USD, shares, fraction, percentage points, days, count, etc. |
| source_table/fields | Canonical input and exact columns. |
| availability_rule | When information became public/usable. |
| lookback | Trailing window/reference period. |
| missing_policy | Keep missing, add flag or fold-fitted imputation. |
| valid_range | Expected range/plausibility check. |
| version/lineage_key | Formula version and source-record IDs. |

# Appendix B. Model snapshot fields
| Field | Description |
| deal_id / snapshot_date | Transaction and trading date. |
| snapshot_cutoff_timestamp | Timezone-aware information cutoff. |
| deal_status_asof | Deal status known at cutoff. |
| days_since_announcement | Elapsed calendar days. |
| trading_days_since_announcement | Elapsed trading sessions. |
| days_to_current_outside_date | Calculated from version known at cutoff. |
| completion_probability | Calibrated LGBM-COMP probability. |
| completion_hazard_20d | Predicted event probability in next 20 sessions. |
| expected_net_return | Strategy-specific expected net return. |
| downside_q05 | Predicted 5th percentile return or defined downside measure. |
| model_version / feature_snapshot_id | Immutable model and exact input snapshot. |
| prediction_created_at | Prediction generation timestamp. |
