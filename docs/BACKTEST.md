# Phase 7 - Walk-forward backtest: opportunity engine vs simple baselines

Reproduce: `python scripts/11_backtest.py` (deterministic; asserted byte-identical in `tests/test_backtest.py`).
Outputs: `data/processed/backtest_results.csv` (metrics), `backtest_trade_ledger.csv`, `backtest_deal_level.csv`, `backtest_equity_curves.csv`, `backtest_sensitivity.csv`.

## Verdict (read this first)
**Inconclusive. The ML/opportunity-engine strategy does NOT demonstrably beat the baselines out of sample.** The pre-specified engine has the best point estimate (mean net return per trade +11.1%, 6 trades) against -0.7% / -0.8% / -3.9% for the three baselines,
but the 90% bootstrap interval of its mean is [-6.4%, +28.3%] (it contains zero and every baseline mean), there are only 6 trades (3 completed, 3 terminated), and the sibling engine variant that uses the raw model probability (w=1.0) earns only +2.9%
(CI -17.5% to +22.6%) - i.e. results are sensitive to a single design choice. No claim of profitability is supported. The Phase-5 model itself has no demonstrated skill; nothing here changes that.

## The key limitation: truncated, outcome-conditioned price windows
Target prices for delisted targets come from the Alpha Vantage free tier and cover only about the **last ~100 trading sessions before resolution** for most completed deals (`data/prices/coverage_audit.csv`, `target_window_coverage_pct`);
the long-lived terminated deals (INTC_TSEM 375 rows, KR_ACI 540, QCOM_NXPI 437, TPR_CPRI 320) have longer windows. Consequences, all of which bias the *levels* of every number below:
1. Entries can only be simulated **inside each deal's covered window**; there are **no full-lifecycle entries** (announcement-day entries exist only for the long-window deals). For 11 of 16 deals the earliest possible entry is ~100 sessions before the end, and baseline (a) enters exactly there.
2. The window is defined by the (ex-post) resolution date, so for completed deals the sample is "the last ~143 calendar days of deals that did close". The strategies cannot see this, but the sample is conditioned on it: completed-deal holds are short and their realised returns
   are high per unit time compared with what an investor entering at announcement would have got. Baseline (a) is therefore **not** the return of an investable "buy every deal" strategy.
3. 12 of 16 deals completed (75% vs 56% in the 36-deal universe): price availability itself is outcome-correlated (survivorship). Terminated deals with short post-break windows are under-represented.
4. Successful closes are settled **contractually** (cash, or cash + ratio x acquirer day-0 close; spec 9.1) so every completed trade captures its entry spread exactly; no completed deal can "fail to converge".
5. N: 16 priced resolved deals (13 with a walk-forward model probability). The CIs below are bootstrap over trades and ignore that the 6 trades are not independent draws from a population of deals.

## Methodology (no look-ahead)
* **Decision date** t = any panel row. Inputs: close prices at t, point-in-time fed-funds (by `available_date`), remaining-time estimate from a Weibull AFT re-fit on deals resolved strictly before t, and the **purged walk-forward** logit P(complete)
  (trained only on deals resolved before that deal's feature date; usable only after the deal's feature eval date; the 3 deals without one - MSFT_LNKD, AMZN_WFM, QCOM_NXPI - get a DATA/NO-TRADE from the engine).
  The ex-post `expected_close_date / days_to_expected_close / annualized_spread` panel columns are dropped. Engine parameters are the a-priori values in `config.py`, not tuned on these results.
* **Execution**: decision at the close of row t, entry at the close of t+1 (lag 1). First qualifying row per deal, one position per deal (1 unit of long-target notional), held to resolution.
* **Settlement** (the only use of outcome/resolution date): exit on the resolution date. Completed: contractual consideration, hedge closed at the day-0 acquirer close (`deal_post_event_prices.csv`). Terminated: day-0 post-break target close.
  P&L = target leg + fixed-ratio short acquirer leg (stock/mixed deals); the daily path is marked to market from the panel.
* **Costs** (same assumptions as the engine, flagged ESTIMATED): 12 bps/side/leg commission+slippage, funding at DFF + 0.50% on long notional, 0.75%/yr borrow on the short leg, no short rebate. **Not modelled**: dividends on either leg, hard-to-borrow, margin, taxes.
* **Strategies**: `engine_primary_w0.25` (pre-specified headline: TRADE verdict with p blended 25% model / 75% market); `engine_raw_model_w1.0` (same gates, raw model p); baselines (a) enter every deal at the first covered row, (b) first row with gross spread >= 5%,
  (c) first row with market-implied P >= 0.80 (same break-price assumption). Thresholds fixed in advance.
* **Metrics**: hit rate, mean/median net return per trade, bootstrap 90% CI of the mean (2,000 draws, seed 7), per-trade Sharpe-like (mean/std; **not annualised, N<=15**), daily Sharpe-like on the equal-weight (capital split across open positions, idle cash earns 0) portfolio increments x sqrt(252),
  max drawdown of that equity curve, average holding days, return per year held (capital-day weighted).

## Results (all 16 resolved priced deals; `backtest_results.csv`)
| Strategy | Trades (compl./term.) | Hit rate | Mean net ret/trade | 90% CI of mean | Worst trade | Avg hold (d) | Trade Sharpe-like | Daily Sharpe-like (ann.) | Max DD | Cum. ret (eq-wt) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Engine (primary, w=0.25)** | 6 (3/3) | 50% | **+11.1%** | -6.4% .. +28.3% | -21.8% | 185 | 0.39 | 0.66 | -31.4% | +57.6% |
| Engine (raw model, w=1.0) | 7 (4/3) | 57% | +2.9% | -17.5% .. +22.6% | -44.4% | 262 | 0.08 | 0.22 | -45.2% | +5.3% |
| (a) every deal | 15 (11/4) | 67% | -0.7% | -13.3% .. +10.9% | -68.2% | 260 | -0.02 | 0.04 | -45.4% | -8.0% |
| (b) spread >= 5% | 11 (7/4) | 64% | -0.8% | -18.1% .. +15.2% | -68.2% | 310 | -0.02 | 0.03 | -48.7% | -11.7% |
| (c) implied P >= 0.80 | 11 (10/1) | 91% | -3.9% | -16.7% .. +3.1% | -68.2% | 115 | -0.18 | -0.45 | -49.1% | -37.1% |

On the 13 deals that have a walk-forward model probability the engine rows are identical and baselines are (a) 0.0%, (b) 0.0%, (c) -4.4% (`model_eligible_13_deals` rows in the CSV).
Entered deals per strategy and per-deal returns are in `backtest_deal_level.csv`.

### What drives the engine's point estimate (why not to over-read it)
* Its three winners (MSFT_ATVI +19.7%, MUSK_TWTR +36.4%, NIPPON_X +49.3%) are deals with 30-50% gross spreads that **every** baseline also took on the same first covered day; the engine's mean is flattered because it
  *skipped* the small-spread winners (AMD_XLNX +14.9%, AMGN_HZNP +13.5%, CVX_HES +6.6% for baseline (a)) **and** because it took smaller losses on the three terminated deals it entered
  (INTC_TSEM -12.5%, KR_ACI -21.8%, TPR_CPRI -4.2% vs -36.8%, -38.7%, -68.2% for (a)). The TPR_CPRI and INTC_TSEM entries happened 21 and 5 days before termination, after the price had already collapsed; that is a feature of
  the window and of the break-price cap, not evidence of forecasting a failure. It never entered QCOM_NXPI (loss for (a)/(b)) but also never entered it because no walk-forward probability existed.
* The engine still lost on 3/3 terminated deals it entered; it did not avoid failures, it sized the loss smaller through entry timing.
* The raw-model variant (same gates, w=1.0) entered the terminated deals earlier (TPR_CPRI -44.4%, INTC_TSEM -28.4%) and mostly erases the advantage: the choice of how much to trust the (skill-less) model changes the answer.
* Baseline (c) has the highest hit rate (91%) and the worst mean: classic picking-up-pennies profile, one break (TPR_CPRI -68%) wipes out ten small wins.
* Sensitivity (`backtest_sensitivity.csv`, primary engine vs baseline (a)): break premium 0.15/0.50 -> identical trades (the 10% minimum-break-drop cap is what binds; the premium parameter is effectively inert here); min_break_drop 0.05 -> +11.0%; 0.20 -> +17.0% (5 trades);
  3x slippage -> +11.4%; borrow 3% -> +11.1%. Baseline (a) stays about -0.7% to -1.2%. Cost assumptions do not move the picture; the decision gates and break-price floor do.

## Honest assessment
* Out of sample in the narrow sense that no parameter or threshold was fitted on these trades and every model input is walk-forward/point-in-time. But the sample is 6 engine trades, the design was fixed after seeing the Phase-5 data (and a break-price bug - zero downside when price < V/1.3 - was found and fixed after seeing the first engine TRADE list, before any backtest result), and I know the outcomes: treat as a
  development-stage sanity check, not validation.
* Engine vs baselines: positive point difference, statistically indistinguishable (overlapping bootstrap CIs, one-trade sensitivity). **Inconclusive.**
* The engine's economic logic does what it is designed to do - it refuses most deal-dates (2,172 of 2,823 NO-TRADE) and the live Marvell-Lumentum deal is NO-TRADE - but this backtest cannot show that refusing is *profitable*.

## Limitations
Truncated windows / no full-lifecycle entries (above); N=16 deals, 4 terminated; outcome-correlated price availability; contractual-settlement optimism on completions; break price, costs, delay scenario assumed; no dividends/borrow data/short squeezes;
static per-deal model probability; one position per deal, equal weight, no capital constraint or concurrency limit; Sharpe-like ratios are not meaningful at this N; no benchmark/MNA-relative comparison; no deal bumps (QCOM_NXPI traded above offer).
Scaling path: a paid price feed with full-lifecycle target prices and 150-200+ resolved deals would make the walk-forward comparison meaningful.
