# Phase 6 - Merger-arb economics, return/downside, opportunity engine

Reproduce: `python scripts/10_opportunity_engine.py` (deterministic). Code: `marvell_arb/opportunity.py`; parameters: `marvell_arb/config.py` (`ECON`, `ENGINE`).
Outputs: `data/processed/opportunity_daily.csv` (every deal-date: economics, probabilities, verdict, reasons) and `opportunity_rankings.csv` (per-date rank).

## Honesty frame
* The Phase-5 outcome model has **no demonstrated out-of-sample skill** (docs/MODELS.md; purged walk-forward AUC 0.64, Brier worse than the base rate, N=36). The engine therefore does **not** trust it: the model probability is only a
  *shrunk* input (`p_used = 0.25*p_model + 0.75*p_market_implied`) and must clear an explicit edge test against the market. The engine can and usually does say NO-TRADE.
* The transparent economic formulas are the **primary** engine (defensible at N=36; every number is auditable by hand). No LGBM-RETURN / LGBM-DOWNSIDE regressor is trained: there are 16 usable resolved deals with prices (and each is
  a single binary-ish payoff), so any learned return model would be noise. Not fitting one is a deliberate choice, not an omission.
* Decision inputs are point-in-time only. The panel's `expected_close_date / days_to_expected_close / annualized_spread` columns are **ex-post** for resolved deals (realised resolution date) and are dropped before the engine runs.

## Formulas (per target share; long target, short `hedge_ratio` acquirer shares for stock/mixed deals)
* `V` = implied consideration (cash + exchange_ratio x acquirer price). `Pt` = target close. `rf` = point-in-time fed-funds (DFF, by `available_date`). `T` = expected remaining calendar days.
* **Break price** `B = min(V/(1+0.30), Pt*(1-0.10))`. Unaffected prices of delisted targets are not available, so B is an ASSUMPTION: a typical 30% premium, capped so the assumed downside is never less than 10% of the current price
  (without the cap a target trading below `V/1.3` - i.e. one where the market already prices a likely failure - looked riskless; this was found on the first run and fixed before any backtest was looked at).
* **Market-implied completion probability**: `Pt = exp(-rf*T/365) * (P*V + (1-P)*B)`  =>  `P_implied = (Pt/disc - B) / (V - B)`. Raw value kept (`p_implied_raw`); clipped copy `p_implied`.
  It is risk-neutral up to rf only: arbs demand a premium, so market-implied P is biased low relative to the physical probability.
* **Scenarios** (per `Pt` of capital): success `(V-Pt)/Pt`; failure `(B-Pt)/Pt` (acquirer assumed unchanged so the hedge P&L is ~0 and the short is just closed); delayed = success with horizon x1.5.
* **Net** = gross - round-trip costs - carry:
  * commissions 2 bps + slippage 10 bps per side per leg (round trip x2, short leg scaled by `short_notional/Pt`);
  * funding `(rf + 0.50%) * T/365` on long notional; borrow fee 0.75%/yr on the short notional (general-collateral ESTIMATE, not observed); no short-rebate credit (conservative);
  * **not modelled** (flagged): dividends on either leg (prices are unadjusted closes), hard-to-borrow fees, margin/collateral, taxes, financing-break, deal-price bumps.
* `T` is the **time-to-event model's** estimate: Weibull AFT conditional on elapsed days since announcement, re-fit at each decision date using only deals with resolution date strictly before it (min 5 deals, else NaN -> DATA flag).
  The Phase-5 finding stands (covariates inert, no skill over Kaplan-Meier): it is effectively an unconditional-duration prior. Live deal: 450 days remaining at 2026-11-30.
* **Expected net return** `E = p*[(1-0.25)*net_succ + 0.25*net_delay] + (1-p)*net_fail`, annualised simple over the probability-weighted horizon. Reported for the market probability (`exp_net_return_market`) and for `p_used`.
* **Downside**: `break_loss_pct = -net_fail`; `exp_loss_pct = (1-p)*break_loss`; `downside_payoff_ratio = break_loss / net_success`.
* **Attractiveness score** = `E[net return] / std`, where std is that of the two-point success/failure payoff (`sqrt(p(1-p))*(net_succ - net_fail)`): a per-trade Sharpe-like number. Rank: TRADE rows first, then valid NO-TRADE rows by score, then DATA-flagged rows (score meaningless).

## Model vs market
`prob_edge_raw = p_model - p_implied_raw`. Model prob = purged walk-forward logit for historical deals (the only time-honest one; NaN for the first 9 deals -> DATA flag), live logit forecast for the active deal.
The LOO/LOAO probabilities are never used (they train on the future). The model is allowed to move the decision only through (i) the 25% blend and (ii) the edge gate.

## NO-TRADE criteria (all triggered reasons are listed in `no_trade_reasons`; any one -> NO-TRADE)
| Code | Rule |
|---|---|
| DATA:missing_price_terms_rate_or_horizon | price/terms/rate/horizon missing (e.g. elapsed time beyond the Weibull support) |
| DATA:no_point_in_time_model_probability | no walk-forward model probability for the deal |
| DATA:spread_inconsistent_with_break_model | raw implied prob outside [-0.05, 1.05] |
| ECON:non_positive_gross_spread | price >= deal value |
| ECON:expected_net_return_below_min | E[net] < 1% |
| ECON:annualised_net_return_below_min | annualised E[net] < 8% |
| RISK:downside_payoff_ratio_too_high | break loss / success gain > 12 |
| RISK:break_loss_too_large | net break loss > 40% |
| EDGE:model_prob_not_above_market_implied | p_model - p_implied < 5 pts |
All thresholds are a-priori assumptions in `config.ENGINE`; they were not tuned.

## Results on the historical panel (2,823 deal-dates; descriptive, not performance)
651 deal-dates TRADE / 2,172 NO-TRADE. TRADE dates by deal: KR_ACI 436, NIPPON_X 82, MUSK_TWTR 81, MSFT_ATVI 32, TPR_CPRI 16, INTC_TSEM 4. (KR_ACI, TPR_CPRI and INTC_TSEM were later terminated: the engine's entries there were
losers (-22%, -4%, -12%), see docs/BACKTEST.md.) Most frequent NO-TRADE reasons: annualised return below min (1,769), expected return below min (1,557), model not above market (1,100), downside/payoff (848), no PIT model prob (591), missing horizon (403).

## LIVE Marvell-Lumentum readout (as of 2026-11-30 close)
| Item | Value |
|---|---|
| LITE / MRVL close | 550.74 / 144.93 |
| Exchange ratio -> implied consideration | 4.5 -> 652.18 |
| Gross spread | 18.4% |
| Assumed break price (cap binds) | 495.67 (-10% of price) |
| Market-implied P(complete) | **52.4%** |
| Model P(complete) (logit, live; LGBM 0.56, no skill) | **57.8%** (edge +5.4 pts; passes the 5-pt gate only barely) |
| Expected remaining time (Weibull) | 450 days |
| Net return if success / delayed / break | +11.4% / +8.1% / -17.0% |
| Expected net return (market p / blended p) | -2.5% / **-2.2%** (annualised -1.7%) |
| Downside | break loss 17.0%; expected loss 7.9%; downside/payoff 1.5 |
| Score | -0.16 |
| **Verdict** | **NO-TRADE** (expected net return below min; annualised below min) |

Reading: an 18% gross spread over ~15 months is only ~15% annualised before costs; at a ~52% market-implied success probability the break risk consumes it. The model's 57.8% is the historical base rate with no usable deal-specific
signal, so it does not rescue the trade; even using the raw model prob (w=1) expected net return is -1.1%. The verdict was NO-TRADE in all 12 cells of the break-premium x model-weight sensitivity (premium 15-80%, weight 0-1;
the 15% and 30% cells coincide because the 10% cap binds). Caveats specific to this deal: the break price is an assumption (LITE's pre-announcement close, 840.7 on 2026-10-30, is *above* today's deal value, so it cannot serve as a
break price; the deal's 8-K shows a $3.2bn regulatory fee and a 2027-11-01 outside date, none modelled); this is a stock deal so the 4.5x MRVL short leg dominates the risk (the whole spread can move with MRVL vs LITE vol, >1.0 annualised); the
success payoff assumes the ratio is fixed (verify against the filing, spec 9).

## Limitations
N=16 priced resolved deals (12 completed / 4 terminated: completed deals are over-represented vs the 20/16 universe); the break price, costs, delay scenario and thresholds are assumptions; no borrow/dividend data; target prices exist
only in the last ~100 sessions before close for most completed deals, so historical decision dates are all "late in the deal" (see docs/BACKTEST.md); the model probability is static per deal (computed at announcement+3 sessions) and does not update with news.
