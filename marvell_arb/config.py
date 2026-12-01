"""Central configuration: paths, date ranges, SEC identity, FRED catalogue, benchmarks.

Nothing here is secret. API keys (e.g. FRED_API_KEY) are read from the environment only.
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "cache"            # gitignored raw HTTP cache
PRICES_DIR = DATA / "prices"
MACRO_DIR = DATA / "macro"
EDGAR_DIR = DATA / "edgar"
REF_DIR = DATA / "reference"
LOG_DIR = ROOT / "logs"

UNIVERSE_CSV = DATA / "deal_universe.csv"
CIK_CSV = REF_DIR / "deal_party_cik.csv"
PRICE_COVERAGE_CSV = PRICES_DIR / "price_coverage.csv"
MACRO_MASTER_CSV = MACRO_DIR / "macro_series_master.csv"
MACRO_OBS_CSV = MACRO_DIR / "macro_observations.csv"

# ---- Date ranges -----------------------------------------------------------
UNIVERSE_START = "2001-01-01"      # spec section 1.2
DATA_CUTOFF = "2026-12-01"         # as-of date of this build
PRICE_START = "2010-01-01"         # covers every curated deal with >=1y pre-announcement history
MACRO_START = "2001-01-01"

# ---- SEC fair access -------------------------------------------------------
# SEC requires a descriptive UA with contact info. Override with SEC_USER_AGENT.
SEC_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT", "marvell-arb-research academic-research-use research-contact@example.com"
)
SEC_MAX_RPS = 5.0                  # SEC limit is 10 req/s; we stay at half of it.
SEC_BASE = "https://www.sec.gov"
SEC_DATA_BASE = "https://data.sec.gov"

# Forms of interest for merger discovery (spec 3.2)
MERGER_FORMS = [
    "8-K", "8-K/A", "S-4", "S-4/A", "F-4", "PREM14A", "DEFM14A", "PRER14A", "DEFA14A",
    "SC 14D9", "SC 14D9/A", "SC TO-T", "SC TO-T/A", "SC TO-I", "SC TO-C", "425", "SC 13E3",
]

# ---- EDGAR crawler (marvell_arb/sources/edgar_crawler.py) ------------------
EDGAR_CRAWL_DIR = DATA / "edgar_crawl"          # gitignored crawl work dir (index/parsed/state)
CRAWL_DEFAULT_RPS = 4.0                         # conservative; hard-capped below
CRAWL_MAX_RPS_CAP = 8.0                         # never exceed (SEC ceiling is 10 req/s)
CANDIDATES_CSV = DATA / "processed" / "edgar_candidate_deals.csv"
CRAWL_FORMS = [                                  # announcement / terms
    "8-K", "DEFM14A", "PREM14A", "DEFA14A", "SC TO-T", "SC TO-I", "SC 14D9", "S-4", "425",
    # resolution signals
    "25", "25-NSE", "15-12B", "15-12G",
]
EFTS_QUERIES = ['"agreement and plan of merger"', '"merger agreement" "per share"',
                '"tender offer" "merger agreement"']

# ---- Market data -----------------------------------------------------------
BENCHMARKS = {
    # id: (yahoo symbol, description, kind)
    "SPX": ("^GSPC", "S&P 500 index (price return)", "official_index"),
    "SPY": ("SPY", "S&P 500 ETF proxy", "etf_proxy"),
    "QQQ": ("QQQ", "Nasdaq-100 ETF proxy", "etf_proxy"),
    "IWM": ("IWM", "Russell 2000 ETF proxy", "etf_proxy"),
    "VIX": ("^VIX", "CBOE Volatility Index", "official_index"),
    "SOX": ("^SOX", "PHLX Semiconductor index (price return)", "official_index"),
    "SMH": ("SMH", "Semiconductor ETF proxy", "etf_proxy"),
    # Merger-arb ETF proxies. MNA (IQ Merger Arbitrage ETF) and ARB (AltShares) are the
    # free-data candidates; coverage is audited, not assumed.
    "MNA": ("MNA", "IQ Merger Arbitrage ETF (merger-arb proxy)", "etf_proxy"),
    "ARB": ("ARB", "AltShares Merger Arbitrage ETF (merger-arb proxy)", "etf_proxy"),
}

# ---- Macro (FRED) ----------------------------------------------------------
# lag_days: CONSERVATIVE publication lag added to the observation date to build
# `available_date` when true vintages are unavailable (spec s7: "conservative
# next-trading-day availability"). Daily market series: 1 day. Monthly: ~45d after
# month start (CPI is out mid next month; this over-delays, never under-delays).
# Quarterly GDP: 120d after quarter start (advance est. ~30d after quarter end).
FRED_SERIES = {
    # id: (family, description, frequency, lag_days)
    "DFF": ("policy_rate", "Effective Federal Funds Rate", "daily", 1),
    "SOFR": ("policy_rate", "Secured Overnight Financing Rate", "daily", 1),
    "DGS1MO": ("treasury", "1-Month Treasury CMT yield", "daily", 1),
    "DGS3MO": ("treasury", "3-Month Treasury CMT yield", "daily", 1),
    "DGS6MO": ("treasury", "6-Month Treasury CMT yield", "daily", 1),
    "DGS1": ("treasury", "1-Year Treasury CMT yield", "daily", 1),
    "DGS2": ("treasury", "2-Year Treasury CMT yield", "daily", 1),
    "DGS5": ("treasury", "5-Year Treasury CMT yield", "daily", 1),
    "DGS10": ("treasury", "10-Year Treasury CMT yield", "daily", 1),
    "DGS30": ("treasury", "30-Year Treasury CMT yield", "daily", 1),
    "T10Y2Y": ("treasury", "10Y minus 2Y Treasury spread", "daily", 1),
    "T10Y3M": ("treasury", "10Y minus 3M Treasury spread", "daily", 1),
    "BAMLC0A0CM": ("credit", "ICE BofA US Corporate (IG) OAS", "daily", 1),
    "BAMLH0A0HYM2": ("credit", "ICE BofA US High Yield OAS", "daily", 1),
    "VIXCLS": ("risk_appetite", "CBOE VIX close", "daily", 1),
    "NFCI": ("stress", "Chicago Fed National Financial Conditions Index", "weekly", 7),
    "STLFSI4": ("stress", "St. Louis Fed Financial Stress Index", "weekly", 7),
    "CPIAUCSL": ("inflation", "CPI All Items SA", "monthly", 45),
    "CPILFESL": ("inflation", "CPI Core SA", "monthly", 45),
    "PCEPI": ("inflation", "PCE Price Index", "monthly", 60),
    "UNRATE": ("labor", "Unemployment Rate", "monthly", 40),
    "PAYEMS": ("labor", "Total Nonfarm Payrolls", "monthly", 40),
    "ICSA": ("labor", "Initial Jobless Claims", "weekly", 7),
    "INDPRO": ("growth", "Industrial Production Index", "monthly", 45),
    "GDPC1": ("growth", "Real GDP", "quarterly", 120),
    "WALCL": ("liquidity", "Fed Balance Sheet Total Assets", "weekly", 7),
    "M2SL": ("liquidity", "M2 Money Stock", "monthly", 45),
    "DTWEXBGS": ("fx", "Nominal Broad USD Index", "daily", 7),
    "DCOILWTICO": ("commodity", "WTI Crude Oil Spot", "daily", 7),
    "USREC": ("regime", "NBER Recession Indicator (DESCRIPTIVE ONLY)", "monthly", 365),
}
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_KEY = os.environ.get("FRED_API_KEY")  # optional; enables true ALFRED vintages

HTTP_TIMEOUT = 60

# ---- Spread panel ----------------------------------------------------------
PROCESSED_DIR = DATA / "processed"
SPREAD_DAILY_CSV = PROCESSED_DIR / "deal_spread_daily.csv"
POST_EVENT_CSV = PROCESSED_DIR / "deal_post_event_prices.csv"
SPREAD_EXCLUSIONS_CSV = PROCESSED_DIR / "deal_spread_exclusions.csv"
POST_EVENT_DAYS = 20     # trading days of post-resolution path stored separately (trade outcomes only)
# Expected-close horizon for ACTIVE deals. Contractual outside date is the only filed date; it is an UPPER
# bound on time-to-close, so annualized spreads built from it are conservative (understated), not overstated.
EXPECTED_CLOSE = {
    "MRVL_LITE_2026": ("2027-11-01", "contractual_outside_date_8K_upper_bound"),
}

# ---- Phase 6/7: merger-arb economics, opportunity engine, backtest ----------
OPPORTUNITY_DAILY_CSV = PROCESSED_DIR / "opportunity_daily.csv"
OPPORTUNITY_RANKINGS_CSV = PROCESSED_DIR / "opportunity_rankings.csv"
BACKTEST_RESULTS_CSV = PROCESSED_DIR / "backtest_results.csv"
BACKTEST_LEDGER_CSV = PROCESSED_DIR / "backtest_trade_ledger.csv"
BACKTEST_DEALS_CSV = PROCESSED_DIR / "backtest_deal_level.csv"
BACKTEST_EQUITY_CSV = PROCESSED_DIR / "backtest_equity_curves.csv"

# Every number below is an ASSUMPTION (no borrow/commission/break-price data are available for free) and was fixed
# a priori, NOT tuned on backtest results. See docs/OPPORTUNITY_ENGINE.md.
ECON = dict(
    break_premium=0.30,        # assumed typical offer premium over the unaffected price; break price B = V / (1 + premium)
    min_break_drop=0.10,       # break price is capped at price*(1-0.10): the downside is never assumed smaller than 10% of the price
    slippage_bps_per_side=10.0,  # market-impact/bid-ask per side, per leg
    commission_bps_per_side=2.0,
    financing_spread=0.005,    # funding cost above the PIT fed-funds rate (DFF), annual, on long notional
    borrow_fee=0.0075,         # annual borrow fee on the short acquirer leg (general-collateral ESTIMATE, not observed)
    delay_multiplier=1.5,      # delayed-completion scenario: horizon x1.5
    delay_weight=0.25,         # share of the success mass that is "delayed"
    rf_fallback=0.04,          # used only if DFF is unavailable (flagged)
    min_horizon_days=10.0,     # floor on the remaining-time estimate
    min_tte_train=5,           # min resolved deals (resolved strictly before the decision date) to fit the point-in-time Weibull
)
ENGINE = dict(
    model_weight=0.25,         # p_used = w*p_model + (1-w)*p_market_implied. Low w because the model shows no OOS skill (docs/MODELS.md)
    require_model_edge=True,   # NO-TRADE unless p_model - p_implied >= min_raw_edge
    min_raw_edge=0.05,
    min_exp_net_return=0.01,   # expected NET return over the holding period must exceed 1%
    min_exp_net_ann=0.08,      # ... and 8% annualised (simple)
    max_downside_payoff=12.0,  # |net loss if break| / net gain if success
    max_break_loss=0.40,       # net loss if the deal breaks above 40% -> too much tail risk
    implied_tol=0.05,          # raw implied prob outside [-tol, 1+tol] => spread inconsistent with the break model
)
BACKTEST = dict(
    entry_lag_sessions=1,      # decide on close of t, execute at close of t+1
    baseline_spread_threshold=0.05,
    baseline_implied_prob_threshold=0.80,
    bootstrap_n=2000, seed=7,
)
