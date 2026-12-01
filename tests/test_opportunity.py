import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from marvell_arb import config, opportunity as O

ZERO_COST = dict(config.ECON, slippage_bps_per_side=0, commission_bps_per_side=0, financing_spread=0, borrow_fee=0, delay_weight=0.0)


def row(Pt=90.0, V=100.0, Pa=np.nan, hr=0.0, rf=0.0, T=100.0, p_model=0.9):
    return pd.DataFrame([dict(deal_id="X", target_close=Pt, implied_consideration=V, acquirer_close=Pa, hedge_ratio=hr, rf=rf,
                              T_days=T, p_model=p_model)])


def test_cash_deal_implied_prob_and_net_return_hand_computed():
    # B = min(100/1.3, 90*0.9=81) = 76.923..; P = (90-76.923)/(100-76.923) ; rf=0 so no discounting
    d = O.economics(row(), econ=ZERO_COST)
    B = 100 / 1.3
    assert abs(d.break_price[0] - B) < 1e-9
    assert abs(d.p_implied_raw[0] - (90 - B) / (100 - B)) < 1e-9
    assert abs(d.net_success_pct[0] - 10 / 90) < 1e-9          # zero costs: net == gross
    assert abs(d.net_fail_pct[0] - (B - 90) / 90) < 1e-9
    # at the market-implied probability the zero-cost expected return is exactly zero
    assert abs(d.exp_net_return_market[0]) < 1e-9


def test_costs_reduce_return_and_discounting_raises_implied_prob_floor():
    free = O.economics(row(), econ=ZERO_COST)
    paid = O.economics(row(rf=0.05), econ=config.ECON)
    assert paid.net_success_pct[0] < free.net_success_pct[0]
    # carry: 5% + 0.5% financing over 100d, + 2*(12bps) round trip
    exp = 10 / 90 - 2 * 12 / 1e4 - (0.055 * 100 / 365)
    assert abs(paid.net_success_pct[0] - exp) < 1e-9
    assert paid.net_delay_pct[0] < paid.net_success_pct[0]      # delayed completion => lower return


def test_stock_deal_charges_borrow_on_short_leg():
    cash = O.economics(row(), econ=config.ECON)
    stock = O.economics(row(Pa=50.0, hr=1.0), econ=config.ECON)
    assert stock.short_to_long[0] > 0 and stock.net_success_pct[0] < cash.net_success_pct[0]


def test_engine_trade_when_edge_and_return_are_sufficient():
    d = O.run_engine(row(Pt=80, V=100, T=60, p_model=0.95, rf=0.04).assign(), pd.Series({"X": 0.95}), pd.Series([60.0]), np.array([0.04]), model_weight=0.5)
    assert d.verdict[0] == "TRADE", d.no_trade_reasons[0]


def _run(Pt, V, pm, T=100.0, rf=0.04, w=0.25, **kw):
    p = row(Pt=Pt, V=V, T=T, rf=rf, p_model=pm, **kw)
    return O.run_engine(p, pd.Series({"X": pm}), pd.Series([T]), np.array([rf]), model_weight=w).iloc[0]


def test_no_trade_triggers():
    assert "ECON:non_positive_gross_spread" in _run(101, 100, 0.9).no_trade_reasons              # no payoff
    r = _run(99.5, 100, 0.9); assert r.verdict == "NO-TRADE" and "ECON:expected_net_return_below_min" in r.no_trade_reasons  # thin spread
    r = _run(95, 100, 0.2); assert "EDGE:model_prob_not_above_market_implied" in r.no_trade_reasons    # model below market
    r = _run(98, 100, 0.99); assert "RISK:downside_payoff_ratio_too_high" in r.no_trade_reasons       # 10%+ loss vs 2% gain
    r = _run(95, 100, np.nan); assert "DATA:no_point_in_time_model_probability" in r.no_trade_reasons and r.verdict == "NO-TRADE"
    r = _run(95, 100, 0.9, T=np.nan); assert "DATA:missing_price_terms_rate_or_horizon" in r.no_trade_reasons
    r = _run(120, 100, 0.9); assert r.verdict == "NO-TRADE"


def test_engine_script_outputs_and_live_deal_has_a_verdict():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "10_opportunity_engine.py")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    d = pd.read_csv(config.OPPORTUNITY_DAILY_CSV)
    assert len(d) == 2823 and d.verdict.isin(["TRADE", "NO-TRADE"]).all()
    # no ex-post horizon column leaks into the decision table
    assert not {"expected_close_date", "days_to_expected_close"} & set(d.columns)
    live = d[d.deal_id == "MRVL_LITE_2026"].sort_values("date").iloc[-1]
    assert live.verdict in ("TRADE", "NO-TRADE") and live.p_model > 0 and live.T_days_used > 0
    rk = pd.read_csv(config.OPPORTUNITY_RANKINGS_CSV)
    assert (rk.groupby("date").rank_in_date_by_score.min() == 1).all()
