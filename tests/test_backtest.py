import subprocess, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from marvell_arb import config, backtest as B

OUT = [config.BACKTEST_RESULTS_CSV, config.BACKTEST_LEDGER_CSV, config.BACKTEST_DEALS_CSV, config.BACKTEST_EQUITY_CSV]


def _run():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "11_backtest.py")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    return [hashlib.md5(p.read_bytes()).hexdigest() for p in OUT]


def test_backtest_end_to_end_and_deterministic():
    h1 = _run(); h2 = _run()
    assert h1 == h2                                                     # byte-identical outputs
    res = pd.read_csv(config.BACKTEST_RESULTS_CSV)
    assert {"engine_primary_w0.25", "baseline_a_every_deal"} <= set(res.strategy)
    assert res.strategy.str.startswith("baseline_b").any() and res.strategy.str.startswith("baseline_c").any()


def test_ledger_has_no_lookahead_and_no_active_deal():
    led = pd.read_csv(config.BACKTEST_LEDGER_CSV, parse_dates=["decision_date", "entry_date", "exit_date"])
    t = led[led.entered == True]  # noqa: E712
    assert (t.entry_date > t.decision_date).all()                      # execute strictly after the decision close
    assert (t.exit_date > t.entry_date).all()
    assert "MRVL_LITE_2026" not in set(led.deal_id)                    # active deal is never settled
    # net = gross - costs - carry, per trade
    assert np.allclose(t.net_return, t.gross_return - t.cost_pct - t.carry_pct, atol=1e-5)
    # engine never trades a deal without a point-in-time model probability (first 9 deals)
    eng = t[t.strategy.str.startswith("engine")]
    assert not eng.deal_id.isin(["AMZN_WFM_2017", "MSFT_LNKD_2016", "QCOM_NXPI_2016"]).any()


def test_settlement_cash_deal_hand_computed():
    entry = pd.Series(dict(date=pd.Timestamp("2020-01-02"), hedge_ratio=0.0, cash_per_share=100.0, target_close=90.0, acquirer_close=np.nan))
    g = pd.DataFrame(dict(date=pd.to_datetime(["2020-01-02", "2020-01-03"]), target_close=[90.0, 95.0], acquirer_close=[np.nan, np.nan]))
    post = pd.DataFrame(dict(trading_days_since_resolution=[0], target_close=[99.9], acquirer_close=[np.nan]))
    uni = pd.Series(dict(outcome="completed", resolution_date=pd.Timestamp("2020-01-12")))
    res, inc = B._settle("X", entry, g, post, uni, 0.0)
    cost = 2 * 12 / 1e4; carry = 0.005 * 10 / 365
    assert abs(res["gross_return"] - 10 / 90) < 1e-12 and res["hold_days"] == 10
    assert abs(res["net_return"] - (10 / 90 - cost - carry)) < 1e-12
    assert abs(sum(v for _, v in inc) - res["net_return"]) < 1e-12     # daily path increments reconcile to the trade return
