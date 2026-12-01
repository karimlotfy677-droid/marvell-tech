import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from marvell_arb import config

P = pd.read_csv(config.SPREAD_DAILY_CSV)
U = pd.read_csv(config.UNIVERSE_CSV).set_index("deal_id")


def test_identities_all_rows():
    assert np.allclose(P.gross_spread, P.implied_consideration - P.target_close, atol=1e-4)
    assert np.allclose(P.spread_pct, P.gross_spread / P.target_close, atol=1e-5)
    ok = P.days_to_expected_close > 0
    # stored values are rounded to 6 dp; annualization multiplies that error by 365/days (large close to the close date)
    tol = 2e-6 * 365 / P.days_to_expected_close[ok] + 1e-5
    assert (np.abs(P.annualized_spread[ok] - (P.spread_pct * 365 / P.days_to_expected_close)[ok]) <= tol).all()
    assert P.target_close.notna().all() and (P.target_close > 0).all()


def test_cash_deal_spread_sign_and_hedge():
    c = P[P.consideration_type == "cash"]
    assert len(c)
    for deal, g in c.groupby("deal_id"):
        px = U.loc[deal, "offer_price_per_share"]
        assert (g.implied_consideration == px).all()           # constant cash price
        assert (np.sign(g.gross_spread) == np.sign(px - g.target_close)).all()
        assert (g.hedge_ratio == 0).all() and g.acquirer_close.isna().all()


def test_stock_deal_implied_matches_raw_prices_marvell_lumentum():
    g = P[P.deal_id == "MRVL_LITE_2026"].set_index("date")
    assert len(g)
    mrvl = pd.read_csv(config.PRICES_DIR / "MRVL.csv").set_index("date").close
    lite = pd.read_csv(config.PRICES_DIR / "LITE.csv").set_index("date").close
    assert (g.exchange_ratio == 4.5).all() and (g.hedge_ratio == 4.5).all()
    d = g.index[0]
    assert abs(g.loc[d, "implied_consideration"] - 4.5 * mrvl[d]) < 1e-3
    assert abs(g.loc[d, "target_close"] - lite[d]) < 1e-3
    assert abs(g.loc[d, "spread_pct"] - (4.5 * mrvl[d] - lite[d]) / lite[d]) < 1e-5


def test_no_lookahead_window():
    for deal, g in P.groupby("deal_id"):
        assert g.date.min() > U.loc[deal, "announce_date"]               # next-session convention
        res = U.loc[deal, "resolution_date"]
        if isinstance(res, str):
            assert g.date.max() < res                                     # no closing/termination-day rows
        assert g.date.is_monotonic_increasing and not g.date.duplicated().any()


def test_resolved_deals_not_marked_post_event_and_post_path_separate():
    post = pd.read_csv(config.POST_EVENT_CSV)
    m = P.merge(post, on=["deal_id", "date"])
    assert m.empty                                                        # no overlap with active panel
    assert (P.deal_status_asof == "pending").all()


def test_missing_legs_not_filled():
    s = P[P.consideration_type != "cash"]
    assert s.acquirer_close.notna().all()                                # stock/mixed rows require the acquirer leg
