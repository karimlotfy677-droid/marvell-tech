"""Leakage audit for Phase 4 features."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import re
import numpy as np, pandas as pd, pytest
from marvell_arb import config, features as F, universe

FEAT = pd.read_csv(config.PROCESSED_DIR / "deal_features.csv")
FORBIDDEN = re.compile(r"resolution|outcome|terminat|close_date|outside|fee|days_to_expected|post_event|label|event_obs", re.I)


def test_registry_matches_table_and_excludes_labels():
    cols = set(FEAT.columns)
    assert set(F.feature_cols()) <= cols
    assert not (set(F.feature_cols()) & set(F.LABEL_COLS + F.META_COLS))
    assert set(cols) == set(F.META_COLS + F.feature_cols() + F.LABEL_COLS)


def test_no_forbidden_feature_names():
    bad = [c for c in F.feature_cols() if FORBIDDEN.search(c)]
    assert not bad, bad
    # registry sources must not cite ex-post fields
    for n, (g, src, asof, note) in F.FEATURE_REGISTRY.items():
        assert not re.search(r"resolution_date|outcome|termination", src, re.I), n


def test_eval_date_after_announce_and_labels_consistent():
    assert (pd.to_datetime(FEAT.eval_date) > pd.to_datetime(FEAT.announce_date)).all()
    lab = FEAT[FEAT.event_observed == 1]
    assert lab.outcome_label.notna().all() and set(lab.outcome_label) <= {0.0, 1.0}
    act = FEAT[FEAT.outcome == "active"]
    assert len(act) == 1 and act.outcome_label.isna().all() and (act.event_observed == 0).all()
    assert FEAT.shape[0] == 37


def test_missing_is_nan_not_zero():
    # credit spreads are unavailable pre-2023-12: must be NaN, not 0
    old = FEAT[pd.to_datetime(FEAT.eval_date) < "2023-12-01"]
    assert old.macro_BAMLH0A0HYM2.isna().all()


def _can_build():
    return (config.PRICES_DIR / "SPY.csv").exists() and (config.PRICES_DIR / "MSFT.csv").exists()


@pytest.mark.skipif(not _can_build(), reason="raw price files not present (gitignored; run scripts/03)")
def test_features_invariant_to_post_eval_data_and_labels():
    """Truncate every price/macro observation after eval_date, and scramble outcome/resolution: features unchanged."""
    u = universe.load_universe()
    sub = u[u.deal_id.isin(["MSFT_LNKD_2016", "KR_ACI_2022", "MRVL_LITE_2026", "CVX_HES_2023"])].copy()
    base = F.build_features(sub).set_index("deal_id")
    ev = base.eval_date.max()
    # global cutoff at the LATEST eval date among sub deals is too lax for earlier deals, so per-deal truncation:
    for deal in sub.deal_id:
        e = pd.Timestamp(base.loc[deal, "eval_date"])
        one = sub[sub.deal_id == deal].copy()
        trunc = lambda s, e=e: (lambda df: None if df is None else df[df.index <= e])(F.price_file_loader(s))
        mac = lambda e=e: (lambda m: m[m.available_date <= e])(F.macro_loader())
        # SPY is also used to derive eval_date; keep eval stable by truncating at eval date (still contains it)
        a = F.build_features(one, load_price=trunc, load_macro=mac).iloc[0]
        b = base.loc[deal]
        feats = F.feature_cols()
        pd.testing.assert_series_equal(a[feats].astype(float), b[feats].astype(float), check_names=False, rtol=1e-9)
        # scramble labels
        s2 = one.copy(); s2["outcome"] = "terminated"; s2["resolution_date"] = "2099-01-01"
        c = F.build_features(s2).iloc[0]
        pd.testing.assert_series_equal(c[feats].astype(float), b[feats].astype(float), check_names=False, rtol=1e-9)
