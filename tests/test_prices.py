import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd, pytest
from marvell_arb import config
from marvell_arb.sources import stooq

CSV = b"Date,Open,High,Low,Close,Volume\n2020-01-02,10,11,9,10.5,1000\n2020-01-03,10.5,12,10,11,2000\n"


def test_stooq_parse_ok_and_blank_missing_fields():
    df = stooq.parse_csv(CSV, "ZZZ")
    assert list(df.date) == ["2020-01-02", "2020-01-03"]
    assert df.adj_close.isna().all() and df.dividends.isna().all()   # missing != 0


def test_stooq_challenge_is_detected_not_parsed():
    with pytest.raises(stooq.StooqBlocked):
        stooq.parse_csv(b"<!DOCTYPE html><html>...__verify...", "ZZZ")


def test_stooq_no_data_returns_empty():
    assert stooq.parse_csv(b"No data", "ZZZ").empty


def _price_files():
    return [p for p in config.PRICES_DIR.glob("*.csv")
            if p.name not in ("price_coverage.csv", "coverage_audit.csv", "coverage_summary.csv",
                              "price_failure_ledger.csv")]


def test_price_files_sane():
    files = _price_files()
    assert files
    for p in files:
        df = pd.read_csv(p)
        assert df.date.is_monotonic_increasing and not df.date.duplicated().any(), p
        assert (df.high >= df.low).all(), p
        assert df.close.notna().all() and (df.close > 0).all(), p      # no forward-filled/NaN closes
        assert (pd.to_datetime(df.asof_date) >= pd.to_datetime(df.date)).all(), p


def test_coverage_ledger_consistent():
    cov = pd.read_csv(config.PRICE_COVERAGE_CSV)
    assert "provider" in cov.columns
    for _, r in cov[cov.status == "ok"].iterrows():
        assert r.provider in ("yahoo", "stooq", "alphavantage") and r.n_rows > 0
    audit = pd.read_csv(config.PRICES_DIR / "coverage_audit.csv")
    uni = pd.read_csv(config.UNIVERSE_CSV)
    assert set(audit.deal_id) == set(uni.deal_id)          # no deal silently dropped
    # a deal with unusable target legs must carry an explicit reason
    assert (audit.loc[~audit.usable_for_spread, "exclusion_reasons"].fillna("") != "").all()
