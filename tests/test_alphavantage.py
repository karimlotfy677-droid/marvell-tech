import subprocess, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd, pytest
from marvell_arb import config
from marvell_arb.sources import alphavantage as av

CSV = (b"timestamp,open,high,low,close,volume\n2023-10-13,94.42,94.42,94.42,94.42,1\n"
       b"2023-10-12,94.48,94.54,94.305,94.42,7323451\n2023-10-11,10,9,11,10,5\n")   # last bar: high<low


def test_parse_sorted_blank_adj_and_bad_ohlc_dropped():
    df = av.parse_csv(CSV, "ZZZ")
    assert list(df.date) == ["2023-10-12", "2023-10-13"]
    assert df.attrs["dropped_bad_ohlc"] == 1                      # dropped, never repaired
    assert df.adj_close.isna().all() and df.dividends.isna().all()  # missing != 0


def test_premium_and_ratelimit_are_distinct_errors_and_redacted():
    with pytest.raises(av.AlphaVantagePremium):
        av.parse_csv(b'{"Information": "outputsize=full is a premium feature"}', "X")
    with pytest.raises(av.AlphaVantageRateLimited) as e:
        av.parse_csv(b'{"Information": "We have detected your API key as ABCDEFGH12345678 and our standard '
                     b'API rate limit is 25 requests per day."}', "X")
    assert "ABCDEFGH12345678" not in av.redact(str(e.value))
    assert "ABCDEFGH12345678" not in str(e.value)


def test_empty_json_is_no_rows():
    assert av.parse_csv(b"{}", "X").empty


def test_secret_not_tracked_and_ignored():
    root = config.ROOT
    key_file = root / ".secrets" / "alphavantage.key"
    tracked = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True).stdout.split("\n")
    assert not any(t.startswith(".secrets") for t in tracked)
    if key_file.exists():
        key = key_file.read_text().strip()
        for t in filter(None, tracked):
            p = root / t
            if p.is_file() and p.stat().st_size < 5_000_000:
                assert key.encode() not in p.read_bytes(), f"API key found in tracked file {t}"
        assert subprocess.run(["git", "check-ignore", "-q", str(key_file)], cwd=root).returncode == 0


def test_rate_limited_is_not_no_data_and_av_series_partial_flagged():
    cov = pd.read_csv(config.PRICE_COVERAGE_CSV)
    assert not ((cov.status == "no_data") & cov.detail.fillna("").str.contains("RATE_LIMITED")).any()
    audit = pd.read_csv(config.PRICES_DIR / "coverage_audit.csv")
    assert "target_window_coverage_pct" in audit.columns
