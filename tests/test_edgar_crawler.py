import subprocess, sys, json; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd, pytest
from marvell_arb import config
from marvell_arb.io_utils import write_csv, ThrottledSession
from marvell_arb.schemas import columns, validate_df
from marvell_arb.sources import edgar_crawler as ec

FX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parent.parent
rd = lambda n: (FX / n).read_text()


def test_master_idx_parser_real_sample():
    df = ec.parse_master_idx(rd("master_idx_sample.txt"))
    assert len(df) == 6
    r = df[df.form == "25-NSE"].iloc[0]
    assert (r.cik, r.filing_date, r.accession_number) == ("0001042074", "2024-03-22", "0001354457-24-000200")
    # same accession appears once per party (subject + filer): both CIKs kept
    assert set(df[df.accession_number == "0001104659-24-026741"].cik) == {"0001042074", "0000882095"}
    assert ec.parse_master_idx("junk\nno separator").empty


def test_quarters():
    assert ec.quarters_between("2023-11-15", "2024-04-02") == [(2023, 4), (2024, 1), (2024, 2)]
    assert ec.quarter_bounds(2023, 4) == ("2023-10-01", "2023-12-31")


def test_8k_item_code_detection():
    mr = ec.parse_sgml_header(rd("sgml_8k_marvell_item101.txt"))
    assert mr["form"] == "8-K" and mr["items"] == ["1.01", "9.01"] and mr["filing_date"] == "2026-11-02"
    assert mr["parties"][0]["cik"] == "0001835632"
    ad = ec.parse_sgml_header(rd("sgml_8k_adobe_item102.txt"))
    assert ad["items"] == ["1.01", "1.02", "8.01", "9.01"]
    rec = ec.build_record(dict(cik="0000796343", form="8-K", filing_date="2023-12-18", accession_number="0000796343-23-000254",
                               url="u", source="t"), ad, "Adobe and Figma terminated the Agreement and Plan of Merger.")
    assert ec.classify_8k(rec) == "terminate"
    rec2 = ec.build_record(dict(cik="0000796343", form="8-K", filing_date="2023-12-18", accession_number="0000796343-23-000254",
                                url="u", source="t"), ad, "Results of a credit facility amendment.")
    assert ec.classify_8k(rec2) is None            # no merger language => not a deal signal


def test_terms_extraction_conservative():
    t = ec.extract_terms(rd("sc_to_t_body_excerpt_gilead_cymabay.txt"))
    assert t["cash_per_share"] == 32.5 and t["consideration_type"] == "cash" and t["exchange_ratio"] is None   # par value $0.0001 ignored
    amb = ec.extract_terms("holders receive $10.00 per share or $12.50 per share depending on election")
    assert amb["cash_per_share"] is None and amb["consideration_type"] is None and amb["notes"]   # ambiguous => blank
    assert ec.extract_terms("nothing here")["consideration_type"] is None
    mixed = ec.extract_terms("each share converts into $16.73 in cash per share and the Exchange Ratio of 0.979 shares")
    assert mixed["consideration_type"] == "mixed" and mixed["exchange_ratio"] == 0.979


def _gilead_records():
    hdr = ec.parse_sgml_header(rd("sc_to_t_header_gilead_cymabay.txt"))
    row = dict(cik="0001042074", ciks=["0001042074", "0000882095"], form="SC TO-T", filing_date="2024-02-23",
               accession_number="0001104659-24-026741", url="https://www.sec.gov/Archives/edgar/data/1042074/0001104659-24-026741.txt",
               source="master.idx:2024Q1", fetch_status="fetched")
    to = ec.build_record(row, hdr, rd("sc_to_t_body_excerpt_gilead_cymabay.txt"))
    f25 = ec.build_record(dict(cik="0001042074", ciks=["0001042074"], form="25-NSE", filing_date="2024-03-22",
                               accession_number="0001354457-24-000200", url="u25", source="master.idx:2024Q1",
                               fetch_status="index_only"), None, None)
    return to, f25


def test_candidate_assembly_on_real_fixtures():
    to, f25 = _gilead_records()
    df, excl = ec.assemble_deals([to, f25], end_date="2024-12-01")
    assert len(df) == 1
    d = df.iloc[0]
    assert d.acquirer_name == "GILEAD SCIENCES, INC." and d.target_name == "CymaBay Therapeutics, Inc."
    assert d.target_cik == "0001042074" and d.acquirer_cik == "0000882095"
    assert d.announce_date == "2024-02-23" and d.cash_per_share == 32.5 and d.consideration_type == "cash"
    assert d.outcome == "completed" and d.resolution_date == "2024-03-22"          # Form 25-NSE after announce => signal
    assert d.verification_status == "inferred_unverified" and "form_25-NSE_after_announce" in d.outcome_signal
    assert pd.isna(d.acquirer_ticker) and pd.isna(d.target_ticker)                 # never guessed
    assert "0001104659-24-026741" in d.source_accessions and "0001354457-24-000200" in d.source_accessions
    assert df.deal_id.is_unique


def test_assembly_without_resolution_and_with_unextractable_counterparty():
    to, _ = _gilead_records()
    df, _ = ec.assemble_deals([to], end_date="2024-06-01")
    assert df.iloc[0].outcome == "active" and pd.isna(df.iloc[0].resolution_date)
    df, _ = ec.assemble_deals([to], end_date="2027-01-01")          # stale: no label invented
    assert pd.isna(df.iloc[0].outcome) and "stale" in df.iloc[0].outcome_signal
    ad = ec.parse_sgml_header(rd("sgml_8k_marvell_item101.txt"))
    k = ec.build_record(dict(cik="0001835632", form="8-K", filing_date="2026-11-02", accession_number="0001193125-26-442717",
                             url="u", source="x", fetch_status="fetched"), ad, "Agreement and Plan of Merger entered into")
    df, excl = ec.assemble_deals([k], end_date="2026-12-01")
    assert df.empty and excl[0]["reason"] == "counterparty_not_extractable"      # missing => excluded, not guessed


def test_termination_signal_and_conflict():
    to, f25 = _gilead_records()
    ad = ec.parse_sgml_header(rd("sgml_8k_adobe_item102.txt"))
    t = ec.build_record(dict(cik="0001042074", ciks=["0001042074"], form="8-K", filing_date="2024-03-01",
                             accession_number="0000796343-23-000254", url="u", source="x", fetch_status="fetched"),
                        ad, "terminated the Agreement and Plan of Merger", )
    df, _ = ec.assemble_deals([to, t], "2024-12-01")
    assert df.iloc[0].outcome == "terminated" and df.iloc[0].resolution_date == "2024-03-01"
    df, _ = ec.assemble_deals([to, t, f25], "2024-12-01")
    assert pd.isna(df.iloc[0].outcome) and "conflict" in df.iloc[0].outcome_signal


def test_output_csv_schema_compliance(tmp_path):
    to, f25 = _gilead_records()
    df, _ = ec.assemble_deals([to, f25], "2024-12-01")
    assert columns("edgar_candidate_deals")[:17] == columns("deal_universe")   # feeds pipeline directly
    p = write_csv(df, tmp_path / "c.csv", "edgar_candidate_deals")
    back = pd.read_csv(p, dtype=str, keep_default_na=False, na_values=[""])
    assert validate_df(back, "edgar_candidate_deals") == []
    assert list(back.columns[:17]) == columns("deal_universe")
    assert set(back.verification_status) == {"inferred_unverified"}


def test_user_agent_required(monkeypatch):
    for bad in (None, "", "no-contact-here", "Firm contact@example.com", "x@y.com"):
        with pytest.raises(ec.MissingUserAgent):
            ec.resolve_user_agent(bad, env={})
    assert ec.resolve_user_agent(None, env={"SEC_USER_AGENT": "MyFirm/Research jane@myfirm.com"})
    assert ec.resolve_user_agent("A/B a@b.io", env={}) == "A/B a@b.io"


def test_cli_refuses_without_user_agent(tmp_path):
    env = {"PATH": "/usr/bin:/bin"}   # no SEC_USER_AGENT
    r = subprocess.run([sys.executable, str(ROOT / "scripts/20_edgar_crawl.py"), "--out", str(tmp_path / "o.csv"),
                        "--work-dir", str(tmp_path / "w")], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "SEC_USER_AGENT" in r.stderr
    assert not (tmp_path / "w").exists()          # no network/work done before the UA check


def test_rate_limit_is_capped():
    s = ec.make_session("A/B a@b.io", rps=100, cache_dir=Path("/tmp/_ua_test_cache"))
    assert s.min_interval >= 1 / config.CRAWL_MAX_RPS_CAP and 403 in s.retry_statuses


def test_resume_skips_done_quarter_without_network(tmp_path):
    class Boom(ThrottledSession):
        def get(self, *a, **k): raise AssertionError("network used on resume")
    work = tmp_path / "w"; (work / "index").mkdir(parents=True); (work / "state").mkdir()
    pd.DataFrame([dict(cik="0001042074", company_name="X", form="425", filing_date="2024-01-05",
                       accession_number="0001104659-24-000001", file_name="edgar/data/1/0001104659-24-000001.txt",
                       source="master.idx:2024Q1", retrieved_at="2024-04-01T00:00:00Z")]).to_csv(work / "index/2024Q1.csv", index=False)
    (work / "state/index_2024Q1.done").write_text(json.dumps({"complete": True}))
    c = ec.EdgarCrawler(Boom("A/B a@b.io", 4), work, start="2024-01-01", end="2024-03-31", efts=False)
    df = c.crawl_index()
    assert len(df) == 1 and c.stats["quarters_skipped_resume"] == 1


def test_merge_script_never_touches_universe(tmp_path):
    to, f25 = _gilead_records()
    df, _ = ec.assemble_deals([to, f25], "2024-12-01")
    df["review_decision"] = "accept"
    cand = tmp_path / "c.csv"; write_csv(df, cand, "edgar_candidate_deals")
    uni = config.UNIVERSE_CSV; before = uni.read_bytes()
    base = [sys.executable, str(ROOT / "scripts/21_merge_candidates_into_universe.py"), "--candidates", str(cand), "--staging", str(tmp_path / "s.csv")]
    r = subprocess.run(base, capture_output=True, text=True)
    assert r.returncode == 2                                                   # needs explicit attestation
    r = subprocess.run(base + ["--attest-verified"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    staged = pd.read_csv(tmp_path / "s.csv", dtype=str)
    assert "EDGAR_0001042074_20240223" in set(staged.deal_id) and validate_df(staged, "deal_universe") == []
    assert uni.read_bytes() == before
