#!/usr/bin/env python3
"""Review + merge VERIFIED EDGAR candidates into a STAGING copy of the deal universe.

Never overwrites data/deal_universe.csv. Workflow (details: docs/EDGAR_CRAWLER.md):
  1. python scripts/21_merge_candidates_into_universe.py --summary         # triage the candidates
  2. Open data/processed/edgar_candidate_deals.csv, check each deal you want against the filings in
     `source_urls`, correct/fill fields (consideration_type, outcome, resolution_date, target_public,
     prices, tickers) and set review_decision = accept (or reject).
  3. python scripts/21_merge_candidates_into_universe.py --attest-verified   # writes the staging file
  4. Inspect data/processed/deal_universe_staged.csv; if happy: cp it over data/deal_universe.csv
"""
import argparse, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datetime import date
import pandas as pd
from marvell_arb import config
from marvell_arb.io_utils import write_csv
from marvell_arb.schemas import columns, validate_df
from marvell_arb.sources.edgar import norm_name, name_similarity

STAGED = config.DATA / "processed" / "deal_universe_staged.csv"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, default=config.CANDIDATES_CSV)
    ap.add_argument("--universe", type=Path, default=config.UNIVERSE_CSV)
    ap.add_argument("--staging", type=Path, default=STAGED)
    ap.add_argument("--summary", action="store_true", help="print triage summary and exit")
    ap.add_argument("--attest-verified", action="store_true",
                    help="you confirm every review_decision=accept row was checked against the SEC filings; "
                         "rows are then written with verification_status=verified_sec_filing")
    a = ap.parse_args(argv)
    cand = pd.read_csv(a.candidates, dtype=str, keep_default_na=False, na_values=[""])
    if a.summary:
        print(f"{len(cand)} candidates; confidence: {cand.extraction_confidence.value_counts().to_dict()}")
        print("outcome signal:", cand.outcome_signal.value_counts().to_dict())
        print("review_decision:", cand.review_decision.fillna("(blank)").value_counts().to_dict())
        miss = cand[["consideration_type", "outcome", "target_public"]].isna().sum().to_dict()
        print("missing fields needing manual completion:", miss)
        return 0
    uni = pd.read_csv(a.universe, dtype=str, keep_default_na=False, na_values=[""])
    acc = cand[cand.review_decision.fillna("").str.lower() == "accept"].copy()
    if acc.empty:
        print("No rows with review_decision=accept. Nothing staged."); return 1
    if not a.attest_verified:
        print("Refusing: deal_universe.csv only allows 'verified_sec_filing' for filing-checked rows. Re-run with "
              "--attest-verified after you personally verified the accepted rows.", file=sys.stderr); return 2
    ucols = columns("deal_universe")
    ok, problems = [], []
    for _, r in acc.iterrows():
        r = r.copy(); r["verification_status"] = "verified_sec_filing"
        miss = [c for c in ("consideration_type", "outcome", "target_public") if pd.isna(r[c])]
        if r["outcome"] in ("completed", "terminated", "withdrawn") and pd.isna(r["resolution_date"]):
            miss.append("resolution_date")
        dup = uni[(uni.deal_id == r.deal_id)]
        if len(dup) == 0:
            ann = pd.to_datetime(r.announce_date)
            near = uni[(pd.to_datetime(uni.announce_date, errors="coerce") - ann).abs() <= pd.Timedelta(days=45)]
            dup = near[[name_similarity(r.target_name, t) >= 0.9 for t in near.target_name]]
        if miss:
            problems.append((r.deal_id, f"missing required fields {miss}: fill them in the candidates CSV"))
        elif len(dup):
            problems.append((r.deal_id, f"duplicates existing universe row {dup.iloc[0].deal_id}"))
        else:
            ok.append(r[ucols])
    for d, why in problems:
        print(f"SKIP {d}: {why}")
    new = pd.DataFrame(ok, columns=ucols)
    staged = pd.concat([uni[ucols], new], ignore_index=True)
    errs = validate_df(staged, "deal_universe")
    if errs:
        print("Staged universe FAILS schema validation:\n  " + "\n  ".join(errs), file=sys.stderr); return 3
    a.staging.parent.mkdir(parents=True, exist_ok=True)
    write_csv(staged, a.staging, "deal_universe")
    print(f"staged {len(new)} new deals ({len(problems)} skipped) -> {a.staging}\n"
          f"existing rows: {len(uni)}  staged total: {len(staged)}\n"
          f"Review with:  diff <(cut -d, -f1 {a.universe}) <(cut -d, -f1 {a.staging})\n"
          f"Promote (manually, when satisfied):  cp {a.staging} {a.universe}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
