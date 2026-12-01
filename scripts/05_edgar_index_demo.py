#!/usr/bin/env python3
"""Proof that EDGAR discovery works for Marvell-Lumentum.

Pulls (1) per-issuer submissions history and (2) the 2026 Q4 quarterly full-index for MRVL
and LITE, keeps merger-type forms (8-K, 425, S-4, DEFM14A, 14D9/TO ...), cross-checks the two
discovery paths and writes data/edgar/mrvl_lite_filing_index.csv (+ a per-form summary).
No filing is classified here; keyword/form match only nominates candidates (spec s3.3).
"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from marvell_arb import config
from marvell_arb.io_utils import write_csv
from marvell_arb.sources.edgar import EdgarClient

MRVL, LITE = "0001835632", "0001633978"
START = "2026-09-01"
ec = EdgarClient()
sub = pd.concat([ec.filings_from_submissions(c, forms=config.MERGER_FORMS, start=START) for c in (MRVL, LITE)],
                ignore_index=True)
idx = ec.discover(2026, 4, forms=config.MERGER_FORMS, ciks=[MRVL, LITE])
print(f"submissions API: {len(sub)} merger-form filings since {START}")
print(f"full-index 2026 QTR4 (to date): {len(idx)} merger-form filings")
both = set(zip(sub.accession_number, sub.cik)) & set(zip(idx.accession_number, idx.cik))
sub_q4 = sub[sub.filing_date >= "2026-10-01"]
missing = set(zip(sub_q4.accession_number, sub_q4.cik)) - set(zip(idx.accession_number, idx.cik))
print(f"overlap={len(both)}; in submissions(Q4) but not full-index={len(missing)} "
      "(index is rebuilt nightly, so the most recent day(s) may lag)")
sub = sub.sort_values(["filing_date", "accepted_at"]).reset_index(drop=True)
write_csv(sub, config.EDGAR_DIR / "mrvl_lite_filing_index.csv", "edgar_filing_index")
print(sub.groupby(["cik", "company_name", "form"]).size().to_string())
print("\nEarliest deal-related filings (announcement):")
print(sub[sub.filing_date <= "2026-11-02"].tail(8)[["cik", "form", "filing_date", "accepted_at", "accession_number", "items"]].to_string())
for f in ("DEFM14A", "S-4", "S-4/A", "PREM14A"):
    n = (sub.form == f).sum()
    print(f"{f}: {n} filings found" + ("" if n else "  (not yet filed as of data cutoff)"))
