#!/usr/bin/env python3
"""Resolve acquirer/target CIKs for every deal -> data/reference/deal_party_cik.csv."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from marvell_arb import config, universe
from marvell_arb.io_utils import write_csv, utcnow_iso
from marvell_arb.sources.edgar import EdgarClient

u = universe.load_universe()
ec = EdgarClient()
tk = ec.company_tickers()
today = utcnow_iso()[:10]
rows = []
for _, d in u.iterrows():
    for role in ("acquirer", "target"):
        name, tkr = d[f"{role}_name"], d[f"{role}_ticker"]
        base = dict(deal_id=d.deal_id, role=role, name=name, ticker=tkr, mapping_as_of=today)
        if role == "target" and d.target_public == "false":
            rows.append({**base, "cik": None, "status": "not_applicable", "method": None,
                         "matched_sec_name": None, "name_similarity": None,
                         "notes": "private/subsidiary target; no listed security"})
            continue
        if role == "acquirer" and pd.isna(tkr) and "Musk" in name:
            rows.append({**base, "cik": None, "status": "not_applicable", "method": None,
                         "matched_sec_name": None, "name_similarity": None,
                         "notes": "individual buyer; SEC filer identity (X Holdings) not an issuer"})
            continue
        r = ec.resolve_party(name, None if pd.isna(tkr) else tkr, tk)
        rows.append({**base, **r})
        print(f"{d.deal_id:18s} {role:8s} {str(tkr):7s} {r['status']:22s} {r['cik']} {r['matched_sec_name']}", flush=True)
df = pd.DataFrame(rows)
write_csv(df, config.CIK_CSV, "deal_party_cik")
print(df.status.value_counts().to_string())
print("wrote", config.CIK_CSV)
