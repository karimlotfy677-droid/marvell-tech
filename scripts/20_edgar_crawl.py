#!/usr/bin/env python3
"""SEC EDGAR full-universe M&A deal crawler (see docs/EDGAR_CRAWLER.md).

    export SEC_USER_AGENT="MyFirm/Research jane.doe@myfirm.com"   # REQUIRED, your real contact
    python scripts/20_edgar_crawl.py --start 2001-01-01 --end 2026-12-01

Resumable: re-running the same command skips finished quarters/windows and cached filings.
"""
import argparse, logging, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datetime import date
from marvell_arb import config
from marvell_arb.io_utils import write_csv
from marvell_arb.sources import edgar_crawler as ec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=config.UNIVERSE_START, help="YYYY-MM-DD (default 2001-01-01)")
    ap.add_argument("--end", default=date.today().isoformat(), help="YYYY-MM-DD (default today)")
    ap.add_argument("--forms", nargs="+", default=config.CRAWL_FORMS, help="form types to crawl")
    ap.add_argument("--out", type=Path, default=config.CANDIDATES_CSV, help="candidate deals CSV (ledgers written beside it)")
    ap.add_argument("--user-agent", default=None, help='"Company/Name contact@email.com" (or env SEC_USER_AGENT)')
    ap.add_argument("--max-filings", type=int, default=None, help="cap filings fetched this run (smoke test)")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="reuse done-markers/parsed cache (default on)")
    ap.add_argument("--cache-dir", type=Path, default=config.CACHE / "sec", help="HTTP response cache dir")
    ap.add_argument("--work-dir", type=Path, default=config.EDGAR_CRAWL_DIR, help="checkpoint dir (index/efts/parsed/state)")
    ap.add_argument("--rps", type=float, default=config.CRAWL_DEFAULT_RPS, help=f"requests/sec (capped at {config.CRAWL_MAX_RPS_CAP})")
    ap.add_argument("--8k-mode", dest="k_mode", choices=["corroborated", "all", "none"], default="corroborated",
                    help="which 8-Ks to fetch: only those corroborated by other deal forms/EFTS (default), all, or none")
    ap.add_argument("--no-efts", action="store_true", help="skip the EFTS full-text path")
    ap.add_argument("--no-index", action="store_true", help="(reserved) EFTS only is not supported; use --forms to narrow")
    ap.add_argument("--include-amendments", action="store_true", help="also crawl /A variants")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        ua = ec.resolve_user_agent(a.user_agent)
    except ec.MissingUserAgent as e:
        print(f"ERROR: {e}", file=sys.stderr); return 2
    sess = ec.make_session(ua, a.rps, a.cache_dir)
    crawler = ec.EdgarCrawler(sess, a.work_dir, a.forms, a.start, a.end, a.max_filings, a.k_mode,
                              efts=not a.no_efts, resume=a.resume, include_amendments=a.include_amendments)
    print(f"crawl {a.start}..{a.end} forms={a.forms} rps<={min(a.rps, config.CRAWL_MAX_RPS_CAP)} (UA declared, not printed)")
    try:
        res = crawler.run()
    except ec.CrawlBlocked as e:
        print(f"ABORTED (progress is checkpointed; re-run to resume): {e}", file=sys.stderr); return 3
    out = a.out
    cands = res["candidates"]
    write_csv(cands, out, "edgar_candidate_deals")
    write_csv(res["filing_ledger"], out.parent / "edgar_filing_ledger.csv", "edgar_filing_ledger")
    write_csv(res["exclusions"], out.parent / "edgar_exclusion_ledger.csv", "edgar_exclusion_ledger")
    s = res["stats"]
    print("\n==== summary ====")
    print(f"index rows (target forms): {s['index_rows']}  EFTS filing hits: {s['efts_hits']}")
    print(f"quarters fetched: {s['quarters_done']}  skipped (resume): {s['quarters_skipped_resume']}")
    print(f"filings fetched: {s['fetched']}  from cache: {s['from_cache']}  parsed reused: {s['parsed_reused']}  "
          f"failed: {s['fetch_failed']}  8-K/DEFA14A gated-skipped: {s['gated_skipped']}")
    print(f"filings in ledger: {len(res['filing_ledger'])}  exclusions/failures: {len(res['exclusions'])}")
    print(f"CANDIDATE DEALS: {len(cands)}" + (f"  confidence: {cands.extraction_confidence.value_counts().to_dict()}" if len(cands) else ""))
    print(f"wrote {out}\nNEXT: review, then scripts/21_merge_candidates_into_universe.py (see docs/EDGAR_CRAWLER.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
