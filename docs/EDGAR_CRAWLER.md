# SEC EDGAR full-universe M&A deal crawler

Discovers candidate M&A deals across all of EDGAR, extracts what can be parsed reliably, and writes a
review-ready CSV in the `deal_universe.csv` schema. **Every label it produces is inferred and unverified.**
Code: `marvell_arb/sources/edgar_crawler.py` (engine), `scripts/20_edgar_crawl.py` (CLI),
`scripts/21_merge_candidates_into_universe.py` (review/merge helper). Reuses `io_utils.ThrottledSession`
(throttle + on-disk cache; extended with configurable retry statuses, Retry-After, Range-aware cache keys),
`sources/edgar.py` (name normalisation/similarity, CIK padding) and `schemas.py` (new schemas
`edgar_candidate_deals`, `edgar_filing_ledger`, `edgar_exclusion_ledger`).

## Run it (on your own machine)
```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
export SEC_USER_AGENT="MyFirm/Research jane.doe@myfirm.com"     # REQUIRED, your real company/name + email
python scripts/20_edgar_crawl.py --start 2001-01-01 --end $(date +%F)
```
The SEC requires a declared User-Agent identifying you ("Company/Name contact@email.com"). There is no
default: the crawler exits with code 2 and a message if `SEC_USER_AGENT` / `--user-agent` is unset or looks
like a placeholder (`example.com`, no email). The UA is never written to outputs, logs or the repo.

Useful flags: `--start/--end`, `--forms ...`, `--out PATH`, `--user-agent`, `--max-filings N` (smoke run),
`--resume/--no-resume` (default resume), `--cache-dir`, `--work-dir`, `--rps` (default 4, hard cap 8),
`--8k-mode corroborated|all|none`, `--no-efts`, `--include-amendments`.
Smoke test (about a minute): `python scripts/20_edgar_crawl.py --start 2024-02-01 --end 2024-02-29 --forms "SC TO-T" "SC 14D9" 425 25 --max-filings 20 --no-efts --out /tmp/smoke/c.csv --work-dir /tmp/smoke/w`

A full 2001-today run is long (hundreds of thousands of index rows; tens of thousands of filing fetches at
<= 4 req/s: expect many hours). Run it in chunks (e.g. year by year) or leave it running: it is
checkpointed, and Ctrl-C / crashes / blocks are safe to resume by re-running the same command.
Exit codes: 0 ok, 2 no User-Agent, 3 aborted by the SEC-block circuit breaker (progress kept).

## Architecture
1. **Full-index crawl.** For each quarter in range: `.../full-index/{Y}/QTR{q}/master.idx`
   (`CIK|Company|Form|Date|Filename`), filtered to the target forms and date range, saved to
   `<work-dir>/index/{Y}Q{q}.csv` with a done-marker in `<work-dir>/state/`. The index is not stored in the HTTP
   cache (about 50 MB each); the marker is the checkpoint. The current quarter is marked incomplete and refreshed on re-run.
   SC TO-T / SC 14D9 / 425 appear once per party (subject and filer CIK), which already yields the counterparty pair.
2. **EFTS full-text search** (`efts.sec.gov/LATEST/search-index`): monthly windows x configurable queries
   (`config.EFTS_QUERIES`, e.g. `"agreement and plan of merger"`), paginated, auto-bisected if a window hits
   the 10,000-hit cap, one done-marker per window. **EFTS only covers 2001 onward**; the index path has no such limit
   (but pre-2001 text is mostly non-HTML and Items/terms parse far worse). EFTS-matched 8-Ks bypass the 8-K gate below.
3. **Target forms** (`config.CRAWL_FORMS`): announcement/terms `8-K` (Item 1.01 entry / 1.02 termination), `DEFM14A`,
   `PREM14A`, `DEFA14A`, `SC TO-T`, `SC TO-I` (ledger only: issuer self-tenders are excluded), `SC 14D9`, `S-4`, `425`;
   resolution `25`, `25-NSE`, `15-12B`, `15-12G`.
4. **Fetch selection (cost control).** Per accession, first only the SGML header is read (HTTP Range, 8 KB: form,
   accepted time, 8-K item labels mapped to codes, FILER/SUBJECT COMPANY/FILED BY parties with CIKs), then the first
   ~192 KB of body only when needed (8-K only if Item 1.01/1.02; one 425 body per party pair). Resolution forms are never
   fetched (index row = CIK + date). `8-K`/`DEFA14A` are far too numerous (tens of thousands/year, mostly non-M&A), so in
   the default `--8k-mode corroborated` they are fetched only for CIKs that also show a deal-signal form (425, SC TO-T,
   SC 14D9, DEFM14A, PREM14A, S-4) within -14/+540 days, or if EFTS matched them. `--8k-mode all` is exhaustive but
   multiplies runtime. If a `.txt` 502s persistently (very large submissions) the `-index-headers.html` header is used.
5. **Extraction (conservative; blank when unsure).** Parties: SC TO-T header roles (subject = target, filed-by = acquirer);
   "(the "Parent")/(the "Company")" defined terms, accepted only if one name validates against a header party; "by and
   among A, B and C" with exactly two non-merger-sub names resolved by the filer's role (DEFM14A/PREM14A/14D9 filer = target,
   S-4 registrant = acquirer); 425 header roles (direction flagged unverified; can be reversed in mergers of equals).
   Terms: `$X per share` / `Exchange Ratio ... 0.xxx`, par-value matches ignored, **accepted only if exactly one distinct
   value matches**; consideration type only from accepted values. 8-Ks pre 2004-08-23 have no Item 1.01: they need
   merger language in the text. Tickers are never filled (current ticker maps are wrong for historical deals).
6. **Deal assembly.** Filings are chained into a deal by target CIK/name and a 540-day gap; filer-only filings attach by CIK.
   Filings with no extractable counterparty go to the exclusion ledger (never guessed). `announce_date` = earliest filing date in
   the group (`first_accepted_at` keeps the acceptance timestamp). Outcome *signal*: Form 25/25-NSE/15-12B on the target
   within 730 days after announcement => `completed`; 8-K Item 1.02 with merger language by a party => `terminated`; both =>
   blank (conflict); neither => `active` if announced within a year of `--end`, else blank (`no_resolution_signal_stale`).
   Form 25 also covers non-merger delistings and 1.02 covers non-merger agreements: hence "unverified".
   `extraction_confidence` (high/medium/low) is a heuristic score of method reliability, term presence and form corroboration.

## Outputs (`--out`, default `data/processed/`)
* `edgar_candidate_deals.csv`: first 17 columns identical to `deal_universe.csv`, then `acquirer_cik, target_cik,
  source_accessions, source_forms, source_urls, first_accepted_at, outcome_signal, extraction_confidence, party_method,
  discovery_paths, review_decision`. `verification_status` is always `inferred_unverified`.
* `edgar_filing_ledger.csv`: every filing seen (form/date/CIK/URL/items/source) with `fetch_status`
  (`fetched`, `index_only`, `gated_skipped`, `not_fetched_limit`, `failed_http_*`).
* `edgar_exclusion_ledger.csv`: excluded filings with reason (`counterparty_not_extractable`,
  `8k_not_merger_item_or_language`, `issuer_self_tender_not_ma`, ...) and failures (index/EFTS/filing requests).
* Work dir `data/edgar_crawl/` (gitignored): `index/`, `efts/`, `parsed/` (per-accession parse cache, keyed by
  `PARSER_VERSION`), `state/` (done-markers). HTTP cache: `data/cache/sec/` (gitignored).

## SEC fair-access compliance
Declared User-Agent (mandatory, yours); default 4 req/s, hard cap 8 (SEC ceiling is 10/s; the throttle is global across
index, EFTS and filings); retries with exponential backoff (up to 60 s, honours `Retry-After`) on 403/429/5xx;
5 consecutive 403/429 failures abort the crawl (circuit breaker) instead of hammering: wait ~10 minutes, check your UA,
lower `--rps`, re-run. All fetched filing bytes are cached so re-runs cost no requests. Do not run several crawlers in
parallel from one IP. See https://www.sec.gov/os/webmaster-faq#developers.

## Verify-then-merge workflow
1. `python scripts/21_merge_candidates_into_universe.py --summary` (counts, confidence, missing fields).
2. Open `edgar_candidate_deals.csv`; for each deal worth keeping, open `source_urls`, confirm parties, announce date, terms
   and outcome/resolution date against the filings (and a press release/merger agreement for terms), fix/fill blank fields
   (`consideration_type`, `outcome`, `resolution_date`, `target_public`, tickers, `currency`), set `review_decision=accept`
   (or `reject`).
3. `python scripts/21_merge_candidates_into_universe.py --attest-verified` writes `data/processed/deal_universe_staged.csv`
   = curated universe + accepted rows (`verification_status=verified_sec_filing`). Rows with missing required fields or that
   duplicate an existing deal (same id, or similar target within 45 days) are skipped and listed. It validates against the
   `deal_universe` schema and **never modifies** `data/deal_universe.csv`.
4. Diff the staged file, then promote by hand: `cp data/processed/deal_universe_staged.csv data/deal_universe.csv`.
   Without `--attest-verified` the script refuses.

## Known limitations
* EFTS covers 2001+ only; before 2001 only the index path works and parsing is weak.
* Parsing is best-effort. Proxy statements and 8-Ks often use short defined names ("Harpoon", "Merck") that are not
  extracted, so many DEFM14A/8-K-only deals land in the exclusion ledger; SC TO-T and 425 header roles give the best coverage.
  Expect missing terms; ambiguous values (several `$/share` figures, CVRs, election structures) are deliberately left blank.
* Default `corroborated` 8-K mode can miss deals whose only EDGAR trace is an 8-K (e.g. private-target asset deals not hit by
  EFTS). `--8k-mode all` closes this at large runtime cost. Pre-2004-08 8-Ks have no item codes.
* Outcome labels are inferred (Form 25 / 1.02 heuristics, 425 direction) and unverified; a withdrawn bid or a deal
  closed by a different filer entity can be mislabelled or left blank. Mergers of equals can have acquirer/target swapped.
* Deal grouping by target CIK/name can split a deal whose target is renamed, or merge a re-bid within 540 days.
* No tickers, no prices. Delisted-price backfill remains gated by the price provider (Alpha Vantage/Yahoo coverage), so
  verified deals may still lack usable price series; check `scripts/06_coverage_audit.py` after merging.
* `master.idx` for the current quarter lags by a day; foreign-private-issuer forms (F-4, 20-F, CB) are out of scope by default
  (add with `--forms`; party extraction for them is untested).
