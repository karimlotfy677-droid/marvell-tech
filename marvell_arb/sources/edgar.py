"""SEC EDGAR access: CIK resolution, quarterly full-index discovery, submissions API.

Fair-access: descriptive User-Agent (config.SEC_USER_AGENT), <=5 req/s (SEC cap is 10),
on-disk caching, bounded backoff. See io_utils.ThrottledSession.

IMPORTANT identity caveat: company_tickers.json is the CURRENT ticker->CIK map. It says
nothing about who held a ticker on a past date (tickers are reused). `resolve_party`
therefore cross-checks names and flags disagreement instead of trusting a ticker.
"""
from __future__ import annotations
import gzip, io, json, re, difflib
import xml.etree.ElementTree as ET
from datetime import datetime
import pandas as pd

from .. import config
from ..io_utils import sec_session, ThrottledSession, utcnow_iso
from ..schemas import columns


def pad_cik(cik) -> str:
    return str(int(cik)).zfill(10)


_SUFFIX = r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|nv|n v|sa|ag|holdings|holding|group|the|llc|lp|companies)\b"


def norm_name(s: str) -> str:
    s = re.sub(r"\(.*?\)", " ", s.lower())
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(_SUFFIX, " ", s)
    return re.sub(r"\s+", " ", s).strip()


_CANON = {"incorporated": "inc", "corporation": "corp", "company": "co", "limited": "ltd"}


def raw_name(s: str) -> str:
    """Legal-form-SENSITIVE canonical name: lowercase, drop state tags ('/DE'), punctuation and
    'the', map incorporated/corporation/company/limited to inc/corp/co/ltd. 'Inc' vs 'Ltd' or
    an added 'Holdings' still differ, which is what exposes successor registrants."""
    s = re.sub(r"/[a-z]{2}\b", " ", s.lower())
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    toks = [_CANON.get(t, t) for t in s.split() if t != "the"]
    return " ".join(toks)


def name_similarity(a: str, b: str) -> float:
    """Max of suffix-stripped and raw similarity-strictness: we report stripped-name
    similarity; callers wanting legal-form sensitivity use raw_similarity."""
    return round(difflib.SequenceMatcher(None, norm_name(a), norm_name(b)).ratio(), 3)


def raw_similarity(a: str, b: str) -> float:
    return round(difflib.SequenceMatcher(None, raw_name(a), raw_name(b)).ratio(), 3)


def _unesc(t: str) -> str:
    import html
    return html.unescape(t).strip()


class EdgarClient:
    def __init__(self, session: ThrottledSession | None = None):
        self.http = session or sec_session()

    # ---- identity ----------------------------------------------------------
    def company_tickers(self) -> pd.DataFrame:
        body, meta = self.http.get(f"{config.SEC_BASE}/files/company_tickers.json")
        d = json.loads(body)
        df = pd.DataFrame(d.values()).rename(columns={"cik_str": "cik", "title": "sec_title"})
        df["cik"] = df["cik"].map(pad_cik)
        df["ticker"] = df["ticker"].str.upper()
        return df

    def search_company_name(self, name: str) -> list[tuple[str, str]]:
        """EDGAR company browse (atom; PREFIX search on conformed name). Returns
        [(cik, conformed_name)]. A unique hit returns <company-info>; multiple hits return a
        list of entries. We try the full name, then the first two words, then the first word,
        and return ALL candidates; callers must validate by name similarity (never guess).
        Covers delisted registrants that company_tickers.json no longer lists."""
        from urllib.parse import quote_plus
        words = re.sub(r"[^A-Za-z0-9 ]", " ", name).split()
        queries = []
        for q in (" ".join(words), " ".join(words[:2]), words[0] if words else ""):
            if q and q not in queries:
                queries.append(q)
        found: dict[str, str] = {}
        for q in queries:
            url = (f"{config.SEC_BASE}/cgi-bin/browse-edgar?company={quote_plus(q)}&type=&dateb="
                   f"&owner=include&count=100&action=getcompany&output=atom")
            body, meta = self.http.get(url)
            if meta["status"] != 200:
                continue
            txt = body.decode("latin-1")
            m = re.search(r"<company-info>.*?<cik>(\d+)</cik>.*?<conformed-name>(.*?)</conformed-name>", txt, re.S)
            if m:
                found[pad_cik(m.group(1))] = _unesc(m.group(2))
            for cik, title in re.findall(r"<cik>(\d+)</cik>\s*<title>(.*?)</title>", txt, re.S):
                found.setdefault(pad_cik(cik), _unesc(title))
            if found and max(name_similarity(name, n) for n in found.values()) >= 0.85:
                break
        return list(found.items())

    def submissions(self, cik) -> dict:
        body, meta = self.http.get(f"{config.SEC_DATA_BASE}/submissions/CIK{pad_cik(cik)}.json")
        if meta["status"] != 200:
            raise RuntimeError(f"submissions {cik}: HTTP {meta['status']}")
        d = json.loads(body); d["_retrieved_at"] = meta["retrieved_at"]
        return d

    # ---- filings -----------------------------------------------------------
    def _submission_rows(self, cik: str, block: dict, name: str, retrieved_at: str) -> list[dict]:
        rows = []
        n = len(block.get("accessionNumber", []))
        for i in range(n):
            acc = block["accessionNumber"][i]
            acc_nd = acc.replace("-", "")
            doc = block["primaryDocument"][i] if block.get("primaryDocument") else ""
            acc_dt = block["acceptanceDateTime"][i] if block.get("acceptanceDateTime") else ""
            if acc_dt:  # SEC gives UTC with trailing Z (ms precision); normalise
                acc_dt = datetime.fromisoformat(acc_dt.replace("Z", "+00:00")).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append(dict(
                cik=cik, company_name=name, form=block["form"][i], filing_date=block["filingDate"][i],
                accepted_at=acc_dt or None, accession_number=acc, primary_document=doc or None,
                items=(block["items"][i] if block.get("items") else None) or None,
                url=f"{config.SEC_BASE}/Archives/edgar/data/{int(cik)}/{acc_nd}/{doc}" if doc else
                    f"{config.SEC_BASE}/Archives/edgar/data/{int(cik)}/{acc_nd}/",
                source="data.sec.gov/submissions", retrieved_at=retrieved_at))
        return rows

    def filings_from_submissions(self, cik, forms=None, start=None, end=None) -> pd.DataFrame:
        """All filings for one issuer (recent block + older-history files), filtered.
        `filing_date`/`accepted_at` are the public-availability timestamps (no look-ahead)."""
        cik = pad_cik(cik)
        sub = self.submissions(cik)
        rows = self._submission_rows(cik, sub["filings"]["recent"], sub["name"], sub["_retrieved_at"])
        for f in sub["filings"].get("files", []):   # older history (spec s3.1)
            body, meta = self.http.get(f"{config.SEC_DATA_BASE}/submissions/{f['name']}")
            if meta["status"] == 200:
                rows += self._submission_rows(cik, json.loads(body), sub["name"], meta["retrieved_at"])
        df = pd.DataFrame(rows, columns=columns("edgar_filing_index"))
        return self._filter(df, forms, start, end)

    @staticmethod
    def _filter(df, forms, start, end):
        if forms is not None:
            df = df[df["form"].isin(forms)]
        if start:
            df = df[df["filing_date"] >= start]
        if end:
            df = df[df["filing_date"] <= end]
        return df.sort_values(["filing_date", "accession_number"]).reset_index(drop=True)

    # ---- quarterly full-index discovery -----------------------------------
    def full_index_quarter(self, year: int, qtr: int) -> pd.DataFrame:
        """Parse EDGAR form.idx for a quarter (all registrants, all forms). The index has
        no acceptance timestamp: only filing_date. Current-quarter files are rebuilt
        nightly (incomplete for today)."""
        url = f"{config.SEC_BASE}/Archives/edgar/full-index/{year}/QTR{qtr}/form.gz"
        body, meta = self.http.get(url)
        if meta["status"] != 200:
            raise RuntimeError(f"full-index {year}Q{qtr}: HTTP {meta['status']}")
        text = gzip.decompress(body).decode("latin-1")
        lines = text.splitlines()
        hdr = next(i for i, l in enumerate(lines) if l.startswith("Form Type"))
        h = lines[hdr]
        c_name, c_cik, c_date, c_file = h.index("Company Name"), h.index("CIK"), h.index("Date Filed"), h.index("File Name")
        recs = []
        for l in lines[hdr + 2:]:
            if len(l) < c_file:
                continue
            fn = l[c_file:].strip()
            m = re.search(r"(\d{10}-\d{2}-\d{6})\.txt$", fn)
            if not m:
                continue
            recs.append((l[:c_name].strip(), l[c_name:c_cik].strip(), l[c_cik:c_date].strip(), l[c_date:c_file].strip(), m.group(1), fn))
        df = pd.DataFrame(recs, columns=["form", "company_name", "cik", "filing_date", "accession_number", "file_name"])
        df["cik"] = df["cik"].map(pad_cik)
        df.attrs["retrieved_at"] = meta["retrieved_at"]
        return df

    def discover(self, year: int, qtr: int, forms=None, ciks=None) -> pd.DataFrame:
        """Full-index discovery of candidate filings in a quarter, in edgar_filing_index schema."""
        raw = self.full_index_quarter(year, qtr)
        if forms is not None:
            raw = raw[raw["form"].isin(forms)]
        if ciks is not None:
            raw = raw[raw["cik"].isin([pad_cik(c) for c in ciks])]
        ra = raw.attrs.get("retrieved_at", utcnow_iso())
        out = pd.DataFrame({
            "cik": raw["cik"], "company_name": raw["company_name"], "form": raw["form"],
            "filing_date": raw["filing_date"], "accepted_at": None,
            "accession_number": raw["accession_number"], "primary_document": None, "items": None,
            "url": config.SEC_BASE + "/Archives/" + raw["file_name"], "source": f"full-index/{year}/QTR{qtr}/form.gz",
            "retrieved_at": ra})
        return out[columns("edgar_filing_index")].reset_index(drop=True)

    # ---- party resolution --------------------------------------------------
    def resolve_party(self, name: str, ticker: str | None, tickers_df: pd.DataFrame) -> dict:
        """Resolve one deal party to a CIK with validation (never infer from ticker alone).

        Candidates: (a) ticker -> CURRENT CIK via company_tickers.json; (b) best EDGAR
        company-name-search hit. `name_similarity` is the legal-form-sensitive canonical
        similarity (raw_similarity). Status rules:
          resolved               one CIK, similarity >= 0.90 (or both sources agree, >= 0.85)
          conflict_needs_review  sources disagree OR only a partial name match (0.6-0.9):
                                 typical of successor registrants / holding-company reorganisations /
                                 ticker reuse (e.g. XOM today = ExxonMobil Holdings Corp).
                                 The best candidate CIK is kept but MUST be verified at announce date.
          unresolved             nothing with similarity >= 0.6 (CIK left null)
        """
        cands = {}
        if ticker:
            hit = tickers_df[tickers_df["ticker"] == ticker.upper()]
            if len(hit):
                r = hit.iloc[0]
                cands["ticker"] = (r["cik"], r["sec_title"], raw_similarity(name, r["sec_title"]))
        hits = [(c, n, raw_similarity(name, n)) for c, n in self.search_company_name(name)]
        if hits:
            cands["name"] = max(hits, key=lambda v: v[2])
        good = {k: v for k, v in cands.items() if v[2] >= 0.6}
        if not good:
            note = "; ".join(f"{k}->{v[0]} '{v[1]}' sim={v[2]}" for k, v in cands.items())
            return dict(cik=None, status="unresolved", method=None, matched_sec_name=None,
                        name_similarity=max([v[2] for v in cands.values()], default=None),
                        notes=("rejected low-similarity candidates: " + note) if note else "no candidate found")
        ciks = {v[0] for v in good.values()}
        best = max(good.values(), key=lambda v: v[2])
        if len(ciks) == 1:
            agree = len(good) == 2
            if best[2] >= 0.90 or (agree and best[2] >= 0.85):
                m = "ticker_and_name_search_agree" if agree else (
                    "company_tickers_json_name_validated" if "ticker" in good else "edgar_company_search_name_validated")
                return dict(cik=best[0], status="resolved", method=m, matched_sec_name=best[1],
                            name_similarity=best[2], notes=None)
            return dict(cik=best[0], status="conflict_needs_review", method="partial_name_match",
                        matched_sec_name=best[1], name_similarity=best[2],
                        notes=f"only partial legal-name match to '{best[1]}'; possible successor registrant or renamed entity; "
                              "verify identity at announce date")
        return dict(cik=best[0], status="conflict_needs_review", method="best_name_match_of_conflicting_sources",
                    matched_sec_name=best[1], name_similarity=best[2],
                    notes="; ".join(f"{k}->{v[0]} '{v[1]}' sim={v[2]}" for k, v in good.items()) +
                          " (sources disagree; ticker may map to a successor registrant; verify identity at announce date)")
