"""Automated SEC EDGAR full-universe M&A deal crawler.

Pipeline (each phase is resumable; see docs/EDGAR_CRAWLER.md):
  1. index  : quarterly master.idx -> filtered per-quarter CSV (+ done-marker)
  1b. efts  : full-text search (2001+) for merger-agreement language (+ done-marker per window)
  2. enrich : fetch SGML header (+ first ~192KB of body when needed) per accession; parse; cache
  3. assemble: group filings into candidate deals, infer outcome SIGNAL (unverified), write CSVs

Design rules
  * Missing is missing: any field that cannot be extracted conservatively is left None.
  * Every label (outcome, consideration) is an INFERRED, UNVERIFIED signal.
  * Fair access: mandatory declared User-Agent, <= CRAWL_MAX_RPS_CAP req/s, backoff on 403/429,
    circuit breaker on repeated blocks, on-disk response cache (io_utils.ThrottledSession).
Pure parsing/assembly functions take plain strings/dicts so they are unit-testable offline.
"""
from __future__ import annotations
import hashlib, html, json, logging, os, re
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from .. import config
from ..io_utils import ThrottledSession, utcnow_iso
from .edgar import norm_name, raw_similarity, pad_cik

log = logging.getLogger("marvell_arb")

ANNOUNCE_FORMS = {"8-K", "8-K/A", "DEFM14A", "PREM14A", "DEFA14A", "SC TO-T", "SC TO-T/A",
                  "SC 14D9", "SC 14D9/A", "S-4", "S-4/A", "425"}
RESOLUTION_FORMS = {"25", "25-NSE", "15-12B", "15-12G"}
GATED_FORMS = {"8-K", "8-K/A", "DEFA14A"}          # too numerous / mostly non-M&A: fetched only if corroborated
SIGNAL_FORMS = {"425", "SC TO-T", "SC TO-T/A", "SC 14D9", "SC 14D9/A", "DEFM14A", "PREM14A", "S-4", "S-4/A"}
NO_FETCH_FORMS = RESOLUTION_FORMS | {"SC TO-I"}    # index row alone is enough / not an M&A form
ITEM_1_01_EFFECTIVE = "2004-08-23"                 # Items 1.01/1.02 did not exist before this date
LINK_WINDOW_DAYS = 540                             # filings of one deal chain within this gap
COMPLETION_WINDOW_DAYS = 730
GATE_PRE_DAYS, GATE_POST_DAYS = 14, 540
HDR_BYTES, BODY_BYTES = 8191, 196607
PARSER_VERSION = 2                                 # bump when extraction logic changes (invalidates parsed/ cache)
BLOCK_BREAKER = 5                                  # consecutive blocked requests -> abort crawl

ITEM_NAMES = {   # SGML "ITEM INFORMATION" labels -> 8-K item codes (post-2004 numbering)
    "entry into a material definitive agreement": "1.01",
    "termination of a material definitive agreement": "1.02",
    "bankruptcy or receivership": "1.03",
    "completion of acquisition or disposition of assets": "2.01",
    "results of operations and financial condition": "2.02",
    "creation of a direct financial obligation": "2.03",
    "material modifications to rights of security holders": "3.03",
    "changes in control of registrant": "5.01",
    "departure of directors or certain officers": "5.02",
    "regulation fd disclosure": "7.01",
    "other events": "8.01",
    "financial statements and exhibits": "9.01",
}
MERGER_LANG = re.compile(
    r"agreement\s+and\s+plan\s+of\s+(?:merger|reorganization)|merger\s+agreement|"
    r"business\s+combination\s+agreement|tender\s+offer|(?:plan|agreement)\s+of\s+merger", re.I)


class MissingUserAgent(RuntimeError):
    """Raised when no valid SEC-style declared User-Agent is configured."""


class CrawlBlocked(RuntimeError):
    """Raised when the SEC repeatedly refuses requests (403/429): stop, do not hammer."""


# --------------------------------------------------------------------------- identity / HTTP
def resolve_user_agent(cli_value: str | None = None, env: dict | None = None) -> str:
    """SEC requires a declared UA with contact, e.g. 'Company/Name contact@email.com'.
    Source: CLI value, else env SEC_USER_AGENT. There is deliberately NO default."""
    env = os.environ if env is None else env
    ua = (cli_value or env.get("SEC_USER_AGENT") or "").strip()
    if (not ua or not re.search(r"[^\s@]+@[^\s@]+\.[A-Za-z]{2,}", ua) or " " not in ua
            or re.search(r"@example\.(com|org|net)|your[-_.]?(email|name)|contact@email\.com", ua, re.I)):
        raise MissingUserAgent(
            "SEC EDGAR requires a declared User-Agent with YOUR real contact, e.g.\n"
            "    export SEC_USER_AGENT=\"MyFirm/Research jane.doe@myfirm.com\"\n"
            "or pass --user-agent \"...\". Placeholder/empty values are rejected "
            "(https://www.sec.gov/os/webmaster-faq#developers).")
    return ua


def make_session(user_agent: str, rps: float | None = None, cache_dir: Path | None = None) -> ThrottledSession:
    rps = min(rps or config.CRAWL_DEFAULT_RPS, config.CRAWL_MAX_RPS_CAP)
    return ThrottledSession(user_agent, rps, cache_dir or (config.CACHE / "sec"), max_retries=5,
                            retry_statuses=(403, 429, 500, 502, 503, 504), max_backoff=60.0)


# --------------------------------------------------------------------------- index parsing
def parse_master_idx(text: str) -> pd.DataFrame:
    """Parse master.idx (CIK|Company Name|Form Type|Date Filed|Filename), skipping the preamble."""
    rows, started = [], False
    for line in text.splitlines():
        if not started:
            started = line.startswith("-----")
            continue
        p = line.split("|")
        if len(p) != 5:
            continue
        m = re.search(r"(\d{10}-\d{2}-\d{6})\.txt$", p[4].strip())
        if not m or not p[0].strip().isdigit():
            continue
        rows.append((pad_cik(p[0]), p[1].strip(), p[2].strip(), p[3].strip(), m.group(1), p[4].strip()))
    return pd.DataFrame(rows, columns=["cik", "company_name", "form", "filing_date", "accession_number", "file_name"])


def quarters_between(start: str, end: str) -> list[tuple[int, int]]:
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    out, y, q = [], s.year, (s.month - 1) // 3 + 1
    while (y, q) <= (e.year, (e.month - 1) // 3 + 1):
        out.append((y, q)); q += 1
        if q == 5:
            y, q = y + 1, 1
    return out


def quarter_bounds(y: int, q: int) -> tuple[str, str]:
    sm = 3 * (q - 1) + 1
    nxt = date(y + (q == 4), 1 if q == 4 else sm + 3, 1)
    return date(y, sm, 1).isoformat(), (nxt - timedelta(days=1)).isoformat()


# --------------------------------------------------------------------------- filing parsing
def parse_sgml_header(text: str) -> dict:
    """Parse the SEC-HEADER of a full-submission .txt: form, filing/accepted date, item codes,
    and every party block with its ROLE (FILER / SUBJECT COMPANY / FILED BY)."""
    h = text.split("</SEC-HEADER>")[0]
    def one(label):
        m = re.search(rf"^{label}:\s*(.+)$", h, re.M)
        return m.group(1).strip() if m else None
    acc_dt = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", h)
    fdate = one("FILED AS OF DATE")
    items = []
    for lab in re.findall(r"^ITEM INFORMATION:\s*(.+)$", h, re.M):
        lab = lab.strip()
        code = re.match(r"^(\d{1,2}\.\d{2})\b", lab)
        items.append(code.group(1) if code else ITEM_NAMES.get(lab.lower()))
    parties, role = [], None
    for line in h.splitlines():
        m = re.match(r"^(FILER|SUBJECT COMPANY|FILED BY|ISSUER|FILED FOR|DEPOSITOR|REPORTING-OWNER):\s*$", line)
        if m:
            role = m.group(1); continue
        n = re.match(r"^\s+COMPANY CONFORMED NAME:\s*(.+)$", line)
        if n and role:
            parties.append({"role": role, "name": n.group(1).strip(), "cik": None})
        c = re.match(r"^\s+CENTRAL INDEX KEY:\s*(\d+)", line)
        if c and parties and parties[-1]["cik"] is None:
            parties[-1]["cik"] = pad_cik(c.group(1))
    return {
        "form": one("CONFORMED SUBMISSION TYPE"),
        "filing_date": f"{fdate[:4]}-{fdate[4:6]}-{fdate[6:8]}" if fdate and len(fdate) == 8 else None,
        "accepted_at": (datetime.strptime(acc_dt.group(1), "%Y%m%d%H%M%S").strftime("%Y-%m-%dT%H:%M:%S")
                        if acc_dt else None),
        "items_labels_unmapped": [l for l, c in zip(re.findall(r"^ITEM INFORMATION:\s*(.+)$", h, re.M), items) if c is None],
        "items": [i for i in items if i], "parties": parties}


def html_to_text(raw: str, limit: int = 200_000) -> str:
    t = raw.split("</SEC-HEADER>", 1)[-1]
    t = re.sub(r"(?is)<(script|style)\b.*?</\1>|<ix:header>.*?</ix:header>|<head>.*?</head>", " ", t)
    t = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*", "\n", t))[:limit].strip()


_SUFFIX = re.compile(r"(?i)\b(inc|corp|corporation|company|co|ltd|limited|llc|l\.p|lp|plc|n\.v|s\.a|ag|se|"
                     r"holdings?|group|bancorp|bancshares|trust|partners|incorporated)\.?$")
_PARENT = {"parent", "acquirer", "acquiror", "buyer"}
_TARGET = {"company", "target"}
_DEFTERM = re.compile(r"\(\s*(?:together with [^)]{0,60},\s*)?(?:the\s+|“the\s+|\"the\s+)?[“\"”']?\s*(Parent|Acquirer|Acquiror|Buyer|Company|Target)\s*[”\"']?\s*\)")
_CONNECT = {"of", "the", "&", "de", "and&"}


def _name_before(text: str, pos: int) -> str | None:
    """Trailing capitalised-token run ending at pos (just before a '(“Parent”)' marker), after
    stripping a ', a Delaware corporation,' style descriptor. Must end in a corporate suffix."""
    pre = text[max(0, pos - 220):pos].rstrip()
    pre = re.sub(r",?\s+an?\s+[A-Za-z .\-]{3,70}?(?:corporation|company|limited|partnership|plc|N\.V\.)\s*,?\s*$", "", pre, flags=re.I).rstrip(" ,")
    toks = pre.split()
    out = []
    for t in reversed(toks):
        core = t.strip(",;:")
        if not core:
            break
        if (core[0].isupper() or core[0].isdigit() or core.lower() in _CONNECT) and core.lower() not in {"and", "between", "among", "by"}:
            out.append(core)
            if t.endswith(",") and not _SUFFIX.search(core):
                break
            if t.endswith((";", ":")):
                break
        else:
            break
    name = " ".join(reversed(out)).strip(" ,")
    return name if len(name.split()) >= 2 and _SUFFIX.search(name) else None


def extract_defined_parties(text: str) -> dict:
    """Acquirer/target names from defined-term markers ('X, Inc. (“Parent”)', '(the “Company”)').
    Returns {} unless BOTH roles are found, each exactly one distinct name (never guess)."""
    found = {"acquirer": set(), "target": set()}
    for m in _DEFTERM.finditer(text[:60_000]):
        nm = _name_before(text, m.start())
        if not nm:
            continue
        term = m.group(1).lower()
        if term in _PARENT:
            found["acquirer"].add(nm)
        elif term in _TARGET:
            found["target"].add(nm)
    if len(found["acquirer"]) == 1 and len(found["target"]) == 1:
        return {"acquirer": next(iter(found["acquirer"])), "target": next(iter(found["target"]))}
    return {}


_ORG = re.compile(r"[A-Z][\w&.'’\-]*(?:\s+(?:[A-Z&][\w&.'’\-]*|of|the|de))*?,?\s+"
                  r"(?:Inc|Corp|Corporation|LLC|Ltd|Limited|Co|Company|L\.P|LP|plc|PLC|N\.V|S\.A|AG|SE|Holdings|Group|Incorporated)\b\.?")
_SUBCO = re.compile(r"(?i)merger\s+sub|acquisition\s+(?:sub|corp)|\bsub\b|merger\s+corp|purchaser|\bmerger\s+co")
_AMONG = re.compile(r"(?:Agreement\s+and\s+Plan\s+of\s+(?:Merger|Reorganization)|Merger\s+Agreement)[^.]{0,200}?"
                    r"\b(?:by\s+and\s+among|by\s+and\s+between|among|between)\s+", re.I)


def extract_among_parties(text: str) -> list[str]:
    """Non-merger-sub party names from 'Agreement and Plan of Merger ... by and among A, B and C'.
    Returned only when exactly two remain (direction is NOT known here; the caller assigns roles
    from the filing's role, e.g. the DEFM14A filer is the target). Otherwise []."""
    for m in _AMONG.finditer(text[:80_000]):
        snip = re.split(r"\(|\bdated\b|\bas\s+it\s+may", text[m.end(): m.end() + 400])[0]
        names = [re.sub(r"\s+", " ", n).strip(" ,") for n in _ORG.findall(snip)] if False else \
                [re.sub(r"\s+", " ", x.group(0)).strip(" ,") for x in _ORG.finditer(snip)]
        names = [n for n in dict.fromkeys(names) if not _SUBCO.search(n)]
        if len(names) == 2:
            return names
        if names:
            return []
    return []


_CASH_RES = [
    re.compile(r"\$\s?(\d{1,4}(?:\.\d{1,4})?)\s+(?:in\s+cash\s*,?\s*)?(?:without\s+interest\s*,?\s*)?per\s+(?:each\s+)?share", re.I),
    re.compile(r"(?:cash\s+(?:equal\s+to|of|in\s+the\s+amount\s+of)|in\s+cash\s+(?:equal\s+to|of))\s+\$\s?(\d{1,4}(?:\.\d{1,4})?)\s+per\s+share", re.I),
]
_RATIO_RES = [
    re.compile(r"exchange\s+ratio[^.]{0,120}?\b(\d{1,2}\.\d{2,6})\b", re.I),
    re.compile(r"\b(\d{1,2}\.\d{2,6})\s+(?:of\s+a\s+)?(?:validly\s+issued,?\s+fully\s+paid(?:\s+and\s+non-?assessable)?\s+)?shares?\s+of\b", re.I),
]


def extract_terms(text: str) -> dict:
    """Conservative consideration extraction. A value is accepted only if exactly ONE distinct
    value matches; multiple/none => None with a note. consideration_type only from accepted values."""
    scope = text[:60_000]
    notes = []
    def uniq(res, label):
        vals = {m.group(1) for rx in res for m in rx.finditer(scope)
                if not re.search(r"par\s+value[^$]{0,40}$", scope[max(0, m.start() - 60):m.start()], re.I)
                and float(m.group(1)) >= 0.01}
        if len(vals) == 1:
            return float(next(iter(vals)))
        if len(vals) > 1:
            notes.append(f"{label}: ambiguous candidates {sorted(vals)[:4]} -> left blank")
        return None
    cash, ratio = uniq(_CASH_RES, "cash_per_share"), uniq(_RATIO_RES, "exchange_ratio")
    ctype = "mixed" if cash is not None and ratio is not None else "cash" if cash is not None else \
            "stock" if ratio is not None else None
    return {"cash_per_share": cash, "exchange_ratio": ratio, "consideration_type": ctype,
            "offer_price_per_share": cash if ctype == "cash" else None, "notes": notes}


# --------------------------------------------------------------------------- record building
def build_record(row: dict, header: dict | None, text: str | None) -> dict:
    """Combine an index row, parsed header and (optional) body text into one filing record."""
    form = row["form"]
    rec = {"accession_number": row["accession_number"], "form": form, "filing_date": row["filing_date"],
           "accepted_at": (header or {}).get("accepted_at"), "items": (header or {}).get("items", []),
           "parties": (header or {}).get("parties", []), "url": row["url"], "source": row.get("source", ""),
           "ciks": row.get("ciks") or [row["cik"]], "merger_language": None, "defined": {}, "among": [], "terms": None,
           "fetch_status": row.get("fetch_status", "indexed_only"), "parser_version": PARSER_VERSION}
    if text is not None:
        rec["merger_language"] = bool(MERGER_LANG.search(text[:60_000]))
        if rec["merger_language"]:
            rec["defined"] = extract_defined_parties(text)
            rec["among"] = extract_among_parties(text)
            rec["terms"] = extract_terms(text)
    return rec


def detect_item_codes(header_or_items) -> list[str]:
    return list(header_or_items.get("items", [])) if isinstance(header_or_items, dict) else list(header_or_items)


def _pre2004(rec) -> bool:
    return rec["filing_date"] < ITEM_1_01_EFFECTIVE


def classify_8k(rec: dict) -> str | None:
    """'announce' / 'terminate' / None for an 8-K record (needs merger language in the text)."""
    if not rec.get("merger_language"):
        return None
    it = set(rec.get("items") or [])
    if "1.02" in it:
        return "terminate"
    if "1.01" in it or _pre2004(rec):
        return "announce"
    return None


def _match_cik(name: str, parties: list[dict]) -> str | None:
    best = max(((raw_similarity(name, p["name"]), p["cik"]) for p in parties if p.get("cik")), default=(0, None))
    return best[1] if best[0] >= 0.85 else None


def record_pair(rec: dict) -> dict | None:
    """Determine (acquirer, target) for one filing record -> dict or None. Method recorded."""
    form, parties = rec["form"].replace("/A", ""), rec["parties"]
    by_role = lambda r: [p for p in parties if p["role"] == r and p.get("cik")]
    def hdr_pair():
        subj, filed = by_role("SUBJECT COMPANY"), by_role("FILED BY")
        filed = [p for p in filed if not subj or p["cik"] != subj[0]["cik"]]
        if subj and filed:
            return {"acquirer_name": filed[0]["name"], "target_name": subj[0]["name"],
                    "acquirer_cik": filed[0]["cik"], "target_cik": subj[0]["cik"],
                    "method": "header_roles" if form == "SC TO-T" else "header_roles_425_unverified_direction"}
    if form == "SC TO-T":
        hp = hdr_pair()
        if hp:
            return hp
    d = rec.get("defined") or {}
    # defined-term names are accepted only if at least one validates against a header party name
    # (guards against truncated/garbled name extraction)
    if d and (_match_cik(d["acquirer"], parties) or _match_cik(d["target"], parties)):
        a, t = d["acquirer"], d["target"]
        return {"acquirer_name": a, "target_name": t, "acquirer_cik": _match_cik(a, parties),
                "target_cik": _match_cik(t, parties), "method": "defined_terms"}
    am = rec.get("among") or []
    if len(am) == 2 and form in ("DEFM14A", "PREM14A", "SC 14D9", "S-4"):
        hit = [(_match_cik(n, parties), n) for n in am]
        if sum(1 for c, _ in hit if c) == 1:       # exactly one party is the filer; the other is the counterparty
            (fc, fn), (_, on) = sorted(hit, key=lambda h: h[0] is None)
            if form == "S-4":      # registrant = issuer = acquirer
                return {"acquirer_name": fn, "target_name": on, "acquirer_cik": fc, "target_cik": None,
                        "method": "among_parties_filer_role"}
            return {"acquirer_name": on, "target_name": fn, "acquirer_cik": None, "target_cik": fc,
                    "method": "among_parties_filer_role"}
    if form == "425":
        return hdr_pair()
    return None


def _ek(name: str | None, cik: str | None):
    return cik or (norm_name(name) if name else None)


# --------------------------------------------------------------------------- assembly
def assemble_deals(records: list[dict], end_date: str, discovery: dict | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Group filing records into candidate deals. Returns (candidates_df, exclusions).
    Outcome is a SIGNAL only: Form 25/15-12B on the target after announcement => 'completed';
    8-K Item 1.02 (with merger language) => 'terminated'; conflict => blank; else 'active' (recent)
    or blank (stale). Everything is verification_status=inferred_unverified."""
    discovery = discovery or {}
    recs = sorted(records, key=lambda r: (r["filing_date"], r["accession_number"]))
    excl: list[dict] = []
    groups: list[dict] = []
    pending, resolution = [], []
    for r in recs:
        f = r["form"]
        if f in RESOLUTION_FORMS:
            resolution.append(r); continue
        if f in ("8-K", "8-K/A"):
            k = classify_8k(r)
            if k is None:
                excl.append(dict(kind="filing", key=r["accession_number"], reason="8k_not_merger_item_or_language",
                                 detail=f"items={r['items']} merger_language={r['merger_language']}")); continue
            if k == "terminate":
                resolution.append({**r, "_term": True}); continue
        if f == "SC TO-I":
            excl.append(dict(kind="filing", key=r["accession_number"], reason="issuer_self_tender_not_ma", detail="")); continue
        if f not in ANNOUNCE_FORMS:
            continue
        if r["fetch_status"] not in ("fetched", "cached"):
            excl.append(dict(kind="filing", key=r["accession_number"], reason=f"not_fetched:{r['fetch_status']}", detail=f)); continue
        pair = record_pair(r)
        r = {**r, "_pair": pair}
        if pair:
            tk = _ek(pair["target_name"], pair["target_cik"])
            g = next((g for g in reversed(groups) if tk in g["tkeys"] and
                      (date.fromisoformat(r["filing_date"]) - date.fromisoformat(g["last"])).days <= LINK_WINDOW_DAYS), None)
            if g is None:
                g = {"recs": [], "tkeys": set(), "ciks": set(), "last": r["filing_date"]}
                groups.append(g)
            g["recs"].append(r); g["tkeys"].add(tk); g["last"] = r["filing_date"]
            for c in (pair["target_cik"], pair["acquirer_cik"]):
                if c: g["ciks"].add(c)
        else:
            pending.append(r)
    # attach filer-only filings (8-K, DEFM14A, S-4 ... without a parsable pair) by CIK match
    for r in pending:
        cands = [g for g in groups if set(r["ciks"]) & g["ciks"] and
                 -7 <= (date.fromisoformat(r["filing_date"]) - date.fromisoformat(g["recs"][0]["filing_date"])).days <= LINK_WINDOW_DAYS]
        if cands:
            cands[0]["recs"].append(r); cands[0]["last"] = max(cands[0]["last"], r["filing_date"])
        else:
            excl.append(dict(kind="filing", key=r["accession_number"], reason="counterparty_not_extractable",
                             detail=f"{r['form']} {r['filing_date']} ciks={r['ciks']} (not guessed)"))
    rows = []
    for g in groups:
        rs = sorted(g["recs"], key=lambda r: (r["filing_date"], r["accession_number"]))
        pairs = [r["_pair"] for r in rs if r["_pair"]]
        pri = sorted(pairs, key=lambda p: ["header_roles", "defined_terms", "among_parties_filer_role"].index(p["method"])
                     if p["method"] in ("header_roles", "defined_terms", "among_parties_filer_role") else 9)
        P = pri[0]
        ann = rs[0]
        tcik = next((p["target_cik"] for p in pri if p["target_cik"]), None)
        acik = next((p["acquirer_cik"] for p in pri if p["acquirer_cik"]), None)
        terms = next((r["terms"] for r in rs if r.get("terms") and r["terms"]["consideration_type"]), None)
        notes = [n for r in rs if r.get("terms") for n in r["terms"]["notes"]]
        if len({(p["acquirer_name"] and norm_name(p["acquirer_name"])) for p in pairs}) > 1:
            notes.append("filings disagree on acquirer name/direction; verify")
        t_ciks = {tcik} if tcik else set()
        signals, outcome, res_date = [], None, None
        completed = [x for x in resolution if not x.get("_term") and set(x["ciks"]) & t_ciks and
                     0 <= (date.fromisoformat(x["filing_date"]) - date.fromisoformat(ann["filing_date"])).days <= COMPLETION_WINDOW_DAYS]
        term = [x for x in resolution if x.get("_term") and set(x["ciks"]) & (t_ciks | ({acik} if acik else set())) and
                0 <= (date.fromisoformat(x["filing_date"]) - date.fromisoformat(ann["filing_date"])).days <= COMPLETION_WINDOW_DAYS]
        if completed and term:
            signals.append("conflict:form25/15+8-K_item1.02"); notes.append("conflicting outcome signals; outcome left blank")
        elif completed:
            outcome, res_date = "completed", completed[0]["filing_date"]; signals.append(f"form_{completed[0]['form']}_after_announce")
        elif term:
            outcome, res_date = "terminated", term[0]["filing_date"]; signals.append("8-K_item_1.02_merger_language")
        else:
            if (date.fromisoformat(end_date) - date.fromisoformat(ann["filing_date"])).days <= 365:
                outcome = "active"; signals.append("no_resolution_signal_yet")
            else:
                signals.append("no_resolution_signal_stale"); notes.append("no completion/termination signal found; outcome must be researched")
        forms = sorted({r["form"] for r in rs} | {x["form"] for x in completed + term})
        accs = [r["accession_number"] for r in rs] + [x["accession_number"] for x in completed + term]
        urls = [r["url"] for r in rs] + [x["url"] for x in completed + term]
        t_has = terms is not None
        score = (2 if P["method"] in ("defined_terms", "header_roles", "among_parties_filer_role") else 1) + (1 if tcik and acik else 0) \
            + (1 if t_has else 0) + (1 if len({r["form"] for r in rs}) >= 2 else 0)
        conf = "high" if score >= 4 else "medium" if score >= 3 else "low"
        public = "true" if any(r["form"].replace("/A", "") in ("DEFM14A", "PREM14A", "SC 14D9", "SC TO-T") for r in rs) and tcik else None
        did = f"EDGAR_{tcik or 'N' + hashlib.sha1(norm_name(P['target_name']).encode()).hexdigest()[:8]}_{ann['filing_date'].replace('-', '')}"
        rows.append({
            "deal_id": did, "acquirer_name": P["acquirer_name"], "target_name": P["target_name"],
            "acquirer_ticker": None, "target_ticker": None, "announce_date": ann["filing_date"],
            "offer_price_per_share": terms["offer_price_per_share"] if t_has else None,
            "exchange_ratio": terms["exchange_ratio"] if t_has else None,
            "cash_per_share": terms["cash_per_share"] if t_has else None,
            "consideration_type": terms["consideration_type"] if t_has else None,
            "outcome": outcome, "resolution_date": res_date if outcome in ("completed", "terminated") else None,
            "target_public": public, "currency": "USD" if t_has else None,
            "verification_status": "inferred_unverified",
            "sources": "; ".join(f"{r['form']} {r['filing_date']} {r['accession_number']}" for r in rs[:6]) +
                       (" ; resolution: " + "; ".join(f"{x['form']} {x['filing_date']} {x['accession_number']}" for x in completed[:1] + term[:1])
                        if completed or term else ""),
            "notes": "; ".join(dict.fromkeys(notes + [f"party_method={P['method']}", "tickers not resolved (historical ticker mapping needs review)"])),
            "acquirer_cik": acik, "target_cik": tcik, "source_accessions": ";".join(dict.fromkeys(accs)),
            "source_forms": ";".join(forms), "source_urls": ";".join(dict.fromkeys(urls)),
            "first_accepted_at": (ann["accepted_at"] + "Z") if ann.get("accepted_at") else None,
            "outcome_signal": ";".join(signals), "extraction_confidence": conf, "party_method": P["method"],
            "discovery_paths": ";".join(sorted({s for r in rs for s in str(r.get("source", "")).split("+") if s})),
            "review_decision": None})
    cols = _cand_cols()
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df = df.drop_duplicates("deal_id").sort_values(["announce_date", "deal_id"]).reset_index(drop=True)
    return df, excl


def _cand_cols():
    from ..schemas import columns
    return columns("edgar_candidate_deals")


# --------------------------------------------------------------------------- the crawler
class EdgarCrawler:
    def __init__(self, session: ThrottledSession, work_dir: Path | None = None, forms=None,
                 start: str = config.UNIVERSE_START, end: str | None = None,
                 max_filings: int | None = None, eight_k_mode: str = "corroborated",
                 efts: bool = True, efts_queries=None, resume: bool = True, include_amendments: bool = False):
        self.http = session
        self.work = Path(work_dir or config.EDGAR_CRAWL_DIR)
        self.forms = list(forms or config.CRAWL_FORMS)
        self.start, self.end = start, end or date.today().isoformat()
        self.max_filings, self.mode, self.use_efts = max_filings, eight_k_mode, efts
        self.efts_queries = efts_queries or config.EFTS_QUERIES
        self.resume = resume
        self.form_set = set(self.forms) | ({f + "/A" for f in self.forms if f in ANNOUNCE_FORMS} if include_amendments else set())
        for sub in ("index", "efts", "parsed", "state"):
            (self.work / sub).mkdir(parents=True, exist_ok=True)
        self._blocked = 0
        self.stats = dict(quarters_done=0, quarters_skipped_resume=0, index_rows=0, efts_hits=0,
                          fetched=0, from_cache=0, fetch_failed=0, gated_skipped=0, parsed_reused=0)
        self.failures: list[dict] = []

    # ---- http with circuit breaker ------------------------------------------------
    def _get(self, url, **kw):
        try:
            body, meta = self.http.get(url, **kw)
        except RuntimeError as e:
            # only 403/429 are rate-block signals; a persistent 5xx on one URL is that URL's problem
            self._blocked += 1 if re.search(r"HTTP (403|429)", str(e)) else 0
            if self._blocked >= BLOCK_BREAKER:
                raise CrawlBlocked(f"{BLOCK_BREAKER} consecutive failed requests (last: {e}). The SEC is likely "
                                   "rate-blocking this IP/UA. Stop, wait (SEC blocks lift after ~10 min), check "
                                   "your SEC_USER_AGENT, lower --rps, then re-run with --resume.") from e
            raise
        self._blocked = 0
        return body, meta

    def _marker(self, name) -> Path:
        return self.work / "state" / f"{name}.done"

    # ---- phase 1: full index -------------------------------------------------------
    def crawl_index(self) -> pd.DataFrame:
        frames = []
        for y, q in quarters_between(self.start, self.end):
            csv, mk = self.work / "index" / f"{y}Q{q}.csv", self._marker(f"index_{y}Q{q}")
            if self.resume and mk.exists() and csv.exists() and json.loads(mk.read_text()).get("complete"):
                self.stats["quarters_skipped_resume"] += 1
                frames.append(pd.read_csv(csv, dtype=str, keep_default_na=False)); continue
            url = f"{config.SEC_BASE}/Archives/edgar/full-index/{y}/QTR{q}/master.idx"
            log.info("index %dQ%d ...", y, q)
            try:
                body, meta = self._get(url, store=False, use_cache=False)   # ~50MB; not cached, marker is the checkpoint
            except RuntimeError as e:
                if isinstance(e, CrawlBlocked):
                    raise
                self.failures.append(dict(kind="index", key=f"{y}Q{q}", reason="request_failed", detail=str(e)[:200])); continue
            if meta["status"] != 200:
                self.failures.append(dict(kind="index", key=f"{y}Q{q}", reason=f"http_{meta['status']}", detail=url)); continue
            df = parse_master_idx(body.decode("latin-1"))
            df = df[df["form"].isin(self.form_set)].copy()
            df["source"] = f"master.idx:{y}Q{q}"
            df["retrieved_at"] = meta["retrieved_at"]
            df.to_csv(csv, index=False)
            qs, qe = quarter_bounds(y, q)
            mk.write_text(json.dumps({"complete": qe < date.today().isoformat(), "rows": len(df), "retrieved_at": meta["retrieved_at"]}))
            self.stats["quarters_done"] += 1
            frames.append(df.astype(str))
        out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["cik", "company_name", "form", "filing_date", "accession_number", "file_name", "source", "retrieved_at"])
        out = out[(out["filing_date"] >= self.start) & (out["filing_date"] <= self.end)].copy()
        out["url"] = config.SEC_BASE + "/Archives/" + out["file_name"]
        self.stats["index_rows"] = len(out)
        return out

    # ---- phase 1b: EFTS full-text search ------------------------------------------------
    def efts_url(self, q, forms, a, b, frm=0) -> str:
        return (f"https://efts.sec.gov/LATEST/search-index?q={quote(q)}&forms={quote(','.join(forms))}"
                f"&dateRange=custom&startdt={a}&enddt={b}&from={frm}")

    def efts_window(self, q, forms, a, b) -> list[dict]:
        hits, frm, total = [], 0, None
        while True:
            body, meta = self._get(self.efts_url(q, forms, a, b, frm))
            if meta["status"] != 200:
                raise RuntimeError(f"EFTS HTTP {meta['status']}")
            d = json.loads(body)
            total = d["hits"]["total"]["value"]
            page = d["hits"]["hits"]
            hits += page
            frm += len(page)
            if not page or frm >= total or frm >= 10_000:
                break
        if total >= 10_000 and a < b:     # EFTS caps at 10k hits/query: bisect the window
            mid = (date.fromisoformat(a) + (date.fromisoformat(b) - date.fromisoformat(a)) / 2).isoformat()
            nxt = (date.fromisoformat(mid) + timedelta(days=1)).isoformat()
            return self.efts_window(q, forms, a, mid) + self.efts_window(q, forms, nxt, b)
        return hits

    def crawl_efts(self) -> pd.DataFrame:
        """EFTS covers 2001+ only. Monthly windows, one done-marker per (query, window)."""
        forms = [f for f in self.forms if f in ANNOUNCE_FORMS]
        s = max(date.fromisoformat(self.start), date(2001, 1, 1))
        e = date.fromisoformat(self.end)
        rows, cur = [], date(s.year, s.month, 1)
        while cur <= e:
            nxt = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
            a, b = max(cur, s).isoformat(), min(nxt - timedelta(days=1), e).isoformat()
            for q in self.efts_queries:
                key = hashlib.sha1(f"{q}|{','.join(forms)}|{a}|{b}".encode()).hexdigest()[:16]
                f, mk = self.work / "efts" / f"{key}.json", self._marker(f"efts_{key}")
                if self.resume and mk.exists() and f.exists() and json.loads(mk.read_text()).get("complete"):
                    hits = json.loads(f.read_text())
                else:
                    try:
                        hits = self.efts_window(q, forms, a, b)
                    except CrawlBlocked:
                        raise
                    except (RuntimeError, ValueError, KeyError) as ex:
                        self.failures.append(dict(kind="efts", key=f"{a}..{b} {q}", reason="request_failed", detail=str(ex)[:200])); continue
                    f.write_text(json.dumps([{"_id": h["_id"], "_source": h["_source"]} for h in hits]))
                    mk.write_text(json.dumps({"complete": b < date.today().isoformat(), "hits": len(hits)}))
                rows += [r for h in hits for r in self._efts_rows(h)]
            cur = nxt
        df = pd.DataFrame(rows, columns=["cik", "company_name", "form", "filing_date", "accession_number", "items", "source", "retrieved_at"])
        df = df.drop_duplicates(["accession_number", "cik"]).reset_index(drop=True)
        df["url"] = config.SEC_BASE + "/Archives/edgar/data/" + df["cik"].astype(int).astype(str) + "/" + df["accession_number"] + ".txt"
        self.stats["efts_hits"] = len(df)
        return df

    @staticmethod
    def _efts_rows(h):
        s = h["_source"]
        names = [re.sub(r"\s*\([A-Z0-9.,\- ]+\)\s*$", "", re.sub(r"\s*\(CIK \d+\)\s*$", "", n)).strip() for n in s.get("display_names", [])]
        out = []
        for i, c in enumerate(s.get("ciks", [])):
            out.append((pad_cik(c), names[i] if i < len(names) else "", s.get("form") or (s.get("root_forms") or [""])[0],
                        s.get("file_date"), s.get("adsh"), ",".join(s.get("items") or []) or None, "efts", utcnow_iso()))
        return out

    # ---- phase 2: selection + enrichment -------------------------------------------------
    def select(self, universe: pd.DataFrame) -> pd.DataFrame:
        """Mark each accession fetch/skip. 8-K/DEFA14A are only fetched if their CIK shows another
        deal signal (425/SC TO-T/14D9/DEFM14A/PREM14A/S-4) within a window, or EFTS matched them
        (content hit), or mode=='all'. Resolution forms/SC TO-I are never fetched."""
        u = universe.copy()
        u["fetch_status"] = ""
        sig = u[u["form"].isin(SIGNAL_FORMS)]
        windows = {}
        for c, d in zip(sig["cik"], sig["filing_date"]):
            lo, hi = windows.get(c, (d, d)); windows[c] = (min(lo, d), max(hi, d))
        def need(r):
            if r["form"] in NO_FETCH_FORMS:
                return "index_only"
            if r["form"] in GATED_FORMS and self.mode != "all":
                if self.mode == "none":
                    return "gated_skipped"
                if "efts" in str(r["source"]):
                    return "pending"
                w = windows.get(r["cik"])
                if not w:
                    return "gated_skipped"
                lo = (date.fromisoformat(w[0]) - timedelta(days=GATE_PRE_DAYS)).isoformat()
                hi = (date.fromisoformat(w[1]) + timedelta(days=GATE_POST_DAYS)).isoformat()
                return "pending" if lo <= r["filing_date"] <= hi else "gated_skipped"
            return "pending"
        u["fetch_status"] = u.apply(need, axis=1)
        self.stats["gated_skipped"] = int((u["fetch_status"] == "gated_skipped").sum())
        return u

    def _parsed_path(self, acc) -> Path:
        return self.work / "parsed" / f"{acc}.json"

    def enrich_accession(self, acc: str, rows: pd.DataFrame, first_425_seen: set) -> dict:
        r0 = rows.iloc[0]
        row = dict(cik=r0["cik"], form=r0["form"], filing_date=r0["filing_date"], accession_number=acc, url=r0["url"],
                   source="+".join(sorted(set(rows["source"].astype(str)))), ciks=list(dict.fromkeys(rows["cik"])))
        pp = self._parsed_path(acc)
        if self.resume and pp.exists():
            cached = json.loads(pp.read_text())
            if cached.get("parser_version") == PARSER_VERSION:
                self.stats["parsed_reused"] += 1
                return cached
        base = f"{config.SEC_BASE}/Archives/edgar/data/{int(r0['cik'])}/{acc}.txt"
        try:
            hdr_raw, meta = self._get(base, cache_key=base + "#hdr", headers={"Range": f"bytes=0-{HDR_BYTES}"}, cache_statuses=(200, 206))
        except CrawlBlocked:
            raise
        except RuntimeError:
            hdr_raw, meta = b"", {"status": 599, "from_cache": False}
        header_only = False
        if meta["status"] not in (200, 206):
            # some very large submissions 502 on the .txt: fall back to the -index-headers.html (SGML header only)
            ih = f"{config.SEC_BASE}/Archives/edgar/data/{int(r0['cik'])}/{acc.replace('-', '')}/{acc}-index-headers.html"
            try:
                hb, hm = self._get(ih)
                if hm["status"] == 200:
                    hdr_raw = html.unescape(re.sub(r"<[^>]+>", "", hb.decode("latin-1"))).encode("latin-1", "replace")
                    meta, header_only = hm, True
            except CrawlBlocked:
                raise
            except RuntimeError:
                pass
        if meta["status"] not in (200, 206):
            self.stats["fetch_failed"] += 1
            self.failures.append(dict(kind="filing", key=acc, reason=f"http_{meta['status']}", detail=base))
            return build_record({**row, "fetch_status": f"failed_http_{meta['status']}"}, None, None)
        self.stats["from_cache" if meta["from_cache"] else "fetched"] += 1
        header = parse_sgml_header(hdr_raw.decode("latin-1"))
        form = row["form"]
        need_body = not header_only
        if form in ("8-K", "8-K/A") and need_body and header["items"] and row["filing_date"] >= ITEM_1_01_EFFECTIVE:
            need_body = bool({"1.01", "1.02"} & set(header["items"]))
        if form == "425":
            pair = tuple(sorted(p["cik"] for p in header["parties"] if p.get("cik")))
            if pair in first_425_seen:
                need_body = False
            first_425_seen.add(pair)
        text = None
        if need_body:
            body, m2 = self._get(base, cache_key=base + "#body", headers={"Range": f"bytes=0-{BODY_BYTES}"}, cache_statuses=(200, 206))
            if m2["status"] in (200, 206):
                self.stats["from_cache" if m2["from_cache"] else "fetched"] += 1
                text = html_to_text(body.decode("latin-1"))
        rec = build_record({**row, "fetch_status": "fetched"}, header, text)
        if header_only:
            rec["notes_fetch"] = "header_only_via_index-headers.html (.txt unavailable)"
        rec["body_fetched"] = text is not None
        pp.write_text(json.dumps(rec))
        return rec

    def enrich(self, selected: pd.DataFrame) -> list[dict]:
        recs, first_425 = [], set()
        todo = selected[selected["fetch_status"] == "pending"]
        accs = list(dict.fromkeys(todo["accession_number"]))
        # prioritise signal forms so --max-filings smoke runs still produce linkable deals
        order = {"SC TO-T": 0, "DEFM14A": 1, "PREM14A": 1, "S-4": 2, "425": 3, "SC 14D9": 3}
        form_of = dict(zip(todo["accession_number"], todo["form"]))
        accs.sort(key=lambda a: order.get(form_of[a], 9))
        if self.max_filings:
            accs = accs[: self.max_filings]
        by_acc = dict(tuple(todo.groupby("accession_number")))
        n = len(accs)
        for i, acc in enumerate(accs, 1):
            try:
                recs.append(self.enrich_accession(acc, by_acc[acc], first_425))
            except CrawlBlocked:
                raise
            except RuntimeError as e:
                self.stats["fetch_failed"] += 1
                self.failures.append(dict(kind="filing", key=acc, reason="request_failed", detail=str(e)[:200]))
            if i % 25 == 0 or i == n:
                log.info("enriched %d/%d filings", i, n)
        done = {r["accession_number"] for r in recs}
        for acc, rows in selected.groupby("accession_number"):          # non-fetched (resolution etc.)
            st = rows.iloc[0]["fetch_status"]
            if st == "index_only":
                r0 = rows.iloc[0]
                recs.append(build_record(dict(cik=r0["cik"], form=r0["form"], filing_date=r0["filing_date"], accession_number=acc,
                                              url=r0["url"], source="+".join(sorted(set(rows["source"].astype(str)))),
                                              ciks=list(dict.fromkeys(rows["cik"])), fetch_status="index_only"), None, None))
        self._selected_done = done
        return recs

    # ---- ledgers ------------------------------------------------------------------------
    def filing_ledger(self, selected: pd.DataFrame, recs: list[dict]) -> pd.DataFrame:
        st = {r["accession_number"]: r["fetch_status"] for r in recs}
        led = selected.copy()
        led["fetch_status"] = [st.get(a, "not_fetched_limit" if s == "pending" else s)
                               for a, s in zip(led["accession_number"], led["fetch_status"])]
        item_map = {r["accession_number"]: ",".join(r["items"]) for r in recs if r["items"]}
        led["items"] = [item_map.get(a) or i for a, i in zip(led["accession_number"], led["items"])]
        led["retrieved_at"] = led["retrieved_at"].fillna(utcnow_iso())
        led = led.drop_duplicates(["accession_number", "cik"])
        cols = ["cik", "company_name", "form", "filing_date", "accession_number", "items", "url", "source", "fetch_status", "retrieved_at"]
        led["items"] = led["items"].where(led["items"].notna() & (led["items"] != ""), None)
        return led[cols].sort_values(["filing_date", "accession_number"]).reset_index(drop=True)

    def run(self) -> dict:
        parts = [self.crawl_index()]
        if self.use_efts:
            parts.append(self.crawl_efts())
        universe = pd.concat([p for p in parts if len(p)], ignore_index=True)
        if len(universe):
            if "items" not in universe:
                universe["items"] = None
            universe["source"] = universe["source"].astype(str)
            universe = (universe.groupby(["accession_number", "cik"], as_index=False, sort=False)
                        .agg({"company_name": "first", "form": "first", "filing_date": "first", "url": "first",
                              "items": "first", "source": lambda x: "+".join(sorted(set("+".join(x).split("+")))),
                              "retrieved_at": "first"}))
        selected = self.select(universe) if len(universe) else universe.assign(fetch_status="")
        recs = self.enrich(selected) if len(selected) else []
        cands, excl = assemble_deals(recs, self.end)
        ledger = self.filing_ledger(selected, recs) if len(selected) else pd.DataFrame()
        excl += self.failures
        return dict(candidates=cands, filing_ledger=ledger, exclusions=pd.DataFrame(
            [{**e, "recorded_at": utcnow_iso()} for e in excl], columns=["kind", "key", "reason", "detail", "recorded_at"]),
            stats=self.stats)
