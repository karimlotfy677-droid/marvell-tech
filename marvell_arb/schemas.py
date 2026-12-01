"""Explicit column schemas for every CSV the pipeline writes, plus validation.

Conventions (spec s2.2 / s13): UTF-8, header row, ISO dates (YYYY-MM-DD) and ISO
timestamps with timezone, decimal fractions, booleans true/false, missing = blank
(never 0 / N/A / -999). Every daily/event record carries an as-of / availability date.

Column type codes: str, date, datetime, float, int, bool.
"""
from __future__ import annotations
import re
from datetime import date, datetime
import pandas as pd

DEAL_OUTCOMES = ["completed", "terminated", "withdrawn", "active"]
CONSIDERATION_TYPES = ["cash", "stock", "mixed"]
VERIFICATION = ["verified_sec_filing", "curated_public_record_unverified_against_filing"]
SENTINELS = {"N/A", "NA", "n/a", "nan", "NaN", "-999", "None", "null"}

SCHEMAS: dict[str, dict] = {
    "deal_universe": {
        "columns": [
            ("deal_id", "str"), ("acquirer_name", "str"), ("target_name", "str"),
            ("acquirer_ticker", "str"), ("target_ticker", "str"),
            ("announce_date", "date"), ("offer_price_per_share", "float"),
            ("exchange_ratio", "float"), ("cash_per_share", "float"),
            ("consideration_type", "str"), ("outcome", "str"), ("resolution_date", "date"),
            ("target_public", "bool"), ("currency", "str"),
            ("verification_status", "str"), ("sources", "str"), ("notes", "str"),
        ],
        "required": ["deal_id", "acquirer_name", "target_name", "announce_date",
                     "consideration_type", "outcome", "target_public", "verification_status",
                     "sources"],
        "unique": ["deal_id"],
        "enums": {"consideration_type": CONSIDERATION_TYPES, "outcome": DEAL_OUTCOMES,
                  "verification_status": VERIFICATION},
    },
    "deal_party_cik": {
        "columns": [
            ("deal_id", "str"), ("role", "str"), ("name", "str"), ("ticker", "str"),
            ("cik", "str"), ("status", "str"), ("method", "str"), ("matched_sec_name", "str"),
            ("name_similarity", "float"), ("mapping_as_of", "date"), ("notes", "str"),
        ],
        "required": ["deal_id", "role", "name", "status", "mapping_as_of"],
        "unique": ["deal_id", "role"],
        "enums": {"role": ["acquirer", "target"],
                  "status": ["resolved", "unresolved", "conflict_needs_review", "not_applicable"]},
        "regex": {"cik": r"^\d{10}$"},
    },
    "daily_prices": {
        "columns": [
            ("provider_symbol", "str"), ("date", "date"), ("asof_date", "date"),
            ("open", "float"), ("high", "float"), ("low", "float"),
            ("close", "float"), ("adj_close", "float"), ("volume", "float"),
            ("dividends", "float"), ("stock_splits", "float"),
            ("source", "str"), ("retrieved_at", "datetime"),
        ],
        "required": ["provider_symbol", "date", "asof_date", "source", "retrieved_at"],
        "unique": ["provider_symbol", "date"],
    },
    "price_coverage": {
        "columns": [
            ("series_id", "str"), ("kind", "str"), ("provider_symbol", "str"),
            ("status", "str"), ("n_rows", "int"), ("first_date", "date"), ("last_date", "date"),
            ("retrieved_at", "datetime"), ("detail", "str"), ("provider", "str"),
        ],
        "required": ["series_id", "kind", "provider_symbol", "status", "n_rows", "retrieved_at"],
        "unique": ["series_id"],
        "enums": {"kind": ["target", "acquirer", "benchmark"],
                  "status": ["ok", "no_data", "error", "skipped_no_ticker", "suspect_ticker_reuse",
                             "provider_blocked", "provider_rate_limited"],
                  "provider": ["yahoo", "stooq", "alphavantage"]},
    },
    "deal_spread_daily": {
        "columns": [
            ("deal_id", "str"), ("date", "date"), ("consideration_type", "str"),
            ("target_close", "float"), ("acquirer_close", "float"),
            ("cash_per_share", "float"), ("exchange_ratio", "float"),
            ("implied_consideration", "float"), ("gross_spread", "float"), ("spread_pct", "float"),
            ("expected_close_date", "date"), ("expected_close_basis", "str"),
            ("days_to_expected_close", "int"), ("annualized_spread", "float"),
            ("annualized_spread_compound", "float"),
            ("hedge_ratio", "float"), ("trading_days_since_announcement", "int"),
            ("target_provider", "str"), ("acquirer_provider", "str"), ("deal_status_asof", "str"),
        ],
        "required": ["deal_id", "date", "consideration_type", "target_close", "implied_consideration",
                     "gross_spread", "spread_pct", "hedge_ratio", "deal_status_asof"],
        "unique": ["deal_id", "date"],
    },
    "macro_series_master": {
        "columns": [
            ("series_id", "str"), ("family", "str"), ("description", "str"),
            ("frequency", "str"), ("conservative_lag_days", "int"),
            ("first_observation", "date"), ("last_observation", "date"), ("n_obs", "int"),
            ("n_missing", "int"), ("vintage_mode", "str"), ("source_url", "str"),
            ("retrieved_at", "datetime"),
        ],
        "required": ["series_id", "family", "frequency", "conservative_lag_days", "vintage_mode",
                     "source_url", "retrieved_at"],
        "unique": ["series_id"],
        "enums": {"vintage_mode": ["latest_revised_with_conservative_lag", "alfred_true_vintage"]},
    },
    "macro_observations": {
        "columns": [
            ("series_id", "str"), ("observation_date", "date"), ("value", "float"),
            ("available_date", "date"), ("availability_basis", "str"),
            ("vintage_date", "date"), ("retrieved_at", "datetime"),
        ],
        "required": ["series_id", "observation_date", "available_date", "availability_basis",
                     "retrieved_at"],
        "unique": ["series_id", "observation_date", "vintage_date"],
        "enums": {"availability_basis": ["conservative_lag_rule", "alfred_realtime_start"]},
    },
    "edgar_filing_index": {
        "columns": [
            ("cik", "str"), ("company_name", "str"), ("form", "str"), ("filing_date", "date"),
            ("accepted_at", "datetime"), ("accession_number", "str"), ("primary_document", "str"),
            ("items", "str"), ("url", "str"), ("source", "str"), ("retrieved_at", "datetime"),
        ],
        "required": ["cik", "form", "filing_date", "accession_number", "url", "source",
                     "retrieved_at"],
        "unique": ["accession_number", "cik"],
        "regex": {"cik": r"^\d{10}$", "accession_number": r"^\d{10}-\d{2}-\d{6}$"},
    },
    "edgar_candidate_deals": {
        # First 17 columns == deal_universe (feeds the pipeline directly); then provenance.
        # Unlike deal_universe, only ids/names/date are required: unparseable fields stay BLANK
        # and the reviewer must fill them before merging (scripts/21).
        "columns": [
            ("deal_id", "str"), ("acquirer_name", "str"), ("target_name", "str"),
            ("acquirer_ticker", "str"), ("target_ticker", "str"),
            ("announce_date", "date"), ("offer_price_per_share", "float"),
            ("exchange_ratio", "float"), ("cash_per_share", "float"),
            ("consideration_type", "str"), ("outcome", "str"), ("resolution_date", "date"),
            ("target_public", "bool"), ("currency", "str"),
            ("verification_status", "str"), ("sources", "str"), ("notes", "str"),
            ("acquirer_cik", "str"), ("target_cik", "str"), ("source_accessions", "str"),
            ("source_forms", "str"), ("source_urls", "str"), ("first_accepted_at", "datetime"),
            ("outcome_signal", "str"), ("extraction_confidence", "str"),
            ("party_method", "str"), ("discovery_paths", "str"), ("review_decision", "str"),
        ],
        "required": ["deal_id", "acquirer_name", "target_name", "announce_date",
                     "verification_status", "sources", "source_accessions", "extraction_confidence"],
        "unique": ["deal_id"],
        "enums": {"consideration_type": CONSIDERATION_TYPES, "outcome": DEAL_OUTCOMES,
                  "verification_status": ["inferred_unverified"],
                  "extraction_confidence": ["high", "medium", "low"]},
        "regex": {"acquirer_cik": r"^\d{10}$", "target_cik": r"^\d{10}$"},
    },
    "edgar_filing_ledger": {
        "columns": [
            ("cik", "str"), ("company_name", "str"), ("form", "str"), ("filing_date", "date"),
            ("accession_number", "str"), ("items", "str"), ("url", "str"), ("source", "str"),
            ("fetch_status", "str"), ("retrieved_at", "datetime"),
        ],
        "required": ["cik", "form", "filing_date", "accession_number", "url", "source",
                     "fetch_status", "retrieved_at"],
        "unique": ["accession_number", "cik"],
        "regex": {"cik": r"^\d{10}$", "accession_number": r"^\d{10}-\d{2}-\d{6}$"},
    },
    "edgar_exclusion_ledger": {
        "columns": [
            ("kind", "str"), ("key", "str"), ("reason", "str"), ("detail", "str"),
            ("recorded_at", "datetime"),
        ],
        "required": ["kind", "key", "reason", "recorded_at"],
    },
}


def columns(name: str) -> list[str]:
    return [c for c, _ in SCHEMAS[name]["columns"]]


def _isnull(v) -> bool:
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        pass
    return isinstance(v, str) and v.strip() == ""


def _check_type(v, t: str) -> bool:
    s = str(v).strip()
    try:
        if t == "str":
            return True
        if t == "date":
            return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", s)) and bool(datetime.strptime(s, "%Y-%m-%d"))
        if t == "datetime":
            # ISO-8601 with timezone (Z or +hh:mm)
            if not re.search(r"(Z|[+-]\d{2}:?\d{2})$", s):
                return False
            datetime.fromisoformat(s.replace("Z", "+00:00"))
            return True
        if t == "float":
            return float(s) == float(s)  # rejects nan
        if t == "int":
            return float(s).is_integer()
        if t == "bool":
            return s in ("true", "false", "True", "False") or isinstance(v, (bool,))
    except (ValueError, TypeError):
        return False
    return False


def validate_df(df: pd.DataFrame, name: str, max_errors: int = 20) -> list[str]:
    """Return a list of human-readable violations (empty list == valid)."""
    spec = SCHEMAS[name]
    exp = columns(name)
    errs: list[str] = []
    if list(df.columns) != exp:
        missing = [c for c in exp if c not in df.columns]
        extra = [c for c in df.columns if c not in exp]
        if missing or extra:
            return [f"column mismatch: missing={missing} extra={extra}"]
        errs.append(f"column order differs from schema: {list(df.columns)}")
    types = dict(spec["columns"])
    for c in spec.get("required", []):
        bad = df[c].map(_isnull).sum()
        if bad:
            errs.append(f"{c}: {bad} null values in required column")
    for c, t in types.items():
        for idx, v in df[c].items():
            if _isnull(v):
                continue
            if isinstance(v, str) and v.strip() in SENTINELS:
                errs.append(f"{c}[{idx}]: sentinel missing value {v!r} (use blank)")
            elif not _check_type(v, t):
                errs.append(f"{c}[{idx}]: {v!r} is not a valid {t}")
            if len(errs) >= max_errors:
                return errs
    for c, allowed in spec.get("enums", {}).items():
        bad = df[c][~df[c].map(_isnull) & ~df[c].isin(allowed)]
        if len(bad):
            errs.append(f"{c}: values outside vocabulary {allowed}: {sorted(set(bad))[:5]}")
    for c, rx in spec.get("regex", {}).items():
        vals = df[c][~df[c].map(_isnull)].astype(str)
        bad = vals[~vals.str.fullmatch(rx)]
        if len(bad):
            errs.append(f"{c}: {len(bad)} values not matching {rx}: {list(bad[:3])}")
    if spec.get("unique"):
        k = spec["unique"]
        dup = df.duplicated(subset=k, keep=False).sum()
        if dup:
            errs.append(f"{dup} rows violate uniqueness on {k}")
    errs += _semantic_checks(df, name)
    return errs[:max_errors]


def _semantic_checks(df: pd.DataFrame, name: str) -> list[str]:
    errs = []
    if name == "deal_universe":
        ann = pd.to_datetime(df["announce_date"], errors="coerce")
        res = pd.to_datetime(df["resolution_date"], errors="coerce")
        active = df["outcome"] == "active"
        if (active & res.notna()).any():
            errs.append("active deals must have null resolution_date")
        if (~active & res.isna()).any():
            errs.append("resolved deals must have a resolution_date")
        if ((res < ann) & res.notna()).any():
            errs.append("resolution_date precedes announce_date")
    if name == "daily_prices":
        d = pd.to_datetime(df["date"], errors="coerce"); a = pd.to_datetime(df["asof_date"], errors="coerce")
        if (a < d).any():
            errs.append("asof_date precedes date (look-ahead / time-travel)")
        hi = pd.to_numeric(df["high"], errors="coerce"); lo = pd.to_numeric(df["low"], errors="coerce")
        if (hi < lo).any():
            errs.append("OHLC violation: high < low")
        if (pd.to_numeric(df["volume"], errors="coerce") < 0).any():
            errs.append("negative volume")
    if name == "macro_observations":
        o = pd.to_datetime(df["observation_date"], errors="coerce"); a = pd.to_datetime(df["available_date"], errors="coerce")
        if (a <= o).any():
            errs.append("available_date must be strictly after observation_date (no same-day availability)")
    return errs
