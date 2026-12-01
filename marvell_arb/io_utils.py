"""HTTP throttling + caching, and schema-checked CSV I/O."""
from __future__ import annotations
import hashlib, json, logging, threading, time
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import requests

from . import config
from .schemas import SCHEMAS, validate_df

log = logging.getLogger("marvell_arb")


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ThrottledSession:
    """requests wrapper: min-interval throttle, bounded exponential-backoff retries,
    on-disk response cache keyed by URL (cache stores status + body + retrieved_at)."""

    def __init__(self, user_agent: str | None, max_rps: float, cache_dir: Path | None = None,
                 max_retries: int = 4, retry_statuses: tuple = (429, 500, 502, 503, 504),
                 max_backoff: float = 30.0):
        self.s = requests.Session()
        if user_agent:   # FRED stalls on custom UAs (observed); pass None to keep the requests default
            self.s.headers.update({"User-Agent": user_agent})
        self.min_interval = 1.0 / max_rps
        self._last = 0.0
        self._lock = threading.Lock()
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.retry_statuses = tuple(retry_statuses)   # SEC crawler adds 403 (rate-block signal)
        self.max_backoff = max_backoff
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def _wait(self):
        with self._lock:
            dt = time.monotonic() - self._last
            if dt < self.min_interval:
                time.sleep(self.min_interval - dt)
            self._last = time.monotonic()

    def _cache_paths(self, url: str):
        h = hashlib.sha256(url.encode()).hexdigest()[:32]
        return self.cache_dir / f"{h}.body", self.cache_dir / f"{h}.meta.json"

    def get(self, url: str, use_cache: bool = True, cache_key: str | None = None,
            store: bool = True, cache_statuses: tuple = (200,), **kw) -> tuple[bytes, dict]:
        """Return (body, meta). meta has url,status,retrieved_at,sha256,from_cache,retries.
        cache_key: override the cache key (default = url); needed when the same URL is fetched
        with different Range headers. store=False skips writing the cache (huge one-shot files).
        cache_statuses: statuses worth caching (206 for Range requests)."""
        ck = cache_key or url
        if use_cache and self.cache_dir:
            b, m = self._cache_paths(ck)
            if b.exists() and m.exists():
                meta = json.loads(m.read_text()); meta["from_cache"] = True
                return b.read_bytes(), meta
        last_err = None
        for attempt in range(self.max_retries + 1):
            self._wait()
            try:
                r = self.s.get(url, timeout=config.HTTP_TIMEOUT, **kw)
                if r.status_code in self.retry_statuses:
                    last_err = f"HTTP {r.status_code}"
                    delay = min(self.max_backoff, 2 ** attempt)
                    ra = r.headers.get("Retry-After", "")
                    if ra.isdigit():
                        delay = min(self.max_backoff, max(delay, int(ra)))
                    time.sleep(delay)
                    continue
                meta = {"url": url, "status": r.status_code, "retrieved_at": utcnow_iso(),
                        "sha256": hashlib.sha256(r.content).hexdigest(), "from_cache": False,
                        "retries": attempt}
                if r.status_code in cache_statuses and self.cache_dir and store:
                    b, m = self._cache_paths(ck)
                    b.write_bytes(r.content); m.write_text(json.dumps(meta))
                return r.content, meta
            except requests.RequestException as e:
                last_err = repr(e)
                time.sleep(min(self.max_backoff, 2 ** attempt))
        raise RuntimeError(f"GET failed after retries: {url}: {last_err}")


def sec_session() -> ThrottledSession:
    return ThrottledSession(config.SEC_USER_AGENT, config.SEC_MAX_RPS, config.CACHE / "sec")


def write_csv(df: pd.DataFrame, path: Path, schema_name: str) -> Path:
    """Validate against the named schema, enforce column order, then write UTF-8 CSV.
    Missing values are written as blank (never 0 / N/A)."""
    cols = [c for c, _ in SCHEMAS[schema_name]["columns"]]
    if set(df.columns) == set(cols):
        df = df[cols]          # enforce documented column order
    errs = validate_df(df, schema_name)
    if errs:
        raise ValueError(f"{schema_name} schema validation failed for {path}: {errs}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(path, index=False, encoding="utf-8")
    return path


def read_csv(path: Path, schema_name: str) -> pd.DataFrame:
    """Read as strings (no silent coercion), validate, return typed-as-read frame."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    errs = validate_df(df, schema_name)
    if errs:
        raise ValueError(f"{schema_name} schema validation failed for {path}: {errs}")
    return df
