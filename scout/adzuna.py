"""Adzuna jobs API client: one search call, with retries, a disk cache and typed errors."""

import hashlib
import html
import json
import re
import time
from typing import Optional

import httpx
from pydantic import BaseModel

from scout import config
from scout.schemas import Posting

_sleep = time.sleep  # tests replace this so retries do not wait


class AdzunaError(Exception):
    """kind: not_configured | auth | rate_limit | timeout | http | bad_response | unsupported_country"""

    def __init__(self, kind: str, message: str, retry_after: Optional[float] = None, retryable: bool = False):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after
        self.retryable = retryable


class SearchResult(BaseModel):
    total: Optional[int]  # the API's "count": every posting matching the query, not just this page
    postings: list[Posting]
    cached: bool


def _clean(text: object) -> str:
    """Strip HTML tags (Adzuna wraps highlights in <strong>), unescape entities, collapse whitespace."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", str(text or ""))).split())


def posting_key(title: str, company: str, location: str, fallback_id: str) -> str:
    if company:
        text = " ".join(f"{title}|{company}|{location}".lower().split())
    else:
        text = "id:" + fallback_id  # anonymous postings cannot safely be merged
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _number(value: object) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _link(url) -> str:
    """Adzuna puts the caller's app id in every posting link (utm_source=...). It is not the secret key, but links
    are shown and saved, so it is taken out. The links open without it."""
    url, app_id = str(url or ""), config.ADZUNA_APP_ID
    if not app_id:
        return url
    return url.replace(f"&utm_source={app_id}", "").replace(f"utm_source={app_id}&", "").replace(f"?utm_source={app_id}", "")


def to_posting(raw: dict, *, country: str, query: str) -> Posting:
    title = _clean(raw.get("title"))
    company = _clean((raw.get("company") or {}).get("display_name"))
    location_info = raw.get("location") or {}
    location = _clean(location_info.get("display_name"))
    posting_id = str(raw.get("id", ""))
    return Posting(
        key=posting_key(title, company, location, posting_id),
        id=posting_id,
        title=title,
        company=company,
        location=location,
        area=[_clean(a) for a in location_info.get("area") or []],
        description=_clean(raw.get("description")),
        created=str(raw.get("created") or ""),
        url=_link(raw.get("redirect_url")),
        salary_min=_number(raw.get("salary_min")),
        salary_max=_number(raw.get("salary_max")),
        salary_is_predicted=str(raw.get("salary_is_predicted")).lower() in ("1", "true"),
        contract_type=raw.get("contract_type") or None,
        contract_time=raw.get("contract_time") or None,
        category=(raw.get("category") or {}).get("label") or None,
        country=country,
        query=query,
    )


def _get(url: str, params: dict) -> httpx.Response:
    """The only network call."""
    return httpx.get(url, params=params, timeout=config.ADZUNA_TIMEOUT_S)


def _request_once(url: str, params: dict) -> dict:
    try:
        resp = _get(url, params)
    except httpx.TimeoutException:
        raise AdzunaError("timeout", "Adzuna did not answer in time.", retryable=True)
    except httpx.TransportError:
        raise AdzunaError("timeout", "Could not connect to Adzuna.", retryable=True)
    code = resp.status_code
    if code in (401, 403):
        raise AdzunaError("auth", "Adzuna rejected the API credentials.")
    if code == 429:
        try:
            wait = float(resp.headers.get("Retry-After", ""))
        except ValueError:
            wait = None
        raise AdzunaError("rate_limit", "Adzuna's rate limit was hit.", retry_after=wait, retryable=True)
    if code >= 400:
        raise AdzunaError("http", f"Adzuna returned HTTP {code}.", retryable=code >= 500)
    try:
        data = resp.json()
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise AdzunaError("bad_response", "Adzuna's response was not the expected JSON.")
    return data


def _request(url: str, params: dict) -> dict:
    """Retry rate limits, timeouts and 5xx with backoff 1s, 2s, 4s (or Retry-After, at most 10s)."""
    for attempt in range(config.ADZUNA_RETRIES):
        try:
            return _request_once(url, params)
        except AdzunaError as e:
            if not e.retryable or attempt == config.ADZUNA_RETRIES - 1:
                raise
            _sleep(min(e.retry_after, 10) if e.retry_after is not None else 2 ** attempt)
    raise AdzunaError("http", "No attempts were made.")  # only if ADZUNA_RETRIES is 0


def _cache_path(params: dict):
    wanted = {k: v for k, v in params.items() if k not in ("app_id", "app_key")}
    name = hashlib.sha1(json.dumps(sorted(wanted.items())).encode()).hexdigest()
    return config.DATA_DIR / "cache" / f"{name}.json"


def _read_cache(path, *, fresh_only: bool) -> Optional[dict]:
    try:
        age_hours = (time.time() - path.stat().st_mtime) / 3600
        if fresh_only and age_hours >= config.CACHE_TTL_HOURS:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _result(data: dict, *, country: str, query: str, cached: bool) -> SearchResult:
    count = data.get("count")
    postings = [to_posting(r, country=country, query=query) for r in data["results"] if isinstance(r, dict)]
    return SearchResult(total=count if isinstance(count, int) else None, postings=postings, cached=cached)


def search(*, what: str, country: str, where: str = "", page: int = 1, max_days_old: int = 30,
           distance_km: int = 25, title_only: bool = False) -> SearchResult:
    if country not in config.ADZUNA_COUNTRIES:
        raise AdzunaError("unsupported_country", f"Adzuna has no data for country '{country}'.")
    if not (config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY):
        raise AdzunaError("not_configured", "ADZUNA_APP_ID and ADZUNA_APP_KEY are not set.")
    params: dict = {"results_per_page": config.RESULTS_PER_PAGE, "max_days_old": max_days_old,
                    "content-type": "application/json", ("title_only" if title_only else "what"): what}
    if where:
        params.update({"where": where, "distance": distance_km})
    path = _cache_path(params | {"country": country, "page": page})
    if config.CACHE_TTL_HOURS > 0 and (data := _read_cache(path, fresh_only=True)):
        return _result(data, country=country, query=what, cached=True)
    credentials = {"app_id": config.ADZUNA_APP_ID, "app_key": config.ADZUNA_APP_KEY}
    try:
        data = _request(f"{config.ADZUNA_BASE_URL}/{country}/search/{page}", credentials | params)
    except AdzunaError:
        if stale := _read_cache(path, fresh_only=False):  # an old answer beats none
            return _result(stale, country=country, query=what, cached=True)
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return _result(data, country=country, query=what, cached=False)
