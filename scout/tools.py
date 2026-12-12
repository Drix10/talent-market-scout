"""The search tool the fetch agent calls, and the plain function behind it."""

from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field

from scout import adzuna, config
from scout.schemas import FetchRecord

NEXT_STEP = {
    "rate_limit": "Do not repeat this call; continue with what has been found.",
    "timeout": "Do not repeat this call; continue with what has been found.",
    "auth": "Searching is unavailable; stop.",
    "not_configured": "Searching is unavailable; stop.",
    "unsupported_country": "This market has no data; stop.",
    "http": "Do not repeat this call; continue with what has been found.",
    "bad_response": "Do not repeat this call; continue with what has been found.",
    "bad_args": "Fix the arguments and try once more.",
}


class SearchJobsArgs(BaseModel):
    what: str = Field(description="Job title or keywords to search for.")
    where: str = Field("", description="City or region. Empty means the whole country.")
    page: int = Field(1, description="Results page, 1-20. Use page 2, 3... to continue the same query.")
    max_days_old: int = Field(30, description="Only postings created in the last N days, 1-90.")
    distance_km: int = Field(25, description="Radius around 'where' in km, 0-100.")
    title_only: bool = Field(False, description="Match the words in the job title only.")
    country: Annotated[str, InjectedToolArg] = ""  # supplied by the run_tools node, never by the model


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def run_search(*, what: str, country: str, where: str = "", page: int = 1, max_days_old: int = 30,
               distance_km: int = 25, title_only: bool = False) -> tuple[str, dict]:
    """Plain function used by both the tool and the baseline_fetch node. Never raises."""
    page, max_days_old, distance_km = _clamp(page, 1, 20), _clamp(max_days_old, 1, 90), _clamp(distance_km, 0, 100)
    record = FetchRecord(what=what, where=where, country=country, page=page, max_days_old=max_days_old,
                         distance_km=distance_km, title_only=title_only)
    postings = []
    try:
        if not what.strip():
            raise adzuna.AdzunaError("bad_args", "the search text 'what' is empty")
        result = adzuna.search(what=what, country=country, where=where, page=page, max_days_old=max_days_old,
                               distance_km=distance_km, title_only=title_only)
    except adzuna.AdzunaError as e:
        record.ok, record.error_kind, record.error = False, e.kind, str(e)
        content = f"ERROR ({e.kind}): {str(e).rstrip('.')}. {NEXT_STEP.get(e.kind, NEXT_STEP['http'])}"
    else:
        postings = result.postings
        record.returned, record.total_available, record.cached = len(postings), result.total, result.cached
        place = where or config.ADZUNA_COUNTRIES[country][0]
        of_total = f" of {result.total:,} matching" if result.total is not None else " matching"
        with_pay = sum(1 for p in postings if p.salary_min is not None and not p.salary_is_predicted)
        titles = list(dict.fromkeys(p.title for p in postings))[:8]
        content = (f"OK: {len(postings)} postings (page {page}){of_total} '{what}' in {place}, last {max_days_old} days. "
                   f"Employers state pay in {with_pay}. Sample titles: {'; '.join(titles)}")
    return content, {"record": record.model_dump(), "postings": [p.model_dump() for p in postings]}


@tool(response_format="content_and_artifact", args_schema=SearchJobsArgs)
def search_jobs(what: str, where: str = "", page: int = 1, max_days_old: int = 30, distance_km: int = 25,
                title_only: bool = False, country: Annotated[str, InjectedToolArg] = "") -> tuple[str, dict]:
    """Search live job postings in the market the user asked about.

    Use title_only=True to match words in the job title only (fewer, more precise results); leave it False
    to match the description as well. `where` may be a city or a region; empty means the whole country.
    `page` continues a previous query: ask for page 2 of the same query to see more of it.
    Each call spends part of a limited budget, so do not repeat a query that returned nothing new.
    """
    return run_search(what=what, country=country, where=where, page=page, max_days_old=max_days_old,
                      distance_km=distance_km, title_only=title_only)
