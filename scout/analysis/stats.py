"""Every count, median and share in the brief. Pure and deterministic: same inputs, same output."""

import statistics
from datetime import datetime, timezone
from typing import Optional

from scout import config
from scout.analysis.salary import from_year, pay_point
from scout.analysis.skills import normalise, tidy
from scout.schemas import (CountItem, DemandStats, MarketStats, PayPoint, PayStats, Posting, PostingExtraction,
                           Seniority, SkillStat, StatsInputs)

TOP_SKILLS, TOP_EMPLOYERS, TOP_TITLES = 25, 10, 8
MIN_SENIORITY_POINTS = 10  # below this, filtering by seniority would leave too little to take quartiles of


def _share(count: int, total: int) -> float:
    return round(count / total, 4) if total else 0.0


def _tally(pairs: list[tuple[str, str]], total: int, top: int) -> tuple[list[CountItem], int]:
    """pairs = (display name, posting key). Groups case-insensitively; returns top items and the group count."""
    groups: dict[str, tuple[str, list[str]]] = {}
    for name, key in pairs:
        groups.setdefault(name.lower(), (name, []))[1].append(key)
    items = [CountItem(name=n, count=len(k), share=_share(len(k), total), keys=k) for n, k in groups.values()]
    items.sort(key=lambda i: (-i.count, i.name))
    return items[:top], len(items)


def _parse(iso: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _median_age(postings: list[Posting], as_of: str) -> Optional[float]:
    now = _parse(as_of)
    created = [_parse(p.created) for p in postings if p.created]
    ages = [max(0.0, (now - c).total_seconds() / 86400) for c in created if c and now]
    return round(statistics.median(ages), 2) if ages else None


def count_with_seniority(inputs: StatsInputs, level: Seniority) -> int:
    ext = {e.key: e for e in inputs.extractions}
    return sum(1 for p in inputs.postings if p.key in ext and ext[p.key].seniority == level)


_LEGAL_WORDS = {"inc", "llc", "llp", "ltd", "limited", "corp", "corporation", "co", "company", "pvt", "private", "plc", "gmbh"}


def employer_name(name: str) -> str:
    """Drop trailing legal words, so 'Oracle Corporation' and 'Oracle' count as one employer."""
    words = " ".join(name.split()).split(" ")
    while len(words) > 1 and words[-1].lower().strip(".,") in _LEGAL_WORDS:
        words.pop()
    return " ".join(words).rstrip(",")


def _demand(inputs: StatsInputs, ext: dict[str, PostingExtraction]) -> DemandStats:
    postings = inputs.postings
    total, last7 = inputs.market_total, inputs.market_last_7_days
    comparable = inputs.window_days > 7  # the last-7-days share needs a longer window to compare against
    fresh = min(1.0, last7 / total) if total and last7 is not None and comparable else None
    employers = [(employer_name(p.company), p.key) for p in postings if p.company.strip()]
    top, distinct = _tally(employers, len(postings), TOP_EMPLOYERS)
    return DemandStats(
        window_days=inputs.window_days, market_total=total, market_last_7_days=last7,
        fresh_share=None if fresh is None else round(fresh, 4), fetched=inputs.fetched, unique=inputs.unique,
        relevant=inputs.relevant, analysed=sum(1 for p in postings if p.key in ext),
        median_age_days=_median_age(postings, inputs.as_of), distinct_employers=distinct, top_employers=top,
    )


def _pay(inputs: StatsInputs, ext: dict[str, PostingExtraction]) -> PayStats:
    local = config.ADZUNA_COUNTRIES.get(inputs.country, ("", inputs.target_currency))[1]
    points: list[PayPoint] = []
    predicted = implausible = 0
    for p in inputs.postings:
        point, why = pay_point(p, ext.get(p.key), local_currency=local, fx_rates=inputs.fx_rates)
        if point:
            points.append(point)
        predicted += why == "predicted"
        implausible += why in ("implausible", "no_fx")  # PayStats has no field for "no fx rate"; counted here
    level = inputs.requested_seniority
    by_level = [pt for pt in points if pt.key in ext and ext[pt.key].seniority == level]
    filtered = level != "unspecified" and len(by_level) >= MIN_SENIORITY_POINTS
    if filtered:
        points = by_level
    base = count_with_seniority(inputs, level) if filtered else len(inputs.postings)
    stats = PayStats(
        currency=inputs.target_currency, disclosed=len(points), disclosure_share=_share(len(points), base),
        from_api=sum(pt.source == "api" for pt in points), from_text=sum(pt.source == "text" for pt in points),
        period_inferred=sum(pt.period_inferred for pt in points), excluded_implausible=implausible,
        excluded_predicted=predicted, seniority_filter=level if filtered else None, points=points,
    )
    if points:
        hourly = sum(pt.original_period == "hour" for pt in points) * 2 > len(points)
        stats.period = "hour" if hourly else "year"
        mids = [pt.mid for pt in points]
        q1, q2, q3 = statistics.quantiles(mids, n=4, method="inclusive") if len(mids) > 1 else (mids[0],) * 3
        convert = lambda v: round(from_year(v, stats.period), 2)  # noqa: E731
        stats.median, stats.p25, stats.p75 = convert(q2), convert(q1), convert(q3)
        stats.low, stats.high = convert(min(mids)), convert(max(mids))
    return stats


def _skills(inputs: StatsInputs, ext: dict[str, PostingExtraction]) -> tuple[list[SkillStat], int]:
    """Skill counts, and how many postings name any skill. Shares are of those postings: the API returns
    only the start of each advert, so a posting that names no skill there says nothing about skills."""
    keys: dict[str, list[str]] = {}
    variants: dict[str, set[str]] = {}
    named = 0
    for p in inputs.postings:
        e = ext.get(p.key)
        named += bool(e and e.skills)
        for raw in (e.skills if e else []):
            name = inputs.skill_aliases.get(normalise(raw)) or tidy(raw)
            variants.setdefault(name, set()).add(" ".join(raw.split()))
            if p.key not in keys.setdefault(name, []):  # a skill counts once per posting
                keys[name].append(p.key)
    stats = [SkillStat(name=n, count=len(k), share=_share(len(k), named), keys=k, variants=sorted(variants[n]))
             for n, k in keys.items()]
    stats.sort(key=lambda s: (-s.count, s.name))
    return stats[:TOP_SKILLS], named


def compute_stats(inputs: StatsInputs) -> MarketStats:
    ext = {e.key: e for e in inputs.extractions}
    demand = _demand(inputs, ext)
    analysed_pairs = [(p, ext[p.key]) for p in inputs.postings if p.key in ext]
    titles = [(tidy(" ".join(p.title.split())), p.key) for p in inputs.postings if p.title.strip()]
    seniority = [(e.seniority, p.key) for p, e in analysed_pairs]
    work_mode = [(e.work_mode, p.key) for p, e in analysed_pairs]
    skills, skill_postings = _skills(inputs, ext)
    return MarketStats(
        demand=demand,
        pay=_pay(inputs, ext),
        skills=skills, skill_postings=skill_postings,
        titles=_tally(titles, len(inputs.postings), TOP_TITLES)[0],
        seniority=_tally(seniority, demand.analysed, 99)[0],
        work_mode=_tally(work_mode, demand.analysed, 99)[0],
    )
