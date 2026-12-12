"""Hiring outlook: a demand-side pressure score. Postings show demand, not candidate supply."""

from typing import Optional

from scout import config
from scout.analysis.facts import found
from scout.schemas import HiringOutlook, MarketStats, Signal, StatsInputs

MIN_SPECIFIED_SENIORITY = 10
MAX_SCORE = config.OUTLOOK_VOLUME_POINTS[0][1] + config.OUTLOOK_EMPLOYER_POINTS[0][1] + 2  # plus fresh and senior


def _points(value: Optional[int], table: tuple[tuple[int, int], ...]) -> int:
    return next((pts for threshold, pts in table if value is not None and value >= threshold), 0)


def decide_outlook(stats: MarketStats, inputs: StatsInputs) -> HiringOutlook:
    d = stats.demand
    volume = _points(d.market_total, config.OUTLOOK_VOLUME_POINTS)
    employers = _points(d.distinct_employers, config.OUTLOOK_EMPLOYER_POINTS)
    signals = [
        Signal(name="Market volume", points=volume, note="live postings for the role in the search window",
               value="unknown" if d.market_total is None else f"{d.market_total:,} postings"),
        Signal(name="Distinct employers", points=employers, note="employers hiring in the sampled postings",
               value=f"{d.distinct_employers} employers"),
    ]
    fresh = d.fresh_share is not None and d.fresh_share >= config.OUTLOOK_FRESH_SHARE
    signals.append(Signal(name="Fresh postings", points=int(fresh), note="share posted in the last 7 days",
                          value="unknown" if d.fresh_share is None else f"{d.fresh_share:.0%}"))
    specified = sum(i.count for i in stats.seniority if i.name != "unspecified")
    senior = sum(i.count for i in stats.seniority if i.name in ("senior", "lead"))
    enough = specified >= MIN_SPECIFIED_SENIORITY
    senior_hit = enough and senior / specified >= config.OUTLOOK_SENIOR_SHARE
    signals.append(Signal(
        name="Senior share", points=int(senior_hit), note="share of senior or lead roles among postings that state a level",
        value=f"{senior / specified:.0%}" if enough else f"unknown ({f'only {specified}' if specified else 'none'} state a level)"))

    score = sum(s.points for s in signals)
    label = "Hard to fill" if score >= config.OUTLOOK_HARD_AT else "Competitive" if score >= config.OUTLOOK_COMPETITIVE_AT else "Favourable"
    thin = d.relevant < config.OUTLOOK_THIN_MARKET_N
    scored = [f"{s.name.lower()} ({s.value}, {s.points} pt{'s' * (s.points != 1)})" for s in signals if s.points]
    reason = (f"Pressure score {score} of {MAX_SCORE}. Scoring signals: {', '.join(scored)}." if scored
              else f"Pressure score {score} of {MAX_SCORE}: no signal scored.")
    if thin:
        label = "Hard to fill"
        signals.append(Signal(name="Thin market", points=0, value=f"{d.relevant} relevant postings",
                              note=f"fewer than {config.OUTLOOK_THIN_MARKET_N} relevant postings, so the market is treated as hard to fill"))
        reason = f"{found(d.relevant).capitalize()}, which makes this a thin market. " + reason
    unknown = [s.name.lower() for s in signals if s.value == "unknown"]  # the counts a failed search would have given
    if unknown:  # a signal with no data scores 0, which must not read as a calm market
        reason += f" Not known, so scored 0: {', '.join(unknown)}."
    sure = d.relevant >= config.MEDIUM_CONFIDENCE_N and not inputs.scope_widened and not unknown
    confidence = "Medium" if sure else "Low"
    return HiringOutlook(label=label, reason=reason, confidence=confidence, score=score, signals=signals)
