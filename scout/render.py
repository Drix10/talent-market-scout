"""Deterministic Markdown rendering of a MarketBrief. No model involved."""

from scout.analysis.facts import format_money, format_share
from scout.schemas import MarketBrief


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(c.replace("|", "/") for c in row) + " |" for row in rows]
    return lines + [""]


def _money(value, pay) -> str:
    return "n/a" if value is None else format_money(value, pay.currency, pay.period)


def _bullets(items: list[str]) -> list[str]:
    return [f"- {i}" for i in items] + [""]


def render_markdown(brief: MarketBrief) -> str:
    req, out, notes = brief.request, brief.hiring_outlook, brief.run_notes
    stats, rec = brief.stats, brief.recommendations
    demand, pay = stats.demand, stats.pay
    md = [f"# Talent market brief: {brief.resolved.role}", ""]
    md += [f"Request: {req.role} in {req.location}" + (f" ({req.details})" if req.details else "") + ".", ""]
    md += ["## Summary", "", brief.summary, ""]

    md += ["## Hiring outlook", "", f"**{out.label}** (confidence: {out.confidence}). {out.reason}", ""]
    md += _table(["Signal", "Value", "Points", "Why it matters"], [[s.name, s.value, str(s.points), s.note] for s in out.signals])

    md += ["## Insights", ""]
    for i in brief.insights:
        md += [f"- {i.finding} **[{i.confidence} confidence]**",
               f"  - Postings behind this: {i.postings_count:,}. Why {i.confidence}: {i.confidence_reason}"]
        md += [f"  - Evidence: [{e.title}{' at ' + e.company if e.company else ''}]({e.url})" if e.url
               else f"  - Evidence: {e.title}{' at ' + e.company if e.company else ''}" for e in i.evidence[:3]]
    md += [""]

    md += ["## Recommendations", "", f"- Suggested job title: **{rec.suggested_job_title}**. {rec.title_rationale}".rstrip()]
    if rec.salary_band:
        b = rec.salary_band
        md += [f"- Suggested salary band: {format_money(b.low, b.currency, b.period)} to "
               f"{format_money(b.high, b.currency, b.period)} ({b.basis})."]
    else:
        md += [f"- Salary band: not given. {rec.salary_note}".rstrip()]
    md += [f"- Skills to lead with: {', '.join(rec.lead_skills) or 'none'} ({rec.skills_note}).".replace(" ()", ""), ""]

    md += ["## Market numbers", "", "### Demand", ""]
    md += _table(["Measure", "Value"], [
        ["Live postings in the market", "n/a" if demand.market_total is None else f"{demand.market_total:,}"],
        ["Posted in the last 7 days", "n/a" if demand.fresh_share is None else f"{demand.market_last_7_days:,} ({format_share(demand.fresh_share)})"],
        ["Postings fetched / unique / relevant / analysed", f"{demand.fetched} / {demand.unique} / {demand.relevant} / {demand.analysed}"],
        ["Median age of sampled postings", "n/a" if demand.median_age_days is None else f"{demand.median_age_days:.0f} days"],
        ["Distinct employers in sample", str(demand.distinct_employers)],
    ])
    md += ["### Pay", ""]
    md += _table(["Measure", "Value"], [
        ["Postings stating pay", f"{pay.disclosed} ({format_share(pay.disclosure_share)})"],
        ["Median", _money(pay.median, pay)],
        ["Middle 50%", f"{_money(pay.p25, pay)} to {_money(pay.p75, pay)}" if pay.disclosed else "n/a"],
        ["Lowest / highest", f"{_money(pay.low, pay)} / {_money(pay.high, pay)}" if pay.disclosed else "n/a"],
        ["Source: employer field / posting text", f"{pay.from_api} / {pay.from_text}"],
    ])
    md += ["### Top skills", "", f"{stats.skill_postings:,} of {demand.analysed:,} postings name a skill in the text "
           "provided. Shares are of those postings.", ""]
    md += _table(["Skill", "Postings", "Share", "Spellings merged"], [
        [s.name, str(s.count), format_share(s.share), ", ".join(s.variants) if len(s.variants) > 1 else ""] for s in stats.skills])
    md += ["### Top employers", ""]
    md += _table(["Employer", "Postings"], [[e.name, str(e.count)] for e in demand.top_employers])

    md += ["## Run notes", ""]
    if notes.questions:
        md += ["Clarifying questions:", ""] + _bullets([f"{q.question} Answer: {q.answer}" for q in notes.questions])
    md += ["Searches made:", ""] + _bullets(notes.queries or ["none"])
    md += [f"- API calls: {notes.api_calls} ({notes.cache_hits} served from cache)",
           f"- Postings fetched {notes.postings_fetched}, duplicates removed {notes.duplicates_removed}, "
           f"relevant {notes.postings_relevant}, analysed {notes.postings_analysed}", ""]
    for title, items in (("Broadened searches", notes.broadened), ("Assumptions", notes.assumptions), ("Warnings", notes.warnings)):
        if items:
            md += [f"{title}:", ""] + _bullets(items)
    md += ["---", f"Job data from Adzuna (https://www.adzuna.com). Model: {notes.model or 'n/a'}. Generated {notes.generated_at or 'n/a'}."]
    return "\n".join(md) + "\n"
