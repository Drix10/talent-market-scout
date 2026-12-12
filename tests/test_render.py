from scout.analysis.facts import build_facts, salary_band
from scout.analysis.outlook import decide_outlook
from scout.analysis.stats import compute_stats
from scout.render import render_markdown
from scout.schemas import (EvidenceRef, HiringRequest, Insight, MarketBrief, QA, Recommendations, ResolvedRequest,
                           RunNotes, SalaryBand, StatsInputs)
from tests.test_stats import AS_OF, sample_inputs


def make_brief(inputs: StatsInputs) -> MarketBrief:
    """What write_brief would assemble when the model's wording is rejected: every insight is the fact statement."""
    stats = compute_stats(inputs)
    facts = build_facts(stats, inputs)
    posts = {p.key: p for p in inputs.postings}
    insights = [
        Insight(fact_id=f.id, finding=f.statement, confidence=f.confidence, confidence_reason=f.confidence_reason,
                postings_count=f.postings_count, keys=f.keys,
                evidence=[EvidenceRef(key=k, title=posts[k].title, company=posts[k].company, url=posts[k].url) for k in f.keys[:5]])
        for f in facts
    ]
    band, note = salary_band(stats)
    return MarketBrief(
        request=HiringRequest(role=inputs.role, location=inputs.location, details="senior preferred"),
        resolved=ResolvedRequest(role=inputs.role, location=inputs.location, country=inputs.country),
        summary="Demand is steady.", insights=insights,
        recommendations=Recommendations(suggested_job_title="Data Analyst", salary_band=band, salary_note=note,
                                        lead_skills=[s.name for s in stats.skills[:6]]),
        hiring_outlook=decide_outlook(stats, inputs),
        run_notes=RunNotes(questions=[QA(round=1, question_id="q", question="Which city?", answer="Austin")],
                           queries=["data analyst in Austin"], api_calls=2, cache_hits=1, postings_fetched=20,
                           duplicates_removed=12, postings_relevant=5, postings_analysed=3,
                           assumptions=["Currency assumed USD."], warnings=["One batch failed."],
                           model="test-model", generated_at="2026-12-12T00:00:00Z"),
        stats=stats,
    )


def test_render_full_brief():
    md = render_markdown(make_brief(sample_inputs()))
    for heading in ("# Talent market brief: Data Analyst", "## Summary", "## Hiring outlook", "## Insights",
                    "## Recommendations", "## Market numbers", "### Demand", "### Pay", "### Top skills",
                    "### Top employers", "## Run notes"):
        assert heading in md
    assert "Demand is steady." in md
    assert "**[Low confidence]**" in md and "Postings behind this: 3." in md
    assert "[Data analyst at Acme](https://x/p1)" in md
    assert "| Median | $83,200 a year |" in md
    assert "| Middle 50% | $71,600 a year to $86,600 a year |" in md
    assert "| PostgreSQL | 1 | 33% | PostgreSQL, Postgres |" in md
    assert "| Acme | 2 |" in md
    assert "Salary band: not given. Too few postings state pay (3)" in md
    assert "Which city? Answer: Austin" in md and "One batch failed." in md and "Currency assumed USD." in md
    assert md.rstrip().endswith("Job data from Adzuna (https://www.adzuna.com). Model: test-model. Generated 2026-12-12T00:00:00Z.")
    assert md == render_markdown(make_brief(sample_inputs()))  # deterministic


def test_render_salary_band():
    brief = make_brief(sample_inputs())
    brief.recommendations.salary_band = SalaryBand(
        low=70_000, high=90_000, currency="USD", period="year", basis="middle 50% of 9 postings that state pay")
    assert "Suggested salary band: $70,000 a year to $90,000 a year (middle 50% of 9 postings that state pay)." in render_markdown(brief)


def test_render_empty_market():
    empty = StatsInputs(as_of=AS_OF, role="Data Analyst", location="Austin", country="us", target_currency="USD")
    brief = make_brief(empty)
    md = render_markdown(brief)
    assert "## Insights" in md and "n/a" in md and "Hard to fill" in md
