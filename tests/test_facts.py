import pytest

from scout.analysis.facts import build_facts, format_money, format_share, found, salary_band, stats_assumptions
from scout.analysis.grounding import numbers_in, ungrounded
from scout.analysis.stats import compute_stats
from scout.schemas import Posting, PostingExtraction, StatsInputs
from tests.test_stats import AS_OF, sample_inputs


@pytest.mark.parametrize("amount, currency, period, expected", [
    (85_000, "USD", "year", "$85,000 a year"),
    (85_123, "USD", "year", "$85,100 a year"),  # 3 significant figures
    (1_250_000, "INR", "year", "₹12.5 lakh a year"),
    (85_000, "INR", "year", "₹85,000 a year"),
    (1_234_567, "INR", "year", "₹12.3 lakh a year"),
    (18.5, "GBP", "hour", "£18.50 an hour"),
    (50_000, "EUR", "year", "€50,000 a year"),
    (95_000, "CAD", "year", "CAD 95,000 a year"),
    (24.456, "CAD", "hour", "CAD 24.46 an hour"),
])
def test_format_money(amount, currency, period, expected):
    assert format_money(amount, currency, period) == expected


def test_format_share():
    assert format_share(0.4167) == "42%"
    assert format_share(0.5) == "50%"
    assert format_share(1.0) == "100%"


def _facts(inputs):
    stats = compute_stats(inputs)
    return stats, {f.id: f for f in build_facts(stats, inputs)}


def test_sample_fact_ids_and_content():
    stats, facts = _facts(sample_inputs())
    assert list(facts) == ["demand.volume", "demand.freshness", "employers.top", "pay.range", "pay.transparency",
                           "skills.top", "titles.common", "seniority.mix", "work_mode.mix", "search.scope"]
    assert facts["demand.volume"].statement.startswith("Adzuna counts 1,000 live postings for Data Analyst in Austin over the last 30 days.")
    assert "unique postings sampled" in facts["demand.volume"].statement
    assert facts["demand.volume"].confidence == "High" and facts["demand.volume"].base == 1000
    assert "25% of those postings (250 of 1,000)" in facts["demand.freshness"].statement
    assert "Acme (2 postings), Beta (1 posting) and Gamma (1 posting)" in facts["employers.top"].statement
    assert "3 distinct employers" in facts["employers.top"].statement
    pay = facts["pay.range"]
    assert "median is $83,200 a year" in pay.statement and "between $71,600 and $86,600" in pay.statement
    assert {83_200, 71_600, 86_600, 3, 50} <= set(pay.numbers)
    assert (pay.postings_count, pay.base, pay.confidence) == (3, 3, "Low") and pay.keys == ["p1", "p2", "p3"]
    assert facts["pay.transparency"].statement == "60% of the 5 postings state pay (3 postings)."
    assert facts["skills.top"].statement.endswith("No skill is named in 3 or more of them.")  # the top two have 2 each
    assert facts["titles.common"].statement.startswith("The most common advertised titles are Data Analyst (4 postings)")
    assert facts["seniority.mix"].statement == "Among the 2 postings that state a level, the split is 1 mid (50%) and 1 senior (50%)."
    assert facts["work_mode.mix"].statement == "Of 3 postings analysed, 3 state a work mode: 2 remote (67%) and 1 onsite (33%)."
    assert facts["pay.transparency"].base == 5  # the share is of all 5 postings, not of the 3 that state pay
    assert "only 5 relevant postings" in facts["search.scope"].statement
    assert facts["skills.top"].base == 3


def test_every_statement_is_grounded_in_its_own_numbers():
    for inputs in (sample_inputs(), _inr_inputs(), _hourly_inputs(), _widened_inputs()):
        _, facts = _facts(inputs)
        assert facts
        for f in facts.values():
            assert ungrounded(f.statement, f.numbers) == [], f.statement
            assert set(numbers_in(f.statement)) <= set(f.numbers)


def _inputs(posts, **kw) -> StatsInputs:
    base = dict(as_of=AS_OF, role="Engineer", location="Pune", country="in", target_currency="INR", fx_rates={"INR": 1.0},
                relevant=len(posts), postings=posts, market_total=2500, market_last_7_days=500)
    return StatsInputs(**{**base, **kw})


def _inr_inputs() -> StatsInputs:
    posts = [Posting(key=f"i{i}", id=str(i), title="Engineer", company=f"C{i}", salary_min=m, salary_max=m)
             for i, m in enumerate([1_000_000, 1_100_000, 1_200_000, 1_300_000, 1_400_000, 1_500_000])]
    return _inputs(posts)


def _hourly_inputs() -> StatsInputs:
    posts = [Posting(key=f"h{i}", id=str(i), title="Nurse", company="Hospital", salary_min=m, salary_max=m)
             for i, m in enumerate([18.5, 20, 22.25])]
    return _inputs(posts, country="gb", target_currency="GBP", fx_rates={"GBP": 1.0})


def _widened_inputs() -> StatsInputs:
    exts = [PostingExtraction(key="w0", skills=["Python 3", "C++"], seniority="senior", work_mode="hybrid")]
    posts = [Posting(key="w0", id="0", title="Dev II", company="Acme & Co")]
    return _inputs(posts, scope_widened=True, extractions=exts)


def test_indian_lakh_statement_round_trips_through_the_parser():
    stats, facts = _facts(_inr_inputs())
    assert stats.pay.median == 1_250_000
    pay = facts["pay.range"]
    assert "median is ₹12.5 lakh a year" in pay.statement
    assert 12.5 in pay.numbers and 1_250_000 in pay.numbers
    assert ungrounded("The median is 12.5 lakh a year", pay.numbers) == []


def test_hourly_statement():
    _, facts = _facts(_hourly_inputs())
    assert "median is £20.00 an hour, and the middle 50% of postings pay between £19.25 and £21.12" in facts["pay.range"].statement


def test_too_few_pay_points():
    posts = [Posting(key="a", id="a", title="T", company="C", salary_min=90_000, salary_max=90_000), Posting(key="b", id="b", title="T")]
    _, facts = _facts(_inputs(posts, country="us", target_currency="USD", fx_rates={"USD": 1.0}))
    assert facts["pay.range"].statement == "Only 1 of the 2 postings state pay, too few to give a reliable pay range."
    _, facts = _facts(_inputs([Posting(key="b", id="b", title="T")], country="us", target_currency="USD"))
    assert facts["pay.range"].statement.startswith("None of the 1 postings state pay")


def test_mixed_pay_lowers_confidence_reason():
    posts = [Posting(key=f"m{i}", id=str(i), title="T", salary_min=m, salary_max=m) for i, m in enumerate([20_000, 40_000, 60_000, 80_000, 100_000])]
    _, facts = _facts(_inputs(posts, country="us", target_currency="USD", fx_rates={"USD": 1.0}))
    assert "varies widely" in facts["pay.range"].confidence_reason  # IQR 40,000 > 60% of median 60,000


def test_empty_market_only_reports_scope():
    _, facts = _facts(_inputs([], market_total=None, market_last_7_days=None))
    assert list(facts) == ["search.scope"]


def test_widened_scope_fact_and_confidence():
    _, facts = _facts(_widened_inputs())
    assert "widened beyond the requested location" in facts["search.scope"].statement
    assert facts["demand.volume"].confidence == "Medium"  # 2,500 postings is High, lowered one level for the widened scope
    assert "widened" in facts["demand.volume"].confidence_reason


def test_salary_band():
    stats = compute_stats(_inr_inputs())
    band, why = salary_band(stats)
    assert why == "" and band.currency == "INR" and band.period == "year"
    assert (band.low, band.high) == (stats.pay.p25, stats.pay.p75)
    assert band.basis == "middle 50% of 6 postings that state pay"
    band, why = salary_band(compute_stats(sample_inputs()))  # only 3 disclosed
    assert band is None and "Too few postings state pay (3)" in why


def test_assumptions():
    inputs = sample_inputs()
    text = " ".join(stats_assumptions(compute_stats(inputs), inputs))
    assert "Pay is shown per year in USD." in text
    assert "annualised" in text and "hour x2080" in text
    assert "inferred from its size" in text
    assert "1 Adzuna salary estimates were excluded" in text
    assert "first 500 characters" in text
    assert "converted" not in text  # everything is already in USD


def test_found_wording_handles_none_one_and_several():
    assert found(0) == "no relevant postings were found"
    assert found(1) == "only 1 relevant posting was found"
    assert found(7) == "only 7 relevant postings were found"


def _scope_statement(n: int, widened: bool) -> str:
    posts = [Posting(key=f"k{i}", id=str(i), title="Engineer", company=f"C{i}", location="Pune",
                     created="2026-11-20T00:00:00Z") for i in range(n)]
    inputs = _inputs(posts, scope_widened=widened)
    return {f.id: f.statement for f in build_facts(compute_stats(inputs), inputs)}["search.scope"]


def test_scope_fact_separates_too_few_from_widened():
    assert _scope_statement(0, widened=True).startswith("These figures are directional: no relevant postings were found, even after")
    assert _scope_statement(4, widened=False) == "These figures are directional: only 4 relevant postings were found."
    assert "directional" not in _scope_statement(40, widened=True) and "wider area" in _scope_statement(40, widened=True)


def test_skills_fact_lists_only_skills_at_or_above_the_floor(monkeypatch):
    monkeypatch.setattr("scout.config.MIN_LEAD_SKILL_POSTINGS", 2)
    statement = _facts(sample_inputs())[1]["skills.top"].statement
    assert "the most requested skills are Python (2 postings, 67%) and SQL (2 postings, 67%)." in statement
