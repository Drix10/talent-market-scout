from scout.analysis.stats import employer_name, compute_stats
from scout.schemas import PayMention, Posting, PostingExtraction, StatsInputs

AS_OF = "2026-12-12T00:00:00+00:00"


def _post(key, title, company, days, text="", lo=None, hi=None, predicted=False) -> Posting:
    created = f"2026-12-{12 - days:02d}T00:00:00+00:00"
    return Posting(key=key, id=key, title=title, company=company, created=created, description=text,
                   salary_min=lo, salary_max=hi, salary_is_predicted=predicted, url=f"https://x/{key}")


def _inputs(**kw) -> StatsInputs:
    base = dict(as_of=AS_OF, role="r", location="l", country="us", target_currency="USD", fx_rates={"USD": 1.0})
    return StatsInputs(**{**base, **kw})


def sample_inputs() -> StatsInputs:
    """Five postings, three extracted. Hand-computed values are asserted in the tests below."""
    quote = PayMention(quote="$40 an hour", min_amount=40, currency="USD", period="hour")
    return _inputs(
        role="Data Analyst", location="Austin", fx_source="no conversion", window_days=30, market_total=1000,
        market_last_7_days=250, fetched=20, unique=8, relevant=5,
        postings=[
            _post("p1", "Data analyst", "Acme", 2, "We need SQL and Python skills.", 50_000, 70_000),
            _post("p2", "data analyst", "ACME", 4, "sql, Postgres, PostgreSQL", 80_000, 100_000),
            _post("p3", "Senior Data Analyst", "Beta", 6, "Python, k8s. Pays $40 an hour."),
            _post("p4", "Data Analyst", "Gamma", 8, "", 120_000, 130_000, predicted=True),
            _post("p5", "Data Analyst", "", 10),
        ],
        extractions=[
            PostingExtraction(key="p1", seniority="mid", work_mode="remote", skills=["SQL", "Python"]),
            PostingExtraction(key="p2", work_mode="onsite", skills=["sql", "Postgres", "PostgreSQL"]),
            PostingExtraction(key="p3", seniority="senior", work_mode="remote", skills=["Python", "k8s"], pay=quote),
        ],
        skill_aliases={"sql": "SQL", "python": "Python", "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "k8s": "Kubernetes"},
    )


def test_sample_demand():
    d = compute_stats(sample_inputs()).demand
    assert (d.market_total, d.market_last_7_days, d.fresh_share) == (1000, 250, 0.25)
    assert (d.fetched, d.unique, d.relevant, d.analysed) == (20, 8, 5, 3)
    assert d.median_age_days == 6.0  # ages 2, 4, 6, 8, 10
    assert d.distinct_employers == 3  # Acme/ACME merge, empty name ignored
    assert [(e.name, e.count, e.share) for e in d.top_employers] == [("Acme", 2, 0.4), ("Beta", 1, 0.2), ("Gamma", 1, 0.2)]
    assert d.top_employers[0].keys == ["p1", "p2"]


def test_sample_pay():
    pay = compute_stats(sample_inputs()).pay
    # annual mids: 60,000 (api), 90,000 (api), 83,200 (text, 40 x 2080); p4 is a prediction
    assert pay.disclosed == 3 and pay.disclosure_share == 0.6
    assert (pay.from_api, pay.from_text, pay.period_inferred, pay.excluded_predicted) == (2, 1, 2, 1)
    assert pay.period == "year"  # one hourly point out of three is not more than half
    assert pay.median == 83_200
    assert pay.p25 == 71_600  # 60,000 + 0.5 * (83,200 - 60,000)
    assert pay.p75 == 86_600  # 83,200 + 0.5 * (90,000 - 83,200)
    assert (pay.low, pay.high) == (60_000, 90_000)
    assert pay.seniority_filter is None and len(pay.points) == 3


def test_sample_skills_count_once_per_posting_and_merge_variants():
    skills = compute_stats(sample_inputs()).skills
    assert [(s.name, s.count, s.share) for s in skills] == [
        ("Python", 2, 0.6667), ("SQL", 2, 0.6667), ("Kubernetes", 1, 0.3333), ("PostgreSQL", 1, 0.3333)]
    by_name = {s.name: s for s in skills}
    assert by_name["PostgreSQL"].variants == ["PostgreSQL", "Postgres"]  # sorted, capital S first; two spellings, one posting
    assert by_name["PostgreSQL"].keys == ["p2"]
    assert by_name["SQL"].variants == ["SQL", "sql"] and by_name["SQL"].keys == ["p1", "p2"]


def test_sample_titles_seniority_work_mode():
    s = compute_stats(sample_inputs())
    assert [(t.name, t.count, t.share) for t in s.titles] == [("Data Analyst", 4, 0.8), ("Senior Data Analyst", 1, 0.2)]
    assert [(i.name, i.count) for i in s.seniority] == [("mid", 1), ("senior", 1), ("unspecified", 1)]
    assert [(i.name, i.count, i.share) for i in s.work_mode] == [("remote", 2, 0.6667), ("onsite", 1, 0.3333)]


def test_hourly_display_period_and_quartiles():
    posts = [_post(f"h{i}", "Analyst", f"Co{i}", 1, lo=pay, hi=pay) for i, pay in enumerate([20, 25, 30])]
    pay = compute_stats(_inputs(postings=posts)).pay
    assert pay.period == "hour"
    assert (pay.median, pay.p25, pay.p75, pay.low, pay.high) == (25, 22.5, 27.5, 20, 30)
    assert pay.points[0].mid == 41_600  # points stay annual


def test_single_point_has_equal_quantiles():
    pay = compute_stats(_inputs(postings=[_post("a", "T", "C", 1, lo=90_000, hi=90_000)])).pay
    assert pay.median == pay.p25 == pay.p75 == pay.low == pay.high == 90_000


def _senior_inputs(requested) -> StatsInputs:
    posts, exts = [], []
    for i in range(12):
        senior = i < 10
        pay = 100_000 + i * 1_000 if senior else 30_000
        posts.append(_post(f"s{i}", "Analyst", f"Co{i}", 1, lo=pay, hi=pay))
        exts.append(PostingExtraction(key=f"s{i}", seniority="senior" if senior else "junior"))
    return _inputs(requested_seniority=requested, postings=posts, extractions=exts)


def test_seniority_filter_applies_with_ten_points():
    pay = compute_stats(_senior_inputs("senior")).pay
    assert pay.seniority_filter == "senior" and pay.disclosed == 10 and pay.disclosure_share == 1.0
    assert (pay.median, pay.p25, pay.p75) == (104_500, 102_250, 106_750)


def test_seniority_filter_ignored_when_unspecified_or_too_few():
    pay = compute_stats(_senior_inputs("unspecified")).pay
    assert pay.seniority_filter is None and pay.disclosed == 12 and pay.median == 103_500
    assert compute_stats(_senior_inputs("junior")).pay.seniority_filter is None  # only 2 junior points


def test_excluded_counters():
    posts = [_post("a", "T", "C", 1, lo=2, hi=3), _post("b", "T", "C", 1, lo=90_000, hi=90_000)]
    pay = compute_stats(_inputs(fx_rates={}, postings=posts)).pay
    assert pay.excluded_implausible == 2 and pay.disclosed == 0 and pay.median is None  # b has no fx rate


def test_unparsable_dates_are_skipped():
    posts = [Posting(key="a", id="a", title="T", created="not a date"), _post("b", "T", "C", 3)]
    assert compute_stats(_inputs(postings=posts)).demand.median_age_days == 3.0


def test_empty_market():
    s = compute_stats(_inputs())
    assert s.demand.analysed == 0 and s.demand.fresh_share is None and s.demand.median_age_days is None
    assert s.pay.currency == "USD" and s.pay.median is None and s.pay.disclosure_share == 0.0
    assert s.skills == [] and s.titles == [] and s.seniority == [] and s.work_mode == []


def test_zero_market_total_gives_no_fresh_share():
    assert compute_stats(_inputs(market_total=0, market_last_7_days=0)).demand.fresh_share is None


def test_fresh_share_capped_at_one():
    assert compute_stats(_inputs(market_total=10, market_last_7_days=12)).demand.fresh_share == 1.0


def test_exactly_reproducible():
    for inputs in (sample_inputs(), _senior_inputs("senior")):
        first = compute_stats(inputs)
        assert compute_stats(inputs) == first
        assert compute_stats(StatsInputs.model_validate_json(inputs.model_dump_json())) == first


def test_skill_shares_are_of_postings_that_name_a_skill():
    inputs = sample_inputs()
    silent = inputs.postings[0].model_copy(update={"key": "quiet", "id": "quiet"})  # a posting whose text names no skill
    inputs.postings.append(silent)
    inputs.extractions.append(inputs.extractions[0].model_copy(update={"key": "quiet", "skills": []}))
    before, after = compute_stats(sample_inputs()), compute_stats(inputs)
    assert after.skill_postings == before.skill_postings  # the silent posting does not count as naming a skill
    assert [(s.name, s.share) for s in after.skills] == [(s.name, s.share) for s in before.skills]


def test_employer_name_drops_legal_words():
    assert employer_name("Oracle Corporation") == employer_name("Oracle") == "Oracle"
    assert employer_name("VDart Software Services Pvt. Ltd.") == "VDart Software Services"
    assert employer_name("Limited") == "Limited"  # never reduced to nothing
