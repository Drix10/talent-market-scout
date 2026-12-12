import json

from scout.verify import main, verify_run
from tests.test_render import make_brief
from tests.test_stats import sample_inputs


def _save(tmp_path, brief=None, inputs=None):
    inputs = inputs or sample_inputs()
    brief = brief or make_brief(inputs)
    (tmp_path / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (tmp_path / "evidence.json").write_text(inputs.model_dump_json(), encoding="utf-8")
    return tmp_path


def _edit(path, fn):
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_round_trip_passes(tmp_path):
    assert verify_run(_save(tmp_path)) == []
    assert main([str(tmp_path)]) == 0


def test_tampered_statistic_fails(tmp_path):
    _save(tmp_path)
    _edit(tmp_path / "brief.json", lambda d: d["stats"]["pay"].update(median=d["stats"]["pay"]["median"] + 1))
    problems = verify_run(tmp_path)
    assert any("statistics differ" in p for p in problems)
    assert main([str(tmp_path)]) == 1


def test_wrong_posting_count_and_confidence_fail(tmp_path):
    _save(tmp_path)

    def tamper(d):
        d["insights"][0].update(postings_count=999, confidence="Low")  # demand.volume is really High

    _edit(tmp_path / "brief.json", tamper)
    problems = verify_run(tmp_path)
    assert any("says 999 postings" in p for p in problems)
    assert any("has confidence Low" in p for p in problems)


def test_invented_number_in_finding_or_summary_fails(tmp_path):
    _save(tmp_path)

    def tamper(d):
        pay = next(i for i in d["insights"] if i["fact_id"] == "pay.range")
        pay["finding"] = pay["finding"].replace("$83,200", "$99,999")
        d["summary"] = "Demand is up 77% on last year."

    _edit(tmp_path / "brief.json", tamper)
    problems = verify_run(tmp_path)
    assert any("'pay.range' contains numbers not in its fact: 99,999" in p for p in problems)
    assert any("summary contains numbers" in p and "77" in p for p in problems)


def test_numbers_from_the_request_are_allowed_in_the_summary(tmp_path):
    inputs = sample_inputs()
    brief = make_brief(inputs)
    brief.request.details = "need 4 hires"
    brief.summary = "Hiring 4 analysts in a market of 1,000 live postings."
    assert verify_run(_save(tmp_path, brief, inputs)) == []


def test_unknown_fact_id_fails(tmp_path):
    _save(tmp_path)
    _edit(tmp_path / "brief.json", lambda d: d["insights"][0].update(fact_id="made.up"))
    assert any("'made.up' has no matching fact" in p for p in verify_run(tmp_path))


def test_invented_skill_and_pay_quote_fail(tmp_path):
    _save(tmp_path)

    def tamper(d):
        d["extractions"][0]["skills"].append("Rust")
        d["extractions"][2]["pay"]["quote"] = "$99 an hour"

    _edit(tmp_path / "evidence.json", tamper)
    problems = verify_run(tmp_path)
    assert any("Skill 'Rust' is not in posting p1" in p for p in problems)
    assert any("Pay quote '$99 an hour' is not in posting p3" in p for p in problems)


def test_missing_files_are_reported(tmp_path):
    assert "Could not load" in verify_run(tmp_path)[0]
    assert main([str(tmp_path)]) == 1
