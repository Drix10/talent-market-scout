import json
from pathlib import Path

import pytest

from scout import adzuna, config, tools
from scout.schemas import FetchRecord, Posting

FIX = Path(__file__).parent / "fixtures"


def result_from(name: str, cached: bool = False) -> adzuna.SearchResult:
    data = json.loads((FIX / name).read_text())
    postings = [adzuna.to_posting(r, country="in", query="data analyst") for r in data["results"]]
    return adzuna.SearchResult(total=data["count"], postings=postings, cached=cached)


def patch_search(monkeypatch, outcome):
    seen = {}

    def fake(**kw):
        seen.update(kw)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(adzuna, "search", fake)
    return seen


def test_success_content_and_artifact(monkeypatch):
    patch_search(monkeypatch, result_from("adzuna_in_data_analyst.json"))
    content, artifact = tools.run_search(what="data analyst", country="in", where="Bangalore")
    assert content.startswith("OK: 12 postings (page 1) of 3,412 matching 'data analyst' in Bangalore, last 30 days.")
    assert "Employers state pay in 5." in content  # predicted salaries do not count
    assert "Sample titles: Data Analyst; Senior Data Analyst;" in content
    assert content.count(";") <= 8  # at most 8 titles
    record = FetchRecord(**artifact["record"])
    assert (record.ok, record.returned, record.total_available, record.new, record.attempt) == (True, 12, 3412, 0, 0)
    assert record.purpose == "agent" and record.country == "in"
    assert len(artifact["postings"]) == 12 and Posting(**artifact["postings"][0]).title == "Data Analyst"


def test_whole_country_wording_and_cached_flag(monkeypatch):
    patch_search(monkeypatch, result_from("adzuna_in_data_analyst.json", cached=True))
    content, artifact = tools.run_search(what="x", country="in")
    assert " in India," in content and artifact["record"]["cached"] is True


@pytest.mark.parametrize("kind, advice", [
    ("rate_limit", "do not repeat this call; continue with what has been found"),
    ("timeout", "do not repeat this call; continue with what has been found"),
    ("auth", "searching is unavailable; stop"),
    ("not_configured", "searching is unavailable; stop"),
])
def test_error_content_and_record(monkeypatch, kind, advice):
    patch_search(monkeypatch, adzuna.AdzunaError(kind, "Something went wrong"))
    content, artifact = tools.run_search(what="x", country="in")
    assert content.startswith(f"ERROR ({kind}): Something went wrong.")
    assert advice in content.lower()
    record = artifact["record"]
    assert (record["ok"], record["error_kind"], record["error"], record["returned"]) == (False, kind, "Something went wrong", 0)
    assert artifact["postings"] == []


def test_empty_search_text_is_a_bad_args_error(monkeypatch):
    seen = patch_search(monkeypatch, result_from("adzuna_in_data_analyst.json"))
    content, artifact = tools.run_search(what="  ", country="in")
    assert content.startswith("ERROR (bad_args)") and "what" in content
    assert artifact["record"]["ok"] is False and seen == {}


def test_arguments_are_clamped(monkeypatch):
    seen = patch_search(monkeypatch, result_from("adzuna_us_civil_engineer.json"))
    _, artifact = tools.run_search(what="x", country="us", page=99, max_days_old=500, distance_km=-5)
    assert (seen["page"], seen["max_days_old"], seen["distance_km"]) == (20, 90, 0)
    assert artifact["record"]["page"] == 20
    tools.run_search(what="x", country="us", page=0, max_days_old=0, distance_km=1000)
    assert (seen["page"], seen["max_days_old"], seen["distance_km"]) == (1, 1, 100)


def test_country_is_hidden_from_the_model_schema():
    props = tools.search_jobs.tool_call_schema.model_json_schema()["properties"]
    assert "country" not in props
    assert set(props) == {"what", "where", "page", "max_days_old", "distance_km", "title_only"}
    assert "country" in tools.search_jobs.get_input_schema().model_json_schema()["properties"]
    assert "title_only" in tools.search_jobs.description


def test_tool_invoke_passes_injected_country_through(monkeypatch):
    seen = patch_search(monkeypatch, result_from("adzuna_in_data_analyst.json"))
    call = {"name": "search_jobs", "args": {"what": "data analyst", "where": "Pune", "country": "in"},
            "id": "c1", "type": "tool_call"}
    msg = tools.search_jobs.invoke(call)
    assert seen["country"] == "in" and seen["where"] == "Pune"
    assert msg.tool_call_id == "c1" and msg.content.startswith("OK: 12 postings")
    assert msg.artifact["record"]["country"] == "in" and len(msg.artifact["postings"]) == 12


def test_tool_error_comes_back_as_message_not_exception(monkeypatch):
    patch_search(monkeypatch, adzuna.AdzunaError("rate_limit", "Adzuna's rate limit was hit."))
    msg = tools.search_jobs.invoke({"name": "search_jobs", "args": {"what": "x", "country": "us"},
                                    "id": "c2", "type": "tool_call"})
    assert msg.content.startswith("ERROR (rate_limit)") and msg.artifact["record"]["ok"] is False


def test_end_to_end_through_adzuna_get(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "i")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "k")
    body = json.loads((FIX / "adzuna_us_civil_engineer.json").read_text())

    class R:
        status_code, headers = 200, {}
        json = staticmethod(lambda: body)

    monkeypatch.setattr(adzuna, "_get", lambda url, params: R())
    content, artifact = tools.run_search(what="civil engineer", country="us", where="Austin")
    assert "of 880 matching" in content and artifact["record"]["returned"] == 12
