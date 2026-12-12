import json
import os
import time
from pathlib import Path

import httpx
import pytest

from scout import adzuna, config

FIX = Path(__file__).parent / "fixtures"
SECRET_ID, SECRET_KEY = "id-secret-123", "key-secret-456"
sleeps: list = []


def load(name: str) -> dict:
    return json.loads((FIX / name).read_text())


class Resp:
    def __init__(self, status=200, body=None, headers=None, text=None):
        self.status_code, self.headers, self._body, self._text = status, headers or {}, body, text

    def json(self):
        if self._text is not None:
            return json.loads(self._text)
        return self._body


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ADZUNA_RETRIES", 3)  # not whatever the local .env says
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", SECRET_ID)
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", SECRET_KEY)
    monkeypatch.setattr(config, "CACHE_TTL_HOURS", 12)
    monkeypatch.setattr(adzuna, "_sleep", sleeps.append)
    sleeps.clear()


def fake_get(monkeypatch, *responses):
    """Each call returns the next response (an exception instance is raised). Returns the call log."""
    calls, queue = [], list(responses)

    def _get(url, params):
        calls.append((url, params))
        r = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(adzuna, "_get", _get)
    return calls


def search(**kw):
    return adzuna.search(what="data analyst", country="in", **kw)


def test_normalisation_strips_tags_and_maps_fields():
    p = adzuna.to_posting(load("adzuna_in_data_analyst.json")["results"][0], country="in", query="q")
    assert p.title == "Data Analyst"
    assert "SQL and Tableau & Excel" in p.description and "<" not in p.description
    assert (p.id, p.company, p.country, p.query) == ("1000", "Acme Analytics", "in", "q")
    assert p.area == ["India", "Karnataka", "Bangalore"]
    assert p.url.endswith("/1000") and p.category == "IT Jobs" and p.salary_min is None


def test_posting_links_do_not_carry_the_app_id(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "my-app-id")
    raw = {"id": 1, "title": "T", "redirect_url": "https://www.adzuna.in/details/1?utm_medium=api&utm_source=my-app-id"}
    assert adzuna.to_posting(raw, country="in", query="q").url == "https://www.adzuna.in/details/1?utm_medium=api"


def test_predicted_flag_accepts_strings_and_ints():
    rows = load("adzuna_in_data_analyst.json")["results"]
    by_id = {r["id"]: adzuna.to_posting(r, country="in", query="q") for r in rows}
    assert by_id["1002"].salary_is_predicted is True   # int 1
    assert by_id["1004"].salary_is_predicted is True   # "1"
    assert by_id["1001"].salary_is_predicted is False  # "0"
    assert by_id["1001"].salary_min == 1400000.0


def test_missing_fields_do_not_crash():
    p = adzuna.to_posting({"id": 7}, country="us", query="q")
    assert (p.id, p.title, p.company, p.salary_min, p.area) == ("7", "", "", None, [])


def test_dedupe_key_collapses_duplicates_and_anonymous_stay_apart():
    for name, dup in (("adzuna_in_data_analyst.json", (0, 9)), ("adzuna_us_civil_engineer.json", (1, 9))):
        rows = load(name)["results"]
        keys = [adzuna.to_posting(r, country="x", query="q").key for r in rows]
        assert keys[dup[0]] == keys[dup[1]]
        assert len(set(keys)) == len(keys) - 1
    assert adzuna.posting_key("A  B", "Co", "X", "1") == adzuna.posting_key("a b", "CO", "x", "2")
    assert adzuna.posting_key("A", "", "X", "1") != adzuna.posting_key("A", "", "X", "2")
    assert len(adzuna.posting_key("A", "Co", "X", "1")) == 16


def test_search_builds_request_and_parses(monkeypatch):
    calls = fake_get(monkeypatch, Resp(body=load("adzuna_in_data_analyst.json")))
    res = search(where="Bangalore", page=2, title_only=True)
    url, params = calls[0]
    assert url == f"{config.ADZUNA_BASE_URL}/in/search/2"
    assert params["title_only"] == "data analyst" and "what" not in params
    assert params["where"] == "Bangalore" and params["distance"] == 25 and "sort_by" not in params
    assert params["results_per_page"] == config.RESULTS_PER_PAGE and params["max_days_old"] == 30
    assert (res.total, len(res.postings), res.cached) == (3412, 12, False)


def test_search_without_where_or_title_only(monkeypatch):
    calls = fake_get(monkeypatch, Resp(body={"count": 0, "results": []}))
    assert search().total == 0
    params = calls[0][1]
    assert params["what"] == "data analyst" and "where" not in params and "distance" not in params


def test_not_configured_and_unsupported_country_make_no_call(monkeypatch):
    calls = fake_get(monkeypatch, Resp(body={"results": []}))
    with pytest.raises(adzuna.AdzunaError) as e:
        adzuna.search(what="x", country="jp")
    assert e.value.kind == "unsupported_country"
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "")
    with pytest.raises(adzuna.AdzunaError) as e:
        search()
    assert e.value.kind == "not_configured"
    assert calls == []


@pytest.mark.parametrize("status, kind", [(401, "auth"), (403, "auth"), (429, "rate_limit"), (404, "http"), (500, "http")])
def test_status_errors(monkeypatch, status, kind):
    fake_get(monkeypatch, Resp(status=status))
    with pytest.raises(adzuna.AdzunaError) as e:
        search()
    assert e.value.kind == kind


@pytest.mark.parametrize("exc", [httpx.ReadTimeout("slow"), httpx.ConnectError("down")])
def test_timeout_kind(monkeypatch, exc):
    fake_get(monkeypatch, exc)
    with pytest.raises(adzuna.AdzunaError) as e:
        search()
    assert e.value.kind == "timeout"


@pytest.mark.parametrize("resp", [Resp(text="<html>nope"), Resp(body={"count": 1}), Resp(body=[1, 2])])
def test_bad_response(monkeypatch, resp):
    fake_get(monkeypatch, resp)
    with pytest.raises(adzuna.AdzunaError) as e:
        search()
    assert e.value.kind == "bad_response"


def test_retry_then_success_with_backoff(monkeypatch):
    calls = fake_get(monkeypatch, Resp(status=429), Resp(status=503), Resp(body={"count": 1, "results": []}))
    assert search().total == 1
    assert len(calls) == 3 and sleeps == [1, 2]


def test_retry_honours_retry_after_capped_at_ten(monkeypatch):
    fake_get(monkeypatch, Resp(status=429, headers={"Retry-After": "99"}), Resp(status=429, headers={"Retry-After": "3"}),
             Resp(body={"results": []}))
    search()
    assert sleeps == [10, 3]


def test_gives_up_after_configured_attempts(monkeypatch):
    calls = fake_get(monkeypatch, Resp(status=500))
    with pytest.raises(adzuna.AdzunaError):
        search()
    assert len(calls) == config.ADZUNA_RETRIES and len(sleeps) == config.ADZUNA_RETRIES - 1


@pytest.mark.parametrize("status", [401, 404])
def test_no_retry_on_auth_or_other_4xx(monkeypatch, status):
    calls = fake_get(monkeypatch, Resp(status=status))
    with pytest.raises(adzuna.AdzunaError):
        search()
    assert len(calls) == 1 and sleeps == []


def test_cache_hit_skips_network(monkeypatch):
    calls = fake_get(monkeypatch, Resp(body=load("adzuna_in_data_analyst.json")))
    first, second = search(), search()
    assert (first.cached, second.cached) == (False, True)
    assert len(calls) == 1 and second.total == 3412 and len(second.postings) == 12
    assert len(list((config.DATA_DIR / "cache").glob("*.json"))) == 1


def test_cache_key_differs_by_params_and_ignores_credentials(monkeypatch):
    calls = fake_get(monkeypatch, Resp(body={"results": []}))
    search(page=1)
    search(page=2)
    assert len(calls) == 2
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "someone-else")
    assert search(page=1).cached is True


def test_ttl_zero_disables_cache(monkeypatch):
    monkeypatch.setattr(config, "CACHE_TTL_HOURS", 0)
    calls = fake_get(monkeypatch, Resp(body={"results": []}))
    search()
    search()
    assert len(calls) == 2


def age_cache(hours: float):
    old = time.time() - hours * 3600
    for f in (config.DATA_DIR / "cache").glob("*.json"):
        os.utime(f, (old, old))


def test_expired_cache_refetched_when_api_works(monkeypatch):
    calls = fake_get(monkeypatch, Resp(body={"results": []}))
    search()
    age_cache(13)
    assert search().cached is False and len(calls) == 2


def test_stale_cache_served_on_failure(monkeypatch):
    fake_get(monkeypatch, Resp(body=load("adzuna_in_data_analyst.json")))
    search()
    age_cache(48)
    fake_get(monkeypatch, Resp(status=500))
    res = search()
    assert res.cached is True and len(res.postings) == 12


def test_no_cache_and_failure_raises(monkeypatch):
    fake_get(monkeypatch, Resp(status=401))
    with pytest.raises(adzuna.AdzunaError):
        search()


def test_credentials_never_in_errors_or_cache(monkeypatch):
    leaky = httpx.ConnectError(f"failed for app_id={SECRET_ID}&app_key={SECRET_KEY}")
    for failure in (leaky, Resp(status=401), Resp(status=500)):
        fake_get(monkeypatch, failure)
        with pytest.raises(adzuna.AdzunaError) as e:
            search()
        assert SECRET_ID not in str(e.value) and SECRET_KEY not in str(e.value)
    fake_get(monkeypatch, Resp(body={"results": []}))
    search(page=3)
    for f in (config.DATA_DIR / "cache").glob("*.json"):
        assert SECRET_KEY not in f.read_text() and SECRET_ID not in f.read_text()
