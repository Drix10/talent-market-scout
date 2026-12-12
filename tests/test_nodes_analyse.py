"""Tests for the analysis nodes. The model, FX and the analysis functions we do not own are faked."""

import importlib
import sys
import types

import pytest

from scout import llm
from scout.schemas import (
    BatchExtraction, DemandStats, ExtractedItem, FetchRecord, HiringOutlook, MarketStats, PayMention, PayStats,
    Posting, PostingExtraction, ResolvedRequest, SearchPlan, SkillGroup, SkillGroups,
)

POST_TEXT = "Analyst. We use SQL and Tableau. Pay: INR 12,00,000 per annum."


def _norm(s):
    return " ".join(s.lower().split())


def _verify_literals(text, candidates):
    kept = [c for c in dict.fromkeys(candidates) if _norm(c) in _norm(text)]
    return kept, len(candidates) - len(kept)


STANDINS = {  # only used for modules that do not exist yet
    "scout.analysis.facts": {"build_facts": lambda s, i: [], "stats_assumptions": lambda s, i: []},
    "scout.analysis.skills": {"verify_literals": _verify_literals, "build_aliases": lambda raw, g: {},
                              "contains_literal": lambda text, q: _norm(q) in _norm(text)},
}


@pytest.fixture
def analyse(monkeypatch):
    for name, attrs in STANDINS.items():
        try:
            importlib.import_module(name)
        except ImportError:
            monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    sys.modules.pop("scout.nodes.analyse", None)
    module = importlib.import_module("scout.nodes.analyse")
    yield module
    sys.modules.pop("scout.nodes.analyse", None)


def posting(key="p1", text=POST_TEXT, title="Data Analyst"):
    return Posting(key=key, id=key, title=title, company="Acme", location="Pune", description=text)


def item(i=1, skills=(), pay=None, seniority="mid"):
    return ExtractedItem(i=i, skills=list(skills), pay=pay, seniority=seniority)


def pay(quote, amount=1200000.0, currency="inr"):
    return PayMention(quote=quote, min_amount=amount, currency=currency, period="year")


def batch(*postings):
    return {"index": 0, "role": "Data Analyst", "postings": list(postings)}


def fake_structured(result):
    def structured(schema, messages, *, check=None, label=""):
        if isinstance(result, Exception):
            raise result
        return result
    return structured


def test_invented_skills_and_pay_quote_are_dropped(analyse, monkeypatch):
    out = BatchExtraction(items=[item(1, ["SQL", "Rust", "tableau", "Kubernetes"], pay("INR 99,00,000 per annum", 9900000))])
    monkeypatch.setattr(llm, "structured", fake_structured(out))
    result = analyse.extract_batch(batch(posting()))
    ext = result["extractions"][0]
    assert ext.skills == ["SQL", "tableau"] and ext.dropped == 2
    assert ext.pay is None
    assert "2 skills and 1 pay quotes" in result["log"][0]


def test_real_pay_quote_kept_and_currency_uppercased(analyse, monkeypatch):
    out = BatchExtraction(items=[item(1, ["SQL"], pay("INR 12,00,000 per annum"))])
    monkeypatch.setattr(llm, "structured", fake_structured(out))
    ext = analyse.extract_batch(batch(posting()))["extractions"][0]
    assert ext.pay.currency == "INR"


def test_zero_pay_amount_is_dropped(analyse, monkeypatch):
    out = BatchExtraction(items=[item(1, [], pay("INR 12,00,000 per annum", 0))])
    monkeypatch.setattr(llm, "structured", fake_structured(out))
    assert analyse.extract_batch(batch(posting()))["extractions"][0].pay is None


def test_check_gives_feedback_on_bad_numbers(analyse):
    check = analyse._checker(5)
    assert "outside 1..5" in check(BatchExtraction(items=[item(i) for i in (1, 2, 3, 4, 9)]))
    assert "more than once" in check(BatchExtraction(items=[item(i) for i in (1, 1, 2, 3, 4)]))
    assert "only 3 of 5" in check(BatchExtraction(items=[item(i) for i in (1, 2, 3)]))
    assert check(BatchExtraction(items=[item(i) for i in (1, 2, 3, 4)])) is None  # one missing is within 20%


def test_salvage_after_llm_error(analyse, monkeypatch):
    partial = BatchExtraction(items=[item(1, ["SQL"]), item(7, ["SQL"]), item(1, ["Tableau"])])
    monkeypatch.setattr(llm, "structured", fake_structured(llm.LLMError("x", ["bad"], partial)))
    result = analyse.extract_batch(batch(posting("a"), posting("b")))
    assert [e.key for e in result["extractions"]] == ["a"]  # out-of-range and duplicate items are skipped
    assert result["warnings"] and "failed_batches" not in result


def test_failed_batch_when_nothing_to_salvage(analyse, monkeypatch):
    monkeypatch.setattr(llm, "structured", fake_structured(llm.LLMError("x", ["down"])))
    result = analyse.extract_batch(batch(posting()))
    assert result["failed_batches"] == [0] and "extractions" not in result and result["warnings"]


def ext(*skills):
    return PostingExtraction(key="k", skills=list(skills))


def test_canonicalise_passes_groups_to_build_aliases(analyse, monkeypatch):
    seen = {}
    groups = SkillGroups(groups=[SkillGroup(canonical="PostgreSQL", variants=["Postgres"])])
    monkeypatch.setattr(llm, "structured", fake_structured(groups))
    monkeypatch.setattr(analyse, "build_aliases",
                        lambda raw, g: seen.update(raw=raw, groups=g) or {"postgres": "PostgreSQL"})
    result = analyse.canonicalise_skills({"extractions": [ext("Postgres", "SQL"), ext("Postgres")]})
    assert seen["raw"] == ["Postgres", "SQL"] and seen["groups"][0].canonical == "PostgreSQL"
    assert result["skill_aliases"] == {"postgres": "PostgreSQL"}


def test_canonicalise_falls_back_to_builtin_table(analyse, monkeypatch):
    seen = {}
    monkeypatch.setattr(llm, "structured", fake_structured(llm.LLMError("x", ["down"])))
    monkeypatch.setattr(analyse, "build_aliases", lambda raw, g: seen.update(groups=g) or {})
    result = analyse.canonicalise_skills({"extractions": [ext("SQL")]})
    assert seen["groups"] == [] and result["warnings"]


def test_canonicalise_without_extractions(analyse):
    assert analyse.canonicalise_skills({})["skill_aliases"] == {}


def stats_state(preferences=None, currency=None, extractions=()):
    p = posting()
    return {
        "resolved": ResolvedRequest(role="Data Analyst", location="Pune", country="in", currency=currency),
        "plan": SearchPlan(title_variants=["Data Analyst"], where="Pune", country="in", max_days_old=45),
        "preferences": preferences or {}, "postings": {p.key: p, "p2": posting("p2")},
        "relevance": {"p1": True, "p2": False}, "extractions": list(extractions),
        "fetch_log": [FetchRecord(what="data analyst", returned=50, total_available=900, purpose="baseline"),
                      FetchRecord(what="data analyst", returned=0, total_available=120, purpose="baseline_7d"),
                      FetchRecord(what="x", ok=False, returned=7)],
    }


@pytest.fixture
def faked(analyse, monkeypatch):
    """Fake the pieces compute_stats calls and record what it hands them."""
    seen = {}

    def get_rates(target, sources):
        seen["rates_args"] = (target, set(sources))
        return {target: 1.0}, "test rates"

    def run_stats(inputs):
        seen["inputs"] = inputs
        return MarketStats(demand=DemandStats(analysed=1), pay=PayStats(currency=inputs.target_currency))

    monkeypatch.setattr(analyse.fx, "get_rates", get_rates)
    monkeypatch.setattr(analyse, "run_stats", run_stats)
    monkeypatch.setattr(analyse, "build_facts", lambda s, i: [])
    monkeypatch.setattr(analyse, "stats_assumptions", lambda s, i: ["Figures are annual."])
    monkeypatch.setattr(analyse, "decide_outlook",
                        lambda s, i: HiringOutlook(label="Competitive", reason="r", confidence="Low"))
    return analyse, seen


@pytest.mark.parametrize("stated,saved,expected", [("EUR", "GBP", "EUR"), (None, "GBP", "GBP"), (None, None, "INR")])
def test_target_currency_precedence(faked, stated, saved, expected):
    analyse, seen = faked
    prefs = {"currency": saved} if saved else {}
    result = analyse.compute_stats(stats_state(prefs, stated))
    assert seen["inputs"].target_currency == expected
    assert seen["rates_args"][0] == expected
    saved_note = any("saved from an earlier run" in a for a in result["assumptions"])
    assert saved_note == (stated is None and saved is not None)


def test_inputs_are_built_from_state(faked):
    analyse, seen = faked
    usd_pay = PayMention(quote="x", min_amount=5, currency="USD", period="year")
    result = analyse.compute_stats(stats_state(extractions=[PostingExtraction(key="p1", pay=usd_pay)]))
    i = seen["inputs"]
    assert (i.window_days, i.market_total, i.market_last_7_days) == (45, 900, 120)
    assert (i.fetched, i.unique, i.relevant) == (50, 2, 1)  # failed records do not count as fetched
    assert [p.key for p in i.postings] == ["p1"]
    assert seen["rates_args"][1] == {"INR", "USD"}
    assert result["stats_inputs"] is i and "1 postings analysed" in result["log"][0]
