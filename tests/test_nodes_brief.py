"""Tests for write_brief and finalize. The model is faked; helper modules that do not exist yet are stood in."""

import importlib
import re
import sys
import types

import pytest

from scout import llm
from scout.schemas import (
    BriefNarrative, CountItem, DemandStats, Fact, FetchRecord, HiringOutlook, HiringRequest, MarketStats,
    NarratedInsight, PayStats, Posting, QA, ResolvedRequest, Signal, SkillStat, StatsInputs,
)
from scout.state import ScoutContext


def _numbers_in(text):
    return [float(m.replace(",", "")) for m in re.findall(r"\d[\d,]*\.?\d*", text)]


def _ungrounded(text, allowed, *, exempt_text=""):
    exempt = _numbers_in(exempt_text)
    return [str(n) for n in _numbers_in(text)
            if not any(abs(n - a) <= max(0.5, 0.01 * abs(a)) for a in list(allowed) + exempt)]


STANDINS = {
    "scout.analysis.facts": {"salary_band": lambda s: (None, "too few")},
    "scout.analysis.grounding": {"numbers_in": _numbers_in, "ungrounded": _ungrounded},
    "scout.render": {"render_markdown": lambda b: "# brief"},
}


@pytest.fixture
def brief(monkeypatch):
    for name, attrs in STANDINS.items():
        try:
            importlib.import_module(name)
        except ImportError:
            monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    sys.modules.pop("scout.nodes.brief", None)
    module = importlib.import_module("scout.nodes.brief")
    monkeypatch.setattr(module, "salary_band", lambda stats: (None, "Too few postings state pay."))
    yield module
    sys.modules.pop("scout.nodes.brief", None)


CFG = {"configurable": {"thread_id": "t-1"}}
VOLUME = Fact(id="demand.volume", statement="There are 1,200 live postings for Data Analyst in Pune.",
              postings_count=1200, base=1200, confidence="High", confidence_reason="1200 postings",
              numbers=[1200], keys=["a", "b"])
PAY = Fact(id="pay.range", statement="Median pay is 12 lakh a year.", postings_count=2, base=2,
           confidence="Low", confidence_reason="2 postings", numbers=[12], keys=["a"])


def make_state(facts=(VOLUME, PAY), postings=2, details="hire within 45 days"):
    posts = [Posting(key=k, id=k, title="Data Analyst", company="Acme", url=f"http://x/{k}") for k in "ab"[:postings]]
    stats = MarketStats(
        demand=DemandStats(fetched=postings + 3, unique=postings, relevant=postings, analysed=postings),
        pay=PayStats(currency="INR"),
        skills=[SkillStat(name=f"S{n}", count=3 if n < 6 else 2, share=0.1) for n in range(8)] if postings else [],
        titles=[CountItem(name="Data Analyst", count=2, share=1.0)] if postings else [])
    inputs = StatsInputs(as_of="2026-12-01T00:00:00+00:00", role="Data Analyst", location="Pune", country="in",
                         target_currency="INR", postings=posts)
    return {
        "request": HiringRequest(role="Data Analyst", location="Pune", details=details),
        "resolved": ResolvedRequest(role="Data Analyst", location="Pune", country="in"),
        "stats": stats, "stats_inputs": inputs, "facts": list(facts),
        "outlook": HiringOutlook(label="Competitive", reason="Two signals scored.", confidence="Low", score=2,
                                 signals=[Signal(name="Volume", value="1,200 postings", points=1)]),
        "clarifications": [QA(round=1, question_id="q", question="Which city?", answer="Pune")],
        "fetch_log": [FetchRecord(what="data analyst", where="Pune", country="in", returned=50,
                                  total_available=1200, new=50),
                      FetchRecord(what="data analyst", country="in", ok=False, error_kind="timeout")],
        "assumptions": ["Broadened search 1: days to 60", "Pay is annual."], "warnings": ["earlier warning"],
    }


def narrative(**over):
    base = dict(summary="Demand is steady at 1,200 live postings.", insights=[
        NarratedInsight(fact_id="demand.volume", finding="Employers have 1,200 openings right now."),
        NarratedInsight(fact_id="pay.range", finding="Pay sits near 12 lakh a year.")],
        suggested_job_title="Data Analyst", title_rationale="Most common title.", outlook_reason="Volume is high at 1,200 postings.")
    return BriefNarrative(**{**base, **over})


def fake_structured(result):
    """Behave like the real ladder: a rejected answer ends in LLMError carrying the last output."""
    def structured(schema, messages, *, check=None, label=""):
        problem = check(result) if check else None
        if problem:
            raise llm.LLMError(label, [problem], result)
        return result
    return structured


def run(brief, monkeypatch, narr, state=None):
    monkeypatch.setattr(llm, "structured", fake_structured(narr))
    return brief.write_brief(state or make_state(), CFG)


def test_grounded_wording_is_used(brief, monkeypatch):
    out = run(brief, monkeypatch, narrative())["brief"]
    assert out.insights[0].finding == "Employers have 1,200 openings right now."
    assert out.summary == "Demand is steady at 1,200 live postings." and out.hiring_outlook.reason == "Volume is high at 1,200 postings."
    assert out.recommendations.suggested_job_title == "Data Analyst"


def test_invented_number_falls_back_part_by_part(brief, monkeypatch):
    narr = narrative(insights=[
        NarratedInsight(fact_id="demand.volume", finding="Employers have 5,000 openings right now."),
        NarratedInsight(fact_id="pay.range", finding="Pay sits near 12 lakh a year.")],
        summary="About 77% of roles are remote.")
    result = run(brief, monkeypatch, narr)
    out = result["brief"]
    assert out.insights[0].finding == VOLUME.statement  # rejected part uses the fact's own statement
    assert out.insights[1].finding == "Pay sits near 12 lakh a year."  # the good part is kept
    assert out.summary == f"{VOLUME.statement} {PAY.statement}"
    assert out.hiring_outlook.reason == "Volume is high at 1,200 postings."
    assert result["warnings"]


def test_number_from_the_users_request_is_allowed(brief, monkeypatch):
    out = run(brief, monkeypatch, narrative(summary="You want someone within 45 days."))["brief"]
    assert out.summary == "You want someone within 45 days."


def test_unknown_fact_id_is_ignored_and_insight_count_matches_facts(brief, monkeypatch):
    narr = narrative(insights=[NarratedInsight(fact_id="made.up", finding="Anything."),
                               NarratedInsight(fact_id="pay.range", finding="Pay sits near 12 lakh a year.")])
    out = run(brief, monkeypatch, narr)["brief"]
    assert [i.fact_id for i in out.insights] == ["demand.volume", "pay.range"]
    assert out.insights[0].finding == VOLUME.statement


def test_model_failure_still_produces_a_brief(brief, monkeypatch):
    def down(*args, **kwargs):
        raise llm.LLMError("write_brief", ["down"])

    monkeypatch.setattr(llm, "structured", down)
    result = brief.write_brief(make_state(), CFG)
    out = result["brief"]
    assert [i.finding for i in out.insights] == [VOLUME.statement, PAY.statement]
    assert out.recommendations.suggested_job_title == "Data Analyst"
    assert out.hiring_outlook.reason == "Two signals scored."
    assert result["warnings"]


def test_facts_own_fields_always_win(brief, monkeypatch):
    first = run(brief, monkeypatch, narrative())["brief"].insights[0]
    assert (first.confidence, first.postings_count, first.keys) == ("High", 1200, ["a", "b"])
    assert [e.key for e in first.evidence] == ["a", "b"] and first.evidence[0].url == "http://x/a"


def test_zero_postings_zero_facts(brief, monkeypatch):
    state = make_state(facts=(), postings=0)
    empty = BriefNarrative(summary="", insights=[], suggested_job_title="", title_rationale="", outlook_reason="")
    out = run(brief, monkeypatch, empty, state)["brief"]
    assert out.insights == [] and "No usable postings" in out.summary
    assert out.recommendations.suggested_job_title == "Data Analyst"
    assert out.recommendations.salary_note == "Too few postings state pay."


def test_run_notes(brief, monkeypatch):
    state = make_state()
    notes = run(brief, monkeypatch, narrative(), state)["brief"].run_notes
    assert notes.thread_id == "t-1" and notes.questions[0].answer == "Pune"
    assert len(notes.queries) == 2 and "failed (timeout)" in notes.queries[1]
    assert notes.broadened == ["Broadened search 1: days to 60"]
    assert "Pay is annual." in notes.assumptions
    assert any("below the 30 wanted" in a for a in notes.assumptions)  # only 2 relevant postings
    assert notes.api_calls == 2 and notes.postings_fetched == 5 and notes.duplicates_removed == 3
    assert "earlier warning" in notes.warnings and notes.generated_at and notes.model


def test_lead_skills_are_the_top_six_named_by_three_or_more_postings(brief, monkeypatch):
    rec = run(brief, monkeypatch, narrative())["brief"].recommendations
    assert rec.lead_skills == [f"S{n}" for n in range(6)]  # S6 and S7 appear in only two postings each
    assert rec.skills_note.startswith("named in at least 3 of the")


def test_finding_that_drops_a_number_is_replaced(brief, monkeypatch):
    narr = narrative(insights=[
        NarratedInsight(fact_id="demand.volume", finding="Employers have plenty of openings right now."),
        NarratedInsight(fact_id="pay.range", finding="Pay sits near 12 lakh a year.")])
    out = run(brief, monkeypatch, narr)["brief"]
    assert out.insights[0].finding == VOLUME.statement  # the rewording lost 1,200, so the computed sentence is used


def test_summary_without_figures_is_replaced(brief, monkeypatch):
    out = run(brief, monkeypatch, narrative(summary="This brief covers the market in the area."))["brief"]
    assert out.summary.startswith(VOLUME.statement)


def test_finalize_renders_and_saves_stated_currency(brief, monkeypatch):
    saved = []
    monkeypatch.setattr(brief, "save_preferences", lambda store, user, prefs: saved.append((user, prefs)))
    monkeypatch.setattr(brief, "render_markdown", lambda b: "# rendered")
    built = run(brief, monkeypatch, narrative())["brief"]
    runtime = types.SimpleNamespace(store=object(), context=ScoutContext(user_id="u9"))
    state = {"brief": built, "resolved": ResolvedRequest(role="r", location="", country="in", currency="INR")}
    assert brief.finalize(state, runtime)["brief_markdown"] == "# rendered"
    assert saved == [("u9", {"currency": "INR"})]
    saved.clear()
    state["resolved"] = ResolvedRequest(role="r", location="", country="in")
    brief.finalize(state, runtime)
    assert saved == []


def test_outlook_reason_without_figures_is_replaced(brief, monkeypatch):
    out = run(brief, monkeypatch, narrative(outlook_reason="Busy market."))["brief"]
    assert out.hiring_outlook.reason == "Two signals scored."  # the computed reason


def test_outlook_reason_that_drops_the_score_is_replaced(brief, monkeypatch):
    state = make_state()
    computed = "Pressure score 2 of 6. Scoring signals: market volume (1,200 postings, 2 pts)."
    state["outlook"] = state["outlook"].model_copy(update={"reason": computed})
    out = run(brief, monkeypatch, narrative(), state)["brief"]  # the scripted reason keeps 1,200 but loses the score
    assert out.hiring_outlook.reason == computed
