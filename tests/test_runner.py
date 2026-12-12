"""Runner tests with a tiny fake graph (no scout.graph): one pause, one resume."""

import json

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from scout import config, runner
from scout.schemas import (
    DemandStats, HiringOutlook, HiringRequest, MarketBrief, MarketStats, PayStats, QA, Recommendations,
    ResolvedRequest, RunNotes, StatsInputs,
)
from scout.state import ScoutContext, ScoutState

REQUEST = HiringRequest(role="Data Analyst", location="Pune")


def fake_app(fail=False):
    def first(state):
        return {"log": ["first step"]}

    def ask(state, runtime):
        answer = interrupt({"kind": "clarify", "questions": []})
        return {"log": [f"answered {answer}"], "brief_markdown": f"answer={answer}"}

    def last(state):
        if fail:
            raise RuntimeError("boom")
        return {"log": ["last step"]}

    g = StateGraph(ScoutState, context_schema=ScoutContext)
    for name, fn in (("first", first), ("ask", ask), ("last", last)):
        g.add_node(name, fn)
    g.add_edge(START, "first")
    g.add_edge("first", "ask")
    g.add_edge("ask", "last")
    g.add_edge("last", END)
    return g.compile(checkpointer=MemorySaver())


def test_events_across_a_pause_and_a_resume():
    app = fake_app()
    first = list(runner.run(app, thread_id="t", request=REQUEST))
    assert [e["type"] for e in first] == ["log", "interrupt"]
    assert first[0] == {"type": "log", "node": "first", "line": "first step"}
    assert runner.pending_interrupt(app, "t") == {"kind": "clarify", "questions": []}

    second = list(runner.run(app, thread_id="t", resume="Pune"))
    assert [e["type"] for e in second] == ["log", "log", "done"]
    assert second[0]["node"] == "ask" and second[-1]["values"]["brief_markdown"] == "answer=Pune"
    assert runner.pending_interrupt(app, "t") is None
    assert runner.get_values(app, "t")["log"] == ["first step", "answered Pune", "last step"]


def test_an_exception_becomes_an_error_event():
    app = fake_app(fail=True)
    list(runner.run(app, thread_id="t", request=REQUEST))
    events = list(runner.run(app, thread_id="t", resume="x"))
    assert events[-1]["type"] == "error" and "boom" in events[-1]["message"]


def test_run_with_nothing_to_do_is_an_error_event_not_an_exception():
    events = list(runner.run(fake_app(), thread_id="t"))
    assert [e["type"] for e in events] == ["error"]


def test_preflight_reports_missing_keys_without_values(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "secret")
    monkeypatch.setattr(config, "MODEL", "google_genai:some-model")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    problems = runner.preflight()
    assert len(problems) == 2 and not any("secret" in p for p in problems)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    assert runner.preflight() == []


def test_thread_ids_are_unique():
    assert runner.new_thread_id() != runner.new_thread_id()


def make_brief():
    return MarketBrief(
        request=REQUEST, resolved=ResolvedRequest(role="Data Analyst", location="Pune", country="in"),
        summary="s", insights=[], recommendations=Recommendations(suggested_job_title="Data Analyst"),
        hiring_outlook=HiringOutlook(label="Competitive", reason="r", confidence="Low"), run_notes=RunNotes(),
        stats=MarketStats(demand=DemandStats(), pay=PayStats(currency="INR")))


def test_save_outputs_writes_four_files(tmp_path):
    inputs = StatsInputs(as_of="2026-12-01T00:00:00+00:00", role="r", location="l", country="in", target_currency="INR")
    brief = make_brief()
    values = {"request": REQUEST, "resolved": brief.resolved, "brief": brief, "brief_markdown": "# Brief",
              "stats_inputs": inputs,
              "clarifications": [QA(round=1, question_id="q", question="Q?", answer="A")]}
    paths = runner.save_outputs(values, tmp_path / "out")
    assert sorted(p.name for p in paths) == ["brief.json", "brief.md", "evidence.json", "questions.json"]
    out = tmp_path / "out"
    assert json.loads((out / "brief.json").read_text(encoding="utf-8"))["summary"] == "s"
    assert (out / "brief.md").read_text(encoding="utf-8") == "# Brief"
    assert json.loads((out / "questions.json").read_text(encoding="utf-8"))["clarifications"][0]["answer"] == "A"


def test_save_outputs_for_an_aborted_run_writes_only_questions(tmp_path):
    paths = runner.save_outputs({"request": REQUEST, "error": "No data for that country."}, tmp_path)
    assert [p.name for p in paths] == ["questions.json"]
    assert json.loads(paths[0].read_text(encoding="utf-8"))["error"] == "No data for that country."
