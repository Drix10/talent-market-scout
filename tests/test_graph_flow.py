"""End-to-end runs of the real graph against a fake job market and a scripted model.

Each test is one behaviour the agent must have: the two routing decisions, both pauses,
and every edge case it has to survive.
"""

import math

import pytest
from langgraph.types import Command

from scout import config
from scout.graph import build_app
from scout.schemas import BriefNarrative, HiringRequest, NarratedInsight
from scout.state import ScoutContext
from tests.fakes import clear, unclear

OUTLOOKS = {"Favourable", "Competitive", "Hard to fill"}


def cfg(thread: str = "t1") -> dict:
    return {"configurable": {"thread_id": thread}, "recursion_limit": 60, "max_concurrency": 4}


def start(app, role="Data Analyst", location="Bangalore", details="", *, thread="t1", user="u1", auto=True) -> dict:
    request = HiringRequest(role=role, location=location, details=details)
    return app.invoke({"request": request}, cfg(thread), context=ScoutContext(user_id=user, auto_approve_plan=auto))


def resume(app, value, *, thread="t1", user="u1", auto=True) -> dict:
    return app.invoke(Command(resume=value), cfg(thread), context=ScoutContext(user_id=user, auto_approve_plan=auto))


def pause_of(result: dict) -> dict:
    return result["__interrupt__"][0].value


# --- decision 1: clear request skips the pause --------------------------------
def test_clear_request_runs_straight_through(market, fake_llm):
    out = start(build_app())

    assert "__interrupt__" not in out
    brief = out["brief"]
    assert brief.run_notes.questions == []
    assert brief.hiring_outlook.label in OUTLOOKS
    assert brief.insights and all(i.confidence in {"High", "Medium", "Low"} for i in brief.insights)
    assert all(i.postings_count >= 0 and i.confidence_reason for i in brief.insights)
    assert out["brief_markdown"].startswith("#")

    # 120 postings in the market: baseline page + two more pages; 3 of every 4 titles are the target role.
    demand = brief.stats.demand
    assert (demand.market_total, demand.market_last_7_days) == (120, 30)
    assert (demand.unique, demand.relevant, demand.analysed) == (120, 90, 90)
    assert brief.run_notes.duplicates_removed == demand.fetched - demand.unique > 0


def test_numbers_come_from_postings_not_the_model(market, fake_llm):
    brief = start(build_app())["brief"]
    pay = brief.stats.pay

    # 1 in 5 postings states pay, 1 in 5 carries only the API's estimate: estimates are never "disclosed".
    assert pay.currency == "INR" and pay.excluded_predicted > 0
    assert pay.disclosed == len(pay.points) and all(p.source == "api" for p in pay.points)
    assert pay.p25 <= pay.median <= pay.p75

    skills = {s.name: s for s in brief.stats.skills}
    assert "Kubernetes" not in skills  # the model "extracted" it, but no posting says it
    assert {"Postgres", "PostgreSQL"} <= set(skills["PostgreSQL"].variants)  # spelling variants merged
    assert all(len(set(s.keys)) == s.count for s in skills.values())  # counted once per posting
    assert all(i.postings_count >= len(i.evidence) for i in brief.insights)


# --- pause 1: ambiguous request asks, then resumes on the same thread ----------
def test_ambiguous_request_pauses_and_resumes(market, fake_llm):
    fake_llm.assessments = [unclear(), clear("Civil Engineer", "Austin", "us")]
    app = build_app()

    first = start(app, "Engineer", "Texas")
    pause = pause_of(first)
    assert pause["kind"] == "clarify" and 1 <= len(pause["questions"]) <= config.MAX_QUESTIONS
    assert app.get_state(cfg()).next == ("clarify",) and "brief" not in first
    assert market.calls == []  # nothing is fetched before the user answers

    out = resume(app, {"discipline": "Civil", "city": "Austin"})
    notes = out["brief"].run_notes
    assert [(q.question_id, q.answer) for q in notes.questions] == [("discipline", "Civil"), ("city", "Austin")]
    assert out["resolved"].role == "Civil Engineer" and out["clarify_rounds"] == 1
    assert fake_llm.calls.count("RequestAssessment") == 2  # the answers were re-assessed, not assumed clear


def test_vague_answers_stop_after_the_round_limit(market, fake_llm):
    fake_llm.assessments = [unclear()]  # the model never becomes sure
    app = build_app()

    out = start(app, "Engineer", "Texas")
    for _ in range(config.MAX_CLARIFY_ROUNDS):
        assert pause_of(out)["kind"] == "clarify"
        out = resume(app, "whatever")

    assert "__interrupt__" not in out and out["brief"].hiring_outlook.label in OUTLOOKS
    assert out["clarify_rounds"] == config.MAX_CLARIFY_ROUNDS
    assert any("best guess" in a.lower() or "ambiguous" in a.lower() for a in out["brief"].run_notes.assumptions)


def test_country_without_data_asks_then_stops_cleanly(market, fake_llm):
    fake_llm.assessments = [clear("Data Analyst", "Dubai", "ae")]  # the model says clear; code knows there is no data
    app = build_app()

    out = start(app, "Data Analyst", "Dubai")
    for _ in range(config.MAX_CLARIFY_ROUNDS):
        assert pause_of(out)["questions"][0]["id"] == "supported_market"
        out = resume(app, "Dubai please")

    assert out.get("error") and "brief" not in out and market.calls == []


# --- pause 2: the user approves or edits the search plan ----------------------
def test_plan_edit_changes_the_searches(market, fake_llm):
    app = build_app()

    pause = pause_of(start(app, auto=False))
    assert pause["kind"] == "approve_plan" and pause["plan"]["title_variants"][0] == "Data Analyst"
    assert market.calls == []

    out = resume(app, {"action": "edit", "plan": {"max_days_old": 14}}, auto=False)
    assert out["plan"].max_days_old == 14
    assert market.calls[0]["max_days_old"] == 14  # the baseline search used the edited plan
    assert any("edit" in a.lower() for a in out["brief"].run_notes.assumptions)


def test_plan_approval_keeps_the_plan(market, fake_llm):
    app = build_app()
    start(app, auto=False)
    out = resume(app, {"action": "approve"}, auto=False)
    assert out["plan"].max_days_old == fake_llm.plan.max_days_old and "brief" in out


# --- decision 2: too few postings -> broaden at most twice, then carry on ------
def test_thin_market_broadens_twice_then_continues(market, fake_llm):
    market.total = 8
    fake_llm.tool_turns = []
    out = start(build_app())

    brief = out["brief"]
    assert out["broaden_attempts"] == config.MAX_BROADEN_ATTEMPTS == len(brief.run_notes.broadened)
    assert brief.stats.demand.relevant < config.MIN_RELEVANT_POSTINGS
    assert all(i.confidence == "Low" for i in brief.insights)
    assert brief.hiring_outlook.label == "Hard to fill" and brief.hiring_outlook.confidence == "Low"
    assert brief.recommendations.salary_band is None and brief.recommendations.salary_note
    assert any("continu" in a.lower() for a in brief.run_notes.assumptions)
    # the search ended wider than the request, so the facts must name the wider area, not the requested city
    asked, covered = out["resolved"].location, out["stats_inputs"].location
    assert out["scope_widened"] and covered != asked
    volume = next(i.finding for i in brief.insights if i.fact_id == "demand.volume")
    assert f" in {asked} " not in volume


def test_enough_postings_never_broadens(market, fake_llm):
    out = start(build_app())
    assert out.get("broaden_attempts", 0) == 0 and "BroadenedPlan" not in fake_llm.calls


# --- edge cases -----------------------------------------------------------------
def test_large_market_is_analysed_in_parallel_batches(market, fake_llm):
    market.total = 400
    fake_llm.plan = fake_llm.plan.model_copy(update={"target_postings": 300})
    pages = [{"what": "Data Analyst", "where": "Bangalore", "page": p, "title_only": True} for p in range(2, 7)]
    fake_llm.tool_turns = [pages]
    out = start(build_app())

    demand = out["brief"].stats.demand
    assert demand.unique == 300 and demand.relevant == 225 > 200
    assert fake_llm.calls.count("BatchExtraction") == math.ceil(225 / config.BATCH_SIZE)
    assert demand.analysed == 225 and not out.get("failed_batches")
    assert any(i.confidence == "High" for i in out["brief"].insights)


def test_api_down_still_returns_an_honest_brief(market, fake_llm):
    market.fail = lambda n: "timeout"
    out = start(build_app())

    brief = out["brief"]
    assert brief.stats.demand.unique == 0 and brief.hiring_outlook.label in OUTLOOKS
    assert brief.run_notes.warnings and brief.recommendations.salary_band is None
    assert out["brief_markdown"]


def test_rate_limit_mid_run_keeps_what_was_fetched(market, fake_llm):
    market.fail = lambda n: "rate_limit" if n >= 3 else None  # baseline succeeds, later pages are refused
    out = start(build_app())

    assert out["brief"].stats.demand.unique == 50
    assert any(not r.ok and r.error_kind == "rate_limit" for r in out["fetch_log"])


def test_failed_extraction_batch_is_reported_not_fatal(market, fake_llm):
    fake_llm.fail_batches = {0}
    out = start(build_app())

    assert out["failed_batches"] == [0]
    assert out["brief"].stats.demand.analysed == 90 - config.BATCH_SIZE
    assert any("batch" in w.lower() for w in out["brief"].run_notes.warnings)


def test_invented_number_in_prose_is_replaced_by_the_computed_fact(market, fake_llm):
    fake_llm.narrative = BriefNarrative(
        summary="There are 98765 openings and pay is rising 37% a year.",
        insights=[NarratedInsight(fact_id="demand.volume", finding="Roughly 98765 roles are open.")],
        suggested_job_title="Data Analyst", title_rationale="Most common.", outlook_reason="Busy market.")
    out = start(build_app())

    brief = out["brief"]
    assert "98765" not in out["brief_markdown"] and "37%" not in brief.summary
    volume = next(i for i in brief.insights if i.fact_id == "demand.volume")
    assert "120" in volume.finding  # the code-written statement, with the real count
    assert brief.run_notes.warnings


def test_model_that_never_calls_the_tool_still_gets_data(market, fake_llm):
    fake_llm.tool_turns = []  # the model declines to search
    out = start(build_app())
    assert out["brief"].stats.demand.unique == 50  # the code-made baseline search


# --- memory and durability -----------------------------------------------------
def test_currency_preference_is_remembered_across_runs(market, fake_llm):
    app = build_app()

    fake_llm.assessments = [clear(currency="USD")]  # the user asked for USD this time
    first = start(app, details="in USD", thread="run-1", user="asha")
    assert first["brief"].stats.pay.currency == "USD"

    fake_llm.assessments = [clear()]  # says nothing about currency
    second = start(app, thread="run-2", user="asha")
    assert second["brief"].stats.pay.currency == "USD"
    assert any("saved" in a.lower() or "preference" in a.lower() for a in second["brief"].run_notes.assumptions)

    other = start(app, thread="run-3", user="ben")  # another user is unaffected
    assert other["brief"].stats.pay.currency == "INR"


def test_paused_run_survives_a_restart(market, fake_llm):
    fake_llm.assessments = [unclear(), clear("Civil Engineer", "Austin", "us")]

    assert pause_of(start(build_app(durable=True), "Engineer", "Texas"))["kind"] == "clarify"

    restarted = build_app(durable=True)  # new connections, new compiled graph, same files on disk
    assert restarted.get_state(cfg()).next == ("clarify",)
    out = resume(restarted, ["Civil", "Austin"])
    assert out["brief"].resolved.role == "Civil Engineer"


# --- the saved run can be recomputed ---------------------------------------------
def test_saved_run_passes_verification(market, fake_llm, tmp_path):
    from scout.runner import save_outputs
    from scout.verify import verify_run

    out = start(build_app())
    paths = save_outputs(out, tmp_path / "run")
    assert {p.name for p in paths} == {"brief.json", "brief.md", "questions.json", "evidence.json"}
    assert verify_run(tmp_path / "run") == []


def test_graph_has_the_expected_shape():
    from scout.graph import mermaid

    diagram = mermaid()
    for node in ["assess_request", "clarify", "approve_plan", "baseline_fetch", "fetch_agent", "run_tools",
                 "screen_relevance", "broaden_search", "extract_batch", "compute_stats", "write_brief"]:
        assert node in diagram


@pytest.mark.parametrize("role, location", [("", "Bangalore"), ("Data Analyst", "")])
def test_blank_fields_do_not_crash(market, fake_llm, role, location):
    fake_llm.assessments = [unclear(role, location, "in")]
    assert pause_of(start(build_app(), role, location))["kind"] == "clarify"
