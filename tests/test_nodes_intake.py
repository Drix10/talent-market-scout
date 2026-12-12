import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import config, llm
from scout.memory import save_preferences
from scout.nodes import intake as nodes
from scout.schemas import ClarifyingQuestion, HiringRequest, QA, RequestAssessment, ResolvedRequest
from scout.state import ScoutContext, ScoutState


def q(id_: str) -> ClarifyingQuestion:
    return ClarifyingQuestion(id=id_, question=f"Question {id_}?", why="because", options=["a", "b"])


def assessment(clear=True, role="Data Analyst", country="IN", questions=(), currency=None, assumptions=()):
    return RequestAssessment(
        reasoning="r", is_clear=clear, ambiguities=[] if clear else ["something"], questions=list(questions),
        resolved=ResolvedRequest(role=role, location="Bangalore", country=country, currency=currency),
        assumptions=list(assumptions))


def run_assess(monkeypatch, a, rounds=0):
    monkeypatch.setattr(llm, "structured", lambda schema, msgs, **kw: a)
    state = {"request": HiringRequest(role="x", location="y"), "clarify_rounds": rounds}
    return nodes.assess_request(state)


def test_intake_trims_and_loads_preferences():
    store = InMemoryStore()
    save_preferences(store, "u1", {"currency": "INR"})
    rt = Runtime(context=ScoutContext(user_id="u1"), store=store)
    out = nodes.intake({"request": HiringRequest(role="  Data Analyst ", location=" Pune", details=" ")}, rt)
    assert out["request"].role == "Data Analyst" and out["request"].location == "Pune" and out["request"].details == ""
    assert out["preferences"] == {"currency": "INR"} and out["log"]


def test_assess_normalises_case_and_clear_passes_through(monkeypatch):
    out = run_assess(monkeypatch, assessment(country="IN", currency="inr", assumptions=["a1"]))
    assert out["resolved"].country == "in" and out["resolved"].currency == "INR"
    assert out["assumptions"] == ["a1"] and out["assessment"].is_clear


def test_assess_limits_and_dedupes_questions(monkeypatch):
    qs = [q("a"), q("a"), q("b"), q("c"), q("d")]
    out = run_assess(monkeypatch, assessment(clear=False, questions=qs))
    assert [x.id for x in out["assessment"].questions] == ["a", "b", "c"]
    assert len(out["assessment"].questions) <= config.MAX_QUESTIONS and "resolved" not in out


def test_assess_unsupported_country_gets_fixed_question(monkeypatch):
    out = run_assess(monkeypatch, assessment(clear=True, country="ng", questions=[q("x")]))
    a = out["assessment"]
    assert not a.is_clear and [x.id for x in a.questions] == ["supported_market"]
    assert "Stop" in a.questions[0].options and "resolved" not in out


def test_assess_clear_with_empty_role_is_not_clear(monkeypatch):
    a = run_assess(monkeypatch, assessment(clear=True, role=" "))["assessment"]
    assert not a.is_clear and len(a.questions) == 1


def test_assess_unclear_without_questions_is_treated_as_clear(monkeypatch):
    out = run_assess(monkeypatch, assessment(clear=False, questions=[]))
    assert out["assessment"].is_clear and out["resolved"].role == "Data Analyst"


def test_assess_rounds_used_up_proceeds_on_best_guess(monkeypatch):
    out = run_assess(monkeypatch, assessment(clear=False, questions=[q("a")]), rounds=config.MAX_CLARIFY_ROUNDS)
    assert out["assessment"].is_clear
    assert "best guess" in out["assumptions"][-1] and "Data Analyst" in out["assumptions"][-1]


def test_assess_rounds_used_up_but_unsupported_country_stays_unclear(monkeypatch):
    out = run_assess(monkeypatch, assessment(clear=False, country="ng", questions=[q("a")]), rounds=config.MAX_CLARIFY_ROUNDS)
    assert not out["assessment"].is_clear


def test_assess_rounds_used_up_but_empty_role_stays_unclear(monkeypatch):
    out = run_assess(monkeypatch, assessment(clear=False, role="", questions=[q("a")]), rounds=config.MAX_CLARIFY_ROUNDS)
    assert not out["assessment"].is_clear


def test_assess_llm_error_propagates(monkeypatch):
    def boom(*a, **k):
        raise llm.LLMError("assess", ["down"])
    monkeypatch.setattr(llm, "structured", boom)
    with pytest.raises(llm.LLMError):
        nodes.assess_request({"request": HiringRequest(role="x", location="y")})


def test_assess_prompt_mentions_config_values():
    from scout.prompts.intake import assess_system
    text = assess_system()
    assert str(config.MAX_QUESTIONS) in text and "India" in text


def test_abort_messages():
    unsupported = nodes.abort({"assessment": assessment(clear=False, country="ng")})
    assert "ng" in unsupported["error"] and unsupported["log"]
    broad = nodes.abort({"assessment": assessment(clear=False, country="in")})
    assert "too broad" in broad["error"]


# --- clarify, through a real graph with a pause ------------------------------
def clarify_app():
    g = StateGraph(ScoutState)
    g.add_node("clarify", nodes.clarify)
    g.add_edge(START, "clarify")
    g.add_edge("clarify", END)
    return g.compile(checkpointer=MemorySaver())


def paused(resume, tid):
    app = clarify_app()
    cfg = {"configurable": {"thread_id": tid}}
    a = assessment(clear=False, questions=[q("role"), q("city")])
    app.invoke({"assessment": a}, cfg)
    assert app.get_state(cfg).next == ("clarify",)
    payload = app.get_state(cfg).interrupts[0].value
    app.invoke(Command(resume=resume), cfg)
    return payload, app.get_state(cfg).values


def test_clarify_payload_and_dict_answers():
    payload, values = paused({"role": "Civil", "city": " "}, "t1")
    assert payload["kind"] == "clarify" and payload["round"] == 1 and len(payload["questions"]) == 2
    assert [(c.question_id, c.answer) for c in values["clarifications"]] == [("role", "Civil"), ("city", "(no answer)")]
    assert values["clarify_rounds"] == 1 and values["clarifications"][0].round == 1


def test_clarify_list_answers_aligned():
    _, values = paused(["Civil"], "t2")
    assert [c.answer for c in values["clarifications"]] == ["Civil", "(no answer)"]


def test_clarify_single_string_answers_first_question():
    _, values = paused("Civil", "t3")
    assert [c.answer for c in values["clarifications"]] == ["Civil", "(no answer)"]
    assert values["clarifications"][0].question == "Question role?"


def test_empty_role_keeps_the_models_own_questions(monkeypatch):
    a = run_assess(monkeypatch, assessment(clear=False, role="", questions=[q("discipline"), q("city")]))["assessment"]
    assert not a.is_clear and [x.id for x in a.questions] == ["discipline", "city"]
