import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from scout import config, llm, tools
from scout.nodes import gather
from scout.schemas import BroadenedPlan, FetchRecord, Posting, RelevanceScreen, ResolvedRequest, SearchPlan
from scout.state import ScoutContext, ScoutState

RESOLVED = ResolvedRequest(role="Data Analyst", location="Bangalore", country="in")


def make_plan(**kw) -> SearchPlan:
    base = dict(title_variants=["Data Analyst", "BI Analyst"], where="Bangalore", country="in",
                distance_km=25, max_days_old=30, target_postings=150)
    return SearchPlan(**{**base, **kw})


def post(key: str, title: str = "Data Analyst", company: str = "Acme") -> Posting:
    return Posting(key=key, id=key, title=title, company=company)


def artifact(keys, *, ok=True, cached=False, total=None, what="data analyst"):
    rec = FetchRecord(what=what, country="in", ok=ok, cached=cached, returned=len(keys), total_available=total,
                      error_kind=None if ok else "rate_limit")
    return {"record": rec.model_dump(), "postings": [post(k).model_dump() for k in keys]}


def log_calls(n: int) -> list[FetchRecord]:
    return [FetchRecord(what="x") for _ in range(n)]


def raises(*a, **k):
    raise AssertionError("must not be called")


# --- plan_search / _clamp_plan -------------------------------------------------
def test_clamp_plan_enforces_every_limit():
    messy = make_plan(title_variants=[" Data  Analyst ", "data analyst", "", "A", "B", "C", "D", "E"],
                      country="us", max_days_old=500, distance_km=900, target_postings=5)
    p = gather._clamp_plan(messy, RESOLVED)
    assert p.title_variants == ["Data Analyst", "A", "B", "C", "D"][: config.MAX_TITLE_VARIANTS]
    assert (p.country, p.max_days_old, p.distance_km, p.target_postings) == ("in", 90, 100, 20)
    assert gather._clamp_plan(make_plan(target_postings=10_000), RESOLVED).target_postings == config.MAX_POSTINGS_ANALYSED


def test_clamp_plan_defaults_title_and_zeroes_distance_without_place():
    p = gather._clamp_plan(make_plan(title_variants=[" "], where=" ", max_days_old=0, distance_km=30), RESOLVED)
    assert p.title_variants == ["Data Analyst"] and p.distance_km == 0 and p.where == "" and p.max_days_old == 1


def test_plan_search_clamps_model_output(monkeypatch):
    monkeypatch.setattr(llm, "structured", lambda *a, **k: make_plan(country="xx", max_days_old=400))
    out = gather.plan_search({"resolved": RESOLVED})
    assert out["plan"].country == "in" and out["plan"].max_days_old == 90 and out["log"]


def test_plan_search_falls_back_on_llm_error(monkeypatch):
    def boom(*a, **k):
        raise llm.LLMError("plan", ["down"])
    monkeypatch.setattr(llm, "structured", boom)
    out = gather.plan_search({"resolved": RESOLVED})
    assert out["plan"].title_variants == ["Data Analyst"] and out["plan"].where == "Bangalore" and out["warnings"]


# --- approve_plan, through a real graph with a pause ---------------------------
def approve_app():
    g = StateGraph(ScoutState, context_schema=ScoutContext)
    g.add_node("approve_plan", gather.approve_plan)
    g.add_edge(START, "approve_plan")
    g.add_edge("approve_plan", END)
    return g.compile(checkpointer=MemorySaver())


def approve_with(resume, tid):
    app, cfg = approve_app(), {"configurable": {"thread_id": tid}}
    app.invoke({"plan": make_plan(), "resolved": RESOLVED}, cfg, context=ScoutContext())
    assert app.get_state(cfg).next == ("approve_plan",)
    assert app.get_state(cfg).interrupts[0].value["kind"] == "approve_plan"
    app.invoke(Command(resume=resume), cfg, context=ScoutContext())
    return app.get_state(cfg).values


@pytest.mark.parametrize("decision", [{"action": "approve"}, True, "approve"])
def test_approve_plan_accepts_approval_shapes(decision):
    values = approve_with(decision, "a" + str(decision))
    assert values["plan"] == make_plan() and not values.get("assumptions")


def test_approve_plan_edit_merges_clamps_and_records_assumption():
    edit = {"where": "Pune", "max_days_old": 999, "title_variants": ["ML Analyst"]}
    values = approve_with({"action": "edit", "plan": edit}, "e")
    p = values["plan"]
    assert (p.where, p.max_days_old, p.title_variants, p.distance_km) == ("Pune", 90, ["ML Analyst"], 25)
    assert "Pune" in values["assumptions"][0]


def test_approve_plan_invalid_edit_keeps_original():
    values = approve_with({"action": "edit", "plan": {"max_days_old": "soon"}}, "bad")
    assert values["plan"] == make_plan() and values["warnings"]


def test_approve_plan_auto_approve_never_pauses():
    app, cfg = approve_app(), {"configurable": {"thread_id": "auto"}}
    app.invoke({"plan": make_plan(), "resolved": RESOLVED}, cfg, context=ScoutContext(auto_approve_plan=True))
    assert app.get_state(cfg).next == () and app.get_state(cfg).values["log"]


# --- baseline_fetch -------------------------------------------------------------
def test_baseline_two_calls_with_purposes_and_new_counts(monkeypatch):
    calls = []

    def fake(**kw):
        calls.append(kw)
        wide = kw["max_days_old"] == 30
        return "ok", artifact(["a", "b", "c"] if wide else ["a"], total=900 if wide else 120)
    monkeypatch.setattr(tools, "run_search", fake)
    state = {"plan": make_plan(), "broaden_attempts": 1, "postings": {"a": post("a")}, "fetch_log": []}
    out = gather.baseline_fetch(state)
    assert [(c["max_days_old"], c["title_only"], c["what"]) for c in calls] == [(30, True, "Data Analyst"), (7, True, "Data Analyst")]
    base, seven = out["fetch_log"]
    assert (base.purpose, base.attempt, base.new) == ("baseline", 1, 2)
    assert (seven.purpose, seven.attempt, seven.new) == ("baseline_7d", 1, 0)
    assert set(out["postings"]) == {"a", "b", "c"} and out["agent_turns"] == 0
    msg = out["messages"][0]
    assert isinstance(msg, HumanMessage) and "900" in msg.content and "Unique postings so far: 3" in msg.content


def test_baseline_skips_calls_when_budget_used(monkeypatch):
    monkeypatch.setattr(tools, "run_search", raises)
    out = gather.baseline_fetch({"plan": make_plan(), "fetch_log": log_calls(config.MAX_API_CALLS)})
    assert out["fetch_log"] == [] and len(out["warnings"]) == 2


def test_baseline_skips_only_second_call_when_one_left(monkeypatch):
    n = []

    def fake(**kw):
        n.append(1)
        return "ok", artifact(["a"])
    monkeypatch.setattr(tools, "run_search", fake)
    out = gather.baseline_fetch({"plan": make_plan(), "fetch_log": log_calls(config.MAX_API_CALLS - 1)})
    assert len(n) == 1 and [r.purpose for r in out["fetch_log"]] == ["baseline"]


def test_baseline_failures_become_warnings(monkeypatch):
    def fake(**kw):
        if kw["max_days_old"] == 7:
            raise RuntimeError("boom")
        return "ERROR", artifact([], ok=False)
    monkeypatch.setattr(tools, "run_search", fake)
    out = gather.baseline_fetch({"plan": make_plan()})
    assert len(out["warnings"]) == 2 and out["postings"] == {}


# --- fetch_agent ----------------------------------------------------------------
@pytest.mark.parametrize("state_update, word", [
    ({"fetch_log": log_calls(config.MAX_API_CALLS)}, "budget"),
    ({"agent_turns": config.MAX_AGENT_TURNS}, "turn limit"),
    ({"postings": {f"k{i}": post(f"k{i}") for i in range(20)}}, "target"),
])
def test_fetch_agent_stop_conditions_do_not_call_model(monkeypatch, state_update, word):
    monkeypatch.setattr(llm, "tool_model", raises)
    state = {"plan": make_plan(target_postings=20), "messages": [HumanMessage("brief")], **state_update}
    out = gather.fetch_agent(state)
    assert word in out["messages"][0].content and not out["messages"][0].tool_calls


def test_fetch_agent_calls_model_and_counts_turn(monkeypatch):
    ai = AIMessage("", tool_calls=[{"name": "search_jobs", "args": {"what": "x"}, "id": "c1", "type": "tool_call"}])

    class Bound:
        def invoke(self, msgs):
            return ai
    monkeypatch.setattr(llm, "tool_model", lambda tl: Bound())
    out = gather.fetch_agent({"plan": make_plan(), "messages": [HumanMessage("brief")], "agent_turns": 1})
    assert out["messages"] == [ai] and out["agent_turns"] == 2 and out["log"]


def test_fetch_agent_model_exception_ends_loop_with_warning(monkeypatch):
    class Bad:
        def invoke(self, msgs):
            raise RuntimeError("503")
    monkeypatch.setattr(llm, "tool_model", lambda tl: Bad())
    out = gather.fetch_agent({"plan": make_plan(), "messages": [HumanMessage("brief")]})
    assert not out["messages"][0].tool_calls and out["warnings"] and out["agent_turns"] == 1


# --- run_tools ------------------------------------------------------------------
class FakeTool:
    def __init__(self):
        self.seen = []

    def invoke(self, call):
        self.seen.append(call)
        if call["args"].get("what") == "bad":
            raise ValueError("bad arguments")
        keys = call["args"]["what"].split(",")
        return ToolMessage("OK: found.", tool_call_id=call["id"], artifact=artifact(keys, total=50))


def call(id_, what):
    return {"name": "search_jobs", "args": {"what": what}, "id": id_, "type": "tool_call"}


def test_run_tools_injects_country_dedupes_and_answers_every_call(monkeypatch):
    fake = FakeTool()
    monkeypatch.setattr(tools, "search_jobs", fake)
    ai = AIMessage("", tool_calls=[call("c1", "a,b"), call("c2", "b,c"), call("c3", "bad")])
    state = {"plan": make_plan(), "broaden_attempts": 2, "postings": {"a": post("a")}, "messages": [ai]}
    out = gather.run_tools(state)
    assert [c["args"]["country"] for c in fake.seen] == ["in", "in", "in"]
    assert [m.tool_call_id for m in out["messages"]] == ["c1", "c2", "c3"]
    assert out["messages"][2].status == "error"
    assert "New after removing duplicates: 1 (2 unique so far)" in out["messages"][0].content
    assert "New after removing duplicates: 1 (3 unique so far)" in out["messages"][1].content
    assert [(r.new, r.attempt) for r in out["fetch_log"]] == [(1, 2), (1, 2)]
    assert set(out["postings"]) == {"a", "b", "c"}


def test_run_tools_budget_exhausted_still_answers_each_call(monkeypatch):
    monkeypatch.setattr(tools, "search_jobs", FakeTool())
    ai = AIMessage("", tool_calls=[call("c1", "a"), call("c2", "b")])
    reserve = 2 * config.MAX_BROADEN_ATTEMPTS  # held back for the baselines of the broadened searches
    state = {"plan": make_plan(), "messages": [ai], "fetch_log": log_calls(config.MAX_API_CALLS - reserve - 1)}
    out = gather.run_tools(state)
    assert [m.tool_call_id for m in out["messages"]] == ["c1", "c2"]
    assert out["messages"][0].content.startswith("OK") and out["messages"][1].content.startswith("NOT RUN")
    assert len(out["fetch_log"]) == 1


# --- screen_relevance -----------------------------------------------------------
def screen_state(titles):
    posts = {f"k{i}": post(f"k{i}", t) for i, t in enumerate(titles)}
    return {"plan": make_plan(), "resolved": RESOLVED, "postings": posts}


def test_title_matches_ignores_level_words():
    assert gather.title_matches("Senior Data Analyst II", ["Data Analyst"])
    assert gather.title_matches("Sr. Analyst, Data", ["Data Analyst"])
    assert not gather.title_matches("Data Engineer", ["Data Analyst"])
    assert not gather.title_matches("Senior", ["Senior"])


def test_screen_uses_model_verdicts_and_falls_back_for_unclear(monkeypatch):
    # 1 relevant, 2 irrelevant, 3 in both lists, 4 in neither
    monkeypatch.setattr(llm, "structured_many",
                        lambda schema, prompts, **kw: [RelevanceScreen(relevant=[1, 3], irrelevant=[2, 3])])
    out = gather.screen_relevance(screen_state(["Data Analyst", "Data Analyst (fake)", "Data Analyst", "Chef"]))
    assert out["relevance"] == {"k0": True, "k1": False, "k2": True, "k3": False}
    assert "2 judged by title match" in out["log"][0] and "warnings" not in out


def test_screen_failed_chunk_uses_title_match_and_warns(monkeypatch):
    monkeypatch.setattr(config, "SCREEN_CHUNK", 2)
    seen = []

    def fake(schema, prompts, **kw):
        seen.append(len(prompts))
        return [RelevanceScreen(relevant=[1], irrelevant=[2]), llm.LLMError("screen", ["x"])]
    monkeypatch.setattr(llm, "structured_many", fake)
    out = gather.screen_relevance(screen_state(["Data Analyst", "Chef", "Senior Data Analyst", "Data Engineer"]))
    assert seen == [2] and out["relevance"] == {"k0": True, "k1": False, "k2": True, "k3": False}
    assert out["warnings"] and "2 of 4" in out["log"][0]


def test_screen_skips_already_screened(monkeypatch):
    monkeypatch.setattr(llm, "structured_many", raises)
    state = screen_state(["Data Analyst"])
    state["relevance"] = {"k0": True}
    out = gather.screen_relevance(state)
    assert out["relevance"] == {} and "1 of 1" in out["log"][0]


# --- broaden_search -------------------------------------------------------------
def broaden_state(attempts=0, **plan_kw):
    return {"plan": make_plan(**plan_kw), "resolved": RESOLVED, "broaden_attempts": attempts,
            "postings": {}, "relevance": {}}


def test_broaden_never_narrows_and_keeps_titles(monkeypatch):
    proposed = make_plan(title_variants=["Reporting Analyst", "data analyst"], max_days_old=10, distance_km=5,
                         where="Mysore", country="us", target_postings=50)
    monkeypatch.setattr(llm, "structured",
                        lambda *a, **k: BroadenedPlan(plan=proposed, what_changed="w", widens_location=False))
    out = gather.broaden_search(broaden_state(max_days_old=45, distance_km=40))
    p = out["plan"]
    assert p.title_variants == ["Data Analyst", "BI Analyst", "Reporting Analyst"]
    assert (p.where, p.country, p.max_days_old, p.distance_km, p.target_postings) == ("Bangalore", "in", 45, 40, 150)
    assert out["broaden_attempts"] == 1 and out["scope_widened"] is False
    assert out["assumptions"][0].startswith("Broadened search 1:")


def test_broaden_accepts_wider_values_and_location(monkeypatch):
    proposed = make_plan(max_days_old=90, distance_km=100, where="Karnataka")
    monkeypatch.setattr(llm, "structured",
                        lambda *a, **k: BroadenedPlan(plan=proposed, what_changed="w", widens_location=True))
    out = gather.broaden_search(broaden_state(attempts=1))
    p = out["plan"]
    assert (p.where, p.max_days_old, p.distance_km) == ("Karnataka", 90, 100)
    assert out["scope_widened"] is True and out["broaden_attempts"] == 2


def test_broaden_ladder_on_llm_error(monkeypatch):
    def boom(*a, **k):
        raise llm.LLMError("b", ["down"])
    monkeypatch.setattr(llm, "structured", boom)
    one = gather.broaden_search(broaden_state(attempts=0))
    assert (one["plan"].max_days_old, one["plan"].distance_km, one["plan"].where) == (60, 50, "Bangalore")
    assert one["scope_widened"] is True and one["warnings"]
    two = gather.broaden_search(broaden_state(attempts=1))
    assert (two["plan"].where, two["plan"].max_days_old, two["plan"].distance_km) == ("", 90, 0)


def test_broaden_ladder_when_model_changes_nothing(monkeypatch):
    monkeypatch.setattr(llm, "structured",
                        lambda *a, **k: BroadenedPlan(plan=make_plan(), what_changed="w", widens_location=False))
    out = gather.broaden_search(broaden_state())
    assert out["plan"].max_days_old == 60 and out["plan"].distance_km == 50
