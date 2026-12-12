"""The agent as an explicit LangGraph StateGraph.

Nodes do the work; the three functions below make every routing decision, and each
one only reads state. `python -m scout graph` prints this graph as Mermaid.
"""

import sqlite3
from typing import Literal, Union

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send
from pydantic import BaseModel

from scout import config, schemas
from scout.nodes.analyse import canonicalise_skills, compute_stats, extract_batch
from scout.nodes.brief import finalize, write_brief
from scout.nodes.gather import (
    approve_plan, baseline_fetch, broaden_search, fetch_agent, plan_search, run_tools, screen_relevance,
)
from scout.nodes.intake import abort, assess_request, clarify, intake
from scout.state import (
    BatchInput, ScoutContext, ScoutState, api_calls_used, relevant_postings, user_asked_to_stop,
)


# --- decision 1: is the request clear? ---------------------------------------
def route_after_assess(state: ScoutState) -> Literal["plan_search", "clarify", "abort"]:
    if state["assessment"].is_clear:
        return "plan_search"
    # assess_request proceeds on its best guess once the rounds are used up, so still
    # being unclear here means there is nothing searchable (e.g. a country with no data).
    if state.get("clarify_rounds", 0) >= config.MAX_CLARIFY_ROUNDS or user_asked_to_stop(state):
        return "abort"
    return "clarify"


# --- the tool-calling loop: did the model ask for more searches? -------------
def route_after_agent(state: ScoutState) -> Literal["run_tools", "screen_relevance"]:
    # fetch_agent itself stops calling the model once the budget or turn limit is hit,
    # so a message with tool calls here is always one we can still run.
    return "run_tools" if getattr(state["messages"][-1], "tool_calls", None) else "screen_relevance"


# --- decision 2: are there enough relevant postings? -------------------------
def route_after_screen(state: ScoutState) -> Union[str, list[Send]]:
    relevant = relevant_postings(state)
    can_retry = (state.get("broaden_attempts", 0) < config.MAX_BROADEN_ATTEMPTS
                 and api_calls_used(state) < config.MAX_API_CALLS)
    if len(relevant) < config.MIN_RELEVANT_POSTINGS and can_retry:
        return "broaden_search"
    if not relevant:
        return "canonicalise_skills"  # nothing to extract; the brief will say the market is thin
    # Enough postings, or retries used up: analyse what we have, one parallel branch per batch.
    role = state["resolved"].role
    size = config.BATCH_SIZE
    return [
        Send("extract_batch", BatchInput(index=i // size, role=role, postings=relevant[i:i + size]))
        for i in range(0, len(relevant), size)
    ]


def build_graph() -> StateGraph:
    g = StateGraph(ScoutState, context_schema=ScoutContext)

    g.add_node("intake", intake)  # validate input, load remembered preferences
    g.add_node("assess_request", assess_request)  # LLM: clear enough to search?
    g.add_node("clarify", clarify)  # PAUSE 1: ask the user 1-3 questions
    g.add_node("abort", abort)  # nothing searchable: stop with an explanation
    g.add_node("plan_search", plan_search)  # LLM: title variants, location, dates, target
    g.add_node("approve_plan", approve_plan)  # PAUSE 2: user approves or edits the plan
    g.add_node("baseline_fetch", baseline_fetch)  # code: one search of the primary title, plus the market counts
    g.add_node("fetch_agent", fetch_agent)  # LLM with the jobs tool bound: decides the further searches
    g.add_node("run_tools", run_tools)  # runs the tool calls, dedupes postings into state
    g.add_node("screen_relevance", screen_relevance)  # LLM: is each title the target occupation?
    g.add_node("broaden_search", broaden_search)  # LLM: widen the plan (at most twice)
    g.add_node("extract_batch", extract_batch)  # LLM, parallel: skills and pay per posting, verified
    g.add_node("canonicalise_skills", canonicalise_skills)  # LLM: merge spelling variants
    g.add_node("compute_stats", compute_stats)  # code only: statistics, confidence, outlook
    g.add_node("write_brief", write_brief)  # LLM wording over computed facts, numbers checked
    g.add_node("finalize", finalize)  # render Markdown, remember preferences

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    g.add_conditional_edges("assess_request", route_after_assess, ["plan_search", "clarify", "abort"])
    g.add_edge("clarify", "assess_request")  # re-assess with the answers added to state
    g.add_edge("abort", END)

    g.add_edge("plan_search", "approve_plan")
    g.add_edge("approve_plan", "baseline_fetch")
    g.add_edge("baseline_fetch", "fetch_agent")
    g.add_conditional_edges("fetch_agent", route_after_agent, ["run_tools", "screen_relevance"])
    g.add_edge("run_tools", "fetch_agent")
    g.add_conditional_edges("screen_relevance", route_after_screen,
                            ["broaden_search", "extract_batch", "canonicalise_skills"])
    g.add_edge("broaden_search", "baseline_fetch")  # search again with the wider plan

    g.add_edge("extract_batch", "canonicalise_skills")  # fan-in: runs once after every batch
    g.add_edge("canonicalise_skills", "compute_stats")
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", "finalize")
    g.add_edge("finalize", END)
    return g


def _serde() -> JsonPlusSerializer:
    """Checkpoints may only deserialise our own schema classes (LangGraph's allowlist)."""
    allowed = [(schemas.__name__, name) for name, obj in vars(schemas).items()
               if isinstance(obj, type) and issubclass(obj, BaseModel)]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


def build_app(*, durable: bool = False, checkpointer=None, store=None):
    """Compile the graph.

    durable=False: in-memory checkpointer and store (tests, one-off scripts).
    durable=True:  SQLite files under DATA_DIR, so a paused run survives a restart and
                   preferences are remembered across runs.
    """
    if durable and checkpointer is None:
        from langgraph.checkpoint.sqlite import SqliteSaver
        from langgraph.store.sqlite import SqliteStore

        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        checkpointer = SqliteSaver(
            sqlite3.connect(config.DATA_DIR / "checkpoints.sqlite", check_same_thread=False), serde=_serde())
        store = SqliteStore(
            sqlite3.connect(config.DATA_DIR / "memory.sqlite", check_same_thread=False, isolation_level=None))
        store.setup()
    return build_graph().compile(
        checkpointer=checkpointer or MemorySaver(serde=_serde()),
        store=store or InMemoryStore(),
    )


def mermaid() -> str:
    return build_app().get_graph().draw_mermaid()
