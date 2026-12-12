"""The graph state: one typed dict, read top to bottom in the order the run fills it."""

import operator
from dataclasses import dataclass
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout import config
from scout.schemas import (
    Fact, FetchRecord, HiringOutlook, HiringRequest, MarketBrief, MarketStats, Posting,
    PostingExtraction, QA, RequestAssessment, ResolvedRequest, SearchPlan, StatsInputs,
)


def merge_dicts(left: dict, right: dict) -> dict:
    """Reducer: later keys win. Makes dedupe idempotent and safe under parallel writes."""
    return {**left, **right}


class ScoutState(TypedDict, total=False):
    # --- 1. intake -----------------------------------------------------------
    request: HiringRequest  # what the user typed; never modified
    preferences: dict[str, str]  # remembered across runs, loaded from the Store (e.g. {"currency": "INR"})

    # --- 2. clarify ----------------------------------------------------------
    assessment: RequestAssessment  # latest verdict: clear or not, and the questions to ask
    clarifications: Annotated[list[QA], operator.add]  # every question asked and answer given
    clarify_rounds: int  # pauses used so far (capped by MAX_CLARIFY_ROUNDS)
    resolved: ResolvedRequest  # the interpretation the search runs on; set once the request is clear
    error: str  # set only when the run cannot proceed (e.g. a country with no data)

    # --- 3. plan and gather --------------------------------------------------
    plan: SearchPlan  # current search plan; replaced when the user edits it or the search is broadened
    messages: Annotated[list[AnyMessage], add_messages]  # the fetch agent's tool-calling transcript only
    agent_turns: int  # model turns in the current fetch attempt
    new_in_last_round: Optional[int]  # postings the agent's latest round of searches added; None before its first round
    postings: Annotated[dict[str, Posting], merge_dicts]  # keyed by dedupe key, so duplicates collapse
    fetch_log: Annotated[list[FetchRecord], operator.add]  # one record per jobs-API call
    relevance: Annotated[dict[str, bool], merge_dicts]  # posting key -> is it the target occupation?
    broaden_attempts: int  # broadened searches so far (capped by MAX_BROADEN_ATTEMPTS)
    scope_widened: bool  # True once a broadened search covers more than the user asked for

    # --- 4. analyse ----------------------------------------------------------
    extractions: Annotated[list[PostingExtraction], operator.add]  # written by parallel extract_batch nodes
    failed_batches: Annotated[list[int], operator.add]  # batches whose extraction failed after retries
    skill_aliases: dict[str, str]  # normalised verbatim skill -> canonical name
    stats_inputs: StatsInputs  # everything the statistics were computed from (saved as evidence)
    stats: MarketStats  # computed in code
    facts: list[Fact]  # findings with confidence tags, computed in code
    outlook: HiringOutlook  # label and signals computed in code

    # --- 5. brief ------------------------------------------------------------
    brief: MarketBrief
    brief_markdown: str

    # --- audit trail (every node may append) ---------------------------------
    assumptions: Annotated[list[str], operator.add]  # shown in the brief's run notes
    warnings: Annotated[list[str], operator.add]  # failures the run survived
    log: Annotated[list[str], operator.add]  # one human-readable line per step, streamed to the UI


class BatchInput(TypedDict):
    """Payload of each Send to extract_batch. Not part of ScoutState."""

    index: int
    role: str
    postings: list[Posting]


@dataclass
class ScoutContext:
    """Per-run settings that are not state: passed as `context=` when invoking the graph."""

    user_id: str = "default"  # namespace for remembered preferences
    auto_approve_plan: bool = False  # skip the search-plan approval pause


def context_of(runtime) -> ScoutContext:
    """The run's context, or defaults when the graph was invoked without one."""
    ctx = getattr(runtime, "context", None)
    return ctx if isinstance(ctx, ScoutContext) else ScoutContext(**(ctx or {}))


# --- small read-only helpers shared by nodes and routing ----------------------
def api_calls_used(state: ScoutState) -> int:
    """Jobs-API calls that actually hit the network (cache hits are free)."""
    return sum(1 for r in state.get("fetch_log", []) if not r.cached and r.error_kind != "budget")


def agent_budget(broaden_attempts: int) -> int:
    """Jobs-API calls that may be used up by the end of this attempt's agent searches.

    Two calls are held back for the baseline of each broadened search still available,
    so the agent cannot spend the retries' budget on its first attempt.
    """
    return config.MAX_API_CALLS - 2 * (config.MAX_BROADEN_ATTEMPTS - broaden_attempts)


def user_asked_to_stop(state: ScoutState) -> bool:
    """True when the user answered the latest clarifying round with stop / cancel / quit."""
    answers = state.get("clarifications", [])
    latest = [qa.answer.strip().lower() for qa in answers if qa.round == answers[-1].round] if answers else []
    return any(a in ("stop", "cancel", "quit") for a in latest)


def relevant_postings(state: ScoutState) -> list[Posting]:
    """Postings judged relevant, newest first, capped at MAX_POSTINGS_ANALYSED."""
    relevance = state.get("relevance", {})
    found = [p for k, p in state.get("postings", {}).items() if relevance.get(k)]
    found.sort(key=lambda p: (p.created, p.key), reverse=True)
    return found[: config.MAX_POSTINGS_ANALYSED]


def market_count(state: ScoutState, purpose: str = "baseline") -> Optional[int]:
    """The API's own count of matching postings, from the latest successful baseline call.

    purpose="baseline" is the whole search window; "baseline_7d" is the last 7 days.
    """
    records = [r for r in state.get("fetch_log", [])
               if r.ok and r.purpose == purpose and r.total_available is not None]
    return max(records, key=lambda r: r.attempt).total_available if records else None
