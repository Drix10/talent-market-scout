"""Nodes that plan the search, fetch postings and screen them for relevance."""

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from scout import config, llm, tools
from scout.prompts import gather as prompts
from scout.schemas import BroadenedPlan, FetchRecord, Posting, RelevanceScreen, ResolvedRequest, SearchPlan
from scout.state import ScoutContext, ScoutState, agent_budget, api_calls_used, context_of, relevant_postings

LEVEL_WORDS = {"senior", "junior", "lead", "sr", "jr", "i", "ii", "iii"}
BUDGET_MESSAGE = "NOT RUN: the search budget for this run is used up. Stop searching."


# --- plan -------------------------------------------------------------------
def _clamp_plan(plan: SearchPlan, resolved: ResolvedRequest) -> SearchPlan:
    """Code has the last word on every limit, whatever the model or the user proposed."""
    titles: list[str] = []
    for t in plan.title_variants:
        t = " ".join(t.split())
        if t and t.lower() not in [x.lower() for x in titles]:
            titles.append(t)
    where = plan.where.strip()
    return plan.model_copy(update={
        "title_variants": titles[: config.MAX_TITLE_VARIANTS] or [resolved.role],
        "country": resolved.country,
        "where": where,
        "max_days_old": min(max(plan.max_days_old, 1), 90),
        "distance_km": min(max(plan.distance_km, 0), 100) if where else 0,
        "target_postings": min(max(plan.target_postings, 20), config.MAX_POSTINGS_ANALYSED),
    })


def _default_plan(resolved: ResolvedRequest) -> SearchPlan:
    return SearchPlan(title_variants=[resolved.role], where=resolved.location, country=resolved.country,
                      distance_km=config.DEFAULT_DISTANCE_KM, max_days_old=config.DEFAULT_MAX_DAYS_OLD,
                      target_postings=config.DEFAULT_TARGET_POSTINGS, rationale="Default plan.")


def plan_search(state: ScoutState) -> dict:
    resolved = state["resolved"]
    out: dict = {}
    try:
        plan = llm.structured(SearchPlan, prompts.plan_messages(resolved), label="plan_search")
    except llm.LLMError:
        plan = _default_plan(resolved)
        out["warnings"] = ["The model could not draft a search plan, so a default plan was used."]
    plan = _clamp_plan(plan, resolved)
    out["plan"] = plan
    out["log"] = [f"Search plan: {len(plan.title_variants)} title(s) in {plan.where or 'the whole country'}, "
                  f"last {plan.max_days_old} days, aiming for {plan.target_postings} postings"]
    return out


def _is_approval(decision) -> bool:
    if decision is True:
        return True
    if isinstance(decision, str):
        return decision.strip().lower() == "approve"
    return isinstance(decision, dict) and decision.get("action") == "approve"


def approve_plan(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    plan = state["plan"]
    if context_of(runtime).auto_approve_plan:
        return {"log": ["Search plan approved automatically"]}
    decision = interrupt({"kind": "approve_plan", "plan": plan.model_dump()})
    if _is_approval(decision):
        return {"log": ["Search plan approved"]}
    edits = decision.get("plan") if isinstance(decision, dict) and decision.get("action") == "edit" else None
    try:
        if not isinstance(edits, dict):
            raise ValueError("no plan edits given")
        new = _clamp_plan(SearchPlan.model_validate({**plan.model_dump(), **edits}), state["resolved"])
    except (ValidationError, ValueError):
        return {"warnings": ["The plan edit was not valid, so the original plan was kept."],
                "log": ["Plan edit rejected; original plan kept"]}
    changes = [f"{k}: {getattr(plan, k)!r} -> {getattr(new, k)!r}" for k in SearchPlan.model_fields
               if getattr(plan, k) != getattr(new, k)]
    note = "The user edited the search plan (" + "; ".join(changes or ["no net change"]) + ")."
    return {"plan": new, "assumptions": [note], "log": ["Search plan edited by the user"]}


# --- fetching ---------------------------------------------------------------
def _record_and_postings(artifact: dict) -> tuple[FetchRecord, list[Posting]]:
    return FetchRecord(**artifact["record"]), [Posting(**p) for p in artifact["postings"]]


def _describe(r: FetchRecord) -> str:
    if not r.ok:
        return f"{r.what!r} ({r.purpose}) failed: {r.error_kind}"
    total = f" of {r.total_available} matching" if r.total_available is not None else ""
    return f"{r.what!r} ({r.purpose}): {r.returned} returned{total}, {r.new} new"


def baseline_fetch(state: ScoutState) -> dict:
    plan = state["plan"]
    attempt = state.get("broaden_attempts", 0)
    seen = set(state.get("postings", {}))
    used = api_calls_used(state)
    postings: dict[str, Posting] = {}
    records: list[FetchRecord] = []
    warnings: list[str] = []
    for purpose, days in (("baseline", plan.max_days_old), ("baseline_7d", 7)):
        if used >= config.MAX_API_CALLS:
            warnings.append(f"The {purpose} search was skipped because the search budget is used up.")
            continue
        try:
            _, artifact = tools.run_search(what=plan.title_variants[0], country=plan.country, where=plan.where,
                                           max_days_old=days, distance_km=plan.distance_km, title_only=True)
            record, found = _record_and_postings(artifact)
        except Exception as e:  # run_search should never raise; survive it anyway
            warnings.append(f"The {purpose} search failed ({type(e).__name__}).")
            continue
        used += 0 if record.cached else 1
        record.purpose, record.attempt = purpose, attempt
        record.new = sum(1 for p in found if p.key not in seen and p.key not in postings)
        postings.update({p.key: p for p in found})
        records.append(record)
        if not record.ok:
            what, lost = (("main search", "the market total is unknown") if purpose == "baseline"
                          else ("last-7-days count", "the share of fresh postings is unknown"))
            warnings.append(f"The {what} failed ({(record.error or record.error_kind or 'error').rstrip('.')}), so {lost}.")
    unique = len(seen | set(postings))
    brief = prompts.briefing(plan, [_describe(r) for r in records], unique, max(agent_budget(attempt) - used, 0))
    return {"postings": postings, "fetch_log": records, "agent_turns": 0, "new_in_last_round": None,
            "messages": [HumanMessage(brief)],
            "warnings": warnings,
            "log": [f"Baseline search: {len(postings)} postings fetched, {unique} unique so far"]}


def _stop_reason(state: ScoutState) -> str:
    if api_calls_used(state) >= agent_budget(state.get("broaden_attempts", 0)):
        return "the search budget is used up"
    if state.get("new_in_last_round") == 0:  # the model is told to stop here; code makes sure it does
        return "the last round of searches found nothing new"
    if state.get("agent_turns", 0) >= config.MAX_AGENT_TURNS:
        return "the turn limit for this search round is reached"
    if len(state.get("postings", {})) >= state["plan"].target_postings:
        return "the target number of postings is reached"
    return ""


def fetch_agent(state: ScoutState) -> dict:
    reason = _stop_reason(state)
    if reason:
        return {"messages": [AIMessage(f"Stopping: {reason}.")], "log": [f"Fetch agent stopped: {reason}"]}
    turns = state.get("agent_turns", 0) + 1
    try:
        ai = llm.tool_model([tools.search_jobs]).invoke([SystemMessage(prompts.FETCH_SYSTEM)] + state["messages"])
    except Exception as e:
        return {"messages": [AIMessage("Stopping: the model call failed.")], "agent_turns": turns,
                "warnings": [f"The search agent's model call failed ({type(e).__name__}); continuing with what was found."],
                "log": ["Fetch agent failed; moving on with the postings found"]}
    n = len(getattr(ai, "tool_calls", None) or [])
    return {"messages": [ai], "agent_turns": turns,
            "log": [f"Fetch agent turn {turns}: {n} search call(s) requested" if n else f"Fetch agent turn {turns}: done searching"]}


def run_tools(state: ScoutState) -> dict:
    plan = state["plan"]
    attempt = state.get("broaden_attempts", 0)
    seen = set(state.get("postings", {}))
    used = api_calls_used(state)
    messages: list[ToolMessage] = []
    postings: dict[str, Posting] = {}
    records: list[FetchRecord] = []
    for call in state["messages"][-1].tool_calls:
        if used >= agent_budget(attempt):
            messages.append(ToolMessage(BUDGET_MESSAGE, tool_call_id=call["id"]))
            continue
        try:
            msg = tools.search_jobs.invoke({**call, "args": {**call["args"], "country": plan.country}})
            record, found = _record_and_postings(msg.artifact)
        except Exception as e:  # bad arguments from the model, or a malformed artifact
            messages.append(ToolMessage(f"ERROR: the search could not run ({type(e).__name__}). Check the arguments.",
                                        tool_call_id=call["id"], status="error"))
            continue
        used += 0 if record.cached else 1
        record.attempt = attempt
        record.new = sum(1 for p in found if p.key not in seen and p.key not in postings)
        postings.update({p.key: p for p in found})
        records.append(record)
        msg.content = f"{msg.content} New after removing duplicates: {record.new} ({len(seen | set(postings))} unique so far)."
        messages.append(msg)
    return {"messages": messages, "postings": postings, "fetch_log": records,
            "new_in_last_round": sum(r.new for r in records),
            "log": [f"Ran {len(messages)} tool call(s): {sum(r.new for r in records)} new postings, "
                    f"{len(seen | set(postings))} unique so far"]}


# --- relevance --------------------------------------------------------------
def title_matches(title: str, variants: list[str]) -> bool:
    words = set(re.findall(r"[a-z0-9+#]+", title.lower()))
    for v in variants:
        needed = set(re.findall(r"[a-z0-9+#]+", v.lower())) - LEVEL_WORDS
        if needed and needed <= words:
            return True
    return False


def screen_relevance(state: ScoutState) -> dict:
    plan, role = state["plan"], state["resolved"].role
    todo = [p for k, p in state.get("postings", {}).items() if k not in state.get("relevance", {})]
    chunks = [todo[i:i + config.SCREEN_CHUNK] for i in range(0, len(todo), config.SCREEN_CHUNK)]
    lines = [[f"{n}. {p.title} | {p.company}" for n, p in enumerate(c, 1)] for c in chunks]
    results = (llm.structured_many(RelevanceScreen, [prompts.screen_messages(role, ln) for ln in lines],
                                   label="screen_relevance") if chunks else [])
    verdicts: dict[str, bool] = {}
    fallback, failed = 0, 0
    for chunk, res in zip(chunks, results):
        ok = isinstance(res, RelevanceScreen)
        failed += not ok
        for n, p in enumerate(chunk, 1):
            if ok and (n in res.relevant) != (n in res.irrelevant):
                verdicts[p.key] = n in res.relevant
            else:
                verdicts[p.key] = title_matches(p.title, [role])  # the plan's other titles are search terms, not proof
                fallback += 1
    total = len(state.get("postings", {}))
    relevant = sum(1 for v in {**state.get("relevance", {}), **verdicts}.values() if v)
    out: dict = {"relevance": verdicts,
                 "log": [f"Relevance screen: {relevant} of {total} postings are {role} roles ({fallback} judged by title match)"]}
    if failed:
        out["warnings"] = [f"The relevance screen failed for {failed} batch(es); titles were matched by keyword instead."]
    return out


# --- broadening -------------------------------------------------------------
def _ladder(plan: SearchPlan, attempt: int) -> SearchPlan:
    if attempt == 1:
        return plan.model_copy(update={"max_days_old": max(plan.max_days_old, 60), "distance_km": max(plan.distance_km, 50)})
    return plan.model_copy(update={"where": "", "max_days_old": 90})


def _merge_broader(old: SearchPlan, new: SearchPlan, widens_location: bool) -> SearchPlan:
    """Keep everything the old plan had; take from the model's plan only what is wider."""
    known = [x.lower() for x in old.title_variants]
    return old.model_copy(update={
        "title_variants": old.title_variants + [t for t in new.title_variants if t.lower() not in known],
        "where": new.where if widens_location else old.where,
        "max_days_old": max(old.max_days_old, new.max_days_old),
        "distance_km": max(old.distance_km, new.distance_km),
        "target_postings": max(old.target_postings, new.target_postings),
    })


def _changes(old: SearchPlan, new: SearchPlan) -> list[str]:
    out = []
    if new.where != old.where:
        out.append(f"location {old.where or 'whole country'!r} -> {new.where or 'whole country'!r}")
    if new.max_days_old != old.max_days_old:
        out.append(f"window {old.max_days_old} -> {new.max_days_old} days")
    if new.distance_km != old.distance_km:
        out.append(f"radius {old.distance_km} -> {new.distance_km} km")
    added = [t for t in new.title_variants if t not in old.title_variants]
    if added:
        out.append("added titles " + ", ".join(added))
    return out


def broaden_search(state: ScoutState) -> dict:
    old, resolved = state["plan"], state["resolved"]
    n = state.get("broaden_attempts", 0) + 1
    unique, relevant = len(state.get("postings", {})), len(relevant_postings(state))
    fetch_lines = [_describe(r) for r in state.get("fetch_log", [])]
    warnings: list[str] = []
    new = old
    try:
        out = llm.structured(BroadenedPlan, prompts.broaden_messages(old, n, unique, relevant, fetch_lines),
                             label="broaden_search")
        new = _clamp_plan(_merge_broader(old, out.plan, out.widens_location), resolved)
    except llm.LLMError:
        warnings.append("The model could not propose a wider search, so a fixed widening step was used.")
    if not _changes(old, new):
        new = _clamp_plan(_ladder(old, n), resolved)
    summary = "; ".join(_changes(old, new)) or "nothing could be widened further"
    widened = new.where != old.where or new.distance_km > old.distance_km
    return {"plan": new, "broaden_attempts": n, "scope_widened": state.get("scope_widened", False) or widened,
            "assumptions": [f"Broadened search {n}: {summary}"], "warnings": warnings,
            "log": [f"Broadening the search (attempt {n}): {summary}"]}
