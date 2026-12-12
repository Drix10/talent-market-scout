"""Brief nodes: model wording over computed facts (numbers checked in code), then render and remember."""

from datetime import datetime, timezone
from typing import Optional

from langchain_core.runnables import RunnableConfig

from scout import config as settings
from scout import llm
from scout.analysis.facts import found, salary_band
from scout.analysis.grounding import numbers_in, ungrounded
from scout.memory import save_preferences
from scout.prompts.brief import brief_messages
from scout.render import render_markdown
from scout.schemas import (
    BriefNarrative, EvidenceRef, Fact, FetchRecord, Insight, MarketBrief, Recommendations, RunNotes,
)
from scout.state import ScoutState, api_calls_used, context_of


def _request_text(state: ScoutState) -> str:
    r = state["request"]
    return f"{r.role} {r.location} {r.details}"


def _bad_parts(narr: BriefNarrative, facts: list[Fact], outlook, exempt: str) -> dict[str, str]:
    """Part name -> what is wrong with it. Parts not listed passed the grounding check."""
    by_id = {f.id: f for f in facts}
    shared = [n for f in facts for n in f.numbers]
    for s in outlook.signals:
        shared += numbers_in(s.value) + numbers_in(s.note) + [s.points]
    shared.append(outlook.score)
    bad = {}
    for part, text in (("summary", narr.summary), ("outlook_reason", narr.outlook_reason),
                       ("title_rationale", narr.title_rationale)):
        extra = ungrounded(text, shared, exempt_text=exempt)
        if extra:
            bad[part] = f"{part} contains numbers not in the facts: {', '.join(extra)}"
    if shared and "summary" not in bad and not numbers_in(narr.summary):
        bad["summary"] = "the summary states no figures: give the market size, pay and skills with the facts' numbers"
    lost = ungrounded(outlook.reason, numbers_in(narr.outlook_reason))  # the score and each signal's value must survive
    if "outlook_reason" not in bad and not numbers_in(narr.outlook_reason):
        bad["outlook_reason"] = "the outlook reason gives no figures: name the signals that scored, with their values"
    elif "outlook_reason" not in bad and lost:
        bad["outlook_reason"] = f"the outlook reason leaves out numbers from the computed reason: {', '.join(lost)}"
    if not narr.suggested_job_title.strip():
        bad["title"] = "suggested_job_title is empty"
    for ins in narr.insights:
        fact = by_id.get(ins.fact_id)
        if fact is None:
            bad[f"unknown:{ins.fact_id}"] = f"fact_id '{ins.fact_id}' is not one of the given facts"
            continue
        extra = ungrounded(ins.finding, fact.numbers, exempt_text=exempt)
        dropped = ungrounded(fact.statement, numbers_in(ins.finding))  # a rewording that loses numbers can change the meaning
        if extra:
            bad[f"insight:{ins.fact_id}"] = f"the finding for {ins.fact_id} contains numbers not in that fact: {', '.join(extra)}"
        elif dropped:
            bad[f"insight:{ins.fact_id}"] = f"the finding for {ins.fact_id} leaves out numbers from that fact: {', '.join(dropped)}"
    return bad


def _query_line(r: FetchRecord) -> str:
    what = f"'{r.what}' in {r.where or r.country.upper()}, last {r.max_days_old} days, page {r.page}"
    if not r.ok:
        return f"{what}: failed ({(r.error or r.error_kind or 'error').rstrip('.')})"
    total = f" of {r.total_available} matching" if r.total_available is not None else ""
    return f"{what}: {r.returned} postings returned{total}, {r.new} new" + (" (cached)" if r.cached else "")


def _run_notes(state: ScoutState, config: RunnableConfig, warnings: list[str]) -> RunNotes:
    demand = state["stats"].demand
    assumptions = list(state.get("assumptions", []))
    if demand.relevant < settings.MIN_RELEVANT_POSTINGS:
        assumptions.append(f"{found(demand.relevant).capitalize()}, below the {settings.MIN_RELEVANT_POSTINGS} "
                           "wanted; the run continued with what it had after the allowed broadened searches.")
    log = state.get("fetch_log", [])
    all_warnings = state.get("warnings", []) + warnings
    by_model = [r for r in log if r.purpose == "agent"]
    failed = sum(1 for r in by_model if not r.ok)
    if failed:
        all_warnings.append(f"{failed} of the model's {len(by_model)} searches failed and were skipped; "
                            "they are marked in the list of searches.")
    if state.get("failed_batches"):
        all_warnings.append(f"{len(state['failed_batches'])} extraction batches failed, so skill and pay figures cover fewer postings.")
    return RunNotes(
        questions=state.get("clarifications", []), queries=[_query_line(r) for r in log],
        api_calls=api_calls_used(state), cache_hits=sum(1 for r in log if r.cached),
        postings_fetched=demand.fetched, duplicates_removed=max(0, demand.fetched - demand.unique),
        postings_relevant=demand.relevant, postings_analysed=demand.analysed,
        broadened=[a for a in assumptions if a.startswith("Broadened search")],
        assumptions=[a for a in assumptions if not a.startswith("Broadened search")],
        warnings=all_warnings, model=settings.MODEL,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        thread_id=config.get("configurable", {}).get("thread_id", ""),
    )


def write_brief(state: ScoutState, config: RunnableConfig) -> dict:
    resolved, stats, facts, outlook = state["resolved"], state["stats"], state["facts"], state["outlook"]
    exempt = _request_text(state)
    titles = [t.name for t in stats.titles]
    warnings: list[str] = []

    def grounded(out: BriefNarrative) -> Optional[str]:
        bad = _bad_parts(out, facts, outlook, exempt)
        return "; ".join(bad.values()) or None

    # The area the figures cover: the requested place, or the wider one after a broadened search.
    where = (state["stats_inputs"].location
             or settings.ADZUNA_COUNTRIES.get(resolved.country, (resolved.country,))[0])
    try:
        narr = llm.structured(BriefNarrative, brief_messages(resolved.role, where, facts, titles, outlook),
                              check=grounded, label="write_brief")
    except llm.LLMError as e:
        narr = e.last_output
        warnings.append("The model's wording for the brief was rejected, so computed statements were used "
                        "where it failed the number check.")
    bad = _bad_parts(narr, facts, outlook, exempt) if narr else {}
    said = {i.fact_id: i.finding for i in narr.insights if f"insight:{i.fact_id}" not in bad} if narr else {}

    def part(name: str, wording: str, fallback: str) -> str:
        return wording if narr and name not in bad and wording.strip() else fallback

    postings = {p.key: p for p in state["stats_inputs"].postings}
    insights = []
    for f in facts:
        refs = [postings[k] for k in f.keys if k in postings][:5]
        insights.append(Insight(
            fact_id=f.id, finding=said.get(f.id, f.statement), confidence=f.confidence,
            confidence_reason=f.confidence_reason, postings_count=f.postings_count, keys=f.keys,
            evidence=[EvidenceRef(key=p.key, title=p.title, company=p.company, url=p.url) for p in refs]))
    by_id = {f.id: f.statement for f in facts}
    headline = [by_id[i] for i in ("demand.volume", "pay.range", "skills.top") if i in by_id]
    summary_fallback = " ".join(headline or [f.statement for f in facts[:2]]) or (
        f"No usable postings were found for {resolved.role} in {where}, so this brief has no market figures.")
    band, band_note = salary_band(stats)
    floor = settings.MIN_LEAD_SKILL_POSTINGS  # one or two postings are not a pattern
    lead = [s.name for s in stats.skills if s.count >= floor][:6]
    skills_note = (f"named in at least {floor} of the {stats.skill_postings} postings that name any skill" if lead
                   else f"no skill is named in {floor} or more postings")
    top_title = titles[0] if titles else resolved.role
    recs = Recommendations(
        suggested_job_title=part("title", narr.suggested_job_title.strip() if narr else "", top_title),
        title_rationale=part("title_rationale", narr.title_rationale if narr else "", ""),
        salary_band=band, salary_note="" if band else band_note,
        lead_skills=lead, skills_note=skills_note)
    outlook = outlook.model_copy(update={"reason": part("outlook_reason", narr.outlook_reason if narr else "", outlook.reason)})
    if bad:
        warnings.append(f"Wording was replaced by the computed statement in {len(bad)} part(s) that failed the number check.")
    brief = MarketBrief(
        request=state["request"], resolved=resolved,
        summary=part("summary", narr.summary if narr else "", summary_fallback),
        insights=insights, recommendations=recs, hiring_outlook=outlook,
        run_notes=_run_notes(state, config, warnings), stats=stats)
    line = f"Brief written: {len(insights)} insights, outlook {outlook.label}, {len(bad)} wording parts replaced"
    return {"brief": brief, "warnings": warnings, "log": [line]}


def finalize(state: ScoutState, runtime) -> dict:
    brief = state["brief"]
    currency = state["resolved"].currency
    if currency:
        save_preferences(runtime.store, context_of(runtime).user_id, {"currency": currency})
    return {"brief_markdown": render_markdown(brief),
            "log": ["Brief rendered" + (f"; saved {currency} as the default currency" if currency else "")]}
