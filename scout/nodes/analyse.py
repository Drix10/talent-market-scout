"""Analysis nodes: read postings (verified in code), merge skill spellings, compute the statistics."""

from collections import Counter
from datetime import datetime, timezone

from scout import config, fx, llm
from scout.analysis.facts import build_facts, stats_assumptions
from scout.analysis.outlook import decide_outlook
from scout.analysis.skills import build_aliases, contains_literal, verify_literals
from scout.analysis.stats import compute_stats as run_stats  # the node below has the graph's name for it
from scout.prompts.analyse import canon_messages, extract_messages
from scout.schemas import BatchExtraction, PostingExtraction, SkillGroups, StatsInputs
from scout.state import BatchInput, ScoutState, market_count, relevant_postings

MAX_SKILLS_TO_MODEL = 400


def _checker(k: int):
    def check(out: BatchExtraction):
        numbers = [item.i for item in out.items]
        bad = sorted({n for n in numbers if not 1 <= n <= k})
        if bad:
            return f"item numbers {bad} are outside 1..{k}; use the numbers shown in square brackets"
        dup = sorted({n for n in numbers if numbers.count(n) > 1})
        if dup:
            return f"posting numbers {dup} appear more than once; return one item per posting"
        if k - len(set(numbers)) > 0.2 * k:
            return f"only {len(set(numbers))} of {k} postings have an item; return one item for every posting"
        return None
    return check


def _verified(items: list, postings: list) -> tuple[list[PostingExtraction], int, int]:
    """Keep only what is literally in the posting text. Returns (extractions, skills dropped, pay quotes dropped)."""
    out, seen, skills_dropped, pay_dropped = [], set(), 0, 0
    for item in items:
        if not 1 <= item.i <= len(postings) or item.i in seen:
            continue
        seen.add(item.i)
        p = postings[item.i - 1]
        text = p.title + "\n" + p.description
        skills, dropped = verify_literals(text, item.skills[:12])
        pay = item.pay
        if pay is not None:
            if contains_literal(text, pay.quote) and pay.min_amount > 0:
                pay = pay.model_copy(update={"currency": pay.currency.upper()})
            else:
                pay, pay_dropped = None, pay_dropped + 1
        out.append(PostingExtraction(key=p.key, seniority=item.seniority, work_mode=item.work_mode,
                                     skills=skills, pay=pay, dropped=dropped))
        skills_dropped += dropped
    return out, skills_dropped, pay_dropped


def extract_batch(batch: BatchInput) -> dict:
    index, postings = batch["index"], batch["postings"]
    warnings = []
    try:
        result = llm.structured(BatchExtraction, extract_messages(batch["role"], postings),
                                check=_checker(len(postings)), label=f"extract_batch[{index}]")
    except llm.LLMError as e:
        result = e.last_output
        if result is None:
            return {"failed_batches": [index],
                    "warnings": [f"Skill extraction failed for batch {index}; its {len(postings)} postings "
                                 "are left out of the skill and pay figures."],
                    "log": [f"Extraction batch {index}: failed, {len(postings)} postings skipped"]}
        warnings.append(f"Skill extraction for batch {index} was only partly valid; the usable items were kept.")
    extractions, skills_dropped, pay_dropped = _verified(result.items, postings)
    line = (f"Extraction batch {index}: read {len(extractions)} of {len(postings)} postings; dropped "
            f"{skills_dropped} skills and {pay_dropped} pay quotes not found in the text")
    return {"extractions": extractions, "warnings": warnings, "log": [line]}


def canonicalise_skills(state: ScoutState) -> dict:
    counts = Counter(s for e in state.get("extractions", []) for s in e.skills)
    if not counts:
        return {"skill_aliases": {}, "log": ["Skill names: no skills to merge"]}
    raw = [s for s, _ in counts.most_common()]
    warnings = []
    try:
        groups = llm.structured(SkillGroups, canon_messages(raw[:MAX_SKILLS_TO_MODEL]), label="canonicalise_skills").groups
    except llm.LLMError:
        groups = []
        warnings.append("Skill spellings were merged with the built-in table only, because the model call failed.")
    aliases = build_aliases(raw, groups)
    return {"skill_aliases": aliases, "warnings": warnings,
            "log": [f"Skill names: {len(raw)} spellings merged into {len(set(aliases.values()))} skills"]}


def compute_stats(state: ScoutState) -> dict:
    resolved, plan = state["resolved"], state["plan"]
    prefs = state.get("preferences", {})
    local = config.ADZUNA_COUNTRIES.get(resolved.country, ("", "USD"))[1]
    saved = prefs.get("currency")
    target = resolved.currency or saved or local
    extractions = state.get("extractions", [])
    pay_currencies = {e.pay.currency for e in extractions if e.pay}
    rates, rate_source = fx.get_rates(target, {local} | pay_currencies)
    records = [r for r in state.get("fetch_log", []) if r.ok]
    widened = state.get("scope_widened", False)
    # Once a search is widened the figures describe the wider area, so that is the place the facts name.
    location = resolved.location
    if widened:
        location = f"the area within {plan.distance_km} km of {plan.where}" if plan.where else ""  # "" = whole country
    inputs = StatsInputs(
        as_of=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        role=resolved.role, location=location, country=resolved.country,
        target_currency=target, fx_rates=rates, fx_source=rate_source,
        requested_seniority=resolved.seniority, window_days=plan.max_days_old,
        market_total=market_count(state, "baseline"), market_last_7_days=market_count(state, "baseline_7d"),
        fetched=sum(r.returned for r in records), unique=len(state.get("postings", {})),
        relevant=sum(1 for v in state.get("relevance", {}).values() if v),
        scope_widened=widened,
        postings=relevant_postings(state), extractions=extractions,
        skill_aliases=state.get("skill_aliases", {}),
    )
    stats = run_stats(inputs)
    facts = build_facts(stats, inputs)
    outlook = decide_outlook(stats, inputs)
    assumptions = stats_assumptions(stats, inputs)
    if not resolved.currency and saved and target == saved:
        assumptions.append(f"Pay is shown in {saved}, the currency saved from an earlier run.")
    line = (f"Statistics: {stats.demand.analysed} postings analysed, {stats.pay.disclosed} state pay, "
            f"{len(facts)} findings, outlook {outlook.label}")
    return {"stats_inputs": inputs, "stats": stats, "facts": facts, "outlook": outlook,
            "assumptions": assumptions, "log": [line]}
