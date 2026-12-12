"""Prompt text for planning, fetching, screening and broadening the search."""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from scout import config
from scout.schemas import ResolvedRequest, SearchPlan

# The fetch agent's standing instructions. Numbers (target, calls left) arrive in the briefing message.
FETCH_SYSTEM = """You gather job postings for a market brief by calling the search_jobs tool. The brief is for a recruiter who wants to know how one role is advertised in one place, so you need many distinct postings for that role, not many calls.

Each briefing message gives the search plan, what has been found so far and how many calls are left. Work like this:
- Cover the title variants in the plan that have not been searched yet.
- When a query's total is larger than what you have fetched, ask for its next page with the same arguments and a higher page number.
- If a query returned nothing, try an alternative spelling of the place or of the title once.
- Do not repeat a query that returned nothing new.
- You may issue several tool calls in one turn.
- Stop by replying with one short sentence and no tool call when the target is reached, when searches stop returning new postings, or when you are told the budget is used up."""


def plan_system() -> str:
    return f"""You plan a search of live job postings for a market brief. The brief is for a recruiter who wants to understand demand, pay and skills for one role in one place.

Choose:
- title_variants: the role's own title first, then up to {config.MAX_TITLE_VARIANTS - 1} other titles employers use for exactly the same job: a different wording, a common abbreviation or a regional name. Anyone holding one of these titles must be doing the target job. One or two exact titles are better than five loose ones.
- where: the location text for a jobs site, spelled the way it would be; empty to search the whole country.
- distance_km: a radius around the place, suited to a metro area ({config.DEFAULT_DISTANCE_KM} is a sensible default for a city).
- max_days_old: how recent postings must be ({config.DEFAULT_MAX_DAYS_OLD} is the usual window).
- target_postings: about {config.DEFAULT_TARGET_POSTINGS} unless the market is clearly small.
- rationale: one or two sentences on the choices.
Keep the country exactly as given."""


def plan_messages(resolved: ResolvedRequest) -> list:
    text = (f"Role: {resolved.role}\nLocation: {resolved.location or '(whole country)'}\n"
            f"Country code: {resolved.country}\nSeniority: {resolved.seniority}\nWork mode: {resolved.work_mode}")
    return [SystemMessage(plan_system()), HumanMessage(text)]


def briefing(plan: SearchPlan, found_lines: list[str], unique: int, calls_left: int) -> str:
    return (f"Search plan:\n{json.dumps(plan.model_dump(), indent=2)}\n\n"
            "Baseline searches already made (first title variant, title only):\n" + "\n".join(found_lines or ["(none ran)"])
            + f"\n\nUnique postings so far: {unique}. Target: {plan.target_postings}. Search calls left: {calls_left}.")


SCREEN_SYSTEM = """You screen job postings for a market brief. Decide, from each posting's title and employer, whether it is the target occupation.

Relevant means the same occupation as the target role, whatever the seniority or wording ("Senior Data Analyst" and "Data Analyst II" are both Data Analyst). A neighbouring occupation is not relevant: a Business Analyst is not a Data Analyst, a Data Engineer is not a Data Analyst, a Civil Engineering Technician is not a Civil Engineer. When a title is too vague to tell, leave it out of both lists.

Reply with the numbers of the relevant postings and the numbers of the irrelevant ones."""


def screen_messages(role: str, lines: list[str]) -> list:
    text = f"Target role: {role}\n\nPostings:\n" + "\n".join(lines)
    return [SystemMessage(SCREEN_SYSTEM), HumanMessage(text)]


def broaden_system() -> str:
    return f"""A job-posting search found too few postings for the target role. Widen the search plan so that it finds more of the same occupation. Widen only; never narrow.

- Search attempt 1 widens within the same place: raise max_days_old (up to 90), raise distance_km (up to 100), and add adjacent titles for the same occupation.
- Search attempt 2 may widen the place itself: the surrounding region first, then the whole country (empty where). Set widens_location to true only if the new place is larger than before.
- Keep the existing title variants and the country. At most {config.MAX_TITLE_VARIANTS} variants in total.
- what_changed: one sentence a client could read."""


def broaden_messages(plan: SearchPlan, attempt: int, unique: int, relevant: int, fetch_lines: list[str]) -> list:
    text = (f"This is broadening attempt {attempt} of {config.MAX_BROADEN_ATTEMPTS}.\n"
            f"Current plan:\n{json.dumps(plan.model_dump(), indent=2)}\n\n"
            f"Found {unique} unique postings, of which {relevant} are the target role (at least {config.MIN_RELEVANT_POSTINGS} are wanted).\n"
            "Searches made:\n" + "\n".join(fetch_lines or ["(none)"]))
    return [SystemMessage(broaden_system()), HumanMessage(text)]
