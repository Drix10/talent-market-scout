"""Prompt for the brief: wording only. Every number comes from the computed facts."""

from langchain_core.messages import HumanMessage, SystemMessage

from scout.schemas import Fact, HiringOutlook

BRIEF_SYSTEM = """\
You write a job-market brief about one role in one place. The reader is a client-facing account manager \
who will use it to advise an employer on how to advertise and pay for the role. Write plainly and \
specifically, with no hedging filler and no marketing language.

You are given facts that were computed in code from real job postings. Your job is wording only.
- For each fact, write one or two sentences that say the same thing in natural language, keeping every \
number the fact gives. You may add one \
piece of advice for the job advert or the offer (what to name, state or emphasise in it), only when it follows \
directly from that fact. Say nothing about candidates, competition, speed of hiring or how the market feels: \
postings do not show those.
- Use only numbers that appear in the facts, written exactly as the fact writes them. \
Do not round, convert, combine, recompute or add numbers. Write any other count as a word (for example "a handful").
- Do not add claims the facts do not support, such as causes, trends over time, or candidate supply.
- Copy each fact_id exactly. Write one insight per fact, in the order given.
- The summary is two or three sentences with the headline figures: first how many live postings there are, \
in which area and over how many days; then what pay looks like (the median and how many postings state pay, \
or that too few state it); then the most requested skills. If a fact says few or no relevant postings were \
found, or that the search was widened, the summary opens with that.
- The outlook reason is one plain sentence (not a list, no separators) that rewords the computed reason \
given below and keeps every number in it (the score, and each scoring signal's value and points); do not change the label.
- Choose the suggested job title from the common titles listed, exactly as written there, and give one sentence of reasoning.

Code checks every number you write against the facts. A sentence with a number that is not in its fact is replaced \
by the fact's own wording."""


def brief_messages(role: str, location: str, facts: list[Fact], titles: list[str], outlook: HiringOutlook) -> list:
    fact_lines = "\n".join(f"- id={f.id} | {f.confidence} confidence | {f.statement}" for f in facts) or "(no facts)"
    signal_lines = "\n".join(f"- {s.name}: {s.value} ({s.points} points)" for s in outlook.signals) or "(none)"
    ask = (f"Role: {role}\nArea the figures cover: {location or 'whole country'}\n\n"
           f"Facts:\n{fact_lines}\n\n"
           f"Common advertised titles, most common first: {'; '.join(titles) or '(none)'}\n\n"
           f"Hiring outlook: {outlook.label}\nComputed reason: {outlook.reason}\nSignals:\n{signal_lines}\n")
    return [SystemMessage(BRIEF_SYSTEM), HumanMessage(ask)]
