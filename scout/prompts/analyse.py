"""Prompts for the analysis nodes: reading postings and merging skill spellings."""

from langchain_core.messages import HumanMessage, SystemMessage

from scout.schemas import Posting

EXTRACT_SYSTEM = """\
You read job postings for a recruitment-marketing analyst who will describe which skills and what pay \
the market asks for in one occupation. Your output feeds statistics, so accuracy matters more than coverage.

Code checks your answer. Every skill and every pay quote you return is searched for, character for \
character, in the posting it came from, and anything that is not found is discarded. Copying exactly \
is therefore the only way your answer is kept.

For each numbered posting, return one item with:
- skills: up to 12 skills, each copied exactly as written (same spelling, capitals and spacing). \
Do not normalise, translate, expand abbreviations or infer skills the text does not name. \
A skill is something concrete the posting asks the candidate to know or hold: a named tool, technology, \
programming language, platform, method, standard or certification, such as "SQL", "Power BI", "AutoCAD", \
"Six Sigma" or "PMP". Leave out degrees, years of experience, soft filler such as "team player" or \
"good communication", broad fields of work such as "analytics" or "software development", and the job \
title itself or a rewording of it.
- seniority: one of intern, junior, mid, senior, lead, unspecified. Take it from the title or the text. \
Use unspecified when neither says.
- work_mode: remote, hybrid, onsite or unspecified, from the text only.
- pay: only when the posting itself states pay. Give the exact words that state it as `quote`, the amounts \
as plain numbers, the ISO currency code and the period (hour, day, week, month or year). \
Use null when the posting gives no pay. Never estimate pay from the role or the place.

Return exactly one item per posting number, using the number shown in square brackets. \
A posting with nothing to extract still gets an item, with an empty skills list."""

CANON_SYSTEM = """\
You tidy a list of skill names taken from job postings, so that the same skill is counted once \
instead of under several spellings.

Group a set of names only when they are true spelling or abbreviation variants of one and the same thing. \
Examples of correct groups: Postgres, PostgreSQL and Postgre SQL; JS and JavaScript; MS Excel, Microsoft Excel and Excel.

Never merge different things, even when they look alike: Java and JavaScript, SQL and NoSQL, \
Python and PySpark, or Power BI and Tableau are all separate skills. Do not merge a skill with a broader \
or narrower one (for example "SQL" with "MySQL"). Two different products, vendors, standards or levels \
are never one skill, even when they do the same job or are named together in a posting.

For each group give the standard industry name as `canonical`, and list in `variants` the spellings \
from the input that belong to it. Use only spellings that appear in the input list, written exactly as there. \
A skill with no variants in the list needs no group; leave it out."""


def extract_messages(role: str, postings: list[Posting]) -> list:
    numbered = "\n\n".join(
        f"[{n}] Title: {p.title}\nCompany: {p.company}\nLocation: {p.location}\nText: {p.description}"
        for n, p in enumerate(postings, 1)
    )
    ask = (f"Target role: {role}\nThere are {len(postings)} postings, numbered 1 to {len(postings)}.\n\n"
           f"{numbered}\n\nReturn one item for each posting number.")
    return [SystemMessage(EXTRACT_SYSTEM), HumanMessage(ask)]


def canon_messages(skills: list[str]) -> list:
    return [SystemMessage(CANON_SYSTEM),
            HumanMessage("Skill names, one per line:\n" + "\n".join(skills))]
