"""Skill text handling: literal verification against the posting, and spelling-variant merging."""

import re
from typing import Iterable

from scout.schemas import SkillGroup

BUILTIN_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "js": "JavaScript", "javascript": "JavaScript",
    "ts": "TypeScript", "k8s": "Kubernetes", "ms excel": "Excel", "microsoft excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "aws": "AWS", "amazon web services": "AWS",
    "gcp": "Google Cloud", "google cloud platform": "Google Cloud", "ms sql": "SQL Server",
    "mssql": "SQL Server", "ms sql server": "SQL Server", "microsoft sql server": "SQL Server",
    "mongo": "MongoDB", "mongodb": "MongoDB", "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "reactjs": "React", "react.js": "React", "vuejs": "Vue.js", "vue": "Vue.js", "ml": "Machine Learning",
    "machine learning": "Machine Learning", "ai": "AI", "golang": "Go", "py": "Python", "python3": "Python",
    "rails": "Ruby on Rails", "ror": "Ruby on Rails", "ms word": "Word", "microsoft word": "Word", "ms office": "Microsoft Office", "ms powerpoint": "PowerPoint",
    "microsoft powerpoint": "PowerPoint", "gsheets": "Google Sheets", "tableau desktop": "Tableau",
}

_EDGE = " \t\n,;:!?()[]{}\"'*-–•"


def normalise(skill: str) -> str:
    # "." is only stripped at the end, so ".NET" keeps its dot; "C++" and "C#" keep their symbols
    return " ".join(skill.lower().split()).strip(_EDGE).rstrip(".").strip(_EDGE)


def tidy(skill: str) -> str:
    """Tidy capitalisation: keep acronyms and mixed-case names (PostgreSQL), capitalise plain words."""
    words = " ".join(skill.split()).split(" ")
    return " ".join(w if w.isupper() or any(c.isupper() for c in w[1:]) else w.capitalize() for w in words)


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def contains_literal(text: str, quote: str) -> bool:
    """Is `quote` in `text` as whole words? "Excel" is not in "excellent", and "C" is not in "C++"."""
    wanted = _squash(quote)
    if not wanted:
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(wanted) + r"(?![a-z0-9+#])", _squash(text)) is not None


def verify_literals(text: str, candidates: list[str]) -> tuple[list[str], int]:
    kept: list[str] = []
    seen: set[str] = set()
    dropped = 0
    for c in candidates:
        key = normalise(c)
        if not key or not contains_literal(text, c):
            dropped += 1
        elif key not in seen:  # a duplicate is removed silently: it is not an invented skill
            seen.add(key)
            kept.append(c)
    return kept, dropped


def _related(a: str, b: str) -> bool:
    """Could these be two spellings of one skill? Only if they are nearly the same string: one is a short
    extension of the other once spaces and punctuation go (Postgres / PostgreSQL, React / React JS), or one is
    the other's initials (GCP / Google Cloud Platform). 'Ruby' and 'Ruby on Rails' are not."""
    na, nb = normalise(a), normalise(b)
    short, long = sorted((re.sub(r"[^a-z0-9+#]", "", na), re.sub(r"[^a-z0-9+#]", "", nb)), key=len)
    if not short:
        return False
    if long == short or (len(short) >= 4 and long.startswith(short) and len(long) - len(short) <= 3):
        return True

    def initials(text: str) -> str:
        return "".join(word[0] for word in text.split())

    return short in (initials(na), initials(nb)) and long != short


def build_aliases(raw_skills: Iterable[str], groups: list[SkillGroup]) -> dict[str, str]:
    verbatim: dict[str, str] = {}
    for s in raw_skills:
        if normalise(s):
            verbatim.setdefault(normalise(s), s)
    aliases: dict[str, str] = {}
    for g in groups:
        for variant in g.variants:
            key = normalise(variant)
            # first group wins; a merge of unrelated spellings (two different products) is refused
            if key in verbatim and key not in aliases and _related(variant, g.canonical):
                aliases[key] = g.canonical.strip()
    for key, raw in verbatim.items():
        if key not in aliases:
            aliases[key] = BUILTIN_ALIASES.get(key) or tidy(raw)
    return aliases
