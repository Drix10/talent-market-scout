"""Two small prompt evals against the configured model (about 30 small LLM calls).

    python -m evals.run_evals

1. Clarify decision: for each labelled request, does the agent pause to ask, or go straight through?
2. Relevance screen: for each labelled job title, is it judged the target occupation?

Writes evals/RESULTS.md. These are the two model judgements that route the graph, so
they are the two worth measuring.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from scout import config
from scout.nodes.gather import screen_relevance
from scout.nodes.intake import assess_request
from scout.schemas import HiringRequest, Posting, ResolvedRequest, SearchPlan

HERE = Path(__file__).parent


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def clarify_case(case: dict) -> dict:
    request = HiringRequest(role=case["role"], location=case["location"], details=case["details"])
    try:
        assessment = assess_request({"request": request, "clarifications": [], "clarify_rounds": 0})["assessment"]
        got = "clear" if assessment.is_clear else "ask"
    except Exception as e:  # a failed call counts as a miss, not a crash
        got = f"error: {type(e).__name__}"
    return {**case, "got": got, "ok": got == case["expect"]}


def relevance_group(group: dict) -> list[dict]:
    titles = [(t, True) for t in group["relevant"]] + [(t, False) for t in group["irrelevant"]]
    postings = {f"k{i}": Posting(key=f"k{i}", id=str(i), title=title, company="Acme") for i, (title, _) in enumerate(titles)}
    state = {
        "postings": postings, "relevance": {},
        "plan": SearchPlan(title_variants=[group["role"]], where="", country="us"),
        "resolved": ResolvedRequest(role=group["role"], location="", country="us"),
    }
    verdicts = screen_relevance(state)["relevance"]
    return [{"role": group["role"], "title": title, "expect": expect, "got": verdicts.get(f"k{i}"),
             "ok": verdicts.get(f"k{i}") == expect} for i, (title, expect) in enumerate(titles)]


def score(rows: list[dict]) -> str:
    return f"{sum(r['ok'] for r in rows)}/{len(rows)}"


def mark(row: dict) -> str:
    return "ok" if row["ok"] else "**MISS**"


def main() -> None:
    with ThreadPoolExecutor(max_workers=config.MAX_CONCURRENCY) as pool:
        clarify = list(pool.map(clarify_case, load("cases_clarify.jsonl")))
    relevance = [row for group in load("cases_relevance.jsonl") for row in relevance_group(group)]
    held_out = [r for r in clarify if r.get("held_out")]

    lines = [
        "# Prompt eval results", "",
        f"Model: `{config.MODEL}`. Run on {date.today().isoformat()} with `python -m evals.run_evals`.", "",
        f"## Clarify decision: {score(clarify)} correct", "",
        f"Of these, {score(held_out)} on the held-out cases, which were written after the last prompt change "
        "and never used to tune it.", "",
        "| Role | Location | Expected | Got | Held out | |", "|---|---|---|---|---|---|",
        *[f"| {r['role']} | {r['location']} | {r['expect']} | {r['got']} | {'yes' if r.get('held_out') else ''} | {mark(r)} |"
          for r in clarify],
        "", f"## Relevance screen: {score(relevance)} correct", "",
        "| Target role | Posting title | Expected relevant | Got | |", "|---|---|---|---|---|",
        *[f"| {r['role']} | {r['title']} | {r['expect']} | {r['got']} | {mark(r)} |" for r in relevance],
        "",
    ]
    (HERE / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"clarify {score(clarify)} (held out {score(held_out)})  relevance {score(relevance)}  -> evals/RESULTS.md")
    for r in clarify + relevance:
        if not r["ok"]:
            print("MISS:", {k: v for k, v in r.items() if k not in ("details", "note", "ok")})


if __name__ == "__main__":
    main()
