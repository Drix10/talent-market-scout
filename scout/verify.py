"""Recompute a saved run from its evidence and report anything that does not match."""

import argparse
from pathlib import Path

from scout.analysis.facts import build_facts
from scout.analysis.grounding import numbers_in, ungrounded
from scout.analysis.outlook import decide_outlook
from scout.analysis.skills import contains_literal
from scout.analysis.stats import compute_stats
from scout.schemas import MarketBrief, StatsInputs


def verify_run(run_dir: Path) -> list[str]:
    try:
        brief = MarketBrief.model_validate_json((run_dir / "brief.json").read_text(encoding="utf-8"))
        inputs = StatsInputs.model_validate_json((run_dir / "evidence.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"Could not load brief.json and evidence.json from {run_dir}: {e}"]

    problems = []
    stats = compute_stats(inputs)
    if stats != brief.stats:
        problems.append("Recomputed statistics differ from the statistics in brief.json.")
    outlook = decide_outlook(stats, inputs)
    if (outlook.label, outlook.score) != (brief.hiring_outlook.label, brief.hiring_outlook.score):
        problems.append(f"Hiring outlook is {brief.hiring_outlook.label} (score {brief.hiring_outlook.score}) but recomputes to {outlook.label} (score {outlook.score}).")

    facts = {f.id: f for f in build_facts(stats, inputs)}
    request_text = f"{brief.request.role} {brief.request.location} {brief.request.details}"
    for i in brief.insights:
        fact = facts.get(i.fact_id)
        if fact is None:
            problems.append(f"Insight '{i.fact_id}' has no matching fact when rebuilt.")
            continue
        if i.postings_count != fact.postings_count:
            problems.append(f"Insight '{i.fact_id}' says {i.postings_count} postings; recomputed {fact.postings_count}.")
        if i.confidence != fact.confidence:
            problems.append(f"Insight '{i.fact_id}' has confidence {i.confidence}; recomputed {fact.confidence}.")
        if len(i.keys) > i.postings_count:
            problems.append(f"Insight '{i.fact_id}' lists {len(i.keys)} posting keys but only {i.postings_count} postings.")
        bad = ungrounded(i.finding, fact.numbers, exempt_text=request_text)
        if bad:
            problems.append(f"Insight '{i.fact_id}' contains numbers not in its fact: {', '.join(bad)}.")

    allowed = [n for f in facts.values() for n in f.numbers] + [n for s in brief.hiring_outlook.signals for n in numbers_in(s.value)]
    bad = ungrounded(brief.summary, allowed, exempt_text=request_text)
    if bad:
        problems.append(f"The summary contains numbers not in the facts: {', '.join(bad)}.")

    text = {p.key: p.title + "\n" + p.description for p in inputs.postings}
    for e in inputs.extractions:
        body = text.get(e.key)
        if body is None:
            problems.append(f"Extraction {e.key} has no posting in the evidence.")
            continue
        problems += [f"Skill '{s}' is not in posting {e.key}." for s in e.skills if not contains_literal(body, s)]
        if e.pay and not contains_literal(body, e.pay.quote):
            problems.append(f"Pay quote '{e.pay.quote}' is not in posting {e.key}.")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scout.verify", description="Recompute a saved run and check it.")
    parser.add_argument("run_dir", type=Path)
    run_dir = parser.parse_args(argv).run_dir
    problems = verify_run(run_dir)
    if problems:
        print(f"{len(problems)} problem(s) found in {run_dir}:")
        print("\n".join(f"- {p}" for p in problems))
        return 1
    print(f"Verified {run_dir}: statistics recompute exactly, facts match, every skill and pay quote is in its posting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
