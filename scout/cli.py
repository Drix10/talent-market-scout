"""Command line: thin on purpose. Streaming, pauses and saving are in scout.runner."""

import argparse
import re
import sys
from pathlib import Path
from typing import Optional

from scout import runner
from scout.schemas import HiringRequest

INT_FIELDS = {"distance_km", "max_days_old", "target_postings"}


def ask_questions(payload: dict) -> dict:
    answers = {}
    for q in payload["questions"]:
        options = q.get("options", [])
        print(f"\n{q['question']}\n  ({q['why']})")
        for n, option in enumerate(options, 1):
            print(f"  {n}. {option}")
        reply = input("Your answer (a number or your own words): ").strip()
        answers[q["id"]] = options[int(reply) - 1] if reply.isdigit() and 1 <= int(reply) <= len(options) else reply
    return answers


def ask_plan(payload: dict) -> dict:
    print("\nProposed search plan:")
    for field, value in payload["plan"].items():
        print(f"  {field}: {value}")
    reply = input("Press Enter to approve, or edit with field=value pairs (title_variants separated by ;): ").strip()
    if not reply:
        return {"action": "approve"}
    edits = {}
    for pair in re.split(r"\s+(?=\w+=)", reply):
        field, _, value = pair.partition("=")
        field, value = field.strip(), value.strip()
        if field == "title_variants":
            edits[field] = [v.strip() for v in value.split(";") if v.strip()]
        else:
            edits[field] = int(value) if field in INT_FIELDS and value.isdigit() else value
    return {"action": "edit", "plan": edits}


def ask(payload: dict):
    return ask_questions(payload) if payload["kind"] == "clarify" else ask_plan(payload)


def drive(app, thread_id: str, out: Optional[str], user: str, yes: bool, **start) -> int:
    """Stream the run, answer each pause on stdin, and carry on until the run ends or stops."""
    while True:
        paused = None
        for event in runner.run(app, thread_id=thread_id, user_id=user, auto_approve_plan=yes, **start):
            if event["type"] == "log":
                print(f"[{event['node']}] {event['line']}")
            elif event["type"] == "interrupt":
                paused = event["payload"]
            elif event["type"] == "error":
                print(f"Run stopped: {event['message']}\nResume with: python -m scout resume {thread_id}")
                return 1
            else:
                return finish(event["values"], thread_id, out)
        try:
            start = {"resume": ask(paused)}
        except EOFError:
            print(f"\nInput closed. Resume with: python -m scout resume {thread_id}")
            return 3


def finish(values: dict, thread_id: str, out: Optional[str]) -> int:
    print("\n" + (values.get("brief_markdown") or f"No brief was produced. {values.get('error', '')}"))
    for path in runner.save_outputs(values, Path(out or Path("runs") / thread_id)):
        print(f"Saved {path}")
    print(f"Thread id: {thread_id}")
    return 0 if values.get("brief") else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scout", description="Job-market brief from real postings.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="make a brief")
    p.add_argument("role")
    p.add_argument("location")
    p.add_argument("--details", default="")
    p.add_argument("--yes", action="store_true", help="approve the search plan automatically")
    p.add_argument("--user", default="default")
    p.add_argument("--out")
    r = sub.add_parser("resume", help="continue a paused run")
    r.add_argument("thread_id")
    r.add_argument("--user", default="default")
    r.add_argument("--out")
    sub.add_parser("graph", help="print the graph as Mermaid")
    v = sub.add_parser("verify", help="recheck a saved run")
    v.add_argument("dir")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.cmd == "verify":
        from scout.verify import main as verify_main
        return verify_main([args.dir])
    from scout.graph import build_app, mermaid
    if args.cmd == "graph":
        print(mermaid())
        return 0
    problems = runner.preflight()
    if problems:
        print("Cannot run:\n  " + "\n  ".join(problems))
        return 2
    app = build_app(durable=True)
    if args.cmd == "run":
        thread_id = runner.new_thread_id()
        print(f"Thread id: {thread_id}")
        request = HiringRequest(role=args.role, location=args.location, details=args.details)
        return drive(app, thread_id, args.out, args.user, args.yes, request=request)
    payload = runner.pending_interrupt(app, args.thread_id)
    if payload is None:
        print("That thread has no pending question. Nothing to resume.")
        return 1
    return drive(app, args.thread_id, args.out, args.user, False, resume=ask(payload))
