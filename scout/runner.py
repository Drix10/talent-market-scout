"""Runs the graph and turns its output into plain events. Shared by the CLI, the web UI and tests."""

import json
import os
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional

from langgraph.types import Command

from scout import config
from scout.schemas import HiringRequest
from scout.state import ScoutContext

PROVIDER_KEYS = {"google_genai": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def preflight() -> list[str]:
    """Problems that would stop a run, in plain words. Only reports whether keys are set, never their values."""
    problems = []
    if not config.ADZUNA_APP_ID or not config.ADZUNA_APP_KEY:
        problems.append("ADZUNA_APP_ID and ADZUNA_APP_KEY are not both set; the jobs search cannot run.")
    key = PROVIDER_KEYS.get(config.MODEL.split(":")[0])
    if key and not os.getenv(key):
        problems.append(f"{key} is not set, but the model {config.MODEL} needs it.")
    return problems


def new_thread_id() -> str:
    return uuid.uuid4().hex[:12]


def _cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "max_concurrency": config.MAX_CONCURRENCY, "recursion_limit": 60}


def run(app, *, thread_id: str, request: Optional[HiringRequest] = None, resume: Any = None,
        user_id: str = "default", auto_approve_plan: bool = False) -> Iterator[dict]:
    """Start a thread (request) or resume one (resume). Yields events; never raises."""
    try:
        if request is None and resume is None:
            raise ValueError("run needs a request to start or an answer to resume")
        inputs = {"request": request} if request is not None else Command(resume=resume)
        context = ScoutContext(user_id=user_id, auto_approve_plan=auto_approve_plan)
        for chunk in app.stream(inputs, _cfg(thread_id), context=context, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    yield {"type": "interrupt", "payload": update[0].value}
                    return
                for line in (update or {}).get("log", []):
                    yield {"type": "log", "node": node, "line": line}
        yield {"type": "done", "values": get_values(app, thread_id)}
    except Exception as e:  # the caller shows the message; a traceback would not help them
        yield {"type": "error", "message": f"{type(e).__name__}: {e}"}


def pending_interrupt(app, thread_id: str) -> Optional[dict]:
    snap = app.get_state(_cfg(thread_id))
    return snap.interrupts[0].value if snap.interrupts else None


def get_values(app, thread_id: str) -> dict:
    return dict(app.get_state(_cfg(thread_id)).values)


def _dump(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_dump(o) for o in obj]
    return obj.model_dump(mode="json") if obj is not None else None


def output_files(values: dict) -> dict[str, str]:
    """File name -> text for everything a run produces. Shared by the CLI (saved) and the UI (downloads)."""

    def as_json(data: Any) -> str:
        return json.dumps(data, indent=2, ensure_ascii=False)

    files = {"questions.json": as_json({
        "request": _dump(values.get("request")), "resolved": _dump(values.get("resolved")),
        "clarifications": _dump(values.get("clarifications", [])), "error": values.get("error")})}
    brief = values.get("brief")
    if brief is not None:
        files["brief.json"] = as_json(brief.model_dump(mode="json"))
        files["evidence.json"] = as_json(_dump(values.get("stats_inputs")))
        files["brief.md"] = values.get("brief_markdown", "")
    return files


def save_outputs(values: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in output_files(values).items():
        path = out_dir / name
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths
