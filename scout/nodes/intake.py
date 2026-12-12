"""Nodes that read the request and decide whether it can be searched."""

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from scout import config, llm
from scout.memory import load_preferences
from scout.prompts.intake import assess_messages
from scout.schemas import ClarifyingQuestion, QA, RequestAssessment
from scout.state import ScoutContext, ScoutState, context_of, user_asked_to_stop

NO_ANSWER = "(no answer)"
# A handful of well-known markets to offer when the user's country has no data.
OFFERED_COUNTRIES = ("us", "gb", "in", "ca", "au", "de")


def intake(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    request = state["request"]
    request = request.model_copy(update={f: getattr(request, f).strip() for f in ("role", "location", "details")})
    prefs = load_preferences(runtime.store, context_of(runtime).user_id)
    line = f"Request received: {request.role or '(no role)'} in {request.location or '(no location)'}"
    if prefs:
        line += f"; saved preferences: {prefs}"
    return {"request": request, "preferences": prefs, "log": [line]}


def _unsupported_question() -> ClarifyingQuestion:
    names = [config.ADZUNA_COUNTRIES[c][0] for c in OFFERED_COUNTRIES if c in config.ADZUNA_COUNTRIES]
    return ClarifyingQuestion(
        id="supported_market",
        question="There is no job-posting data for that country. Which supported market should the search use instead?",
        why="The data source only covers some countries, so the search must run in one of them.",
        options=names + ["Stop"],
    )


def _generic_question() -> ClarifyingQuestion:
    return ClarifyingQuestion(
        id="role", question="Which specific job title or occupation should the search cover?",
        why="The role is missing or too broad to search for.", options=[])


def _apply_rules(a: RequestAssessment, rounds: int) -> RequestAssessment:
    """The model proposes; these rules decide. Order matters."""
    r = a.resolved
    r.country, r.role = r.country.strip().lower(), r.role.strip()
    r.currency = (r.currency or "").strip().upper() or None
    seen: set[str] = set()
    a.questions = [q for q in a.questions if not (q.id in seen or seen.add(q.id))][: config.MAX_QUESTIONS]
    supported = r.country in config.ADZUNA_COUNTRIES
    if not supported:
        a.is_clear, a.questions = False, [_unsupported_question()]
    elif not r.role:  # nothing to search for yet: keep the model's questions, or ask the basic one
        a.is_clear, a.questions = False, a.questions or [_generic_question()]
    elif not a.is_clear and not a.questions:
        a.is_clear = True
    if not a.is_clear and rounds >= config.MAX_CLARIFY_ROUNDS and r.role and supported:
        a.is_clear = True
        a.assumptions = a.assumptions + [
            f"The answers stayed ambiguous, so the search proceeds on the best guess: {r.role} in {r.location or r.country}."]
    return a


def assess_request(state: ScoutState) -> dict:
    rounds = state.get("clarify_rounds", 0)
    if user_asked_to_stop(state):  # keep the last (unclear) assessment; the graph routes to abort
        return {"log": ["The user chose to stop"]}
    a = llm.structured(RequestAssessment, assess_messages(state["request"], state.get("clarifications", [])),
                       label="assess_request")
    a = _apply_rules(a, rounds)
    verdict = "clear" if a.is_clear else f"not clear ({len(a.questions)} question(s))"
    out: dict = {"assessment": a, "log": [f"Request assessed as {verdict}: {a.resolved.role or '?'} in {a.resolved.location or a.resolved.country}"]}
    if a.is_clear:
        out["resolved"], out["assumptions"] = a.resolved, list(a.assumptions)
    return out


def _answers_for(answers, questions: list[ClarifyingQuestion]) -> list[str]:
    if isinstance(answers, dict):
        raw = [answers.get(q.id) for q in questions]
    elif isinstance(answers, (list, tuple)):
        raw = list(answers) + [None] * len(questions)
    elif isinstance(answers, str):
        raw = [answers] + [None] * len(questions)
    else:
        raw = [None] * len(questions)
    return [str(x).strip() if x is not None and str(x).strip() else NO_ANSWER for x in raw[: len(questions)]]


def clarify(state: ScoutState) -> dict:
    a = state["assessment"]
    n = state.get("clarify_rounds", 0) + 1
    answers = interrupt({"kind": "clarify", "round": n, "ambiguities": a.ambiguities,
                         "questions": [q.model_dump() for q in a.questions]})
    qa = [QA(round=n, question_id=q.id, question=q.question, answer=ans)
          for q, ans in zip(a.questions, _answers_for(answers, a.questions))]
    return {"clarifications": qa, "clarify_rounds": n, "log": [f"Clarification round {n}: {len(qa)} question(s) answered"]}


def abort(state: ScoutState) -> dict:
    a = state["assessment"]
    country = a.resolved.country
    if user_asked_to_stop(state):
        msg = "Stopped at your request. No search was run."
    elif country not in config.ADZUNA_COUNTRIES:
        msg = (f"There is no job-posting data for '{country}'. Try a location in one of: "
               + ", ".join(v[0] for v in config.ADZUNA_COUNTRIES.values()) + ".")
    else:
        msg = ("The role or location stayed too broad to search after the clarifying questions. "
               "Try again with one specific job title and a city.")
    return {"error": msg, "log": ["Stopped: the request could not be made searchable"]}
