"""The only place the agent talks to a chat model.

Nodes call `llm.structured(...)` and `llm.tool_model(...)` through the module (never
`from scout.llm import structured`) so tests can swap both with fakes.
"""

import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Callable, Optional, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ValidationError

from scout import config

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger("scout")

_now = time.monotonic  # tests replace the clock
_lock = threading.Lock()
_recent: dict[str, deque] = {}  # model name -> start times of its calls in the last minute


class LLMError(RuntimeError):
    """Every rung of the ladder failed. `last_output` holds the last parsed answer, if any,
    so a caller can still salvage the parts that were valid."""

    def __init__(self, label: str, errors: list[str], last_output: Optional[BaseModel] = None):
        super().__init__(f"{label}: " + " | ".join(errors))
        self.errors = errors
        self.last_output = last_output


@lru_cache
def get_model(name: str):
    return init_chat_model(name, timeout=config.LLM_TIMEOUT_S, max_retries=1)


def model_names() -> list[str]:
    names = [config.MODEL]
    if config.FALLBACK_MODEL and config.FALLBACK_MODEL != config.MODEL:
        names.append(config.FALLBACK_MODEL)
    return names


def pace(name: str) -> None:
    """Wait, if needed, so that `name` gets at most LLM_RPM calls in any rolling minute.

    A burst up to the limit goes straight through; only the call that would exceed it
    waits, and only until the oldest call is a minute old. Parallel batches share the limit.
    """
    if config.LLM_RPM <= 0:
        return
    while True:
        with _lock:
            calls = _recent.setdefault(name, deque())
            now = _now()
            while calls and now - calls[0] >= 60:
                calls.popleft()
            if len(calls) < config.LLM_RPM:
                calls.append(now)
                return
            wait = 60 - (now - calls[0])
        log.warning("Model rate limit (%d calls a minute) reached: waiting %.0f s", config.LLM_RPM, wait)
        time.sleep(wait + 0.05)


def _over_quota(e: Exception) -> bool:
    return "429" in str(e) or "ratelimit" in type(e).__name__.lower()


def structured(schema: type[T], messages: list, *, check: Optional[Callable[[T], Optional[str]]] = None,
               label: str = "") -> T:
    """Return a validated `schema` instance, or raise LLMError.

    Ladder: primary model -> primary again -> fallback model. A malformed or rejected
    answer is fed back to the model as a correction. A provider error (timeout, server
    error) is retried after a short wait without feedback; a model that refuses for
    quota is skipped for the rest of the call, because asking it again cannot help.

    `check` is an optional semantic validator: return None to accept the answer, or a
    message describing what is wrong with it.
    """
    names = model_names()
    ladder = [names[0], names[0]] + names[1:]
    errors: list[str] = []
    feedback: Optional[str] = None
    last_output: Optional[T] = None
    over_quota: set[str] = set()
    for attempt, name in enumerate(ladder):
        if name in over_quota:
            continue
        msgs = list(messages)
        if feedback:
            msgs.append(HumanMessage(f"Your previous answer was rejected: {feedback}\nReturn a corrected answer."))
        try:
            pace(name)
            out = get_model(name).with_structured_output(schema).invoke(msgs)
            if out is None:
                raise ValueError("the model returned no structured output")
            out = out if isinstance(out, schema) else schema.model_validate(out)
            last_output = out
            problem = check(out) if check else None
            if problem is None:
                return out
            feedback = problem
            errors.append(f"{name}: rejected: {problem[:200]}")
        except (ValidationError, OutputParserException, ValueError) as e:
            feedback = f"it did not match the required schema ({type(e).__name__}: {str(e)[:300]})"
            errors.append(f"{name}: {type(e).__name__}")
        except Exception as e:  # provider failure: nothing to correct, wait and move down the ladder
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
            if _over_quota(e):
                over_quota.add(name)
            else:
                time.sleep(min(2 ** attempt, 8))
    raise LLMError(label or schema.__name__, errors, last_output)


def structured_many(schema: type[T], prompts: list[list], *, label: str = "") -> list:
    """Run several structured calls in parallel. Each result is a `schema` instance or the LLMError it raised."""

    def one(messages: list):
        try:
            return structured(schema, messages, label=label)
        except LLMError as e:
            return e

    with ThreadPoolExecutor(max_workers=config.MAX_CONCURRENCY) as pool:
        return list(pool.map(one, prompts))


class ToolModel:
    """A model with tools bound. `invoke` tries the primary model, then the fallback."""

    def __init__(self, tools: list):
        self.tools = tools

    def invoke(self, messages: list):
        failure: Optional[Exception] = None
        for name in model_names():
            try:
                pace(name)
                return get_model(name).bind_tools(self.tools).invoke(messages)
            except Exception as e:  # provider failure: try the next model
                failure = e
        raise failure


def tool_model(tools: list) -> ToolModel:
    return ToolModel(tools)
