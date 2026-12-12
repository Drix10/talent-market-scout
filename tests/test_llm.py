"""The retry and fallback ladder in scout.llm.structured, with a scripted model."""

import pytest
from pydantic import BaseModel

from scout import config, llm


class Answer(BaseModel):
    value: int


class ScriptedModel:
    """Returns the next scripted item per call; an Exception item is raised instead."""

    def __init__(self, name: str, script: list, seen: list):
        self.name, self.script, self.seen = name, script, seen

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.seen.append((self.name, [getattr(m, "content", m) for m in messages]))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def models(monkeypatch):
    """scripts[name] is what that model returns, call by call; seen records every call."""
    monkeypatch.setattr(config, "MODEL", "primary")
    monkeypatch.setattr(config, "FALLBACK_MODEL", "fallback")
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    scripts: dict[str, list] = {"primary": [], "fallback": []}
    seen: list = []
    monkeypatch.setattr(llm, "get_model", lambda name: ScriptedModel(name, scripts[name], seen))
    return scripts, seen


def test_valid_first_answer_is_returned(models):
    scripts, seen = models
    scripts["primary"] = [Answer(value=1)]
    assert llm.structured(Answer, ["q"]).value == 1 and len(seen) == 1


def test_dict_output_is_validated_into_the_schema(models):
    scripts, _ = models
    scripts["primary"] = [{"value": 7}]
    assert llm.structured(Answer, ["q"]) == Answer(value=7)


def test_malformed_answer_is_retried_with_the_error_as_feedback(models):
    scripts, seen = models
    scripts["primary"] = [{"value": "not a number"}, Answer(value=2)]
    assert llm.structured(Answer, ["q"]).value == 2
    assert "rejected" in seen[1][1][-1] and "schema" in seen[1][1][-1]


def test_rejected_answer_gets_the_checkers_message(models):
    scripts, seen = models
    scripts["primary"] = [Answer(value=1), Answer(value=5)]
    out = llm.structured(Answer, ["q"], check=lambda a: None if a.value > 3 else "value must be above 3")
    assert out.value == 5 and "value must be above 3" in seen[1][1][-1]


def test_falls_back_to_the_second_model(models):
    scripts, seen = models
    scripts["primary"] = [None, None]  # no structured output, twice
    scripts["fallback"] = [Answer(value=9)]
    assert llm.structured(Answer, ["q"]).value == 9
    assert [name for name, _ in seen] == ["primary", "primary", "fallback"]


def test_provider_error_is_not_fed_back_as_a_correction(models):
    scripts, seen = models
    scripts["primary"] = [RuntimeError("503 unavailable"), Answer(value=3)]  # a 429 skips to the fallback instead
    assert llm.structured(Answer, ["q"]).value == 3
    assert seen[1][1] == ["q"]  # same prompt again: there was nothing for the model to correct


def test_exhausted_ladder_raises_with_the_last_parsed_answer(models):
    scripts, _ = models
    scripts["primary"] = [Answer(value=1), Answer(value=2)]
    scripts["fallback"] = [Answer(value=3)]
    with pytest.raises(llm.LLMError) as failure:
        llm.structured(Answer, ["q"], check=lambda a: "never good enough", label="demo")
    assert failure.value.last_output == Answer(value=3) and len(failure.value.errors) == 3


def test_structured_many_returns_errors_in_place(models):
    scripts, _ = models
    monkeypatch_target = {"good": Answer(value=1)}

    def fake(schema, messages, **kwargs):
        if messages == ["bad"]:
            raise llm.LLMError("x", ["boom"])
        return monkeypatch_target["good"]

    original = llm.structured
    llm.structured = fake
    try:
        results = llm.structured_many(Answer, [["ok"], ["bad"], ["ok"]])
    finally:
        llm.structured = original
    assert results[0] == Answer(value=1) and isinstance(results[1], llm.LLMError) and results[2] == Answer(value=1)


# --- pacing: stay under the provider's requests-per-minute limit ----------------
@pytest.fixture
def clock(monkeypatch):
    """A fake clock: sleeping advances it instead of waiting."""
    now = {"t": 1000.0, "slept": []}
    monkeypatch.setattr(llm, "_now", lambda: now["t"])

    def sleep(seconds):
        now["slept"].append(seconds)
        now["t"] += seconds

    monkeypatch.setattr(llm.time, "sleep", sleep)
    monkeypatch.setattr(llm, "_recent", {})
    return now


def test_pace_lets_a_burst_through_then_waits_for_the_window(monkeypatch, clock):
    monkeypatch.setattr(config, "LLM_RPM", 3)
    for _ in range(3):
        llm.pace("m")
    assert clock["slept"] == []  # three calls inside the limit: no waiting
    llm.pace("m")  # the fourth must wait until the first is a minute old
    assert len(clock["slept"]) == 1 and 60 <= clock["slept"][0] < 61


def test_pace_counts_each_model_separately_and_can_be_switched_off(monkeypatch, clock):
    monkeypatch.setattr(config, "LLM_RPM", 1)
    llm.pace("a")
    llm.pace("b")  # a different model has its own quota
    assert clock["slept"] == []
    monkeypatch.setattr(config, "LLM_RPM", 0)
    llm.pace("a")
    llm.pace("a")
    assert clock["slept"] == []


class ToolScripted:
    """A model whose bound form fails or answers by name."""

    def __init__(self, name, fail):
        self.name, self.fail = name, fail

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if self.fail:
            raise RuntimeError(f"{self.name} is down")
        return f"answer from {self.name}"


def test_tool_model_falls_back_to_the_second_model(monkeypatch):
    monkeypatch.setattr(config, "MODEL", "primary")
    monkeypatch.setattr(config, "FALLBACK_MODEL", "fallback")
    monkeypatch.setattr(llm, "get_model", lambda name: ToolScripted(name, fail=name == "primary"))
    assert llm.tool_model([]).invoke(["hi"]) == "answer from fallback"


def test_tool_model_raises_when_every_model_fails(monkeypatch):
    monkeypatch.setattr(config, "MODEL", "primary")
    monkeypatch.setattr(config, "FALLBACK_MODEL", "fallback")
    monkeypatch.setattr(llm, "get_model", lambda name: ToolScripted(name, fail=True))
    with pytest.raises(RuntimeError):
        llm.tool_model([]).invoke(["hi"])


class Refuses:
    """A model that always answers 429, and counts how often it was asked."""

    def __init__(self):
        self.asked = 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.asked += 1
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")


class Answers:
    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        return Answer(value=7)


def test_model_over_quota_is_asked_once_then_the_fallback_answers(monkeypatch):
    primary = Refuses()
    monkeypatch.setattr(config, "MODEL", "primary")
    monkeypatch.setattr(config, "FALLBACK_MODEL", "fallback")
    monkeypatch.setattr(config, "LLM_RPM", 0)
    monkeypatch.setattr(llm, "get_model", lambda name: primary if name == "primary" else Answers())
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("no wait is needed before moving to another model"))
    assert llm.structured(Answer, ["hi"]) == Answer(value=7)
    assert primary.asked == 1


def test_fallback_setting_may_list_several_models(monkeypatch):
    monkeypatch.setattr(config, "MODEL", "primary")
    monkeypatch.setattr(config, "FALLBACK_MODEL", "second, third ,primary,")
    assert llm.model_names() == ["primary", "second", "third"]


def test_second_fallback_answers_when_the_first_is_over_quota_too(monkeypatch):
    refusing = {"primary": Refuses(), "second": Refuses()}  # e.g. both have used up their daily allowance
    monkeypatch.setattr(config, "MODEL", "primary")
    monkeypatch.setattr(config, "FALLBACK_MODEL", "second,third")
    monkeypatch.setattr(config, "LLM_RPM", 0)
    monkeypatch.setattr(llm, "get_model", lambda name: refusing.get(name) or Answers())
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("no wait is needed before moving to another model"))
    assert llm.structured(Answer, ["hi"]) == Answer(value=7)
    assert (refusing["primary"].asked, refusing["second"].asked) == (1, 1)
