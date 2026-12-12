"""Offline stand-ins for the two outside worlds: the jobs API and the chat model.

FakeMarket replaces the single network function in scout.adzuna, so the real client,
tool and nodes all run. FakeLLM replaces scout.llm.structured / structured_many /
tool_model, so every prompt-to-schema call is scripted and deterministic.
"""

import re
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import httpx
from langchain_core.messages import AIMessage

from scout import config
from scout.llm import LLMError
from scout.schemas import (
    BatchExtraction, BriefNarrative, BroadenedPlan, ExtractedItem, RelevanceScreen, RequestAssessment,
    ResolvedRequest, SearchPlan, SkillGroup, SkillGroups,
)

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)

TITLES = ["Data Analyst", "Senior Data Analyst", "Business Analyst", "Data Analyst II"]  # 3 of 4 are the target role
DESCRIPTIONS = [
    "We need strong SQL and Python skills. Experience with Postgres and Tableau. Hybrid working.",
    "Advanced Excel, SQL and Power BI dashboards. PostgreSQL experience preferred.",
    "Stakeholder management and JIRA. MS Excel reporting for the finance team.",
    "Python, SQL, A/B testing and Tableau. Fully remote role.",
]
ANNUAL_PAY = {"in": (600_000, 1_400_000), "us": (70_000, 110_000), "gb": (35_000, 55_000)}


class FakeMarket:
    """A deterministic job market behind adzuna._get.

    Every query sees the same `total` postings, so title variants return duplicates
    and paging is the only way to reach more of them.
    """

    def __init__(self, total: int = 120, fail: Optional[Callable[[int], Optional[str]]] = None):
        self.total = total
        self.fail = fail  # call number (1-based) -> None | "timeout" | "rate_limit" | "auth"
        self.calls: list[dict] = []

    def row(self, i: int, country: str, where: str) -> dict:
        low, high = ANNUAL_PAY.get(country, (40_000, 80_000))
        row = {
            "id": str(1000 + i),
            "title": f"<strong>{TITLES[i % 4]}</strong>",
            "description": DESCRIPTIONS[i % 4],
            "created": (NOW - timedelta(days=i % 28)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "redirect_url": f"https://www.adzuna.test/ad/{1000 + i}",
            "company": {"display_name": f"Employer {i // 3}"},  # 3 postings each, always different titles
            # The same advert whatever area the query covers, so a wider search finds no "new" postings here.
            "location": {"display_name": "Metro City", "area": [country.upper(), "Metro City"]},
            "category": {"label": "IT Jobs", "tag": "it-jobs"},
        }
        if i % 5 == 0:  # stated by the employer
            row.update(salary_min=low + 1000 * (i % 7), salary_max=high + 1000 * (i % 7), salary_is_predicted="0")
        elif i % 5 == 1:  # the API's own estimate: must never count as disclosed pay
            row.update(salary_min=low, salary_max=low, salary_is_predicted="1")
        return row

    def get(self, url: str, params: dict) -> httpx.Response:
        request = httpx.Request("GET", url)
        self.calls.append({"url": url, **{k: v for k, v in params.items() if k not in ("app_id", "app_key")}})
        failure = self.fail(len(self.calls)) if self.fail else None
        if failure == "timeout":
            raise httpx.TimeoutException("timed out", request=request)
        if failure == "rate_limit":
            return httpx.Response(429, json={"exception": "rate limit"}, request=request)
        if failure == "auth":
            return httpx.Response(401, json={"exception": "bad key"}, request=request)
        country, page = re.search(r"/jobs/(\w+)/search/(\d+)", url).groups()
        recent_only = int(params.get("max_days_old", 30)) <= 7
        total = self.total // 4 if recent_only else self.total
        first = (int(page) - 1) * config.RESULTS_PER_PAGE
        rows = [self.row(i, country, params.get("where", ""))
                for i in range(first, min(first + config.RESULTS_PER_PAGE, total))]
        return httpx.Response(200, json={"count": total, "mean": 0, "results": rows}, request=request)


def clear(role: str = "Data Analyst", location: str = "Bangalore", country: str = "in", **extra) -> RequestAssessment:
    return RequestAssessment(
        reasoning="Specific role and city.", is_clear=True,
        resolved=ResolvedRequest(role=role, location=location, country=country, **extra))


def unclear(role: str = "Engineer", location: str = "Texas", country: str = "us") -> RequestAssessment:
    return RequestAssessment(
        reasoning="The role is a family and the location is a whole state.", is_clear=False,
        ambiguities=["which engineering discipline", "which city in Texas"],
        questions=[
            {"id": "discipline", "question": "Which kind of engineer?", "why": "Each discipline is a different market.",
             "options": ["Software", "Civil", "Mechanical"]},
            {"id": "city", "question": "Which city in Texas?", "why": "Pay and demand differ by metro.",
             "options": ["Austin", "Houston", "Dallas"]},
        ],
        resolved=ResolvedRequest(role=role, location=location, country=country))


def _text(messages: list) -> str:
    """The last message's text: where each prompt builder puts the per-call data."""
    last = messages[-1]
    content = last[1] if isinstance(last, tuple) else getattr(last, "content", last)
    return content if isinstance(content, str) else str(content)


class FakeLLM:
    """Scripted answers per schema. Attributes are the knobs tests turn."""

    def __init__(self):
        self.assessments: list[RequestAssessment] = [clear()]  # one per assess_request call; the last repeats
        self.plan = SearchPlan(title_variants=["Data Analyst", "Reporting Analyst"], where="Bangalore", country="in")
        self.tool_turns: list[list[dict]] = [[{"what": "Data Analyst", "where": "Bangalore", "page": 2, "title_only": True},
                                              {"what": "Data Analyst", "where": "Bangalore", "page": 3, "title_only": True}]]
        self.relevant_if: Callable[[str], bool] = lambda title: "data analyst" in title.lower()
        self.fail: set[str] = set()  # schema names that always raise LLMError
        self.fail_batches: set[int] = set()  # extract_batch indexes that raise LLMError
        self.narrative: Optional[BriefNarrative] = None  # override the default wording
        self.calls: list[str] = []  # schema name per structured call
        self.model_turns = 0

    # --- scout.llm.structured -------------------------------------------------
    def structured(self, schema, messages, *, check=None, label=""):
        name = schema.__name__
        self.calls.append(name)
        if name in self.fail:
            raise LLMError(label or name, ["scripted failure"])
        out = getattr(self, f"_{name}")(messages, check, label)
        problem = check(out) if check else None
        if problem:  # a real model would get the feedback and retry; the script cannot, so the ladder is exhausted
            raise LLMError(label or name, [problem], last_output=out)
        return out

    def structured_many(self, schema, prompts, *, label=""):
        results = []
        for messages in prompts:
            try:
                results.append(self.structured(schema, messages, label=label))
            except LLMError as e:
                results.append(e)
        return results

    def _RequestAssessment(self, messages, check, label):
        n = self.calls.count("RequestAssessment") - 1
        return self.assessments[min(n, len(self.assessments) - 1)].model_copy(deep=True)

    def _SearchPlan(self, messages, check, label):
        return self.plan.model_copy(deep=True)

    def _BroadenedPlan(self, messages, check, label):
        wider = self.plan.model_copy(update={"max_days_old": 90, "distance_km": 100})
        return BroadenedPlan(plan=wider, what_changed="Widened to 90 days and 100 km.", widens_location=True)

    def _RelevanceScreen(self, messages, check, label):
        rows = re.findall(r"^\s*(\d+)\.\s*(.+?)\s*\|", _text(messages), flags=re.M)
        relevant = [int(n) for n, title in rows if self.relevant_if(title)]
        return RelevanceScreen(relevant=relevant, irrelevant=[int(n) for n, _ in rows if int(n) not in relevant])

    def _BatchExtraction(self, messages, check, label):
        index = int(re.search(r"\[(\d+)\]", label).group(1)) if "[" in label else -1
        if index in self.fail_batches:
            raise LLMError(label, ["scripted failure"])
        # The same candidate skills for every posting, one of them invented: verification must sort them out.
        skills = ["SQL", "Python", "Postgres", "PostgreSQL", "Tableau", "Excel", "Kubernetes"]
        for k in range(config.BATCH_SIZE, 0, -1):  # the node's own check tells us how many postings the batch has
            out = BatchExtraction(items=[ExtractedItem(i=i, seniority="mid", skills=skills) for i in range(1, k + 1)])
            if check is None or check(out) is None:
                return out
        return BatchExtraction(items=[])

    def _SkillGroups(self, messages, check, label):
        return SkillGroups(groups=[SkillGroup(canonical="PostgreSQL", variants=["Postgres", "PostgreSQL"])])

    def _BriefNarrative(self, messages, check, label):
        return self.narrative or BriefNarrative(
            summary="Demand for this role is steady and employers are specific about tools.", insights=[],
            suggested_job_title="Data Analyst", title_rationale="It is the most common advertised title.",
            outlook_reason="Several employers are hiring for the same profile.")

    # --- scout.llm.tool_model -------------------------------------------------
    def tool_model(self, tools):
        return self

    def invoke(self, messages):
        turn = self.tool_turns[self.model_turns] if self.model_turns < len(self.tool_turns) else []
        self.model_turns += 1
        calls = [{"name": "search_jobs", "args": args, "id": f"call_{self.model_turns}_{i}", "type": "tool_call"}
                 for i, args in enumerate(turn)]
        return AIMessage(content="" if calls else "Done: no further searches needed.", tool_calls=calls)
