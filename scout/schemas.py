"""Every data shape in the agent, as Pydantic models.

Three groups:
  1. LLM-facing schemas  - what a model is asked to return (kept flat: no dict fields, no unions).
  2. Working records     - postings, fetch records, per-posting extractions.
  3. The brief           - statistics computed in code, and the final MarketBrief.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Seniority = Literal["intern", "junior", "mid", "senior", "lead", "unspecified"]
WorkMode = Literal["remote", "hybrid", "onsite", "unspecified"]
PayPeriod = Literal["hour", "day", "week", "month", "year"]


# =============================================================================
# 1. Request and clarification
# =============================================================================
class HiringRequest(BaseModel):
    """What the user typed. Never modified after intake."""

    role: str
    location: str
    details: str = ""  # free text: seniority, remote or on-site, currency, anything else


class ResolvedRequest(BaseModel):
    """The agent's reading of the request: what it will actually search for."""

    role: str = Field(description="The specific occupation to search for, e.g. 'Civil Engineer'. Never a bare family such as 'Engineer'.")
    location: str = Field(description="City or region as a jobs site would spell it. Empty string means the whole country.")
    country: str = Field(description="Lower-case ISO 3166-1 alpha-2 code of the country the location is in, e.g. 'us', 'in', 'gb'. Give the true country even if it may be unsupported.")
    seniority: Seniority = "unspecified"
    work_mode: WorkMode = "unspecified"
    currency: Optional[str] = Field(None, description="ISO 4217 code ONLY if the user explicitly asked for a currency; otherwise null.")


class ClarifyingQuestion(BaseModel):
    id: str = Field(description="Short snake_case id, e.g. 'engineering_discipline'.")
    question: str
    why: str = Field(description="One short sentence: which ambiguity this resolves and how the answer changes the search.")
    options: list[str] = Field(default_factory=list, description="2-5 likely answers. The user may also type their own.")


class RequestAssessment(BaseModel):
    """LLM output of assess_request: is the request specific enough to search?"""

    reasoning: str = Field(description="One or two sentences on whether the role and the location are each specific enough to search job postings.")
    is_clear: bool
    ambiguities: list[str] = Field(default_factory=list, description="Each thing that is ambiguous, in a few words. Empty when clear.")
    questions: list[ClarifyingQuestion] = Field(default_factory=list, description="1-3 questions when not clear; empty when clear.")
    resolved: ResolvedRequest = Field(description="Best current interpretation. Always filled, even when unclear (best guess).")
    assumptions: list[str] = Field(default_factory=list, description="Anything in 'resolved' that the user did not actually say.")


class QA(BaseModel):
    """One clarifying question and the user's answer."""

    round: int
    question_id: str
    question: str
    answer: str


# =============================================================================
# 2. Search plan and postings
# =============================================================================
class SearchPlan(BaseModel):
    """LLM output of plan_search. The user may edit it at the approval pause."""

    title_variants: list[str] = Field(description="1-5 job titles employers really use for this role, most common first.")
    where: str = Field(description="Location text for the jobs API. Empty string searches the whole country.")
    country: str = Field(description="Adzuna country code, lower case.")
    distance_km: int = Field(25, description="Search radius around 'where' in kilometres.")
    max_days_old: int = Field(30, description="Only postings created within this many days.")
    target_postings: int = Field(150, description="How many postings to aim for.")
    rationale: str = Field("", description="One or two sentences on why these titles and settings.")


class BroadenedPlan(BaseModel):
    """LLM output of broaden_search."""

    plan: SearchPlan
    what_changed: str = Field(description="One sentence a client could read: what was widened and why.")
    widens_location: bool = Field(description="True if the new plan searches a larger area than the user asked for.")


class Posting(BaseModel):
    """One job posting, normalised from the jobs API."""

    key: str  # dedupe key: same title + employer + location collapses to one posting
    id: str  # the jobs API's own id
    title: str
    company: str = ""
    location: str = ""
    area: list[str] = Field(default_factory=list)  # country > region > city, as the API gives it
    description: str = ""  # the API returns a snippet, not the full advert
    created: str = ""  # ISO 8601
    url: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False  # True = the API's own estimate, NOT stated by the employer
    contract_type: Optional[str] = None  # permanent | contract
    contract_time: Optional[str] = None  # full_time | part_time
    category: Optional[str] = None
    country: str = ""
    query: str = ""  # the search text that found it


class FetchRecord(BaseModel):
    """One call to the jobs API: the audit trail behind 'how the postings were gathered'."""

    what: str
    where: str = ""
    country: str = ""
    page: int = 1
    max_days_old: int = 30
    distance_km: int = 25
    title_only: bool = False
    ok: bool = True
    error_kind: Optional[str] = None  # auth | rate_limit | timeout | http | bad_response | unsupported_country | budget
    error: Optional[str] = None
    returned: int = 0  # postings in this response
    new: int = 0  # of those, not seen before (filled in by run_tools)
    total_available: Optional[int] = None  # the API's count of all matching postings
    cached: bool = False
    attempt: int = 0  # 0 = first search, 1 and 2 = broadened searches
    purpose: Literal["baseline", "baseline_7d", "agent"] = "agent"  # baseline calls are made by code, the rest by the model


class RelevanceScreen(BaseModel):
    """LLM output of screen_relevance. Numbers refer to the list given in the prompt."""

    relevant: list[int] = Field(description="Numbers of postings that ARE the target occupation.")
    irrelevant: list[int] = Field(description="Numbers of postings that are a different occupation.")


# =============================================================================
# 3. Per-posting extraction (LLM extracts text, code verifies it is really there)
# =============================================================================
class PayMention(BaseModel):
    quote: str = Field(description="The exact words from the posting that state the pay, copied character for character.")
    min_amount: float
    max_amount: Optional[float] = None
    currency: str = Field(description="ISO 4217 code.")
    period: PayPeriod


class ExtractedItem(BaseModel):
    i: int = Field(description="The posting's number in the prompt.")
    seniority: Seniority = "unspecified"
    work_mode: WorkMode = "unspecified"
    skills: list[str] = Field(default_factory=list, description="Up to 12 skills, tools or qualifications, each copied exactly as written in the posting.")
    pay: Optional[PayMention] = Field(None, description="Only if the posting text itself states pay; otherwise null.")


class BatchExtraction(BaseModel):
    """LLM output of extract_batch."""

    items: list[ExtractedItem]


class PostingExtraction(BaseModel):
    """What survives verification for one posting."""

    key: str  # Posting.key
    seniority: Seniority = "unspecified"
    work_mode: WorkMode = "unspecified"
    skills: list[str] = Field(default_factory=list)  # verbatim, each confirmed present in the posting text
    pay: Optional[PayMention] = None  # kept only if its quote is present in the posting text
    dropped: int = 0  # skills the model returned that were not in the text


class SkillGroup(BaseModel):
    canonical: str = Field(description="The standard industry name, e.g. 'PostgreSQL'.")
    variants: list[str] = Field(description="Every spelling from the input list that means this skill, including the canonical one if present.")


class SkillGroups(BaseModel):
    """LLM output of canonicalise_skills."""

    groups: list[SkillGroup]


# =============================================================================
# 4. Statistics (computed in code only)
# =============================================================================
class PayPoint(BaseModel):
    """One posting's pay, normalised. Amounts are per year in the target currency."""

    key: str
    low: float
    high: float
    mid: float
    source: Literal["api", "text"]  # structured field from the API, or a quote in the posting text
    original_low: float
    original_high: float
    original_currency: str
    original_period: PayPeriod
    period_inferred: bool = False  # True when the period was inferred from the size of the number
    quote: Optional[str] = None


class CountItem(BaseModel):
    name: str
    count: int
    share: float  # 0-1, of postings analysed
    keys: list[str] = Field(default_factory=list)  # postings behind the count


class SkillStat(CountItem):
    variants: list[str] = Field(default_factory=list)  # spellings merged into this skill


class DemandStats(BaseModel):
    window_days: int = 30  # the search window the market counts cover
    market_total: Optional[int] = None  # live postings the API counts for the primary title, whole market (not our sample)
    market_last_7_days: Optional[int] = None  # same count restricted to the last 7 days
    fresh_share: Optional[float] = None  # market_last_7_days / market_total
    fetched: int = 0  # rows returned across all calls
    unique: int = 0  # after dedupe
    relevant: int = 0  # judged to be the target occupation
    analysed: int = 0  # relevant postings with a successful extraction
    median_age_days: Optional[float] = None  # of the sampled postings
    distinct_employers: int = 0
    top_employers: list[CountItem] = Field(default_factory=list)


class PayStats(BaseModel):
    currency: str
    period: PayPeriod = "year"  # the period the figures below are expressed in
    disclosed: int = 0  # postings where the employer states pay
    disclosure_share: float = 0.0
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    low: Optional[float] = None
    high: Optional[float] = None
    from_api: int = 0
    from_text: int = 0
    period_inferred: int = 0
    excluded_implausible: int = 0
    excluded_predicted: int = 0  # API estimates, never counted as disclosed pay
    seniority_filter: Optional[Seniority] = None  # set when the figures cover only postings at the requested level
    points: list[PayPoint] = Field(default_factory=list)


class MarketStats(BaseModel):
    demand: DemandStats
    pay: PayStats
    skills: list[SkillStat] = Field(default_factory=list)  # most requested first; share is of skill_postings
    skill_postings: int = 0  # postings whose text names at least one skill
    titles: list[CountItem] = Field(default_factory=list)  # most common advertised titles
    seniority: list[CountItem] = Field(default_factory=list)
    work_mode: list[CountItem] = Field(default_factory=list)


class StatsInputs(BaseModel):
    """Everything compute_stats needs. Saved as evidence.json so any brief can be recomputed."""

    as_of: str  # ISO timestamp used for posting-age maths
    role: str
    location: str
    country: str
    target_currency: str
    fx_rates: dict[str, float] = Field(default_factory=dict)  # target-currency units per 1 unit of each source currency
    fx_source: str = ""
    requested_seniority: Seniority = "unspecified"
    window_days: int = 30
    market_total: Optional[int] = None
    market_last_7_days: Optional[int] = None
    fetched: int = 0
    unique: int = 0
    relevant: int = 0
    scope_widened: bool = False
    postings: list[Posting] = Field(default_factory=list)  # the relevant postings that were analysed
    extractions: list[PostingExtraction] = Field(default_factory=list)
    skill_aliases: dict[str, str] = Field(default_factory=dict)  # normalised verbatim skill -> canonical name


# =============================================================================
# 5. The brief
# =============================================================================
class Fact(BaseModel):
    """A finding computed in code. The LLM may reword `statement` but never change its numbers."""

    id: str  # e.g. 'demand.volume', 'pay.range', 'skills.top'
    statement: str  # a complete sentence; used as-is if the LLM's wording is rejected
    postings_count: int  # postings behind the finding
    base: int  # postings the finding is computed over
    confidence: Confidence
    confidence_reason: str
    keys: list[str] = Field(default_factory=list)
    numbers: list[float] = Field(default_factory=list)  # every number the wording is allowed to contain


class EvidenceRef(BaseModel):
    key: str
    title: str
    company: str = ""
    url: str = ""


class Insight(BaseModel):
    fact_id: str
    finding: str
    confidence: Confidence
    confidence_reason: str
    postings_count: int
    evidence: list[EvidenceRef] = Field(default_factory=list)  # a few example postings
    keys: list[str] = Field(default_factory=list)  # every posting behind the finding


class NarratedInsight(BaseModel):
    fact_id: str = Field(description="The id of the fact this sentence is about, copied exactly.")
    finding: str = Field(description="One or two sentences for a client. Use only numbers that appear in that fact.")


class BriefNarrative(BaseModel):
    """LLM output of write_brief: wording only. Every number is checked against the facts."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[NarratedInsight]
    suggested_job_title: str = Field(description="The job title to advertise, chosen from the most common titles given.")
    title_rationale: str = Field(description="One sentence on why that title.")
    outlook_reason: str = Field(description="One line explaining the hiring outlook, using the signals given.")


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: PayPeriod
    basis: str  # e.g. 'middle 50% of 41 postings that state pay'


class Recommendations(BaseModel):
    suggested_job_title: str
    title_rationale: str = ""
    salary_band: Optional[SalaryBand] = None  # None when too few postings state pay
    salary_note: str = ""
    lead_skills: list[str] = Field(default_factory=list)
    skills_note: str = ""  # what the lead skills rest on, or why none are given


class Signal(BaseModel):
    name: str
    value: str
    points: int
    note: str = ""


class HiringOutlook(BaseModel):
    label: Outlook
    reason: str
    confidence: Confidence
    score: int = 0
    signals: list[Signal] = Field(default_factory=list)


class RunNotes(BaseModel):
    questions: list[QA] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)  # each search made, human readable
    api_calls: int = 0
    cache_hits: int = 0
    postings_fetched: int = 0
    duplicates_removed: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    broadened: list[str] = Field(default_factory=list)  # one line per broadened search
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    data_source: str = "Adzuna"
    model: str = ""
    generated_at: str = ""
    thread_id: str = ""


class MarketBrief(BaseModel):
    schema_version: str = "1.0"
    request: HiringRequest
    resolved: ResolvedRequest
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: MarketStats
