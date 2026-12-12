"""Every tunable in one place. Each threshold carries its justification."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# langchain-google-genai reads GOOGLE_API_KEY; accept the other common name too.
if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


# --- models -----------------------------------------------------------------
# Any init_chat_model string. No temperature is passed: current models ignore or
# reject it, and every number in the brief is computed in code anyway.
MODEL = os.getenv("SCOUT_MODEL", "google_genai:gemini-3.5-flash-lite")
# Fallbacks, tried in order (comma separated). Each must draw on a different quota from MODEL, or it cannot
# rescue a rate-limited call. Measured on a free Gemini key: gemini-2.5-flash is counted against
# gemini-3.5-flash-lite's quota; gemini-3.8-flash has its own (and is slower, which is acceptable for a
# fallback). The free tier also caps requests per model per day, hence a second fallback.
FALLBACK_MODEL = os.getenv("SCOUT_FALLBACK_MODEL", "google_genai:gemini-3.8-flash,google_genai:gemini-3.5-flash")
LLM_TIMEOUT_S = _int("SCOUT_LLM_TIMEOUT_S", 90)
MAX_CONCURRENCY = _int("SCOUT_MAX_CONCURRENCY", 4)  # parallel LLM calls
# Calls allowed per model in any rolling minute; 0 turns pacing off. Gemini's free tier allows 15,
# and a refused call costs a wait of up to a minute, so the agent paces itself just under the limit.
LLM_RPM = _int("SCOUT_LLM_RPM", 14)

# --- jobs data ---------------------------------------------------------------
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_TIMEOUT_S = 15
ADZUNA_RETRIES = _int("SCOUT_ADZUNA_RETRIES", 3)  # attempts per call on 429 / 5xx / timeout, with backoff; each attempt uses quota
RESULTS_PER_PAGE = 50  # Adzuna's page-size ceiling
CACHE_TTL_HOURS = _int("SCOUT_CACHE_TTL_HOURS", 12)  # the free tier allows ~250 calls a day; identical queries are reused
DATA_DIR = Path(os.getenv("SCOUT_DATA_DIR", ".scout"))

# country code -> (name, local currency). Adzuna has no data outside this list.
ADZUNA_COUNTRIES: dict[str, tuple[str, str]] = {
    "at": ("Austria", "EUR"), "au": ("Australia", "AUD"), "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"), "ca": ("Canada", "CAD"), "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"), "es": ("Spain", "EUR"), "fr": ("France", "EUR"),
    "gb": ("United Kingdom", "GBP"), "in": ("India", "INR"), "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"), "nl": ("Netherlands", "EUR"), "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"), "sg": ("Singapore", "SGD"), "us": ("United States", "USD"),
    "za": ("South Africa", "ZAR"),
}

# --- clarification -----------------------------------------------------------
MAX_QUESTIONS = 3
MAX_CLARIFY_ROUNDS = 2  # after two rounds of vague answers, proceed on the best guess and say so

# --- search ------------------------------------------------------------------
DEFAULT_TARGET_POSTINGS = 150  # enough for High confidence (>=100 relevant) after irrelevant titles are screened out
DEFAULT_MAX_DAYS_OLD = 30
DEFAULT_DISTANCE_KM = 25
MAX_TITLE_VARIANTS = 5
MAX_API_CALLS = _int("SCOUT_MAX_API_CALLS", 12)  # Adzuna calls per run (cache hits are free); a baseline costs 2 per attempt
MAX_AGENT_TURNS = 3  # model turns per fetch attempt; stops a tool-calling loop that never converges
MAX_BROADEN_ATTEMPTS = 2
MIN_LEAD_SKILL_POSTINGS = 3  # a skill is recommended only when at least this many postings name it
MIN_RELEVANT_POSTINGS = 30  # the "enough postings?" floor: below it every insight would be Low confidence

# --- analysis ----------------------------------------------------------------
BATCH_SIZE = 40  # postings per extraction call: ~6k tokens in; 150 postings is 4 calls, inside a 15-a-minute rate limit
MAX_POSTINGS_ANALYSED = 300  # most recent first; the brief says so when the cap bites
SCREEN_CHUNK = 200  # titles per relevance-screen call (titles are short: ~3k tokens)

# --- confidence --------------------------------------------------------------
# One rule for every insight, keyed on n = postings the figure is computed over.
# The 95% margin of error on a share is about +/-10 points at n=100 and +/-18 at n=30.
HIGH_CONFIDENCE_N = 100
MEDIUM_CONFIDENCE_N = 30
MIXED_PAY_SPREAD = 0.6  # interquartile range above 60% of the median counts as mixed evidence (-1 level)

# --- hiring outlook (demand-side pressure score; see analysis/outlook.py) -----
OUTLOOK_VOLUME_POINTS = ((1000, 2), (200, 1))  # live postings in the market -> points
OUTLOOK_EMPLOYER_POINTS = ((40, 2), (15, 1))  # distinct employers in the sample -> points
OUTLOOK_FRESH_SHARE = 0.4  # >=40% posted in the last 7 days -> +1 (employers are actively re-posting)
OUTLOOK_SENIOR_SHARE = 0.5  # >=50% senior or lead -> +1 (scarcer profile)
OUTLOOK_COMPETITIVE_AT = 2
OUTLOOK_HARD_AT = 5  # of 6: a large, broad market alone scores 4 and stays Competitive
OUTLOOK_THIN_MARKET_N = 10  # fewer relevant postings than this, even after broadening -> thin market

# --- pay normalisation -------------------------------------------------------
HOURS_PER_YEAR = 2080
DAYS_PER_YEAR = 260
WEEKS_PER_YEAR = 52
MONTHS_PER_YEAR = 12
# When Adzuna gives a bare number, its period is inferred from its size. Bands are
# (low, high) inclusive per period, checked year -> month -> day -> hour. A value in
# no band is excluded and counted in the run notes.
PAY_BANDS: dict[str, dict[str, tuple[float, float]]] = {
    "USD": {"year": (15_000, 1_000_000), "day": (201, 3_000), "hour": (7, 200)},
    "GBP": {"year": (12_000, 800_000), "day": (151, 2_500), "hour": (6, 150)},
    "EUR": {"year": (12_000, 800_000), "month": (1_000, 11_999), "day": (151, 999), "hour": (6, 150)},
    "CAD": {"year": (18_000, 1_000_000), "day": (201, 3_000), "hour": (10, 200)},
    "AUD": {"year": (20_000, 1_000_000), "day": (201, 3_000), "hour": (15, 200)},
    "NZD": {"year": (20_000, 1_000_000), "day": (201, 3_000), "hour": (15, 200)},
    "SGD": {"year": (20_000, 1_000_000), "month": (1_500, 19_999), "hour": (8, 200)},
    "CHF": {"year": (30_000, 1_000_000), "month": (2_500, 29_999), "hour": (15, 250)},
    "INR": {"year": (100_000, 50_000_000), "month": (8_000, 99_999)},
    "BRL": {"year": (20_000, 3_000_000), "month": (1_400, 19_999)},
    "MXN": {"year": (70_000, 6_000_000), "month": (6_000, 69_999)},
    "PLN": {"year": (40_000, 2_000_000), "month": (3_500, 39_999), "hour": (20, 500)},
    "ZAR": {"year": (60_000, 6_000_000), "month": (4_000, 59_999)},
}
# Used only when the live FX call fails. Units of currency per 1 USD, as of 2026-12-01.
STATIC_FX_PER_USD: dict[str, float] = {
    "USD": 1.0, "GBP": 0.78, "EUR": 0.92, "CAD": 1.38, "AUD": 1.52, "NZD": 1.68,
    "SGD": 1.33, "CHF": 0.88, "INR": 85.0, "BRL": 5.6, "MXN": 18.5, "PLN": 3.9, "ZAR": 18.0,
}
STATIC_FX_AS_OF = "2026-12-01"
