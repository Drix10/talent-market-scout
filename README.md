<h1 align="center">Talent Market Scout</h1>

<p align="center">
  <strong>A hiring request in, a job-market brief out, built from live postings.</strong><br />
  A human-in-the-loop LangGraph agent that asks when the request is vague, lets you approve its search plan,<br />
  and computes every number in code, so any brief can be recomputed from the postings saved beside it.
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" />
  <img alt="Pydantic" src="https://img.shields.io/badge/Pydantic-Structured%20Output-E92063?style=for-the-badge&logo=pydantic&logoColor=white" />
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <a href="https://github.com/Drix10/talent-market-scout/actions/workflows/ci.yml"><img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/Drix10/talent-market-scout/ci.yml?branch=main&style=for-the-badge&label=Tests" /></a>
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

<table>
<tr>
<td align="center" width="25%"><h3>Every figure</h3>computed in code<br><sub>and recomputed by <code>scout verify</code></sub></td>
<td align="center" width="25%"><h3>34 of 34</h3>ask-or-proceed decisions<br><sub><a href="#evals">10 held out</a> from prompt tuning</sub></td>
<td align="center" width="25%"><h3>44 of 44</h3>title relevance calls<br><sub><a href="#evals">labelled eval</a> on the live model</sub></td>
<td align="center" width="25%"><h3>288</h3>offline tests<br><sub>no keys, no network</sub></td>
</tr>
</table>

<p align="center">
  <strong><a href="#see-it-first">See it first</a> · <a href="#the-idea">The idea</a> · <a href="#try-it">Try it</a> · <a href="#how-it-works">How it works</a> · <a href="#human-in-the-loop">Human in the loop</a> · <a href="#why-the-numbers-can-be-trusted">Trust</a> · <a href="#evals">Evals</a> · <a href="#known-limitations">Limitations</a></strong>
</p>

---

Ask "what does the market look like for a Data Analyst in Bangalore?" and most LLM answers sound right and
cannot be checked. Talent Market Scout answers from real postings fetched through the
[Adzuna](https://www.adzuna.com) jobs API: how many jobs are open, what they pay, which skills employers
ask for, and how hard the role will be to fill. Each insight carries a confidence tag and the number of
postings behind it.

## See it first

<p align="center">
  <a href="docs/demo/talent-market-scout-demo.mp4"><img src="docs/demo/talent-market-scout-demo.gif" alt="A vague request, Engineer in Texas: the agent pauses with two questions, shows a search plan that is edited, runs the search and extraction, and opens the brief with its evidence, numbers and run log" width="840" /></a>
</p>

<p align="center"><sub>
  A vague request ("Engineer, Texas"): two questions, an edited search plan, then the brief with its evidence. The preview is silent and sped up.
</sub></p>

<details>
<summary><strong>Watch the full demo with narration and captions (2:47)</strong></summary>

https://github.com/user-attachments/assets/61f2234c-a6fa-4b92-b7c8-881f903c389b

If the player does not load, refresh the page, or open the file itself:
[`docs/demo/talent-market-scout-demo.mp4`](docs/demo/talent-market-scout-demo.mp4).

</details>

<details>
<summary><strong>Watch the code walkthrough: graph, code and design decisions (2:53)</strong></summary>

https://github.com/user-attachments/assets/405c05f2-a0da-4833-91cf-a2edfe1eb4fd

If the player does not load, refresh the page, or open the file itself:
[`docs/demo/talent-market-scout-walkthrough.mp4`](docs/demo/talent-market-scout-walkthrough.mp4).

</details>

Searches in the recording replay responses cached from the live Adzuna API, and the wait for the model is
sped up. It is a separate run of the same request as the saved sample below, so a few counts differ: which
titles count as the role is a model judgement, and it can change between runs.

Two runs are saved in [`samples/`](samples). Each folder holds `brief.md`, `brief.json`, `questions.json`
(what was asked and answered) and `evidence.json` (the postings and extractions behind every number).

| Run | Request | What happened |
|---|---|---|
| [`clear_data_analyst_bangalore`](samples/clear_data_analyst_bangalore/brief.md) | Data Analyst, Bangalore | No questions asked. Adzuna counts 64 title matches in 30 days. Of 63 unique postings fetched, the screen kept 35 as real Data Analyst roles and dropped Data Management, Data Governance and Data Science analysts. Only 4 state pay, so no salary band is given, and SQL is the one skill named often enough to recommend. |
| [`ambiguous_engineer_texas`](samples/ambiguous_engineer_texas/brief.md) | Engineer, Texas | Paused with two questions (which kind of engineer, which city); answered Software Engineer and Austin, TX. 445 live postings, 121 analysed in four parallel batches, median stated pay $169,050 from 23 postings (shown rounded as $169,000), and 98 Adzuna salary estimates excluded. |

Both are replays: their searches were answered from Adzuna responses cached on 12 December 2026, which is
why their run notes show no new API calls. Check either one yourself:

```
python -m scout verify samples/ambiguous_engineer_texas
```

## The idea

**The model handles language. Code handles every number and every threshold.**

| The model does | Code does |
|---|---|
| Decide whether the request is clear, and what to ask | Enforce limits on questions, rounds, searches and retries |
| Plan the search and choose the tool calls | Dedupe postings, hold a call budget, guarantee a baseline search |
| Judge whether a posting's title is the target occupation | Check every extracted skill and pay quote is literally in the posting |
| Copy skills and pay text out of postings, word for word | Normalise pay, compute every count, median, quartile and share |
| Group spelling variants (Postgres = PostgreSQL) | Accept a merge only when the spellings are nearly identical |
| Word the brief | Reject wording whose numbers differ from the computed facts |

The design notes, with the failure modes written down honestly, are in
[`docs/design-notes.md`](docs/design-notes.md).

## Try it

Python 3.11 or newer (developed on 3.13).

```bash
git clone https://github.com/Drix10/talent-market-scout.git
cd talent-market-scout
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then fill in the three keys
```

`.env` needs an Adzuna `app_id` and `app_key` (from https://developer.adzuna.com; a new account starts
with 25 trial calls, see [Known limitations](#known-limitations)) and a Gemini key (`GOOGLE_API_KEY`).
Any `init_chat_model` string works for `SCOUT_MODEL`; Gemini is the tested default.

```bash
# command line: pauses are answered in the terminal
python -m scout run "Data Analyst" "Bangalore"
python -m scout run "Engineer" "Texas" --details "pay in USD"
python -m scout run "Registered Nurse" "Houston" --yes      # skip the plan-approval pause
python -m scout resume <thread_id>                           # continue a paused run, even after a restart

# web UI: both pauses, live step log, evidence behind every insight
streamlit run app.py

# checks
python -m pytest                      # 288 offline tests, no keys needed
python -m evals.run_evals             # two prompt evals against the real model
python -m scout verify runs/<thread_id>
```

Each run writes `brief.json`, `brief.md`, `questions.json` and `evidence.json`.

## How it works

```mermaid
flowchart TD
    start([Hiring request]) --> intake
    intake --> assess{assess_request<br/>is the request clear?}
    assess -- no --> clarify[[clarify: PAUSE 1<br/>ask 1 to 3 questions]]
    clarify -- answers added to state --> assess
    assess -- nothing searchable --> abort --> stop([Stop with an explanation])
    assess -- yes --> plan[plan_search]
    plan --> approve[[approve_plan: PAUSE 2<br/>approve or edit the plan]]
    approve --> baseline[baseline_fetch<br/>code: primary title + market counts]
    baseline --> agent[fetch_agent<br/>model with the jobs tool bound]
    agent -- tool calls --> tools[run_tools<br/>dedupe into state] --> agent
    agent -- no more calls --> screen{screen_relevance<br/>enough relevant postings?}
    screen -- too few, retries left --> broaden[broaden_search<br/>at most twice] --> baseline
    screen -- enough, or retries used up --> extract[extract_batch x N<br/>parallel, one Send per batch]
    extract --> canon[canonicalise_skills] --> stats[compute_stats<br/>code only] --> brief[write_brief] --> final[finalize]
    final --> done([Brief: JSON + Markdown])
```

`python -m scout graph` prints the diagram straight from the compiled graph. All routing lives in three
small functions in [`scout/graph.py`](scout/graph.py); nodes never choose their own successor.

| Node | What it does | Uses the model? |
|---|---|---|
| `intake` | Trims the request, loads remembered preferences from the Store | no |
| `assess_request` | Decides clear or not, drafts questions, resolves role / location / country | yes, then code rules |
| `clarify` | **Pause 1**: `interrupt()` with the questions; resumes with the answers | no |
| `abort` | Ends the run with an explanation when nothing is searchable or the user says stop | no |
| `plan_search` | Title variants, location, radius, date window, target | yes, then clamped in code |
| `approve_plan` | **Pause 2**: `interrupt()` with the plan; approve or edit | no |
| `baseline_fetch` | Searches the primary title, and reads the market's own counts (whole window, last 7 days) | no |
| `fetch_agent` | Model with `search_jobs` bound decides further pages and title variants | yes |
| `run_tools` | Runs the tool calls, dedupes postings into state, answers every call | no |
| `screen_relevance` | Is each title the target occupation? | yes, keyword fallback |
| `broaden_search` | Widens dates, radius, titles, then location; never narrows | yes, fixed ladder as fallback |
| `extract_batch` | Skills, seniority, work mode and pay quotes per posting, then literal verification | yes |
| `canonicalise_skills` | Merges spelling variants | yes, built-in table as fallback |
| `compute_stats` | Statistics, facts with confidence tags, hiring outlook | no |
| `write_brief` | Words the facts; numbers checked; assembles the `MarketBrief` | yes, facts' own text as fallback |
| `finalize` | Renders Markdown, remembers the currency preference | no |

### Structured output

Every model answer is a Pydantic model returned through `with_structured_output` (one place:
`structured()` in [`scout/llm.py`](scout/llm.py)). A malformed or rejected answer is sent back to the
model with the reason, then tried on each fallback model, then replaced by a code fallback.

| Call | Schema | Extra check in code |
|---|---|---|
| Is the request clear? | `RequestAssessment` | question and round limits, supported country |
| Search plan | `SearchPlan` | every field clamped to limits |
| Wider search | `BroadenedPlan` | may only widen, never narrow |
| Title relevance | `RelevanceScreen` | a title the model skips or lists both ways is matched by keyword |
| Per-posting extraction | `BatchExtraction` | one item per posting; each string must be in the posting |
| Skill spelling variants | `SkillGroups` | only near-identical spellings that were extracted can be merged |
| Brief wording | `BriefNarrative` | numbers must match the computed facts exactly |

The brief itself is the Pydantic model `MarketBrief`. The model fills only its wording (`BriefNarrative`:
summary, one finding per fact, title suggestion, outlook reason); code assembles the rest from computed
values, which is what keeps the numbers traceable. The jobs API is a LangChain `@tool`
([`scout/tools.py`](scout/tools.py)) bound to the model with `bind_tools`.

### State

One typed dict ([`scout/state.py`](scout/state.py)), filled top to bottom as the run proceeds.

| Field | Set by | Meaning |
|---|---|---|
| `request` | caller, `intake` | What the user typed. Never modified afterwards |
| `preferences` | `intake` | Remembered across runs from the Store, e.g. `{"currency": "USD"}` |
| `assessment` | `assess_request` | Latest verdict: clear or not, ambiguities, questions, best reading |
| `clarifications` | `clarify` (appends) | Every question asked and answer given |
| `clarify_rounds` | `clarify` | Pauses used; capped at 2 |
| `resolved` | `assess_request` | The role, location, country, seniority the search runs on |
| `error` | `abort` | Set only when nothing is searchable |
| `plan` | `plan_search`, `approve_plan`, `broaden_search` | Current search plan |
| `messages` | `baseline_fetch`, `fetch_agent`, `run_tools` (append) | The fetch agent's tool-calling transcript only |
| `agent_turns`, `new_in_last_round` | fetch loop | Stop conditions for the tool-calling loop |
| `postings` | fetch nodes (merge by key) | Postings keyed by a dedupe key, so duplicates collapse |
| `fetch_log` | fetch nodes (append) | One record per API call: query, counts, errors, who made it |
| `relevance` | `screen_relevance` (merge) | Posting key to "is the target occupation" |
| `broaden_attempts`, `scope_widened` | `broaden_search` | Retries used; whether the search now covers more than was asked |
| `extractions`, `failed_batches` | `extract_batch` (append, parallel) | Verified per-posting extractions; batches that failed |
| `skill_aliases` | `canonicalise_skills` | Verbatim spelling to canonical skill name |
| `stats_inputs`, `stats`, `facts`, `outlook` | `compute_stats` | The evidence, the numbers, the findings, the outlook |
| `brief`, `brief_markdown` | `write_brief`, `finalize` | The output |
| `assumptions`, `warnings`, `log` | any node (append) | The audit trail shown in the run notes and the UI |

Lists written by parallel nodes use `operator.add`; dicts use a merge reducer, which also makes dedupe
idempotent. Per-run settings that are not state (`user_id`, `auto_approve_plan`) travel as LangGraph
runtime context.

## Human in the loop

- **Pause 1, clarify.** `assess_request` makes the model call and stores the questions; `clarify` does
  nothing but `interrupt()`. A node re-runs from its first line on resume, so splitting them means the
  questions are never regenerated. Answers are appended to state and the request is re-assessed, so a
  vague answer can trigger one more round. After two rounds the agent proceeds on its best guess and
  records that as an assumption. Answering "Stop" ends the run.
- **Pause 2, approve the plan.** The user approves, or edits titles, location, radius, window or target.
  Edits pass through the same clamps as the model's plan.
- **Resume.** `Command(resume=...)` on the same `thread_id`. The CLI and UI use a SQLite checkpointer,
  so a run paused on a question survives closing the terminal; tests use `MemorySaver`.
- **Memory.** A LangGraph Store keeps each user's currency preference. A currency stated in one run is
  used in the next, and the run notes record it.

## Why the numbers can be trusted

- **Market size comes from the API's own count** for the primary title (whole window, and last 7 days),
  not from the size of our sample. The sample is for pay, skills and employers.
- **Predicted salaries are excluded.** Adzuna fills in its own estimate when an employer states no pay
  (`salary_is_predicted`). Those never count as disclosed pay: 98 were dropped in the Austin sample.
- **Verbatim, then verified.** The model must copy each skill and pay quote exactly; code keeps only what
  it finds in the posting as whole words. An invented skill cannot reach the statistics.
- **Pay is normalised in code.** A bare API number gets its period from its size (per-currency bands in
  `config.py`); text quotes carry their own period. Everything is annualised, converted if a currency was
  requested, and reported hourly when most postings quote hourly.
- **Skills count once per posting**, after spelling variants are merged. The model proposes the merges;
  code accepts one only when the two spellings are nearly the same string, so two different products
  cannot be merged. Shares are of the postings that name any skill, and the brief states how many do.
  A finding or recommendation names a skill only when at least three postings name it; the skills table
  lists every skill with its count.
- **The wording is checked.** Every numeral in the model's prose must appear in the computed fact it
  describes, and every number in the fact must survive the rewording. A sentence that fails either way
  is replaced by the fact's own code-written sentence.

### Confidence tags

One rule for every insight, keyed on `n`, the number of postings the figure rests on:

| Tag | Rule | Why |
|---|---|---|
| High | n >= 100 | The 95% margin of error on a share is about +/-10 points |
| Medium | 30 <= n < 100 | About +/-18 points: share with a caveat |
| Low | n < 30 | Directional only |

Minus one level when the search had to be widened beyond the requested location, and minus one for pay
when the middle 50% spans more than 60% of the median. Every tag carries its reason in the brief.

### Hiring outlook

A demand-side pressure score, 0 to 6, from four signals. Postings show demand, not candidate supply, so
the outlook's own confidence is never High, and it drops to Low when a market count is missing.

| Signal | Points |
|---|---|
| Live postings in the market | 200+ gives 1, 1,000+ gives 2 |
| Distinct employers in the sample | 15+ gives 1, 40+ gives 2 |
| Share posted in the last 7 days | 40%+ gives 1 |
| Share that are senior or lead | 50%+ gives 1 |

0 to 1 is Favourable, 2 to 4 Competitive, 5 to 6 Hard to fill. Fewer than 10 relevant postings after both
broadened searches is treated as a thin market: Hard to fill, Low confidence. These thresholds are
uncalibrated defaults; see [Known limitations](#known-limitations).

## When things go wrong

| Situation | What happens | Test |
|---|---|---|
| More than 200 postings | Batches of 40 fan out with `Send`, results merge through reducers | `test_large_market_is_analysed_in_parallel_batches` |
| Very few postings | Broadens at most twice, then continues and says so; Low confidence throughout | `test_thin_market_broadens_twice_then_continues` |
| Vague request | Pauses with 1 to 3 questions | `test_ambiguous_request_pauses_and_resumes` |
| Vague answers | Re-asks once, then proceeds on a recorded best guess | `test_vague_answers_stop_after_the_round_limit` |
| Country with no data | Asks for a supported market; stops cleanly if none is given | `test_country_without_data_asks_then_stops_cleanly` |
| Hourly vs annual vs missing pay | Period inferred or read, annualised, implausible values excluded and counted | `tests/test_salary.py` |
| API timeouts and rate limits | Three attempts with backoff, stale cache if any, then continue with what was fetched | `test_rate_limit_mid_run_keeps_what_was_fetched` |
| API down entirely | A brief with no figures, the failures listed, no crash | `test_api_down_still_returns_an_honest_brief` |
| Malformed model output | Retry with the error as feedback, then a fallback model, then a code fallback | `tests/test_llm.py`, `test_failed_extraction_batch_is_reported_not_fatal` |
| Model invents a number | Sentence replaced by the computed statement | `test_invented_number_in_prose_is_replaced_by_the_computed_fact` |
| Model never calls the tool | The code-made baseline search still supplies data | `test_model_that_never_calls_the_tool_still_gets_data` |
| Model rate limit | Calls are paced under the per-minute limit; a model that still refuses for quota is skipped and the fallback answers | `test_pace_lets_a_burst_through_then_waits_for_the_window`, `test_model_over_quota_is_asked_once_then_the_fallback_answers` |

## Evals

`python -m evals.run_evals` measures the two model judgements that route the graph, on labelled cases
([`evals/`](evals)). Latest results are in [`evals/RESULTS.md`](evals/RESULTS.md).

| Eval | Result | Notes |
|---|---|---|
| Clarify decision (pause or go straight through) | 34 / 34 | 10 / 10 on cases held out from prompt tuning |
| Relevance screen (is this title the target occupation) | 44 / 44 | Stricter on real data than the labels: it also drops Data Management and Data Governance analysts for "Data Analyst" |

The first run of the clarify eval found two real problems. The prompt asked for a sub-speciality of
titles that were already specific (Accountant, Truck Driver, Product Manager): 3 wrong of the 17 cases
that returned an answer. The other 7 cases failed on the provider's rate limit, and the fallback model did
not rescue them because it shared the primary's quota. `llm.py` now paces its calls, and the fallback is a
model with its own quota. The role rule was rewritten, and ten fresh cases were added afterwards as a
held-out check.

## Project layout

```
scout/
  config.py        every threshold and limit, each with its reason
  schemas.py       all Pydantic models: model-facing schemas, working records, the brief
  state.py         the graph state and its reducers
  graph.py         nodes, edges, the three routing functions, persistence
  llm.py           model access: pacing, retry with feedback, fallback model
  adzuna.py        jobs API client: retries, cache, typed errors
  tools.py         the @tool the model calls
  nodes/           intake.py, gather.py, analyse.py, brief.py
  prompts/         one file of prompt text per stage
  analysis/        salary, skills, stats, confidence, outlook, facts, grounding (pure functions)
  render.py        brief to Markdown
  verify.py        recompute a saved run
  runner.py        start / resume / save, shared by the CLI and the UI
  cli.py           python -m scout
app.py             Streamlit UI
tests/             unit tests per module, plus end-to-end graph tests on a fake market and a scripted model
evals/             labelled cases and the eval runner
samples/           two saved runs with their evidence
docs/              design notes and the demo video
```

## Deploying the UI

On Streamlit Community Cloud: point a new app at `app.py` and add `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` and
`GOOGLE_API_KEY` as secrets. Checkpoints and memory live in SQLite files on the instance's disk, so they
last as long as the instance does.

## Known limitations

- **Adzuna returns the first 500 characters of each advert.** In the two sample runs only 7 of 35 and
  31 of 121 postings named any skill there, so skill findings rest on few postings and are tagged Low or
  Medium. Pay stated late in an advert is missed.
- **Adzuna is not always available.** While building this, 4 of 15 distinct searches came back HTTP 503
  at first; the two I repeated later succeeded. The client retries with backoff, and a search that still
  fails is listed in the run notes with its status.
- **Trial keys are small.** A new Adzuna account gets 25 calls until a plan is chosen, and a run uses 4
  to 12. `SCOUT_MAX_API_CALLS`, `SCOUT_ADZUNA_RETRIES=1` and a long `SCOUT_CACHE_TTL_HOURS` stretch a
  trial key; a repeat of the same request is served from the disk cache.
- **The hiring outlook sees demand only.** There is no candidate-supply data, and the point thresholds
  are judgement calls that have not been calibrated against real time-to-fill.
- **The market count is a title match.** It includes neighbouring titles that share the words and misses
  synonyms that do not.
- **The sample is not a census.** Pay, skills and employers describe the postings fetched (relevance
  order, up to 300), not every posting in the market.
- **Thin and very large markets are tested offline only**, on a simulated market, because of the trial
  key above.
- **Pay period inference can be wrong** where bands overlap, for example a high monthly figure and a low
  annual one in rupees.
- **Relevance is judged from the title alone.**
- **The number check compares numbers, not meaning.** It catches a number that is added or dropped; it
  does not catch a real number attached to the wrong noun.
- **Dedupe is title + employer + location.** Two genuine openings with identical details merge; a repost
  with an edited title does not.
- **Free-tier model limits.** A typical run makes about 11 model calls, inside Gemini's free limit of 15
  a minute. A run that broadens twice or analyses 300 postings makes up to about 22, so it waits once,
  for up to a minute, and logs a line when it does. Pacing is per process: two runs started together can
  still be refused, and then the slower fallback model answers. The free tier also caps requests per model
  per day; a model that has used its allowance is skipped, and `SCOUT_FALLBACK_MODEL` can list several
  fallbacks for that case. When every listed model is exhausted the run stops with the provider's error.
- **Only Gemini has been run end to end.** Other providers go through the same `init_chat_model` call but
  are untested.
- **The UI has no login**, and SQLite persistence suits one process.

## Data and licence

Job data from [Adzuna](https://www.adzuna.com). Their terms allow personal and research use with
attribution; commercial use needs a licence from them. The code is released under the
[MIT licence](LICENSE).
