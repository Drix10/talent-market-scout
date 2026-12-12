# Talent Market Scout: design notes

## Architecture

One LangGraph `StateGraph`, 16 nodes, three routing functions. The rule behind every choice: **the model
handles language, code handles every number and threshold.** The model judges clarity, plans the search,
calls the jobs tool, screens titles, copies skills and pay text out of postings, and words the brief. Code
dedupes, checks each extracted string is literally in its posting, normalises pay, computes every
statistic, assigns confidence tags and the outlook, and rejects wording whose numbers differ from the
computed facts. A saved run can be recomputed with `python -m scout verify`.

The state is one typed dict filled in run order: request, clarification, plan, postings, extractions,
statistics, brief, plus an audit trail any node appends to. Parallel writers use reducers.

Three choices worth explaining:

- **A code-made baseline search before the model's tool calls.** It reads the API's own counts for the
  whole window and the last seven days, so market size comes from the market, not our sample, and a model
  that never calls the tool still yields data.
- **Relevance is screened before the "enough postings?" decision.** Keyword search returns neighbouring
  roles; counting them would let a thin market pass as a full one.
- **Extraction is map-reduce.** Batches fan out with `Send` and merge through reducers; a failed batch is
  reported and the rest carry on.

## Human in the loop

Two pauses. `assess_request` makes the model call and stores up to three questions; `clarify` only calls
`interrupt()`. A node restarts from its first line on resume, so keeping the model call out of the pausing
node means the questions cannot change between asking and answering. Answers are appended to state and the
request is assessed again: a vague answer gets one more round, then the agent proceeds on a best guess
recorded in the run notes. The second pause shows the search plan to approve or edit. Both resume with
`Command(resume=...)`; a SQLite checkpointer lets a paused run survive a restart, and a LangGraph Store
remembers each user's currency.

## Failure modes

- **Skills rest on thin evidence.** Adzuna returns the first 500 characters of each advert. In my sample
  runs under a third of postings named any skill there, so shares are of those postings only.
- **The hiring outlook is the weakest output.** It scores demand-side signals against thresholds I chose
  by judgement, and cannot see candidate supply.
- **Pay rests on few postings**, because most adverts state none and Adzuna's estimates are excluded.
- **The number check is shallow.** It proves the numbers match the fact, not that each is attached to
  the right noun.
- **Adzuna itself fails.** 4 of 15 distinct searches returned HTTP 503 at first. The agent retries, then
  carries on and lists the failure.
- **Real data broke things the fake market hid.** The first live run counted Business Analysts as Data
  Analysts and merged two different products as one skill. Both are fixed; only real postings showed them.
- **Thin and very large markets are tested only offline.** The Adzuna trial key allowed 25 calls.

## What's next

1. Calibrate the outlook against real time-to-fill and apply-rate data.
2. Measure skills on full advert text: ask the API to count postings per candidate skill, or use a
   licensed full-text source, and score extraction against a hand-labelled set.
3. Check each number against its noun, not only its presence.
4. Save each run's statistics to report trends over time.
