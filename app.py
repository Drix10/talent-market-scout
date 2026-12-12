"""Talent Market Scout: web UI. All run logic lives in scout.runner; this file only calls it and renders."""

import streamlit as st

from scout import runner
from scout.graph import build_app, mermaid
from scout.memory import load_preferences
from scout.schemas import HiringRequest

st.set_page_config(page_title="Talent Market Scout", layout="wide")
BADGE = {"High": ":green-badge[High]", "Medium": ":orange-badge[Medium]", "Low": ":gray-badge[Low]"}


@st.cache_resource
def get_app():
    return build_app(durable=True)  # SQLite: a paused run survives a restart


def pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def num(x):
    return "n/a" if x is None else f"{x:,.0f}"


# --- running the graph -------------------------------------------------------
def drive(app, **kwargs):
    """Stream one leg of the run (start or resume), keep every event in session state, then redraw."""
    s = st.session_state
    s.pending = s.error = None
    with st.status("Running the agent...", expanded=True) as status:
        for ev in runner.run(app, thread_id=s.tid, user_id=s.user, auto_approve_plan=not s.review, **kwargs):
            if ev["type"] == "log":
                line = f"{ev['node']}: {ev['line']}"
                s.log.append(line)
                st.write(line)
            elif ev["type"] == "interrupt":
                s.pending = ev["payload"]
            elif ev["type"] == "done":
                s.result = ev["values"]
            else:
                s.error = ev["message"]
        status.update(label="Failed" if s.error else "Paused: waiting for you" if s.pending else "Done",
                      state="error" if s.error else "complete", expanded=False)
    st.rerun()


def attach(app, tid):
    """Pick up a thread by id: its pending pause if it has one, else its finished result."""
    s = st.session_state
    s.tid, s.log, s.result, s.error = tid, [], None, None
    s.pending = runner.pending_interrupt(app, tid)
    if not s.pending:
        s.result = runner.get_values(app, tid) or None
        s.error = None if s.result else f"No saved run found for thread {tid}."


# --- sidebar and request form --------------------------------------------------
def render_sidebar(app):
    s = st.session_state
    with st.sidebar:
        st.header("Session")
        s.user = st.text_input("Your name", value=s.get("user", "default"), help="Remembered preferences are kept per name.")
        prefs = load_preferences(app.store, s.user)
        if prefs:
            st.caption("Saved preferences for this name")
            st.json(prefs)
        s.review = st.toggle("Review the search plan before searching", value=s.get("review", True))
        st.caption(f"Thread id: `{s.tid or 'none yet'}`")
        tid = st.text_input("Resume a paused run", placeholder="thread id")
        if st.button("Resume", disabled=not tid.strip()):
            attach(app, tid.strip())
            st.rerun()
        with st.expander("Graph"):
            st.code(st.cache_data(mermaid)(), language="text")


def render_request_form(app, problems):
    with st.form("request"):
        role = st.text_input("Role", placeholder="e.g. Data Analyst")
        location = st.text_input("Location", placeholder="e.g. Bangalore")
        details = st.text_input("Details (optional)", placeholder="seniority, remote or on-site, currency")
        go = st.form_submit_button("Run", type="primary", disabled=bool(problems))
    if go:
        if not role.strip() or not location.strip():
            st.warning("Enter both a role and a location.")
            return
        s = st.session_state
        s.tid, s.log, s.result, s.error = runner.new_thread_id(), [], None, None
        drive(app, request=HiringRequest(role=role.strip(), location=location.strip(), details=details.strip()))


# --- the two pauses ------------------------------------------------------------
def render_clarify(app, p):
    st.subheader("The agent needs a little more detail")
    st.write("Why it is asking: " + ("; ".join(p.get("ambiguities", [])) or "the request is too broad to search."))
    with st.form("clarify"):
        answers = {}
        for q in p["questions"]:
            choice = st.radio(q["question"], q.get("options", []), index=None, help=q.get("why"), key=f"r_{q['id']}")
            other = st.text_input("Other (overrides the choice above)", key=f"o_{q['id']}")
            answers[q["id"]] = other.strip() or choice or ""
        go = st.form_submit_button("Submit answers", type="primary")
    if go:
        drive(app, resume=answers)


def render_plan(app, p):
    plan = p["plan"]
    st.subheader("Review the search plan")
    if plan.get("rationale"):
        st.info(plan["rationale"])
    with st.form("plan"):
        titles = st.text_area("Job titles to search (one per line)", "\n".join(plan["title_variants"]))
        where = st.text_input("Location", plan["where"])
        km = st.number_input("Radius (km)", 0, 100, plan["distance_km"])  # 0 when the whole country is searched
        days = st.number_input("Days back", 1, 90, plan["max_days_old"])
        target = st.number_input("Target postings", 20, 300, plan["target_postings"])
        approve = st.form_submit_button("Approve as is", type="primary")
        edit = st.form_submit_button("Search with my edits")
    if approve or edit:
        new = {"title_variants": [t.strip() for t in titles.splitlines() if t.strip()], "where": where.strip(),
               "distance_km": int(km), "max_days_old": int(days), "target_postings": int(target)}
        changed = {k: v for k, v in new.items() if v != plan[k]}
        drive(app, resume={"action": "edit", "plan": changed} if edit and changed else {"action": "approve"})


# --- result tabs -----------------------------------------------------------------
def render_brief(v, brief):
    o = brief.hiring_outlook
    st.metric("Hiring outlook", o.label)
    st.markdown(f"Confidence: {BADGE[o.confidence]}  \n{o.reason}")
    st.markdown(v.get("brief_markdown", ""))


def render_evidence(v, brief):
    by_key = {p.key: p for p in (v["stats_inputs"].postings if v.get("stats_inputs") else [])}
    for i in brief.insights:
        with st.expander(i.finding):
            st.markdown(f"{BADGE[i.confidence]} {i.confidence_reason}")
            st.write(f"{i.postings_count} postings behind this")
            rows = [{"Title": p.title, "Employer": p.company, "Location": p.location, "Link": p.url}
                    for p in (by_key.get(k) for k in i.keys) if p]
            if rows:
                st.dataframe(rows, hide_index=True, column_config={"Link": st.column_config.LinkColumn("Link")})


def render_numbers(brief):
    d, pay = brief.stats.demand, brief.stats.pay
    st.subheader("Demand")
    cols = st.columns(6)
    for col, (label, val) in zip(cols, [("Live in market", d.market_total), ("Last 7 days", d.market_last_7_days),
                                        ("Sampled", d.fetched), ("Unique", d.unique), ("Relevant", d.relevant),
                                        ("Analysed", d.analysed)]):
        col.metric(label, num(val))
    st.subheader("Pay")
    if pay.median is None:
        st.write("Not enough postings state pay to give a figure.")
    else:
        st.metric(f"Median ({pay.currency} per {pay.period})", num(pay.median))
        st.write(f"Middle 50%: {num(pay.p25)} to {num(pay.p75)}")
    st.write(f"{pct(pay.disclosure_share)} of postings state pay ({pay.disclosed}). Excluded: "
             f"{pay.excluded_predicted} were the site's own estimates, {pay.excluded_implausible} had implausible amounts.")
    st.subheader("Top skills")
    if brief.stats.skills:
        st.caption(f"{brief.stats.skill_postings} of {d.analysed} postings name a skill in the text Adzuna provides; "
                   "counts below are postings.")
        top = brief.stats.skills[:15]
        st.bar_chart([{"Skill": s.name, "Postings": s.count} for s in top], x="Skill", y="Postings", horizontal=True,
                     sort="-Postings")  # most requested first, not alphabetical
        merged = [{"Skill": s.name, "Merged spellings": ", ".join(s.variants)} for s in top if len(s.variants) > 1]
        if merged:
            st.caption("Spelling variants merged into one skill")
            st.dataframe(merged, hide_index=True)
    else:
        st.write("No skills were extracted.")
    st.subheader("Top employers")
    st.dataframe([{"Employer": e.name, "Postings": e.count, "Share": pct(e.share)} for e in d.top_employers], hide_index=True)


def render_how(v, brief):
    st.subheader("Step log")
    st.code("\n".join(st.session_state.log) or "(no log: this run was loaded from a saved thread)", language="text")
    st.subheader("Questions asked")
    st.dataframe([{"Round": q.round, "Question": q.question, "Answer": q.answer} for q in v.get("clarifications", [])],
                 hide_index=True)
    st.subheader("Searches made")
    st.dataframe([{"Query": r.what, "Place": r.where, "Page": r.page, "Returned": r.returned, "New": r.new,
                   "Total available": r.total_available, "Cached": r.cached,
                   "Status": "ok" if r.ok else f"error: {r.error_kind}",
                   "Made by": "agent" if r.purpose == "agent" else "baseline code"} for r in v.get("fetch_log", [])],
                 hide_index=True)
    notes = brief.run_notes
    for title, items in [("Broadened searches", notes.broadened), ("Assumptions", notes.assumptions),
                         ("Warnings", notes.warnings)]:
        st.subheader(title)
        st.write("\n".join(f"- {x}" for x in items) or "None.")


def render_downloads(v, brief):
    for name, text in runner.output_files(v).items():
        st.download_button(name, text, name, "text/markdown" if name.endswith(".md") else "application/json")


def render_result(v):
    if v.get("error"):
        st.error(v["error"])
    brief = v.get("brief")
    if brief is None:
        return st.info("No brief was produced.") if not v.get("error") else None
    tabs = st.tabs(["Brief", "Evidence", "Numbers", "How it ran", "Downloads"])
    for tab, fn, args in zip(tabs, [render_brief, render_evidence, render_numbers, render_how, render_downloads],
                             [(v, brief), (v, brief), (brief,), (v, brief), (v, brief)]):
        with tab:
            fn(*args)


# --- page --------------------------------------------------------------------------
def main():
    s = st.session_state
    for k, default in [("tid", None), ("log", []), ("pending", None), ("result", None), ("error", None)]:
        s.setdefault(k, default)
    app = get_app()
    render_sidebar(app)
    st.title("Talent Market Scout")
    st.caption("A hiring request in, a job-market brief out, built from real postings.")
    problems = runner.preflight()
    for p in problems:
        st.error(p)
    render_request_form(app, problems)
    if s.error:
        st.error(s.error)
    if s.log and not s.result:
        with st.expander("Step log", expanded=bool(s.pending)):
            st.code("\n".join(s.log), language="text")
    if s.pending:
        (render_clarify if s.pending["kind"] == "clarify" else render_plan)(app, s.pending)
    if s.result:
        render_result(s.result)
    st.divider()
    st.caption("Job data from [Adzuna](https://www.adzuna.com)")


main()
