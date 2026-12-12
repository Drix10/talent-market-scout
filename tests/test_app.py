"""Drives app.py with Streamlit's AppTest, offline (fake job market and scripted model)."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from pathlib import Path

from tests.fakes import clear, unclear

APP = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture
def ui(market, fake_llm, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")  # preflight only checks that it is set
    st.cache_resource.clear()  # the compiled graph would otherwise leak between tests
    yield fake_llm
    st.cache_resource.clear()


def start(review: bool) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    at.sidebar.toggle[0].set_value(review)
    form = [w for w in at.main.text_input if w.label in ("Role", "Location")]
    form[0].set_value("Data Analyst")
    form[1].set_value("Bangalore")
    next(b for b in at.button if b.label == "Run").click()
    return at.run()


def test_clear_request_runs_to_a_brief(ui):
    at = start(review=False)
    assert not at.exception and not at.error
    assert any("Hiring outlook" in m.label for m in at.metric)
    assert "Data Analyst" in " ".join(m.value for m in at.markdown)


def test_ambiguous_request_asks_then_runs(ui):
    ui.assessments = [unclear(), clear("Civil Engineer", "Austin", "us")]
    at = start(review=False)
    assert [r.label for r in at.radio] == ["Which kind of engineer?", "Which city in Texas?"]
    at.radio[0].set_value("Civil")
    at.text_input(key="o_city").set_value("Austin")
    next(b for b in at.button if b.label == "Submit answers").click()
    at.run()
    assert not at.exception and not at.error
    assert any("Hiring outlook" in m.label for m in at.metric)


def test_plan_review_then_approve(ui):
    at = start(review=True)
    assert at.text_area[0].value == "Data Analyst\nReporting Analyst"
    assert not at.metric
    next(b for b in at.button if b.label == "Approve as is").click()
    at.run()
    assert not at.exception and not at.error
    assert any("Hiring outlook" in m.label for m in at.metric)


def test_plan_edits_reach_the_search(ui):
    at = start(review=True)
    next(w for w in at.number_input if w.label == "Days back").set_value(14)
    next(b for b in at.button if b.label == "Search with my edits").click()
    at.run()
    assert not at.exception and not at.error
    assert at.session_state.result["plan"].max_days_old == 14


def test_paused_run_is_picked_up_again_by_thread_id(ui):
    paused = start(review=True)
    tid = paused.session_state.tid
    at = AppTest.from_file(str(APP), default_timeout=60).run()  # a fresh browser session
    at.sidebar.text_input[1].set_value(tid).run()  # the button enables once an id is typed
    next(b for b in at.sidebar.button if b.label == "Resume").click()
    at.run()
    assert not at.exception and not at.error
    assert at.session_state.pending["kind"] == "approve_plan"
    next(b for b in at.button if b.label == "Approve as is").click()
    at.run()
    assert any("Hiring outlook" in m.label for m in at.metric)


def test_downloads_offer_every_output_file(ui):
    at = start(review=False)
    assert sorted(b.label for b in at.get("download_button")) == ["brief.json", "brief.md", "evidence.json", "questions.json"]
