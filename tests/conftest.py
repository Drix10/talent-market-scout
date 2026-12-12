"""Fixtures for the end-to-end graph tests: a fake job market and a scripted model.

Nothing here is autouse, so the unit tests of individual modules are unaffected.
"""

import httpx
import pytest

from scout import config, llm
from tests.fakes import FakeLLM, FakeMarket


def _no_network(*args, **kwargs):
    raise httpx.ConnectError("tests are offline")


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Dummy credentials, a throwaway data folder, no cache, and no way to reach the network."""
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "test-id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / ".scout")
    monkeypatch.setattr(config, "CACHE_TTL_HOURS", 0)
    monkeypatch.setattr(config, "ADZUNA_RETRIES", 3)  # tests must not depend on a developer's .env
    monkeypatch.setattr(config, "MAX_API_CALLS", 12)
    monkeypatch.setattr(httpx.Client, "send", _no_network)  # live FX lookups fall back to the static table


@pytest.fixture
def market(monkeypatch, offline):
    from scout import adzuna

    fake = FakeMarket()
    monkeypatch.setattr(adzuna, "_get", fake.get)
    monkeypatch.setattr(adzuna, "_sleep", lambda seconds: None)
    return fake


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "structured", fake.structured)
    monkeypatch.setattr(llm, "structured_many", fake.structured_many)
    monkeypatch.setattr(llm, "tool_model", fake.tool_model)
    return fake
