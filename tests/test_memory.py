from langgraph.store.memory import InMemoryStore

from scout.memory import load_preferences, save_preferences


def test_none_store_is_empty():
    assert load_preferences(None, "u") == {}
    save_preferences(None, "u", {"currency": "INR"})  # no error


def test_save_merges_and_is_per_user():
    store = InMemoryStore()
    assert load_preferences(store, "u1") == {}
    save_preferences(store, "u1", {"currency": "INR"})
    save_preferences(store, "u1", {"units": "metric"})
    assert load_preferences(store, "u1") == {"currency": "INR", "units": "metric"}
    assert load_preferences(store, "u2") == {}
    save_preferences(store, "u1", {"currency": "USD"})
    assert load_preferences(store, "u1")["currency"] == "USD"
