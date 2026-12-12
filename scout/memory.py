"""Preferences remembered across runs, kept in the LangGraph Store."""

from typing import Optional


def _namespace(user_id: str) -> tuple[str, str]:
    return ("preferences", user_id)


def load_preferences(store: Optional[object], user_id: str) -> dict[str, str]:
    if store is None:
        return {}
    item = store.get(_namespace(user_id), "defaults")
    return dict(item.value) if item else {}


def save_preferences(store: Optional[object], user_id: str, prefs: dict[str, str]) -> None:
    if store is None:
        return
    store.put(_namespace(user_id), "defaults", {**load_preferences(store, user_id), **prefs})
