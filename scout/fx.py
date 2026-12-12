"""Currency rates: live from frankfurter.dev, else a static table."""

from typing import Iterable

import httpx

from scout import config

URL = "https://api.frankfurter.dev/v1/latest"


def _get(url: str, params: dict) -> httpx.Response:
    """The only network call."""
    return httpx.get(url, params=params, timeout=5)


def _live(target: str, others: list[str]) -> tuple[dict[str, float], str]:
    resp = _get(URL, {"base": target, "symbols": ",".join(others)})
    resp.raise_for_status()
    body = resp.json()
    per_target = body["rates"]  # units of src per 1 target, so invert
    return {src: 1 / per_target[src] for src in others}, f"ECB rates via frankfurter.dev, {body['date']}"


def get_rates(target: str, sources: Iterable[str]) -> tuple[dict[str, float], str]:
    """rates[src] = units of `target` per 1 unit of `src` (rates[target] == 1.0), plus a source label."""
    others = sorted(set(sources) - {target})
    if not others:
        return {target: 1.0}, "no conversion"
    try:
        rates, label = _live(target, others)
    except Exception:  # any failure (network, status, shape) falls back to the static table
        table = config.STATIC_FX_PER_USD
        rates = {s: table[target] / table[s] for s in others if s in table and target in table}
        label = f"static table as of {config.STATIC_FX_AS_OF}"
    return {target: 1.0, **rates}, label
