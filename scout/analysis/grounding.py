"""Find every number in a piece of text and check each one is allowed. Used for facts and for LLM wording."""

import re
from typing import Iterable

# digits with thousands separators (also Indian 12,50,000), optional decimals, optional magnitude suffix
_NUMBER = re.compile(r"(\d+(?:,\d+)*(?:\.\d+)?)(?:\s?(lakhs|lakh|lpa|million|crore|cr|k|m|l)(?![A-Za-z]))?", re.I)
_SCALE = {"k": 1e3, "m": 1e6, "million": 1e6, "l": 1e5, "lakh": 1e5, "lakhs": 1e5, "lpa": 1e5, "cr": 1e7, "crore": 1e7}


def _tokens(text: str) -> list[tuple[str, list[float]]]:
    """(numeral as written, accepted values). A suffix gives two values: the bare number and the scaled one."""
    out = []
    for m in _NUMBER.finditer(text):
        value = float(m.group(1).replace(",", ""))
        values = [value] if not m.group(2) else [value, value * _SCALE[m.group(2).lower()]]
        out.append((m.group(0), values))
    return out


def numbers_in(text: str) -> list[float]:
    return [v for _, values in _tokens(text) for v in values]


def _matches(x: float, a: float) -> bool:
    return abs(x - a) <= max(0.5, 0.01 * abs(a))


def ungrounded(text: str, allowed: Iterable[float], *, exempt_text: str = "") -> list[str]:
    ok = list(allowed) + numbers_in(exempt_text)
    return [numeral for numeral, values in _tokens(text) if not any(_matches(x, a) for x in values for a in ok)]
