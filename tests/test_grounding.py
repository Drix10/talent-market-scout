import pytest

from scout.analysis.grounding import numbers_in, ungrounded


@pytest.mark.parametrize("text, expected", [
    ("$85,000 a year", [85_000]),
    ("12,50,000 rupees", [1_250_000]),  # Indian grouping
    ("about 3,412 jobs", [3_412]),
    ("12.5 lakh", [12.5, 1_250_000]),
    ("12.5L", [12.5, 1_250_000]),
    ("30 LPA", [30, 3_000_000]),
    ("3 lakhs", [3, 300_000]),
    ("1.2 crore", [1.2, 12_000_000]),
    ("5 cr", [5, 50_000_000]),
    ("$85k", [85, 85_000]),
    ("85K", [85, 85_000]),
    ("2 million", [2, 2_000_000]),
    ("$1.5M", [1.5, 1_500_000]),
    ("42% of postings", [42]),
    ("between 30-99 postings", [30, 99]),
    ("ages 18–24", [18, 24]),
    ("3 months of 2 leads", [3, 2]),  # "m" and "l" inside words are not suffixes
    ("no digits here", []),
])
def test_numbers_in(text, expected):
    assert numbers_in(text) == expected


def test_ungrounded_returns_numerals_as_written():
    assert ungrounded("Median $85,000 and 42%", [85_000, 42]) == []
    assert ungrounded("Median $90,000 and 42%", [85_000, 42]) == ["90,000"]
    assert ungrounded("pay of 12.5 lakh", []) == ["12.5 lakh"]


def test_suffix_matches_either_bare_or_scaled_value():
    assert ungrounded("12.5 lakh", [1_250_000]) == []
    assert ungrounded("12.5 lakh", [12.5]) == []
    assert ungrounded("$85k", [85_000]) == []


def test_tolerance():
    assert ungrounded("$85,500", [85_000]) == []  # within 1%
    assert ungrounded("42%", [42.4]) == []  # within the 0.5 floor
    assert ungrounded("43%", [42]) == ["43"]
    assert ungrounded("$87,000", [85_000]) == ["87,000"]


def test_ranges_check_both_ends():
    assert ungrounded("30-99", [30, 99]) == []
    assert ungrounded("30-99", [30]) == ["99"]


def test_exempt_text_numbers_are_ignored():
    assert ungrounded("2 openings for level 2", [], exempt_text="Analyst level 2") == []
    assert ungrounded("7 openings", [], exempt_text="Analyst level 2") == ["7"]
