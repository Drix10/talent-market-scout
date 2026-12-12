import pytest

from scout.analysis.confidence import confidence_for
from scout.analysis.outlook import decide_outlook
from scout.schemas import CountItem, DemandStats, MarketStats, PayStats, StatsInputs


@pytest.mark.parametrize("n, kw, expected", [
    (150, {}, "High"), (100, {}, "High"), (99, {}, "Medium"), (30, {}, "Medium"), (29, {}, "Low"), (0, {}, "Low"),
    (150, {"scope_widened": True}, "Medium"), (150, {"mixed": True}, "Medium"),
    (150, {"scope_widened": True, "mixed": True}, "Low"),
    (50, {"mixed": True}, "Low"), (10, {"scope_widened": True, "mixed": True}, "Low"),  # floor is Low
])
def test_confidence_levels(n, kw, expected):
    assert confidence_for(n, **kw)[0] == expected


def test_confidence_reason_text():
    _, reason = confidence_for(64, scope_widened=True)
    assert reason.startswith("64 postings would rate Medium (30 to 99") and "lowered one level" in reason and "widened" in reason
    _, reason = confidence_for(150, scope_widened=True, mixed=True)
    assert "two levels" in reason and "varies widely" in reason
    assert confidence_for(120)[1].startswith("Rests on 120 postings: 100 or more")
    assert confidence_for(5, scope_widened=True)[1].startswith("Rests on 5 postings")  # already Low: nothing to lower


def _stats(total=None, employers=0, fresh=None, relevant=100, seniority=()) -> MarketStats:
    demand = DemandStats(market_total=total, distinct_employers=employers, fresh_share=fresh, relevant=relevant)
    return MarketStats(demand=demand, pay=PayStats(currency="USD"),
                       seniority=[CountItem(name=n, count=c, share=0) for n, c in seniority])


def _inputs(widened=False) -> StatsInputs:
    return StatsInputs(as_of="2026-12-12T00:00:00+00:00", role="r", location="l", country="us", target_currency="USD", scope_widened=widened)


def test_hard_to_fill():
    o = decide_outlook(_stats(total=1500, employers=45), _inputs())
    assert (o.label, o.score) == ("Competitive", 4)  # size and breadth alone are not enough
    assert [s.points for s in o.signals] == [2, 2, 0, 0]  # zero-point signals are listed too
    o = decide_outlook(_stats(total=1500, employers=45, fresh=0.5), _inputs())
    assert (o.label, o.score) == ("Hard to fill", 5)  # large, broad and accelerating
    assert "market volume" in o.reason and "distinct employers" in o.reason


def test_competitive_and_favourable():
    assert decide_outlook(_stats(total=300, employers=20), _inputs()).label == "Competitive"  # 1 + 1
    o = decide_outlook(_stats(total=50, employers=5), _inputs())
    assert (o.label, o.score) == ("Favourable", 0) and "no signal scored" in o.reason
    assert decide_outlook(_stats(total=None), _inputs()).label == "Favourable"


def test_threshold_edges():
    assert decide_outlook(_stats(total=1000, employers=40), _inputs()).score == 4
    assert decide_outlook(_stats(total=999, employers=39), _inputs()).score == 2  # 200+ volume and 15+ employers


def test_fresh_share_point():
    assert decide_outlook(_stats(total=300, fresh=0.4), _inputs()).score == 2
    assert decide_outlook(_stats(total=300, fresh=0.39), _inputs()).score == 1


def test_senior_share_point_needs_ten_stated_levels():
    senior_heavy = [("senior", 8), ("lead", 4), ("mid", 8), ("unspecified", 50)]  # 12 of 20 stated = 60%
    assert decide_outlook(_stats(seniority=senior_heavy), _inputs()).score == 1
    too_few = [("senior", 8), ("mid", 1), ("unspecified", 50)]  # only 9 stated
    assert decide_outlook(_stats(seniority=too_few), _inputs()).score == 0
    junior_heavy = [("senior", 4), ("mid", 16)]
    assert decide_outlook(_stats(seniority=junior_heavy), _inputs()).score == 0


def test_thin_market_forces_hard_to_fill():
    o = decide_outlook(_stats(total=50, relevant=5), _inputs())
    assert o.label == "Hard to fill" and o.score == 0 and o.confidence == "Low"
    assert o.signals[-1].name == "Thin market"


def test_outlook_confidence_never_high():
    assert decide_outlook(_stats(total=2000, employers=50, fresh=0.2, relevant=500), _inputs()).confidence == "Medium"
    assert decide_outlook(_stats(total=2000, relevant=500), _inputs(widened=True)).confidence == "Low"
    assert decide_outlook(_stats(total=2000, relevant=29), _inputs()).confidence == "Low"


def test_missing_market_counts_lower_outlook_confidence_and_are_named():
    known = decide_outlook(_stats(total=300, employers=20, fresh=0.2), _inputs())
    assert known.confidence == "Medium" and "Not known" not in known.reason
    blind = decide_outlook(_stats(total=None, employers=20, fresh=None), _inputs())  # the main search failed
    assert blind.confidence == "Low" and "Not known, so scored 0: market volume, fresh postings." in blind.reason
