"""Turns computed statistics into client-readable facts. Every number in a statement is listed in Fact.numbers."""

from typing import Optional

from scout import config
from scout.analysis.confidence import confidence_for
from scout.analysis.grounding import numbers_in
from scout.analysis.stats import count_with_seniority
from scout.schemas import CountItem, Fact, MarketStats, PayPeriod, SalaryBand, StatsInputs

_SYMBOLS = {"USD": "$", "GBP": "£", "EUR": "€", "INR": "₹"}
_UNIT = {"hour": "an hour", "day": "a day", "week": "a week", "month": "a month", "year": "a year"}
MIN_BAND_POINTS = 5
MIN_RANGE_POINTS = 3


def _amount(amount: float, currency: str, period: PayPeriod) -> str:
    if period == "hour":
        number, suffix = f"{amount:,.2f}", ""
    else:
        rounded = float(f"{amount:.3g}")  # 3 significant figures: 85,123 is shown as 85,100
        if currency == "INR" and rounded >= 100_000:
            number, suffix = f"{rounded / 100_000:g}", " lakh"
        else:
            number, suffix = f"{rounded:,.0f}", ""
    symbol = _SYMBOLS.get(currency)
    return f"{symbol}{number}{suffix}" if symbol else f"{currency} {number}{suffix}"


def format_money(amount: float, currency: str, period: PayPeriod) -> str:
    return f"{_amount(amount, currency, period)} {_UNIT[period]}"


def format_share(share: float) -> str:
    return f"{share * 100:.0f}%"


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _posting(n: int) -> str:
    return f"{n} posting" + ("" if n == 1 else "s")


def found(n: int) -> str:
    """How a short supply of relevant postings is worded, wherever it is mentioned."""
    if n == 0:
        return "no relevant postings were found"
    return f"only {n} relevant posting{' was' if n == 1 else 's were'} found"


def _keys(items: list[CountItem]) -> list[str]:
    return list(dict.fromkeys(k for i in items for k in i.keys))


def _place(inputs: StatsInputs) -> str:
    if inputs.location:
        return inputs.location
    name = config.ADZUNA_COUNTRIES.get(inputs.country, (inputs.country,))[0]
    return f"the {name}" if name.startswith("United") or name == "Netherlands" else name


def _fact(id: str, statement: str, count: int, base: int, keys: list[str], inputs: StatsInputs, mixed: bool = False) -> Fact:
    confidence, reason = confidence_for(base, scope_widened=inputs.scope_widened, mixed=mixed)
    numbers = list(dict.fromkeys(numbers_in(statement)))  # derived from the text itself, so parser and formatter agree
    return Fact(id=id, statement=statement, postings_count=count, base=base, confidence=confidence,
                confidence_reason=reason, keys=keys, numbers=numbers)


def _pay_facts(stats: MarketStats, inputs: StatsInputs) -> list[Fact]:
    pay, facts = stats.pay, []
    keys = [pt.key for pt in pay.points]
    level = f" at the {pay.seniority_filter} level" if pay.seniority_filter else ""
    n = count_with_seniority(inputs, pay.seniority_filter) if pay.seniority_filter else len(inputs.postings)
    if pay.disclosed < MIN_RANGE_POINTS:
        say = "None of the" if pay.disclosed == 0 else f"Only {pay.disclosed} of the"
        text = f"{say} {n} postings{level} state pay, too few to give a reliable pay range."
        facts.append(_fact("pay.range", text, pay.disclosed, pay.disclosed, keys, inputs))
    else:
        money = lambda v: _amount(v, pay.currency, pay.period)  # noqa: E731
        text = (f"Across {pay.disclosed} postings{level} that state pay, the median is "
                f"{format_money(pay.median, pay.currency, pay.period)}, and the middle 50% of postings pay between "
                f"{money(pay.p25)} and {money(pay.p75)}.")
        mixed = bool(pay.median) and (pay.p75 - pay.p25) / pay.median > config.MIXED_PAY_SPREAD
        facts.append(_fact("pay.range", text, pay.disclosed, pay.disclosed, keys, inputs, mixed))
    if n:
        text = f"{format_share(pay.disclosure_share)} of the {n} postings{level} state pay ({pay.disclosed} postings)."
        facts.append(_fact("pay.transparency", text, pay.disclosed, n, keys, inputs))  # a share of n postings
    return facts


def _mix(items: list[CountItem], total: int) -> str:
    return _join([f"{i.count} {i.name} ({format_share(i.count / total)})" for i in items])


def build_facts(stats: MarketStats, inputs: StatsInputs) -> list[Fact]:
    d, facts = stats.demand, []
    base = d.analysed
    place = _place(inputs)
    if d.market_total is not None:
        text = f"Adzuna counts {d.market_total:,} live postings for {inputs.role} in {place} over the last {d.window_days} days."
        if d.unique:
            text += f" Of the {d.unique:,} unique postings sampled, {d.relevant:,} are {inputs.role} roles."
        facts.append(_fact("demand.volume", text, d.market_total, d.market_total, [], inputs))
        if d.fresh_share is not None and d.market_last_7_days is not None:
            text = (f"{format_share(d.fresh_share)} of those postings ({d.market_last_7_days:,} of {d.market_total:,}) "
                    f"were posted in the last 7 days.")
            facts.append(_fact("demand.freshness", text, d.market_last_7_days, d.market_total, [], inputs))
    if d.top_employers:
        top = d.top_employers[:3]
        names = _join([f"{e.name} ({_posting(e.count)})" for e in top])
        text = f"The employers advertising most are {names}, among {d.distinct_employers} distinct employers in the sample."
        facts.append(_fact("employers.top", text, len(_keys(top)), base, _keys(top), inputs))
    if inputs.postings:
        facts += _pay_facts(stats, inputs)
    if stats.skills:
        floor = config.MIN_LEAD_SKILL_POSTINGS  # one or two postings are not a pattern
        top = [s for s in stats.skills if s.count >= floor][:5]
        names = _join([f"{s.name} ({_posting(s.count)}, {format_share(s.share)})" for s in top]) if top else ""
        named = stats.skill_postings
        text = f"{named:,} of the {base:,} postings name a skill in the text Adzuna provides. " + (
            f"Among those, the most requested {'skills are' if len(top) > 1 else 'skill is'} {names}." if top
            else f"No skill is named in {floor} or more of them.")
        facts.append(_fact("skills.top", text, len(_keys(top)), named, _keys(top), inputs))
    if stats.titles:
        top = stats.titles[:5]
        text = "The most common advertised titles are " + _join([f"{t.name} ({_posting(t.count)})" for t in top]) + "."
        facts.append(_fact("titles.common", text, len(_keys(top)), base, _keys(top), inputs))
    stated = [i for i in stats.seniority if i.name != "unspecified"]
    stated_n = sum(i.count for i in stated)
    if base and stated_n * 2 >= base:
        text = f"Among the {stated_n} postings that state a level, the split is " + _mix(stated, stated_n) + "."
        facts.append(_fact("seniority.mix", text, stated_n, base, _keys(stated), inputs))
    modes = [i for i in stats.work_mode if i.name != "unspecified"]
    if any(i.name in ("remote", "hybrid") for i in modes):
        text = f"Of {base} postings analysed, {sum(i.count for i in modes)} state a work mode: " + _mix(modes, base) + "."
        facts.append(_fact("work_mode.mix", text, sum(i.count for i in modes), base, _keys(modes), inputs))
    if inputs.scope_widened or d.relevant < config.MIN_RELEVANT_POSTINGS:
        if d.relevant >= config.MIN_RELEVANT_POSTINGS:
            text = ("The search was widened beyond the requested location to find enough postings, "
                    "so these figures describe a wider area than was asked for.")
        else:
            text = f"These figures are directional: {found(d.relevant)}"
            text += ", even after the search was widened beyond the requested location." if inputs.scope_widened else "."
        facts.append(_fact("search.scope", text, d.relevant, d.relevant, [p.key for p in inputs.postings], inputs))
    return facts


def salary_band(stats: MarketStats) -> tuple[Optional[SalaryBand], str]:
    pay = stats.pay
    if pay.disclosed < MIN_BAND_POINTS or pay.p25 is None or pay.p75 is None:
        return None, f"Too few postings state pay ({pay.disclosed}); at least {MIN_BAND_POINTS} are needed for a salary band."
    band = SalaryBand(low=pay.p25, high=pay.p75, currency=pay.currency, period=pay.period,
                      basis=f"middle 50% of {pay.disclosed} postings that state pay")
    return band, ""


def stats_assumptions(stats: MarketStats, inputs: StatsInputs) -> list[str]:
    pay, out = stats.pay, []
    out.append(f"Pay is shown per {pay.period} in {pay.currency}.")
    other = sorted({pt.original_period for pt in pay.points} - {"year"})
    if other:
        out.append(f"Pay quoted per {_join(other)} was annualised: hour x{config.HOURS_PER_YEAR}, day x{config.DAYS_PER_YEAR}, "
                   f"week x{config.WEEKS_PER_YEAR}, month x{config.MONTHS_PER_YEAR}.")
    if pay.period_inferred:
        out.append(f"For {pay.period_inferred} postings Adzuna gives a bare salary number, so its period was inferred from its size.")
    if any(pt.original_currency != pay.currency for pt in pay.points):
        out.append(f"Pay in other currencies was converted to {pay.currency} using {inputs.fx_source or 'the supplied rates'}.")
    if pay.excluded_predicted:
        out.append(f"{pay.excluded_predicted} Adzuna salary estimates were excluded: they are predictions, not pay the employer stated.")
    if pay.excluded_implausible:
        were = "pay figure was" if pay.excluded_implausible == 1 else "pay figures were"
        out.append(f"{pay.excluded_implausible} {were} excluded as implausible or because no exchange rate was available.")
    if pay.seniority_filter:
        out.append(f"Pay figures cover only postings at the requested {pay.seniority_filter} level.")
    out.append("Market totals are Adzuna's count of live postings for the primary title, not limited to the analysed sample.")
    out.append("Adzuna returns only the first 500 characters of each advert, so many postings name no skill there; "
               "skill shares are of the postings that do.")
    if len(inputs.postings) >= config.MAX_POSTINGS_ANALYSED and inputs.relevant > len(inputs.postings):
        out.append(f"Analysis is capped at {config.MAX_POSTINGS_ANALYSED} postings, most recent first, out of {inputs.relevant} relevant.")
    return out
