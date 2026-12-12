"""Pay normalisation: infer the period of a bare number, annualise, convert currency."""

from typing import Optional

from scout import config
from scout.schemas import PayPeriod, PayPoint, Posting, PostingExtraction

_PER_YEAR = {
    "year": 1, "month": config.MONTHS_PER_YEAR, "week": config.WEEKS_PER_YEAR,
    "day": config.DAYS_PER_YEAR, "hour": config.HOURS_PER_YEAR,
}


def infer_period(amount: float, currency: str) -> Optional[PayPeriod]:
    bands = config.PAY_BANDS.get(currency, {})
    for period in ("year", "month", "day", "hour"):
        if period in bands and bands[period][0] <= amount <= bands[period][1]:
            return period
    return None


def to_year(amount: float, period: PayPeriod) -> float:
    return amount * _PER_YEAR[period]


def from_year(amount: float, period: PayPeriod) -> float:
    return amount / _PER_YEAR[period]


def _point(key: str, low: float, high: float, currency: str, period: PayPeriod, fx_rates: dict[str, float],
           source: str, inferred: bool, quote: Optional[str]) -> tuple[Optional[PayPoint], Optional[str]]:
    rate = fx_rates.get(currency)
    if rate is None:
        return None, "no_fx"
    low_y, high_y = to_year(low, period) * rate, to_year(high, period) * rate
    point = PayPoint(
        key=key, low=round(low_y, 2), high=round(high_y, 2), mid=round((low_y + high_y) / 2, 2), source=source,
        original_low=low, original_high=high, original_currency=currency, original_period=period,
        period_inferred=inferred, quote=quote,
    )
    return point, None


def _range(a: Optional[float], b: Optional[float]) -> Optional[tuple[float, float]]:
    values = [v for v in (a, b) if v]  # None and 0 both mean "not stated"
    if not values:
        return None
    return min(values), max(values)  # one value is used for both ends; min/max also swaps a reversed range


def pay_point(posting: Posting, extraction: Optional[PostingExtraction], *, local_currency: str,
              fx_rates: dict[str, float]) -> tuple[Optional[PayPoint], Optional[str]]:
    api = _range(posting.salary_min, posting.salary_max)
    if api and not posting.salary_is_predicted:
        low, high = api
        period = infer_period((low + high) / 2, local_currency)
        if period is None:
            return None, "implausible"
        return _point(posting.key, low, high, local_currency, period, fx_rates, "api", True, None)
    if extraction and extraction.pay:
        pay = extraction.pay
        low, high = _range(pay.min_amount, pay.max_amount) or (0, 0)
        currency = pay.currency.upper()
        bands = config.PAY_BANDS.get(currency)
        mid_year = to_year((low + high) / 2, pay.period)
        if low <= 0 or (bands and not bands["year"][0] <= mid_year <= bands["year"][1]):
            return None, "implausible"
        return _point(posting.key, low, high, currency, pay.period, fx_rates, "text", False, pay.quote)
    if api:
        return None, "predicted"
    return None, None
