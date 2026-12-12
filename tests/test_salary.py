from scout.analysis.salary import from_year, infer_period, pay_point, to_year
from scout.schemas import PayMention, Posting, PostingExtraction


def posting(lo=None, hi=None, predicted=False) -> Posting:
    return Posting(key="k1", id="1", title="Analyst", salary_min=lo, salary_max=hi, salary_is_predicted=predicted)


def text_pay(amount, currency="USD", period="year", top=None) -> PostingExtraction:
    pay = PayMention(quote="the quote", min_amount=amount, max_amount=top, currency=currency, period=period)
    return PostingExtraction(key="k1", pay=pay)


USD = {"USD": 1.0}


def test_infer_period_bands():
    assert infer_period(85_000, "USD") == "year"
    assert infer_period(500, "USD") == "day"
    assert infer_period(45, "USD") == "hour"
    assert infer_period(5, "USD") is None  # below every band
    assert infer_period(5_000, "USD") is None  # between the day and year bands
    assert infer_period(3_500, "EUR") == "month"
    assert infer_period(50_000, "INR") == "month"
    assert infer_period(1_200_000, "INR") == "year"
    assert infer_period(100, "XXX") is None  # unknown currency


def test_year_conversion():
    assert to_year(20, "hour") == 41_600
    assert to_year(100, "day") == 26_000
    assert to_year(1_000, "week") == 52_000
    assert to_year(5_000, "month") == 60_000
    assert from_year(41_600, "hour") == 20
    assert from_year(60_000, "month") == 5_000


def test_api_annual_pay():
    pt, why = pay_point(posting(80_000, 100_000), None, local_currency="USD", fx_rates=USD)
    assert why is None
    assert (pt.low, pt.high, pt.mid) == (80_000, 100_000, 90_000)
    assert pt.source == "api" and pt.period_inferred and pt.original_period == "year"


def test_api_hourly_is_annualised():
    pt, _ = pay_point(posting(20, 30), None, local_currency="USD", fx_rates=USD)
    assert (pt.low, pt.high, pt.mid) == (41_600, 62_400, 52_000)
    assert pt.original_period == "hour" and (pt.original_low, pt.original_high) == (20, 30)


def test_api_monthly_inr():
    pt, _ = pay_point(posting(50_000, 70_000), None, local_currency="INR", fx_rates={"INR": 1.0})
    assert (pt.low, pt.high, pt.mid) == (600_000, 840_000, 720_000)
    assert pt.original_period == "month"


def test_fx_applied_after_annualising():
    pt, _ = pay_point(posting(40_000, 50_000), None, local_currency="GBP", fx_rates={"GBP": 1.25})
    assert (pt.low, pt.high, pt.mid) == (50_000, 62_500, 56_250)
    assert pt.original_currency == "GBP"


def test_missing_fx_rate():
    assert pay_point(posting(40_000, 50_000), None, local_currency="GBP", fx_rates=USD) == (None, "no_fx")


def test_one_sided_and_reversed_ranges():
    pt, _ = pay_point(posting(lo=60_000), None, local_currency="USD", fx_rates=USD)
    assert (pt.low, pt.high) == (60_000, 60_000)
    pt, _ = pay_point(posting(lo=100_000, hi=80_000), None, local_currency="USD", fx_rates=USD)
    assert (pt.low, pt.high) == (80_000, 100_000)


def test_predicted_is_excluded_unless_text_pay_exists():
    assert pay_point(posting(90_000, 110_000, True), None, local_currency="USD", fx_rates=USD) == (None, "predicted")
    pt, why = pay_point(posting(90_000, 110_000, True), text_pay(30, period="hour"), local_currency="USD", fx_rates=USD)
    assert why is None and pt.source == "text" and pt.mid == 62_400 and pt.quote == "the quote"


def test_implausible_api_pay():
    assert pay_point(posting(3, 4), None, local_currency="USD", fx_rates=USD) == (None, "implausible")


def test_no_pay_at_all():
    assert pay_point(posting(), None, local_currency="USD", fx_rates=USD) == (None, None)
    assert pay_point(posting(), PostingExtraction(key="k1"), local_currency="USD", fx_rates=USD) == (None, None)


def test_api_beats_text():
    pt, _ = pay_point(posting(80_000, 100_000), text_pay(30, period="hour"), local_currency="USD", fx_rates=USD)
    assert pt.source == "api"


def test_text_pay_keeps_its_own_currency_and_period():
    pt, _ = pay_point(posting(), text_pay(5_000, "EUR", "month", 6_000), local_currency="USD", fx_rates={"EUR": 1.1})
    assert (pt.low, pt.high, pt.mid) == (66_000, 79_200, 72_600)
    assert pt.original_currency == "EUR" and not pt.period_inferred


def test_text_pay_outside_year_band_is_implausible():
    assert pay_point(posting(), text_pay(1, period="hour"), local_currency="USD", fx_rates=USD) == (None, "implausible")


def test_text_pay_in_currency_without_bands_is_not_range_checked():
    pt, _ = pay_point(posting(), text_pay(5_000_000, "JPY"), local_currency="USD", fx_rates={"JPY": 0.01})
    assert pt.mid == 50_000


def test_text_pay_missing_fx():
    assert pay_point(posting(), text_pay(60_000, "EUR"), local_currency="USD", fx_rates=USD) == (None, "no_fx")
