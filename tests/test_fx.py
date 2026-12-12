import httpx
import pytest

from scout import config, fx


class Resp:
    def __init__(self, body, status=200):
        self._body, self.status_code = body, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("bad", request=None, response=None)

    def json(self):
        return self._body


def patch_get(monkeypatch, result):
    calls = []

    def _get(url, params):
        calls.append((url, params))
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(fx, "_get", _get)
    return calls


def test_target_only_needs_no_network(monkeypatch):
    calls = patch_get(monkeypatch, RuntimeError("must not be called"))
    assert fx.get_rates("INR", ["INR"]) == ({"INR": 1.0}, "no conversion")
    assert fx.get_rates("INR", []) == ({"INR": 1.0}, "no conversion")
    assert calls == []


def test_live_rates_are_inverted(monkeypatch):
    calls = patch_get(monkeypatch, Resp({"date": "2026-12-10", "rates": {"USD": 0.0125, "GBP": 0.01}}))
    rates, label = fx.get_rates("INR", ["USD", "GBP", "INR"])
    assert rates == {"INR": 1.0, "USD": pytest.approx(80.0), "GBP": pytest.approx(100.0)}
    assert label == "ECB rates via frankfurter.dev, 2026-12-10"
    assert calls[0][1] == {"base": "INR", "symbols": "GBP,USD"}


@pytest.mark.parametrize("result", [
    httpx.ConnectError("down"),
    Resp({}, status=500),
    Resp({"date": "2026-12-10", "rates": {"GBP": 0.01}}),  # USD missing from the response
    Resp({"unexpected": True}),
])
def test_falls_back_to_static_table(monkeypatch, result):
    patch_get(monkeypatch, result)
    rates, label = fx.get_rates("INR", ["USD", "GBP"])
    assert rates["INR"] == 1.0
    assert rates["USD"] == pytest.approx(85.0 / 1.0)
    assert rates["GBP"] == pytest.approx(85.0 / 0.78)
    assert label == f"static table as of {config.STATIC_FX_AS_OF}"


def test_currency_in_neither_source_is_omitted(monkeypatch):
    patch_get(monkeypatch, httpx.ConnectError("down"))
    rates, _ = fx.get_rates("USD", ["EUR", "XYZ"])
    assert rates == {"USD": 1.0, "EUR": pytest.approx(1 / 0.92)}
