from decimal import Decimal as D

import pytest

from ledger.money import format_amount, parse_amount, round_cents
from ledger.tax import compute_tax, split_evenly


@pytest.mark.parametrize(
    ("text", "want"),
    [("$1,234.50", D("1234.50")), ("1234.5", D("1234.5")), ("-3", D("-3")), ("(12.00)", D("-12.00")), (" $ 7 ", D("7"))],
)
def test_parse_amount(text, want):
    assert parse_amount(text) == want


def test_parse_amount_rejects_garbage():
    with pytest.raises(ValueError):
        parse_amount("twelve")


def test_round_cents_half_up():
    assert round_cents(D("0.125")) == D("0.13")
    assert round_cents(D("2.675")) == D("2.68")
    assert round_cents(D("-0.125")) == D("-0.13")


def test_format_amount():
    assert format_amount(D("1234.5")) == "USD 1,234.50"
    assert format_amount(D("-12"), "EUR") == "EUR -12.00"


def test_compute_tax_rounds_half_up():
    assert compute_tax(D("10.00"), D("0.0125")) == D("0.13")
    assert compute_tax(D("100"), D("0.2")) == D("20.00")


def test_compute_tax_rejects_negative_rate():
    with pytest.raises(ValueError):
        compute_tax(D("1"), D("-0.1"))


def test_split_evenly_sums_exactly():
    parts = split_evenly(D("10.00"), 3)
    assert parts == [D("3.34"), D("3.33"), D("3.33")]
    assert sum(parts) == D("10.00")


def test_split_evenly_many_parts():
    parts = split_evenly(D("1.00"), 7)
    assert sum(parts) == D("1.00") and max(parts) - min(parts) <= D("0.01")


def test_split_evenly_rejects_zero_parts():
    with pytest.raises(ValueError):
        split_evenly(D("1"), 0)
