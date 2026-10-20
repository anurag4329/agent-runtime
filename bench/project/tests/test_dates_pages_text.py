from datetime import date

import pytest

from ledger.dates import add_months, business_days_between
from ledger.paginate import paginate, total_pages
from ledger.text import slugify, truncate


def test_add_months_simple_and_year_wrap():
    assert add_months(date(2024, 3, 15), 1) == date(2024, 4, 15)
    assert add_months(date(2024, 11, 30), 3) == date(2025, 2, 28)


def test_add_months_clamps_to_month_end():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)


def test_add_months_negative():
    assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)


def test_business_days_exclusive_end():
    # Mon 2024-06-03 to Mon 2024-06-10: five weekdays, the end day not counted
    assert business_days_between(date(2024, 6, 3), date(2024, 6, 10)) == 5
    assert business_days_between(date(2024, 6, 3), date(2024, 6, 3)) == 0


def test_business_days_skips_weekend():
    # Fri to Tue: Fri and Mon
    assert business_days_between(date(2024, 6, 7), date(2024, 6, 11)) == 2


def test_business_days_rejects_reversed_range():
    with pytest.raises(ValueError):
        business_days_between(date(2024, 6, 10), date(2024, 6, 3))


def test_paginate_first_and_last_page():
    items = list(range(1, 26))
    assert paginate(items, 1, 10) == list(range(1, 11))
    assert paginate(items, 3, 10) == [21, 22, 23, 24, 25]
    assert paginate(items, 4, 10) == []


def test_paginate_rejects_page_zero():
    with pytest.raises(ValueError):
        paginate([1], 0, 10)


def test_total_pages_counts_partial_page():
    assert total_pages(25, 10) == 3
    assert total_pages(20, 10) == 2
    assert total_pages(0, 10) == 0


def test_slugify():
    assert slugify("Café Déjà Vu!") == "cafe-deja-vu"
    assert slugify("  Invoice #42 -- March ") == "invoice-42-march"


def test_truncate_respects_limit():
    assert truncate("hello world", 8) == "hello w…"
    assert len(truncate("x" * 50, 10)) == 10
    assert truncate("short", 10) == "short"
