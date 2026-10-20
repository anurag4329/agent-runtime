from decimal import Decimal as D

import pytest

from ledger.invoice import Invoice


def make() -> Invoice:
    inv = Invoice("INV-1", tax_rate=D("0.2"))
    inv.add_line("Consulting", 3, D("100.00"))
    inv.add_line("Hosting", 1, D("49.99"))
    return inv


def test_totals():
    inv = make()
    assert inv.subtotal == D("349.99")
    assert inv.tax == D("70.00")
    assert inv.total == D("419.99")


def test_discount_applies_before_tax():
    inv = make()
    inv.apply_discount(D("10"))
    assert inv.subtotal == D("314.99")
    assert inv.total == D("377.99")


@pytest.mark.parametrize("bad", [D("-1"), D("100.01"), D("150")])
def test_discount_must_be_a_percentage(bad):
    with pytest.raises(ValueError):
        make().apply_discount(bad)


def test_invoices_do_not_share_lines():
    a, b = Invoice("A"), Invoice("B")
    a.add_line("x", 1, D("1"))
    assert b.lines == []


def test_quantity_must_be_positive():
    with pytest.raises(ValueError):
        Invoice("A").add_line("x", 0, D("1"))
