"""Tax calculation and splitting totals into parts."""

from decimal import Decimal

from .money import CENT, round_cents


def compute_tax(amount: Decimal, rate: Decimal) -> Decimal:
    """Tax on `amount` at `rate` (e.g. Decimal("0.2") for 20%), rounded to cents."""
    if rate < 0:
        raise ValueError("rate must not be negative")
    return round_cents(amount * rate)


def split_evenly(total: Decimal, parts: int) -> list[Decimal]:
    """Split `total` into `parts` amounts that differ by at most one cent and sum exactly to `total`.

    The leftover cents go to the first parts: 10.00 / 3 -> [3.34, 3.33, 3.33].
    """
    if parts <= 0:
        raise ValueError("parts must be positive")
    cents = int((total / CENT).to_integral_value())
    base, remainder = divmod(cents, parts)
    return [(Decimal(base + (1 if i < remainder else 0)) * CENT) for i in range(parts)]
