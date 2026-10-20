"""Parsing and formatting monetary amounts."""

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")


def round_cents(value: Decimal) -> Decimal:
    """Round to whole cents, halves away from zero (accounting convention)."""
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def parse_amount(text: str) -> Decimal:
    """Parse "$1,234.50", "1234.5", "-3", or accounting negatives like "(12.00)"."""
    s = text.strip().replace(",", "").replace("$", "").replace(" ", "")
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1]
    try:
        value = Decimal(s)
    except InvalidOperation as e:
        raise ValueError(f"not an amount: {text!r}") from e
    return -value if negative else value


def format_amount(value: Decimal, currency: str = "USD") -> str:
    """Format as "USD 1,234.50"; negatives as "USD -12.00"."""
    return f"{currency} {round_cents(value):,.2f}"
