"""Invoices with line items, discounts and tax."""

from dataclasses import dataclass, field
from decimal import Decimal

from .money import round_cents
from .tax import compute_tax


@dataclass
class Line:
    description: str
    quantity: int
    unit_price: Decimal

    @property
    def amount(self) -> Decimal:
        return self.unit_price * self.quantity


@dataclass
class Invoice:
    number: str
    tax_rate: Decimal = Decimal("0")
    lines: list[Line] = field(default_factory=list)
    discount_percent: Decimal = Decimal("0")

    def add_line(self, description: str, quantity: int, unit_price: Decimal) -> None:
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        self.lines.append(Line(description, quantity, unit_price))

    def apply_discount(self, percent: Decimal) -> None:
        """Set a discount between 0 and 100 percent."""
        if not Decimal("0") <= percent <= Decimal("100"):
            raise ValueError("discount must be between 0 and 100")
        self.discount_percent = percent

    @property
    def subtotal(self) -> Decimal:
        gross = sum((line.amount for line in self.lines), Decimal("0"))
        return round_cents(gross * (Decimal("100") - self.discount_percent) / Decimal("100"))

    @property
    def tax(self) -> Decimal:
        return compute_tax(self.subtotal, self.tax_rate)

    @property
    def total(self) -> Decimal:
        return self.subtotal + self.tax
