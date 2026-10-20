"""Calendar helpers."""

import calendar
from datetime import date, timedelta


def add_months(d: date, months: int) -> date:
    """Add calendar months, clamping the day to the end of the target month.

    add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    """
    month_index = d.month - 1 + months
    year = d.year + month_index // 12
    month = month_index % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def business_days_between(start: date, end: date) -> int:
    """Weekdays from `start` (inclusive) to `end` (exclusive)."""
    if end < start:
        raise ValueError("end must not be before start")
    days = 0
    current = start
    while current < end:
        if current.weekday() < 5:
            days += 1
        current += timedelta(days=1)
    return days
