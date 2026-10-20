"""Pagination over in-memory sequences. Pages are numbered from 1."""

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def total_pages(count: int, per_page: int) -> int:
    if per_page <= 0:
        raise ValueError("per_page must be positive")
    return (count + per_page - 1) // per_page


def paginate(items: Sequence[T], page: int, per_page: int) -> list[T]:
    """Items on `page` (1-based). Pages past the end are empty."""
    if page < 1:
        raise ValueError("page must be >= 1")
    if per_page <= 0:
        raise ValueError("per_page must be positive")
    start = (page - 1) * per_page
    return list(items[start : start + per_page])
