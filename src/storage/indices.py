"""
Index data structures and the lookup helpers that go with them.

This module is intentionally function-flavored rather than class-flavored.
Each builder takes a flat list of ``TestRecord`` and returns a plain Python
container — usually a ``dict``. The ``Shard`` class in ``shard.py`` owns
those containers; nothing here keeps state. That means:

* indices pickle cleanly (they are dicts and lists, no custom classes
  with ``__reduce__`` to worry about);
* builders are trivially unit-testable in isolation;
* swapping one out (e.g. dropping the mileage index for a memory-constrained
  shard) is a one-line change in the shard constructor.

Indices built
-------------

``build_make_index``
    ``dict[str, list[int]]`` — make → row indices.

``build_make_model_index``
    ``dict[tuple[str, str], list[int]]`` — (make, model) → row indices.
    Combined index because the most common query (BMW 3 SERIES, FORD FOCUS
    2014, PEUGEOT 207 pass-rate) lands on this pair.

``build_year_index``
    ``dict[int, list[int]]`` — first_use_year → row indices. Vehicles whose
    ``first_use_date`` is missing are omitted from the index (they cannot
    satisfy a year predicate by definition).

``build_mileage_index``
    Sorted list of ``(mileage, row_idx)`` tuples. Used by
    :func:`mileage_range_indices` to answer range queries in
    O(log N + k) via :mod:`bisect`. The spec's range query
    ("Volkswagen, 100k–120k miles") and the under-2k query both go
    through this path.

The row indices stored in every dict are *positions into the shard's
``records`` list*, not test IDs. Positions are stable for the lifetime of
the shard (the records list is never reordered or mutated post-construction),
which is what makes them safe to bake into the indices.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence

from ..models import TestRecord


# ---------------------------------------------------------------------------
# Categorical indices (dict-based)
# ---------------------------------------------------------------------------

def build_make_index(records: Sequence[TestRecord]) -> dict[str, list[int]]:
    """
    Build the ``make -> [row indices]`` index.

    Rows whose ``make`` is the empty string (i.e. missing in the source)
    are *not* indexed. The query layer treats "no make" as "all makes",
    so an empty bucket here would just bloat memory.
    """
    idx: dict[str, list[int]] = {}
    for i, rec in enumerate(records):
        if not rec.make:
            continue
        bucket = idx.get(rec.make)
        if bucket is None:
            idx[rec.make] = [i]
        else:
            bucket.append(i)
    return idx


def build_make_model_index(
    records: Sequence[TestRecord],
) -> dict[tuple[str, str], list[int]]:
    """
    Build the ``(make, model) -> [row indices]`` combined index.

    Same missing-value rule as ``build_make_index``: a row with an empty
    make *or* an empty model is skipped. Storing it under
    ``("", "FOCUS")`` would be a query-time landmine.
    """
    idx: dict[tuple[str, str], list[int]] = {}
    for i, rec in enumerate(records):
        if not rec.make or not rec.model:
            continue
        key = (rec.make, rec.model)
        bucket = idx.get(key)
        if bucket is None:
            idx[key] = [i]
        else:
            bucket.append(i)
    return idx


def build_year_index(records: Sequence[TestRecord]) -> dict[int, list[int]]:
    """
    Build the ``first_use_year -> [row indices]`` index.

    The spec's required queries include "first used in 2014", "first used
    in 2015 AND under 2k miles", and the deliberately empty "first used in
    2055" case. All three route through this index.
    """
    idx: dict[int, list[int]] = {}
    for i, rec in enumerate(records):
        year = rec.first_use_year
        if year is None:
            continue
        bucket = idx.get(year)
        if bucket is None:
            idx[year] = [i]
        else:
            bucket.append(i)
    return idx


# ---------------------------------------------------------------------------
# Mileage range index (sorted list + bisect)
# ---------------------------------------------------------------------------

def build_mileage_index(records: Sequence[TestRecord]) -> list[tuple[int, int]]:
    """
    Build a list of ``(mileage, row_idx)`` pairs, sorted by mileage.

    All records are included — including those with negative mileages,
    which the spec explicitly requires to be queryable. Sorting is by the
    natural tuple order, so ties on mileage are broken by row index
    (stable + deterministic across runs).
    """
    pairs = [(rec.test_mileage, i) for i, rec in enumerate(records)]
    pairs.sort()
    return pairs


def mileage_range_indices(
    sorted_pairs: list[tuple[int, int]],
    mileage_min: int | None,
    mileage_max: int | None,
) -> list[int]:
    """
    Return the row indices whose mileage lies in ``[mileage_min, mileage_max]``.

    Both bounds are inclusive. Either may be ``None`` for an open-ended
    range. The result is the sub-list of row indices from ``sorted_pairs``
    in mileage-ascending order — the shard re-sorts by ``test_id`` if
    needed for display, but for filtering this order is fine.

    Complexity: O(log N + k) for k matches, via :func:`bisect.bisect_left`
    and :func:`bisect.bisect_right`. The ``key=`` form is used so we don't
    have to construct sentinel tuples.
    """
    if not sorted_pairs:
        return []

    if mileage_min is None and mileage_max is None:
        return [idx for _, idx in sorted_pairs]

    # bisect's ``key`` parameter (Python 3.10+) lets us search on the first
    # element of each tuple without unpacking the whole list.
    mileages_view = _MileageView(sorted_pairs)

    lo = 0 if mileage_min is None else bisect_left(mileages_view, mileage_min)
    hi = len(sorted_pairs) if mileage_max is None else bisect_right(mileages_view, mileage_max)

    return [sorted_pairs[i][1] for i in range(lo, hi)]


class _MileageView(Sequence[int]):
    """
    A read-only view that lets ``bisect`` operate on the first element of
    each ``(mileage, row_idx)`` tuple without materializing a separate
    mileage list.

    Memory matters at million-row scale; this avoids a redundant copy of
    every mileage value in every shard.
    """

    __slots__ = ("_pairs",)

    def __init__(self, pairs: list[tuple[int, int]]) -> None:
        self._pairs = pairs

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, i: int) -> int:  # type: ignore[override]
        return self._pairs[i][0]
