"""
Query and result envelopes exchanged between the coordinator and workers.

These are *plain data objects* — they carry no logic. Filtering lives in
``engine.local_engine``, aggregation lives in ``engine.aggregator``. Keeping
the messages dumb means they can be pickled by mpi4py without dragging
unrelated module code into the worker processes.

All four classes here are intentionally mutable (no ``frozen=True``). The CLI
builds a ``SearchQuery`` incrementally as the user types fields, and result
objects accumulate rows on the coordinator side as gathers complete. We do
keep ``slots=True`` everywhere for memory and to catch typos early
(assignment to an undeclared field raises immediately instead of silently
adding an attribute).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .test_record import TestRecord


# ---------------------------------------------------------------------------
# Search queries
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class SearchQuery:
    """
    A filter for the *Basic Search & Display* feature.

    Any subset of fields may be set; unset fields (``None``) are not
    constrained. Predicates compose with logical AND — a record must satisfy
    every set field to be returned.

    Field semantics
    ---------------
    make
        Exact (upper-cased) match against ``TestRecord.make``.
    model
        Exact (upper-cased) match against ``TestRecord.model``.
    first_use_year
        Calendar year of ``first_use_date``. Spec test cases include
        future years (e.g. 2055) — we accept anything an ``int`` can hold
        and simply return whatever rows match.
    mileage_min / mileage_max
        Inclusive bounds on ``test_mileage``. Either may be ``None`` for an
        open-ended range. The spec explicitly requires the ability to query
        for "mileage < -1", so negative bounds are valid input.
    limit
        Per-worker cap on rows returned. The coordinator may still receive
        up to ``limit * N_workers`` rows; the final-display cap is applied
        after the gather. ``None`` means "no per-worker cap".
    """

    make: str | None = None
    model: str | None = None
    first_use_year: int | None = None
    mileage_min: int | None = None
    mileage_max: int | None = None
    limit: int | None = None

    def is_empty(self) -> bool:
        """True if no predicate is set — useful to reject empty queries early."""
        return all(
            v is None for v in
            (self.make, self.model, self.first_use_year,
             self.mileage_min, self.mileage_max)
        )

    def describe(self) -> str:
        """Human-readable summary, used in the CLI 'echo' line."""
        parts: list[str] = []
        if self.make is not None:
            parts.append(f"make={self.make}")
        if self.model is not None:
            parts.append(f"model={self.model}")
        if self.first_use_year is not None:
            parts.append(f"first_use_year={self.first_use_year}")
        if self.mileage_min is not None or self.mileage_max is not None:
            lo = self.mileage_min if self.mileage_min is not None else "-inf"
            hi = self.mileage_max if self.mileage_max is not None else "+inf"
            parts.append(f"mileage∈[{lo}, {hi}]")
        if self.limit is not None:
            parts.append(f"limit={self.limit}")
        return ", ".join(parts) if parts else "<empty>"


# ---------------------------------------------------------------------------
# Analysis queries
# ---------------------------------------------------------------------------

AnalysisDimension = Literal["age", "mileage"]


@dataclass(slots=True)
class AnalysisQuery:
    """
    A pass-rate analysis over a single make/model, bucketed along one axis.

    Two analyses are mandated by the spec:

    * Pass rate **by age**  — line chart, x-axis = vehicle age in years,
      y-axis = pass rate (0..1). Default ``bucket_size_years = 1``.
    * Pass rate **by mileage** — line chart, x-axis = mileage in 10k-mile
      buckets, y-axis = pass rate. Default ``bucket_size_miles = 10_000``.

    Only the relevant ``bucket_size_*`` field for the chosen dimension is
    consulted; the other is ignored.

    Buckets are computed worker-side as histogram bin indices using
    fixed-size integer division. Each worker emits two int64 arrays:
    ``pass_counts[bucket]`` and ``total_counts[bucket]``. The coordinator
    sums these with ``MPI.Reduce(op=MPI.SUM)`` and divides to get rates.
    Doing the division *after* the reduce avoids accumulated FP error and
    gives a single, correct rate per bucket.
    """

    make: str
    model: str
    dimension: AnalysisDimension
    bucket_size_years: int = 1
    bucket_size_miles: int = 10_000

    # Upper edges of the histogram — anything beyond is folded into the last
    # bucket. Set generously; storage is O(N_buckets), not O(rows).
    max_age_years: int = 50
    max_mileage: int = 300_000

    def num_buckets(self) -> int:
        """Number of buckets the per-worker histogram will have."""
        if self.dimension == "age":
            return (self.max_age_years // self.bucket_size_years) + 1
        return (self.max_mileage // self.bucket_size_miles) + 1

    def describe(self) -> str:
        return (
            f"pass-rate of {self.make} {self.model} by {self.dimension} "
            f"(bucket={self.bucket_size_years if self.dimension == 'age' else self.bucket_size_miles})"
        )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class SearchResult:
    """
    Result envelope returned by each worker for a ``SearchQuery``.

    The worker rank is included so the coordinator can report per-shard
    statistics in the CLI ('rank 2 returned 412 rows in 31 ms') without
    needing a separate side-channel for diagnostics.
    """

    worker_rank: int
    rows: list[TestRecord] = field(default_factory=list)
    scanned: int = 0          # total rows examined on this shard
    elapsed_ms: float = 0.0   # wall time spent filtering on this shard


@dataclass(slots=True)
class AnalysisPartial:
    """
    Per-worker partial histogram for an ``AnalysisQuery``.

    Stored as plain Python lists rather than numpy arrays at this layer so
    the dataclass remains dependency-free and easy to pickle. The MPI layer
    is free to convert to ``numpy.int64`` arrays at the moment of reduce()
    for buffer-protocol performance — that is an implementation detail of
    the transport, not of the message.
    """

    worker_rank: int
    pass_counts: list[int]
    total_counts: list[int]
    scanned: int = 0


@dataclass(slots=True)
class AnalysisResult:
    """
    Coordinator-side merged analysis output, ready to plot.

    ``pass_rates[i]`` is the pass rate for bucket ``i``, or ``None`` if the
    bucket had zero observations (avoids spurious 0% data points on the
    chart).
    """

    query: AnalysisQuery
    bucket_edges: list[int]                 # left edges of each bucket
    pass_rates: list[float | None]
    pass_counts: list[int]
    total_counts: list[int]
