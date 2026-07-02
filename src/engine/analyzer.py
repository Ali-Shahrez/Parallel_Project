"""
Pass-rate analysis on a local shard.

The analyzer produces *partial* histograms — count vectors that are
designed to be summed across all workers by an MPI ``Reduce(op=SUM)``
operation. The coordinator then divides element-wise to obtain pass
rates and hands the result to the chart renderer.

Why fixed-length count arrays
-----------------------------
Two reasons. First, ``MPI.Reduce`` with ``op=MPI.SUM`` requires every
contributor to send the same shape; varying-length partials would force
us to fall back to object-based ``reduce``, which is slower and harder
to reason about. Second, division is *not* associative across reduces —
if each worker pre-computes its own rate and we then average those, we
get a rate-of-rates, not the true global rate. By keeping the numerator
and denominator separate and summing them independently, the coordinator
gets the correct global pass rate with a single division per bucket at
the very end.

Bucket layout
-------------

* **By age** (default ``bucket_size_years=1``, ``max_age_years=50``):
  bucket index ``i`` covers ages ``[i, i+1)`` years. The final bucket
  (index ``num_buckets - 1``) is the "saturated" bucket — anything
  ``>= max_age_years`` lands there. Records whose computed age is
  negative are dropped entirely (data errors, per spec discussion).

* **By mileage** (default ``bucket_size_miles=10_000``,
  ``max_mileage=300_000``): bucket index ``i`` covers mileages
  ``[i * bucket_size, (i+1) * bucket_size)``. Negative mileages
  (the deliberate spec edge case) fold into bucket 0. Mileages
  ``>= max_mileage`` fold into the last bucket.

These rules are encoded in :func:`_bucket_for_age` and
:func:`_bucket_for_mileage` and are exercised explicitly in the
verification suite — change them only with new tests.

What "pass" means
-----------------
We use ``TestRecord.passed()``, which already encodes the UK MOT
convention that PRS counts as a pass. If a different policy is needed
later (e.g. PRS counted separately), it should be a parameter on the
``AnalysisQuery``, not a fork in this module.
"""

from __future__ import annotations

from ..models import AnalysisPartial, AnalysisQuery, TestRecord
from ..storage import Shard


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_analysis(
    shard: Shard,
    query: AnalysisQuery,
    *,
    worker_rank: int,
) -> AnalysisPartial:
    """
    Compute a per-shard pass-rate histogram and return it as an
    ``AnalysisPartial`` ready for ``MPI.Reduce(op=SUM)`` aggregation.

    The candidate set is taken directly from the shard's
    ``(make, model)`` index. We do not consult any other predicate — the
    spec only asks for "pass rate of <make> <model> by age / by mileage",
    and there is no need to invent a richer filter language at this stage.

    Returns
    -------
    AnalysisPartial
        ``pass_counts`` and ``total_counts`` have length
        ``query.num_buckets()`` exactly. ``scanned`` counts the records
        in the candidate set (post make+model lookup, pre dimension
        filter) — useful for the report to show how selective the
        analysis is on each shard.
    """
    n_buckets = query.num_buckets()
    pass_counts = [0] * n_buckets
    total_counts = [0] * n_buckets

    # The make/model lookup is the only filter that applies to both
    # dimensions. Anything else is dimension-specific.
    indices = shard.idx_make_model.get((query.make, query.model), [])
    scanned = len(indices)

    if query.dimension == "age":
        _accumulate_by_age(
            shard.records, indices, query,
            pass_counts, total_counts,
        )
    else:  # "mileage" — Literal type ensures these are the only two
        _accumulate_by_mileage(
            shard.records, indices, query,
            pass_counts, total_counts,
        )

    return AnalysisPartial(
        worker_rank=worker_rank,
        pass_counts=pass_counts,
        total_counts=total_counts,
        scanned=scanned,
    )


# ---------------------------------------------------------------------------
# Per-dimension accumulators
# ---------------------------------------------------------------------------

def _accumulate_by_age(
    records: tuple[TestRecord, ...],
    indices: list[int],
    query: AnalysisQuery,
    pass_counts: list[int],
    total_counts: list[int],
) -> None:
    """
    Bucket records by ``age_at_test_years``.

    Skip rules
    ----------
    * If either ``test_date`` or ``first_use_date`` is ``None`` →
      ``age_at_test_years`` returns ``None`` and we drop the row. There
      is no honest place to put it on an age axis.
    * If the computed age is negative (i.e. ``test_date < first_use_date``,
      a data-quality error) → drop the row. Putting it in bucket 0 would
      visibly distort the "0-year-old vehicles" pass rate on the chart;
      this is the policy you confirmed.

    Saturation
    ----------
    Ages ``>= max_age_years`` fold into the final bucket. This preserves
    the row in the totals (so the "number of tests" denominator is
    accurate) while keeping the histogram a fixed length.
    """
    last_bucket = query.num_buckets() - 1
    bucket_size = query.bucket_size_years
    max_age = query.max_age_years

    for i in indices:
        rec = records[i]
        age = rec.age_at_test_years
        if age is None or age < 0:
            continue

        bucket = _bucket_for_age(age, bucket_size, max_age, last_bucket)
        total_counts[bucket] += 1
        if rec.passed():
            pass_counts[bucket] += 1


def _accumulate_by_mileage(
    records: tuple[TestRecord, ...],
    indices: list[int],
    query: AnalysisQuery,
    pass_counts: list[int],
    total_counts: list[int],
) -> None:
    """
    Bucket records by ``test_mileage``.

    Negative mileages exist in the source data (spec edge case) and are
    folded into bucket 0 rather than dropped — for the *analysis* path
    they represent real tests with a real result; the bucket boundary
    just doesn't make geometric sense, so we use the closest valid one.
    This is a different policy from the age path (where negatives are
    dropped) on purpose: a negative age cannot exist in the world, but
    a negative odometer reading is a recorded fact about a malfunctioning
    odometer.
    """
    last_bucket = query.num_buckets() - 1
    bucket_size = query.bucket_size_miles
    max_mileage = query.max_mileage

    for i in indices:
        rec = records[i]
        bucket = _bucket_for_mileage(
            rec.test_mileage, bucket_size, max_mileage, last_bucket,
        )
        total_counts[bucket] += 1
        if rec.passed():
            pass_counts[bucket] += 1


# ---------------------------------------------------------------------------
# Bucket math — extracted for direct testing
# ---------------------------------------------------------------------------

def _bucket_for_age(
    age: int,
    bucket_size: int,
    max_age: int,
    last_bucket: int,
) -> int:
    """
    Map a non-negative age (in years) to its histogram bucket.

    Caller is responsible for filtering out ``age < 0``; this function
    does not validate. It clamps the upper end to ``last_bucket``.
    """
    if age >= max_age:
        return last_bucket
    return age // bucket_size


def _bucket_for_mileage(
    mileage: int,
    bucket_size: int,
    max_mileage: int,
    last_bucket: int,
) -> int:
    """
    Map a mileage value (possibly negative) to its histogram bucket.

    Negatives fold to bucket 0 (the only legal bucket for "below zero");
    saturated values fold to ``last_bucket``.
    """
    if mileage < 0:
        return 0
    if mileage >= max_mileage:
        return last_bucket
    return mileage // bucket_size
