"""
Phase 4 verification — local engine + analyzer.

Targets
-------
* ``run_search`` populates worker_rank, scanned, elapsed_ms, and produces
  the same rows as ``Shard.search`` (no behavior change, only metadata).
* ``run_analysis`` by-age path:
    - correct bucket counts on a hand-crafted dataset
    - PRS counted as a pass
    - rows with missing dates dropped (not crashed, not bucketed)
    - rows with NEGATIVE age dropped (data errors — the policy you set)
    - ages above ``max_age_years`` fold into the last bucket
    - fixed array length regardless of which buckets are populated
* ``run_analysis`` by-mileage path:
    - correct bucket counts on a hand-crafted dataset
    - negative mileages fold into bucket 0 (per the analyzer's
      separate policy for the mileage axis)
    - mileages above ``max_mileage`` fold into the last bucket
* Partials are summable: concatenating two shards' partials yields the
  same totals as running a single shard with both datasets — this is
  the contract that lets MPI.SUM aggregate them.
* The bucket-math helpers behave correctly at boundaries.
* An empty result set (no matching make/model) still returns a valid,
  zero-filled partial of the right length.

Run from project root::

    python3 -m tests.test_phase4
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine import run_search, run_analysis
from src.engine.analyzer import _bucket_for_age, _bucket_for_mileage
from src.models import AnalysisQuery, SearchQuery, TestRecord
from src.storage import Shard


PASS = "\033[32m PASS \033[0m"
FAIL = "\033[31m FAIL \033[0m"


def check(label: str, actual, expected) -> bool:
    ok = actual == expected
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        print(f"        expected: {expected!r}")
        print(f"        actual:   {actual!r}")
    return ok


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _record(
    *,
    test_id: int,
    make: str = "PEUGEOT",
    model: str = "207",
    first_use: date | None,
    test_date: date | None = date(2021, 6, 1),
    mileage: int = 50_000,
    result: str = "P",
) -> TestRecord:
    """Compact factory with sensible defaults for analyzer tests."""
    return TestRecord(
        test_id=test_id, vehicle_id=test_id,
        test_date=test_date, test_class_id=4,
        test_type="NT", test_result=result,
        test_mileage=mileage, postcode_area="X",
        make=make, model=model, colour="BLACK", fuel_type="PE",
        cylinder_capacity=1600, first_use_date=first_use,
    )


# ---------------------------------------------------------------------------
# 1. local_engine.run_search
# ---------------------------------------------------------------------------

def test_run_search_metadata() -> bool:
    print("\n[run_search — metadata attached, results identical to Shard.search]")
    records = [
        _record(test_id=1, make="BMW",  model="3 SERIES", first_use=date(2018, 1, 1)),
        _record(test_id=2, make="BMW",  model="3 SERIES", first_use=date(2019, 1, 1)),
        _record(test_id=3, make="FORD", model="FOCUS",    first_use=date(2014, 1, 1)),
    ]
    shard = Shard(records)
    q = SearchQuery(make="BMW", model="3 SERIES")

    res = run_search(shard, q, worker_rank=2)

    ok  = check("worker_rank stamped",      res.worker_rank,        2)
    ok &= check("row count matches shard",  len(res.rows),          2)
    ok &= check("scanned = shard length",   res.scanned,            3)
    ok &= check("elapsed_ms is non-negative", res.elapsed_ms >= 0,  True)

    # Rows must match Shard.search exactly (no reordering, no extra filter)
    direct_ids   = [r.test_id for r in shard.search(q)]
    wrapped_ids  = [r.test_id for r in res.rows]
    ok &= check("rows identical to direct Shard.search", wrapped_ids, direct_ids)
    return ok


def test_run_search_empty() -> bool:
    print("\n[run_search — no matches still produces a populated envelope]")
    shard = Shard([_record(test_id=1, first_use=date(2010, 1, 1))])
    res = run_search(shard, SearchQuery(make="LAMBORGHINI"), worker_rank=0)
    ok  = check("zero rows",          len(res.rows),    0)
    ok &= check("scanned still set",  res.scanned,      1)
    ok &= check("envelope is valid",  res.worker_rank,  0)
    return ok


# ---------------------------------------------------------------------------
# 2. analyzer — bucket math helpers
# ---------------------------------------------------------------------------

def test_bucket_for_age() -> bool:
    print("\n[_bucket_for_age — boundaries]")
    # bucket_size=1, max_age=10 -> last_bucket = 10
    bs, mx, last = 1, 10, 10
    ok  = check("age=0  -> bucket 0",     _bucket_for_age(0, bs, mx, last),  0)
    ok &= check("age=5  -> bucket 5",     _bucket_for_age(5, bs, mx, last),  5)
    ok &= check("age=9  -> bucket 9",     _bucket_for_age(9, bs, mx, last),  9)
    ok &= check("age=10 -> last bucket",  _bucket_for_age(10, bs, mx, last), 10)
    ok &= check("age=99 -> last bucket",  _bucket_for_age(99, bs, mx, last), 10)
    return ok


def test_bucket_for_mileage() -> bool:
    print("\n[_bucket_for_mileage — boundaries]")
    bs, mx, last = 10_000, 100_000, 10
    ok  = check("mile=0          -> 0",    _bucket_for_mileage(0,          bs, mx, last), 0)
    ok &= check("mile=-5         -> 0",    _bucket_for_mileage(-5,         bs, mx, last), 0)
    ok &= check("mile=9999       -> 0",    _bucket_for_mileage(9_999,      bs, mx, last), 0)
    ok &= check("mile=10000      -> 1",    _bucket_for_mileage(10_000,     bs, mx, last), 1)
    ok &= check("mile=55000      -> 5",    _bucket_for_mileage(55_000,     bs, mx, last), 5)
    ok &= check("mile=99999      -> 9",    _bucket_for_mileage(99_999,     bs, mx, last), 9)
    ok &= check("mile=100000     -> last", _bucket_for_mileage(100_000,    bs, mx, last), 10)
    ok &= check("mile=1_000_000  -> last", _bucket_for_mileage(1_000_000,  bs, mx, last), 10)
    return ok


# ---------------------------------------------------------------------------
# 3. analyzer — by-age path (ground truth)
# ---------------------------------------------------------------------------

def test_analysis_by_age_ground_truth() -> bool:
    """
    Engineered Peugeot 207 dataset where we know every bucket count.

    Test date is held fixed at 2021-06-01. first_use_date controls age.

      vehicle  first_use   age  result
      ----------------------------------
        A      2021-01-01   0    P
        B      2021-01-01   0    F
        C      2020-01-01   1    P
        D      2020-01-01   1    P
        E      2020-01-01   1    PRS    (counts as pass)
        F      2018-01-01   3    F

    Bucket expectations (bucket_size_years=1, max_age=50 -> 51 buckets):
        bucket 0:  total=2, pass=1   (P, F)
        bucket 1:  total=3, pass=3   (P, P, PRS)
        bucket 3:  total=1, pass=0   (F)
        all other buckets: zero

    Also drop these "noise" records that must NOT influence the buckets:
        N1 — first_use=None        (no age)
        N2 — test_date=None        (no age)
        N3 — first_use=2022-01-01  (NEGATIVE age — must be dropped)
        N4 — non-matching make/model (PEUGEOT 308; outside (PEUGEOT,207))
    """
    print("\n[run_analysis — by-age ground truth on Peugeot 207]")
    records = [
        _record(test_id=1,  first_use=date(2021, 1, 1), result="P"),     # age 0
        _record(test_id=2,  first_use=date(2021, 1, 1), result="F"),     # age 0
        _record(test_id=3,  first_use=date(2020, 1, 1), result="P"),     # age 1
        _record(test_id=4,  first_use=date(2020, 1, 1), result="P"),     # age 1
        _record(test_id=5,  first_use=date(2020, 1, 1), result="PRS"),   # age 1
        _record(test_id=6,  first_use=date(2018, 1, 1), result="F"),     # age 3
        # noise: must not contribute to any bucket
        _record(test_id=11, first_use=None,                  result="P"),
        _record(test_id=12, first_use=date(2010, 1, 1), test_date=None, result="P"),
        _record(test_id=13, first_use=date(2022, 1, 1), result="P"),     # NEGATIVE AGE
        _record(test_id=14, make="PEUGEOT", model="308",
                            first_use=date(2018, 1, 1), result="P"),     # wrong model
    ]
    shard = Shard(records)
    q = AnalysisQuery(make="PEUGEOT", model="207", dimension="age",
                      bucket_size_years=1, max_age_years=50)

    partial = run_analysis(shard, q, worker_rank=1)

    n_buckets = q.num_buckets()
    expected_pass  = [0] * n_buckets
    expected_total = [0] * n_buckets
    # bucket 0: total=2, pass=1
    expected_total[0] = 2; expected_pass[0] = 1
    # bucket 1: total=3, pass=3
    expected_total[1] = 3; expected_pass[1] = 3
    # bucket 3: total=1, pass=0
    expected_total[3] = 1; expected_pass[3] = 0

    ok  = check("envelope has correct length pass",  len(partial.pass_counts),  n_buckets)
    ok &= check("envelope has correct length total", len(partial.total_counts), n_buckets)
    ok &= check("pass histogram matches ground truth",  partial.pass_counts,  expected_pass)
    ok &= check("total histogram matches ground truth", partial.total_counts, expected_total)

    # scanned = candidate set BEFORE the missing-date / negative-age filter,
    # i.e. all PEUGEOT 207 records: ids 1..6 + 11 + 12 + 13 = 9
    ok &= check("scanned counts the make/model candidate set", partial.scanned, 9)
    ok &= check("worker_rank stamped", partial.worker_rank, 1)
    return ok


def test_analysis_by_age_saturation() -> bool:
    print("\n[run_analysis — by-age saturation into last bucket]")
    # vehicle first used very long ago — age > max_age_years
    records = [
        _record(test_id=1, first_use=date(1900, 1, 1), result="P"),  # age 121
        _record(test_id=2, first_use=date(1950, 1, 1), result="F"),  # age 71
    ]
    shard = Shard(records)
    q = AnalysisQuery(make="PEUGEOT", model="207", dimension="age",
                      bucket_size_years=1, max_age_years=50)
    partial = run_analysis(shard, q, worker_rank=0)

    last = q.num_buckets() - 1
    ok  = check("both saturated rows in last bucket total", partial.total_counts[last], 2)
    ok &= check("one of them counted as pass",              partial.pass_counts[last],  1)
    # all other buckets must be zero
    ok &= check("no rows in non-last age buckets",
                sum(partial.total_counts[:last]), 0)
    return ok


# ---------------------------------------------------------------------------
# 4. analyzer — by-mileage path (ground truth)
# ---------------------------------------------------------------------------

def test_analysis_by_mileage_ground_truth() -> bool:
    """
    Engineered Ferrari 458 dataset for the by-mileage spec query.

    bucket_size_miles=10_000, max_mileage=300_000 -> 31 buckets.

      vehicle   mileage    result   expected bucket
      ----------------------------------------------
        A          5_000     P             0      (0..9999)
        B          9_999     F             0
        C         10_000     P             1
        D         55_000     P             5
        E         55_500     PRS           5
        F        100_000     F            10
        G            -50     P             0      (negative -> 0)
        H        500_000     F            30      (saturated)

      noise (must not contribute):
        N — wrong make/model
    """
    print("\n[run_analysis — by-mileage ground truth on Ferrari 458]")
    records = [
        _record(test_id=1, make="FERRARI", model="458", first_use=date(2014, 1, 1),
                mileage=5_000,   result="P"),
        _record(test_id=2, make="FERRARI", model="458", first_use=date(2014, 1, 1),
                mileage=9_999,   result="F"),
        _record(test_id=3, make="FERRARI", model="458", first_use=date(2014, 1, 1),
                mileage=10_000,  result="P"),
        _record(test_id=4, make="FERRARI", model="458", first_use=date(2014, 1, 1),
                mileage=55_000,  result="P"),
        _record(test_id=5, make="FERRARI", model="458", first_use=date(2014, 1, 1),
                mileage=55_500,  result="PRS"),
        _record(test_id=6, make="FERRARI", model="458", first_use=date(2014, 1, 1),
                mileage=100_000, result="F"),
        _record(test_id=7, make="FERRARI", model="458", first_use=date(2014, 1, 1),
                mileage=-50,     result="P"),
        _record(test_id=8, make="FERRARI", model="458", first_use=date(2014, 1, 1),
                mileage=500_000, result="F"),
        # noise
        _record(test_id=99, make="FERRARI", model="488",
                first_use=date(2014, 1, 1), mileage=5_000, result="P"),
    ]
    shard = Shard(records)
    q = AnalysisQuery(make="FERRARI", model="458", dimension="mileage",
                      bucket_size_miles=10_000, max_mileage=300_000)
    partial = run_analysis(shard, q, worker_rank=3)

    n_buckets = q.num_buckets()  # 31
    expected_pass  = [0] * n_buckets
    expected_total = [0] * n_buckets
    # bucket 0: A (P), B (F), G (-50, P) -> total=3, pass=2
    expected_total[0]  = 3; expected_pass[0]  = 2
    # bucket 1: C (P) -> total=1, pass=1
    expected_total[1]  = 1; expected_pass[1]  = 1
    # bucket 5: D (P), E (PRS) -> total=2, pass=2
    expected_total[5]  = 2; expected_pass[5]  = 2
    # bucket 10: F (F) -> total=1, pass=0
    expected_total[10] = 1; expected_pass[10] = 0
    # bucket 30: H (F, saturated) -> total=1, pass=0
    expected_total[30] = 1; expected_pass[30] = 0

    ok  = check("length pass",  len(partial.pass_counts),  n_buckets)
    ok &= check("length total", len(partial.total_counts), n_buckets)
    ok &= check("pass histogram",  partial.pass_counts,    expected_pass)
    ok &= check("total histogram", partial.total_counts,   expected_total)
    ok &= check("scanned = candidate set size (no model-308 row)",
                partial.scanned, 8)
    return ok


# ---------------------------------------------------------------------------
# 5. partial summability — the property MPI.SUM relies on
# ---------------------------------------------------------------------------

def test_partials_are_summable() -> bool:
    """
    Split a dataset into two shards. Sum their partials element-wise.
    Compare to a single combined shard's partial. They must agree.
    """
    print("\n[partials summable: split-and-combine == single-shard]")
    records = [
        _record(test_id=1, first_use=date(2020, 1, 1), result="P"),   # age 1
        _record(test_id=2, first_use=date(2020, 1, 1), result="F"),   # age 1
        _record(test_id=3, first_use=date(2018, 1, 1), result="PRS"), # age 3
        _record(test_id=4, first_use=date(2015, 1, 1), result="P"),   # age 6
        _record(test_id=5, first_use=date(2015, 1, 1), result="F"),   # age 6
        _record(test_id=6, first_use=date(2010, 1, 1), result="P"),   # age 11
    ]
    q = AnalysisQuery(make="PEUGEOT", model="207", dimension="age")

    shard_all = Shard(records)
    partial_all = run_analysis(shard_all, q, worker_rank=0)

    shard_a = Shard(records[:3])
    shard_b = Shard(records[3:])
    partial_a = run_analysis(shard_a, q, worker_rank=1)
    partial_b = run_analysis(shard_b, q, worker_rank=2)

    summed_pass  = [a + b for a, b in zip(partial_a.pass_counts,  partial_b.pass_counts)]
    summed_total = [a + b for a, b in zip(partial_a.total_counts, partial_b.total_counts)]

    ok  = check("summed pass matches single-shard pass",   summed_pass,  partial_all.pass_counts)
    ok &= check("summed total matches single-shard total", summed_total, partial_all.total_counts)
    ok &= check("summed scanned matches",
                partial_a.scanned + partial_b.scanned, partial_all.scanned)
    return ok


def test_partials_summable_by_mileage() -> bool:
    """Same property, mileage axis."""
    print("\n[partials summable: by-mileage path]")
    records = [
        _record(test_id=1, make="FERRARI", model="458", first_use=date(2014, 1, 1), mileage=5_000,   result="P"),
        _record(test_id=2, make="FERRARI", model="458", first_use=date(2014, 1, 1), mileage=55_000,  result="P"),
        _record(test_id=3, make="FERRARI", model="458", first_use=date(2014, 1, 1), mileage=55_500,  result="F"),
        _record(test_id=4, make="FERRARI", model="458", first_use=date(2014, 1, 1), mileage=100_000, result="P"),
        _record(test_id=5, make="FERRARI", model="458", first_use=date(2014, 1, 1), mileage=-50,     result="P"),
    ]
    q = AnalysisQuery(make="FERRARI", model="458", dimension="mileage")
    pa_all = run_analysis(Shard(records),      q, worker_rank=0)
    pa_lo  = run_analysis(Shard(records[:2]),  q, worker_rank=1)
    pa_hi  = run_analysis(Shard(records[2:]),  q, worker_rank=2)

    summed_pass  = [a + b for a, b in zip(pa_lo.pass_counts,  pa_hi.pass_counts)]
    summed_total = [a + b for a, b in zip(pa_lo.total_counts, pa_hi.total_counts)]

    ok  = check("summed pass matches",  summed_pass,  pa_all.pass_counts)
    ok &= check("summed total matches", summed_total, pa_all.total_counts)
    return ok


# ---------------------------------------------------------------------------
# 6. empty / unmatched cases
# ---------------------------------------------------------------------------

def test_analysis_unmatched_make_model_returns_zero_partial() -> bool:
    print("\n[run_analysis — unmatched (make, model) returns zero-filled partial]")
    records = [_record(test_id=1, make="FORD", model="FOCUS",
                       first_use=date(2018, 1, 1))]
    shard = Shard(records)
    q = AnalysisQuery(make="LAMBORGHINI", model="HURACAN", dimension="age")
    partial = run_analysis(shard, q, worker_rank=4)

    ok  = check("pass counts length",  len(partial.pass_counts),  q.num_buckets())
    ok &= check("total counts length", len(partial.total_counts), q.num_buckets())
    ok &= check("all pass zero",       sum(partial.pass_counts),  0)
    ok &= check("all total zero",      sum(partial.total_counts), 0)
    ok &= check("scanned zero",        partial.scanned,           0)
    ok &= check("worker_rank stamped", partial.worker_rank,       4)
    return ok


def test_analysis_empty_shard() -> bool:
    print("\n[run_analysis — empty shard returns zero-filled partial]")
    shard = Shard([])
    q = AnalysisQuery(make="PEUGEOT", model="207", dimension="age")
    partial = run_analysis(shard, q, worker_rank=0)
    ok  = check("pass length",       len(partial.pass_counts),  q.num_buckets())
    ok &= check("total length",      len(partial.total_counts), q.num_buckets())
    ok &= check("all zero",          sum(partial.total_counts), 0)
    return ok


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 64)
    print("Phase 4 verification: local engine + analyzer")
    print("=" * 64)
    groups = [
        test_run_search_metadata(),
        test_run_search_empty(),
        test_bucket_for_age(),
        test_bucket_for_mileage(),
        test_analysis_by_age_ground_truth(),
        test_analysis_by_age_saturation(),
        test_analysis_by_mileage_ground_truth(),
        test_partials_are_summable(),
        test_partials_summable_by_mileage(),
        test_analysis_unmatched_make_model_returns_zero_partial(),
        test_analysis_empty_shard(),
    ]
    all_ok = all(groups)
    print("\n" + "=" * 64)
    print(("ALL CHECKS PASSED" if all_ok else "FAILURES DETECTED") +
          f"  ({sum(groups)}/{len(groups)} groups OK)")
    print("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
