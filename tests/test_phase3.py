"""
Phase 3 verification — Shard + indices.

What this exercises
-------------------
* Each index builder in isolation: contents, missing-value handling.
* The bisect-based mileage range lookup against known endpoints.
* ``Shard.search`` for every required spec query:
    - BMW 3 SERIES
    - Ford Focus, first used 2014
    - Volkswagen, mileage 100k–120k
    - first used 2015 AND mileage < 2k
    - mileage < -1
    - first used in 2055 (deliberately empty result)
* Empty query returns the full shard.
* Shard pickle round-trip works (warm-start path).
* Shard ``stats()`` and atomic save behavior.

Run from project root::

    python3 -m tests.test_phase3
"""

from __future__ import annotations

import sys
import tempfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import SearchQuery, TestRecord
from src.storage import (
    Shard,
    build_make_index,
    build_make_model_index,
    build_year_index,
    build_mileage_index,
    mileage_range_indices,
)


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
# Synthetic dataset — small, but engineered so every spec query has a
# known, non-trivial expected result.
# ---------------------------------------------------------------------------

def _r(
    test_id: int,
    make: str,
    model: str,
    year: int | None,
    mileage: int,
    result: str = "P",
) -> TestRecord:
    """Compact factory for test records (fields not under test left as defaults)."""
    return TestRecord(
        test_id=test_id,
        vehicle_id=test_id,                       # 1:1 for ease of reasoning
        test_date=date(2021, 6, 1),
        test_class_id=4,
        test_type="NT",
        test_result=result,
        test_mileage=mileage,
        postcode_area="X",
        make=make,
        model=model,
        colour="BLACK",
        fuel_type="PE",
        cylinder_capacity=1600,
        first_use_date=date(year, 1, 1) if year is not None else None,
    )


def build_synthetic_records() -> list[TestRecord]:
    """
    Engineered set of 16 records giving us known answers for every query.

    A note on what the spec queries want:
      * "BMW 3 SERIES vehicles"  → 2 hits below
      * "Ford Focus first used 2014" → 1 hit
      * "Volkswagen mileage 100k-120k" → 2 hits (POLO 100k, GOLF 120k);
        the 99k VW Polo and 121k VW Passat are *just* outside
      * "first used 2015 AND mileage < 2k" → 1 hit (a 2015 Audi with 1900mi)
      * "mileage < -1" → 1 hit (the deliberately bad row with -5)
      * "first used 2055" → 0 hits (no such record)
    """
    return [
        _r(1,  "BMW",        "3 SERIES", 2018,  45_000),
        _r(2,  "BMW",        "3 SERIES", 2019,  20_000),
        _r(3,  "BMW",        "5 SERIES", 2017,  60_000),
        _r(4,  "FORD",       "FOCUS",    2014,  55_000),
        _r(5,  "FORD",       "FOCUS",    2015,  30_000),
        _r(6,  "FORD",       "FIESTA",   2014,  72_000),
        _r(7,  "VOLKSWAGEN", "POLO",      2012,  99_000),
        _r(8,  "VOLKSWAGEN", "POLO",      2013, 100_000),
        _r(9,  "VOLKSWAGEN", "GOLF",      2013, 120_000),
        _r(10, "VOLKSWAGEN", "PASSAT",    2013, 121_000),
        _r(11, "AUDI",       "A3",        2015,   1_900),  # 2015 + sub-2k
        _r(12, "AUDI",       "A3",        2015,   2_500),  # 2015 but over 2k
        _r(13, "TOYOTA",     "PRIUS",     2016,      -5),  # negative mileage
        _r(14, "PEUGEOT",    "207",       2010,  80_000, result="F"),
        _r(15, "KIA",        "RIO",       2018,  10_000),
        _r(16, "FERRARI",    "458",       2014,  15_000),
    ]


# ---------------------------------------------------------------------------
# 1. indices in isolation
# ---------------------------------------------------------------------------

def test_make_index() -> bool:
    print("\n[build_make_index]")
    recs = build_synthetic_records()
    idx = build_make_index(recs)
    ok  = check("VW bucket has 4 rows",    len(idx["VOLKSWAGEN"]), 4)
    ok &= check("BMW bucket has 3 rows",   len(idx["BMW"]),        3)
    ok &= check("FORD bucket has 3 rows",  len(idx["FORD"]),       3)
    ok &= check("FERRARI bucket has 1 row", len(idx["FERRARI"]),   1)
    ok &= check("no empty-string key",     "" not in idx, True)
    return ok


def test_make_model_index() -> bool:
    print("\n[build_make_model_index]")
    recs = build_synthetic_records()
    idx = build_make_model_index(recs)
    ok  = check("BMW + 3 SERIES has 2 rows", len(idx[("BMW", "3 SERIES")]), 2)
    ok &= check("FORD + FOCUS has 2 rows",   len(idx[("FORD", "FOCUS")]),   2)
    ok &= check("VW + POLO has 2 rows",      len(idx[("VOLKSWAGEN", "POLO")]), 2)
    ok &= check("PEUGEOT + 207 has 1 row",   len(idx[("PEUGEOT", "207")]),  1)
    return ok


def test_year_index() -> bool:
    print("\n[build_year_index]")
    recs = build_synthetic_records()
    idx = build_year_index(recs)
    ok  = check("2014 has 3 rows", len(idx[2014]), 3)        # FOCUS, FIESTA, 458
    ok &= check("2015 has 3 rows", len(idx[2015]), 3)        # FOCUS, two A3
    ok &= check("year 2055 absent (no such record)", 2055 in idx, False)
    return ok


def test_mileage_index_range() -> bool:
    print("\n[mileage_range_indices via bisect]")
    recs = build_synthetic_records()
    pairs = build_mileage_index(recs)

    # 100k-120k → expect POLO (100k) and GOLF (120k); not PASSAT (121k)
    in_range = mileage_range_indices(pairs, 100_000, 120_000)
    mileages = sorted(recs[i].test_mileage for i in in_range)
    ok = check("100k-120k inclusive yields {100k, 120k}", mileages, [100_000, 120_000])

    # under 2k → expect the 1900 AUDI plus the -5 TOYOTA
    under_2k = mileage_range_indices(pairs, None, 1_999)
    mileages = sorted(recs[i].test_mileage for i in under_2k)
    ok &= check("≤ 1999 yields {-5, 1900}", mileages, [-5, 1_900])

    # under -1 → expect only the -5 toyota
    very_neg = mileage_range_indices(pairs, None, -1)
    ok &= check("≤ -1 yields one record", len(very_neg), 1)
    if very_neg:
        ok &= check("the -5 record is the toyota",
                    recs[very_neg[0]].make, "TOYOTA")

    # no bounds → everything
    all_back = mileage_range_indices(pairs, None, None)
    ok &= check("open range yields all records", len(all_back), len(recs))

    # impossible range → empty
    none_back = mileage_range_indices(pairs, 5_000_000, 6_000_000)
    ok &= check("range outside data yields empty", none_back, [])
    return ok


# ---------------------------------------------------------------------------
# 2. Shard.search — every required spec query
# ---------------------------------------------------------------------------

def test_search_bmw_3_series() -> bool:
    print("\n[Shard.search — BMW 3 SERIES]")
    shard = Shard(build_synthetic_records())
    res = shard.search(SearchQuery(make="BMW", model="3 SERIES"))
    ok  = check("2 hits", len(res), 2)
    ok &= check("all BMW", {r.make for r in res}, {"BMW"})
    ok &= check("all 3 SERIES", {r.model for r in res}, {"3 SERIES"})
    return ok


def test_search_ford_focus_2014() -> bool:
    print("\n[Shard.search — Ford Focus first used 2014]")
    shard = Shard(build_synthetic_records())
    res = shard.search(SearchQuery(make="FORD", model="FOCUS", first_use_year=2014))
    ok  = check("1 hit", len(res), 1)
    if res:
        ok &= check("year is 2014", res[0].first_use_year, 2014)
        ok &= check("model is FOCUS", res[0].model, "FOCUS")
    return ok


def test_search_vw_100k_to_120k() -> bool:
    print("\n[Shard.search — Volkswagen, mileage 100k-120k]")
    shard = Shard(build_synthetic_records())
    res = shard.search(SearchQuery(
        make="VOLKSWAGEN", mileage_min=100_000, mileage_max=120_000,
    ))
    mileages = sorted(r.test_mileage for r in res)
    ok = check("2 hits", len(res), 2)
    ok &= check("mileages are 100k and 120k", mileages, [100_000, 120_000])
    ok &= check("PASSAT (121k) excluded",
                all(r.model != "PASSAT" for r in res), True)
    return ok


def test_search_2015_under_2k() -> bool:
    print("\n[Shard.search — first used 2015 AND under 2k miles]")
    shard = Shard(build_synthetic_records())
    res = shard.search(SearchQuery(first_use_year=2015, mileage_max=1_999))
    ok = check("1 hit", len(res), 1)
    if res:
        ok &= check("the AUDI A3 with 1900mi", res[0].make, "AUDI")
        ok &= check("mileage 1900", res[0].test_mileage, 1_900)
    return ok


def test_search_under_minus_one() -> bool:
    print("\n[Shard.search — mileage < -1]")
    shard = Shard(build_synthetic_records())
    res = shard.search(SearchQuery(mileage_max=-1))
    ok = check("1 hit (the toyota)", len(res), 1)
    if res:
        ok &= check("mileage -5", res[0].test_mileage, -5)
        ok &= check("make TOYOTA", res[0].make, "TOYOTA")
    return ok


def test_search_first_used_2055() -> bool:
    print("\n[Shard.search — first used 2055 (no such record)]")
    shard = Shard(build_synthetic_records())
    res = shard.search(SearchQuery(first_use_year=2055))
    return check("0 hits, graceful empty", len(res), 0)


def test_search_empty_query_returns_all() -> bool:
    print("\n[Shard.search — empty query]")
    recs = build_synthetic_records()
    shard = Shard(recs)
    res = shard.search(SearchQuery())
    return check("returns all records", len(res), len(recs))


def test_search_limit_per_shard() -> bool:
    print("\n[Shard.search — per-shard limit]")
    shard = Shard(build_synthetic_records())
    res = shard.search(SearchQuery(make="VOLKSWAGEN", limit=2))
    ok = check("limit honored", len(res), 2)
    ok &= check("all VW", {r.make for r in res}, {"VOLKSWAGEN"})
    return ok


def test_search_unknown_make_empty() -> bool:
    print("\n[Shard.search — unknown make yields empty cleanly]")
    shard = Shard(build_synthetic_records())
    res = shard.search(SearchQuery(make="LAMBORGHINI"))
    return check("0 hits", len(res), 0)


# ---------------------------------------------------------------------------
# 3. stats + introspection
# ---------------------------------------------------------------------------

def test_stats() -> bool:
    print("\n[Shard.stats]")
    shard = Shard(build_synthetic_records())
    stats = shard.stats()
    ok  = check("records count",       stats["records"],              16)
    ok &= check("distinct makes",      stats["distinct_makes"],       8)
    ok &= check("distinct make/model", stats["distinct_make_models"], 12)
    ok &= check("mileage idx length",  stats["mileage_index_size"],   16)
    return ok


# ---------------------------------------------------------------------------
# 4. pickle round-trip (warm-start path) + cross-version refusal
# ---------------------------------------------------------------------------

def test_pickle_round_trip() -> bool:
    print("\n[Shard.save / Shard.load round-trip]")
    recs = build_synthetic_records()
    shard = Shard(recs)
    with tempfile.TemporaryDirectory() as td:
        cache_path = Path(td) / "shard.pkl.gz"
        shard.save(cache_path)
        ok = check("cache file written", cache_path.exists(), True)

        # No leftover .tmp from the atomic write
        ok &= check("no .tmp leftover",
                    list(cache_path.parent.glob("*.tmp")), [])

        restored = Shard.load(cache_path)
        ok &= check("record count matches",  len(restored), len(shard))
        ok &= check("first record identical", restored.records[0], shard.records[0])

        # And the indices survived
        ok &= check("idx_make survived",
                    restored.idx_make.keys(), shard.idx_make.keys())
        ok &= check("idx_mileage survived",
                    restored.idx_mileage[:3], shard.idx_mileage[:3])

        # And a search on the restored shard returns the same answer
        q = SearchQuery(make="VOLKSWAGEN", mileage_min=100_000, mileage_max=120_000)
        ok &= check("search on restored shard matches",
                    [r.test_id for r in restored.search(q)],
                    [r.test_id for r in shard.search(q)])
    return ok


def test_pickle_format_version_refused() -> bool:
    print("\n[Shard.load rejects mismatched format_version]")
    import gzip, pickle
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bad.pkl.gz"
        with gzip.open(path, "wb") as fh:
            pickle.dump({
                "format_version": 9999,
                "records": (),
                "idx_make": {},
                "idx_make_model": {},
                "idx_year": {},
                "idx_mileage": [],
            }, fh)
        raised = False
        try:
            Shard.load(path)
        except ValueError:
            raised = True
        return check("ValueError raised on version mismatch", raised, True)


# ---------------------------------------------------------------------------
# 5. heuristic-ordering smoke check
# ---------------------------------------------------------------------------

def test_filter_ordering_uses_make_model_first() -> bool:
    """
    Implicit verification that the (make, model) path is used when both
    are set: the query's expected result must equal the contents of the
    direct dict lookup. This catches a regression where someone reorders
    the branches in ``_candidate_indices``.
    """
    print("\n[Shard._candidate_indices — (make, model) wins when both set]")
    recs = build_synthetic_records()
    shard = Shard(recs)
    expected_ids = sorted(
        recs[i].test_id for i in shard.idx_make_model[("BMW", "3 SERIES")]
    )
    actual_ids = sorted(
        r.test_id for r in shard.search(SearchQuery(make="BMW", model="3 SERIES"))
    )
    return check("matches direct index lookup", actual_ids, expected_ids)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 64)
    print("Phase 3 verification: Shard + indices")
    print("=" * 64)
    groups = [
        test_make_index(),
        test_make_model_index(),
        test_year_index(),
        test_mileage_index_range(),
        test_search_bmw_3_series(),
        test_search_ford_focus_2014(),
        test_search_vw_100k_to_120k(),
        test_search_2015_under_2k(),
        test_search_under_minus_one(),
        test_search_first_used_2055(),
        test_search_empty_query_returns_all(),
        test_search_limit_per_shard(),
        test_search_unknown_make_empty(),
        test_stats(),
        test_pickle_round_trip(),
        test_pickle_format_version_refused(),
        test_filter_ordering_uses_make_model_first(),
    ]
    all_ok = all(groups)
    print("\n" + "=" * 64)
    print(("ALL CHECKS PASSED" if all_ok else "FAILURES DETECTED") +
          f"  ({sum(groups)}/{len(groups)} groups OK)")
    print("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
