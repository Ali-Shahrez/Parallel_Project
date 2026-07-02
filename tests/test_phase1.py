"""
Phase 1 verification — exercises the data model and normalization helpers
against the spec's edge cases and against the uploaded sample data.

This is *not* yet pytest-style; it is a flat smoke test that prints what it
finds. It exists so the human can eyeball the output and confirm the model
behaves as designed before we wire it into the CSV parser in Phase 2.

Run from the project root:

    python3 -m tests.test_phase1
"""

from __future__ import annotations

import pickle
import sys
from datetime import date
from pathlib import Path

# Make the project root importable when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import (
    TestRecord,
    Vehicle,
    SearchQuery,
    AnalysisQuery,
    SearchResult,
    AnalysisPartial,
)
from src.utils import (
    norm_text,
    parse_int,
    parse_mileage,
    parse_capacity,
    parse_iso_date,
    normalize_make,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

PASS = "\033[32m PASS \033[0m"
FAIL = "\033[31m FAIL \033[0m"


def check(label: str, actual, expected) -> bool:
    ok = actual == expected
    tag = PASS if ok else FAIL
    print(f"  {tag} {label}")
    if not ok:
        print(f"        expected: {expected!r}")
        print(f"        actual:   {actual!r}")
    return ok


# ---------------------------------------------------------------------------
# 1. Normalization
# ---------------------------------------------------------------------------

def test_norm_text() -> bool:
    print("\n[norm_text]")
    ok = True
    ok &= check("uppercases & strips",         norm_text("  bmw  "),       "BMW")
    ok &= check("collapses inner whitespace",  norm_text("3   SERIES"),    "3 SERIES")
    ok &= check("handles tabs",                norm_text("FORD\tFOCUS"),   "FORD FOCUS")
    ok &= check("None -> empty string",        norm_text(None),            "")
    ok &= check("whitespace -> empty string",  norm_text("   "),           "")
    ok &= check("already-canonical pass-through", norm_text("VOLKSWAGEN"), "VOLKSWAGEN")
    ok &= check("integer input coerced (pandas inference case)", norm_text(207), "207")
    ok &= check("NaN treated as missing",        norm_text(float("nan")),    "")
    return ok


def test_parse_int() -> bool:
    print("\n[parse_int / parse_mileage / parse_capacity]")
    ok = True
    ok &= check("plain int",                   parse_int("128135"),   128135)
    ok &= check("with surrounding spaces",     parse_int("  42 "),    42)
    ok &= check("explicit positive sign",      parse_int("+5"),       5)
    ok &= check("negative allowed by default", parse_int("-1"),       -1)
    ok &= check("empty -> None",               parse_int(""),         None)
    ok &= check("None -> None",                parse_int(None),       None)
    ok &= check("garbage -> None",             parse_int("abc"),      None)
    ok &= check("decimal -> None (we are strict)", parse_int("3.14"), None)
    ok &= check("negative mileage kept",       parse_mileage("-500"), -500)
    ok &= check("capacity rejects negative",   parse_capacity("-100"), None)
    ok &= check("capacity treats 0 as None",   parse_capacity("0"),   None)
    ok &= check("capacity normal value",       parse_capacity("1998"), 1998)
    return ok


def test_parse_iso_date() -> bool:
    print("\n[parse_iso_date]")
    ok = True
    ok &= check("good date",        parse_iso_date("2020-12-31"), date(2020, 12, 31))
    ok &= check("with trailing time", parse_iso_date("2007-06-29 00:00:00"), date(2007, 6, 29))
    ok &= check("empty -> None",    parse_iso_date(""),           None)
    ok &= check("None -> None",     parse_iso_date(None),         None)
    ok &= check("bad month -> None", parse_iso_date("2020-13-01"), None)
    ok &= check("bad day -> None",  parse_iso_date("2020-02-31"), None)
    ok &= check("DD/MM/YYYY parsed as such (DfT format)",
                parse_iso_date("31/12/2020"), date(2020, 12, 31))
    ok &= check("garbage with no recognized format -> None",
                parse_iso_date("not a date"), None)
    ok &= check("future year ok (spec asks for 2055)", parse_iso_date("2055-04-01"), date(2055, 4, 1))
    return ok


def test_query_normalization() -> bool:
    print("\n[user-input normalization]")
    ok = True
    ok &= check("lowercase make from CLI",    normalize_make("bmw"),    "BMW")
    ok &= check("padded make from CLI",       normalize_make("  ford "), "FORD")
    ok &= check("empty user input -> None",   normalize_make(""),       None)
    ok &= check("None user input -> None",    normalize_make(None),     None)
    return ok


# ---------------------------------------------------------------------------
# 2. Data model construction
# ---------------------------------------------------------------------------

def test_test_record_construction() -> bool:
    print("\n[TestRecord — construction from the spec's example row]")
    # spec example:
    # 1449915597,1108091828,2020-12-31,4,NT,PRS,128135,E,BMW,3 SERIES,SILVER,PE,2996,2007-06-29
    rec = TestRecord(
        test_id=1449915597,
        vehicle_id=1108091828,
        test_date=parse_iso_date("2020-12-31"),
        test_class_id=4,
        test_type=norm_text("NT"),
        test_result=norm_text("PRS"),
        test_mileage=parse_mileage("128135"),
        postcode_area=norm_text("E"),
        make=norm_text("BMW"),
        model=norm_text("3 SERIES"),
        colour=norm_text("SILVER"),
        fuel_type=norm_text("PE"),
        cylinder_capacity=parse_capacity("2996"),
        first_use_date=parse_iso_date("2007-06-29"),
    )
    ok = True
    ok &= check("test_id round-trips",        rec.test_id,           1449915597)
    ok &= check("make canonicalized",         rec.make,              "BMW")
    ok &= check("model canonicalized",        rec.model,             "3 SERIES")
    ok &= check("PRS counts as pass",         rec.passed(),          True)
    ok &= check("first_use_year derived",     rec.first_use_year,    2007)
    ok &= check("age_at_test in years",       rec.age_at_test_years, 13)
    return ok


def test_negative_mileage_record() -> bool:
    print("\n[TestRecord — required edge cases]")
    neg = TestRecord(
        test_id=1, vehicle_id=1,
        test_date=date(2021, 1, 1), test_class_id=4,
        test_type="NT", test_result="F", test_mileage=-5,
        postcode_area="X", make="TEST", model="X", colour="BLACK",
        fuel_type="PE", cylinder_capacity=1000,
        first_use_date=date(2020, 1, 1),
    )
    ok = True
    ok &= check("negative mileage preserved", neg.test_mileage, -5)
    ok &= check("F is not a pass",            neg.passed(),     False)

    future = TestRecord(
        test_id=2, vehicle_id=2,
        test_date=date(2021, 1, 1), test_class_id=4,
        test_type="NT", test_result="P", test_mileage=1000,
        postcode_area="X", make="TEST", model="X", colour="BLACK",
        fuel_type="PE", cylinder_capacity=1000,
        first_use_date=date(2055, 1, 1),
    )
    ok &= check("future first_use_year handled", future.first_use_year, 2055)
    ok &= check("age can be negative",           future.age_at_test_years, -34)

    missing = TestRecord(
        test_id=3, vehicle_id=3,
        test_date=None, test_class_id=4,
        test_type="NT", test_result="P", test_mileage=0,
        postcode_area="", make="X", model="Y", colour="",
        fuel_type="", cylinder_capacity=None,
        first_use_date=None,
    )
    ok &= check("missing dates -> age is None", missing.age_at_test_years, None)
    return ok


# ---------------------------------------------------------------------------
# 3. Pickle round-trip (MPI transport requires this)
# ---------------------------------------------------------------------------

def test_pickle_round_trip() -> bool:
    print("\n[pickle round-trip — required for mpi4py bcast/gather]")
    rec = TestRecord(
        test_id=42, vehicle_id=7, test_date=date(2021, 1, 1),
        test_class_id=4, test_type="NT", test_result="P",
        test_mileage=12345, postcode_area="B",
        make="BMW", model="3 SERIES", colour="SILVER", fuel_type="PE",
        cylinder_capacity=2996, first_use_date=date(2007, 6, 29),
    )
    restored = pickle.loads(pickle.dumps(rec))
    ok = check("TestRecord round-trips", restored, rec)

    q = SearchQuery(make="VOLKSWAGEN", mileage_min=100_000, mileage_max=120_000)
    ok &= check("SearchQuery round-trips", pickle.loads(pickle.dumps(q)), q)

    aq = AnalysisQuery(make="PEUGEOT", model="207", dimension="age")
    ok &= check("AnalysisQuery round-trips", pickle.loads(pickle.dumps(aq)), aq)

    sr = SearchResult(worker_rank=2, rows=[rec], scanned=100, elapsed_ms=1.2)
    ok &= check("SearchResult round-trips", pickle.loads(pickle.dumps(sr)), sr)

    ap = AnalysisPartial(worker_rank=2, pass_counts=[1, 0, 3], total_counts=[1, 0, 5])
    ok &= check("AnalysisPartial round-trips", pickle.loads(pickle.dumps(ap)), ap)

    return ok


# ---------------------------------------------------------------------------
# 4. Query helpers
# ---------------------------------------------------------------------------

def test_query_helpers() -> bool:
    print("\n[query helpers]")
    ok = True
    ok &= check("empty query detected",
                SearchQuery().is_empty(), True)
    ok &= check("non-empty query detected",
                SearchQuery(make="BMW").is_empty(), False)

    q = SearchQuery(make="BMW", model="3 SERIES", mileage_min=10000)
    desc = q.describe()
    ok &= check("describe() mentions make",   "make=BMW" in desc,                True)
    ok &= check("describe() mentions model",  "model=3 SERIES" in desc,          True)
    ok &= check("describe() mentions range",  "mileage∈[10000, +inf]" in desc,   True)

    aq_age = AnalysisQuery(make="PEUGEOT", model="207", dimension="age",
                           bucket_size_years=1, max_age_years=50)
    ok &= check("age histogram has 51 buckets", aq_age.num_buckets(), 51)

    aq_mile = AnalysisQuery(make="FERRARI", model="458", dimension="mileage",
                            bucket_size_miles=10_000, max_mileage=300_000)
    ok &= check("mileage histogram has 31 buckets", aq_mile.num_buckets(), 31)
    return ok


# ---------------------------------------------------------------------------
# 5. Sample-data shape (sanity check that the schema matches)
# ---------------------------------------------------------------------------

def test_sample_data_shape() -> bool:
    """
    Read the uploaded sample (xlsx) and synthesize one TestRecord per row
    using only the helpers from Phase 1. Confirms the schema we built the
    model around is the schema the data actually has.
    """
    print("\n[sample data — schema sanity check]")
    sample_path = Path(__file__).resolve().parent.parent / "sample_data.xlsx"
    if not sample_path.exists():
        print(f"  (skipped — {sample_path} not present)")
        return True
    try:
        import pandas as pd  # only needed for this smoke test
    except ImportError:
        print("  (skipped — pandas not installed)")
        return True

    df = pd.read_excel(sample_path)
    expected_cols = [
        "test_id", "vehicle_id", "test_date", "test_class_id", "test_type",
        "test_result", "test_mileage", "postcode_area", "make", "model",
        "colour", "fuel_type", "cylinder_capacity", "first_use_date",
    ]
    ok = check("column ordering matches spec", list(df.columns), expected_cols)

    records: list[TestRecord] = []
    for row in df.itertuples(index=False):
        rec = TestRecord(
            test_id=int(row.test_id),
            vehicle_id=int(row.vehicle_id),
            test_date=row.test_date.date() if row.test_date is not None else None,
            test_class_id=int(row.test_class_id),
            test_type=norm_text(row.test_type),
            test_result=norm_text(row.test_result),
            test_mileage=int(row.test_mileage),
            postcode_area=norm_text(row.postcode_area),
            make=norm_text(row.make),
            model=norm_text(row.model),
            colour=norm_text(row.colour),
            fuel_type=norm_text(row.fuel_type),
            cylinder_capacity=parse_capacity(str(row.cylinder_capacity)),
            first_use_date=row.first_use_date.date() if row.first_use_date is not None else None,
        )
        records.append(rec)

    ok &= check(f"built {len(records)} TestRecords from sample", len(records), len(df))
    ok &= check("first row make is normalized", records[0].make, "VOLKSWAGEN")
    ok &= check("a 3 SERIES row exists",
                any(r.make == "BMW" and r.model == "3 SERIES" for r in records), True)
    return ok


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 64)
    print("Phase 1 verification: models + normalization")
    print("=" * 64)

    results = [
        test_norm_text(),
        test_parse_int(),
        test_parse_iso_date(),
        test_query_normalization(),
        test_test_record_construction(),
        test_negative_mileage_record(),
        test_pickle_round_trip(),
        test_query_helpers(),
        test_sample_data_shape(),
    ]
    all_ok = all(results)
    print("\n" + "=" * 64)
    print(("ALL CHECKS PASSED" if all_ok else "FAILURES DETECTED") +
          f"  ({sum(results)}/{len(results)} groups OK)")
    print("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
