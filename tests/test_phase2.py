"""
Phase 2 verification — CSV parser and file discovery.

Targets every behavior the spec calls out explicitly:

* the example row from the spec is parsed correctly
* quoted commas in make/model are handled
* backslash-escaped quotes are handled
* malformed rows are skipped, not crashed on
* a row count limit caps ingestion
* progress callback fires at the spec's cadence (every 1000 rows + boundaries)
* the vehicle interning cache reuses entries across multiple tests
* the header validator rejects mismatched files
* file discovery returns sorted CSV paths and excludes failure-items files

Plus an end-to-end pass over the uploaded ``sample_data.xlsx`` (converted on
the fly to CSV) to confirm the parser works on real-shape data.

Run from project root::

    python3 -m tests.test_phase2
"""

from __future__ import annotations

import io
import sys
import tempfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io import (
    parse_csv_file,
    discover_csv_files,
    CsvSchemaError,
    EXPECTED_COLUMNS,
)
from src.io.csv_parser import _build_record  # internal helper, tested directly


# ---------------------------------------------------------------------------
# colored output
# ---------------------------------------------------------------------------

PASS = "\033[32m PASS \033[0m"
FAIL = "\033[31m FAIL \033[0m"


def check(label: str, actual, expected) -> bool:
    ok = actual == expected
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        print(f"        expected: {expected!r}")
        print(f"        actual:   {actual!r}")
    return ok


def write_csv(content: str) -> Path:
    """Write a CSV body to a temp file and return its path."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8", newline="",
    )
    tmp.write(content)
    tmp.close()
    return Path(tmp.name)


HEADER = ",".join(EXPECTED_COLUMNS) + "\n"


# ---------------------------------------------------------------------------
# 1. spec example row
# ---------------------------------------------------------------------------

def test_spec_example_row() -> bool:
    print("\n[spec example row]")
    body = HEADER + (
        "1449915597,1108091828,2020-12-31,4,NT,PRS,128135,E,BMW,3 SERIES,"
        "SILVER,PE,2996,2007-06-29\n"
    )
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()

    ok = check("exactly one record produced", len(records), 1)
    if not records:
        return False
    r = records[0]
    ok &= check("test_id",           r.test_id,            1449915597)
    ok &= check("vehicle_id",        r.vehicle_id,         1108091828)
    ok &= check("test_date",         r.test_date,          date(2020, 12, 31))
    ok &= check("test_class_id",     r.test_class_id,      4)
    ok &= check("test_type",         r.test_type,          "NT")
    ok &= check("test_result",       r.test_result,        "PRS")
    ok &= check("test_mileage",      r.test_mileage,       128135)
    ok &= check("postcode_area",     r.postcode_area,      "E")
    ok &= check("make",              r.make,               "BMW")
    ok &= check("model",             r.model,              "3 SERIES")
    ok &= check("colour",            r.colour,             "SILVER")
    ok &= check("fuel_type",         r.fuel_type,          "PE")
    ok &= check("cylinder_capacity", r.cylinder_capacity,  2996)
    ok &= check("first_use_date",    r.first_use_date,     date(2007, 6, 29))
    ok &= check("passed() is True (PRS counts as pass)", r.passed(), True)
    return ok


# ---------------------------------------------------------------------------
# 2. quoting & escape rules from the spec
# ---------------------------------------------------------------------------

def test_quoted_comma_in_field() -> bool:
    print("\n[quoted comma in model field]")
    # Make has comma -> wrapped in quotes per spec.
    body = HEADER + (
        '1,2,2021-01-01,4,NT,P,1000,X,"3, COMPACT",FOCUS,RED,PE,1600,2010-01-01\n'
    )
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()

    ok = check("row produced", len(records), 1)
    if records:
        ok &= check("comma preserved in field",      records[0].make,  "3, COMPACT")
        ok &= check("subsequent field still right",  records[0].model, "FOCUS")
    return ok


def test_backslash_escaped_quote() -> bool:
    print("\n[backslash-escaped quote inside quoted field]")
    # Spec: 'Some values contain quotation marks, and these have been
    # escaped with a backslash.'
    body = HEADER + (
        '1,2,2021-01-01,4,NT,P,1000,X,"FOO\\"BAR",FOCUS,RED,PE,1600,2010-01-01\n'
    )
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()

    ok = check("row produced", len(records), 1)
    if records:
        ok &= check('quote preserved in field', records[0].make, 'FOO"BAR')
    return ok


def test_doubled_quote_also_works() -> bool:
    print("\n[doubled-quote convention (standard RFC 4180) also accepted]")
    body = HEADER + (
        '1,2,2021-01-01,4,NT,P,1000,X,"FOO""BAR",FOCUS,RED,PE,1600,2010-01-01\n'
    )
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()
    ok = check("row produced", len(records), 1)
    if records:
        ok &= check('quote preserved', records[0].make, 'FOO"BAR')
    return ok


# ---------------------------------------------------------------------------
# 3. malformed-row tolerance
# ---------------------------------------------------------------------------

def test_skips_short_row() -> bool:
    print("\n[skips row with too few columns]")
    good = "1,1,2021-01-01,4,NT,P,1000,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01\n"
    short = "2,2,2021-01-01,4,NT,P,1000,X,BMW\n"  # only 9 fields
    body = HEADER + good + short + good.replace(",1,", ",3,")
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()
    ok = check("two valid records emitted, short row skipped", len(records), 2)
    if records:
        ok &= check("ids of survivors",
                    sorted(r.test_id for r in records), [1, 1])  # both test_id=1 since we reused
    return ok


def test_skips_long_row() -> bool:
    print("\n[skips row with too many columns]")
    body = HEADER + "1,1,2021-01-01,4,NT,P,1000,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01,EXTRA\n"
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()
    return check("no records emitted from malformed row", len(records), 0)


def test_skips_garbage_ids() -> bool:
    print("\n[skips row with un-parseable required ids]")
    body = HEADER + (
        "abc,1,2021-01-01,4,NT,P,1000,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01\n"
        "1,xyz,2021-01-01,4,NT,P,1000,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01\n"
        "1,1,2021-01-01,4,NT,P,1000,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01\n"
    )
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()
    return check("only one well-formed row survives", len(records), 1)


def test_empty_lines_ignored() -> bool:
    print("\n[empty lines silently ignored]")
    body = HEADER + (
        "\n"
        "1,1,2021-01-01,4,NT,P,1000,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01\n"
        "\n"
    )
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()
    return check("one record from a body with blank lines", len(records), 1)


# ---------------------------------------------------------------------------
# 4. spec edge cases (negative mileage, year 2055, empty optional fields)
# ---------------------------------------------------------------------------

def test_negative_mileage_preserved() -> bool:
    print("\n[negative mileage row (required spec query)]")
    body = HEADER + "1,1,2021-01-01,4,NT,F,-5,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01\n"
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()
    ok = check("row preserved", len(records), 1)
    if records:
        ok &= check("mileage is -5", records[0].test_mileage, -5)
    return ok


def test_future_first_use_year() -> bool:
    print("\n[first_use_date year 2055 (required spec query)]")
    body = HEADER + "1,1,2021-01-01,4,NT,P,1000,X,FORD,FOCUS,RED,PE,1600,2055-04-01\n"
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()
    ok = check("row preserved", len(records), 1)
    if records:
        ok &= check("first_use_year is 2055", records[0].first_use_year, 2055)
    return ok


def test_blank_optional_fields() -> bool:
    print("\n[blank cylinder_capacity / dates / mileage]")
    body = HEADER + "1,1,,4,NT,P,,X,FORD,FOCUS,RED,PE,,\n"
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()
    ok = check("row preserved", len(records), 1)
    if records:
        r = records[0]
        ok &= check("test_date None",       r.test_date,          None)
        ok &= check("cylinder None",        r.cylinder_capacity,  None)
        ok &= check("first_use None",       r.first_use_date,     None)
        ok &= check("mileage defaulted 0",  r.test_mileage,       0)
    return ok


# ---------------------------------------------------------------------------
# 5. limit enforcement
# ---------------------------------------------------------------------------

def test_row_limit() -> bool:
    print("\n[--limit-per-file caps input rows]")
    n_rows = 10
    body = HEADER + "".join(
        f"{i},{i},2021-01-01,4,NT,P,1000,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01\n"
        for i in range(1, n_rows + 1)
    )
    path = write_csv(body)
    try:
        records_full = list(parse_csv_file(path))
        records_capped = list(parse_csv_file(path, limit=3))
    finally:
        path.unlink()
    ok = check("uncapped run yields all rows", len(records_full), n_rows)
    ok &= check("capped run yields exactly 3 rows", len(records_capped), 3)
    return ok


# ---------------------------------------------------------------------------
# 6. progress callback
# ---------------------------------------------------------------------------

def test_progress_callback() -> bool:
    print("\n[progress callback: START/END + every-N rows]")
    n_rows = 25
    body = HEADER + "".join(
        f"{i},{i},2021-01-01,4,NT,P,1000,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01\n"
        for i in range(1, n_rows + 1)
    )
    path = write_csv(body)
    captured: list[str] = []
    try:
        # progress_every=10 -> rows 10 and 20 trigger; START + END frame it
        list(parse_csv_file(path, progress_every=10, on_progress=captured.append))
    finally:
        path.unlink()
    ok = check("first message is START",  captured[0].startswith("START "),   True)
    ok &= check("last message is END",    captured[-1].startswith("END "),    True)
    interior = [m for m in captured if not (m.startswith("START") or m.startswith("END"))]
    ok &= check("two progress lines at rows 10 and 20", len(interior), 2)
    ok &= check("progress mentions row count", "read=10" in interior[0], True)
    return ok


# ---------------------------------------------------------------------------
# 7. vehicle interning cache
# ---------------------------------------------------------------------------

def test_vehicle_interning() -> bool:
    print("\n[vehicle interning cache reused across repeat vehicle_id]")
    # Same vehicle (id=42) tested three times in this file. The cache
    # should reuse the Vehicle instance built on the first sighting.
    body = HEADER + (
        "1,42,2021-01-01,4,NT,P,1000,X,FORD,FOCUS,RED,PE,1600,2014-06-01\n"
        "2,42,2021-06-15,4,RT,P,2000,X,FORD,FOCUS,RED,PE,1600,2014-06-01\n"
        "3,42,2021-12-30,4,NT,F,3000,X,FORD,FOCUS,RED,PE,1600,2014-06-01\n"
    )
    path = write_csv(body)
    captured: list[str] = []
    try:
        records = list(parse_csv_file(path, on_progress=captured.append))
    finally:
        path.unlink()

    ok = check("three records emitted", len(records), 3)
    ok &= check("END line reports unique_vehicles=1",
                "unique_vehicles=1" in captured[-1], True)
    if len(records) == 3:
        # Identity check on the make string — interned vehicles share field
        # references, so the make string on rec[0] is the same Python object
        # as on rec[1] and rec[2].
        ok &= check("interned make is shared",
                    records[0].make is records[1].make is records[2].make, True)
    return ok


# ---------------------------------------------------------------------------
# 8. header validation
# ---------------------------------------------------------------------------

def test_bad_header_raises() -> bool:
    print("\n[header mismatch raises CsvSchemaError]")
    body = "not,the,right,header\n1,2,3,4\n"
    path = write_csv(body)
    raised = False
    try:
        list(parse_csv_file(path))
    except CsvSchemaError:
        raised = True
    finally:
        path.unlink()
    return check("CsvSchemaError raised on bad header", raised, True)


def test_empty_file_raises() -> bool:
    print("\n[empty file raises CsvSchemaError]")
    path = write_csv("")
    raised = False
    try:
        list(parse_csv_file(path))
    except CsvSchemaError:
        raised = True
    finally:
        path.unlink()
    return check("CsvSchemaError raised on empty file", raised, True)


def test_header_case_insensitive() -> bool:
    print("\n[header tolerant of case + whitespace]")
    body = (
        "TEST_ID, vehicle_id, TEST_DATE, test_class_id, test_type, "
        "test_result, test_mileage, postcode_area, make, model, "
        "colour, fuel_type, cylinder_capacity, first_use_date\n"
        "1,1,2021-01-01,4,NT,P,1000,X,BMW,3 SERIES,SILVER,PE,2000,2010-01-01\n"
    )
    path = write_csv(body)
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()
    return check("one record from case-mangled header", len(records), 1)


# ---------------------------------------------------------------------------
# 9. file discovery
# ---------------------------------------------------------------------------

def test_file_discovery() -> bool:
    print("\n[file discovery: lists CSVs, filters failure-items, sorted]")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "dft_test_result_2021_a.csv").touch()
        (root / "dft_test_result_2021_b.csv").touch()
        (root / "dft_test_item_2021.csv").touch()        # should be excluded
        (root / "test_failure_dump.csv").touch()         # should be excluded
        (root / "README.md").touch()                     # not a CSV
        (root / "subdir").mkdir()
        (root / "subdir" / "ignored.csv").touch()        # not recursive

        found = discover_csv_files(root)
        names = [p.name for p in found]
        ok = check("only result files returned",
                   names,
                   ["dft_test_result_2021_a.csv", "dft_test_result_2021_b.csv"])
        ok &= check("sorted lexicographically",
                    names == sorted(names), True)
    return ok


def test_file_discovery_missing_dir() -> bool:
    print("\n[file discovery: missing directory returns empty list]")
    return check("missing dir -> []", discover_csv_files(Path("/no/such/dir")), [])


# ---------------------------------------------------------------------------
# 10. end-to-end on uploaded sample data
# ---------------------------------------------------------------------------

def test_sample_data_end_to_end() -> bool:
    print("\n[end-to-end: parse the uploaded sample_data]")
    sample_path = Path(__file__).resolve().parent.parent / "sample_data.xlsx"
    if not sample_path.exists():
        print("  (skipped — sample_data.xlsx not present)")
        return True
    try:
        import pandas as pd
    except ImportError:
        print("  (skipped — pandas not installed)")
        return True

    df = pd.read_excel(sample_path)

    # Materialize the sample as CSV in the spec's expected format.
    buf = io.StringIO()
    buf.write(",".join(EXPECTED_COLUMNS) + "\n")
    for row in df.itertuples(index=False):
        def fmt(v):
            if v is None:
                return ""
            if isinstance(v, float) and v != v:  # NaN
                return ""
            return str(v).split(" ")[0] if hasattr(v, "year") else str(v)
        # date columns
        td = row.test_date
        fud = row.first_use_date
        td_s = td.strftime("%Y-%m-%d") if hasattr(td, "strftime") else ""
        fud_s = fud.strftime("%Y-%m-%d") if hasattr(fud, "strftime") else ""

        # quote model if it contains commas (it doesn't in this sample,
        # but the parser should still cope when present elsewhere)
        model = str(row.model)
        if "," in model or '"' in model:
            model = '"' + model.replace('"', '\\"') + '"'

        buf.write(
            f"{row.test_id},{row.vehicle_id},{td_s},{row.test_class_id},"
            f"{row.test_type},{row.test_result},{row.test_mileage},"
            f"{row.postcode_area},{row.make},{model},{row.colour},"
            f"{row.fuel_type},{row.cylinder_capacity},{fud_s}\n"
        )
    path = write_csv(buf.getvalue())
    try:
        records = list(parse_csv_file(path))
    finally:
        path.unlink()

    ok = check(f"parsed all {len(df)} sample rows", len(records), len(df))
    if records:
        ok &= check("first row make canonicalized", records[0].make, "VOLKSWAGEN")
        ok &= check("a BMW 3 SERIES row present",
                    any(r.make == "BMW" and r.model == "3 SERIES" for r in records), True)
        ok &= check("PRS-classified rows parse",
                    all(r.test_result in ("P", "F", "PRS") for r in records), True)
    return ok


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 64)
    print("Phase 2 verification: CSV parser + file discovery")
    print("=" * 64)
    groups = [
        test_spec_example_row(),
        test_quoted_comma_in_field(),
        test_backslash_escaped_quote(),
        test_doubled_quote_also_works(),
        test_skips_short_row(),
        test_skips_long_row(),
        test_skips_garbage_ids(),
        test_empty_lines_ignored(),
        test_negative_mileage_preserved(),
        test_future_first_use_year(),
        test_blank_optional_fields(),
        test_row_limit(),
        test_progress_callback(),
        test_vehicle_interning(),
        test_bad_header_raises(),
        test_empty_file_raises(),
        test_header_case_insensitive(),
        test_file_discovery(),
        test_file_discovery_missing_dir(),
        test_sample_data_end_to_end(),
    ]
    all_ok = all(groups)
    print("\n" + "=" * 64)
    print(("ALL CHECKS PASSED" if all_ok else "FAILURES DETECTED") +
          f"  ({sum(groups)}/{len(groups)} groups OK)")
    print("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
