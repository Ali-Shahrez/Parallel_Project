"""
Streaming CSV parser for the UK Department for Transport MOT test data.

Contract
--------
``parse_csv_file`` is a *generator*. It opens a single CSV file, validates
its header, and yields a stream of fully-built ``TestRecord`` instances.
The file is never loaded into memory in one go — at any moment only the
csv-reader's small line buffer, the per-file vehicle interning dict, and
the record currently being constructed are resident.

Robustness
----------
The MOT data is large (~3 GB), real-world, and noisy. The parser is
written defensively:

* The header is validated against the expected 14-column schema; a
  mismatch raises ``CsvSchemaError`` so the caller can decide whether to
  abort or skip the file. We do *not* silently relabel columns.
* Rows whose field count differs from the schema are skipped (and counted).
* Rows whose mandatory identifier fields (``test_id``, ``vehicle_id``,
  ``test_class_id``) fail to parse as integers are skipped.
* Optional fields (mileage, capacity, dates, free-text) follow the
  normalization helpers from ``utils.normalization``: bad values become
  ``None`` or ``""`` in the resulting record, and the row is still
  emitted. The query engine treats those records as "unknown" rather than
  losing them entirely.
* Quoted fields (``"3, COMPACT"``) and backslash-escaped quotes
  (``"FOO\\"BAR"``) are both handled by configuring ``csv.reader`` with
  ``quotechar='"'`` and ``escapechar='\\\\'``. We deliberately do not roll
  our own quote-handling regex — the stdlib parser is correct and fast.

Performance
-----------
A per-file ``vehicle_id -> Vehicle`` dict is maintained so that the
vehicle-side normalization (``norm_text`` on make/model/colour/fuel,
``parse_capacity``, ``parse_iso_date(first_use_date)``) runs *once* per
unique vehicle rather than once per test row. The same vehicle is
typically tested multiple times in a reporting period, so this is a
meaningful saving. The dict is local to the call and discarded when the
generator is exhausted — no cross-file leakage.

Progress
--------
A caller-supplied ``on_progress`` callable receives plain strings at:

* the start of the file
* every ``progress_every`` rows read (default 1000, per spec)
* the end of the file (with a one-line summary)

This matches the spec's wording: "your program should output a progress
update every thousand rows, and at the start/end of each file processed."
The default is ``None`` (silent) so unit tests do not produce noise; the
loader / main entry point passes ``print`` or a logger callable.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from ..models import TestRecord, Vehicle
from ..utils import (
    norm_text,
    parse_int,
    parse_mileage,
    parse_capacity,
    parse_iso_date,
)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

EXPECTED_COLUMNS: tuple[str, ...] = (
    "test_id",
    "vehicle_id",
    "test_date",
    "test_class_id",
    "test_type",
    "test_result",
    "test_mileage",
    "postcode_area",
    "make",
    "model",
    "colour",
    "fuel_type",
    "cylinder_capacity",
    "first_use_date",
)

N_COLUMNS: int = len(EXPECTED_COLUMNS)


class CsvSchemaError(Exception):
    """
    Raised when a CSV file's header does not match the expected schema.

    The caller (the data loader, in Phase 3) decides whether to abort the
    whole run or skip just this file. The parser itself does not silently
    proceed past a schema mismatch — that path leads to data going into
    the wrong columns, which is exactly what the spec warns against.
    """


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

ProgressSink = Callable[[str], None]


def parse_csv_file(
    path: Path,
    *,
    limit: int | None = None,
    progress_every: int = 1000,
    on_progress: ProgressSink | None = None,
) -> Iterator[TestRecord]:
    """
    Stream ``TestRecord`` instances from a single MOT CSV file.

    Parameters
    ----------
    path
        Path to the CSV file. Pass a relative path (e.g. ``data/x.csv``);
        no resolution against ``os.getcwd()`` is performed here.
    limit
        Maximum number of *data* rows (excluding the header) to read from
        the file. Matches the spec's "100,000 rows" dev-mode wording — it
        is a cap on *input* rows, not on records emitted. Skipped rows
        still consume one tick of the limit, which makes the dev-mode
        terminate deterministically. ``None`` means no limit.
    progress_every
        Number of rows between progress callbacks. The spec requires 1000.
        Set to ``0`` to suppress per-row progress (file-boundary events
        are still emitted if ``on_progress`` is set).
    on_progress
        Optional callable that receives human-readable progress strings.
        Default ``None`` is silent — useful in tests and library use.

    Yields
    ------
    TestRecord
        One record per valid CSV data row.

    Raises
    ------
    CsvSchemaError
        If the file's header row does not match :data:`EXPECTED_COLUMNS`.
    OSError
        If the file cannot be opened.
    """
    file_name = path.name
    start_time = time.monotonic()

    # Per-file vehicle interning. Saves repeated normalization on the
    # vehicle-side fields when the same vehicle has multiple tests in
    # this reporting period. Discarded when the generator is closed.
    vehicle_cache: dict[int, Vehicle] = {}

    rows_read = 0
    records_emitted = 0
    rows_skipped = 0

    # ``utf-8-sig`` transparently strips a UTF-8 BOM from the first row,
    # which DfT files occasionally carry. ``newline=''`` is required by the
    # csv module's contract — without it, embedded newlines inside quoted
    # fields get split.
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh, quotechar='"', escapechar="\\")

        # --- header validation -----------------------------------------
        try:
            header = next(reader)
        except StopIteration as exc:
            raise CsvSchemaError(f"{path}: file is empty") from exc

        # Tolerant comparison: ignore case + surrounding whitespace per
        # column. The order, however, must match exactly — the spec is
        # explicit about column ordering and we rely on positional access.
        header_norm = tuple(h.strip().lower() for h in header)
        if header_norm != EXPECTED_COLUMNS:
            raise CsvSchemaError(
                f"{path}: header mismatch.\n"
                f"  expected: {EXPECTED_COLUMNS}\n"
                f"  found:    {header_norm}"
            )

        if on_progress is not None:
            on_progress(f"START {file_name}")

        # --- row stream ------------------------------------------------
        for row in reader:
            # Cheap empty-line guard. csv.reader can yield ``[]`` for a
            # bare ``\n`` line at the tail of the file.
            if not row:
                continue

            rows_read += 1

            if limit is not None and rows_read > limit:
                # Hit the dev-mode cap; stop draining the reader.
                rows_read -= 1  # we never actually processed this one
                break

            # Field-count check: a row with the wrong arity almost
            # certainly means a parse problem (stray unescaped comma /
            # quote). Skip rather than guess.
            if len(row) != N_COLUMNS:
                rows_skipped += 1
                _maybe_report_progress(
                    on_progress, file_name, rows_read,
                    records_emitted, rows_skipped, progress_every,
                )
                continue

            record = _build_record(row, vehicle_cache)
            if record is None:
                rows_skipped += 1
            else:
                records_emitted += 1
                yield record

            _maybe_report_progress(
                on_progress, file_name, rows_read,
                records_emitted, rows_skipped, progress_every,
            )

    # --- end-of-file summary -------------------------------------------
    if on_progress is not None:
        elapsed = time.monotonic() - start_time
        on_progress(
            f"END {file_name}: read={rows_read} "
            f"emitted={records_emitted} skipped={rows_skipped} "
            f"unique_vehicles={len(vehicle_cache)} "
            f"elapsed={elapsed:.2f}s"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_record(
    row: list[str],
    vehicle_cache: dict[int, Vehicle],
) -> TestRecord | None:
    """
    Build a single ``TestRecord`` from one parsed CSV row.

    Returns ``None`` if any *required* field cannot be parsed — currently
    that's the three integer identifiers (``test_id``, ``vehicle_id``,
    ``test_class_id``). Everything else is optional and may end up as
    ``None`` / ``""`` in the resulting record.

    The vehicle-side fields are populated via the per-file cache so that a
    vehicle seen previously contributes zero parsing work on the repeat.
    """
    # Positional unpacking — fast, and the schema is guaranteed by the
    # header check upstream.
    (
        s_test_id, s_vehicle_id, s_test_date, s_test_class, s_test_type,
        s_test_result, s_test_mileage, s_postcode, s_make, s_model,
        s_colour, s_fuel_type, s_capacity, s_first_use_date,
    ) = row

    test_id = parse_int(s_test_id, allow_negative=False)
    vehicle_id = parse_int(s_vehicle_id, allow_negative=False)
    test_class_id = parse_int(s_test_class, allow_negative=False)
    if test_id is None or vehicle_id is None or test_class_id is None:
        return None

    # Vehicle-side fields via interning cache. First sight pays the cost;
    # subsequent sights are a pure dict lookup.
    vehicle = vehicle_cache.get(vehicle_id)
    if vehicle is None:
        vehicle = Vehicle(
            vehicle_id=vehicle_id,
            make=norm_text(s_make),
            model=norm_text(s_model),
            colour=norm_text(s_colour),
            fuel_type=norm_text(s_fuel_type),
            cylinder_capacity=parse_capacity(s_capacity),
            first_use_date=parse_iso_date(s_first_use_date),
        )
        vehicle_cache[vehicle_id] = vehicle

    # Test-side fields: mileage permits negatives (spec edge case),
    # date may legitimately be None on malformed input.
    mileage = parse_mileage(s_test_mileage)
    if mileage is None:
        # A test row with no mileage at all is still useful for non-mileage
        # queries; default to 0 rather than dropping the row. The spec's
        # "< -1" query is unaffected — those rows have a real negative
        # mileage in the source, not a blank.
        mileage = 0

    return TestRecord(
        test_id=test_id,
        vehicle_id=vehicle_id,
        test_date=parse_iso_date(s_test_date),
        test_class_id=test_class_id,
        test_type=norm_text(s_test_type),
        test_result=norm_text(s_test_result),
        test_mileage=mileage,
        postcode_area=norm_text(s_postcode),
        make=vehicle.make,
        model=vehicle.model,
        colour=vehicle.colour,
        fuel_type=vehicle.fuel_type,
        cylinder_capacity=vehicle.cylinder_capacity,
        first_use_date=vehicle.first_use_date,
    )


def _maybe_report_progress(
    on_progress: ProgressSink | None,
    file_name: str,
    rows_read: int,
    records_emitted: int,
    rows_skipped: int,
    progress_every: int,
) -> None:
    """Emit a progress line every ``progress_every`` rows when requested."""
    if on_progress is None or progress_every <= 0:
        return
    if rows_read % progress_every != 0:
        return
    on_progress(
        f"  {file_name}: read={rows_read} "
        f"emitted={records_emitted} skipped={rows_skipped}"
    )
