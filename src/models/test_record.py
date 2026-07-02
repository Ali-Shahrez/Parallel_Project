"""
Core data model for MOT test records.

Design notes
------------
The runtime representation is a *fully denormalized* ``TestRecord`` — every
row carries both its own test fields (id, date, mileage, result, ...) and the
relevant vehicle fields (make, model, colour, fuel, capacity, first_use_date).
This trades a small amount of redundancy for two large wins:

1.  Query execution touches a single object per row — no joins, no
    indirection, no per-row dict lookup. This is the right shape for
    millions-of-rows in-memory scans.
2.  MPI gather is trivial: each worker sends back a list of self-contained
    ``TestRecord`` instances. The coordinator does not need access to any
    vehicle table to render the results.

A lightweight ``Vehicle`` dataclass is also provided. It is *not* used in the
hot path; it exists for the data import layer, which builds a transient
``vehicle_id -> Vehicle`` dict while parsing each CSV file so that the same
vehicle's metadata is reused across its multiple test rows without
re-parsing. Once the shard is built, the dict can be dropped — every
``TestRecord`` already carries the vehicle fields it needs.

Both classes use ``slots=True`` to cut per-instance memory by roughly 40%
versus a normal ``__dict__``-backed class. At one million rows that saves
hundreds of MB. ``frozen=True`` makes them hashable and safe to share across
threads / processes — important when mpi4py pickles them for transport.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class Vehicle:
    """
    Vehicle-only fields, used during ingestion for transient deduplication.

    Not part of the runtime query model. The parser maintains a
    ``vehicle_id -> Vehicle`` dict per CSV file so a make/model/colour string
    is interned once per unique vehicle rather than re-allocated per test row.
    Discarded after the shard is built.
    """

    vehicle_id: int
    make: str
    model: str
    colour: str
    fuel_type: str
    cylinder_capacity: int | None
    first_use_date: date | None


@dataclass(frozen=True, slots=True)
class TestRecord:
    """
    A single MOT test, with its vehicle's fields folded in.

    This is the unit of:
      * storage inside a worker's shard
      * filtering inside the local query engine
      * transport over MPI back to the coordinator
      * display in the CLI / GUI

    Field order matches the CSV file's column order exactly so that
    construction from a parsed row is a direct positional unpack.

    Conventions
    -----------
    * ``test_mileage`` may be negative — the spec explicitly requires the
      ability to query for "vehicles under -1 miles at date of test". We do
      not clamp or drop these rows; downstream code treats them as data.
    * ``cylinder_capacity`` may be ``None`` for electric vehicles or for rows
      where the field was blank / unparseable.
    * ``test_date`` and ``first_use_date`` may be ``None`` if the source
      field was malformed; the analyzer skips rows with a missing date when
      computing age-based pass rates rather than failing the whole batch.
    * ``make``, ``model``, ``colour``, ``fuel_type``, ``postcode_area``,
      ``test_type`` and ``test_result`` are stored upper-cased and stripped
      so that equality checks at query time are direct string compares.
    """

    # -- test-side fields ---------------------------------------------------
    test_id: int
    vehicle_id: int                 # FK into the transient Vehicle dict
    test_date: date | None
    test_class_id: int
    test_type: str                  # NT, RT, PL, PV, ...
    test_result: str                # P, F, PRS, ...
    test_mileage: int               # signed: negatives are valid data
    postcode_area: str              # alpha prefix of testing centre postcode

    # -- vehicle-side fields (denormalized for query speed) -----------------
    make: str
    model: str
    colour: str
    fuel_type: str                  # PE, DI, EL, ST, HY, OT, ...
    cylinder_capacity: int | None
    first_use_date: date | None

    # -- convenience accessors ---------------------------------------------
    @property
    def first_use_year(self) -> int | None:
        """Return the year a vehicle was first registered, or ``None``."""
        return self.first_use_date.year if self.first_use_date is not None else None

    @property
    def age_at_test_years(self) -> int | None:
        """
        Age of the vehicle (in whole years) at the time of this test.

        Returns ``None`` if either date is missing. Computed by simple year
        subtraction — accurate enough for the per-year buckets the analyzer
        uses, and resilient to dates that fall on the same calendar day.
        """
        if self.test_date is None or self.first_use_date is None:
            return None
        return self.test_date.year - self.first_use_date.year

    def passed(self) -> bool:
        """
        Whether this test counts as a pass.

        Per UK MOT convention, ``PRS`` ("Pass with Rectification at Station")
        is recorded as a pass — the vehicle leaves the station road-legal.
        This is configurable from the analyzer's call-site if needed, but the
        default here matches the official interpretation.
        """
        return self.test_result in ("P", "PRS")
