"""
``Shard`` — one worker's slice of the MOT dataset, with its indices.

A shard is the unit of:

* ownership — exactly one MPI rank holds each shard at runtime;
* persistence — each shard is pickled (gzipped) to its own cache file
  for warm-start loading;
* query execution — every search and analysis runs against one or more
  shards in parallel, each producing a partial result.

Lifecycle
---------

1. The loader (Phase 5) parses CSV files via ``parse_csv_file`` and
   accumulates a ``list[TestRecord]`` for each worker rank.
2. That list is handed to ``Shard(records)``. The constructor builds the
   four indices once and stashes them. No further mutation occurs.
3. The shard is queried by the local engine (Phase 4). All filter paths
   are read-only.
4. At shutdown — or as a side effect of cold load — the shard is pickled
   to disk so the next run can skip the parse step.

Heuristic search ordering
-------------------------

When ``search(query)`` is called we choose a starting index based on what
the query specifies, in this priority order:

  1. ``(make, model)`` → ``idx_make_model``
  2. ``make``          → ``idx_make``
  3. ``first_use_year`` → ``idx_year``
  4. *(neither set)*    → linear scan of all records, OR
                         direct use of the sorted mileage index when only
                         mileage bounds are given (this is the only case
                         where a range query can avoid a categorical scan
                         entirely).

After the starting set of candidate row indices is chosen, the remaining
predicates are applied as a linear filter. This is the simple
"first-non-empty-index-wins" plan you asked for — no cost model, no
statistics, no joins.

Design choices worth flagging
-----------------------------

* ``records`` is stored as a tuple, not a list. Tuples are immutable, which
  removes a whole class of bugs (no one can ``append`` after construction
  invalidates the indices) and shaves a few bytes per shard. Pickling
  cost is identical.
* The shard does NOT carry a worker rank. Rank is an MPI concept; the
  shard is a pure data object. The MPI layer pairs shards with ranks at
  runtime, which is exactly the separation of concerns we want for
  unit-testability.
* The shard does NOT execute analysis queries (pass-rate histograms).
  That logic belongs in ``engine/analyzer.py`` (Phase 4) and consumes the
  shard's ``records`` directly. Keeping the shard "search only" prevents
  the storage class from growing into a god-object.
"""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Iterable

from ..models import SearchQuery, TestRecord
from .indices import (
    build_make_index,
    build_make_model_index,
    build_year_index,
    build_mileage_index,
    mileage_range_indices,
)


class Shard:
    """A worker-owned, immutable slice of MOT records with indices."""

    # Bumped if the on-disk pickle format changes incompatibly.
    CACHE_FORMAT_VERSION: int = 1

    __slots__ = (
        "records",
        "idx_make",
        "idx_make_model",
        "idx_year",
        "idx_mileage",
    )

    # ---------------------------------------------------------------------
    # construction
    # ---------------------------------------------------------------------

    def __init__(self, records: Iterable[TestRecord]) -> None:
        """
        Build a shard from a sequence of records.

        Accepts any iterable so callers can pass a list, a tuple, or even
        the parser's generator directly. We materialize to a tuple
        internally to lock the contents in.
        """
        rec_tuple: tuple[TestRecord, ...] = tuple(records)
        self.records: tuple[TestRecord, ...] = rec_tuple
        self.idx_make: dict[str, list[int]] = build_make_index(rec_tuple)
        self.idx_make_model: dict[tuple[str, str], list[int]] = (
            build_make_model_index(rec_tuple)
        )
        self.idx_year: dict[int, list[int]] = build_year_index(rec_tuple)
        self.idx_mileage: list[tuple[int, int]] = build_mileage_index(rec_tuple)

    # ---------------------------------------------------------------------
    # introspection
    # ---------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.records)

    def stats(self) -> dict[str, int]:
        """
        Cheap summary used by the CLI 'status' command and the report.

        All values are dict / list sizes already on hand — no extra work.
        """
        return {
            "records": len(self.records),
            "distinct_makes": len(self.idx_make),
            "distinct_make_models": len(self.idx_make_model),
            "distinct_first_use_years": len(self.idx_year),
            "mileage_index_size": len(self.idx_mileage),
        }

    # ---------------------------------------------------------------------
    # search — heuristic filter ordering
    # ---------------------------------------------------------------------

    def search(self, query: SearchQuery) -> list[TestRecord]:
        """
        Return all records matching ``query``, in stable order.

        Stable order = order of the underlying ``records`` tuple, which
        in turn comes from the parser's stream order. The coordinator may
        re-sort after gather; here we just produce a deterministic local
        result.

        The empty query (no predicates set) returns *all* records. That
        matches what the CLI advertises for the ``list`` command and
        keeps the surface area small — no separate "scan all" path.
        """
        candidates = self._candidate_indices(query)

        # If a per-shard ``limit`` is set, we stop appending once we hit
        # it. Filtering still proceeds in order so the cap is deterministic.
        limit = query.limit
        out: list[TestRecord] = []

        for i in candidates:
            rec = self.records[i]
            if not _matches(rec, query):
                continue
            out.append(rec)
            if limit is not None and len(out) >= limit:
                break

        return out

    # ---------------------------------------------------------------------
    # internal: choose the starting candidate set
    # ---------------------------------------------------------------------

    def _candidate_indices(self, q: SearchQuery) -> Iterable[int]:
        """
        Pick the starting set of row indices for ``q``.

        Returns an iterable of indices — possibly a list pulled from an
        index, possibly a ``range(len(self.records))`` for a full scan,
        possibly a list produced by the mileage bisect. The caller will
        apply the remaining predicates linearly.

        The ordering of these branches IS the query plan. Keep it simple:
        the most-specific composite key first, then single-column indices
        by selectivity (make-model > make > year), and finally either a
        mileage-only fast path or a full scan.
        """
        # 1. (make, model) — best key when both are set
        if q.make is not None and q.model is not None:
            return self.idx_make_model.get((q.make, q.model), [])

        # 2. make alone — common case (e.g. "all Volkswagens")
        if q.make is not None:
            return self.idx_make.get(q.make, [])

        # 3. first_use_year — used by the "first used in 2014" queries
        if q.first_use_year is not None:
            return self.idx_year.get(q.first_use_year, [])

        # 4. Mileage-only range — go straight to the sorted index. This
        #    is the *only* path where we can serve a query without ever
        #    touching the categorical indices, which matters for the
        #    spec's "all vehicles under -1 miles" query.
        if q.mileage_min is not None or q.mileage_max is not None:
            return mileage_range_indices(
                self.idx_mileage, q.mileage_min, q.mileage_max,
            )

        # 5. Empty query — return everything.
        return range(len(self.records))

    # ---------------------------------------------------------------------
    # persistence (gzipped pickle)
    # ---------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """
        Pickle this shard to ``path`` with gzip compression.

        Writes are atomic: the pickle goes to ``path.with_suffix(...tmp)``
        first and is then renamed into place. This avoids leaving a
        corrupt file if the process is killed mid-write — which matters
        when shards take tens of seconds to build.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")

        payload = {
            "format_version": self.CACHE_FORMAT_VERSION,
            "records": self.records,
            "idx_make": self.idx_make,
            "idx_make_model": self.idx_make_model,
            "idx_year": self.idx_year,
            "idx_mileage": self.idx_mileage,
        }
        # gzip compresslevel=5 is the sweet-spot for our data: ~3x faster
        # to write than level 9 with within a few percent of the same size
        # for record-style data with many repeated make/model strings.
        with gzip.open(tmp, "wb", compresslevel=5) as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Shard":
        """
        Restore a shard from a gzipped pickle written by :meth:`save`.

        Raises ``ValueError`` on a format-version mismatch; the loader
        treats that as a cache miss and rebuilds from CSV.
        """
        with gzip.open(path, "rb") as fh:
            payload = pickle.load(fh)

        version = payload.get("format_version")
        if version != cls.CACHE_FORMAT_VERSION:
            raise ValueError(
                f"shard cache at {path} has format version {version!r}, "
                f"expected {cls.CACHE_FORMAT_VERSION}"
            )

        # Bypass __init__ — we already have built indices, no need to
        # rebuild them. This is the whole point of caching.
        shard = cls.__new__(cls)
        shard.records = payload["records"]
        shard.idx_make = payload["idx_make"]
        shard.idx_make_model = payload["idx_make_model"]
        shard.idx_year = payload["idx_year"]
        shard.idx_mileage = payload["idx_mileage"]
        return shard


# ---------------------------------------------------------------------------
# Filter predicate (kept module-local; used only inside the shard)
# ---------------------------------------------------------------------------

def _matches(rec: TestRecord, q: SearchQuery) -> bool:
    """
    Apply the full set of predicates from ``q`` to a single record.

    Used after :meth:`Shard._candidate_indices` has narrowed the set down.
    Every predicate is short-circuited: a missing field on the query
    means that predicate is skipped, and a failure on any one predicate
    rejects the record immediately.

    Each branch is one cheap comparison — no string normalization happens
    here. The query is assumed to be already canonicalized (CLI applies
    :func:`utils.normalize_make` / ``normalize_model`` at input time) and
    the records are canonicalized at parse time. That is the contract.
    """
    if q.make is not None and rec.make != q.make:
        return False
    if q.model is not None and rec.model != q.model:
        return False
    if q.first_use_year is not None:
        if rec.first_use_year != q.first_use_year:
            return False
    if q.mileage_min is not None and rec.test_mileage < q.mileage_min:
        return False
    if q.mileage_max is not None and rec.test_mileage > q.mileage_max:
        return False
    return True
