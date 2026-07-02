"""
Bridge between the CSV parser (Phase 2) and the Shard storage layer
(Phase 3).

This module is what each MPI worker calls to materialize its slice of
the dataset. There are two public entry points:

* :func:`assign_files_to_workers` — pure function that partitions a sorted
  file list across worker ranks using round-robin assignment. Called once
  on every rank with identical input so all ranks compute the same
  mapping (saves a broadcast).

* :func:`build_shard_from_csvs` — streams the given CSV files through
  ``parse_csv_file`` and accumulates the resulting ``TestRecord``s into
  a fresh ``Shard``. Returns the shard *and* a summary of what was read
  (used by the loader for logging and by the cache module for sanity
  checks).

The functions here have **no MPI imports and no cache awareness**. The
cache module wraps these primitives with cold/warm decision logic; the
MPI layer (Phase 6) wraps them with rank-aware dispatch. Keeping this
module narrow makes it trivially unit-testable in a single process and
prevents the loader from drifting into being the new god-module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..io import parse_csv_file
from ..models import TestRecord
from ..storage import Shard


# ---------------------------------------------------------------------------
# Round-robin file assignment
# ---------------------------------------------------------------------------

def assign_files_to_workers(
    files: list[Path],
    n_workers: int,
) -> dict[int, list[Path]]:
    """
    Partition ``files`` across ``n_workers`` worker ranks using
    round-robin assignment.

    Convention: worker ranks here are 1-indexed (1..n_workers).
    Rank 0 in the MPI layer is the coordinator and does not own a shard,
    so workers in our model are ranks 1..N. The MPI layer passes
    ``n_workers = comm.Get_size() - 1`` when it calls us.

    The input list is *not* re-sorted here — the caller is expected to
    pass an already-sorted list (typically the output of
    ``discover_csv_files``). Sorting at this layer would hide ordering
    bugs at the call site and make the round-robin assignment depend on
    invisible state.

    Examples
    --------
    >>> # 4 files, 3 workers -> rank 1 gets two files (indices 0 and 3)
    >>> from pathlib import Path
    >>> files = [Path(f) for f in ("a.csv", "b.csv", "c.csv", "d.csv")]
    >>> result = assign_files_to_workers(files, 3)
    >>> [p.name for p in result[1]]
    ['a.csv', 'd.csv']
    >>> [p.name for p in result[2]]
    ['b.csv']
    >>> [p.name for p in result[3]]
    ['c.csv']

    >>> # 2 files, 4 workers -> ranks 3 and 4 get nothing
    >>> result = assign_files_to_workers(files[:2], 4)
    >>> result[3], result[4]
    ([], [])
    """
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")

    # Pre-create empty buckets so every rank in 1..n_workers exists in
    # the result, even if it ended up with zero files. The MPI layer
    # iterates over all ranks; an empty list is a valid assignment.
    assignment: dict[int, list[Path]] = {r: [] for r in range(1, n_workers + 1)}

    for i, path in enumerate(files):
        rank = (i % n_workers) + 1
        assignment[rank].append(path)

    return assignment


# ---------------------------------------------------------------------------
# CSV -> Shard
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class LoadSummary:
    """
    Diagnostic info about a shard build — what files contributed,
    how many rows, how long.

    Populated by ``build_shard_from_csvs`` and forwarded to the caller.
    The cache module uses ``files`` to write the corresponding cache key;
    the MPI layer uses ``records_emitted`` and ``elapsed_seconds`` in the
    coordinator's startup banner.
    """

    files: list[Path]
    records_emitted: int
    rows_skipped: int
    elapsed_seconds: float


ProgressSink = Callable[[str], None]


def build_shard_from_csvs(
    files: list[Path],
    *,
    limit_per_file: int | None = None,
    on_progress: ProgressSink | None = None,
) -> tuple[Shard, LoadSummary]:
    """
    Stream every file in ``files`` through the CSV parser and assemble
    a single :class:`Shard` from the combined record stream.

    Parameters
    ----------
    files
        CSV files this worker should ingest. May be empty — an empty
        list yields an empty shard (and an empty :class:`LoadSummary`).
    limit_per_file
        Forwarded to ``parse_csv_file`` as its ``limit`` argument.
        ``None`` means no cap; positive integers cap the number of
        *input* rows per file (matches the spec's 100k dev-mode wording).
    on_progress
        Optional sink for progress lines. Same contract as the parser's
        ``on_progress``: receives strings, decides where to put them.

    Returns
    -------
    (Shard, LoadSummary)
        The constructed shard and a summary describing the build. The
        summary is what the cache module wraps for diagnostics — it is
        *not* what the cache key is derived from (see ``cache.py`` for
        that).
    """
    import time as _time  # local import keeps module-level import list short

    # Accumulate into a list, then hand the list to ``Shard(...)``.
    # The shard converts to a tuple in its constructor, so we don't pay
    # a double-copy here — Python's tuple(seq) optimizes the list case.
    records: list[TestRecord] = []

    start = _time.monotonic()
    rows_skipped_estimate = 0

    # The parser is a generator. Iterating drives it; the file handle
    # is owned by the generator's frame and closes when the generator
    # is exhausted. Memory stays bounded throughout.
    for path in files:
        records_before = len(records)
        for rec in parse_csv_file(
            path,
            limit=limit_per_file,
            on_progress=on_progress,
        ):
            records.append(rec)
        # Skip counts are reported by the parser via on_progress; we don't
        # have a structural channel for them today. Leave skipped=0 in the
        # summary and rely on the END line for the per-file numbers.
        del records_before  # documentation only

    elapsed = _time.monotonic() - start

    if on_progress is not None and files:
        on_progress(
            f"BUILD shard: files={len(files)} "
            f"records={len(records)} elapsed={elapsed:.2f}s"
        )

    shard = Shard(records)
    summary = LoadSummary(
        files=list(files),
        records_emitted=len(records),
        rows_skipped=rows_skipped_estimate,
        elapsed_seconds=elapsed,
    )
    return shard, summary
