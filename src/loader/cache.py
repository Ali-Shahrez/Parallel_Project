"""
Shard cache management — cold-vs-warm decision and on-disk layout.

Each MPI worker rank owns one cache file:

    cache/shard_<rank>.pkl.gz       — the pickled :class:`Shard`
    cache/shard_<rank>.key.json     — its companion fingerprint

When the worker starts up it calls :func:`load_or_build_shard` with the
list of CSV files assigned to it. The function:

1. Computes the *current* cache key from the file list, the row limit,
   and the shard format version (see :func:`compute_cache_key`).
2. Compares it against the fingerprint stored next to the cached shard.
3. On a match, calls ``Shard.load`` and returns.
4. On any mismatch (missing file, missing key, stale key, corrupt
   pickle, format-version bump), rebuilds the shard from CSV via
   :func:`build_shard_from_csvs`, writes both the new shard and the new
   fingerprint, and returns.

Why a sidecar JSON fingerprint
------------------------------
We could embed the key inside the pickle payload and check it after
unpickling. But that means paying the unpickle cost (gzip + pickle for
a million-record shard is real time) only to throw the result away when
the key doesn't match. A tiny JSON file next to the pickle lets us
decide cold-vs-warm with two ``stat`` calls and a ``json.load`` — well
under a millisecond — before deciding to read the heavy file.

Why relative paths in the key
-----------------------------
The spec demands relative paths throughout. If we stored absolute paths
in the fingerprint, moving the project directory would invalidate every
cache file. By recording each CSV's path relative to project root, the
cache survives directory moves and is reproducible across machines.

Cache-key inputs (in order, all required)
-----------------------------------------
* ``cache_schema``      — version of the JSON layout itself (this module).
* ``shard_format``      — :data:`Shard.CACHE_FORMAT_VERSION` from storage.
* ``limit_per_file``    — None or the dev-mode cap. A 100k-row warm cache
  must not be served when the user re-runs with ``--limit 1000000``.
* ``files``             — list of ``{relative_path, size, mtime_ns}``,
  in the order the loader saw them (so reordering inputs invalidates
  the cache, which is what we want — different shard contents).

Atomicity
---------
Both the pickle and the JSON fingerprint write atomically (tmp-file
then rename). When invalidating a cache, the fingerprint is deleted
*first* so a crash between writes leaves us with "no fingerprint, ignore
the pickle" rather than "fingerprint matches a half-written pickle".
"""

from __future__ import annotations

import gzip
import json
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..io import project_root
from ..storage import Shard
from .loader import LoadSummary, build_shard_from_csvs


# Errors that signal "the cache file is unusable" rather than "the system
# is broken." We treat all of these as cache misses — never crash the
# worker because a cache file got truncated or a format version moved.
_CACHE_LOAD_ERRORS: tuple[type[BaseException], ...] = (
    OSError,                  # file vanished mid-read, permission denied, etc.
    EOFError,                 # pickle stream truncated
    ValueError,               # raised by Shard.load on format_version mismatch
    pickle.UnpicklingError,   # corrupt pickle stream
    gzip.BadGzipFile,         # corrupt gzip envelope
)


# ---------------------------------------------------------------------------
# Cache layout
# ---------------------------------------------------------------------------

CACHE_SCHEMA_VERSION: int = 1
"""
Version of this module's JSON fingerprint layout. Bump on incompatible
key-schema changes — older fingerprints will compare unequal and the
cache will rebuild. Cheap insurance.
"""

DEFAULT_CACHE_DIR: Path = project_root() / "cache"


def shard_pickle_path(rank: int, cache_dir: Path | None = None) -> Path:
    """Return the gzipped-pickle path for ``rank``'s shard."""
    return (cache_dir or DEFAULT_CACHE_DIR) / f"shard_{rank}.pkl.gz"


def shard_key_path(rank: int, cache_dir: Path | None = None) -> Path:
    """Return the JSON fingerprint path for ``rank``'s shard."""
    return (cache_dir or DEFAULT_CACHE_DIR) / f"shard_{rank}.key.json"


# ---------------------------------------------------------------------------
# Cache-key construction
# ---------------------------------------------------------------------------

def compute_cache_key(
    files: list[Path],
    *,
    limit_per_file: int | None,
) -> dict[str, Any]:
    """
    Build the fingerprint dictionary that identifies a shard's source.

    The key intentionally captures *everything* that can change the
    shard's contents:

    * the row limit (different cap → different rows kept),
    * the shard format version (different on-disk layout entirely),
    * this module's schema version (new fields might join the key),
    * for each file: relative path, byte size, and modification time
      in nanoseconds. Mtime alone is enough to catch most edits; size
      is a cheap second signal that catches mtime-preserving copies
      (e.g. ``rsync -a`` without ``--checksum``).

    Returns a plain dict so it round-trips through ``json.dump`` without
    a custom encoder.
    """
    root = project_root()

    file_entries: list[dict[str, Any]] = []
    for path in files:
        try:
            rel = path.resolve().relative_to(root)
        except ValueError:
            # File lives outside the project root (e.g. someone pointed
            # the loader at /tmp). Fall back to a stable representation
            # of the absolute path. The cache still works, it just won't
            # survive moves of the project directory — which it can't,
            # since the data also won't.
            rel = path.resolve()
        stat = path.stat()
        file_entries.append({
            "path": str(rel),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })

    return {
        "cache_schema": CACHE_SCHEMA_VERSION,
        "shard_format": Shard.CACHE_FORMAT_VERSION,
        "limit_per_file": limit_per_file,
        "files": file_entries,
    }


# ---------------------------------------------------------------------------
# Atomic fingerprint I/O
# ---------------------------------------------------------------------------

def _read_key(path: Path) -> dict[str, Any] | None:
    """Return the fingerprint at ``path``, or ``None`` if missing/corrupt."""
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        # ValueError covers json.JSONDecodeError on bad payloads.
        return None
    if not isinstance(data, dict):
        return None
    return data


def _write_key(path: Path, key: dict[str, Any]) -> None:
    """Atomically write ``key`` to ``path`` (tmp-file then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(key, fh, indent=2, sort_keys=True)
    tmp.replace(path)


def _invalidate(pickle_path: Path, key_path: Path) -> None:
    """
    Drop a stale cache. Key file goes first so a crash mid-invalidate
    cannot leave a matching key pointing at a deleted pickle.
    """
    if key_path.exists():
        key_path.unlink()
    if pickle_path.exists():
        pickle_path.unlink()


# ---------------------------------------------------------------------------
# Result envelope
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CacheResult:
    """
    What :func:`load_or_build_shard` returns.

    ``warm`` is the headline bit — True if the shard was served from
    cache, False if it was rebuilt. The CLI uses it for a one-line
    status banner; the report uses it to time cold-vs-warm starts.
    """

    shard: Shard
    warm: bool
    summary: LoadSummary | None  # populated only on a cold build


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

ProgressSink = Callable[[str], None]


def load_or_build_shard(
    files: list[Path],
    *,
    rank: int,
    limit_per_file: int | None = None,
    cache_dir: Path | None = None,
    on_progress: ProgressSink | None = None,
) -> CacheResult:
    """
    Return the shard for ``rank``, either restored from cache or freshly
    built from ``files``.

    Decision flow
    -------------
    1. Compute the current cache key from ``files`` and ``limit_per_file``.
    2. Read the stored fingerprint (``shard_<rank>.key.json``).
    3. If it equals the current key AND the pickle file exists:
         try ``Shard.load``. On success return ``warm=True``.
         On any failure (corrupt pickle, version mismatch raised by
         ``Shard.load``), fall through to cold build.
    4. Cold build: invalidate any partial cache state, call
       :func:`build_shard_from_csvs`, then write the new pickle and the
       new fingerprint (pickle first, fingerprint second, so a crash
       between writes leaves us with "no key, ignore stale pickle"
       rather than "key matches stale pickle").

    Parameters
    ----------
    files
        Files this rank should ingest. Order matters — different orders
        produce different cache keys (the loader appends rows in file
        order, so different orderings genuinely yield different shards
        in terms of internal row positions).
    rank
        MPI rank that owns this shard. Used only as the suffix on the
        cache filenames; not validated.
    limit_per_file
        Row cap forwarded to the parser. Captured in the cache key.
    cache_dir
        Directory for the cache files. Defaults to ``<project_root>/cache``,
        matching the spec's "relative paths" requirement.
    on_progress
        Optional progress sink, forwarded to the parser on cold build.

    Returns
    -------
    CacheResult
        Always populated. ``warm=True`` on cache hit (``summary`` is
        ``None``), ``warm=False`` on cache miss (``summary`` describes
        the cold build).
    """
    cache_dir = cache_dir or DEFAULT_CACHE_DIR
    pickle_path = shard_pickle_path(rank, cache_dir)
    key_path = shard_key_path(rank, cache_dir)

    current_key = compute_cache_key(files, limit_per_file=limit_per_file)

    # --- step 1: try warm load ------------------------------------------
    stored_key = _read_key(key_path)
    if stored_key == current_key and pickle_path.is_file():
        try:
            shard = Shard.load(pickle_path)
        except _CACHE_LOAD_ERRORS as exc:
            # We treat ALL load failures as cache misses — never crash
            # the worker because a cache file got truncated or a format
            # version moved.
            if on_progress is not None:
                on_progress(f"CACHE rank={rank} warm-load failed ({exc!r}); rebuilding")
        else:
            if on_progress is not None:
                on_progress(
                    f"CACHE rank={rank} warm hit "
                    f"(records={len(shard)} from {pickle_path})"
                )
            return CacheResult(shard=shard, warm=True, summary=None)

    # --- step 2: cold build ---------------------------------------------
    if on_progress is not None:
        on_progress(
            f"CACHE rank={rank} cold build "
            f"({len(files)} file(s), limit={limit_per_file})"
        )
    _invalidate(pickle_path, key_path)

    shard, summary = build_shard_from_csvs(
        files,
        limit_per_file=limit_per_file,
        on_progress=on_progress,
    )

    # --- step 3: persist (pickle first, key second) ---------------------
    # Ordering matters: if we crash between writes, the key is absent and
    # the pickle is ignored on next start. The opposite ordering would
    # leave a "matching" key pointing at a stale/missing pickle.
    shard.save(pickle_path)
    _write_key(key_path, current_key)

    if on_progress is not None:
        on_progress(
            f"CACHE rank={rank} written ({pickle_path}, "
            f"{summary.records_emitted} records, "
            f"{summary.elapsed_seconds:.2f}s)"
        )

    return CacheResult(shard=shard, warm=False, summary=summary)
