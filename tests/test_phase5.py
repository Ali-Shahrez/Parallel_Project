"""
Phase 5 verification — loader and cache.

What this exercises
-------------------
* :func:`assign_files_to_workers` — round-robin math at boundaries.
* :func:`build_shard_from_csvs` — empty input, single file, multiple files.
* :func:`compute_cache_key` — invariance and sensitivity to the right inputs.
* :func:`load_or_build_shard` — cold path writes both pickle and key;
  warm path returns same shard contents; invalidation on file change,
  limit change, key corruption, pickle corruption.
* The shard returned by a warm load answers spec queries identically to
  the shard returned by a cold build.

Run from project root::

    python3 -m tests.test_phase5
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io import EXPECTED_COLUMNS
from src.loader import (
    assign_files_to_workers,
    build_shard_from_csvs,
    compute_cache_key,
    load_or_build_shard,
    shard_key_path,
    shard_pickle_path,
)
from src.models import SearchQuery


PASS = "\033[32m PASS \033[0m"
FAIL = "\033[31m FAIL \033[0m"

HEADER_LINE = ",".join(EXPECTED_COLUMNS) + "\n"


def check(label: str, actual, expected) -> bool:
    ok = actual == expected
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        print(f"        expected: {expected!r}")
        print(f"        actual:   {actual!r}")
    return ok


# ---------------------------------------------------------------------------
# fixture helper — writes a tiny CSV file with a controlled row set
# ---------------------------------------------------------------------------

def write_csv(path: Path, rows: list[tuple]) -> None:
    """
    Write a CSV at ``path`` with the spec's header and the given rows.

    Each row tuple is laid out in column order. We render the row by
    str-formatting each field; this is fine for tests because all values
    we pass in are plain numerics, dates, or already-quoted strings.
    """
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(HEADER_LINE)
        for row in rows:
            fh.write(",".join(str(c) for c in row) + "\n")


def sample_row(test_id: int, make: str = "BMW", model: str = "3 SERIES") -> tuple:
    """Build a minimal valid CSV row tuple."""
    return (
        test_id, test_id, "01/06/2021", 4, "NT", "P", 10000, "X",
        make, model, "BLACK", "PE", 1600, "01/01/2018",
    )


# ---------------------------------------------------------------------------
# 1. round-robin file assignment
# ---------------------------------------------------------------------------

def test_assign_even_split() -> bool:
    print("\n[assign_files_to_workers — even split]")
    files = [Path(f"f{i}.csv") for i in range(6)]
    result = assign_files_to_workers(files, 3)
    ok  = check("rank 1 gets f0,f3", [p.name for p in result[1]], ["f0.csv", "f3.csv"])
    ok &= check("rank 2 gets f1,f4", [p.name for p in result[2]], ["f1.csv", "f4.csv"])
    ok &= check("rank 3 gets f2,f5", [p.name for p in result[3]], ["f2.csv", "f5.csv"])
    return ok


def test_assign_uneven_split() -> bool:
    print("\n[assign_files_to_workers — uneven split]")
    files = [Path(f"f{i}.csv") for i in range(4)]
    result = assign_files_to_workers(files, 3)
    ok  = check("rank 1 gets two files", [p.name for p in result[1]], ["f0.csv", "f3.csv"])
    ok &= check("rank 2 gets one file",  [p.name for p in result[2]], ["f1.csv"])
    ok &= check("rank 3 gets one file",  [p.name for p in result[3]], ["f2.csv"])
    return ok


def test_assign_more_workers_than_files() -> bool:
    print("\n[assign_files_to_workers — more workers than files]")
    files = [Path("f0.csv"), Path("f1.csv")]
    result = assign_files_to_workers(files, 4)
    ok  = check("rank 1 gets f0", [p.name for p in result[1]], ["f0.csv"])
    ok &= check("rank 2 gets f1", [p.name for p in result[2]], ["f1.csv"])
    ok &= check("rank 3 empty",   result[3], [])
    ok &= check("rank 4 empty",   result[4], [])
    return ok


def test_assign_empty_file_list() -> bool:
    print("\n[assign_files_to_workers — empty file list]")
    result = assign_files_to_workers([], 3)
    ok  = check("rank 1 empty", result[1], [])
    ok &= check("rank 2 empty", result[2], [])
    ok &= check("rank 3 empty", result[3], [])
    ok &= check("exactly 3 ranks present", sorted(result.keys()), [1, 2, 3])
    return ok


def test_assign_zero_workers_rejected() -> bool:
    print("\n[assign_files_to_workers — zero workers rejected]")
    raised = False
    try:
        assign_files_to_workers([Path("f.csv")], 0)
    except ValueError:
        raised = True
    return check("ValueError on n_workers=0", raised, True)


# ---------------------------------------------------------------------------
# 2. build_shard_from_csvs
# ---------------------------------------------------------------------------

def test_build_empty_file_list() -> bool:
    print("\n[build_shard_from_csvs — empty file list yields empty shard]")
    shard, summary = build_shard_from_csvs([])
    ok  = check("shard is empty",       len(shard),                0)
    ok &= check("summary has no files", summary.files,             [])
    ok &= check("records_emitted=0",    summary.records_emitted,   0)
    return ok


def test_build_single_file() -> bool:
    print("\n[build_shard_from_csvs — single file]")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "one.csv"
        write_csv(path, [sample_row(i) for i in range(1, 11)])
        shard, summary = build_shard_from_csvs([path])

        ok  = check("10 records loaded",     len(shard),               10)
        ok &= check("summary count matches", summary.records_emitted,  10)
        ok &= check("summary lists file",    summary.files,            [path])
        ok &= check("elapsed is non-negative", summary.elapsed_seconds >= 0, True)

        # The shard is fully usable for queries
        res = shard.search(SearchQuery(make="BMW", model="3 SERIES"))
        ok &= check("all 10 are BMW 3 SERIES", len(res), 10)
    return ok


def test_build_multiple_files_combined() -> bool:
    print("\n[build_shard_from_csvs — multiple files combined into one shard]")
    with tempfile.TemporaryDirectory() as td:
        f1 = Path(td) / "a.csv"
        f2 = Path(td) / "b.csv"
        write_csv(f1, [sample_row(i, make="BMW",  model="3 SERIES") for i in range(1, 6)])
        write_csv(f2, [sample_row(i, make="FORD", model="FOCUS")    for i in range(101, 104)])

        shard, summary = build_shard_from_csvs([f1, f2])
        ok  = check("8 records total",        len(shard),               8)
        ok &= check("summary records=8",      summary.records_emitted,  8)
        ok &= check("both files in summary",  summary.files,            [f1, f2])

        ok &= check("5 BMW 3 SERIES present",
                    len(shard.search(SearchQuery(make="BMW", model="3 SERIES"))), 5)
        ok &= check("3 FORD FOCUS present",
                    len(shard.search(SearchQuery(make="FORD", model="FOCUS"))),   3)
    return ok


def test_build_respects_limit() -> bool:
    print("\n[build_shard_from_csvs — limit_per_file forwarded to parser]")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "big.csv"
        write_csv(path, [sample_row(i) for i in range(1, 101)])  # 100 rows
        shard, _ = build_shard_from_csvs([path], limit_per_file=10)
        return check("only 10 rows loaded under limit", len(shard), 10)


def test_build_progress_callback() -> bool:
    print("\n[build_shard_from_csvs — progress callback receives lines]")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "p.csv"
        write_csv(path, [sample_row(i) for i in range(1, 6)])
        captured: list[str] = []
        build_shard_from_csvs([path], on_progress=captured.append)
        ok  = check("at least one START line",
                    any(m.startswith("START ") for m in captured), True)
        ok &= check("at least one END line",
                    any(m.startswith("END ") for m in captured), True)
        ok &= check("BUILD summary line emitted",
                    any(m.startswith("BUILD ") for m in captured), True)
    return ok


# ---------------------------------------------------------------------------
# 3. compute_cache_key — invariance and sensitivity
# ---------------------------------------------------------------------------

def test_key_stable_for_same_inputs() -> bool:
    print("\n[compute_cache_key — stable across repeated calls on same files]")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "f.csv"
        write_csv(path, [sample_row(1)])
        k1 = compute_cache_key([path], limit_per_file=None)
        k2 = compute_cache_key([path], limit_per_file=None)
        return check("same key on two calls", k1, k2)


def test_key_changes_on_limit_change() -> bool:
    print("\n[compute_cache_key — sensitive to limit_per_file]")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "f.csv"
        write_csv(path, [sample_row(1)])
        k_none = compute_cache_key([path], limit_per_file=None)
        k_100k = compute_cache_key([path], limit_per_file=100_000)
        k_1m   = compute_cache_key([path], limit_per_file=1_000_000)
        ok  = check("None != 100k",  k_none != k_100k, True)
        ok &= check("100k != 1M",    k_100k != k_1m,   True)
        return ok


def test_key_changes_on_mtime_change() -> bool:
    print("\n[compute_cache_key — sensitive to mtime]")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "f.csv"
        write_csv(path, [sample_row(1)])
        k1 = compute_cache_key([path], limit_per_file=None)
        # Bump mtime artificially without changing contents
        new_mtime = time.time() + 3600
        os.utime(path, (new_mtime, new_mtime))
        k2 = compute_cache_key([path], limit_per_file=None)
        return check("mtime change invalidates key", k1 != k2, True)


def test_key_changes_on_size_change() -> bool:
    print("\n[compute_cache_key — sensitive to size]")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "f.csv"
        write_csv(path, [sample_row(1)])
        k1 = compute_cache_key([path], limit_per_file=None)
        write_csv(path, [sample_row(1), sample_row(2)])
        k2 = compute_cache_key([path], limit_per_file=None)
        return check("file edit changes key", k1 != k2, True)


def test_key_changes_on_file_order() -> bool:
    print("\n[compute_cache_key — sensitive to file order]")
    with tempfile.TemporaryDirectory() as td:
        a = Path(td) / "a.csv"
        b = Path(td) / "b.csv"
        write_csv(a, [sample_row(1)])
        write_csv(b, [sample_row(2)])
        k_ab = compute_cache_key([a, b], limit_per_file=None)
        k_ba = compute_cache_key([b, a], limit_per_file=None)
        return check("[a,b] != [b,a]", k_ab != k_ba, True)


# ---------------------------------------------------------------------------
# 4. load_or_build_shard — end-to-end caching behavior
# ---------------------------------------------------------------------------

def test_cold_then_warm() -> bool:
    print("\n[load_or_build_shard — cold build, then warm hit]")
    with tempfile.TemporaryDirectory() as td:
        data_dir  = Path(td) / "data"
        cache_dir = Path(td) / "cache"
        data_dir.mkdir()
        path = data_dir / "f.csv"
        write_csv(path, [sample_row(i) for i in range(1, 21)])

        # cold
        r1 = load_or_build_shard([path], rank=1, cache_dir=cache_dir)
        ok  = check("cold call: warm=False",     r1.warm,            False)
        ok &= check("cold call: 20 records",     len(r1.shard),      20)
        ok &= check("cold call: summary set",    r1.summary is not None, True)
        ok &= check("pickle file written",       shard_pickle_path(1, cache_dir).exists(), True)
        ok &= check("key file written",          shard_key_path(1, cache_dir).exists(),    True)
        ok &= check("no .tmp leftover",
                    list(cache_dir.glob("*.tmp")), [])

        # warm
        r2 = load_or_build_shard([path], rank=1, cache_dir=cache_dir)
        ok  &= check("warm call: warm=True",     r2.warm,            True)
        ok  &= check("warm call: 20 records",    len(r2.shard),      20)
        ok  &= check("warm call: summary None",  r2.summary,         None)
        # Searches return identical results between cold and warm
        q = SearchQuery(make="BMW", model="3 SERIES")
        ok &= check("warm search matches cold",
                    [r.test_id for r in r2.shard.search(q)],
                    [r.test_id for r in r1.shard.search(q)])
    return ok


def test_invalidation_on_file_change() -> bool:
    print("\n[load_or_build_shard — file edit invalidates cache]")
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "cache"
        path = Path(td) / "f.csv"
        write_csv(path, [sample_row(i) for i in range(1, 6)])

        r1 = load_or_build_shard([path], rank=1, cache_dir=cache_dir)
        ok  = check("first call cold", r1.warm, False)

        # Modify the underlying file. Bumping mtime forward avoids any
        # same-second mtime collision on fast filesystems.
        write_csv(path, [sample_row(i) for i in range(1, 11)])
        new_mtime = time.time() + 10
        os.utime(path, (new_mtime, new_mtime))

        r2 = load_or_build_shard([path], rank=1, cache_dir=cache_dir)
        ok &= check("second call cold (cache invalid)", r2.warm,     False)
        ok &= check("rebuilt shard has new row count", len(r2.shard), 10)

        r3 = load_or_build_shard([path], rank=1, cache_dir=cache_dir)
        ok &= check("third call warm again", r3.warm, True)
    return ok


def test_invalidation_on_limit_change() -> bool:
    print("\n[load_or_build_shard — limit change invalidates cache]")
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "cache"
        path = Path(td) / "f.csv"
        write_csv(path, [sample_row(i) for i in range(1, 51)])

        r1 = load_or_build_shard([path], rank=1, cache_dir=cache_dir, limit_per_file=10)
        ok  = check("limit=10 cold",       r1.warm, False)
        ok &= check("limit=10 -> 10 rows", len(r1.shard), 10)

        # Same files, different limit -> must rebuild
        r2 = load_or_build_shard([path], rank=1, cache_dir=cache_dir, limit_per_file=20)
        ok &= check("limit=20 cold",       r2.warm, False)
        ok &= check("limit=20 -> 20 rows", len(r2.shard), 20)

        # Restore the original limit -> the limit=10 key was overwritten
        # by the limit=20 write, so this is also a cold build
        r3 = load_or_build_shard([path], rank=1, cache_dir=cache_dir, limit_per_file=10)
        ok &= check("back to limit=10 cold again", r3.warm, False)
    return ok


def test_corrupt_pickle_falls_through() -> bool:
    print("\n[load_or_build_shard — corrupt pickle triggers cold rebuild]")
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "cache"
        path = Path(td) / "f.csv"
        write_csv(path, [sample_row(i) for i in range(1, 6)])

        r1 = load_or_build_shard([path], rank=1, cache_dir=cache_dir)
        ok  = check("first call cold", r1.warm, False)

        # Truncate the pickle to a few junk bytes — keep the .key.json
        # intact so the dispatch logic would normally choose the warm
        # path. The load failure must fall through to cold rebuild.
        with shard_pickle_path(1, cache_dir).open("wb") as fh:
            fh.write(b"not a gzip pickle")

        captured: list[str] = []
        r2 = load_or_build_shard(
            [path], rank=1, cache_dir=cache_dir, on_progress=captured.append,
        )
        ok &= check("warm-load failed line emitted",
                    any("warm-load failed" in m for m in captured), True)
        ok &= check("second call cold (fall-through)", r2.warm, False)
        ok &= check("shard contents recovered",       len(r2.shard), 5)
    return ok


def test_corrupt_key_treated_as_miss() -> bool:
    print("\n[load_or_build_shard — corrupt key file treated as cache miss]")
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "cache"
        path = Path(td) / "f.csv"
        write_csv(path, [sample_row(i) for i in range(1, 6)])

        r1 = load_or_build_shard([path], rank=1, cache_dir=cache_dir)
        ok  = check("first cold", r1.warm, False)

        # Junk the JSON
        with shard_key_path(1, cache_dir).open("w") as fh:
            fh.write("{not valid json")

        r2 = load_or_build_shard([path], rank=1, cache_dir=cache_dir)
        ok &= check("corrupt key -> cold rebuild", r2.warm, False)
    return ok


def test_cache_files_independent_per_rank() -> bool:
    print("\n[load_or_build_shard — rank determines cache file name]")
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "cache"
        path1 = Path(td) / "one.csv"
        path2 = Path(td) / "two.csv"
        write_csv(path1, [sample_row(i, make="BMW")  for i in range(1, 4)])
        write_csv(path2, [sample_row(i, make="FORD") for i in range(1, 6)])

        r1 = load_or_build_shard([path1], rank=1, cache_dir=cache_dir)
        r2 = load_or_build_shard([path2], rank=2, cache_dir=cache_dir)

        ok  = check("rank-1 pickle exists",
                    shard_pickle_path(1, cache_dir).exists(), True)
        ok &= check("rank-2 pickle exists",
                    shard_pickle_path(2, cache_dir).exists(), True)
        ok &= check("rank-1 shard size",  len(r1.shard), 3)
        ok &= check("rank-2 shard size",  len(r2.shard), 5)

        # Rank 1 warm-loads from its own cache, Rank 2 from its own.
        r1b = load_or_build_shard([path1], rank=1, cache_dir=cache_dir)
        r2b = load_or_build_shard([path2], rank=2, cache_dir=cache_dir)
        ok &= check("rank-1 warm",  r1b.warm, True)
        ok &= check("rank-2 warm",  r2b.warm, True)
    return ok


def test_atomic_write_no_tmp_leftover() -> bool:
    print("\n[load_or_build_shard — atomic writes leave no .tmp]")
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "cache"
        path = Path(td) / "f.csv"
        write_csv(path, [sample_row(i) for i in range(1, 6)])

        load_or_build_shard([path], rank=1, cache_dir=cache_dir)
        load_or_build_shard([path], rank=1, cache_dir=cache_dir)  # warm
        # Re-trigger a cold rebuild by editing
        write_csv(path, [sample_row(i) for i in range(1, 21)])
        new_mtime = time.time() + 10
        os.utime(path, (new_mtime, new_mtime))
        load_or_build_shard([path], rank=1, cache_dir=cache_dir)

        leftover = list(cache_dir.glob("*.tmp"))
        return check("no .tmp files anywhere in cache_dir", leftover, [])


def test_empty_file_list_no_cache_writes() -> bool:
    print("\n[load_or_build_shard — empty file list yields empty shard]")
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "cache"
        r = load_or_build_shard([], rank=5, cache_dir=cache_dir)
        ok  = check("empty shard",          len(r.shard), 0)
        ok &= check("warm=False on cold",   r.warm,       False)
        # Cache files still get written so the empty-shard state itself
        # is cached (subsequent calls are warm). This is intentional —
        # workers with no files should not pay any startup cost on
        # repeated runs either.
        ok &= check("pickle written for empty shard",
                    shard_pickle_path(5, cache_dir).exists(), True)
        r2 = load_or_build_shard([], rank=5, cache_dir=cache_dir)
        ok &= check("second call warm",     r2.warm, True)
        ok &= check("second shard empty",   len(r2.shard), 0)
    return ok


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 64)
    print("Phase 5 verification: loader + cache")
    print("=" * 64)
    groups = [
        test_assign_even_split(),
        test_assign_uneven_split(),
        test_assign_more_workers_than_files(),
        test_assign_empty_file_list(),
        test_assign_zero_workers_rejected(),
        test_build_empty_file_list(),
        test_build_single_file(),
        test_build_multiple_files_combined(),
        test_build_respects_limit(),
        test_build_progress_callback(),
        test_key_stable_for_same_inputs(),
        test_key_changes_on_limit_change(),
        test_key_changes_on_mtime_change(),
        test_key_changes_on_size_change(),
        test_key_changes_on_file_order(),
        test_cold_then_warm(),
        test_invalidation_on_file_change(),
        test_invalidation_on_limit_change(),
        test_corrupt_pickle_falls_through(),
        test_corrupt_key_treated_as_miss(),
        test_cache_files_independent_per_rank(),
        test_atomic_write_no_tmp_leftover(),
        test_empty_file_list_no_cache_writes(),
    ]
    all_ok = all(groups)
    print("\n" + "=" * 64)
    print(("ALL CHECKS PASSED" if all_ok else "FAILURES DETECTED") +
          f"  ({sum(groups)}/{len(groups)} groups OK)")
    print("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
