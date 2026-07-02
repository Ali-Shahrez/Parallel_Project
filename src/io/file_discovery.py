"""
Locate the MOT CSV files the application should ingest.

The spec mandates two things relevant to this module:

1.  **Relative paths only.** The data directory is resolved relative to
    the project root, not from absolute paths embedded in code. This
    keeps the project portable between machines (the spec test queries
    will be re-run in the grader's environment).
2.  **Test-results dataset only, not the failure-items dataset.** The DfT
    publishes a second file per year listing the individual failure
    items for each failed test. The spec says explicitly: "You will be
    working only with the test results dataset, and not the failure
    item dataset." We default to filtering out filenames that look like
    failure-item files so the user isn't silently double-counting.

The interface is intentionally tiny: one function returning a sorted
list of ``Path`` objects. No registry, no scanner class, no caching —
discovery runs once at start-up and the result is consumed immediately.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

# Project root is two directories above this file:
#   src/io/file_discovery.py  ->  src/io  ->  src  ->  <project root>
_PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Default location for the unzipped DfT CSVs. The user is expected to
# place the downloaded files here (the README will say so). Using a
# relative-to-project path keeps cross-machine runs reproducible.
DEFAULT_DATA_DIR: Path = _PROJECT_ROOT / "data"

# Filename substrings that mark a file as a *failure-items* dataset
# rather than a *test-results* dataset. Matched case-insensitively
# against the file name (not the full path).
#
# The DfT files are typically named:
#     dft_test_result_<yyyy>.csv      <-- we want these
#     dft_test_item_<yyyy>.csv        <-- failure items, exclude
# So 'item' on its own is the safer discriminator than 'failure' (some
# years use neither word and rely on 'item' vs 'result').
_DEFAULT_EXCLUDE_TOKENS: tuple[str, ...] = ("item", "failure")


def discover_csv_files(
    data_dir: Path | None = None,
    *,
    exclude_tokens: Iterable[str] = _DEFAULT_EXCLUDE_TOKENS,
) -> list[Path]:
    """
    Return a sorted list of CSV file paths in ``data_dir``.

    Parameters
    ----------
    data_dir
        Directory to scan. Defaults to ``<project_root>/data``. The
        directory itself need not exist — a missing directory yields an
        empty list rather than an error, which is what we want during
        unit tests and on a fresh checkout.
    exclude_tokens
        Iterable of lower-case substrings; any file whose lower-cased
        name contains one of these tokens is skipped. Defaults to
        ``("item", "failure")`` so the failure-items dataset is filtered
        out automatically. Pass an empty tuple to disable filtering.

    Returns
    -------
    list[Path]
        Paths, sorted lexicographically. Sorting matters because workers
        are assigned files by index (round-robin in Phase 3) and we want
        the same file to land on the same worker rank across runs.
    """
    root = (data_dir or DEFAULT_DATA_DIR).resolve()
    if not root.is_dir():
        return []

    tokens = tuple(t.lower() for t in exclude_tokens if t)

    discovered: list[Path] = []
    for entry in root.iterdir():
        if not entry.is_file():
            continue
        if entry.suffix.lower() != ".csv":
            continue
        if _matches_any_token(entry.name.lower(), tokens):
            continue
        discovered.append(entry)

    return sorted(discovered)


def _matches_any_token(name_lower: str, tokens: tuple[str, ...]) -> bool:
    """True if ``name_lower`` contains any of the lower-cased exclude tokens."""
    return any(tok in name_lower for tok in tokens)


def project_root() -> Path:
    """
    Return the project root as a ``Path``.

    Exposed so other modules (loader, cache serializer) don't have to
    re-derive it from ``__file__`` arithmetic.
    """
    return _PROJECT_ROOT
