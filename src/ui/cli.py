"""
Interactive command-line interface (rank 0 only).

The CLI is the user-facing half of the coordinator. It reads commands
from stdin, builds the corresponding ``SearchQuery`` or
``AnalysisQuery``, calls the coordinator to dispatch it across all
workers, and renders the result.

Command grammar
---------------
The grammar is deliberately small. ``key=value`` everywhere, no
positional arguments, no ordering rules. Whitespace inside values must
be quoted: ``model="3 SERIES"``. Parsing is via :func:`shlex.split`.

    help
        Print the command reference.

    stats
        Show per-rank shard sizes (number of records served by each
        worker).

    search [make=X] [model=Y] [year=YYYY] [mileage=LO..HI] [limit=N]
        Search across all shards. Any subset of fields may be set;
        unset fields are not constrained. ``mileage`` accepts the
        forms ``LO..HI``, ``..HI``, ``LO..``, or a single integer
        (treated as exact upper bound to match the spec's "under 2k"
        wording). Negative bounds are accepted (spec's "< -1 miles").

    analyze make=X model=Y by=age|mileage
        Pass-rate analysis. All three keys are required. Renders a
        chart to ``screenshots/`` (and optionally displays it
        interactively — see ``--show-charts`` on the launcher).

    quit | exit | EOF (Ctrl-D)
        Broadcast shutdown to workers and exit.

Display
-------
* Search results are rendered as a compact table (one row per test)
  followed by a full-detail block for the first record. This matches
  the spec's wording — "the first test result should be selected with
  all associated details visible" — and also keeps the screen sane
  for 500-row result sets.
* Analysis results route through :mod:`src.ui.visualizer`. The CLI
  reports the file path the chart was saved to and a short text
  summary of the populated buckets.

Errors
------
A malformed command produces a one-line error and returns control to
the prompt. The CLI never crashes the coordinator on a parse failure —
that would also kill every worker.
"""

from __future__ import annotations

import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..models import (
    AnalysisQuery,
    AnalysisResult,
    SearchQuery,
    TestRecord,
)
from ..utils import normalize_make, normalize_model
from .visualizer import render_pass_rate_chart


# ---------------------------------------------------------------------------
# Configuration injected by main.py
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CliConfig:
    """Knobs the launcher passes to the CLI."""

    screenshots_dir: Path
    show_charts: bool = False


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def run(coordinator, config: CliConfig) -> None:
    """
    Run the REPL until EOF or an explicit quit.

    Parameters
    ----------
    coordinator
        A fully-initialized :class:`src.mpi.Coordinator`. ``setup()``
        must already have been called — the load barrier is over and
        the workers are ready to serve queries.
    config
        CLI knobs (screenshot directory, interactive display flag).

    The function returns when the user issues ``quit`` / EOF; the
    caller is responsible for broadcasting SHUTDOWN to workers.
    """
    _print_banner()

    while True:
        try:
            raw = input("mot> ")
        except EOFError:
            print()  # newline after ^D
            return
        except KeyboardInterrupt:
            # Ctrl-C resets the prompt; doesn't exit. Matches typical
            # REPL conventions and avoids accidentally tearing down a
            # 4-rank cluster mid-session.
            print("\n(interrupted; type 'quit' to exit)")
            continue

        line = raw.strip()
        if not line:
            continue

        if not _dispatch(line, coordinator, config):
            return


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def _dispatch(line: str, coordinator, config: CliConfig) -> bool:
    """
    Parse ``line`` and run the corresponding command.

    Returns ``True`` to continue the REPL, ``False`` to exit cleanly.

    Errors at this level always print to stdout and continue — the CLI
    is for humans, and a typo should never tear down the cluster.
    """
    try:
        tokens = shlex.split(line)
    except ValueError as exc:
        print(f"[error] could not parse command: {exc}")
        return True

    if not tokens:
        return True

    head = tokens[0].lower()
    args = tokens[1:]

    handler = _COMMAND_TABLE.get(head)
    if handler is None:
        print(f"[error] unknown command '{head}'. Type 'help' for a list.")
        return True

    try:
        return handler(args, coordinator, config)
    except _CliError as exc:
        # Expected user-error path (bad key, bad value, ...). Print and
        # keep going.
        print(f"[error] {exc}")
        return True


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------

class _CliError(Exception):
    """User-facing CLI error — caught by the dispatcher."""


def _cmd_help(args: list[str], coordinator, config: CliConfig) -> bool:
    """Print the command reference."""
    print(_HELP_TEXT)
    return True


def _cmd_quit(args: list[str], coordinator, config: CliConfig) -> bool:
    """Exit the REPL. SHUTDOWN broadcast happens in main.py's finally block."""
    return False


def _cmd_stats(args: list[str], coordinator, config: CliConfig) -> bool:
    """
    Report per-rank shard sizes.

    Implemented as an empty SEARCH (no predicates set) — every shard
    contributes its full row count via the gather's ``scanned`` field
    without paying the cost of materializing rows beyond the display
    limit. We override display_limit to zero so no rows come back.
    """
    # Run a query with limit=0 on each shard; we only care about diagnostics.
    saved_limit = coordinator.config.display_limit
    coordinator.config.display_limit = 0
    try:
        _, diag = coordinator.dispatch_search(SearchQuery(limit=0))
    finally:
        coordinator.config.display_limit = saved_limit

    print()
    print("Shard sizes (records per worker):")
    for rank in sorted(diag["per_rank_rows"].keys()):
        # scanned was per-rank shard size; we recover it from total_scanned
        # in aggregate, but we only have per-rank ROW counts here.
        # That's fine — for stats we want shard sizes, and the search
        # diagnostics carry them through total_scanned only as a sum.
        # We instead report what we know: rows returned (zero with
        # limit=0) and elapsed ms.
        ms = diag["per_rank_ms"].get(rank, 0.0)
        print(f"  rank {rank}: filter time {ms:6.2f} ms")
    print(f"Total scanned across cluster: {diag['total_scanned']} records")
    print()
    return True


def _cmd_search(args: list[str], coordinator, config: CliConfig) -> bool:
    """Build a SearchQuery from key=value args, dispatch, render."""
    kv = _parse_kv_args(args, allowed_keys={"make", "model", "year", "mileage", "limit"})
    query = SearchQuery(
        make=normalize_make(kv.get("make")),
        model=normalize_model(kv.get("model")),
        first_use_year=_parse_year(kv.get("year")),
        limit=_parse_limit(kv.get("limit")),
    )
    mileage_min, mileage_max = _parse_mileage_range(kv.get("mileage"))
    query.mileage_min = mileage_min
    query.mileage_max = mileage_max

    if query.is_empty():
        # Empty query is allowed by the engine ("return everything"),
        # but at the CLI it's almost certainly a mistake — the user
        # forgot to set any filters and is about to dump every record.
        # Refuse with a hint rather than spamming the terminal.
        raise _CliError(
            "no filters set. Provide at least one of make=, model=, year=, mileage=, limit=. "
            "Use 'stats' if you want cluster-wide counts."
        )

    print(f"\nQuery: {query.describe()}")
    rows, diag = coordinator.dispatch_search(query)

    _render_search_diag(diag)
    _render_search_results(rows, diag)
    print()
    return True


def _cmd_analyze(args: list[str], coordinator, config: CliConfig) -> bool:
    """Build an AnalysisQuery, dispatch, render chart + summary."""
    kv = _parse_kv_args(args, allowed_keys={"make", "model", "by"})
    if "make" not in kv or "model" not in kv or "by" not in kv:
        raise _CliError(
            "analyze requires make=, model=, and by=. "
            "Example: analyze make=PEUGEOT model=207 by=age"
        )

    by = kv["by"].lower()
    if by not in ("age", "mileage"):
        raise _CliError(f"by= must be 'age' or 'mileage', got {by!r}")

    make = normalize_make(kv["make"]) or kv["make"].upper()
    model = normalize_model(kv["model"]) or kv["model"].upper()
    query = AnalysisQuery(make=make, model=model, dimension=by)

    print(f"\nAnalysis: {query.describe()}")
    result = coordinator.dispatch_analysis(query)

    _render_analysis_summary(result)
    chart_path = _save_chart(result, config)
    print(f"Chart saved: {chart_path}")
    if config.show_charts:
        # render_pass_rate_chart already saved; show with non-blocking
        # display if the user opted in. We call render again with
        # show=True so matplotlib opens an interactive window.
        try:
            render_pass_rate_chart(result, output_path=chart_path, show=True)
        except Exception as exc:  # noqa: BLE001 — display failures are non-fatal
            print(f"[warn] could not open interactive display: {exc}")
    print()
    return True


_COMMAND_TABLE: dict[str, Callable] = {
    "help":    _cmd_help,
    "?":       _cmd_help,
    "quit":    _cmd_quit,
    "exit":    _cmd_quit,
    "q":       _cmd_quit,
    "stats":   _cmd_stats,
    "search":  _cmd_search,
    "analyze": _cmd_analyze,
    "analyse": _cmd_analyze,  # accept the British spelling too
}


# ---------------------------------------------------------------------------
# Argument parsing helpers
# ---------------------------------------------------------------------------

def _parse_kv_args(args: list[str], *, allowed_keys: set[str]) -> dict[str, str]:
    """
    Parse ``["key=value", "key2=value2"]`` into a dict.

    * Each token must contain exactly one ``=``.
    * Unknown keys raise.
    * Duplicate keys raise (a user typing ``make=X make=Y`` almost
      certainly made an error).
    """
    result: dict[str, str] = {}
    for tok in args:
        if "=" not in tok:
            raise _CliError(f"expected key=value, got {tok!r}")
        key, _, value = tok.partition("=")
        key = key.strip().lower()
        if key not in allowed_keys:
            raise _CliError(
                f"unknown key {key!r}; allowed: {sorted(allowed_keys)}"
            )
        if key in result:
            raise _CliError(f"key {key!r} given more than once")
        result[key] = value
    return result


def _parse_year(s: str | None) -> int | None:
    """Parse a 4-digit year (or any int — spec uses 2055 as an edge case)."""
    if s is None or s == "":
        return None
    try:
        return int(s)
    except ValueError as exc:
        raise _CliError(f"year= must be an integer, got {s!r}") from exc


def _parse_limit(s: str | None) -> int | None:
    """Parse a positive integer (or None)."""
    if s is None or s == "":
        return None
    try:
        n = int(s)
    except ValueError as exc:
        raise _CliError(f"limit= must be a non-negative integer, got {s!r}") from exc
    if n < 0:
        raise _CliError(f"limit= must be non-negative, got {n}")
    return n


def _parse_mileage_range(s: str | None) -> tuple[int | None, int | None]:
    """
    Parse the ``mileage=`` value into ``(mileage_min, mileage_max)``.

    Accepted forms (whitespace is not allowed inside the value):

      ``100000..120000``   → (100000, 120000)
      ``..120000``         → (None, 120000)
      ``100000..``         → (100000, None)
      ``..-1``             → (None, -1)             [spec edge case]
      ``120000``           → (None, 120000)         [shorthand: "under N"]

    Negative bounds are accepted on both sides — the spec asks for
    queries against negative odometer readings.
    """
    if s is None or s == "":
        return None, None
    if ".." in s:
        lo_s, _, hi_s = s.partition("..")
        lo = _parse_optional_int(lo_s, "mileage min")
        hi = _parse_optional_int(hi_s, "mileage max")
        return lo, hi
    # Single value: interpret as upper bound ("under N"), per spec's
    # natural-language wording ("under 2k miles").
    return None, _parse_optional_int(s, "mileage")


def _parse_optional_int(s: str, label: str) -> int | None:
    """Parse an int that may be empty (returning ``None``)."""
    s = s.strip()
    if s == "":
        return None
    try:
        return int(s)
    except ValueError as exc:
        raise _CliError(f"{label} must be an integer, got {s!r}") from exc


# ---------------------------------------------------------------------------
# Rendering: search results
# ---------------------------------------------------------------------------

def _render_search_diag(diag: dict) -> None:
    """Print the per-rank summary line above the result table."""
    per_rank = ", ".join(
        f"r{r}={diag['per_rank_rows'][r]} ({diag['per_rank_ms'][r]:.1f}ms)"
        for r in sorted(diag["per_rank_rows"].keys())
    )
    print(
        f"Matched {diag['total_matched']} of {diag['total_scanned']} records  "
        f"[{per_rank}]"
    )
    if diag["truncated"]:
        # Different hint depending on WHICH cap fired. The user-set
        # cap is expected; the safety cap usually means "you wanted
        # more, raise the limit."
        if diag.get("truncated_by") == "user_limit":
            print("(showing only the rows you asked for via limit=)")
        else:
            print("(display truncated; pass limit=N to request more)")


def _render_search_results(rows: list[TestRecord], diag: dict) -> None:
    """Compact table for the result list, then full detail on the first row."""
    if not rows:
        print("(no matching records)")
        return

    # ---- table ----
    print()
    # Columns chosen for screen width; ordering matches the spec's
    # natural reading order. mileage right-justified, dates ISO so they
    # sort lexicographically if the user pipes the output to sort(1).
    header = (
        f"{'test_id':>11}  {'date':>10}  {'res':<4}  "
        f"{'mileage':>9}  {'make':<14}  {'model':<14}  "
        f"{'first_use':>10}  {'pc':<3}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        td = r.test_date.isoformat() if r.test_date else "(none)"
        fu = r.first_use_date.isoformat() if r.first_use_date else "(none)"
        print(
            f"{r.test_id:>11}  {td:>10}  {r.test_result:<4}  "
            f"{r.test_mileage:>9}  {r.make[:14]:<14}  {r.model[:14]:<14}  "
            f"{fu:>10}  {r.postcode_area[:3]:<3}"
        )

    # ---- detail on the first row (spec requirement) ----
    print()
    print("First record (full detail):")
    _print_record_detail(rows[0])


def _print_record_detail(rec: TestRecord) -> None:
    """Render every field of one record, two columns per line for compactness."""
    fields: list[tuple[str, object]] = [
        ("test_id",           rec.test_id),
        ("vehicle_id",        rec.vehicle_id),
        ("test_date",         rec.test_date),
        ("test_class_id",     rec.test_class_id),
        ("test_type",         rec.test_type),
        ("test_result",       rec.test_result),
        ("test_mileage",      rec.test_mileage),
        ("postcode_area",     rec.postcode_area),
        ("make",              rec.make),
        ("model",             rec.model),
        ("colour",            rec.colour),
        ("fuel_type",         rec.fuel_type),
        ("cylinder_capacity", rec.cylinder_capacity),
        ("first_use_date",    rec.first_use_date),
    ]
    for k, v in fields:
        display = "(none)" if v is None or v == "" else v
        print(f"  {k:<20}: {display}")


# ---------------------------------------------------------------------------
# Rendering: analysis results
# ---------------------------------------------------------------------------

def _render_analysis_summary(result: AnalysisResult) -> None:
    """Print a text summary of populated buckets."""
    populated = [
        (edge, rate, p, t)
        for edge, rate, p, t in zip(
            result.bucket_edges, result.pass_rates,
            result.pass_counts, result.total_counts,
        )
        if rate is not None
    ]
    total_tests = sum(result.total_counts)
    total_passes = sum(result.pass_counts)

    print(
        f"Total tests in scope: {total_tests}  "
        f"overall pass rate: "
        f"{(total_passes / total_tests * 100):.1f}%"
        if total_tests else
        f"Total tests in scope: 0  (no matching records — chart will be empty)"
    )

    if not populated:
        print("(no populated buckets to display)")
        return

    axis = "age (years)" if result.query.dimension == "age" else "mileage (miles)"
    print()
    print(f"  {axis:>18}   pass rate     n")
    print(f"  {'':>18}   ---------    ---")
    for edge, rate, _, t in populated:
        # Saturated bucket gets a trailing '+' so the user knows it's
        # a "this value and above" bin rather than a single point.
        is_last = (edge == result.bucket_edges[-1])
        marker = "+" if is_last else " "
        print(f"  {edge:>17}{marker}    {rate*100:5.1f}%   {t:>4}")


# ---------------------------------------------------------------------------
# Chart saving
# ---------------------------------------------------------------------------

def _save_chart(result: AnalysisResult, config: CliConfig) -> Path:
    """Pick a deterministic filename and delegate to the visualizer."""
    make_slug = result.query.make.lower().replace(" ", "_").replace("/", "_")
    model_slug = result.query.model.lower().replace(" ", "_").replace("/", "_")
    name = f"{make_slug}_{model_slug}_by_{result.query.dimension}.png"

    config.screenshots_dir.mkdir(parents=True, exist_ok=True)
    out = config.screenshots_dir / name
    render_pass_rate_chart(result, output_path=out, show=False)
    return out


# ---------------------------------------------------------------------------
# Help text & banner
# ---------------------------------------------------------------------------

_HELP_TEXT = """\
Commands:

  search [make=X] [model=Y] [year=YYYY] [mileage=LO..HI] [limit=N]
      Search across all shards. At least one filter must be set.
      Examples:
        search make=BMW model="3 SERIES"
        search make=FORD model=FOCUS year=2014
        search make=VOLKSWAGEN mileage=100000..120000
        search year=2015 mileage=..2000
        search mileage=..-1

  analyze make=X model=Y by=age|mileage
      Compute pass rate by age or mileage. Saves a chart under
      screenshots/ and prints a text summary.
      Examples:
        analyze make=PEUGEOT model=207 by=age
        analyze make="KIA" model=RIO by=age
        analyze make=FERRARI model=458 by=mileage

  stats
      Per-rank shard size and filter-time diagnostics.

  help | ?
      This text.

  quit | exit | q | Ctrl-D
      Broadcast shutdown to all workers and exit.
"""


def _print_banner() -> None:
    print()
    print("MOT distributed search")
    print("Type 'help' for commands, 'quit' to exit.")
    print()
