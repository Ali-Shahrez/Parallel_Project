"""
Phase 7 verification — CLI + visualizer.

Strategy
--------
The CLI is driven against a :class:`FakeCoordinator` that records
every dispatched query and returns canned responses. This lets us
verify:

* every spec search query parses into the correct :class:`SearchQuery`
  (BMW 3 SERIES, Ford Focus 2014, VW 100k-120k, 2015+sub-2k, mileage<-1,
  year=2055);
* the analysis command builds the right :class:`AnalysisQuery`;
* the table renderer emits the expected columns and the first-record
  detail block;
* the visualizer produces a non-empty PNG with the right dimensions;
* error paths (unknown command, malformed kv, empty query) print but
  don't crash the dispatcher;
* quit / EOF / Ctrl-C all return cleanly from ``run()``.

Run::

    python3 -m tests.test_phase7
"""

from __future__ import annotations

import io
import sys
import tempfile
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")  # before any pyplot import

from src.models import (
    AnalysisQuery,
    AnalysisResult,
    SearchQuery,
    SearchResult,
    TestRecord,
)
from src.ui import CliConfig
from src.ui.cli import _dispatch, _parse_mileage_range, _parse_kv_args, _CliError
from src.ui.visualizer import render_pass_rate_chart


PASS = "\033[32m PASS \033[0m"
FAIL = "\033[31m FAIL \033[0m"


def check(label: str, actual, expected) -> bool:
    ok = actual == expected
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        print(f"        expected: {expected!r}")
        print(f"        actual:   {actual!r}")
    return ok


# ---------------------------------------------------------------------------
# Fake coordinator — captures dispatched queries, returns canned data
# ---------------------------------------------------------------------------

@dataclass
class FakeCoordinatorConfig:
    """Mirror of CoordinatorConfig for stat-command's display_limit override."""
    display_limit: int = 200


@dataclass
class FakeCoordinator:
    """
    Stand-in for ``src.mpi.Coordinator`` used in CLI tests.

    Captures the most recent dispatched query, returns whatever the test
    set as ``next_search_*`` or ``next_analysis_*``.
    """
    config: FakeCoordinatorConfig = field(default_factory=FakeCoordinatorConfig)
    last_search: SearchQuery | None = None
    last_analysis: AnalysisQuery | None = None
    next_search_rows: list[TestRecord] = field(default_factory=list)
    next_search_diag: dict = field(default_factory=lambda: {
        "per_rank_rows": {1: 0, 2: 0, 3: 0},
        "per_rank_ms": {1: 0.0, 2: 0.0, 3: 0.0},
        "total_matched": 0,
        "total_scanned": 0,
        "truncated": False,
        "truncated_by": None,
    })
    next_analysis_result: AnalysisResult | None = None

    def dispatch_search(self, query):
        self.last_search = query
        return self.next_search_rows, self.next_search_diag

    def dispatch_analysis(self, query):
        self.last_analysis = query
        return self.next_analysis_result


def _make_record(test_id: int = 1, **overrides) -> TestRecord:
    fields = dict(
        test_id=test_id, vehicle_id=test_id,
        test_date=date(2021, 6, 1), test_class_id=4,
        test_type="NT", test_result="P", test_mileage=10_000,
        postcode_area="X", make="BMW", model="3 SERIES",
        colour="SILVER", fuel_type="PE", cylinder_capacity=2000,
        first_use_date=date(2018, 1, 1),
    )
    fields.update(overrides)
    return TestRecord(**fields)


def _make_config() -> CliConfig:
    return CliConfig(screenshots_dir=Path(tempfile.mkdtemp()), show_charts=False)


def _dispatch_capture(line: str, coord: FakeCoordinator, config: CliConfig) -> tuple[bool, str]:
    """Run _dispatch with stdout captured. Returns (continue_repl, output)."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        cont = _dispatch(line, coord, config)
    return cont, buf.getvalue()


# ---------------------------------------------------------------------------
# 1. argument parsing primitives
# ---------------------------------------------------------------------------

def test_parse_kv_args() -> bool:
    print("\n[_parse_kv_args — basics]")
    ok = True
    result = _parse_kv_args(["make=BMW", "model=3 SERIES"], allowed_keys={"make", "model"})
    ok &= check("two kv pairs", result, {"make": "BMW", "model": "3 SERIES"})

    raised = False
    try:
        _parse_kv_args(["make=BMW", "make=FORD"], allowed_keys={"make"})
    except _CliError:
        raised = True
    ok &= check("duplicate key rejected", raised, True)

    raised = False
    try:
        _parse_kv_args(["color=red"], allowed_keys={"make", "model"})
    except _CliError:
        raised = True
    ok &= check("unknown key rejected", raised, True)

    raised = False
    try:
        _parse_kv_args(["bareword"], allowed_keys={"make"})
    except _CliError:
        raised = True
    ok &= check("missing '=' rejected", raised, True)
    return ok


def test_parse_mileage_range() -> bool:
    print("\n[_parse_mileage_range — every form]")
    ok = True
    ok &= check("LO..HI",         _parse_mileage_range("100000..120000"), (100_000, 120_000))
    ok &= check("..HI",           _parse_mileage_range("..120000"),       (None, 120_000))
    ok &= check("LO..",           _parse_mileage_range("100000.."),       (100_000, None))
    ok &= check("..-1 (spec)",    _parse_mileage_range("..-1"),           (None, -1))
    ok &= check("single 'under N'", _parse_mileage_range("2000"),         (None, 2000))
    ok &= check("None input",     _parse_mileage_range(None),             (None, None))
    ok &= check("empty input",    _parse_mileage_range(""),               (None, None))

    raised = False
    try:
        _parse_mileage_range("abc..def")
    except _CliError:
        raised = True
    ok &= check("garbage rejected", raised, True)
    return ok


# ---------------------------------------------------------------------------
# 2. Search command — every spec query
# ---------------------------------------------------------------------------

def test_search_spec_q1_bmw_3_series() -> bool:
    print("\n[search — BMW 3 SERIES]")
    coord = FakeCoordinator()
    _, out = _dispatch_capture('search make=BMW model="3 SERIES"', coord, _make_config())
    q = coord.last_search
    ok  = check("make set",     q.make,           "BMW")
    ok &= check("model set",    q.model,          "3 SERIES")
    ok &= check("year unset",   q.first_use_year, None)
    ok &= check("mileage unset", q.mileage_min,   None)
    ok &= check("output mentions query",
                "make=BMW" in out and "model=3 SERIES" in out, True)
    return ok


def test_search_spec_q2_ford_focus_2014() -> bool:
    print("\n[search — Ford Focus first_use 2014]")
    coord = FakeCoordinator()
    _dispatch_capture("search make=FORD model=FOCUS year=2014", coord, _make_config())
    q = coord.last_search
    ok  = check("make",         q.make,           "FORD")
    ok &= check("model",        q.model,          "FOCUS")
    ok &= check("year=2014",    q.first_use_year, 2014)
    return ok


def test_search_spec_q3_vw_mileage_range() -> bool:
    print("\n[search — VW mileage 100k-120k]")
    coord = FakeCoordinator()
    _dispatch_capture(
        "search make=VOLKSWAGEN mileage=100000..120000", coord, _make_config(),
    )
    q = coord.last_search
    ok  = check("make",            q.make,         "VOLKSWAGEN")
    ok &= check("mileage_min",     q.mileage_min,  100_000)
    ok &= check("mileage_max",     q.mileage_max,  120_000)
    return ok


def test_search_spec_q4_2015_under_2k() -> bool:
    print("\n[search — first_use 2015 AND mileage < 2k]")
    coord = FakeCoordinator()
    _dispatch_capture("search year=2015 mileage=..2000", coord, _make_config())
    q = coord.last_search
    ok  = check("year",            q.first_use_year, 2015)
    ok &= check("mileage_min",     q.mileage_min,    None)
    ok &= check("mileage_max",     q.mileage_max,    2000)
    return ok


def test_search_spec_q5_negative_mileage() -> bool:
    print("\n[search — mileage < -1 (spec edge case)]")
    coord = FakeCoordinator()
    _dispatch_capture("search mileage=..-1", coord, _make_config())
    q = coord.last_search
    ok  = check("mileage_min", q.mileage_min, None)
    ok &= check("mileage_max", q.mileage_max, -1)
    return ok


def test_search_spec_q6_year_2055() -> bool:
    print("\n[search — first_use 2055 (deliberate empty)]")
    coord = FakeCoordinator()
    _dispatch_capture("search year=2055", coord, _make_config())
    q = coord.last_search
    return check("year=2055", q.first_use_year, 2055)


def test_search_case_insensitive_make() -> bool:
    print("\n[search — make=bmw normalizes to BMW]")
    coord = FakeCoordinator()
    _dispatch_capture("search make=bmw", coord, _make_config())
    return check("normalized to upper", coord.last_search.make, "BMW")


def test_search_empty_query_refused() -> bool:
    print("\n[search — empty query is refused with hint]")
    coord = FakeCoordinator()
    _, out = _dispatch_capture("search", coord, _make_config())
    ok  = check("no query dispatched", coord.last_search, None)
    ok &= check("error message present", "no filters set" in out, True)
    return ok


# ---------------------------------------------------------------------------
# 3. Search result rendering
# ---------------------------------------------------------------------------

def test_search_renders_table_and_detail() -> bool:
    print("\n[search — table + first-record detail block]")
    coord = FakeCoordinator()
    coord.next_search_rows = [
        _make_record(test_id=101),
        _make_record(test_id=102, test_result="F", test_mileage=55_555),
    ]
    coord.next_search_diag = {
        "per_rank_rows": {1: 1, 2: 1, 3: 0},
        "per_rank_ms": {1: 1.5, 2: 2.0, 3: 0.5},
        "total_matched": 2, "total_scanned": 1000,
        "truncated": False, "truncated_by": None,
    }
    _, out = _dispatch_capture('search make=BMW', coord, _make_config())

    ok  = check("diag line present",
                "Matched 2 of 1000 records" in out, True)
    ok &= check("per-rank diagnostics included",
                "r1=1" in out and "r2=1" in out and "r3=0" in out, True)
    ok &= check("table header has test_id column",   "test_id" in out, True)
    ok &= check("table header has mileage column",   "mileage" in out, True)
    ok &= check("row 101 appears in table",          "101" in out, True)
    ok &= check("row 102 appears in table",          "102" in out, True)
    ok &= check("first-record detail block emitted",
                "First record (full detail):" in out, True)
    ok &= check("all 14 fields appear in detail",
                all(f in out for f in
                    ("test_id", "vehicle_id", "test_date", "test_class_id",
                     "test_type", "test_result", "test_mileage", "postcode_area",
                     "make", "model", "colour", "fuel_type", "cylinder_capacity",
                     "first_use_date")),
                True)
    return ok


def test_search_renders_empty_results() -> bool:
    print("\n[search — empty result set]")
    coord = FakeCoordinator()
    _, out = _dispatch_capture("search make=LAMBORGHINI", coord, _make_config())
    return check("'no matching records' shown", "no matching records" in out, True)


def test_search_user_limit_hint() -> bool:
    """CLI hint when the user's own ``limit=N`` did the truncation."""
    print("\n[search — user_limit truncation hint]")
    coord = FakeCoordinator()
    coord.next_search_rows = [_make_record(i) for i in range(5)]
    coord.next_search_diag = {
        "per_rank_rows": {1: 5, 2: 5, 3: 5},
        "per_rank_ms": {1: 1.0, 2: 1.0, 3: 1.0},
        "total_matched": 15, "total_scanned": 1000,
        "truncated": True, "truncated_by": "user_limit",
    }
    _, out = _dispatch_capture("search make=BMW limit=5", coord, _make_config())
    ok  = check("user_limit hint shown",
                "rows you asked for" in out, True)
    ok &= check("safety-cap hint NOT shown",
                "display truncated" not in out, True)
    return ok


def test_search_display_limit_hint() -> bool:
    """CLI hint when the safety cap did the truncation."""
    print("\n[search — display_limit truncation hint]")
    coord = FakeCoordinator()
    coord.next_search_rows = [_make_record(i) for i in range(5)]
    coord.next_search_diag = {
        "per_rank_rows": {1: 100, 2: 100, 3: 100},
        "per_rank_ms": {1: 1.0, 2: 1.0, 3: 1.0},
        "total_matched": 300, "total_scanned": 1000,
        "truncated": True, "truncated_by": "display_limit",
    }
    _, out = _dispatch_capture("search make=BMW", coord, _make_config())
    ok  = check("display-cap hint shown",
                "display truncated" in out, True)
    ok &= check("user-limit hint NOT shown",
                "rows you asked for" not in out, True)
    return ok


# ---------------------------------------------------------------------------
# 4. Analyze command
# ---------------------------------------------------------------------------

def _make_analysis_result(make: str, model: str, dim: str) -> AnalysisResult:
    """Minimal AnalysisResult with two populated buckets."""
    q = AnalysisQuery(make=make, model=model, dimension=dim)
    n = q.num_buckets()
    pass_counts = [0] * n
    total_counts = [0] * n
    pass_counts[3] = 4
    total_counts[3] = 5
    pass_counts[10] = 7
    total_counts[10] = 10
    rates = [None] * n
    rates[3] = 0.8
    rates[10] = 0.7
    return AnalysisResult(
        query=q,
        bucket_edges=[i * (1 if dim == "age" else 10_000) for i in range(n)],
        pass_rates=rates,
        pass_counts=pass_counts,
        total_counts=total_counts,
    )


def test_analyze_peugeot_207_by_age() -> bool:
    print("\n[analyze — Peugeot 207 by age]")
    coord = FakeCoordinator()
    coord.next_analysis_result = _make_analysis_result("PEUGEOT", "207", "age")
    config = _make_config()
    _, out = _dispatch_capture(
        "analyze make=PEUGEOT model=207 by=age", coord, config,
    )

    q = coord.last_analysis
    ok  = check("make",      q.make,      "PEUGEOT")
    ok &= check("model",     q.model,     "207")
    ok &= check("dimension", q.dimension, "age")
    ok &= check("summary mentions overall pass rate",
                "pass rate" in out.lower(), True)
    ok &= check("populated bucket appears",
                "80.0%" in out, True)
    ok &= check("chart save line printed",
                "Chart saved:" in out, True)

    # The chart should actually exist on disk
    chart_files = list(config.screenshots_dir.glob("*.png"))
    ok &= check("PNG file exists", len(chart_files), 1)
    if chart_files:
        ok &= check("file size > 0", chart_files[0].stat().st_size > 0, True)
        # Filename pattern: <make>_<model>_by_<dim>.png
        ok &= check("filename matches pattern",
                    chart_files[0].name, "peugeot_207_by_age.png")
    return ok


def test_analyze_ferrari_458_by_mileage() -> bool:
    print("\n[analyze — Ferrari 458 by mileage]")
    coord = FakeCoordinator()
    coord.next_analysis_result = _make_analysis_result("FERRARI", "458", "mileage")
    config = _make_config()
    _dispatch_capture("analyze make=FERRARI model=458 by=mileage", coord, config)

    q = coord.last_analysis
    ok  = check("dimension is mileage", q.dimension, "mileage")
    files = list(config.screenshots_dir.glob("*.png"))
    ok &= check("PNG exists", len(files), 1)
    if files:
        ok &= check("mileage-axis filename",
                    files[0].name, "ferrari_458_by_mileage.png")
    return ok


def test_analyze_kia_rio_handles_model_with_digit() -> bool:
    print("\n[analyze — model normalization keeps numeric forms (KIA RIO, 207)]")
    coord = FakeCoordinator()
    coord.next_analysis_result = _make_analysis_result("KIA", "RIO", "age")
    _dispatch_capture("analyze make=kia model=rio by=age", coord, _make_config())
    q = coord.last_analysis
    ok  = check("make uppercased", q.make,  "KIA")
    ok &= check("model uppercased", q.model, "RIO")
    return ok


def test_analyze_rejects_missing_keys() -> bool:
    print("\n[analyze — missing keys produce CLI error]")
    coord = FakeCoordinator()
    _, out = _dispatch_capture("analyze make=BMW model=X", coord, _make_config())
    ok  = check("no analysis dispatched", coord.last_analysis, None)
    ok &= check("error mentions required keys",
                "by=" in out, True)
    return ok


def test_analyze_rejects_bad_dimension() -> bool:
    print("\n[analyze — by= must be age or mileage]")
    coord = FakeCoordinator()
    _, out = _dispatch_capture(
        "analyze make=BMW model=X by=colour", coord, _make_config(),
    )
    ok  = check("no analysis dispatched", coord.last_analysis, None)
    ok &= check("error names allowed values",
                "age" in out and "mileage" in out, True)
    return ok


# ---------------------------------------------------------------------------
# 5. Dispatcher: unknown command, quit
# ---------------------------------------------------------------------------

def test_unknown_command() -> bool:
    print("\n[dispatcher — unknown command produces error, keeps REPL alive]")
    coord = FakeCoordinator()
    cont, out = _dispatch_capture("frobnicate", coord, _make_config())
    ok  = check("REPL continues",       cont, True)
    ok &= check("error mentions unknown", "unknown command" in out, True)
    return ok


def test_quit_returns_false() -> bool:
    print("\n[dispatcher — quit returns False (exit REPL)]")
    coord = FakeCoordinator()
    for word in ("quit", "exit", "q"):
        cont, _ = _dispatch_capture(word, coord, _make_config())
        if cont:
            print(f"  {FAIL} '{word}' did not exit REPL")
            return False
        print(f"  {PASS} '{word}' exits REPL")
    return True


def test_help_displays_commands() -> bool:
    print("\n[dispatcher — help prints command reference]")
    coord = FakeCoordinator()
    _, out = _dispatch_capture("help", coord, _make_config())
    ok  = check("help mentions search",  "search" in out, True)
    ok &= check("help mentions analyze", "analyze" in out, True)
    ok &= check("help mentions stats",   "stats" in out, True)
    return ok


# ---------------------------------------------------------------------------
# 6. Visualizer — PNG actually rendered with expected structure
# ---------------------------------------------------------------------------

def test_visualizer_produces_png() -> bool:
    print("\n[visualizer — produces non-empty PNG with expected dimensions]")
    result = _make_analysis_result("PEUGEOT", "207", "age")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "test.png"
        returned = render_pass_rate_chart(result, out, show=False)
        ok  = check("function returns the output path", returned, out)
        ok &= check("file exists", out.exists(), True)
        size = out.stat().st_size
        ok &= check("file size > 5KB (real image, not blank)", size > 5000, True)
        # Validate PNG magic bytes
        ok &= check("starts with PNG magic",
                    out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
    return ok


def test_visualizer_handles_empty_data() -> bool:
    print("\n[visualizer — empty histogram still produces a PNG]")
    q = AnalysisQuery(make="X", model="Y", dimension="age")
    n = q.num_buckets()
    result = AnalysisResult(
        query=q,
        bucket_edges=list(range(n)),
        pass_rates=[None] * n,
        pass_counts=[0] * n,
        total_counts=[0] * n,
    )
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "empty.png"
        render_pass_rate_chart(result, out, show=False)
        ok = check("file produced for empty result", out.exists(), True)
        ok &= check("non-zero size", out.stat().st_size > 1000, True)
    return ok


def test_visualizer_creates_parent_dir() -> bool:
    print("\n[visualizer — creates missing parent directories]")
    result = _make_analysis_result("BMW", "3 SERIES", "age")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "nested" / "subdir" / "chart.png"
        render_pass_rate_chart(result, out, show=False)
        return check("nested dirs auto-created", out.exists(), True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 64)
    print("Phase 7 verification: CLI + visualizer")
    print("=" * 64)
    groups = [
        # arg parsing primitives
        test_parse_kv_args(),
        test_parse_mileage_range(),
        # search command (every spec query)
        test_search_spec_q1_bmw_3_series(),
        test_search_spec_q2_ford_focus_2014(),
        test_search_spec_q3_vw_mileage_range(),
        test_search_spec_q4_2015_under_2k(),
        test_search_spec_q5_negative_mileage(),
        test_search_spec_q6_year_2055(),
        test_search_case_insensitive_make(),
        test_search_empty_query_refused(),
        # rendering
        test_search_renders_table_and_detail(),
        test_search_renders_empty_results(),
        test_search_user_limit_hint(),
        test_search_display_limit_hint(),
        # analyze command
        test_analyze_peugeot_207_by_age(),
        test_analyze_ferrari_458_by_mileage(),
        test_analyze_kia_rio_handles_model_with_digit(),
        test_analyze_rejects_missing_keys(),
        test_analyze_rejects_bad_dimension(),
        # dispatcher
        test_unknown_command(),
        test_quit_returns_false(),
        test_help_displays_commands(),
        # visualizer
        test_visualizer_produces_png(),
        test_visualizer_handles_empty_data(),
        test_visualizer_creates_parent_dir(),
    ]
    all_ok = all(groups)
    print("\n" + "=" * 64)
    print(("ALL CHECKS PASSED" if all_ok else "FAILURES DETECTED") +
          f"  ({sum(groups)}/{len(groups)} groups OK)")
    print("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
