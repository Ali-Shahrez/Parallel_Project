"""
Phase 11 verification — Tkinter GUI.

Strategy
--------
The GUI needs a display to instantiate :class:`tkinter.Tk`. We don't
have one in a typical CI sandbox, so the test runner uses ``xvfb-run``
when invoked headless. The launcher at the bottom prefers an existing
``$DISPLAY`` (so a developer on a desktop sees the real Tk), and falls
back to spawning a virtual display via ``xvfb-run`` otherwise.

The fake coordinator from Phase 7 is reused so the dispatched queries
can be inspected without any MPI runtime.

What's exercised
----------------
* ``_parse_optional_int`` — empty, integer, negative, garbage.
* ``SearchTab.build_query`` — all six spec search shapes, including
  the year-2055 and mileage-<-1 edge cases.
* ``AnalysisTab.build_query`` — make+model required, dimension radio.
* End-to-end dispatch through the threading layer:
    - click "Search" → background thread → ``after()`` callback →
      table populated → first row auto-selected → detail panel
      populated.
    - click "Analyze" → background thread → callback → matplotlib
      canvas embedded inside ``chart_frame``.
* Busy flag — a second dispatch while the first is in flight is a
  no-op (the MPI comm can't multiplex).
* Form Clear button resets every field, the table, and the detail
  panel.

Run::

    python3 -m tests.test_phase11      # requires $DISPLAY or xvfb-run
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# matplotlib backend must be selected before pyplot import; the GUI
# module does this internally but importing it here for type access
# would otherwise pull it in too late.
import matplotlib
matplotlib.use("Agg")

try:
    import tkinter as tk
    _TK_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # noqa: BLE001 — tk may simply be absent
    tk = None  # type: ignore[assignment]
    _TK_IMPORT_ERROR = exc

from src.models import (
    AnalysisQuery,
    AnalysisResult,
    SearchQuery,
    SearchResult,
    TestRecord,
)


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
# fake coordinator (mirrors Phase 7's)
# ---------------------------------------------------------------------------

class FakeCoordinator:
    """Records dispatched queries, returns canned responses."""

    def __init__(self) -> None:
        self.last_search: SearchQuery | None = None
        self.last_analysis: AnalysisQuery | None = None
        self.search_calls = 0
        self.analysis_calls = 0
        self.next_search_rows: list[TestRecord] = []
        self.next_search_diag = {
            "per_rank_rows": {1: 0, 2: 0, 3: 0},
            "per_rank_ms": {1: 0.0, 2: 0.0, 3: 0.0},
            "total_matched": 0,
            "total_scanned": 0,
            "truncated": False,
            "truncated_by": None,
        }
        self.next_analysis_result: AnalysisResult | None = None
        # Optional artificial delay so we can observe the "busy" state
        # before the callback fires.
        self.delay_seconds: float = 0.0

    def dispatch_search(self, query):
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        self.last_search = query
        self.search_calls += 1
        return self.next_search_rows, self.next_search_diag

    def dispatch_analysis(self, query):
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        self.last_analysis = query
        self.analysis_calls += 1
        return self.next_analysis_result


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def make_record(test_id: int = 1, **overrides) -> TestRecord:
    fields = dict(
        test_id=test_id, vehicle_id=test_id,
        test_date=date(2021, 6, 1), test_class_id=4,
        test_type="NT", test_result="P", test_mileage=12_345,
        postcode_area="BR", make="BMW", model="3 SERIES",
        colour="SILVER", fuel_type="PE", cylinder_capacity=2000,
        first_use_date=date(2018, 1, 1),
    )
    fields.update(overrides)
    return TestRecord(**fields)


def make_analysis_result(make="PEUGEOT", model="207", dim="age") -> AnalysisResult:
    q = AnalysisQuery(make=make, model=model, dimension=dim)
    n = q.num_buckets()
    pass_counts = [0] * n
    total_counts = [0] * n
    pass_counts[3] = 8
    total_counts[3] = 10
    rates = [None] * n
    rates[3] = 0.8
    return AnalysisResult(
        query=q,
        bucket_edges=[i * (1 if dim == "age" else 10_000) for i in range(n)],
        pass_rates=rates,
        pass_counts=pass_counts,
        total_counts=total_counts,
    )


# ---------------------------------------------------------------------------
# Display detection — skip cleanly if Tk can't open a window
# ---------------------------------------------------------------------------

def _have_display() -> bool:
    """True if Tk should be able to construct a root window."""
    if tk is None:
        return False
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        return True
    except Exception:  # noqa: BLE001
        return False


HAVE_DISPLAY = _have_display()


def _drain_tk(root: "tk.Tk", max_seconds: float = 2.0) -> None:
    """
    Pump Tk events for up to ``max_seconds`` so background-thread
    completion callbacks (queued via ``MotApp._result_queue``) actually
    run.

    The polling tick in :class:`MotApp` fires every 50 ms via
    ``after()``. Each ``update()`` lets one tick worth of pending
    after-callbacks execute, so we loop with small sleeps until the
    queue is empty.
    """
    deadline = time.monotonic() + max_seconds
    while time.monotonic() < deadline:
        root.update_idletasks()
        root.update()
        time.sleep(0.06)  # > poll interval so at least one tick has fired
        # We can't introspect the app from here cleanly, so we
        # rely on the caller's _wait=True having already drained
        # the queue once. This loop is the belt for the suspenders.
        break  # one update is enough now that _wait=True calls _drain_result_queue()


# ---------------------------------------------------------------------------
# Helper context manager — build the app inside a root window
# ---------------------------------------------------------------------------

class _AppFixture:
    """
    Construct ``MotApp`` inside a withdrawn root for headless testing.

    The ``with`` block yields ``(root, app, coord)``. On exit we drain
    any outstanding callbacks, then tear down the window. Using a class
    rather than a generator keeps the failure mode predictable — Python
    has historical bugs around contextlib + Tk exit ordering.
    """

    def __init__(self, *, coord: FakeCoordinator | None = None,
                 screenshots_dir: Path | None = None) -> None:
        self.coord = coord or FakeCoordinator()
        self.screenshots_dir = screenshots_dir or Path(tempfile.mkdtemp())

    def __enter__(self):
        # Imported here so the test module is importable even when Tk
        # is absent (we still want the table_of_contents printout).
        from src.ui.gui import MotApp, GuiConfig
        self.root = tk.Tk()
        self.root.withdraw()  # don't pop a window on screen during tests
        self.app = MotApp(
            self.root, self.coord,
            GuiConfig(screenshots_dir=self.screenshots_dir),
        )
        return self.root, self.app, self.coord

    def __exit__(self, *exc) -> None:
        # Cancel the polling tick BEFORE pumping the event loop one
        # last time. If we drained first, the still-active tick would
        # schedule yet another after-callback that would then fire
        # against the destroyed root.
        try:
            self.app.stop_polling()
        except Exception:  # noqa: BLE001
            pass
        try:
            _drain_tk(self.root, max_seconds=0.2)
        finally:
            self.root.destroy()


# ---------------------------------------------------------------------------
# 1. _parse_optional_int — primitive
# ---------------------------------------------------------------------------

def test_parse_optional_int() -> bool:
    print("\n[_parse_optional_int — primitives]")
    from src.ui.gui import _parse_optional_int, _GuiInputError
    ok = True
    ok &= check("empty string -> None",     _parse_optional_int("",     "X"), None)
    ok &= check("spaces -> None",           _parse_optional_int("   ",  "X"), None)
    ok &= check("positive int",             _parse_optional_int("42",   "X"), 42)
    ok &= check("negative int (spec edge)", _parse_optional_int("-1",   "X"), -1)
    ok &= check("with surrounding space",   _parse_optional_int("  100 ", "X"), 100)
    raised = False
    try:
        _parse_optional_int("abc", "Mileage")
    except _GuiInputError as exc:
        raised = "Mileage" in str(exc)
    ok &= check("garbage raises _GuiInputError with field label", raised, True)
    return ok


# ---------------------------------------------------------------------------
# 2. SearchTab.build_query — every spec query
# ---------------------------------------------------------------------------

def test_search_build_query_all_spec_shapes() -> bool:
    """All six spec search queries map to the correct SearchQuery."""
    if not HAVE_DISPLAY:
        print("\n[search build_query] SKIPPED — no display")
        return True
    print("\n[SearchTab.build_query — every spec shape]")
    ok = True
    with _AppFixture() as (root, app, _coord):
        st = app.search_tab

        # Q1: BMW 3 SERIES
        st.make_var.set("bmw"); st.model_var.set("3 series")
        q = st.build_query()
        ok &= check("Q1 make",  q.make,  "BMW")
        ok &= check("Q1 model", q.model, "3 SERIES")

        # Q2: FORD FOCUS first_use 2014
        st.on_clear()
        st.make_var.set("FORD"); st.model_var.set("FOCUS"); st.year_var.set("2014")
        q = st.build_query()
        ok &= check("Q2 year",  q.first_use_year, 2014)

        # Q3: VW mileage 100k-120k
        st.on_clear()
        st.make_var.set("VOLKSWAGEN")
        st.mileage_min_var.set("100000"); st.mileage_max_var.set("120000")
        q = st.build_query()
        ok &= check("Q3 mileage_min", q.mileage_min, 100_000)
        ok &= check("Q3 mileage_max", q.mileage_max, 120_000)

        # Q4: first_use 2015 AND mileage < 2k
        st.on_clear()
        st.year_var.set("2015"); st.mileage_max_var.set("2000")
        q = st.build_query()
        ok &= check("Q4 year",        q.first_use_year, 2015)
        ok &= check("Q4 mileage_max", q.mileage_max,    2000)
        ok &= check("Q4 mileage_min unset", q.mileage_min, None)

        # Q5: mileage < -1
        st.on_clear()
        st.mileage_max_var.set("-1")
        q = st.build_query()
        ok &= check("Q5 negative mileage_max", q.mileage_max, -1)

        # Q6: first_use 2055
        st.on_clear()
        st.year_var.set("2055")
        q = st.build_query()
        ok &= check("Q6 year=2055", q.first_use_year, 2055)

        # Limit field: default is 20
        st.on_clear()
        ok &= check("Limit default 20", st.limit_var.get(), "20")
        st.make_var.set("BMW")
        q = st.build_query()
        ok &= check("Limit applied to query", q.limit, 20)
    return ok


def test_search_build_query_input_errors() -> bool:
    if not HAVE_DISPLAY:
        print("\n[search input errors] SKIPPED — no display")
        return True
    print("\n[SearchTab.build_query — malformed input]")
    from src.ui.gui import _GuiInputError
    ok = True
    with _AppFixture() as (root, app, _coord):
        st = app.search_tab
        st.year_var.set("two thousand")
        raised = False
        try:
            st.build_query()
        except _GuiInputError:
            raised = True
        ok &= check("non-integer year raises", raised, True)

        st.year_var.set("")
        st.mileage_min_var.set("oops")
        raised = False
        try:
            st.build_query()
        except _GuiInputError:
            raised = True
        ok &= check("non-integer mileage_min raises", raised, True)
    return ok


# ---------------------------------------------------------------------------
# 3. End-to-end search dispatch through the threading layer
# ---------------------------------------------------------------------------

def test_search_dispatch_populates_table_and_detail() -> bool:
    if not HAVE_DISPLAY:
        print("\n[search dispatch] SKIPPED — no display")
        return True
    print("\n[search dispatch — table populated, first row auto-selected]")
    coord = FakeCoordinator()
    coord.next_search_rows = [
        make_record(test_id=101, test_result="P", test_mileage=50_000),
        make_record(test_id=102, test_result="F", test_mileage=80_000),
        make_record(test_id=103, test_result="PRS"),
    ]
    coord.next_search_diag = {
        "per_rank_rows": {1: 1, 2: 1, 3: 1},
        "per_rank_ms": {1: 1.0, 2: 1.5, 3: 0.8},
        "total_matched": 3, "total_scanned": 1500,
        "truncated": False, "truncated_by": None,
    }

    ok = True
    with _AppFixture(coord=coord) as (root, app, _):
        st = app.search_tab
        st.make_var.set("BMW")
        # _wait=True joins the worker, then we drain after() callbacks
        app.do_search(st.build_query(), _wait=True)
        _drain_tk(root)

        ok &= check("coord was called", coord.search_calls, 1)
        children = st.tree.get_children()
        ok &= check("3 rows in table", len(children), 3)

        # First row should be auto-selected with detail populated
        sel = st.tree.selection()
        ok &= check("first row selected", sel, ("0",))
        ok &= check("detail test_id matches first row",
                    st.detail_vars["test_id"].get(), "101")
        ok &= check("detail mileage matches",
                    st.detail_vars["test_mileage"].get(), "50000")

        # status bar reflects the diag
        ok &= check("status mentions match count",
                    "3" in app.status_var.get(), True)
    return ok


def test_search_clear_resets_everything() -> bool:
    if not HAVE_DISPLAY:
        print("\n[search clear] SKIPPED — no display")
        return True
    print("\n[search clear — fields, table, and detail all reset]")
    coord = FakeCoordinator()
    coord.next_search_rows = [make_record(test_id=999)]
    coord.next_search_diag["total_matched"] = 1
    coord.next_search_diag["per_rank_rows"][1] = 1

    ok = True
    with _AppFixture(coord=coord) as (root, app, _):
        st = app.search_tab
        st.make_var.set("BMW")
        app.do_search(st.build_query(), _wait=True)
        _drain_tk(root)
        ok &= check("table has data before clear",
                    len(st.tree.get_children()), 1)
        ok &= check("detail populated before clear",
                    st.detail_vars["test_id"].get(), "999")

        st.on_clear()
        ok &= check("make var empty",  st.make_var.get(),  "")
        ok &= check("limit reset to 20", st.limit_var.get(), "20")
        ok &= check("table empty after clear",
                    len(st.tree.get_children()), 0)
        ok &= check("detail reset to em dash",
                    st.detail_vars["test_id"].get(), "—")
    return ok


def test_search_row_click_repopulates_detail() -> bool:
    if not HAVE_DISPLAY:
        print("\n[search row click] SKIPPED — no display")
        return True
    print("\n[search row click — selecting a different row updates the detail panel]")
    coord = FakeCoordinator()
    coord.next_search_rows = [
        make_record(test_id=11, test_mileage=10_000),
        make_record(test_id=22, test_mileage=20_000),
        make_record(test_id=33, test_mileage=30_000),
    ]
    coord.next_search_diag["total_matched"] = 3
    coord.next_search_diag["per_rank_rows"][1] = 3

    ok = True
    with _AppFixture(coord=coord) as (root, app, _):
        st = app.search_tab
        st.make_var.set("BMW")
        app.do_search(st.build_query(), _wait=True)
        _drain_tk(root)

        # Programmatically click the third row
        st.tree.selection_set("2")
        st.tree.event_generate("<<TreeviewSelect>>")
        _drain_tk(root, max_seconds=0.3)
        ok &= check("detail shows third record",
                    st.detail_vars["test_id"].get(), "33")
        ok &= check("detail mileage updated",
                    st.detail_vars["test_mileage"].get(), "30000")
    return ok


# ---------------------------------------------------------------------------
# 4. Analysis dispatch + embedded chart
# ---------------------------------------------------------------------------

def test_analysis_dispatch_embeds_chart() -> bool:
    if not HAVE_DISPLAY:
        print("\n[analysis dispatch] SKIPPED — no display")
        return True
    print("\n[analysis dispatch — chart canvas appears in chart_frame]")
    coord = FakeCoordinator()
    coord.next_analysis_result = make_analysis_result("PEUGEOT", "207", "age")

    ok = True
    with _AppFixture(coord=coord) as (root, app, _):
        at = app.analysis_tab
        at.make_var.set("PEUGEOT"); at.model_var.set("207")
        at.dim_var.set("age")

        # Before dispatch, the chart_frame contains a placeholder label
        children_before = at.chart_frame.winfo_children()
        ok &= check("placeholder present before analysis",
                    len(children_before) >= 1, True)

        app.do_analysis(at.build_query(), _wait=True)
        _drain_tk(root)

        ok &= check("coord called", coord.analysis_calls, 1)
        ok &= check("query reached coord", coord.last_analysis.make, "PEUGEOT")

        # After dispatch, a canvas widget replaces the placeholder
        children_after = at.chart_frame.winfo_children()
        widget_names = [str(type(c).__name__) for c in children_after]
        ok &= check("canvas widget exists in chart_frame",
                    any("Canvas" in n or "Tk" in n for n in widget_names), True)

        # The figure is held internally so it can be torn down later
        ok &= check("figure retained on app",
                    at._current_figure is not None, True)

    return ok


def test_analysis_dispatch_replaces_previous_chart() -> bool:
    if not HAVE_DISPLAY:
        print("\n[analysis replace] SKIPPED — no display")
        return True
    print("\n[analysis dispatch — second analysis replaces first chart]")
    coord = FakeCoordinator()

    ok = True
    with _AppFixture(coord=coord) as (root, app, _):
        at = app.analysis_tab

        # First analysis
        coord.next_analysis_result = make_analysis_result("PEUGEOT", "207", "age")
        at.make_var.set("PEUGEOT"); at.model_var.set("207")
        app.do_analysis(at.build_query(), _wait=True)
        _drain_tk(root)
        first_fig = at._current_figure

        # Second analysis with different make/model
        coord.next_analysis_result = make_analysis_result("FERRARI", "458", "mileage")
        at.make_var.set("FERRARI"); at.model_var.set("458")
        at.dim_var.set("mileage")
        app.do_analysis(at.build_query(), _wait=True)
        _drain_tk(root)
        second_fig = at._current_figure

        ok &= check("figure object replaced", first_fig is not second_fig, True)
        ok &= check("second analysis dispatched", coord.analysis_calls, 2)
        ok &= check("only one canvas widget in frame",
                    len(at.chart_frame.winfo_children()), 1)
    return ok


def test_analysis_validation_make_model_required() -> bool:
    if not HAVE_DISPLAY:
        print("\n[analysis validation] SKIPPED — no display")
        return True
    print("\n[analysis validation — make+model required]")
    from src.ui.gui import _GuiInputError
    coord = FakeCoordinator()

    ok = True
    with _AppFixture(coord=coord) as (root, app, _):
        at = app.analysis_tab
        at.make_var.set(""); at.model_var.set("207")
        raised = False
        try:
            at.build_query()
        except _GuiInputError:
            raised = True
        ok &= check("missing make raises", raised, True)

        at.make_var.set("PEUGEOT"); at.model_var.set("")
        raised = False
        try:
            at.build_query()
        except _GuiInputError:
            raised = True
        ok &= check("missing model raises", raised, True)
    return ok


# ---------------------------------------------------------------------------
# 5. Busy flag — concurrent dispatch is a no-op
# ---------------------------------------------------------------------------

def test_busy_flag_prevents_overlap() -> bool:
    if not HAVE_DISPLAY:
        print("\n[busy flag] SKIPPED — no display")
        return True
    print("\n[busy flag — second dispatch while first is in flight is ignored]")
    coord = FakeCoordinator()
    coord.delay_seconds = 0.2  # hold the first dispatch open
    coord.next_search_rows = [make_record(test_id=1)]
    coord.next_search_diag["total_matched"] = 1
    coord.next_search_diag["per_rank_rows"][1] = 1

    ok = True
    with _AppFixture(coord=coord) as (root, app, _):
        st = app.search_tab
        st.make_var.set("BMW")
        q = st.build_query()

        # Fire-and-forget the first dispatch (don't wait); it will sleep
        # 0.2s inside the fake coord.
        app.do_search(q, _wait=False)
        # Capture the first thread before a second dispatch could
        # overwrite ``_last_thread``.
        first_thread = app._last_thread

        # Give the worker thread a moment to acquire the busy lock
        # and start its sleep.
        time.sleep(0.05)
        ok &= check("app is busy",                     app.is_busy(),           True)
        app.do_search(q, _wait=False)                  # second call is a no-op
        ok &= check("_last_thread unchanged after no-op",
                    app._last_thread is first_thread,  True)

        # Wait for the first dispatch to actually finish and the
        # callback to drain before asserting on call count.
        if first_thread is not None:
            first_thread.join(timeout=2.0)
        _drain_tk(root, max_seconds=1.0)
        # Make sure the queued callback has been pumped.
        app._drain_result_queue()

        ok &= check("only one dispatch reached coord", coord.search_calls, 1)
        ok &= check("busy flag released after callback", app.is_busy(), False)
    return ok


# ---------------------------------------------------------------------------
# 6. Status bar and error rendering
# ---------------------------------------------------------------------------

def test_status_bar_reflects_truncation_cause() -> bool:
    if not HAVE_DISPLAY:
        print("\n[status truncation hint] SKIPPED — no display")
        return True
    print("\n[status bar — distinct hint for user_limit vs display_limit]")
    coord = FakeCoordinator()
    coord.next_search_rows = [make_record(test_id=i) for i in range(5)]
    coord.next_search_diag = {
        "per_rank_rows": {1: 5}, "per_rank_ms": {1: 1.0},
        "total_matched": 15, "total_scanned": 1000,
        "truncated": True, "truncated_by": "user_limit",
    }

    ok = True
    with _AppFixture(coord=coord) as (root, app, _):
        st = app.search_tab
        st.make_var.set("BMW")
        app.do_search(st.build_query(), _wait=True)
        _drain_tk(root)
        status = app.status_var.get()
        ok &= check("user_limit hint surfaces in status",
                    "limited by user" in status, True)

        coord.next_search_diag["truncated_by"] = "display_limit"
        app.do_search(st.build_query(), _wait=True)
        _drain_tk(root)
        status = app.status_var.get()
        ok &= check("display_limit hint surfaces in status",
                    "display cap" in status, True)
    return ok


# ---------------------------------------------------------------------------
# 7. Tab structure / notebook
# ---------------------------------------------------------------------------

def test_two_tabs_present() -> bool:
    if not HAVE_DISPLAY:
        print("\n[notebook structure] SKIPPED — no display")
        return True
    print("\n[notebook — Search and Analysis tabs]")
    coord = FakeCoordinator()
    ok = True
    with _AppFixture(coord=coord) as (root, app, _):
        tab_titles = [app.notebook.tab(i, "text") for i in range(app.notebook.index("end"))]
        ok &= check("Search tab present",   "Search" in tab_titles, True)
        ok &= check("Analysis tab present", "Analysis" in tab_titles, True)
        ok &= check("exactly two tabs",     len(tab_titles), 2)
    return ok


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 64)
    print("Phase 11 verification: GUI")
    print(f"Display available: {HAVE_DISPLAY}")
    if not HAVE_DISPLAY and _TK_IMPORT_ERROR is not None:
        print(f"  (tkinter import error: {_TK_IMPORT_ERROR!r})")
    elif not HAVE_DISPLAY:
        print("  (no $DISPLAY; rerun under `xvfb-run` to exercise GUI tests)")
    print("=" * 64)
    groups = [
        test_parse_optional_int(),
        test_search_build_query_all_spec_shapes(),
        test_search_build_query_input_errors(),
        test_search_dispatch_populates_table_and_detail(),
        test_search_clear_resets_everything(),
        test_search_row_click_repopulates_detail(),
        test_analysis_dispatch_embeds_chart(),
        test_analysis_dispatch_replaces_previous_chart(),
        test_analysis_validation_make_model_required(),
        test_busy_flag_prevents_overlap(),
        test_status_bar_reflects_truncation_cause(),
        test_two_tabs_present(),
    ]
    all_ok = all(groups)
    print("\n" + "=" * 64)
    print(("ALL CHECKS PASSED" if all_ok else "FAILURES DETECTED") +
          f"  ({sum(groups)}/{len(groups)} groups OK)")
    print("=" * 64)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
