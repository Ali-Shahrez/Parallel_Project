"""
Tkinter GUI for the MOT distributed search.

Layout
------
A single :class:`tk.Tk` root with a :class:`ttk.Notebook` holding two
tabs: **Search** and **Analysis**. A status bar at the bottom is shared
between both tabs and reports the most recent query's outcome.

Threading model
---------------
Tk's mainloop runs on the main thread. The coordinator's
``dispatch_search`` and ``dispatch_analysis`` do a blocking MPI
bcast → gather/reduce cycle that can take noticeable time on real
data. If we called them from a button callback, the entire UI would
freeze until they returned.

The fix is a tiny background-thread pattern:

  1. Button click disables the action buttons and updates the status.
  2. A worker ``threading.Thread`` runs the dispatch.
  3. When the thread finishes, it posts a callback back onto the Tk
     thread via ``root.after(0, callback)``. The callback re-enables
     the buttons and updates the UI with the result.

Tkinter requires *all* widget mutation to happen on the main thread —
``root.after`` is the single supported escape hatch from a worker
thread. We use it for nothing else.

A single-slot busy flag prevents overlapping dispatches. The coordinator
owns the MPI communicator; we cannot have two ``bcast`` / ``gather``
operations in flight simultaneously, so the GUI disables the action
buttons while a query is running. If a user clicks again before the
result arrives, nothing happens — by design.

What this module does NOT do
----------------------------
* No third-party widget libraries. Standard ``tkinter`` and ``ttk``
  only, per the spec.
* No animation, no live progress bar inside a query (the MPI calls
  are atomic blocks; we don't get incremental feedback from them).
* No history / replay. The CLI's hint about query history doesn't
  carry over — the GUI is its own surface and users can re-type or
  modify fields in place.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import ttk
from typing import Any, Callable, Protocol

import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

from ..models import (
    AnalysisQuery,
    AnalysisResult,
    SearchQuery,
    TestRecord,
)
from ..utils import normalize_make, normalize_model
from .visualizer import build_pass_rate_figure


# ---------------------------------------------------------------------------
# Coordinator protocol — what the GUI needs from a coordinator
# ---------------------------------------------------------------------------

class _CoordinatorLike(Protocol):
    """
    Structural type for the coordinator object the GUI talks to.

    Stating this protocol explicitly serves two purposes: (1) the GUI
    does not import :class:`src.mpi.Coordinator`, so it stays test-
    friendly with the fake coordinator from Phase 7; (2) the surface
    area is small enough to make the dependency obvious.
    """

    def dispatch_search(
        self, query: SearchQuery,
    ) -> tuple[list[TestRecord], dict[str, Any]]: ...

    def dispatch_analysis(self, query: AnalysisQuery) -> AnalysisResult: ...


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class GuiConfig:
    """Knobs the launcher passes to the GUI (mirror of :class:`CliConfig`)."""

    screenshots_dir: Path
    window_title: str = "MOT distributed search"
    initial_geometry: str = "1100x720"


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def run(coordinator: _CoordinatorLike, config: GuiConfig) -> None:
    """
    Launch the GUI. Returns when the user closes the window.

    The caller (``main.py``) is responsible for shutting down the
    coordinator afterwards — the GUI never broadcasts SHUTDOWN itself,
    just like the CLI doesn't.
    """
    root = tk.Tk()
    root.title(config.window_title)
    root.geometry(config.initial_geometry)

    app = MotApp(root, coordinator, config)
    app.pack(fill=tk.BOTH, expand=True)

    # Cancel the polling tick before the root is destroyed so Tk
    # doesn't print "invalid command name" to stderr when the next
    # tick tries to fire after teardown.
    def _on_close() -> None:
        app.stop_polling()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", _on_close)

    root.mainloop()


# ---------------------------------------------------------------------------
# Main application frame
# ---------------------------------------------------------------------------

# Detail-block field order matches the CLI's table — same 14 columns
# the spec calls out, in the same order.
DETAIL_FIELDS: tuple[str, ...] = (
    "test_id", "vehicle_id", "test_date", "test_class_id",
    "test_type", "test_result", "test_mileage", "postcode_area",
    "make", "model", "colour", "fuel_type",
    "cylinder_capacity", "first_use_date",
)


class MotApp(ttk.Frame):
    """
    The application root frame.

    Owns:
      * the notebook with Search and Analysis tabs;
      * the shared status bar at the bottom;
      * the busy flag that gates the action buttons.

    Public hooks (used by the tests):
      :meth:`do_search` and :meth:`do_analysis` drive the same code
      path the buttons would, without going through Tk event loop
      dispatch. Both block on the background thread completing so
      tests get deterministic ordering.
    """

    def __init__(
        self,
        master: tk.Misc,
        coordinator: _CoordinatorLike,
        config: GuiConfig,
    ) -> None:
        super().__init__(master)
        self.coordinator = coordinator
        self.config = config

        # Threading guard — one in-flight query at a time. The MPI
        # comm cannot multiplex; overlapping bcasts would desync the
        # workers.
        self._busy = threading.Lock()

        # Last completed background thread, retained so tests can join().
        # Not used by the live UI.
        self._last_thread: threading.Thread | None = None

        # Worker threads enqueue their completion callbacks here; the
        # Tk main thread drains the queue on a periodic ``after`` tick.
        # This is the only safe way to cross the thread boundary in Tk:
        # ``root.after`` itself is NOT thread-safe (it registers a
        # callback via ``createcommand``, which mutates Tcl-interpreter
        # state). A queue.Queue is thread-safe, and polling from the
        # main thread keeps every widget mutation on-thread.
        self._result_queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._poll_interval_ms: int = 50
        self._poll_after_id: str | None = None
        self._polling_stopped: bool = False
        self._schedule_poll()

        # ---- notebook --------------------------------------------------
        self.notebook = ttk.Notebook(self)
        self.search_tab = SearchTab(self.notebook, app=self)
        self.analysis_tab = AnalysisTab(self.notebook, app=self)
        self.notebook.add(self.search_tab, text="Search")
        self.notebook.add(self.analysis_tab, text="Analysis")
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))

        # ---- status bar -----------------------------------------------
        self.status_var = tk.StringVar(value="Ready.")
        status_bar = ttk.Label(
            self, textvariable=self.status_var,
            relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3),
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    # ------------------------------------------------------------------
    # Queue polling — bridge from worker threads to the Tk main thread
    # ------------------------------------------------------------------

    def _schedule_poll(self) -> None:
        """Re-arm the polling tick on the Tk main thread."""
        # If polling has been stopped (e.g. window is closing), don't
        # schedule another tick. Without this guard, the manual
        # _drain_result_queue() call inside ``_wait=True`` would
        # silently re-arm the tick after the caller had asked us to
        # stop.
        if self._polling_stopped:
            return
        self._poll_after_id = self.after(self._poll_interval_ms, self._drain_result_queue)

    def stop_polling(self) -> None:
        """
        Cancel the pending polling tick and prevent future re-arms.

        Called when the window is being destroyed — without this, the
        tick fires once more after teardown and Tk prints "invalid
        command name" to stderr. Cosmetic but ugly.
        """
        self._polling_stopped = True
        if getattr(self, "_poll_after_id", None) is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None

    def _drain_result_queue(self) -> None:
        """
        Run any callbacks the worker threads have queued, then re-arm.

        Called on the Tk main thread by the after() tick. We drain
        everything that's pending right now (cheap if empty), then
        re-schedule. The fixed interval avoids a busy loop when no
        queries are running.
        """
        try:
            while True:
                cb = self._result_queue.get_nowait()
                try:
                    cb()
                except Exception as exc:  # noqa: BLE001
                    # A callback that throws must not kill the polling
                    # tick — we log it via status and keep going.
                    self.set_status(f"UI callback failed: {exc!r}")
        except queue.Empty:
            pass
        self._schedule_poll()

    # ------------------------------------------------------------------
    # Status / busy-flag helpers
    # ------------------------------------------------------------------

    def set_status(self, msg: str) -> None:
        """Update the status bar. Safe to call from the main thread only."""
        self.status_var.set(msg)

    def is_busy(self) -> bool:
        return self._busy.locked()

    # ------------------------------------------------------------------
    # Search dispatch (background thread)
    # ------------------------------------------------------------------

    def do_search(self, query: SearchQuery, *, _wait: bool = False) -> None:
        """
        Kick off a search on a background thread.

        Parameters
        ----------
        query
            The fully-built :class:`SearchQuery`. The caller is
            responsible for normalization; this method does no
            validation.
        _wait
            Test-only flag — join the worker thread before returning.
            The live UI never sets this; the thread is fire-and-forget
            from Tk's perspective and posts back via ``after()``.
        """
        if not self._busy.acquire(blocking=False):
            # Already running — silently ignore the click. The busy
            # flag is also reflected in the buttons being disabled,
            # so this branch is defense in depth.
            return

        self.search_tab.set_running(True)
        self.set_status(f"Searching: {query.describe()}")

        def worker() -> None:
            try:
                rows, diag = self.coordinator.dispatch_search(query)
                # ``queue.Queue.put`` IS thread-safe (unlike ``root.after``).
                # The main thread's polling tick will run the callback.
                self._result_queue.put(lambda: self._on_search_done(rows, diag))
            except Exception as exc:  # noqa: BLE001 — UI must never crash
                self._result_queue.put(lambda: self._on_search_error(exc))

        t = threading.Thread(target=worker, name="search-dispatch", daemon=True)
        self._last_thread = t
        t.start()
        if _wait:
            t.join()
            # In tests, drain the queue immediately so the assertion in
            # the test sees the updated state without depending on the
            # polling tick. _drain_result_queue is idempotent and safe
            # to call on the main thread.
            self._drain_result_queue()

    def _on_search_done(self, rows: list[TestRecord], diag: dict) -> None:
        """Tk-thread callback when the search worker returns."""
        try:
            self.search_tab.show_results(rows, diag)
            self._render_search_status(diag)
        finally:
            self.search_tab.set_running(False)
            self._busy.release()

    def _on_search_error(self, exc: Exception) -> None:
        """Tk-thread callback for an unexpected dispatch failure."""
        try:
            self.set_status(f"Search failed: {exc!r}")
        finally:
            self.search_tab.set_running(False)
            self._busy.release()

    def _render_search_status(self, diag: dict) -> None:
        total_matched = diag.get("total_matched", 0)
        total_scanned = diag.get("total_scanned", 0)
        truncated = diag.get("truncated", False)
        truncated_by = diag.get("truncated_by")
        ms_total = sum(diag.get("per_rank_ms", {}).values())
        suffix = ""
        if truncated:
            if truncated_by == "user_limit":
                suffix = "  (limited by user)"
            elif truncated_by == "display_limit":
                suffix = "  (display cap; raise limit= to see more)"
        self.set_status(
            f"Matched {total_matched:,} of {total_scanned:,} records "
            f"in {ms_total:.1f} ms (workers combined){suffix}"
        )

    # ------------------------------------------------------------------
    # Analysis dispatch (background thread)
    # ------------------------------------------------------------------

    def do_analysis(self, query: AnalysisQuery, *, _wait: bool = False) -> None:
        """Kick off an analysis on a background thread. See :meth:`do_search`."""
        if not self._busy.acquire(blocking=False):
            return

        self.analysis_tab.set_running(True)
        self.set_status(f"Analyzing: {query.describe()}")

        def worker() -> None:
            try:
                result = self.coordinator.dispatch_analysis(query)
                self._result_queue.put(lambda: self._on_analysis_done(result))
            except Exception as exc:  # noqa: BLE001
                self._result_queue.put(lambda: self._on_analysis_error(exc))

        t = threading.Thread(target=worker, name="analysis-dispatch", daemon=True)
        self._last_thread = t
        t.start()
        if _wait:
            t.join()
            self._drain_result_queue()

    def _on_analysis_done(self, result: AnalysisResult) -> None:
        try:
            self.analysis_tab.show_result(result)
            total = sum(result.total_counts)
            passes = sum(result.pass_counts)
            pct = (passes / total * 100) if total else 0.0
            self.set_status(
                f"{result.query.describe()}: "
                f"{total:,} tests, {pct:.1f}% pass rate overall"
            )
        finally:
            self.analysis_tab.set_running(False)
            self._busy.release()

    def _on_analysis_error(self, exc: Exception) -> None:
        try:
            self.set_status(f"Analysis failed: {exc!r}")
        finally:
            self.analysis_tab.set_running(False)
            self._busy.release()


# ---------------------------------------------------------------------------
# Search tab
# ---------------------------------------------------------------------------

# Columns shown in the result table — same ones the CLI prints, in the
# same order. Width is in characters (Tk's stretchy default).
_SEARCH_COLUMNS: tuple[tuple[str, str, int], ...] = (
    ("test_id",   "Test ID",     12),
    ("date",      "Date",        11),
    ("result",    "Result",       7),
    ("mileage",   "Mileage",     10),
    ("make",      "Make",        14),
    ("model",     "Model",       16),
    ("first_use", "First use",   11),
    ("postcode",  "PC",           5),
)


class SearchTab(ttk.Frame):
    """The Search tab: input fields, run button, results table, detail panel."""

    def __init__(self, master: tk.Misc, *, app: MotApp) -> None:
        super().__init__(master)
        self.app = app
        self._current_rows: list[TestRecord] = []

        # ---- input form (top) -----------------------------------------
        form = ttk.LabelFrame(self, text="Filters", padding=8)
        form.pack(fill=tk.X, padx=4, pady=(4, 4))

        self.make_var       = tk.StringVar()
        self.model_var      = tk.StringVar()
        self.year_var       = tk.StringVar()
        self.mileage_min_var = tk.StringVar()
        self.mileage_max_var = tk.StringVar()
        self.limit_var      = tk.StringVar(value="20")

        self._add_field(form, "Make",         self.make_var,       0, 0)
        self._add_field(form, "Model",        self.model_var,      0, 1)
        self._add_field(form, "First-use year", self.year_var,     0, 2)
        self._add_field(form, "Mileage min",  self.mileage_min_var, 1, 0)
        self._add_field(form, "Mileage max",  self.mileage_max_var, 1, 1)
        self._add_field(form, "Limit",        self.limit_var,      1, 2, width=8)

        for c in range(3):
            form.columnconfigure(c, weight=1)

        # ---- action row -----------------------------------------------
        action_row = ttk.Frame(self)
        action_row.pack(fill=tk.X, padx=4, pady=(0, 4))
        self.search_button = ttk.Button(action_row, text="Search", command=self.on_search)
        self.search_button.pack(side=tk.LEFT)
        self.clear_button  = ttk.Button(action_row, text="Clear", command=self.on_clear)
        self.clear_button.pack(side=tk.LEFT, padx=(8, 0))
        self.error_var = tk.StringVar()
        ttk.Label(action_row, textvariable=self.error_var, foreground="#b71c1c").pack(
            side=tk.LEFT, padx=(16, 0)
        )

        # ---- results split (paned: table on top, detail on bottom) ----
        paned = ttk.Panedwindow(self, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # results table
        table_frame = ttk.Frame(paned)
        paned.add(table_frame, weight=3)

        col_ids = [c[0] for c in _SEARCH_COLUMNS]
        self.tree = ttk.Treeview(
            table_frame, columns=col_ids, show="headings", selectmode="browse",
        )
        for cid, heading, width in _SEARCH_COLUMNS:
            self.tree.heading(cid, text=heading)
            self.tree.column(cid, width=width * 8, anchor=tk.W)
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_row_select)

        # detail panel
        detail_frame = ttk.LabelFrame(paned, text="Selected record (full detail)", padding=8)
        paned.add(detail_frame, weight=2)

        self.detail_vars: dict[str, tk.StringVar] = {}
        for i, field in enumerate(DETAIL_FIELDS):
            row, col = divmod(i, 2)
            ttk.Label(detail_frame, text=f"{field}:", anchor=tk.E).grid(
                row=row, column=col * 2, sticky="e", padx=(4, 4), pady=2,
            )
            var = tk.StringVar(value="—")
            ttk.Label(detail_frame, textvariable=var, anchor=tk.W).grid(
                row=row, column=col * 2 + 1, sticky="w", padx=(0, 12), pady=2,
            )
            self.detail_vars[field] = var
        for c in (1, 3):
            detail_frame.columnconfigure(c, weight=1)

    # ------------------------------------------------------------------
    # Form construction helper
    # ------------------------------------------------------------------

    def _add_field(
        self, parent: tk.Misc, label: str, var: tk.StringVar,
        row: int, col: int, *, width: int = 18,
    ) -> None:
        ttk.Label(parent, text=label).grid(
            row=row * 2, column=col, sticky="w", padx=4, pady=(0, 0),
        )
        ttk.Entry(parent, textvariable=var, width=width).grid(
            row=row * 2 + 1, column=col, sticky="ew", padx=4, pady=(0, 4),
        )

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def on_search(self) -> None:
        """Validate the form, build a SearchQuery, hand it to the app."""
        self.error_var.set("")
        try:
            query = self.build_query()
        except _GuiInputError as exc:
            self.error_var.set(str(exc))
            return

        if query.is_empty():
            self.error_var.set("Enter at least one filter (Make, Model, Year, Mileage, or Limit).")
            return

        self.app.do_search(query)

    def on_clear(self) -> None:
        """Reset every field and the table."""
        for v in (self.make_var, self.model_var, self.year_var,
                  self.mileage_min_var, self.mileage_max_var):
            v.set("")
        self.limit_var.set("20")
        self.error_var.set("")
        self.tree.delete(*self.tree.get_children())
        for var in self.detail_vars.values():
            var.set("—")

    # ------------------------------------------------------------------
    # Query construction (separated for unit testing)
    # ------------------------------------------------------------------

    def build_query(self) -> SearchQuery:
        """
        Read the form fields into a :class:`SearchQuery`.

        Raises :class:`_GuiInputError` on a malformed integer field.
        Empty fields become ``None`` predicates — the engine ignores
        them.
        """
        return SearchQuery(
            make=normalize_make(self.make_var.get() or None),
            model=normalize_model(self.model_var.get() or None),
            first_use_year=_parse_optional_int(self.year_var.get(), "First-use year"),
            mileage_min=_parse_optional_int(self.mileage_min_var.get(), "Mileage min"),
            mileage_max=_parse_optional_int(self.mileage_max_var.get(), "Mileage max"),
            limit=_parse_optional_int(self.limit_var.get(), "Limit"),
        )

    # ------------------------------------------------------------------
    # Result population (called from the app's main-thread callback)
    # ------------------------------------------------------------------

    def show_results(self, rows: list[TestRecord], diag: dict) -> None:
        """Repopulate the table and pre-select the first row's detail."""
        self._current_rows = rows
        self.tree.delete(*self.tree.get_children())

        for idx, rec in enumerate(rows):
            td = rec.test_date.isoformat() if rec.test_date else "(none)"
            fu = rec.first_use_date.isoformat() if rec.first_use_date else "(none)"
            self.tree.insert(
                "", tk.END, iid=str(idx),
                values=(rec.test_id, td, rec.test_result, rec.test_mileage,
                        rec.make, rec.model, fu, rec.postcode_area),
            )

        # Match the spec's "first test result should be selected with
        # all associated details visible" — auto-select the first row
        # on every fresh result set.
        if rows:
            self.tree.selection_set("0")
            self.tree.focus("0")
            self._populate_detail(rows[0])
        else:
            for v in self.detail_vars.values():
                v.set("—")

    def set_running(self, running: bool) -> None:
        """Disable/re-enable buttons during a dispatch."""
        state = (tk.DISABLED if running else tk.NORMAL)
        self.search_button.configure(state=state)
        self.clear_button.configure(state=state)

    # ------------------------------------------------------------------
    # Tree selection -> detail panel
    # ------------------------------------------------------------------

    def _on_row_select(self, _event: object) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        try:
            idx = int(sel[0])
        except ValueError:
            return
        if 0 <= idx < len(self._current_rows):
            self._populate_detail(self._current_rows[idx])

    def _populate_detail(self, rec: TestRecord) -> None:
        for field in DETAIL_FIELDS:
            val = getattr(rec, field)
            self.detail_vars[field].set(
                "—" if val is None or val == "" else str(val)
            )


# ---------------------------------------------------------------------------
# Analysis tab
# ---------------------------------------------------------------------------

class AnalysisTab(ttk.Frame):
    """The Analysis tab: make/model inputs, age/mileage radios, embedded chart."""

    def __init__(self, master: tk.Misc, *, app: MotApp) -> None:
        super().__init__(master)
        self.app = app
        self._current_figure: matplotlib.figure.Figure | None = None
        self._canvas: FigureCanvasTkAgg | None = None

        # ---- input form -----------------------------------------------
        form = ttk.LabelFrame(self, text="Analysis target", padding=8)
        form.pack(fill=tk.X, padx=4, pady=(4, 4))

        self.make_var  = tk.StringVar()
        self.model_var = tk.StringVar()
        self.dim_var   = tk.StringVar(value="age")

        ttk.Label(form, text="Make").grid(row=0, column=0, sticky="w", padx=4)
        ttk.Entry(form, textvariable=self.make_var, width=18).grid(
            row=1, column=0, sticky="ew", padx=4, pady=(0, 4),
        )
        ttk.Label(form, text="Model").grid(row=0, column=1, sticky="w", padx=4)
        ttk.Entry(form, textvariable=self.model_var, width=18).grid(
            row=1, column=1, sticky="ew", padx=4, pady=(0, 4),
        )

        dim_box = ttk.LabelFrame(form, text="Dimension", padding=4)
        dim_box.grid(row=0, column=2, rowspan=2, sticky="ns", padx=8, pady=2)
        ttk.Radiobutton(dim_box, text="By age",     variable=self.dim_var, value="age").pack(anchor=tk.W)
        ttk.Radiobutton(dim_box, text="By mileage", variable=self.dim_var, value="mileage").pack(anchor=tk.W)

        for c in (0, 1):
            form.columnconfigure(c, weight=1)

        # ---- action row -----------------------------------------------
        action_row = ttk.Frame(self)
        action_row.pack(fill=tk.X, padx=4, pady=(0, 4))
        self.analyze_button = ttk.Button(action_row, text="Analyze", command=self.on_analyze)
        self.analyze_button.pack(side=tk.LEFT)
        self.error_var = tk.StringVar()
        ttk.Label(action_row, textvariable=self.error_var, foreground="#b71c1c").pack(
            side=tk.LEFT, padx=(16, 0)
        )

        # ---- chart area -----------------------------------------------
        # Placeholder frame; the canvas is rebuilt on each new result.
        self.chart_frame = ttk.Frame(self, relief=tk.GROOVE, borderwidth=1)
        self.chart_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Initial empty-state label inside the chart frame.
        self._chart_placeholder = ttk.Label(
            self.chart_frame,
            text="Run an analysis to see the chart here.",
            anchor=tk.CENTER, padding=20,
        )
        self._chart_placeholder.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def on_analyze(self) -> None:
        """Validate, build the AnalysisQuery, dispatch."""
        self.error_var.set("")
        try:
            query = self.build_query()
        except _GuiInputError as exc:
            self.error_var.set(str(exc))
            return
        self.app.do_analysis(query)

    # ------------------------------------------------------------------
    # Query construction
    # ------------------------------------------------------------------

    def build_query(self) -> AnalysisQuery:
        make = normalize_make(self.make_var.get() or None)
        model = normalize_model(self.model_var.get() or None)
        if not make or not model:
            raise _GuiInputError("Make and Model are both required.")
        dim = self.dim_var.get()
        if dim not in ("age", "mileage"):
            raise _GuiInputError(f"Unknown dimension {dim!r}.")
        return AnalysisQuery(make=make, model=model, dimension=dim)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Result rendering
    # ------------------------------------------------------------------

    def show_result(self, result: AnalysisResult) -> None:
        """
        Embed a fresh matplotlib chart into ``self.chart_frame``.

        We tear down the previous canvas first to avoid stacking
        figures on top of each other on repeated analyses. The old
        figure is explicitly closed via ``plt.close`` so matplotlib's
        internal figure registry doesn't grow without bound.
        """
        # Tear down whatever's in the chart frame currently — could
        # be the placeholder label or a previous canvas.
        for child in self.chart_frame.winfo_children():
            child.destroy()

        if self._current_figure is not None:
            plt.close(self._current_figure)
            self._current_figure = None

        fig = build_pass_rate_figure(result)
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._current_figure = fig
        self._canvas = canvas

    def set_running(self, running: bool) -> None:
        self.analyze_button.configure(state=tk.DISABLED if running else tk.NORMAL)


# ---------------------------------------------------------------------------
# Shared input parsing
# ---------------------------------------------------------------------------

class _GuiInputError(Exception):
    """Raised when a form field cannot be parsed; caught by the tab handler."""


def _parse_optional_int(raw: str, label: str) -> int | None:
    """
    Parse a form-field string as an optional integer.

    Empty / whitespace-only input → ``None`` (the engine reads that
    as "no predicate"). Anything else must be an integer; negative
    values are accepted (the spec's "< -1 miles" edge case).
    """
    s = (raw or "").strip()
    if s == "":
        return None
    try:
        return int(s)
    except ValueError as exc:
        raise _GuiInputError(f"{label} must be an integer (got {s!r}).") from exc
