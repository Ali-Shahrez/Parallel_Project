"""
Chart rendering for analysis results.

This module is imported only on rank 0 (the coordinator) — workers
never touch matplotlib. We still default to a non-interactive backend
so that running on a headless cluster node never crashes on import;
the ``--show-charts`` flag opts back into the interactive backend if
the user has a display.

Chart conventions
-----------------
* Line chart, x = bucket edge, y = pass rate (0..1 displayed as %).
* Buckets with no observations render as gaps (we feed ``numpy.nan``
  to matplotlib's plot; the line breaks across nan values).
* The final bucket is the saturation bucket ("anything ≥ max"); we
  annotate the x tick with a trailing '+' so it's clear that's a
  half-open bin rather than a single point.
* A faint secondary trace shows the per-bucket test count on a
  twinned right-side axis — readers can see at a glance whether a
  90%-pass-rate bucket reflects 1000 tests or 3.

The function is pure-ish: takes an :class:`AnalysisResult`, writes a
PNG to disk, and either closes the figure or shows it. It does NOT
mutate the result.
"""

from __future__ import annotations

import os
from pathlib import Path

# We must select a backend BEFORE importing pyplot. On clusters with no
# DISPLAY (which is the common case for the mpiexec setup), the
# default ``TkAgg`` / ``QtAgg`` backend would crash at import. ``Agg``
# is a pure-file backend that works everywhere.
import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  — must come after matplotlib.use
import numpy as np  # noqa: E402

from ..models import AnalysisResult  # noqa: E402


def build_pass_rate_figure(result: AnalysisResult) -> "plt.Figure":
    """
    Build a matplotlib :class:`Figure` for ``result`` without saving it.

    Pure construction: returns the figure so the caller can either
    write it to disk (via :func:`render_pass_rate_chart`) or embed it
    in a Tk window (via :class:`matplotlib.backends.backend_tkagg.
    FigureCanvasTkAgg`). The CLI uses the former; the GUI uses the
    latter. Both paths share this single producer so the chart looks
    identical in either context.

    The caller is responsible for closing the figure with
    ``plt.close(fig)`` when done — important to avoid leaking
    matplotlib figures, which accumulate quietly and eventually
    trigger warnings.
    """
    query = result.query
    edges = result.bucket_edges
    rates = [np.nan if r is None else r for r in result.pass_rates]
    counts = result.total_counts

    fig, ax_rate = plt.subplots(figsize=(10, 5.5))
    ax_count = ax_rate.twinx()

    # --- count trace (background, lower contrast) ----------------------
    # Drawn first so the rate trace overlays it.
    ax_count.bar(
        edges, counts,
        width=_bar_width(edges),
        color="#cfd8dc",
        edgecolor="none",
        zorder=1,
        label="Test count",
    )
    ax_count.set_ylabel("Tests in bucket", color="#607d8b")
    ax_count.tick_params(axis="y", labelcolor="#607d8b")

    # --- rate trace ----------------------------------------------------
    ax_rate.plot(
        edges, rates,
        marker="o", linestyle="-",
        color="#1565c0", linewidth=2,
        markersize=5,
        zorder=3,
        label="Pass rate",
    )
    ax_rate.set_ylim(0.0, 1.05)
    ax_rate.set_ylabel("Pass rate")
    ax_rate.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _pos: f"{v*100:.0f}%")
    )
    ax_rate.grid(True, axis="y", linestyle="--", alpha=0.4, zorder=2)

    # --- axes & labels -------------------------------------------------
    if query.dimension == "age":
        ax_rate.set_xlabel("Vehicle age at test (years)")
        x_unit = "years"
    else:
        ax_rate.set_xlabel("Mileage at test (miles)")
        x_unit = "miles"

    # Annotate the saturation bucket. The final tick is rewritten as
    # "<edge>+" to make the half-open semantics visible.
    ticks, labels = _build_tick_labels(edges, query.dimension)
    ax_rate.set_xticks(ticks)
    ax_rate.set_xticklabels(labels, rotation=0 if len(ticks) <= 12 else 45, ha="right")

    total_tests = sum(counts)
    total_pass = sum(result.pass_counts)
    pass_pct = (total_pass / total_tests * 100) if total_tests else 0.0
    fig.suptitle(
        f"Pass rate of {query.make} {query.model} by {query.dimension} ({x_unit})",
        fontsize=13,
    )
    ax_rate.set_title(
        f"{total_tests:,} tests overall, {pass_pct:.1f}% pass rate",
        fontsize=10, color="#444",
    )

    # Legend: combine both axes' handles into one box.
    h1, l1 = ax_rate.get_legend_handles_labels()
    h2, l2 = ax_count.get_legend_handles_labels()
    ax_rate.legend(h1 + h2, l1 + l2, loc="lower right", framealpha=0.9)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def render_pass_rate_chart(
    result: AnalysisResult,
    output_path: Path,
    *,
    show: bool = False,
) -> Path:
    """
    Render ``result`` as a line chart and save it to ``output_path``.

    Thin wrapper around :func:`build_pass_rate_figure` that handles
    the disk-write and optional interactive display. The CLI calls
    this; the GUI builds its own figure via the factory above.

    Parameters
    ----------
    result
        The aggregated :class:`AnalysisResult` from the coordinator.
    output_path
        Where to write the PNG. Parent directory is created if needed.
    show
        If True, also open the chart in an interactive matplotlib
        window. Default False. This is an opt-in path because the
        common deployment (a cluster running ``mpiexec``) has no
        display and would fail.

    Returns
    -------
    Path
        The same ``output_path``, for caller convenience.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = build_pass_rate_figure(result)
    fig.savefig(output_path, dpi=120)

    if show:
        try:
            plt.show()
        finally:
            plt.close(fig)
    else:
        plt.close(fig)

    return output_path


# ---------------------------------------------------------------------------
# Tick / width helpers
# ---------------------------------------------------------------------------

def _bar_width(edges: list[int]) -> float:
    """
    Pick a sensible bar width for the count trace.

    With many buckets we want narrower bars (so they don't overlap);
    with few buckets we want wider bars (so they're visible). The
    bucket spacing is the natural unit.
    """
    if len(edges) < 2:
        return 1.0
    spacing = edges[1] - edges[0]
    return spacing * 0.8  # leave a small gap between bars


def _build_tick_labels(edges: list[int], dimension: str) -> tuple[list[int], list[str]]:
    """
    Construct (positions, labels) for the x-axis.

    Logic:
      * For ≤ 12 buckets: tick every bucket.
      * For > 12 buckets: tick every 5th bucket plus the first and last.
      * The final tick label gets a trailing '+' to mark saturation.
    """
    n = len(edges)
    if n <= 12:
        positions = list(edges)
    else:
        step = max(1, n // 10)
        keep = set(range(0, n, step))
        keep.add(n - 1)  # always show the last (saturation) bucket
        positions = [edges[i] for i in sorted(keep)]

    last = edges[-1]
    if dimension == "mileage":
        # Format mileage with thousands separators for legibility.
        labels = [
            f"{e:,}" + ("+" if e == last else "")
            for e in positions
        ]
    else:
        labels = [
            f"{e}" + ("+" if e == last else "")
            for e in positions
        ]
    return positions, labels
