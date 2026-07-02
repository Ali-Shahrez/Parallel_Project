"""
Rank-0 coordinator process.

Responsibilities
----------------
1. Discover the CSV files in ``data/`` and partition them across worker
   ranks via :func:`assign_files_to_workers`.
2. Scatter one :class:`LoadAssignment` envelope to each rank (including
   itself; the coordinator's envelope is empty because rank 0 owns no
   shard).
3. Wait at a barrier until every worker has finished its cold/warm load.
   This gives a clean CLI experience — no progress lines from a
   straggling worker interleave with the user's first prompt.
4. Run the query loop: read user input, build a ``Command``, broadcast
   it to all ranks, then either gather (search) or reduce (analysis)
   the response, aggregate, and display.
5. On exit (EOF or explicit ``quit``), broadcast a SHUTDOWN command so
   every worker breaks its loop cleanly and the MPI runtime can tear
   down without leaving zombie ranks.

Pure aggregator functions
-------------------------
The two ``aggregate_*`` functions at the top of this file contain the
non-MPI logic — merging gathered search results and dividing reduced
analysis histograms. They are exposed as module-level helpers because
the tests drive them directly without going through any MPI plumbing.

This file does not import the CLI. The CLI (Phase 7) imports the
coordinator and calls :meth:`Coordinator.dispatch_search` /
:meth:`Coordinator.dispatch_analysis` as building blocks. That
separation keeps the MPI layer headless and lets the same coordinator
serve a future GUI without modification.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..io import discover_csv_files
from ..loader import (
    assign_files_to_workers,
    load_or_build_shard,
)
from ..models import (
    AnalysisQuery,
    AnalysisResult,
    SearchQuery,
    SearchResult,
    TestRecord,
)
from .protocol import Command, LoadAssignment


# Sink for status messages — kept abstract so the CLI can route them to
# stdout, a log file, or a GUI status bar.
ProgressSink = Callable[[str], None]


# ---------------------------------------------------------------------------
# Pure aggregator helpers (no MPI dependency)
# ---------------------------------------------------------------------------

def aggregate_search(
    per_rank_results: Iterable[SearchResult | None],
    *,
    user_limit: int | None = None,
    display_limit: int | None = None,
) -> tuple[list[TestRecord], dict[str, Any]]:
    """
    Merge per-worker :class:`SearchResult` envelopes into a single row
    list plus a small diagnostics dict.

    Inputs
    ------
    per_rank_results
        What ``comm.gather`` returns on rank 0: a list where index ``r``
        is the result from rank ``r``. Rank 0's slot is ``None`` because
        the coordinator does not search. The aggregator tolerates that
        gracefully — any ``None`` is simply skipped.

    user_limit
        The cap the *user* asked for via the CLI's ``limit=N`` option.
        This is the authoritative "I only want N rows" knob. When set,
        it caps the merged result at exactly ``user_limit`` rows total
        — not per worker. The workers themselves cap their local
        contribution at ``user_limit`` too (cheap network savings), but
        with N workers each contributing up to ``user_limit``, the
        gather can return up to ``user_limit * N`` rows, so the final
        slice here is what actually enforces the user's intent.

    display_limit
        A *safety* cap, distinct from ``user_limit``. The CLI sets this
        from a global config (default 200) so a forgotten filter can't
        accidentally dump half a million rows to the terminal. The
        user can override it with an explicit ``limit=N`` — that's
        what ``user_limit`` is for. ``display_limit`` is only consulted
        when ``user_limit`` is unset. ``None`` means no safety cap.

    Truncation reporting
    --------------------
    The ``truncated`` flag in the returned diagnostics fires only when
    a cap is below the matched count. The flag also records WHICH cap
    cut the result — ``"user_limit"`` if the user-set limit was the
    binding constraint, ``"display_limit"`` if the safety cap fired.
    The CLI uses this to print a different hint in each case (the
    former is expected; the latter usually means "you wanted more,
    raise the limit").

    Returns
    -------
    (rows, diag)
        ``rows`` is the merged-then-capped record list in worker-rank
        order. Within each worker the order is whatever the shard
        produced (shard-stable). We do not re-sort globally — there
        is no natural global key.

        ``diag`` carries per-rank row counts and elapsed-ms values,
        totals, and the truncation flag.
    """
    rows: list[TestRecord] = []
    per_rank_rows: dict[int, int] = {}
    per_rank_ms: dict[int, float] = {}
    total_scanned = 0

    for entry in per_rank_results:
        if entry is None:
            continue
        per_rank_rows[entry.worker_rank] = len(entry.rows)
        per_rank_ms[entry.worker_rank] = entry.elapsed_ms
        total_scanned += entry.scanned
        rows.extend(entry.rows)

    total_matched = sum(per_rank_rows.values())

    # Cap resolution: user_limit takes precedence when set. This is the
    # whole point of the user-set limit — it should never be silently
    # tightened by display_limit (the safety cap).
    truncated_by: str | None = None
    if user_limit is not None and len(rows) > user_limit:
        rows = rows[:user_limit]
        truncated_by = "user_limit"
    elif (
        user_limit is None
        and display_limit is not None
        and len(rows) > display_limit
    ):
        rows = rows[:display_limit]
        truncated_by = "display_limit"

    return rows, {
        "per_rank_rows": per_rank_rows,
        "per_rank_ms": per_rank_ms,
        "total_matched": total_matched,
        "total_scanned": total_scanned,
        "truncated": truncated_by is not None,
        "truncated_by": truncated_by,
    }


def aggregate_analysis(
    query: AnalysisQuery,
    summed_pass: np.ndarray,
    summed_total: np.ndarray,
) -> AnalysisResult:
    """
    Turn two summed histograms into a fully populated
    :class:`AnalysisResult`.

    Parameters
    ----------
    query
        The original :class:`AnalysisQuery` — kept on the result so the
        chart renderer can derive axis labels without re-deriving them
        from bucket counts.
    summed_pass, summed_total
        The element-wise sums of every worker's ``pass_counts`` /
        ``total_counts``, as returned by ``MPI.Reduce(op=MPI.SUM)``.
        Both must have length ``query.num_buckets()``.

    Bucket-rate division
    --------------------
    Buckets with zero observations yield ``None`` in ``pass_rates``,
    *not* 0.0. A bucket with no tests should not plot as a 0% pass
    rate; it should plot as a gap. Matplotlib treats ``None`` /
    ``np.nan`` as "skip this point" when it lies between real points
    on a line chart, which is exactly the chart shape the spec wants
    (a line that goes silent when no data exists).
    """
    n = query.num_buckets()
    if summed_pass.shape != (n,) or summed_total.shape != (n,):
        raise ValueError(
            f"reduced histogram shape mismatch: pass={summed_pass.shape}, "
            f"total={summed_total.shape}, expected ({n},)"
        )

    pass_rates: list[float | None] = []
    for p, t in zip(summed_pass.tolist(), summed_total.tolist()):
        if t <= 0:
            pass_rates.append(None)
        else:
            pass_rates.append(p / t)

    bucket_edges = _bucket_edges(query)

    return AnalysisResult(
        query=query,
        bucket_edges=bucket_edges,
        pass_rates=pass_rates,
        pass_counts=summed_pass.tolist(),
        total_counts=summed_total.tolist(),
    )


def _bucket_edges(query: AnalysisQuery) -> list[int]:
    """
    Compute the left edge (in years or miles) of each histogram bucket.

    For the age axis: ``[0, 1, 2, ...]`` years.
    For the mileage axis: ``[0, 10_000, 20_000, ...]`` miles.
    The very last value is the saturation edge — anything ``>= max``
    accumulates into that bucket regardless.
    """
    n = query.num_buckets()
    if query.dimension == "age":
        size = query.bucket_size_years
    else:
        size = query.bucket_size_miles
    return [i * size for i in range(n)]


# ---------------------------------------------------------------------------
# Coordinator class
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CoordinatorConfig:
    """Configuration for the coordinator's initialization phase."""

    data_dir: Path | None = None           # None -> default <root>/data
    cache_dir: Path | None = None          # None -> default <root>/cache
    limit_per_file: int | None = None      # None -> ingest entire file
    display_limit: int = 200               # cap on returned search rows


class Coordinator:
    """
    Rank-0 driver.

    The class is thin on purpose. ``setup()`` does the load-phase dance.
    ``dispatch_search`` and ``dispatch_analysis`` are the two query
    operations the CLI calls. ``shutdown()`` broadcasts the SHUTDOWN
    sentinel so workers can exit cleanly.

    The MPI communicator ``comm`` is injected — not constructed inside
    the class — so the test harness can pass a fake comm.
    """

    __slots__ = ("comm", "config", "n_workers", "on_progress", "_setup_done")

    def __init__(
        self,
        comm: Any,
        config: CoordinatorConfig,
        *,
        on_progress: ProgressSink | None = None,
    ) -> None:
        self.comm = comm
        self.config = config
        self.n_workers = comm.Get_size() - 1
        self.on_progress = on_progress
        self._setup_done = False

        if self.n_workers < 1:
            raise RuntimeError(
                f"Coordinator needs at least 1 worker (got Get_size()={comm.Get_size()}). "
                f"Run with `mpiexec -n 2 python main.py` or more."
            )

    # ---- load phase --------------------------------------------------

    def setup(self) -> None:
        """
        Discover files, partition them, scatter assignments, wait at
        the barrier for every worker to finish loading.

        Called exactly once. Subsequent calls are no-ops, so the CLI
        can defensively call it at boot without worrying about double
        initialization.
        """
        if self._setup_done:
            return

        files = discover_csv_files(self.config.data_dir)
        self._log(
            f"COORD discovered {len(files)} CSV file(s) "
            f"in {self.config.data_dir or '<default>'}"
        )

        # Build N+1 envelopes — index r is the envelope for rank r.
        # Rank 0 always gets an empty one. The scatter delivers exactly
        # one per rank, so this list must have length comm.Get_size().
        assignment = assign_files_to_workers(files, self.n_workers)
        envelopes: list[LoadAssignment] = [LoadAssignment(rank=0, files=[])]
        for r in range(1, self.n_workers + 1):
            envelopes.append(LoadAssignment(rank=r, files=assignment[r]))

        # Scatter: each rank receives envelopes[rank].
        self.comm.scatter(envelopes, root=0)

        # Workers do their cold/warm load here. Coordinator does nothing
        # CSV-related — it never owns a shard.
        self._log("COORD waiting for workers to finish loading...")
        self.comm.Barrier()
        self._log("COORD all workers ready")

        self._setup_done = True

    # ---- query dispatch ---------------------------------------------

    def dispatch_search(
        self, query: SearchQuery,
    ) -> tuple[list[TestRecord], dict[str, Any]]:
        """
        Broadcast a SEARCH command, gather per-rank results, aggregate.

        Returns the merged row list plus the diagnostics dict from
        :func:`aggregate_search`. The CLI is responsible for rendering;
        we just produce the data.

        Cap precedence (also documented on :func:`aggregate_search`):
          * ``query.limit`` — the user-set cap from the CLI's
            ``limit=N`` option. Authoritative when set.
          * ``self.config.display_limit`` — the safety cap, applied
            only when ``query.limit`` is unset.

        The worker-side ``Shard.search`` already honors ``query.limit``
        as a *per-shard* cap (cheap network savings — workers don't
        ship rows they know will be discarded). With N workers, however,
        the gather can still return up to ``query.limit * N`` rows,
        which is why the coordinator must re-cap here. Without this
        second cap the user's intent ("I want 20 rows") would be
        violated whenever multiple shards had matches.
        """
        if not self._setup_done:
            raise RuntimeError("Coordinator.setup() must be called first")

        cmd = Command.search(query)
        self.comm.bcast(cmd, root=0)

        # gather returns a list[Optional[SearchResult]] on rank 0,
        # indexed by rank. Rank 0's slot will be None (we contribute
        # nothing). The aggregator skips None entries.
        gathered: list[SearchResult | None] = self.comm.gather(None, root=0)

        return aggregate_search(
            gathered or [],
            user_limit=query.limit,
            display_limit=self.config.display_limit,
        )

    def dispatch_analysis(self, query: AnalysisQuery) -> AnalysisResult:
        """
        Broadcast an ANALYSIS command, reduce the two count arrays via
        ``MPI.SUM``, divide to produce pass rates.

        Returns a populated :class:`AnalysisResult`. The chart renderer
        (Phase 7) consumes it directly.
        """
        if not self._setup_done:
            raise RuntimeError("Coordinator.setup() must be called first")

        cmd = Command.analysis(query)
        self.comm.bcast(cmd, root=0)

        n = query.num_buckets()
        # Coordinator must contribute zero arrays to the SUM — otherwise
        # mpi4py's Reduce signature is unbalanced (every rank, including
        # root, supplies a send buffer). Zeros are a no-op for SUM.
        zero_pass = np.zeros(n, dtype=np.int64)
        zero_total = np.zeros(n, dtype=np.int64)

        summed_pass = np.zeros(n, dtype=np.int64)
        summed_total = np.zeros(n, dtype=np.int64)

        # Two reductions back-to-back. We use the buffer-based Reduce
        # (capital R) for numpy arrays — much faster than the pickle
        # path. The conventional "SUM" op is the right semantic.
        self._reduce_sum(zero_pass, summed_pass)
        self._reduce_sum(zero_total, summed_total)

        return aggregate_analysis(query, summed_pass, summed_total)

    def _reduce_sum(self, sendbuf: np.ndarray, recvbuf: np.ndarray) -> None:
        """
        Wrap ``comm.Reduce`` so the test harness can intercept it.

        The MPI ``SUM`` op is fetched from the live ``MPI`` module the
        comm comes from. In the fake-comm harness, the comm exposes a
        ``Reduce_SUM`` shortcut so we don't need a real ``MPI.SUM``
        constant.
        """
        # Real mpi4py: comm.Reduce([sendbuf, MPI.INT64_T], [recvbuf, MPI.INT64_T], op=MPI.SUM, root=0)
        # The test fake exposes a higher-level method to avoid pulling
        # MPI constants into the protocol layer.
        if hasattr(self.comm, "Reduce_SUM"):
            self.comm.Reduce_SUM(sendbuf, recvbuf, root=0)
            return
        # Live mpi4py path — import MPI lazily so the protocol module
        # stays import-clean for unit tests.
        from mpi4py import MPI
        self.comm.Reduce(sendbuf, recvbuf, op=MPI.SUM, root=0)

    # ---- shutdown ----------------------------------------------------

    def shutdown(self) -> None:
        """Broadcast SHUTDOWN to break all workers' main loops."""
        if not self._setup_done:
            return
        self._log("COORD broadcasting shutdown")
        self.comm.bcast(Command.shutdown(), root=0)

    # ---- internal ----------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.on_progress is not None:
            self.on_progress(msg)
