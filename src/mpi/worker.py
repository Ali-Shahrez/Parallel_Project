"""
Worker process (ranks 1..N).

Lifecycle
---------
1. Receive a :class:`LoadAssignment` from the coordinator's scatter.
2. Call :func:`load_or_build_shard` to bring up the local shard (warm
   from cache if possible, cold-build otherwise).
3. Hit the barrier — synchronizes with the coordinator and every peer.
4. Enter the main loop:
     a. Receive the next :class:`Command` via ``bcast``.
     b. If it's SHUTDOWN, break.
     c. If SEARCH: run :func:`run_search`, contribute the
        :class:`SearchResult` via ``gather``.
     d. If ANALYSIS: run :func:`run_analysis`, contribute
        ``pass_counts`` and ``total_counts`` (as ``int64`` numpy
        arrays) via two ``Reduce(SUM)`` calls.

Every worker runs identical code — the symmetry is what makes the
coordinator's bcast/gather/reduce calls work without per-rank
specialization. A worker that ended up with zero files holds an empty
shard and contributes empty results / zero histograms; the algebra
still works out.

This module imports ``mpi4py`` lazily inside :meth:`Worker._reduce_sum`,
the same way the coordinator does, so unit tests with a fake comm
never trigger a real MPI import. The rest of the module is pure
Python.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..engine import run_analysis, run_search
from ..loader import load_or_build_shard
from ..models import AnalysisPartial, SearchResult
from ..storage import Shard
from .protocol import Command, CommandKind, LoadAssignment


ProgressSink = Callable[[str], None]


@dataclass(slots=True)
class WorkerConfig:
    """Knobs forwarded to ``load_or_build_shard``."""

    cache_dir: Path | None = None
    limit_per_file: int | None = None


class Worker:
    """
    Rank-N driver (N >= 1).

    Held as a class because the worker maintains a single piece of
    state — its local :class:`Shard` — across many query iterations.
    The class is what owns that state; the methods are the lifecycle
    steps.
    """

    __slots__ = ("comm", "rank", "config", "on_progress", "shard")

    def __init__(
        self,
        comm: Any,
        config: WorkerConfig,
        *,
        on_progress: ProgressSink | None = None,
    ) -> None:
        self.comm = comm
        self.rank = comm.Get_rank()
        self.config = config
        self.on_progress = on_progress
        self.shard: Shard | None = None

    # ---- load phase --------------------------------------------------

    def setup(self) -> None:
        """
        Receive load assignment, build/load shard, hit the barrier.

        After this returns, ``self.shard`` is non-None and the worker
        is ready to serve queries.
        """
        # Counterpart to coordinator.scatter — every rank receives one
        # envelope. ``None`` is the placeholder send buffer; the value
        # actually delivered to this rank comes back as the return.
        envelope: LoadAssignment = self.comm.scatter(None, root=0)

        # Defensive sanity check. A mismatched envelope would mean the
        # coordinator built its scatter list wrong, which is a bug.
        if envelope.rank != self.rank:
            raise RuntimeError(
                f"rank {self.rank} received assignment for rank {envelope.rank}; "
                f"this is a coordinator-side bug"
            )

        self._log(
            f"WORKER rank={self.rank} assigned {len(envelope.files)} file(s)"
        )

        result = load_or_build_shard(
            envelope.files,
            rank=self.rank,
            limit_per_file=self.config.limit_per_file,
            cache_dir=self.config.cache_dir,
            on_progress=self.on_progress,
        )
        self.shard = result.shard
        self._log(
            f"WORKER rank={self.rank} ready ({len(self.shard)} records, "
            f"{'warm' if result.warm else 'cold'})"
        )

        # Synchronize with the coordinator before opening the query
        # loop. Without this, a slow worker would still be cold-building
        # while the coordinator was already broadcasting the first
        # query — the broadcast would block on the slow worker, but
        # the coordinator's CLI prompt would already be on screen,
        # giving the user a confusing "frozen" experience.
        self.comm.Barrier()

    # ---- query loop --------------------------------------------------

    def run(self) -> None:
        """
        Block on broadcasts until SHUTDOWN.

        Every iteration handles exactly one command. The match against
        ``CommandKind`` is exhaustive — an unknown kind is a protocol
        error and we raise rather than ignore, so a future schema
        mismatch surfaces loudly during development.
        """
        if self.shard is None:
            raise RuntimeError("Worker.setup() must be called before run()")

        while True:
            cmd: Command = self.comm.bcast(None, root=0)

            if cmd.kind == CommandKind.SHUTDOWN:
                self._log(f"WORKER rank={self.rank} received shutdown")
                return

            if cmd.kind == CommandKind.SEARCH:
                self._handle_search(cmd.payload)
                continue

            if cmd.kind == CommandKind.ANALYSIS:
                self._handle_analysis(cmd.payload)
                continue

            # Unknown kind — protocol mismatch. Raising is the right call:
            # silently ignoring would desynchronize the gather/reduce that
            # the coordinator is now waiting on.
            raise RuntimeError(
                f"WORKER rank={self.rank}: unknown command kind {cmd.kind!r}"
            )

    # ---- command handlers --------------------------------------------

    def _handle_search(self, query: Any) -> None:
        """
        Run a local search and contribute the result to the gather.

        Even if the local shard yields zero rows, we MUST participate
        in the gather — otherwise the coordinator's gather hangs forever.
        ``run_search`` always returns a populated envelope (with
        possibly-empty ``rows``), so this is automatic.
        """
        assert self.shard is not None  # invariant after setup()
        result: SearchResult = run_search(self.shard, query, worker_rank=self.rank)
        self.comm.gather(result, root=0)

    def _handle_analysis(self, query: Any) -> None:
        """
        Run a local analysis and contribute to two ``Reduce(SUM)`` calls.

        Both calls go to the coordinator's recvbuf of zeros. The order
        of the two reductions (pass then total) must match the
        coordinator's order exactly — both sides are sequential and
        any mismatch would scramble the histograms across operations.
        """
        assert self.shard is not None
        partial: AnalysisPartial = run_analysis(
            self.shard, query, worker_rank=self.rank,
        )

        n = query.num_buckets()
        # Build int64 arrays from the partial's Python int lists. The
        # int64 dtype matches the coordinator's recvbuf and gives MPI
        # a contiguous buffer to operate on.
        pass_arr = np.asarray(partial.pass_counts, dtype=np.int64)
        total_arr = np.asarray(partial.total_counts, dtype=np.int64)

        # Length sanity check — if the analyzer ever returned a
        # mis-shaped partial, MPI would crash with an opaque error.
        # Better to fail here with a clear message.
        if pass_arr.shape != (n,) or total_arr.shape != (n,):
            raise RuntimeError(
                f"WORKER rank={self.rank}: analyzer returned wrong-shape partial "
                f"(pass={pass_arr.shape}, total={total_arr.shape}, expected ({n},))"
            )

        self._reduce_sum(pass_arr, None)
        self._reduce_sum(total_arr, None)

    # ---- MPI primitive: reduce(SUM) with fake-comm fallback ----------

    def _reduce_sum(self, sendbuf: np.ndarray, recvbuf: np.ndarray | None) -> None:
        """
        Contribute ``sendbuf`` to a SUM reduction rooted at rank 0.

        Workers pass ``recvbuf=None`` — the value is discarded on
        non-root ranks. The fake comm in tests uses the same shortcut
        as the coordinator (``Reduce_SUM``) so a unit test can drive
        the workflow end-to-end without an MPI library.
        """
        if hasattr(self.comm, "Reduce_SUM"):
            self.comm.Reduce_SUM(sendbuf, recvbuf, root=0)
            return
        from mpi4py import MPI
        self.comm.Reduce(sendbuf, recvbuf, op=MPI.SUM, root=0)

    # ---- internal ----------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.on_progress is not None:
            self.on_progress(msg)
